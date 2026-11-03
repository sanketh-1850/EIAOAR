"""Constraint audits and disposable four-method training-step checks."""

from dataclasses import asdict
from pathlib import Path
import json
import subprocess
import sys
import time

import torch
from torch.utils.data import default_collate
from torchvision.datasets import CIFAR10

from eiaoar.attacks import attack_generator, generate_attack
from eiaoar.config import with_method
from eiaoar.data import IndexedImages, load_split, validate_batch
from eiaoar.diagnostics import model_hash, tensor_hash
from eiaoar.models import build_model
from eiaoar.runtime import resolve_device, seed_everything, write_json
from eiaoar.training import make_optimizer, train_step

METHODS = ("clean", "fgsm", "rfgsm", "pgd7")


def fixed_batch(config, source, size):
    # Isolate augmentation/synthetic randomness from model initialization and
    # use the same post-augmentation pixels in pre/post-training audits.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed((config.randomness["seed"] + 20000) % 2**32)
        if source == "synthetic":
            return torch.rand(size, 3, 32, 32), torch.randint(0, 10, (size,)), [f"synthetic:{i}" for i in range(size)]
        manifest = load_split(config)
        if size > len(manifest["train"]):
            raise ValueError("Diagnostic batch exceeds training membership")
        base = CIFAR10(str(config.data_root), train=True, download=False)
        data = IndexedImages(base, manifest["train"][:size], training=True)
        return default_collate([data[i] for i in range(size)])


def snapshot(model):
    return {"state": {n: t.detach().cpu().clone() for n, t in model.state_dict().items()},
            "gradients": {n: None if p.grad is None else p.grad.detach().cpu().clone() for n, p in model.named_parameters()},
            "flags": {n: p.requires_grad for n, p in model.named_parameters()},
            "modes": [m.training for m in model.modules()]}


def assert_unchanged(model, before):
    after = snapshot(model)
    for group in ("state", "gradients"):
        for name, value in before[group].items():
            other = after[group][name]
            if (value is None) != (other is None) or (value is not None and not torch.equal(value, other)):
                raise ValueError(f"Attack modified model {group}: {name}")
    if before["flags"] != after["flags"] or before["modes"] != after["modes"]:
        raise ValueError("Attack did not restore model flags/modes")


def save_attack_preview(original, attacked, labels, ids, method, epsilon, target):
    import numpy as np
    from PIL import Image, ImageDraw
    count = min(4, len(original))
    canvas = Image.new("RGB", (600, count * 170), "white")
    draw = ImageDraw.Draw(canvas)
    for row in range(count):
        difference = (.5 + (attacked[row] - original[row]) / (2 * epsilon)).clamp(0, 1)
        for col, (tensor, title) in enumerate(zip(
                (original[row], attacked[row], difference), ("Original", method, "Delta amplified (display only)"))):
            pixels = (tensor.detach().cpu().permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
            x, y = col * 200, row * 170
            canvas.paste(Image.fromarray(pixels).resize((128, 128), Image.Resampling.NEAREST), (x, y + 14))
            draw.text((x, y), title, fill="black")
            draw.text((x, y + 144), f"label {labels[row].item()} / {ids[row]}", fill="black")
    canvas.save(target)


def attack_check(config, output, device, source, size, checkpoint=None, preview=False):
    actual = resolve_device(device)
    seed_everything(config.randomness["seed"], config.randomness["deterministic"])
    if checkpoint is not None:
        from eiaoar.training.baseline import load_checkpoint
        model, payload = load_checkpoint(checkpoint, config)
        checkpoint_run_id = payload["run_id"]
    else:
        model, checkpoint_run_id = build_model(config), None
    model.to(actual).train()
    batch = fixed_batch(config, source, size)
    validate_batch(batch)
    images, labels, ids = batch
    input_hash = tensor_hash(images)
    images, labels = images.to(actual), labels.to(actual)
    before_images, before_labels = images.clone(), labels.clone()
    before = snapshot(model)
    records = {}
    for method in METHODS[1:]:
        effective = with_method(config, method, batch_size=size)
        if actual == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        result = generate_attack(model, images, labels, effective, attack_generator(actual, config.randomness["seed"]))
        if actual == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        repeated = generate_attack(model, images, labels, effective, attack_generator(actual, config.randomness["seed"]))
        if not torch.equal(result.images, repeated.images):
            raise ValueError(f"Fixed-seed {method} attack is not repeatable")
        assert_unchanged(model, before)
        if not torch.equal(images, before_images) or not torch.equal(labels, before_labels):
            raise ValueError("Attack modified the original input/labels")
        if result.input_gradient_evaluations != effective.attack["steps"] or result.images.requires_grad or result.images.grad_fn is not None:
            raise ValueError("Attack gradient-count/detachment mismatch")
        records[method] = {"status": "passed", "effective_config": effective.resolved(),
                           "input_gradient_evaluations": result.input_gradient_evaluations,
                           "max_linf": result.max_linf, "pixel_min": result.pixel_min, "pixel_max": result.pixel_max,
                           "elapsed_seconds": elapsed, "model_state_unchanged": True, "repeatable": True,
                           "peak_allocated_bytes": torch.cuda.max_memory_allocated() if actual == "cuda" else 0,
                           "peak_reserved_bytes": torch.cuda.max_memory_reserved() if actual == "cuda" else 0}
        if preview:
            save_attack_preview(images, result.images, labels, ids, method, effective.attack["epsilon"], Path(output) / f"{method}_preview.png")
    return {"status": "passed", "actual_device": actual, "source": source, "batch_size": size,
            "input_hash": input_hash, "source_ids": list(ids), "checkpoint_run_id": checkpoint_run_id,
            "model_hash": model_hash(model), "methods": records,
            "purpose": "Attack constraint audit; no robust accuracy or reference-attack loss gap"}


def train_smoke_once(config, output, device, source, size):
    actual = resolve_device(device)
    records, states = {}, {}
    for method in METHODS:
        effective = with_method(config, method, batch_size=size)
        seed_everything(config.randomness["seed"], config.randomness["deterministic"])
        model = build_model(effective).to(actual)
        initial_hash = model_hash(model)
        batch = fixed_batch(effective, source, size)
        optimizer = make_optimizer(model, effective)
        metrics = train_step(model, optimizer, batch, effective, attack_generator(actual, config.randomness["seed"]))
        updated_hash = model_hash(model)
        if initial_hash == updated_hash or metrics.input_gradient_evaluations != effective.attack["steps"]:
            raise ValueError(f"Invalid {method} diagnostic update")
        records[method] = {"status": "passed", "initial_model_hash": initial_hash, "updated_model_hash": updated_hash,
                           "input_hash": tensor_hash(batch[0]), "source_ids": list(batch[2]),
                           "effective_config": effective.resolved(), "metrics": asdict(metrics)}
        states[method] = {name: p.detach().cpu().clone() for name, p in model.state_dict().items()}
    torch.save(states, Path(output) / "updated_states.pt")
    result = {"status": "passed", "actual_device": actual, "methods": records}
    write_json(Path(output) / "result.json", result)
    return result


def train_smoke(config_path, config, output, device, source, size):
    actual = resolve_device(device)
    records, states = [], []
    for repeat in range(2):
        child = Path(output) / f"repeat_{repeat}"
        child.mkdir()
        completed = subprocess.run([sys.executable, "-m", "eiaoar.week2_smoke_worker", str(config_path), str(child), actual, source, str(size)],
                                   capture_output=True, text=True)
        if completed.returncode:
            raise RuntimeError(f"Training-smoke child failed: {completed.stderr}; evidence: {child}")
        records.append(json.loads((child / "result.json").read_text()))
        states.append(torch.load(child / "updated_states.pt", map_location="cpu", weights_only=True))
    for method in METHODS:
        a, b = records[0]["methods"][method], records[1]["methods"][method]
        for key in ("initial_model_hash", "input_hash", "source_ids"):
            if a[key] != b[key]:
                raise ValueError(f"Fresh-process {method} {key} mismatch")
        for name, value in states[0][method].items():
            torch.testing.assert_close(value, states[1][method][name], rtol=0 if actual == "cpu" else 1e-6,
                                       atol=0 if actual == "cpu" else 1e-7)
        for key in ("cross_entropy", "l2_penalty", "objective"):
            torch.testing.assert_close(torch.tensor(a["metrics"][key], dtype=torch.float64),
                                       torch.tensor(b["metrics"][key], dtype=torch.float64),
                                       rtol=0 if actual == "cpu" else 1e-6, atol=0 if actual == "cpu" else 1e-7)
    return {"status": "passed", "actual_device": actual, "repeats": 2,
            "comparison": "exact" if actual == "cpu" else "rtol=1e-6, atol=1e-7",
            "methods": records[0]["methods"], "purpose": "Disposable single-step diagnostics, not full adversarial training"}
