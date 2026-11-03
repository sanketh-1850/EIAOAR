"""Disposable clean-training diagnostics, never final research evaluation."""

from pathlib import Path
import csv
import hashlib
import json
import statistics
import subprocess
import sys
import time

import torch
from torch.nn import functional as F

from eiaoar.config import require_clean
from eiaoar.data import development_loaders, load_split, validate_batch
from eiaoar.models import build_model, describe_model
from eiaoar.runtime import resolve_device, seed_everything, write_json
from eiaoar.training import make_optimizer


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def model_hash(model):
    result = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        result.update(name.encode())
        result.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def smoke(config, device="cpu", source="synthetic"):
    require_clean(config)
    actual = resolve_device(device)
    seed_everything(config.randomness["seed"], config.randomness["deterministic"])
    model = build_model(config).to(actual)
    before = model_hash(model)
    if source == "synthetic":
        n = config.loader["batch_size"]
        batch = (torch.rand(n, 3, 32, 32), torch.randint(0, 10, (n,)), [f"synthetic:{i}" for i in range(n)])
    else:
        batch = next(iter(development_loaders(config, actual)["train"]))
    validate_batch(batch)
    inputs, labels, ids = batch
    input_hash = tensor_hash(inputs)
    optimizer = make_optimizer(model, config)
    inputs, labels = inputs.to(actual), labels.to(actual)
    if actual == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    started = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    logits = model(inputs)
    if logits.shape != (len(inputs), 10) or not torch.isfinite(logits).all():
        raise ValueError("Invalid model logits")
    loss = F.cross_entropy(logits, labels)
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite diagnostic loss")
    loss.backward()
    gradients = [p.grad for p in model.parameters()]
    if any(g is None or not torch.isfinite(g).all() for g in gradients):
        raise ValueError("Missing or nonfinite model gradient")
    gradient_norm = sum(g.double().square().sum().item() for g in gradients) ** .5
    if gradient_norm == 0:
        raise ValueError("All model gradients are zero")
    predictions = logits.argmax(dim=1)
    if predictions.min() < 0 or predictions.max() > 9:
        raise ValueError("Invalid predicted class")
    optimizer.step()
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Nonfinite parameters after update")
    if actual == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    after = model_hash(model)
    if before == after:
        raise ValueError("Diagnostic optimizer failed to change model weights")
    result = {"status": "passed", "requested_device": device, "actual_device": actual,
              "fallback": device == "auto" and actual == "cpu", "source": source,
              "batch_size": len(inputs), "source_ids": list(ids), "input_hash": input_hash,
              "initial_model_hash": before, "updated_model_hash": after,
              "loss": loss.item(), "gradient_norm": gradient_norm, "logits": logits.detach().cpu().tolist(),
              "optimizer_steps": 1, "attack_gradient_steps": 0, "elapsed_seconds": elapsed,
              "cpu_threads": torch.get_num_threads(),
              "model": describe_model(model)}
    if source == "train":
        result["manifest_hash"] = load_split(config)["hash"]
    if actual == "cuda":
        result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        result["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    return result


def check_reproducibility(config_path, output, include_cuda=False):
    import numpy as np
    devices = ["cpu"] + (["cuda"] if include_cuda else [])
    comparison = {}
    for device in devices:
        records = []
        for repeat in range(2):
            child = Path(output) / f"repeat_{device}_{repeat}"
            subprocess.run([sys.executable, "-m", "eiaoar", "smoke", "--config", str(config_path),
                            "--device", device, "--source", "train", "--output-dir", str(child)],
                           check=True, capture_output=True, text=True)
            records.append(json.loads((child / "smoke.json").read_text()))
        a, b = records
        stable = ("initial_model_hash", "input_hash", "source_ids", "manifest_hash")
        exact = all(a[key] == b[key] for key in stable)
        if device == "cpu":
            exact = exact and all(a[key] == b[key] for key in ("logits", "loss", "gradient_norm", "updated_model_hash"))
        else:
            exact = exact and np.allclose(a["logits"], b["logits"], rtol=1e-6, atol=1e-7)
            exact = exact and np.isclose(a["loss"], b["loss"], rtol=1e-6, atol=1e-7)
        comparison[device] = {"status": "passed" if exact else "failed",
                              "comparison": "exact" if device == "cpu" else "rtol=1e-6, atol=1e-7",
                              "manifest_hash": a["manifest_hash"], "initial_model_hash": a["initial_model_hash"]}
    result = {"status": "passed" if all(x["status"] == "passed" for x in comparison.values()) else "failed",
              "devices": comparison}
    write_json(Path(output) / "reproducibility.json", result)
    if result["status"] != "passed":
        raise ValueError("Independent-process reproducibility check failed")
    return result


def benchmark_one(config, device, batch_size, workers):
    require_clean(config)
    actual = resolve_device(device)
    seed_everything(config.randomness["seed"], config.randomness["deterministic"])
    model = build_model(config).to(actual)
    optimizer = make_optimizer(model, config)
    loader = development_loaders(config, actual, batch_size, workers)["train"]
    iterator = iter(loader)

    def step():
        nonlocal iterator
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        # Source/shape/range are exhaustively checked before benchmarking. Avoid
        # extra reductions on each timed batch; retain finite-loss safeguards.
        x, y, ids = batch
        if any(not identity.startswith("official_train:") for identity in ids):
            raise ValueError("Benchmark attempted to consume a nontraining source")
        x, y = x.to(actual, non_blocking=actual == "cuda"), y.to(actual, non_blocking=actual == "cuda")
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x), y)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite benchmark loss")
        loss.backward()
        optimizer.step()
        return len(x)

    warmup, steps, blocks = (10, 50, 3) if actual == "cuda" else (5, 10, 1)
    for _ in range(warmup):
        step()
    if actual == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    measurements = []
    for block in range(blocks):
        if actual == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        images = sum(step() for _ in range(steps))
        if actual == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        measurements.append({"block": block, "steps": steps, "images": images, "seconds": elapsed,
                             "images_per_second": images / elapsed, "milliseconds_per_step": 1000 * elapsed / steps})
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Nonfinite model parameters after benchmark")
    rates = [b["images_per_second"] for b in measurements]
    result = {"status": "passed", "requested_device": device, "actual_device": actual,
              "batch_size": batch_size, "workers": workers, "warmup_steps": warmup,
              "blocks": measurements, "median_images_per_second": statistics.median(rates),
              "min_images_per_second": min(rates), "max_images_per_second": max(rates),
              "manifest_hash": load_split(config)["hash"], "cpu_threads": torch.get_num_threads(),
              "timing_scope": "Clean step including loader, transfer, forward, backward, SGD and finite-loss guard"}
    if actual == "cuda":
        result.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved())
    return result


def benchmark(config_path, output, device, batch_sizes, workers):
    records = []
    # Run zero-worker cases first. Each configuration has an isolated process,
    # which also releases CUDA allocations after OOM or loader failures.
    for worker_count in sorted(set(workers)):
        for size in sorted(set(batch_sizes), reverse=True):
            target = Path(output) / f"batch{size}_workers{worker_count}.json"
            completed = subprocess.run([sys.executable, "-m", "eiaoar.benchmark_worker", str(config_path),
                                        str(target), device, str(size), str(worker_count)],
                                       capture_output=True, text=True)
            if not target.exists():
                raise RuntimeError(f"Benchmark worker exited {completed.returncode}: {completed.stderr}")
            record = json.loads(target.read_text())
            records.append(record)
            write_json(Path(output) / "benchmark_partial.json", records)
            if record["status"] == "failed":
                raise RuntimeError(f"Benchmark invariant failed: {record.get('error')}")
    good = [r for r in records if r["status"] == "passed"]
    if not good:
        raise RuntimeError("No successful benchmark configurations; inspect individual worker reports")
    with (Path(output) / "benchmark.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["actual_device", "batch_size", "workers", "block", "steps", "images", "seconds", "images_per_second", "milliseconds_per_step", "peak_allocated_bytes", "peak_reserved_bytes"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for r in good:
            for block in r["blocks"]:
                writer.writerow({key: value for key, value in {**r, **block}.items() if key in fields})
    fastest = max(good, key=lambda r: r["median_images_per_second"])
    result = {"status": "passed", "configurations": records,
              "recommendation": {k: fastest[k] for k in ("batch_size", "workers", "median_images_per_second")},
              "preset_changed": False, "purpose": "Clean diagnostic throughput only; not an adversarial runtime estimate"}
    write_json(Path(output) / "benchmark.json", result)
    return result
