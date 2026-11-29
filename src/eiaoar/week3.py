"""Week 3 evaluation, attack-sanity, resume verification, profiling and LR-pilot orchestration.

Validation data only: no Week 3 command loads or evaluates the official test set.
"""

from pathlib import Path
import csv
import json
import math
import re
import shutil
import statistics
import subprocess
import sys
import time

import torch
import yaml
from torch.nn import functional as F

from eiaoar.attacks import attack_generator, attack_mode, generate_attack
from eiaoar.config import METHOD_CONTRACTS, load_config, require_monitoring, validate_config, with_learning_rate, with_method
from eiaoar.data import load_split
from eiaoar.data.monitoring import deterministic_tensors, load_monitor, monitor_tensors
from eiaoar.diagnostics import model_hash, tensor_hash
from eiaoar.evaluation.pgd import PGDSettings, batched, evaluate_pgd, pgd_batch
from eiaoar.runtime import digest, resolve_device, seed_everything, write_json
from eiaoar.training.monitored import load_for_evaluation, load_payload
from eiaoar.week2_diagnostics import assert_unchanged, snapshot

METHODS = ("clean", "fgsm", "rfgsm", "pgd7")
CANDIDATE_LRS = (0.01, 0.05, 0.1)
CAMPAIGN_RUNS = {"clean": 1, "fgsm": 6, "rfgsm": 3, "pgd7": 2}
CAMPAIGN_NOTE = ("Original 12-run campaign: clean x1; FGSM x3 default-L2 + x3 no-decay; random-start FGSM x3; "
                 "PGD-7 x1 default-L2 + x1 no-decay; existing 20-epoch engineering budget")
NONFINITE_EXIT = 3


def write_rows(path, rows):
    if not rows:
        return
    fields = list(rows[0])
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()})


def checkpoint_identity(payload, train_config):
    return {"run_id": payload["run_id"], "format_version": payload.get("format_version", 1),
            "completed_epoch": payload.get("completed_epoch"), "purpose": payload.get("purpose"),
            "training_method": train_config.attack["method"],
            "training_learning_rate": train_config.optimizer["learning_rate"],
            "training_config_hash": payload["config_hash"], "model_hash": payload["model_hash"],
            "exact_resume_supported": payload.get("format_version") == 2}


def subset_tensors(config, subset):
    if subset == "monitor":
        return monitor_tensors(config, load_monitor(config, create=True))
    if subset == "validation":
        return deterministic_tensors(config, load_split(config)["validation"])
    raise ValueError("Week 3 evaluation exposes validation data only (monitor or validation)")


# ------------------------------------------------------------- evaluate-pgd

def evaluate_checkpoint(config, checkpoint, requested_device, subset, restarts, repeat_check, output):
    require_monitoring(config)
    device = resolve_device(requested_device)
    seed_everything(config.randomness["seed"], config.randomness["deterministic"])
    split = load_split(config)
    model, payload, train_config = load_for_evaluation(checkpoint, split["hash"])
    model.to(device)
    settings = PGDSettings.from_config(config, restarts)
    images, labels, ids = subset_tensors(config, subset)
    batch_size = config.monitoring["batch_size"]
    before = snapshot(model)
    result = evaluate_pgd(model, batched(images, labels, ids, batch_size), ids, settings, subset)
    assert_unchanged(model, before)
    repeat = None
    if repeat_check:
        again = evaluate_pgd(model, batched(images, labels, ids, batch_size), ids, settings, subset)
        assert_unchanged(model, before)
        masks_equal = all(a[k] == b[k] for a, b in zip(result["images"], again["images"])
                          for k in ("clean_correct", "robust_correct", "final_correct", "first_failure"))
        ce_diff = max(abs(x - y) for a, b in zip(result["images"], again["images"])
                      for x, y in zip([a["clean_ce"], a["max_ce"], *a["final_ce"]], [b["clean_ce"], b["max_ce"], *b["final_ce"]]))
        repeat = {"masks_identical": masks_equal, "max_abs_ce_difference": ce_diff,
                  "status": "passed" if masks_equal and (ce_diff == 0 or (device != "cpu" and ce_diff <= 1e-5)) else "failed"}
        if repeat["status"] != "passed":
            raise ValueError(f"PGD-50 repeat check failed: {repeat}")
    write_json(Path(output) / "per_image.json", result["images"])
    write_rows(Path(output) / "per_image.csv", result["images"])
    summary = {"status": "passed", "actual_device": device, "checkpoint": str(checkpoint),
               "checkpoint_identity": checkpoint_identity(payload, train_config),
               "evaluation_config_hash": digest(config.resolved()), "split_hash": split["hash"],
               "monitor_hash": load_monitor(config)["hash"] if subset == "monitor" else None,
               "evaluation_batch_size": batch_size, "repeat_check": repeat, **result["summary"],
               "model_state_unchanged": True, "test_set_used": False,
               "note": "PGD-50 is an empirical reference attack, not a certificate or exact inner maximizer"}
    return summary


# ------------------------------------------------------------ attack-sanity

def eval_forward(model, images, labels):
    with attack_mode(model), torch.no_grad():
        logits = model(images)
        ce = F.cross_entropy(logits, labels, reduction="none")
    return logits, ce


def save_sanity_preview(path, images, labels, ids, rows, classes, count=8):
    import numpy as np
    from PIL import Image, ImageDraw
    columns = [("clean", images)] + [(name, data["images"]) for name, data in rows.items() if name != "clean"]
    width, height = 150, 175
    canvas = Image.new("RGB", (width * (len(columns) + 1), height * count + 20), "white")
    draw = ImageDraw.Draw(canvas)
    for col, (name, _) in enumerate(columns):
        draw.text((col * width + 4, 2), name, fill="black")
    draw.text((len(columns) * width + 4, 2), "pgd50 delta x(0.5/eps)+0.5", fill="black")
    for row in range(min(count, len(images))):
        y = 20 + row * height
        for col, (name, tensor) in enumerate(columns):
            pixels = (tensor[row].detach().cpu().permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
            canvas.paste(Image.fromarray(pixels).resize((128, 128), Image.Resampling.NEAREST), (col * width, y))
            prediction = rows[name]["predictions"][row]
            draw.text((col * width, y + 130), f"pred {prediction}:{classes[prediction][:5]}", fill="black")
            draw.text((col * width, y + 144), f"CE {rows[name]['ce'][row]:.3f}", fill="black")
        delta = (.5 + (rows["pgd50"]["images"][row] - images[row]) / (2 * 8 / 255)).clamp(0, 1)
        pixels = (delta.detach().cpu().permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        canvas.paste(Image.fromarray(pixels).resize((128, 128), Image.Resampling.NEAREST), (len(columns) * width, y))
        draw.text((len(columns) * width, y + 130), f"label {labels[row]}:{classes[labels[row]][:5]}", fill="black")
        draw.text((len(columns) * width, y + 144), ids[row], fill="black")
    canvas.save(path)


def attack_sanity(config, checkpoint, requested_device, output, size=32):
    require_monitoring(config)
    device = resolve_device(requested_device)
    seed_everything(config.randomness["seed"], config.randomness["deterministic"])
    split = load_split(config)
    model, payload, train_config = load_for_evaluation(checkpoint, split["hash"])
    model.to(device).train()
    images, labels, ids = monitor_tensors(config, load_monitor(config, create=True))
    images, labels, ids = images[:size], labels[:size], ids[:size]
    input_hash = tensor_hash(images)
    images, labels = images.to(device), labels.to(device)
    kept_images, kept_labels = images.clone(), labels.clone()
    before = snapshot(model)
    seed = config.randomness["seed"]
    rows, report = {}, {}
    for method in METHODS:
        effective = with_method(config, method)
        diagnostics = []
        started = time.perf_counter()
        result = generate_attack(model, images, labels, effective, attack_generator(device, seed), diagnostics)
        elapsed = time.perf_counter() - started
        repeated = generate_attack(model, images, labels, effective, attack_generator(device, seed))
        reproducible = torch.equal(result.images, repeated.images)
        logits, ce = eval_forward(model, result.images, labels)
        rows[method] = {"images": result.images, "ce": ce.cpu().tolist(), "predictions": logits.argmax(1).cpu().tolist()}
        report[method] = {
            "mean_cross_entropy": ce.mean().item(), "accuracy_on_batch": (logits.argmax(1) == labels).float().mean().item(),
            "input_gradient_calls": result.input_gradient_evaluations, "expected_input_gradient_calls": METHOD_CONTRACTS[method][0],
            "max_linf": result.max_linf, "pixel_min": result.pixel_min, "pixel_max": result.pixel_max,
            "epsilon": effective.attack["epsilon"], "alpha": effective.attack["alpha"],
            "random_start": effective.attack["random_start"], "reproducible_under_seed": reproducible,
            "gradient_diagnostics": diagnostics, "elapsed_seconds": elapsed}
    settings = PGDSettings.from_config(config, 1)
    diagnostics = []
    started = time.perf_counter()
    pgd = pgd_batch(model, images, labels, ids, settings, keep_examples=True, diagnostics=diagnostics)
    elapsed = time.perf_counter() - started
    again = pgd_batch(model, images, labels, ids, settings, keep_examples=True)
    final_examples = pgd["max_ce_examples"].to(device)
    logits, ce = eval_forward(model, final_examples, labels)
    rows["pgd50"] = {"images": final_examples, "ce": ce.cpu().tolist(), "predictions": logits.argmax(1).cpu().tolist()}
    report["pgd50"] = {
        "mean_cross_entropy": pgd["max_ce"].mean().item(), "mean_final_iterate_cross_entropy": pgd["final_ce"][0].mean().item(),
        "accuracy_on_batch": pgd["robust_correct"].float().mean().item(),
        "max_loss_example_accuracy": pgd["max_loss_example_correct"].float().mean().item(),
        "input_gradient_calls": pgd["input_gradient_calls"], "expected_input_gradient_calls": 50,
        "max_linf": pgd["max_linf"], "pixel_min": final_examples.min().item(), "pixel_max": final_examples.max().item(),
        "epsilon": settings.epsilon, "alpha": settings.alpha, "random_start": True,
        "reproducible_under_seed": torch.equal(pgd["max_ce"], again["max_ce"]) and torch.equal(pgd["robust_correct"], again["robust_correct"]),
        "gradient_diagnostics": diagnostics, "elapsed_seconds": elapsed,
        "role": "Additional reference diagnostic (evaluator, not a training attack); mean CE is the per-image maximum over candidates"}
    assert_unchanged(model, before)
    inputs_preserved = torch.equal(images, kept_images) and torch.equal(labels, kept_labels)
    if not inputs_preserved:
        raise ValueError("Attack sanity check modified inputs")
    failures = []
    for name, record in report.items():
        if record["input_gradient_calls"] != record["expected_input_gradient_calls"]:
            failures.append(f"{name}: gradient-count mismatch")
        if record["max_linf"] > 8 / 255 + 1e-6 or record["pixel_min"] < 0 or record["pixel_max"] > 1:
            failures.append(f"{name}: perturbation bound violated")
        if not record["reproducible_under_seed"]:
            failures.append(f"{name}: not reproducible under the recorded seed")
    if failures:
        raise ValueError("; ".join(failures))
    means = {name: record["mean_cross_entropy"] for name, record in report.items()}
    observations = []
    for weaker, stronger in (("clean", "fgsm"), ("fgsm", "pgd7"), ("rfgsm", "pgd7"), ("pgd7", "pgd50")):
        if means[stronger] < means[weaker]:
            observations.append(f"Mean CE of {stronger} ({means[stronger]:.4f}) is below {weaker} ({means[weaker]:.4f}); "
                                "inspect, but a ranking reversal alone is not proof of a bug")
    for name, record in report.items():
        zero = [d["zero_fraction"] for d in record["gradient_diagnostics"]]
        if zero and statistics.fmean(zero) > .5:
            observations.append(f"{name}: mean zero input-gradient fraction {statistics.fmean(zero):.2f}; "
                                "inspect for gradient masking or saturated losses")
    weakest_attack_accuracy = min(report[m]["accuracy_on_batch"] for m in ("fgsm", "rfgsm", "pgd7"))
    if report["pgd50"]["accuracy_on_batch"] > weakest_attack_accuracy:
        observations.append("PGD-50 robust accuracy exceeds a training attack's accuracy on this batch: unusually "
                            "high robustness under the reference evaluator; inspect before trusting it")
    classes = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
    output = Path(output)
    save_sanity_preview(output / "attack_sanity_preview.png", images, labels.cpu().tolist(), ids, rows, classes)
    table = [{"attack": name, **{k: v for k, v in record.items() if k != "gradient_diagnostics"},
              "mean_gradient_l1": statistics.fmean(d["l1_mean"] for d in record["gradient_diagnostics"]) if record["gradient_diagnostics"] else None,
              "mean_zero_gradient_fraction": statistics.fmean(d["zero_fraction"] for d in record["gradient_diagnostics"]) if record["gradient_diagnostics"] else None}
             for name, record in report.items()]
    write_rows(output / "attack_sanity.csv", table)
    return {"status": "passed", "actual_device": device, "checkpoint": str(checkpoint),
            "checkpoint_identity": checkpoint_identity(payload, train_config),
            "batch": {"size": len(ids), "source_ids": ids, "selection": "first 32 monitoring IDs",
                      "input_hash": input_hash, "augmentation": False},
            "attacks": report, "mean_cross_entropy": means, "observations": observations,
            "model_state_unchanged": True, "inputs_preserved": True, "model_hash": model_hash(model),
            "visual_review": "pending manual inspection of attack_sanity_preview.png",
            "limitation": "Neither one-step FGSM nor finite-step PGD (7 or 50 steps) is guaranteed to find the global "
                          "inner maximum; losses here are empirical lower bounds on the worst-case loss, and no strict "
                          "ranking between attacks is required",
            "test_set_used": False}


# ---------------------------------------------------------- subprocess runs

def run_logged(arguments, log_path):
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        process = subprocess.Popen([sys.executable, "-m", "eiaoar", *arguments], stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in process.stdout:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
        return process.wait()


def train_arguments(config_path, device, purpose, output, stop_epoch, learning_rate=None, resume=False,
                    train_limit=None, validation_limit=None):
    arguments = ["train-monitored", "--config", str(config_path), "--device", device, "--purpose", purpose,
                 "--output-dir", str(output), "--stop-epoch", str(stop_epoch)]
    if learning_rate is not None:
        arguments += ["--learning-rate", repr(learning_rate)]
    if resume:
        arguments.append("--resume")
    if train_limit is not None:
        arguments += ["--train-limit", str(train_limit)]
    if validation_limit is not None:
        arguments += ["--validation-limit", str(validation_limit)]
    return arguments


def preset_paths(config_dir):
    config_dir = Path(config_dir)
    paths = {method: (config_dir / f"{method}.yaml").resolve() for method in METHODS}
    configs = {}
    for method, path in paths.items():
        config = load_config(path)
        require_monitoring(config)
        if config.attack["method"] != method:
            raise ValueError(f"{path} must configure method {method}")
        configs[method] = config
    shared = {}
    for method, config in configs.items():
        values = {k: v for k, v in config.resolved().items() if k != "attack"}
        values["optimizer"] = {k: v for k, v in values["optimizer"].items() if k != "learning_rate"}
        shared[method] = values
    if len({digest(v) for v in shared.values()}) != 1:
        raise ValueError("Week 3 presets must share every setting except the attack method and initial LR")
    return paths, configs


# ------------------------------------------------------------- resume-check

def compare_values(a, b, path, exact, differences):
    if isinstance(a, torch.Tensor):
        if a.shape != b.shape or a.dtype != b.dtype:
            differences.append({"path": path, "issue": "shape/dtype"})
        elif a.is_floating_point():
            diff = (a.double() - b.double()).abs().max().item() if a.numel() else 0.
            if exact and diff != 0 or not exact and not torch.allclose(a.double(), b.double(), rtol=1e-6, atol=1e-7):
                differences.append({"path": path, "max_abs_difference": diff})
            return diff if a.is_floating_point() else 0.
        elif not torch.equal(a, b):
            differences.append({"path": path, "issue": "integer tensor differs"})
    elif isinstance(a, dict):
        if set(a) != set(b):
            differences.append({"path": path, "issue": "keys differ"})
            return 0.
        return max([0.] + [compare_values(a[k], b[k], f"{path}.{k}", exact, differences) for k in a])
    elif isinstance(a, (list, tuple)):
        if len(a) != len(b):
            differences.append({"path": path, "issue": "length differs"})
            return 0.
        return max([0.] + [compare_values(x, y, f"{path}[{i}]", exact, differences) for i, (x, y) in enumerate(zip(a, b))])
    elif isinstance(a, float) and isinstance(b, float):
        diff = abs(a - b)
        if exact and diff != 0 or not exact and not math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-7):
            differences.append({"path": path, "max_abs_difference": diff})
        return diff
    elif a != b:
        differences.append({"path": path, "a": a, "b": b})
    return 0.


def resume_check(config, requested_device, output, train_limit=1024, validation_limit=500):
    require_monitoring(config)
    device = resolve_device(requested_device)
    output = Path(output)
    values = with_method(config, "pgd7").resolved()
    values["training"]["epochs"] = 4  # Milestones ceil(0.5*4)=2 and ceil(0.75*4)=3: resumes straddle both LR drops.
    derived = validate_config(values)
    config_path = output / "verification_config.yaml"
    config_path.write_text("# Bounded resume verification (PGD-7, 4-epoch schedule, data subset); not a research run.\n"
                           + yaml.safe_dump(derived.resolved(), sort_keys=False), encoding="utf-8")
    if digest(load_config(config_path).resolved()) != digest(derived.resolved()):
        raise ValueError("Derived verification configuration did not round-trip")
    common = dict(train_limit=train_limit, validation_limit=validation_limit)
    straight, resumed = output / "uninterrupted", output / "resumed"
    stages = []

    def stage(name, arguments):
        code = run_logged(arguments, output / "logs" / f"{name}.log")
        stages.append({"name": name, "exit_code": code})
        if code:
            raise RuntimeError(f"resume-check stage {name} exited {code}")

    stage("uninterrupted_1_to_4", train_arguments(config_path, device, "verification", straight, 4, **common))
    stage("resumed_part1_1_to_2", train_arguments(config_path, device, "verification", resumed, 2, **common))
    # Injected fault: an orphaned monitoring artifact from an uncommitted epoch must be preserved and ignored.
    (resumed / "monitoring" / "epoch_004.json").write_text('{"injected": "orphan from uncommitted epoch"}', encoding="utf-8")
    stage("resumed_part2_3", train_arguments(config_path, device, "verification", resumed, 3, resume=True, **common))
    stage("resumed_part3_4", train_arguments(config_path, device, "verification", resumed, 4, resume=True, **common))
    a, b = load_payload(straight / "checkpoint_last.pt"), load_payload(resumed / "checkpoint_last.pt")
    exact = device == "cpu"
    differences = []
    worst = {}
    for key in ("model_state", "optimizer_state", "scheduler_state", "completed_epoch", "global_step", "best", "rng"):
        worst[key] = compare_values(a[key], b[key], key, exact, differences)
    strip = lambda rows: [{k: v for k, v in r.items() if k != "run_id"} for r in rows]
    worst["history"] = compare_values(strip(a["history"]), strip(b["history"]), "history", exact, differences)
    monitor_a = json.loads((straight / "monitoring" / "epoch_004.json").read_text())["images"]
    monitor_b = json.loads((resumed / "monitoring" / "epoch_004.json").read_text())["images"]
    worst["final_monitor_per_image"] = compare_values(monitor_a, monitor_b, "monitor", exact, differences)
    rates = [r["learning_rate"] for r in a["history"]]
    orphan_preserved = any((resumed / "orphaned").rglob("epoch_004.json"))
    attempts = [json.loads(p.read_text()) for p in sorted((resumed / "attempts").glob("*.json"))]
    status = "passed" if not differences and orphan_preserved and len(attempts) == 3 else "failed"
    result = {"status": status, "actual_device": device, "comparison": "exact" if exact else "rtol=1e-6, atol=1e-7",
              "learning_rates_by_epoch": rates, "resume_points": ["after epoch 2 (before 2nd LR value)", "after epoch 3 (after LR drop)"],
              "max_abs_differences": worst, "differences": differences[:50], "difference_count": len(differences),
              "injected_orphan_preserved": orphan_preserved, "attempt_count": len(attempts),
              "run_ids": {"uninterrupted": a["run_id"], "resumed": b["run_id"]},
              "resumed_run_id_stable_across_attempts": len({x["run_id"] for x in attempts}) == 1,
              "data": {"method": "pgd7", "train_limit": train_limit, "validation_limit": validation_limit,
                       "workers": derived.loader["workers"], "label": "verification subset; canonical splits unchanged"},
              "stages": stages,
              "scope": "Reproducibility claim limited to this environment and supported settings; tolerance checks on "
                       "accelerators do not imply bitwise or cross-platform equivalence"}
    if status != "passed":
        write_json(output / "resume_check_failed.json", result)
        raise ValueError(f"Resume verification failed with {len(differences)} differences; see resume_check_failed.json")
    return result


# ----------------------------------------------------------------- profiling

EXPECTED_TRAIN_GRADIENTS = {"clean": 0, "fgsm": 352, "rfgsm": 352, "pgd7": 2464}


def epoch_cost(row):
    return row["train_seconds"] + row["validation_seconds"] + row["monitoring_seconds"] + row["checkpoint_logging_seconds"]


def three_restart_rate(config, checkpoint, device):
    """Seconds per validation image for 3-restart PGD-50 (validation monitor subset only)."""
    split = load_split(config)
    model, _, _ = load_for_evaluation(checkpoint, split["hash"])
    model.to(device)
    images, labels, ids = monitor_tensors(config, load_monitor(config, create=True))
    started = time.perf_counter()
    result = evaluate_pgd(model, batched(images, labels, ids, config.monitoring["batch_size"]), ids,
                          PGDSettings.from_config(config, 3), "monitor")
    elapsed = time.perf_counter() - started
    return {"seconds_per_image": elapsed / len(ids), "images": len(ids), "seconds": elapsed,
            "input_gradient_calls": result["summary"]["input_gradient_calls"], "source": "validation monitor subset"}


def estimates(per_method_epoch, per_method_initial, three_restart, epochs=20):
    campaign = {}
    for method, runs in CAMPAIGN_RUNS.items():
        run_seconds = epochs * per_method_epoch[method] + per_method_initial[method]
        campaign[method] = {"runs": runs, "seconds_per_run": run_seconds, "seconds": runs * run_seconds}
    total = sum(x["seconds"] for x in campaign.values())
    test_models = sum(CAMPAIGN_RUNS.values())
    test_seconds = test_models * 10000 * three_restart["seconds_per_image"] if three_restart else None
    return {"campaign": campaign, "campaign_seconds": total, "campaign_hours": total / 3600, "note": CAMPAIGN_NOTE,
            "includes": "training, full clean validation, 256-image PGD-50 monitoring and checkpoint/logging per epoch",
            "future_test_evaluation": None if three_restart is None else {
                "models": test_models, "images_per_model": 10000, "restarts": 3,
                "seconds": test_seconds, "hours": test_seconds / 3600,
                "basis": "validation-only 3-restart throughput; no test images were accessed"},
            "status": "estimate"}


def profile_methods(config_dir, requested_device, output):
    device = resolve_device(requested_device)
    paths, configs = preset_paths(config_dir)
    output = Path(output)
    records, failures = {}, []
    for method in METHODS:
        target = output / method
        code = run_logged(train_arguments(paths[method], device, "profiling", target, 1), output / "logs" / f"{method}.log")
        if code:
            raise RuntimeError(f"Profiling {method} exited {code}")
        cost = [r for r in _ledger(target) if r["epoch"] == 1][-1]
        initial = json.loads((target / "initial_measurement.json").read_text())
        if cost["train_input_gradient_calls"] != EXPECTED_TRAIN_GRADIENTS[method] or cost["optimizer_updates"] != 352 \
                or cost["train_examples"] != 45000 or cost["monitor_input_gradient_calls"] != 100:
            failures.append(f"{method}: unexpected work counters {cost}")
        records[method] = {"cost": cost, "epoch_seconds": epoch_cost(cost),
                           "initial_measurement_seconds": initial["validation_seconds"] + initial["monitoring_seconds"],
                           "per_example_train_input_gradient_calls": cost["train_input_gradient_calls"] / cost["train_examples"]}
    if failures:
        raise ValueError("; ".join(failures))
    rate = three_restart_rate(configs["pgd7"], output / "pgd7" / "checkpoint_last.pt", device)
    estimate = estimates({m: r["epoch_seconds"] for m, r in records.items()},
                         {m: r["initial_measurement_seconds"] for m, r in records.items()}, rate)
    write_rows(output / "profile.csv", [{"method": m, **r["cost"], "epoch_seconds": r["epoch_seconds"]} for m, r in records.items()])
    return {"status": "passed", "actual_device": device, "methods": records, "three_restart_pgd50": rate,
            "expected_train_input_gradient_calls_per_epoch": EXPECTED_TRAIN_GRADIENTS, "estimates": estimate,
            "purpose": "One full profiling epoch per method at the preset placeholder LR; not a research result"}


def _ledger(target):
    from eiaoar.training.monitored import read_cost_ledger
    return read_cost_ledger(target)


# ----------------------------------------------------------------- LR pilots

def candidate_name(method, lr):
    return f"{method}_lr{lr:g}"


def candidate_state(directory, pilot_epochs):
    directory = Path(directory)
    if (directory / "invalid.json").exists():
        return "invalid"
    training = directory / "training.json"
    if training.exists():
        result = json.loads(training.read_text())
        payload = load_payload(directory / "checkpoint_last.pt")
        if result["completed_epochs"] == pilot_epochs and payload["completed_epoch"] == pilot_epochs \
                and len(payload["history"]) == pilot_epochs:
            return "completed"
    if (directory / "checkpoint_last.pt").exists():
        return "partial"
    return "empty" if directory.exists() else "missing"


def select_learning_rates(outcomes, pilot_epochs):
    selections = {}
    for method in METHODS:
        rows = [o for o in outcomes if o["method"] == method]
        collapsed = [o["learning_rate"] for o in rows if o.get("constant_prediction")]
        valid = [o for o in rows if o["status"] == "completed" and not o.get("constant_prediction")]
        if not valid:
            selections[method] = {"status": "incomplete", "reason": "no completed nonconstant candidate",
                                  "collapsed_candidates": collapsed, "candidates": rows}
            continue
        best = max(valid, key=lambda o: (o["score"], -o["learning_rate"]))
        ties = [o["learning_rate"] for o in valid if o["score"] == best["score"]]
        selections[method] = {
            "status": "selected", "learning_rate": best["learning_rate"], "metric": best["metric"],
            "score": best["score"], "sample_count": best["sample_count"], "epoch": pilot_epochs,
            "tied_learning_rates": sorted(ties), "tie_rule_applied": len(ties) > 1,
            "uninformative": all(o["score"] == 0 for o in valid),
            "note": ("All candidate scores are zero: the pilot is uninformative and the declared tie rule picked the "
                     "smallest LR; this is not evidence of optimality") if all(o["score"] == 0 for o in valid) else None,
            "invalid_candidates": [o["learning_rate"] for o in rows if o["status"] == "invalid"],
            "collapsed_candidates": collapsed}
    return selections


def write_selected_config(preset_path, learning_rate, target):
    text = Path(preset_path).read_text(encoding="utf-8")
    replaced, count = re.subn(r"(?m)^(\s*learning_rate:\s*)\S+\s*$", rf"\g<1>{learning_rate:g}", text)
    if count != 1:
        raise ValueError(f"Could not locate a unique learning_rate in {preset_path}")
    header = (f"# Selected by the Week 3 five-epoch LR pilot (lr={learning_rate:g}); main runs start from fresh\n"
              "# initialization. Pilot checkpoints are never promoted into study runs.\n")
    Path(target).write_text(header + replaced, encoding="utf-8")
    loaded = load_config(target)
    if loaded.optimizer["learning_rate"] != learning_rate:
        raise ValueError("Selected configuration did not round-trip")
    return digest(loaded.resolved())


def monitor_prediction_counts(model, images, batch_size):
    device = next(model.parameters()).device
    with attack_mode(model), torch.no_grad():
        predictions = torch.cat([model(batch.to(device)).argmax(1).cpu() for batch in images.split(batch_size)])
    return predictions.bincount(minlength=10).tolist()


def pilot_lrs(config_dir, requested_device, output, pilot_epochs=5, resume_suite=False):
    device = resolve_device(requested_device)
    paths, configs = preset_paths(config_dir)
    output = Path(output)
    plan = {"pilot_epochs": pilot_epochs, "device": device, "candidate_learning_rates": list(CANDIDATE_LRS),
            "training_seed": 0, "methods": list(METHODS), "preset_hashes": {m: digest(c.resolved()) for m, c in configs.items()},
            "planned_epochs": configs["clean"].training["epochs"], "l2": configs["clean"].optimizer["l2"],
            "selection": {"clean": "highest full clean-validation correct count at the final pilot epoch",
                          "adversarial": "highest fixed-subset PGD-50 robust correct count at the final pilot epoch",
                          "eligibility": "Finite completed candidates must predict at least two classes on the fixed "
                                         "256-image validation subset at the final pilot epoch",
                          "ties": "smaller initial learning rate",
                          "criteria_difference": "The clean baseline is selected on 5,000-image clean validation "
                                                 "accuracy while adversarial methods use 256-image PGD-50 robust "
                                                 "accuracy; the criteria are deliberately not identical"}}
    suite_file = output / "suite.json"
    if resume_suite:
        if not suite_file.exists():
            raise FileNotFoundError(f"No pilot suite to resume at {output}")
        stored = json.loads(suite_file.read_text())
        if digest(stored["plan"]) != digest(plan):
            raise ValueError("Pilot suite plan differs from the stored suite (presets, epochs or device changed)")
    else:
        write_json(suite_file, {"plan": plan, "status": "running"})
    config = configs["clean"]
    split = load_split(config)
    monitor = load_monitor(config, create=True)
    images, _, _ = monitor_tensors(config, monitor)
    outcomes = []
    for method in METHODS:
        for lr in CANDIDATE_LRS:
            name = candidate_name(method, lr)
            directory = output / "candidates" / name
            state = candidate_state(directory, pilot_epochs)
            if state == "empty":
                orphan = output / "orphaned" / f"{name}-{int(time.time())}"
                orphan.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(directory), str(orphan))
                state = "missing"
            if state in ("missing", "partial"):
                code = run_logged(train_arguments(paths[method], device, "pilot", directory, pilot_epochs, lr,
                                                  resume=state == "partial"), output / "logs" / f"{name}.log")
                if code == NONFINITE_EXIT:
                    state = "invalid"
                elif code:
                    write_json(suite_file, {"plan": plan, "status": "aborted", "failed_candidate": name, "exit_code": code})
                    raise RuntimeError(f"Pilot candidate {name} failed (exit {code}); shared-correctness failures abort the suite")
                else:
                    state = candidate_state(directory, pilot_epochs)
            outcome = {"method": method, "learning_rate": lr, "candidate": name, "status": state, "directory": str(directory)}
            if state == "completed":
                model, payload, trained = load_for_evaluation(directory / "checkpoint_last.pt", split["hash"])
                expected = with_learning_rate(configs[method], lr)
                if trained.resolved() != expected.resolved() or payload["monitor_hash"] != monitor["hash"]:
                    raise ValueError(f"{name}: checkpoint configuration or monitoring subset does not match the pilot")
                counts = monitor_prediction_counts(model.to(device), images, config.monitoring["batch_size"])
                del model
                last = payload["history"][-1]
                metric = "validation_correct" if method == "clean" else "monitor_robust_correct"
                outcome.update(metric=metric, score=last[metric],
                               sample_count=last["validation_samples"] if method == "clean" else last["monitor_samples"],
                               epoch=last["epoch"], validation_accuracy=last["validation_accuracy"],
                               monitor_robust_accuracy=last["monitor_robust_accuracy"],
                               monitor_clean_correct=last["monitor_clean_correct"],
                               monitor_prediction_counts=counts, constant_prediction=max(counts) == len(images),
                               train_cross_entropy=last["train_cross_entropy"],
                               learning_rates_used=[r["learning_rate"] for r in payload["history"]],
                               best_epoch=payload["best"]["epoch"], run_id=payload["run_id"],
                               training_examples=sum(r["train_samples"] for r in payload["history"]))
                if any(rate != lr for rate in outcome["learning_rates_used"]):
                    raise ValueError(f"{name}: LR changed during the pilot; the 20-epoch schedule must not be compressed")
            elif state == "invalid":
                outcome["detail"] = json.loads((directory / "invalid.json").read_text()) if (directory / "invalid.json").exists() else None
            else:
                raise RuntimeError(f"{name}: unexpected candidate state {state}")
            outcomes.append(outcome)
            write_json(output / "candidate_outcomes.json", outcomes)
    selections = select_learning_rates(outcomes, pilot_epochs)
    selected_dir = output / "selected_configs"
    selected_dir.mkdir(exist_ok=True)
    for method, selection in selections.items():
        if selection["status"] == "selected":
            selection["config_path"] = str(selected_dir / f"{method}.yaml")
            selection["config_hash"] = write_selected_config(paths[method], selection["learning_rate"], selection["config_path"])
    write_rows(output / "candidate_outcomes.csv", [{k: v for k, v in o.items() if k != "detail"} for o in outcomes])
    write_rows(output / "selection.csv", [{"method": m, **{k: v for k, v in s.items() if k != "candidates"}}
                                          for m, s in selections.items()])
    per_epoch, initial, measured = {}, {}, {}
    for method in METHODS:
        rows, starts = [], []
        for o in outcomes:
            if o["method"] == method and o["status"] == "completed":
                rows += _ledger(o["directory"])
                start = json.loads((Path(o["directory"]) / "initial_measurement.json").read_text())
                starts.append(start["validation_seconds"] + start["monitoring_seconds"])
        if rows:
            per_epoch[method] = statistics.median(epoch_cost(r) for r in rows)
            initial[method] = statistics.median(starts)
            measured[method] = {"epochs_measured": len(rows), "median_epoch_seconds": per_epoch[method],
                                "median_train_seconds": statistics.median(r["train_seconds"] for r in rows),
                                "median_train_attack_seconds": statistics.median(r["train_attack_seconds"] for r in rows),
                                "median_validation_seconds": statistics.median(r["validation_seconds"] for r in rows),
                                "median_monitoring_seconds": statistics.median(r["monitoring_seconds"] for r in rows),
                                "train_input_gradient_calls_per_epoch": rows[0]["train_input_gradient_calls"],
                                "actual_total_seconds": sum(r["epoch_wall_seconds"] for r in rows)}
    rate = None
    if selections["pgd7"]["status"] == "selected":
        chosen = output / "candidates" / candidate_name("pgd7", selections["pgd7"]["learning_rate"]) / "checkpoint_last.pt"
        rate = three_restart_rate(configs["pgd7"], chosen, device)
    estimate = estimates(per_epoch, initial, rate) if len(per_epoch) == len(METHODS) else None
    complete = all(s["status"] == "selected" for s in selections.values())
    result = {"status": "passed" if complete else "incomplete", "actual_device": device, "plan": plan,
              "candidate_count": len(outcomes), "completed_candidates": sum(o["status"] == "completed" for o in outcomes),
              "invalid_candidates": [o["candidate"] for o in outcomes if o["status"] == "invalid"],
              "training_epochs_completed": sum(o.get("epoch", 0) for o in outcomes if o["status"] == "completed"),
              "outcomes": outcomes, "selections": selections, "measured_costs": measured,
              "three_restart_pgd50": rate, "estimates": estimate,
              "note": "Pilot checkpoints are not promoted into main experiments; main runs start from fresh initialization"}
    write_json(suite_file, {"plan": plan, "status": result["status"]})
    write_json(output / "selection.json", {"selections": selections, "pilot_epochs": pilot_epochs})
    return result
