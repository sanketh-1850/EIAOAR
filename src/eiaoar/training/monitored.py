"""Monitored four-method training with state-complete epoch-boundary resume.

Checkpoint history is the authoritative record of completed epochs; CSV files are derived
from it and rebuilt after every commit, so an interrupted write never duplicates rows.
"""

from datetime import datetime, timezone
from pathlib import Path
import csv
import filecmp
import json
import random
import shutil
import time
import uuid

import numpy as np
import torch

from eiaoar.attacks import attack_generator
from eiaoar.analysis.reference_gap import measure_reference_gap
from eiaoar.config import require_monitoring, validate_config
from eiaoar.data import IndexedImages, load_split, make_loader
from eiaoar.data.monitoring import load_monitor, monitor_tensors, validation_loader
from eiaoar.diagnostics import model_hash
from eiaoar.evaluation import validate_loader
from eiaoar.evaluation.pgd import PGDSettings, batched, evaluate_pgd
from eiaoar.models import build_model, describe_model
from eiaoar.runtime import (digest, peak_memory, provenance, replace_file, reset_peak_memory, resolve_device,
                            seed_everything, synchronize, write_json)
from eiaoar.training import NonfiniteTrainingError, make_optimizer, make_scheduler, train_step
from eiaoar.training.baseline import save_checkpoint

CHECKPOINT_FORMAT = 2
PURPOSES = ("profiling", "verification", "pilot", "experiment")
PARTIAL_EVERY = 25
EPOCH_FIELDS = ["run_id", "epoch", "learning_rate", "next_learning_rate", "train_samples", "optimizer_updates",
                "global_step", "train_cross_entropy", "train_l2_penalty", "train_objective", "train_accuracy",
                "train_input_gradient_calls", "outer_backward_calls", "validation_samples", "validation_correct",
                "validation_accuracy", "validation_cross_entropy", "monitor_samples", "monitor_clean_correct",
                "monitor_robust_correct", "monitor_robust_accuracy", "monitor_max_loss_selection_robust_correct",
                "monitor_mean_max_ce", "monitor_input_gradient_calls", "selection_metric", "selection_score",
                "is_best", "monitor_artifact", "monitor_artifact_hash"]
COST_FIELDS = ["run_id", "attempt_id", "epoch", "device", "train_examples", "optimizer_updates",
               "train_input_gradient_calls", "outer_backward_calls", "train_attack_seconds", "train_outer_seconds",
               "train_loader_and_overhead_seconds", "train_seconds", "validation_examples", "validation_seconds",
               "monitor_examples", "monitor_input_gradient_calls", "monitoring_seconds", "checkpoint_logging_seconds",
               "epoch_wall_seconds", "peak_allocated_bytes", "peak_reserved_bytes"]
EXPERIMENT_EPOCH_FIELDS = EPOCH_FIELDS + ["monitor_training_attack_correct", "reference_loss_gap_mean",
                                         "reference_loss_gap_median", "reference_loss_gap_p10",
                                         "reference_loss_gap_p90", "reference_loss_gap_negative_count"]
EXPERIMENT_COST_FIELDS = COST_FIELDS + ["monitor_training_attack_input_gradient_calls", "monitor_training_attack_seconds"]


def selection_metric(method):
    return "validation_correct" if method == "clean" else "monitor_robust_correct"


# ---------------------------------------------------------------- RNG state

def capture_rng(attack_gen, loaders):
    key_state = np.random.get_state()
    state = {"python": random.getstate(),
             "numpy": {"name": key_state[0], "key": torch.from_numpy(key_state[1].astype(np.int64)),
                       "pos": int(key_state[2]), "has_gauss": int(key_state[3]), "cached_gaussian": float(key_state[4])},
             "torch_cpu": torch.get_rng_state(),
             "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
             "torch_mps": torch.mps.get_rng_state() if torch.backends.mps.is_available() else None,
             "attack_generator": attack_gen.get_state(),
             "loader_generators": {name: loader.generator.get_state() for name, loader in loaders.items()
                                   if getattr(loader, "generator", None) is not None}}
    return state


def restore_rng(state, attack_gen, loaders):
    random.setstate(state["python"])
    numpy = state["numpy"]
    np.random.set_state((numpy["name"], numpy["key"].numpy().astype(np.uint32), numpy["pos"],
                         numpy["has_gauss"], numpy["cached_gaussian"]))
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"]:
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    if state["torch_mps"] is not None and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state["torch_mps"])
    attack_gen.set_state(state["attack_generator"])
    expected = {name for name, loader in loaders.items() if getattr(loader, "generator", None) is not None}
    if set(state["loader_generators"]) != expected:
        raise ValueError("Checkpoint loader-generator states do not match the constructed loaders")
    for name, value in state["loader_generators"].items():
        loaders[name].generator.set_state(value)


# --------------------------------------------------------- checkpoint I/O

def environment_identity(device):
    import sys
    return {"torch": str(torch.__version__), "device_type": torch.device(device).type,
            "python": f"{sys.version_info.major}.{sys.version_info.minor}"}


def hardware(device):
    import os
    import platform
    kind = torch.device(device).type
    name = {"cuda": lambda: torch.cuda.get_device_name(), "mps": lambda: "Apple Metal Performance Shaders",
            "cpu": lambda: platform.processor() or platform.machine()}[kind]()
    return {"device_type": kind, "device_name": name, "platform": platform.platform(),
            "machine": platform.machine(), "cpu_count": os.cpu_count(), "torch_threads": torch.get_num_threads()}


def source_identity(context):
    return digest(context["source_hashes"])


def load_payload(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("Unsupported checkpoint")
    return payload


def validate_resume(payload, config, purpose, data_limits, device, stop_epoch):
    if payload.get("format_version") != CHECKPOINT_FORMAT:
        raise ValueError("Checkpoint is not a Week 3 state-complete checkpoint; legacy checkpoints are "
                         "evaluation-only and not exactly resumable")
    if payload["purpose"] != purpose:
        raise ValueError(f"Resume purpose mismatch: checkpoint {payload['purpose']!r}, requested {purpose!r}")
    restored = validate_config(payload["config"])
    if digest(restored.resolved()) != payload["config_hash"] or payload["config_hash"] != digest(config.resolved()):
        raise ValueError("Resume requires the full saved training configuration to match")
    if payload["data_limits"] != data_limits:
        raise ValueError("Resume data limits differ from the checkpoint")
    if payload["manifest_hash"] != load_split(config)["hash"] or payload["monitor_hash"] != load_monitor(config)["hash"]:
        raise ValueError("Checkpoint split/monitoring manifest mismatch")
    current = provenance(config)
    if payload["source_hash"] != source_identity(current):
        raise ValueError("Source files changed since this checkpoint; exact resume is unsupported across code versions")
    if payload["environment"] != environment_identity(device):
        raise ValueError(f"Environment mismatch for resume: {payload['environment']} vs {environment_identity(device)}")
    if not payload["completed_epoch"] <= stop_epoch <= config.training["epochs"]:
        raise ValueError("Resume stop epoch must be between the completed epoch and the planned epoch count")


def restore_model_state(model, optimizer, scheduler, payload):
    model.load_state_dict(payload["model_state"], strict=True)
    if model_hash(model) != payload["model_hash"]:
        raise ValueError("Checkpoint model hash mismatch")
    optimizer.load_state_dict(payload["optimizer_state"])
    scheduler.load_state_dict(payload["scheduler_state"])


# ------------------------------------------------------------ derived files

def write_csv_atomic(path, fields, rows):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    replace_file(temporary, path)


def read_cost_ledger(output):
    path = Path(output) / "costs.jsonl"
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # A torn final line from an abrupt stop is not a committed record.
    return rows


def append_cost(output, record, fields=COST_FIELDS):
    with (Path(output) / "costs.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
        handle.flush()
    write_csv_atomic(Path(output) / "costs.csv", fields, read_cost_ledger(output))


def archive_path(output, epoch):
    return Path(output) / "checkpoints" / f"epoch_{epoch:03d}.pt"


def epoch_cost_path(output, epoch):
    return Path(output) / "epoch_costs" / f"epoch_{epoch:03d}.json"


def copy_checkpoint(source, target):
    temporary = target.with_suffix(".pt.tmp")
    shutil.copyfile(source, temporary)
    replace_file(temporary, target)


def recover_directory(output, payload, attempt_id):
    """Preserve orphaned partial artifacts, repair best checkpoint, and flag interrupted attempts."""
    output = Path(output)
    completed = payload["completed_epoch"]
    experiment = payload["purpose"] == "experiment"
    orphan_dir = output / "orphaned" / attempt_id
    moved = []

    def orphan(path):
        target = orphan_dir / (path.relative_to(output) if experiment else path.name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(target))
        moved.append(str(target.relative_to(output)))

    folders = [output / "monitoring"]
    if experiment:
        folders += [output / "checkpoints", output / "epoch_costs"]
    for folder in folders:
        for path in sorted(folder.glob("epoch_*")):
            if path.suffix in (".json", ".pt") and int(path.stem.split("_")[1]) > completed:
                orphan(path)
    for folder in [output, *folders, output / "attempts"]:
        for path in folder.glob("*.tmp"):
            orphan(path)
    best_path = output / "checkpoint_best.pt"
    best_epoch = payload["best"]["epoch"]
    if experiment:
        best_archive = archive_path(output, best_epoch)
        if not best_path.exists() or not filecmp.cmp(best_archive, best_path, shallow=False):
            if best_path.exists():
                orphan(best_path)
            copy_checkpoint(best_archive, best_path)
        ledger = [json.loads(epoch_cost_path(output, epoch).read_text(encoding="utf-8"))
                  for epoch in range(1, completed + 1)]
    elif not best_path.exists() or load_payload(best_path).get("completed_epoch") != best_epoch:
        if best_epoch == completed:
            if best_path.exists():
                orphan(best_path)
            copy_checkpoint(output / "checkpoint_last.pt", best_path)
        else:
            raise ValueError("Best checkpoint is inconsistent with the committed history and cannot be rebuilt")
    write_csv_atomic(output / "epochs.csv", EXPERIMENT_EPOCH_FIELDS if experiment else EPOCH_FIELDS, payload["history"])
    if not experiment:
        ledger = [row for row in read_cost_ledger(output) if row["epoch"] <= completed]
    temporary = output / "costs.jsonl.tmp"
    temporary.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in ledger), encoding="utf-8")
    replace_file(temporary, output / "costs.jsonl")
    write_csv_atomic(output / "costs.csv", EXPERIMENT_COST_FIELDS if experiment else COST_FIELDS, ledger)
    interrupted = []
    for path in sorted((output / "attempts").glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["status"] == "running":
            record.update(status="interrupted",
                          note="Abrupt termination; work after the last recorded batch is unknown and the partial "
                               "epoch was replayed from the last committed checkpoint")
            write_json(path, record)
            interrupted.append(record["attempt_id"])
    return {"orphaned": moved, "interrupted_attempts": interrupted, "resumed_after_epoch": completed}


# ------------------------------------------------------------- the run loop

def measure(model, loaders, monitor, config, settings, validation_ids, device):
    synchronize(device)
    started = time.perf_counter()
    validation = validate_loader(model, loaders["validation"], validation_ids)
    synchronize(device)
    validation_seconds = time.perf_counter() - started
    images, labels, ids = monitor
    started = time.perf_counter()
    monitored = evaluate_pgd(model, batched(images, labels, ids, config.monitoring["batch_size"]), ids, settings, "monitor")
    synchronize(device)
    return validation, validation_seconds, monitored, time.perf_counter() - started


def run_monitored(model, optimizer, scheduler, loaders, monitor, config, output, context, run, resume_payload=None):
    """``run`` holds purpose, stop_epoch, data_limits, train_ids, validation_ids, split/monitor hashes."""
    output = Path(output)
    (output / "monitoring").mkdir(parents=True, exist_ok=True)
    (output / "attempts").mkdir(parents=True, exist_ok=True)
    experiment = run["purpose"] == "experiment"
    if experiment:
        (output / "checkpoints").mkdir(exist_ok=True)
        (output / "epoch_costs").mkdir(exist_ok=True)
    epoch_fields = EXPERIMENT_EPOCH_FIELDS if experiment else EPOCH_FIELDS
    cost_fields = EXPERIMENT_COST_FIELDS if experiment else COST_FIELDS
    device = next(model.parameters()).device
    method = config.attack["method"]
    metric = selection_metric(method)
    settings = PGDSettings.from_config(config, config.evaluation["validation_starts"])
    attack_gen = attack_generator(device, config.randomness["seed"])
    attempt_id = uuid.uuid4().hex
    attempt_path = output / "attempts" / f"{attempt_id}.json"
    attempt = {"attempt_id": attempt_id, "run_id": context["run_id"], "status": "running",
               "started_utc": datetime.now(timezone.utc).isoformat(), "device": str(device),
               "stop_epoch": run["stop_epoch"], "epoch": None, "completed_batches": 0}
    if resume_payload is not None:
        restore_rng(resume_payload["rng"], attack_gen, loaders)
        history = list(resume_payload["history"])
        best = dict(resume_payload["best"])
        global_step = resume_payload["global_step"]
        start_epoch = resume_payload["completed_epoch"]
        attempt["recovery"] = recover_directory(output, resume_payload, attempt_id)
        attempt["resumed_from_epoch"] = start_epoch
    else:
        history, best, global_step, start_epoch = [], {"metric": metric, "score": None, "epoch": None, "sample_count": None}, 0, 0
        validation, vs, monitored, ms = measure(model, loaders, monitor, config, settings, run["validation_ids"], device)
        write_json(output / "initial_measurement.json", {
            "purpose": "Diagnostic reference for the untrained model; excluded from best-checkpoint selection",
            "validation": validation, "monitor": monitored["summary"], "validation_seconds": vs, "monitoring_seconds": ms})
        write_json(output / "monitoring" / "epoch_000.json", monitored)
    write_json(attempt_path, attempt)
    try:
        for epoch in range(start_epoch + 1, run["stop_epoch"] + 1):
            epoch_started = time.perf_counter()
            used_lr = optimizer.param_groups[0]["lr"]
            synchronize(device)
            reset_peak_memory(device)
            started = time.perf_counter()
            seen, totals = [], dict(samples=0, correct=0, updates=0, gradients=0, backwards=0, ce=0., penalty=0.,
                                    attack_seconds=0., outer_seconds=0.)
            attempt.update(epoch=epoch, completed_batches=0)
            for index, batch in enumerate(loaders["train"], 1):
                if any(not identity.startswith("official_train:") for identity in batch[2]):
                    raise ValueError("Training may not consume official test images")
                metrics = train_step(model, optimizer, batch, config, attack_gen)
                seen.extend(batch[2])
                totals["samples"] += metrics.sample_count
                totals["correct"] += metrics.correct
                totals["updates"] += metrics.optimizer_updates
                totals["backwards"] += metrics.outer_backward_passes
                totals["gradients"] += metrics.input_gradient_evaluations
                totals["ce"] += metrics.cross_entropy * metrics.sample_count
                totals["penalty"] += metrics.l2_penalty * metrics.sample_count
                totals["attack_seconds"] += metrics.attack_seconds
                totals["outer_seconds"] += metrics.outer_seconds
                if index % PARTIAL_EVERY == 0:
                    attempt.update(completed_batches=index, partial_examples=totals["samples"],
                                   partial_input_gradient_calls=totals["gradients"])
                    write_json(attempt_path, attempt)
            if len(seen) != len(run["train_ids"]) or len(set(seen)) != len(seen) or set(seen) != set(run["train_ids"]):
                raise ValueError("Training epoch membership/coverage mismatch")
            synchronize(device)
            train_seconds = time.perf_counter() - started
            memory = peak_memory(device)
            global_step += totals["updates"]
            validation, validation_seconds, monitored, monitoring_seconds = measure(
                model, loaders, monitor, config, settings, run["validation_ids"], device)
            if experiment:
                training_attack_seconds = measure_reference_gap(model, monitor, monitored, config)
            logging_started = time.perf_counter()
            artifact = f"monitoring/epoch_{epoch:03d}.json"
            write_json(output / artifact, monitored)
            summary = monitored["summary"]
            score = validation["correct"] if metric == "validation_correct" else summary["robust_correct"]
            improved = best["score"] is None or score > best["score"]
            if improved:
                best = {"metric": metric, "score": score, "epoch": epoch,
                        "sample_count": validation["sample_count"] if metric == "validation_correct" else summary["sample_count"]}
            scheduler.step()
            n = totals["samples"]
            record = {"run_id": context["run_id"], "epoch": epoch, "learning_rate": used_lr,
                      "next_learning_rate": optimizer.param_groups[0]["lr"], "train_samples": n,
                      "optimizer_updates": totals["updates"], "global_step": global_step,
                      "train_cross_entropy": totals["ce"] / n, "train_l2_penalty": totals["penalty"] / n,
                      "train_objective": (totals["ce"] + totals["penalty"]) / n, "train_accuracy": totals["correct"] / n,
                      "train_input_gradient_calls": totals["gradients"], "outer_backward_calls": totals["backwards"],
                      "validation_samples": validation["sample_count"], "validation_correct": validation["correct"],
                      "validation_accuracy": validation["accuracy"], "validation_cross_entropy": validation["cross_entropy"],
                      "monitor_samples": summary["sample_count"], "monitor_clean_correct": summary["clean_correct"],
                      "monitor_robust_correct": summary["robust_correct"], "monitor_robust_accuracy": summary["robust_accuracy"],
                      "monitor_max_loss_selection_robust_correct": summary["max_loss_selection_robust_correct"],
                      "monitor_mean_max_ce": summary["mean_max_ce"],
                      "monitor_input_gradient_calls": summary["input_gradient_calls"],
                      "selection_metric": metric, "selection_score": score, "is_best": improved,
                      "monitor_artifact": artifact, "monitor_artifact_hash": digest(monitored["images"])}
            if experiment:
                attack_monitor = monitored["training_attack"]
                record["monitor_training_attack_correct"] = attack_monitor.get("correct")
                record.update({f"reference_loss_gap_{k}": v for k, v in attack_monitor.get("gap", {}).items()})
            history.append(record)
            payload = {"format_version": CHECKPOINT_FORMAT, "exact_resume_supported": True,
                       "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                       "scheduler_state": scheduler.state_dict(), "completed_epoch": epoch, "global_step": global_step,
                       "best": best, "config": config.resolved(), "config_hash": digest(config.resolved()),
                       "method": method, "purpose": run["purpose"], "run_id": context["run_id"],
                       "attempt_id": attempt_id, "planned_epochs": config.training["epochs"],
                       "stop_epoch": run["stop_epoch"], "data_limits": run["data_limits"],
                       "manifest_hash": run["split_hash"], "monitor_hash": run["monitor_hash"],
                       "source_hash": source_identity(context), "environment": environment_identity(device),
                       "rng": capture_rng(attack_gen, loaders), "history": history,
                       "architecture": describe_model(model), "model_hash": model_hash(model),
                       "validation": validation, "monitor_summary": summary, "provenance": context}
            if experiment:
                archived = archive_path(output, epoch)
                save_checkpoint(archived, payload)
            else:
                save_checkpoint(output / "checkpoint_last.pt", payload)
                if improved:
                    save_checkpoint(output / "checkpoint_best.pt", payload)
            checkpoint_seconds = time.perf_counter() - logging_started
            cost = {"run_id": context["run_id"], "attempt_id": attempt_id, "epoch": epoch, "device": str(device),
                    "train_examples": n, "optimizer_updates": totals["updates"],
                    "train_input_gradient_calls": totals["gradients"], "outer_backward_calls": totals["backwards"],
                    "train_attack_seconds": totals["attack_seconds"], "train_outer_seconds": totals["outer_seconds"],
                    "train_loader_and_overhead_seconds": train_seconds - totals["attack_seconds"] - totals["outer_seconds"],
                    "train_seconds": train_seconds, "validation_examples": validation["sample_count"],
                    "validation_seconds": validation_seconds, "monitor_examples": summary["sample_count"],
                    "monitor_input_gradient_calls": summary["input_gradient_calls"], "monitoring_seconds": monitoring_seconds,
                    "checkpoint_logging_seconds": checkpoint_seconds,
                    "epoch_wall_seconds": time.perf_counter() - epoch_started, **memory}
            if experiment:
                cost.update(monitor_training_attack_input_gradient_calls=attack_monitor["input_gradient_calls"],
                            monitor_training_attack_seconds=training_attack_seconds)
                # Commit only once the archive, per-image diagnostics and epoch cost all exist.
                write_json(epoch_cost_path(output, epoch), cost)
                copy_checkpoint(archived, output / "checkpoint_last.pt")
                if improved:
                    copy_checkpoint(archived, output / "checkpoint_best.pt")
            write_csv_atomic(output / "epochs.csv", epoch_fields, history)
            write_json(output / "progress.json", {"status": "in_progress", "completed_epochs": epoch,
                                                  "stop_epoch": run["stop_epoch"], "best": best, "global_step": global_step})
            if not experiment:
                cost.update(checkpoint_logging_seconds=time.perf_counter() - logging_started,
                            epoch_wall_seconds=time.perf_counter() - epoch_started)
            append_cost(output, cost, cost_fields)
            attempt.update(completed_batches=None, last_committed_epoch=epoch)
            write_json(attempt_path, attempt)
            print(f"[{method} lr={config.optimizer['learning_rate']:g}] epoch {epoch}/{run['stop_epoch']} "
                  f"(planned {config.training['epochs']}) lr={used_lr:g} train_CE={record['train_cross_entropy']:.4f} "
                  f"val_acc={validation['accuracy']:.2%} monitor_PGD50={summary['robust_accuracy']:.2%} "
                  f"train={train_seconds:.1f}s monitor={monitoring_seconds:.1f}s", flush=True)
    except NonfiniteTrainingError as error:
        attempt.update(status="invalid_nonfinite", error=str(error), ended_utc=datetime.now(timezone.utc).isoformat())
        write_json(attempt_path, attempt)
        raise
    except BaseException as error:
        attempt.update(status="failed", error=f"{type(error).__name__}: {error}", ended_utc=datetime.now(timezone.utc).isoformat())
        write_json(attempt_path, attempt)
        raise
    finished = len(history) == config.training["epochs"]
    attempt.update(status="completed", ended_utc=datetime.now(timezone.utc).isoformat())
    write_json(attempt_path, attempt)
    attempts = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((output / "attempts").glob("*.json"))]
    result = {"status": "passed", "run_status": "completed" if finished else "stopped_at_requested_epoch",
              "method": method, "purpose": run["purpose"], "run_id": context["run_id"],
              "learning_rate": config.optimizer["learning_rate"], "planned_epochs": config.training["epochs"],
              "stop_epoch": run["stop_epoch"], "completed_epochs": len(history), "global_step": global_step,
              "training_examples_processed": sum(r["train_samples"] for r in history),
              "data_limits": run["data_limits"], "best": best,
              "selection_rule": f"Highest {metric} among completed training epochs; earlier epoch wins ties; "
                                "the untrained initial measurement is diagnostic only",
              "selected_checkpoint": {"file": "checkpoint_best.pt", "epoch": best["epoch"], "metric": metric,
                                      "role": "checkpoint designated for later frozen evaluation"},
              "last_checkpoint": {"file": "checkpoint_last.pt", "epoch": len(history)},
              "hardware": hardware(device),
              "history": history, "attempts": attempts, "exact_resume_supported": True,
              "lr_schedule": "MultiStepLR over the planned epochs; stopping early never rescales milestones"}
    write_json(output / "training.json", result)
    write_json(output / "progress.json", {"status": result["run_status"], "completed_epochs": len(history),
                                          "stop_epoch": run["stop_epoch"], "best": best, "global_step": global_step})
    return result


def build_loaders(config, device, train_limit=None, validation_limit=None):
    from torchvision.datasets import CIFAR10
    split = load_split(config)
    base = CIFAR10(str(config.data_root), train=True, download=False)
    train_indices = split["train"] if train_limit is None else split["train"][:train_limit]
    train = make_loader(IndexedImages(base, train_indices, training=True), config, True, device)
    validation, validation_ids = validation_loader(config, device, validation_limit)
    return {"train": train, "validation": validation}, [f"official_train:{i}" for i in train_indices], validation_ids


def train_monitored(config, output, requested_device, purpose, stop_epoch=None, resume=False,
                    train_limit=None, validation_limit=None):
    require_monitoring(config)
    if purpose not in PURPOSES:
        raise ValueError(f"purpose must be one of {PURPOSES}")
    if (train_limit is not None or validation_limit is not None) and purpose != "verification":
        raise ValueError("Data limits are allowed only for verification runs")
    stop = config.training["epochs"] if stop_epoch is None else stop_epoch
    if not 1 <= stop <= config.training["epochs"]:
        raise ValueError("stop epoch must be within the planned schedule")
    device = resolve_device(requested_device)
    output = Path(output)
    limits = {"train": train_limit, "validation": validation_limit}
    payload = None
    if resume:
        if not (output / "checkpoint_last.pt").exists():
            raise FileNotFoundError(f"No committed checkpoint to resume in {output}")
        payload = load_payload(output / "checkpoint_last.pt")
        validate_resume(payload, config, purpose, limits, device, stop)
    seed_everything(config.randomness["seed"], config.randomness["deterministic"])
    split = load_split(config)
    monitor = load_monitor(config, create=True)
    loaders, train_ids, validation_ids = build_loaders(config, device, train_limit, validation_limit)
    model = build_model(config).to(device)
    optimizer = make_optimizer(model, config)
    scheduler = make_scheduler(optimizer, config)
    if payload is not None:
        restore_model_state(model, optimizer, scheduler, payload)
        context = payload["provenance"]
    else:
        context = provenance(config, purpose=f"Week 3 monitored training ({purpose})", run_id=uuid.uuid4().hex)
        write_json(output / "provenance.json", context)
        write_json(output / "split_manifest.json", split)
        write_json(output / "monitor_manifest.json", monitor)
    run = {"purpose": purpose, "stop_epoch": stop, "data_limits": limits, "train_ids": train_ids,
           "validation_ids": validation_ids, "split_hash": split["hash"], "monitor_hash": monitor["hash"]}
    return run_monitored(model, optimizer, scheduler, loaders, monitor_tensors(config, monitor), config, output,
                         context, run, payload)


def load_for_evaluation(path, split_hash):
    """Reconstruct any Week 2 (v1) or Week 3 (v2) checkpoint from its own stored training configuration."""
    payload = load_payload(path)
    for key in ("model_state", "config", "config_hash", "model_hash", "manifest_hash", "architecture", "run_id"):
        if key not in payload:
            raise ValueError(f"Checkpoint missing {key}")
    config = validate_config(payload["config"])
    if digest(config.resolved()) != payload["config_hash"]:
        raise ValueError("Checkpoint training configuration hash mismatch")
    if payload["manifest_hash"] != split_hash:
        raise ValueError("Checkpoint/split manifest mismatch")
    model = build_model(config)
    if payload["architecture"] != describe_model(model):
        raise ValueError("Checkpoint architecture mismatch")
    model.load_state_dict(payload["model_state"], strict=True)
    if model_hash(model) != payload["model_hash"]:
        raise ValueError("Checkpoint model hash mismatch")
    return model, payload, config
