"""Checkpointed clean development baseline with held-out validation."""

from pathlib import Path
import csv
import time
import uuid

import torch

from eiaoar.attacks import attack_generator
from eiaoar.config import require_clean, validate_config
from eiaoar.data import development_loaders, load_split
from eiaoar.diagnostics import model_hash
from eiaoar.evaluation import validate_loader
from eiaoar.models import build_model, describe_model
from eiaoar.runtime import digest, provenance, replace_file, resolve_device, seed_everything, write_json
from eiaoar.training import make_optimizer, make_scheduler, train_step


def save_checkpoint(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    replace_file(temporary, path)


def load_checkpoint(path, config):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    required = {"model_state", "optimizer_state", "scheduler_state", "completed_epoch", "global_step",
                "config", "config_hash", "model_hash", "manifest_hash", "run_id", "validation", "architecture", "provenance"}
    if not isinstance(payload, dict) or not required.issubset(payload):
        raise ValueError("Incomplete or unsupported checkpoint")
    restored = validate_config(payload["config"])
    require_clean(restored)
    if digest(restored.resolved()) != payload["config_hash"] or payload["config_hash"] != digest(config.resolved()):
        raise ValueError("Checkpoint/configuration hash mismatch")
    if payload["manifest_hash"] != load_split(config)["hash"]:
        raise ValueError("Checkpoint/split manifest mismatch")
    model = build_model(config)
    if payload["architecture"] != describe_model(model):
        raise ValueError("Checkpoint architecture mismatch")
    model.load_state_dict(payload["model_state"], strict=True)
    if model_hash(model) != payload["model_hash"]:
        raise ValueError("Checkpoint model hash mismatch")
    if payload["run_id"] != payload["provenance"]["run_id"]:
        raise ValueError("Checkpoint run-ID mismatch")
    return model, payload


def run_epochs(model, optimizer, scheduler, loaders, config, output, context, manifest,
               train_ids, validation_ids):
    """Loop also accepts tiny injected loaders for offline end-to-end tests."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    generator = attack_generator(device, config.randomness["seed"])
    initial = validate_loader(model, loaders["validation"], validation_ids)
    write_json(output / "initial_validation.json", initial)
    best_correct, best_epoch, global_step = -1, None, 0
    records = []
    fields = ["run_id", "epoch", "train_samples", "optimizer_updates", "global_step", "learning_rate", "next_learning_rate",
              "train_cross_entropy", "train_l2_penalty", "train_objective", "train_accuracy",
              "validation_samples", "validation_correct", "validation_accuracy", "validation_cross_entropy",
              "input_gradient_evaluations", "outer_backward_passes", "train_seconds", "validation_seconds",
              "checkpoint_seconds", "peak_allocated_bytes", "peak_reserved_bytes"]
    with (output / "epochs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        handle.flush()
        for epoch in range(1, config.training["epochs"] + 1):
            used_lr = optimizer.param_groups[0]["lr"]
            if device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            seen, samples, correct, steps, gradients, backwards = [], 0, 0, 0, 0, 0
            ce_sum, penalty_sum = 0., 0.
            for batch in loaders["train"]:
                if any(not identity.startswith("official_train:") for identity in batch[2]):
                    raise ValueError("Training may not consume official test images")
                metrics = train_step(model, optimizer, batch, config, generator)
                seen.extend(batch[2])
                samples += metrics.sample_count
                correct += metrics.correct
                steps += metrics.optimizer_updates
                backwards += metrics.outer_backward_passes
                gradients += metrics.input_gradient_evaluations
                ce_sum += metrics.cross_entropy * metrics.sample_count
                penalty_sum += metrics.l2_penalty * metrics.sample_count
            if len(seen) != len(train_ids) or len(set(seen)) != len(seen) or set(seen) != set(train_ids):
                raise ValueError("Training epoch membership/coverage mismatch")
            global_step += steps
            train_seconds = time.perf_counter() - start
            validation_start = time.perf_counter()
            validation = validate_loader(model, loaders["validation"], validation_ids)
            validation_seconds = time.perf_counter() - validation_start
            improved = validation["correct"] > best_correct
            if improved:
                best_correct, best_epoch = validation["correct"], epoch
            scheduler.step()
            payload = {"format_version": 1, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                       "scheduler_state": scheduler.state_dict(), "completed_epoch": epoch, "global_step": global_step,
                       "config": config.resolved(), "config_hash": digest(config.resolved()),
                       "run_id": context["run_id"], "manifest_hash": manifest["hash"],
                       "architecture": describe_model(model), "model_hash": model_hash(model),
                       "validation": validation, "best_correct": best_correct, "best_epoch": best_epoch,
                       "learning_rate_used": used_lr, "next_learning_rate": optimizer.param_groups[0]["lr"],
                       "provenance": context, "purpose": "development_clean_baseline"}
            checkpoint_start = time.perf_counter()
            save_checkpoint(output / "checkpoint_last.pt", payload)
            if improved:
                # Serialize now; never retain a live best-state dictionary across updates.
                save_checkpoint(output / "checkpoint_best.pt", payload)
            record = {"run_id": context["run_id"], "epoch": epoch, "train_samples": samples,
                      "optimizer_updates": steps, "global_step": global_step, "learning_rate": used_lr,
                      "next_learning_rate": optimizer.param_groups[0]["lr"],
                      "train_cross_entropy": ce_sum / samples, "train_l2_penalty": penalty_sum / samples,
                      "train_objective": (ce_sum + penalty_sum) / samples, "train_accuracy": correct / samples,
                      "validation_samples": validation["sample_count"], "validation_correct": validation["correct"],
                      "validation_accuracy": validation["accuracy"], "validation_cross_entropy": validation["cross_entropy"],
                      "input_gradient_evaluations": gradients, "outer_backward_passes": backwards,
                      "train_seconds": train_seconds, "validation_seconds": validation_seconds,
                      "checkpoint_seconds": time.perf_counter() - checkpoint_start,
                      "peak_allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else 0,
                      "peak_reserved_bytes": torch.cuda.max_memory_reserved() if device.type == "cuda" else 0}
            writer.writerow(record)
            handle.flush()
            records.append(record)
            write_json(output / "progress.json", {"status": "in_progress", "completed_epochs": epoch,
                       "best_epoch": best_epoch, "global_step": global_step, "last_metrics": record})
            duration = sum(r["train_seconds"] + r["validation_seconds"] + r["checkpoint_seconds"] for r in records)
            remaining = duration / epoch * (config.training["epochs"] - epoch)
            print(f"Epoch {epoch}/{config.training['epochs']} lr={used_lr:g} train_CE={record['train_cross_entropy']:.4f} "
                  f"val_acc={validation['accuracy']:.4%} train={train_seconds:.1f}s val={validation_seconds:.1f}s ETA={remaining:.0f}s", flush=True)
    result = {"status": "passed", "completed_epochs": len(records), "global_step": global_step,
              "training_examples_processed": sum(r["train_samples"] for r in records),
              "best_epoch": best_epoch, "best_validation_accuracy": best_correct / len(validation_ids),
              "last_validation_accuracy": records[-1]["validation_accuracy"],
              "run_id": context["run_id"], "purpose": "development_clean_baseline", "epochs": records,
              "selection_rule": "Highest clean-validation correct count among completed epochs; earlier epoch wins ties",
              "exact_resume_supported": False}
    write_json(output / "training.json", result)
    write_json(output / "progress.json", {"status": "completed", "completed_epochs": len(records), "global_step": global_step})
    return result


def train_baseline(config, output, requested_device):
    require_clean(config)
    device = resolve_device(requested_device)
    seed_everything(config.randomness["seed"], config.randomness["deterministic"])
    manifest = load_split(config)
    context = provenance(config, purpose="Week 2 development clean baseline; final research settings await pilots", run_id=uuid.uuid4().hex)
    write_json(Path(output) / "provenance.json", context)
    write_json(Path(output) / "split_manifest.json", manifest)
    model = build_model(config).to(device)
    optimizer = make_optimizer(model, config)
    scheduler = make_scheduler(optimizer, config)
    loaders = development_loaders(config, device)
    train_ids = [f"official_train:{i}" for i in manifest["train"]]
    validation_ids = [f"official_train:{i}" for i in manifest["validation"]]
    return run_epochs(model, optimizer, scheduler, loaders, config, output, context, manifest, train_ids, validation_ids)


def validate_checkpoint(config, checkpoint, requested_device):
    require_clean(config)
    device = resolve_device(requested_device)
    seed_everything(config.randomness["seed"], config.randomness["deterministic"])
    model, payload = load_checkpoint(checkpoint, config)
    model.to(device)
    before = model_hash(model)
    loader = development_loaders(config, device)["validation"]
    ids = [f"official_train:{i}" for i in load_split(config)["validation"]]
    result = validate_loader(model, loader, ids)
    if model_hash(model) != before:
        raise ValueError("Clean validation modified checkpoint weights")
    if result["correct"] != payload["validation"]["correct"]:
        raise ValueError("Reloaded checkpoint validation differs from the recorded correct count")
    # Independently exercise a CPU load on a fixed validation batch.
    cpu_model, _ = load_checkpoint(checkpoint, config)
    batch = next(iter(development_loaders(config, "cpu", batch_size=4, workers=0)["validation"]))
    cpu_model.eval()
    with torch.inference_mode():
        outputs = cpu_model(batch[0])
    if not torch.isfinite(outputs).all() or outputs.shape != (4, 10):
        raise ValueError("CPU checkpoint inference failed")
    return {"status": "passed", "checkpoint": str(checkpoint), "run_id": payload["run_id"],
            "completed_epoch": payload["completed_epoch"], "actual_device": device,
            "validation": result, "recorded_validation": payload["validation"],
            "model_hash": before, "cpu_inference": "passed"}
