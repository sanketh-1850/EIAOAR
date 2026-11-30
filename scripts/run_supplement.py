"""Train and score the validation-selected CIFAR-10 supplement on CUDA."""

import argparse
import csv
from dataclasses import replace
from datetime import datetime, timezone
import math
from pathlib import Path
from statistics import mean, stdev
import sys
import time
import traceback

from eiaoar.config import PROJECT_ROOT, load_config
from eiaoar.runtime import digest, provenance, seed_everything, write_json
from eiaoar.week4 import campaign_lock, file_hash, read_json
from eiaoar.week6 import FREEZE

PILOT_RATES = (.01, .05, .10)
CORE_FILES = ("frozen/manifest.json", "final_test/evaluation.json", "main_comparison.csv",
              "validation_history.csv", "final_test_metrics.csv", "monitor_manifest.json", "split_manifest.json")
EPOCHS = 20
PILOT_EPOCHS = 5
METRIC = "monitor_robust_correct"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def save_csv(path, rows):
    from eiaoar.training.monitored import write_csv_atomic

    write_csv_atomic(path, list(rows[0]), rows)


def supplemental_config(baseline, method, seed, rate):
    """Derive one of the supplement's two fixed contracts from the audited baseline."""
    require(baseline.model["name"] == "small_cnn_v3" and baseline.training["epochs"] == EPOCHS
            and baseline.loader["batch_size"] == 128 and baseline.optimizer["l2"] == .0005
            and baseline.randomness["deterministic"] is True, "Unexpected core baseline settings")
    if method == "pgd3":
        require(baseline.attack["method"] == "pgd7" and seed == 0 and rate in PILOT_RATES,
                "PGD-3 uses the PGD-7 base, seed 0 and one of the fixed pilot rates")
        attack = {**baseline.attack, "method": "pgd3", "steps": 3, "alpha": 4/255}
        evaluation = baseline.evaluation
    elif method == "fgsm16":
        require(baseline.attack["method"] == "fgsm" and seed in (0, 1, 2) and rate == .05,
                "FGSM at 16/255 uses the matched FGSM learning rate and seeds 0–2")
        attack = {**baseline.attack, "epsilon": 16/255, "alpha": 16/255}
        evaluation = {**baseline.evaluation, "alpha": 4/255}
    else:
        raise ValueError(f"Unexpected supplement method {method}")
    return replace(baseline, attack=attack, evaluation=evaluation, randomness={**baseline.randomness, "seed": seed},
                   optimizer={**baseline.optimizer, "learning_rate": rate})


def drop_screen(history):
    """Apply the proposal's absolute drop rule to post-epoch measurements."""
    require([int(r["epoch"]) for r in history] == list(range(1, EPOCHS + 1)), "Incomplete epoch history")
    require(all(int(r["monitor_samples"]) == 256 and 0 <= int(r[METRIC]) <= 256 for r in history),
            "Drop screening requires counts on the fixed 256-image monitor")
    windows = []
    for i, before in enumerate(history):
        for after in history[i+1:i+3]:
            start, end = int(before[METRIC]), int(after[METRIC])
            windows.append({"start_epoch": int(before["epoch"]), "end_epoch": int(after["epoch"]),
                            "start_correct": start, "end_correct": end, "drop_pp": 100 * (start - end) / 256})
    highest = max(int(r[METRIC]) for r in history)
    return {"windows_checked": len(windows), "largest_drop": max(windows, key=lambda r: r["drop_pp"]),
            "peak_robust_accuracy": highest / 256, "twenty_point_drop_possible_from_peak": highest >= 52,
            "flags": [row for row in windows if row["drop_pp"] >= 20]}


def check_core(core):
    from collections import defaultdict

    sealed = read_json(core / "frozen" / "manifest.json")
    state = read_json(core / "final_test" / "evaluation.json")
    require(sealed["digest"] == digest(sealed["freeze"]) == state["freeze_digest"] == FREEZE
            and state["status"] == "passed" and len(sealed["freeze"]["selected"]) == 12,
            "The original frozen study must be complete and sealed")
    groups = defaultdict(list)
    for row in csv_rows(core / "validation_history.csv"):
        if row["method"] in ("fgsm", "rfgsm"):
            groups[row["experiment"]].append(row)
    screens = {name: drop_screen(rows) for name, rows in groups.items()}
    vanilla = [result for name, result in screens.items() if name.startswith("fgsm_")]
    require(len(vanilla) == 6 and len(screens) == 9 and all(not row["flags"] for row in vanilla),
            "The current proposal fallback requires six unflagged core FGSM runs")
    return sealed["freeze"], screens, {name: file_hash(core / name) for name in CORE_FILES}


def restore_checkpoint(path, config, split, monitor, source_hash):
    from eiaoar.diagnostics import model_hash
    from eiaoar.models import build_model, describe_model
    from eiaoar.training.monitored import load_payload

    payload = load_payload(path)
    require(payload["config"] == config.resolved() and payload["config_hash"] == digest(config.resolved())
            and payload["manifest_hash"] == split["hash"] and payload["monitor_hash"] == monitor["hash"]
            and payload["source_hash"] == source_hash, f"Checkpoint protocol mismatch: {path}")
    model = build_model(config)
    require(describe_model(model) == payload["architecture"], f"Changed architecture: {path}")
    model.load_state_dict(payload["model_state"], strict=True)
    require(model_hash(model) == payload["model_hash"], f"Changed checkpoint tensors: {path}")
    return model, payload


def smoke(configs):
    import torch

    from eiaoar.attacks import attack_generator, generate_attack
    from eiaoar.diagnostics import model_hash
    from eiaoar.evaluation.frozen import score_batch
    from eiaoar.evaluation.pgd import PGDSettings
    from eiaoar.models import build_model
    from eiaoar.training import make_optimizer, train_step

    seed_everything(0)
    results = []
    for config in configs:
        model = build_model(config).cuda()
        initial = model_hash(model)
        x = torch.rand(4, 3, 32, 32, device="cuda")
        y = torch.tensor([0, 1, 2, 3], device="cuda")
        ids = [f"official_train:{i}" for i in range(4)]
        attack = generate_attack(model, x, y, config, attack_generator("cuda", 0))
        require(attack.input_gradient_evaluations == config.attack["steps"] and model_hash(model) == initial
                and all(p.grad is None for p in model.parameters()), "Supplement attack check failed")
        settings = PGDSettings.from_config(config, 3)
        scored = score_batch(model, (x, y, ids), ids, settings)
        require(scored["input_gradient_calls"] == 150 and model_hash(model) == initial,
                "Supplement evaluator check failed")
        metrics = train_step(model, make_optimizer(model, config), (x, y, ids), config, attack_generator("cuda", 0))
        require(metrics.input_gradient_evaluations == config.attack["steps"] and metrics.optimizer_updates == 1
                and model_hash(model) != initial, "Supplement optimizer check failed")
        results.append({"status": "passed", "attack": config.attack, "evaluation": settings.metadata(),
                        "train_input_gradients": metrics.input_gradient_evaluations, "evaluation_input_gradients": 150})
    return results


def train(config, directory, purpose, stop, split, monitor, source_hash):
    import torch

    from eiaoar.data.monitoring import monitor_tensors
    from eiaoar.training import make_optimizer, make_scheduler
    from eiaoar.training.monitored import (CHECKPOINT_FORMAT, build_loaders, environment_identity, restore_model_state,
                                          run_monitored, train_monitored)

    directory.mkdir(parents=True, exist_ok=True)
    status_path = directory / "training.json"
    checkpoint = directory / "checkpoint_last.pt"
    if status_path.exists() and read_json(status_path)["completed_epochs"] == stop:
        result = read_json(status_path)
    elif checkpoint.is_file():
        model, payload = restore_checkpoint(checkpoint, config, split, monitor, source_hash)
        require(payload["format_version"] == CHECKPOINT_FORMAT and payload["purpose"] == purpose
                and payload["environment"] == environment_identity("cuda") and payload["stop_epoch"] == stop
                and payload["data_limits"] == {"train": None, "validation": None}
                and 1 <= payload["completed_epoch"] <= stop, "Incompatible supplementary resume checkpoint")
        seed_everything(config.randomness["seed"], config.randomness["deterministic"])
        loaders, train_ids, validation_ids = build_loaders(config, "cuda")
        model = model.cuda()
        optimizer, scheduler = make_optimizer(model, config), None
        scheduler = make_scheduler(optimizer, config)
        restore_model_state(model, optimizer, scheduler, payload)
        run = {"purpose": purpose, "stop_epoch": stop, "data_limits": payload["data_limits"], "train_ids": train_ids,
               "validation_ids": validation_ids, "split_hash": split["hash"], "monitor_hash": monitor["hash"]}
        result = run_monitored(model, optimizer, scheduler, loaders, monitor_tensors(config, monitor),
                               config, directory, payload["provenance"], run, payload)
        del model, optimizer, scheduler, loaders, payload
    else:
        result = train_monitored(config, directory, "cuda", purpose, stop_epoch=stop)
    _, last = restore_checkpoint(checkpoint, config, split, monitor, source_hash)
    history = result["history"]
    require(result["status"] == "passed" and result["completed_epochs"] == last["completed_epoch"] == stop
            and last["history"] == history and last["purpose"] == purpose
            and [row["epoch"] for row in history] == list(range(1, stop+1)),
            f"Missing completed epochs: {directory}")
    for row in history:
        require(row["train_samples"] == 45000 and row["validation_samples"] == 5000 and row["monitor_samples"] == 256
                and row["optimizer_updates"] == row["outer_backward_calls"] == 352
                and row["train_input_gradient_calls"] == config.attack["steps"] * 352
                and row["monitor_input_gradient_calls"] == 100
                and math.isclose(row["learning_rate"], config.optimizer["learning_rate"] *
                                 (.1 ** (int(row["epoch"] > 10) + int(row["epoch"] > 15)))),
                f"Unexpected training, validation, gradient budget or schedule in {directory}, epoch {row['epoch']}")
    torch.cuda.empty_cache()
    return result


def pilots(output, base, split, monitor, tensors, source_hash):
    from eiaoar.training import NonfiniteTrainingError
    from eiaoar.week3 import monitor_prediction_counts

    rows = []
    for rate in PILOT_RATES:
        config = supplemental_config(base, "pgd3", 0, rate)
        directory = output / "pilots" / f"pgd3_lr{rate:g}"
        print(f"PGD-3 LR pilot: {rate:g}", flush=True)
        try:
            run = train(config, directory, "pilot", PILOT_EPOCHS, split, monitor, source_hash)
            model, _ = restore_checkpoint(directory / "checkpoint_last.pt", config, split, monitor, source_hash)
            counts = monitor_prediction_counts(model.cuda(), tensors[0], 128)
            row = {"learning_rate": rate, "status": "constant_prediction" if max(counts) == 256 else "valid",
                   "epoch": PILOT_EPOCHS, "robust_correct": run["history"][-1][METRIC],
                   "robust_accuracy": run["history"][-1]["monitor_robust_accuracy"], "monitor_images": 256,
                   "prediction_counts": counts, "run_id": run["run_id"], "error": ""}
        except NonfiniteTrainingError as error:
            row = {"learning_rate": rate, "status": "invalid_nonfinite", "epoch": None, "robust_correct": None,
                   "robust_accuracy": None, "monitor_images": 256, "prediction_counts": [], "run_id": "", "error": str(error)}
            write_json(directory / "invalid.json", row)
        rows.append(row)
        save_csv(output / "results" / "pgd3_lr_pilots.csv", rows)
    valid = [row for row in rows if row["status"] == "valid"]
    require(valid, "Every PGD-3 pilot was nonfinite or constant")
    best = max(valid, key=lambda row: (row["robust_correct"], -row["learning_rate"]))
    write_json(output / "pilot_selection.json", {"rule": "Epoch 5 monitored robust count, smaller LR wins ties",
                                                  "selected": best, "candidates": rows})
    return best["learning_rate"]


def validate_16_evaluator(output, configs, experiments, split, monitor, tensors, source_hash):
    from eiaoar.diagnostics import model_hash
    from eiaoar.evaluation.pgd import PGDSettings, batched, evaluate_pgd
    from eiaoar.training.monitored import archive_path

    images, labels, ids = tensors
    rows = []
    for name in configs:
        if not name.startswith("fgsm16"):
            continue
        run = experiments[name]
        screen = drop_screen(run["history"])
        epochs = {5, 10, run["best"]["epoch"], EPOCHS}
        epochs.update(epoch for flag in screen["flags"] for epoch in (flag["start_epoch"], flag["end_epoch"]))
        for epoch in sorted(epochs):
            path = archive_path(output / "experiments" / name, epoch)
            model, payload = restore_checkpoint(path, configs[name], split, monitor, source_hash)
            require(payload["completed_epoch"] == epoch, f"Wrong checkpoint epoch: {path}")
            model = model.cuda()
            counts = {}
            for alpha in (2, 4):
                for steps in (50, 100):
                    settings = PGDSettings(16/255, alpha/255, steps, 3, 596)
                    result = evaluate_pgd(model, batched(images, labels, ids, 128), ids, settings, "validation_monitor")
                    stats = result["summary"]
                    require(stats["input_gradient_calls"] == 2 * steps * 3
                            and stats["sample_count"] == 256 and model_hash(model) == payload["model_hash"],
                            f"Invalid validation evaluator check: {name}, epoch {epoch}")
                    counts[alpha, steps] = stats["robust_correct"]
                    write_json(output / "validation_evaluator" / name / f"epoch_{epoch:03d}_pgd{steps}_a{alpha}.json", result)
                    rows.append({"experiment": name, "epoch": epoch, "alpha_over_255": alpha, "steps": steps, "restarts": 3,
                                 "robust_correct": stats["robust_correct"], "robust_accuracy": stats["robust_accuracy"],
                                 "mean_max_ce": stats["mean_max_ce"], "gradient_calls": stats["input_gradient_calls"],
                                 "seconds": stats["elapsed_seconds"]})
                require(counts[alpha, 100] <= counts[alpha, 50], "Extended PGD lost a detected adversarial failure")
            print(f"16/255 evaluator check {name}, epoch {epoch}: {counts}", flush=True)
    save_csv(output / "results" / "fgsm16_evaluator_validation.csv", rows)
    pooled = {alpha: sum(row["robust_correct"] for row in rows if row["alpha_over_255"] == alpha and row["steps"] == 50)
              for alpha in (2, 4)}
    chosen = min(pooled, key=lambda alpha: (pooled[alpha], -alpha))
    deltas = [r["robust_correct"] - next(p["robust_correct"] for p in rows if p["experiment"] == r["experiment"]
              and p["epoch"] == r["epoch"] and p["alpha_over_255"] == chosen and p["steps"] == 100)
              for r in rows if r["alpha_over_255"] == chosen and r["steps"] == 50]
    return {"chosen_alpha_over_255": chosen, "monitor_alpha_over_255": 4, "checkpoint_count": len(deltas),
            "pooled_pgd50_robust_correct": {str(k): v for k, v in pooled.items()},
            "pgd100_additional_failures_by_checkpoint": deltas,
            "maximum_pgd100_reduction_pp": 100 * max(deltas) / 256}


def freeze(output, campaign, configs, experiments, evaluator, split, monitor):
    from eiaoar.evaluation.frozen import FINAL_SETTINGS
    from eiaoar.training.monitored import archive_path, copy_checkpoint

    directory = output / "frozen"
    manifest = directory / "manifest.json"
    selected = []
    source_hash = campaign["source_hash"]
    for name, config in configs.items():
        run = experiments[name]
        best = max(run["history"], key=lambda row: (row[METRIC], -row["epoch"]))
        path = output / "experiments" / name
        best_path = path / "checkpoint_best.pt"
        _, payload = restore_checkpoint(best_path, config, split, monitor, source_hash)
        sha = file_hash(best_path)
        require((run["best"]["epoch"], run["best"]["score"]) == (best["epoch"], best[METRIC])
                and payload["history"] == run["history"][:best["epoch"]]
                and sha == file_hash(archive_path(path, best["epoch"])), f"Invalid validation selection: {name}")
        settings = FINAL_SETTINGS if name == "pgd3_s0" else replace(
            FINAL_SETTINGS, epsilon=16/255, alpha=evaluator["chosen_alpha_over_255"]/255)
        checkpoint = directory / "checkpoints" / f"{name}.pt"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        if not manifest.exists() and not checkpoint.exists():
            copy_checkpoint(best_path, checkpoint)
        require(file_hash(checkpoint) == sha, f"Frozen checkpoint changed: {name}")
        selected.append({"name": name, "epoch": best["epoch"], "monitor_robust_correct": best[METRIC],
                         "monitor_robust_accuracy": best["monitor_robust_accuracy"], "run_id": run["run_id"],
                         "config": config.resolved(), "config_hash": digest(config.resolved()), "sha256": sha,
                         "checkpoint": checkpoint.relative_to(output).as_posix(), "test_settings": settings.metadata()})
    body = {"campaign_digest": digest(campaign), "core_freeze_digest": FREEZE, "split_hash": split["hash"],
            "monitor_hash": monitor["hash"], "evaluator_validation": evaluator, "selected": selected}
    envelope = {"freeze": body, "digest": digest(body)}
    if manifest.exists():
        require(read_json(manifest) == envelope, "Supplement freeze has changed")
    else:
        write_json(manifest, envelope)
    return envelope


def score_test(output, sealed, configs, split, monitor, campaign):
    from torchvision.datasets import CIFAR10

    from eiaoar.data import IndexedImages
    from eiaoar.evaluation.frozen import (TEST_COUNT, TEST_SOURCE, BatchProtocol, evaluate_missing, load_batches,
                                         summarize_batches, test_dataset_identity)
    from eiaoar.evaluation.pgd import PGDSettings

    config = configs["pgd3_s0"]
    require(test_dataset_identity(config) == campaign["test_dataset_identity"], "Official test source changed")
    dataset = CIFAR10(str(config.data_root), train=False, download=False)
    require(len(dataset) == TEST_COUNT, "Official test image count changed")
    dataset_view = IndexedImages(dataset, range(TEST_COUNT), training=False, source=TEST_SOURCE)
    metrics = {}
    started = time.perf_counter()
    for entry in sealed["freeze"]["selected"]:
        name, params = entry["name"], entry["test_settings"]
        settings = PGDSettings(**{k: params[k] for k in ("epsilon", "alpha", "steps", "restarts", "start_seed")})
        protocol = BatchProtocol(sealed["digest"], entry["sha256"], TEST_SOURCE, dataset.targets, settings=settings,
                                 evaluator_source_hash=campaign["evaluator_source_hash"])
        directory = output / "final_test" / name
        directory.mkdir(parents=True, exist_ok=True)
        batches = load_batches(directory, protocol)
        print(f"Supplement official test {name}: {len(batches)}/{protocol.batch_count} batches already scored", flush=True)
        if len(batches) < protocol.batch_count:
            path = output / entry["checkpoint"]
            require(file_hash(path) == entry["sha256"], f"Changed frozen checkpoint: {name}")
            model, payload = restore_checkpoint(path, configs[name], split, monitor, campaign["source_hash"])
            require(payload["run_id"] == entry["run_id"] and payload["completed_epoch"] == entry["epoch"],
                    f"Frozen checkpoint has the wrong run or epoch: {name}")
            evaluate_missing(model.cuda(), dataset_view, configs[name], directory, protocol, batches, "cuda")
            del model
        metrics[name] = summarize_batches(batches, protocol)
        require(metrics[name]["ordered_ids_hash"] == campaign["test_dataset_identity"]["ordered_ids_hash"],
                f"Official test IDs differ: {name}")
    write_json(output / "final_test" / "evaluation.json",
               {"status": "passed", "freeze_digest": sealed["digest"], "checkpoint_count": len(metrics),
                "evaluator_source_hash": campaign["evaluator_source_hash"], "invocation_seconds": time.perf_counter()-started,
                "metrics": metrics})
    return metrics


def report(output, core, configs, experiments, sealed, metrics, screens):
    from eiaoar.training.monitored import read_cost_ledger

    destination = output / "results"
    rows, histories = [], []
    for entry in sealed["freeze"]["selected"]:
        name, settings = entry["name"], entry["test_settings"]
        config = configs[name]
        costs = read_cost_ledger(output / "experiments" / name)
        timing = {key: sum(row[key] for row in costs) for key in
                  ("train_seconds", "validation_seconds", "monitoring_seconds", "monitor_training_attack_seconds",
                   "epoch_wall_seconds", "train_input_gradient_calls", "optimizer_updates")}
        value = metrics[name]
        rows.append({"name": name, "method": config.attack["method"], "seed": config.randomness["seed"],
                     "epsilon": settings["epsilon"], "training_alpha": config.attack["alpha"],
                     "training_steps": config.attack["steps"], "learning_rate": config.optimizer["learning_rate"],
                     "selected_epoch": entry["epoch"], "monitor_robust_accuracy": entry["monitor_robust_accuracy"],
                     "test_alpha": settings["alpha"], "test_steps": 50, "test_restarts": 3,
                     **timing, **{f"test_{k}": value[k] for k in ("sample_count", "clean_correct", "robust_correct",
                         "clean_accuracy", "robust_accuracy", "input_gradient_calls", "scoring_seconds")}})
        histories.extend({"experiment": name, "epsilon": settings["epsilon"], "seed": config.randomness["seed"], **row}
                         for row in experiments[name]["history"])
    save_csv(destination / "supplemental_test_metrics.csv", rows)
    save_csv(destination / "fgsm_16_255_results.csv", rows[1:])
    save_csv(destination / "validation_history.csv", histories)
    original = csv_rows(core / "main_comparison.csv")
    compare = [{"study": "core", "method": v["method"], "steps": {"clean": 0, "fgsm": 1, "rfgsm": 1, "pgd7": 7}[v["method"]],
                "selected_epoch": v["epoch"], **{k: v[k] for k in
                ("learning_rate", "test_clean_accuracy", "test_robust_accuracy", "train_input_gradient_calls", "train_seconds")}}
               for v in original]
    r = rows[0]
    compare.append({"study": "supplement", "steps": 3, **{k: r[k] for k in compare[0] if k not in ("study", "steps")}})
    save_csv(destination / "pgd3_comparison_8_255.csv", sorted(compare, key=lambda r: int(r["steps"])))
    new_screens = {name: drop_screen(run["history"]) for name, run in experiments.items() if name.startswith("fgsm16")}
    write_json(destination / "collapse_screen.json", {"rule": {"min_drop_pp": 20, "max_epoch_interval": 2},
               "core_8_255": screens, "supplement_16_255": new_screens})
    robust = [r["test_robust_accuracy"] for r in rows[1:]]
    write_json(destination / "summary.json", {"status": "passed", "original_freeze_digest": FREEZE,
               "supplement_freeze_digest": sealed["digest"], "pgd3": rows[0], "fgsm16": rows[1:],
               "fgsm16_mean_robust_accuracy": mean(robust), "fgsm16_sample_sd_robust_accuracy": stdev(robust),
               "fgsm16_flagged_runs": [name for name, info in new_screens.items() if info["flags"]],
               "fgsm16_floor_limited_runs": [name for name, info in new_screens.items()
                                            if not info["twenty_point_drop_possible_from_peak"]],
               "evaluator_validation": sealed["freeze"]["evaluator_validation"],
               "test_model_image_pairs": sum(row["test_sample_count"] for row in rows),
               "reporting": "Previously proposed supplemental experiments run after the core holdout results were known. "
                            "All selections used validation. The 16/255 scores use a separate threat model."})
    return rows


def run(core, output):
    from eiaoar.data import load_split
    from eiaoar.data.monitoring import load_monitor, monitor_tensors
    from eiaoar.evaluation.frozen import test_dataset_identity
    from eiaoar.training.monitored import hardware, source_identity

    seed_everything(0)
    frozen, screens, checksums = check_core(core)
    fcfg = core / "frozen" / "configs"
    base = {k: load_config(fcfg / f"{k}_default_s0.yaml") for k in ("fgsm", "pgd7")}
    identities = {row["name"]: row["config_hash"] for row in frozen["selected"]}
    require(all(digest(config.resolved()) == identities[f"{name}_default_s0"] for name, config in base.items()),
            "Core baseline configurations changed")
    split, monitor = load_split(base["fgsm"]), load_monitor(base["fgsm"])
    require((split["hash"], monitor["hash"]) == (frozen["split_hash"], frozen["monitor_hash"])
            and test_dataset_identity(base["fgsm"]) == frozen["test_dataset"], "Dataset or split differs from core")
    source_hash = source_identity(provenance(base["fgsm"]))
    script_hash = file_hash(Path(__file__))
    campaign = {"hardware": hardware("cuda"), "source_hash": source_hash, "runner_sha256": script_hash,
                "evaluator_source_hash": digest({"core_source": source_hash, "runner_sha256": script_hash}),
                "core_evidence": str(core), "core_file_hashes": checksums, "core_freeze_digest": FREEZE,
                "split_hash": split["hash"], "monitor_hash": monitor["hash"], "test_dataset_identity": frozen["test_dataset"],
                "epochs": EPOCHS, "pilot_epochs": PILOT_EPOCHS, "pgd3_lr_grid": list(PILOT_RATES),
                "fgsm16_lr": .05, "fgsm16_seeds": [0, 1, 2], "fgsm16_monitor_alpha": 4/255,
                "fgsm16_test_alpha_rule": "Lowest pooled PGD-50 true-correct count at alpha 2/255 or 4/255 on validation "
                                          "epochs 5, 10, the validation winner, 20, and flagged endpoints. Use alpha 4/255 on a tie.",
                "checkpoint_rule": "Maximize the fixed per-epoch validation PGD-50 robust count. Earlier epoch wins ties."}
    plan = output / "campaign.json"
    if plan.exists():
        require(read_json(plan) == campaign, "Resume requires the same supplemental source, configuration and evidence")
    else:
        write_json(plan, campaign)
        write_json(output / "split_manifest.json", split)
        write_json(output / "monitor_manifest.json", monitor)
    (output / "results").mkdir(exist_ok=True)
    if not (output / "verification.json").is_file():
        checked = smoke([supplemental_config(base["pgd7"], "pgd3", 0, .05),
                         supplemental_config(base["fgsm"], "fgsm16", 0, .05)])
        write_json(output / "verification.json", {"status": "passed", "synthetic_cuda_checks": checked})
    tensors = monitor_tensors(base["fgsm"], monitor)
    chosen = pilots(output, base["pgd7"], split, monitor, tensors, source_hash)
    print(f"PGD-3 selected LR {chosen:g}. Training the four full runs.", flush=True)
    configs = {"pgd3_s0": supplemental_config(base["pgd7"], "pgd3", 0, chosen)}
    configs.update({f"fgsm16_s{seed}": supplemental_config(base["fgsm"], "fgsm16", seed, .05) for seed in (0, 1, 2)})
    experiments = {}
    for name, config in configs.items():
        print(f"Full training: {name}", flush=True)
        write_json(output / "configs" / f"{name}.json", config.resolved())
        experiments[name] = train(config, output / "experiments" / name, "experiment", EPOCHS, split, monitor, source_hash)
    evaluator_path = output / "evaluator_selection.json"
    if evaluator_path.is_file():
        evaluator = read_json(evaluator_path)
    else:
        evaluator = validate_16_evaluator(output, configs, experiments, split, monitor, tensors, source_hash)
        write_json(evaluator_path, evaluator)
    sealed = freeze(output, campaign, configs, experiments, evaluator, split, monitor)
    print(f"Frozen supplement {sealed['digest']}. Starting official scoring.", flush=True)
    metrics = score_test(output, sealed, configs, split, monitor, campaign)
    require(all(file_hash(core / name) == sha for name, sha in checksums.items()), "Core evidence changed during supplement")
    return report(output, core, configs, experiments, sealed, metrics, screens)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-evidence", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Continue an interrupted run from committed evidence")
    args = parser.parse_args()
    core, output = args.core_evidence.resolve(), args.output_dir.resolve()
    require(output.is_relative_to(PROJECT_ROOT / "runs") and output != PROJECT_ROOT / "runs"
            and not output.is_relative_to(core) and not core.is_relative_to(output),
            "Choose a separate directory under the repository's runs folder")
    if args.resume:
        require((output / "campaign.json").is_file(), "No supplementary campaign to resume")
    else:
        output.mkdir(parents=True)
    started = time.perf_counter()
    with campaign_lock(output):
        state_path = output / "status.json"
        status = {"status": "running", "started_utc": datetime.now(timezone.utc).isoformat()}
        write_json(state_path, status)
        try:
            run(core, output)
            status["status"] = "passed"
        except BaseException as error:
            status.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                          error=str(error), traceback=traceback.format_exc())
            raise
        finally:
            status["seconds"] = time.perf_counter() - started
            write_json(state_path, status)
    print(f"Supplement complete: {output / 'results'}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
