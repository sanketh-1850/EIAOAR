"""Updated-proposal diagnostics computed afterwards from saved validation evidence.

collapse   Apply the 20-point / two-epoch PGD-50 flag to a saved validation history.
linearity  Measure the first-order residual of the training attack for saved checkpoints.

Neither command trains a model or uses the official test set.
"""

import argparse
import csv
from dataclasses import replace
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

from eiaoar.analysis.reference_gap import MONITOR_ATTACK_SEED, gap_statistics
from eiaoar.attacks import attack_generator, attack_mode, generate_attack
from eiaoar.config import validate_config
from eiaoar.diagnostics import model_hash
from eiaoar.evaluation.pgd import batched
from eiaoar.models import build_model, describe_model
from eiaoar.runtime import digest, resolve_device, seed_everything, write_json
from eiaoar.week4 import file_hash, read_json

COLLAPSE_RULE = {"max_epoch_interval": 2, "min_pgd50_drop_pp": 20}
LINEARITY_FIELDS = ["experiment", "method", "epsilon", "l2", "seed", "epoch", "residual_mean", "residual_median", "residual_p10",
                    "residual_p90", "training_attack_ce_max_difference", "checkpoint_sha256"]


def collapse_flags(history):
    """Return flagged intervals and the largest drop in points over at most two epochs."""
    flags, largest = [], None
    for index, before in enumerate(history):
        for after in history[index + 1:]:
            if not 0 < after["epoch"] - before["epoch"] <= COLLAPSE_RULE["max_epoch_interval"]:
                break
            n = before["monitor_samples"]
            if n <= 0 or n != after["monitor_samples"]:
                raise ValueError("Collapse check requires one monitoring denominator per run")
            lost = before["monitor_robust_correct"] - after["monitor_robust_correct"]
            drop = 100 * lost / n
            largest = drop if largest is None else max(largest, drop)
            if 100 * lost >= COLLAPSE_RULE["min_pgd50_drop_pp"] * n:
                flags.append({"before_epoch": before["epoch"], "after_epoch": after["epoch"], "drop_pp": drop})
    return flags, largest


def collapse_report(history_csv):
    runs = {}
    with Path(history_csv).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            run = runs.setdefault(row["experiment"], {"method": row["method"], "l2": float(row["l2"]),
                                                      "seed": int(row["seed"]), "history": []})
            run["history"].append({k: int(row[k]) for k in ("epoch", "monitor_samples", "monitor_robust_correct")})
    results = []
    for name, run in runs.items():
        if run["method"] == "clean":
            continue
        history = sorted(run.pop("history"), key=lambda row: row["epoch"])
        if [row["epoch"] for row in history] != list(range(1, len(history) + 1)):
            raise ValueError(f"Missing or repeated epochs for {name}")
        flags, largest = collapse_flags(history)
        results.append({"name": name, **run, "epochs": len(history), "flagged_intervals": flags,
                        "largest_drop_pp": largest})
    fgsm = [run for run in results if run["method"] == "fgsm"]
    if not fgsm:
        raise ValueError("The history has no FGSM runs")
    return {"rule": COLLAPSE_RULE, "source_sha256": file_hash(history_csv), "runs": results,
            "flagged_runs": [run["name"] for run in results if run["flagged_intervals"]],
            "eps16_fallback_triggered": not any(run["flagged_intervals"] for run in fgsm),
            "note": "Operational flag from the updated proposal, not a definition of catastrophic overfitting"}


def first_order_residual(model, images, labels, adversarial):
    """Per-image |CE(x+d) - CE(x) - <grad CE(x), d>|, with CE(x+d)."""
    with attack_mode(model), torch.enable_grad():
        x = images.detach().requires_grad_(True)
        clean = F.cross_entropy(model(x), labels, reduction="none")
        gradient, = torch.autograd.grad(clean.sum(), x)
    with attack_mode(model), torch.no_grad():
        attacked = F.cross_entropy(model(adversarial), labels, reduction="none")
    delta = (adversarial - images).detach()
    # Accumulate in double on the CPU because MPS has no float64.
    predicted = (gradient.cpu().double() * delta.cpu().double()).flatten(1).sum(1)
    residual = (attacked.cpu().double() - clean.detach().cpu().double() - predicted).abs()
    if not torch.isfinite(residual).all():
        raise ValueError("Nonfinite first-order residual")
    return residual, attacked.cpu()


def measure_linearity(model, monitor, config):
    """Replay the monitor's own training attack (same seed and batches), then measure its residual."""
    if config.attack["method"] == "clean":
        raise ValueError("Clean training has no training-attack perturbation")
    images, labels, ids = monitor
    if not ids or any(not i.startswith("official_train:") for i in ids):
        raise ValueError("Linearity uses validation images only")
    device = next(model.parameters()).device
    generator = attack_generator(device, MONITOR_ATTACK_SEED)
    residuals, losses = [], []
    for x, y, _ in batched(images, labels, ids, config.monitoring["batch_size"]):
        x, y = x.to(device), y.to(device)
        attack = generate_attack(model, x, y, config, generator)
        residual, loss = first_order_residual(model, x, y, attack.images)
        residuals += residual.tolist()
        losses += loss.tolist()
    return residuals, losses


def restored_config(values):
    """Validate a saved configuration, including the two supplement contracts the core validator excludes."""
    attack = values["attack"]
    contract = (attack["method"], attack["epsilon"], attack["alpha"], attack["steps"], attack["random_start"],
                values["evaluation"]["alpha"])
    stand_in = {("pgd3", 8/255, 4/255, 3, True, 2/255): {"method": "pgd7", "alpha": 2/255, "steps": 7},
                ("fgsm", 16/255, 16/255, 1, False, 4/255): {"epsilon": 8/255, "alpha": 8/255}}.get(contract)
    if stand_in is None:
        return validate_config(values)
    # Every other field must still satisfy the core protocol.
    core = validate_config({**values, "attack": {**attack, **stand_in},
                            "evaluation": {**values["evaluation"], "alpha": 2/255}})
    return replace(core, attack=dict(attack), evaluation=dict(values["evaluation"]))


def load_model(path, config, payload, split_hash):
    """Rebuild a checkpoint's model with the same identity checks as load_for_evaluation."""
    if digest(config.resolved()) != payload["config_hash"]:
        raise ValueError(f"Checkpoint training configuration hash mismatch: {path}")
    if payload["manifest_hash"] != split_hash:
        raise ValueError(f"Checkpoint/split manifest mismatch: {path}")
    model = build_model(config)
    if payload["architecture"] != describe_model(model):
        raise ValueError(f"Checkpoint architecture mismatch: {path}")
    model.load_state_dict(payload["model_state"], strict=True)
    if model_hash(model) != payload["model_hash"]:
        raise ValueError(f"Checkpoint model hash mismatch: {path}")
    return model


def find_checkpoints(experiment_dirs, evidence_dir):
    """Yield (name, checkpoint, saved monitor record) for original run directories or an extracted archive."""
    for directory in experiment_dirs:
        paths = sorted((directory / "checkpoints").glob("epoch_*.pt"))
        if not paths:
            raise ValueError(f"No epoch checkpoints in {directory}")
        for path in paths:
            yield directory.name, path, directory / "monitoring" / f"{path.stem}.json"
    if evidence_dir:
        selected = read_json(evidence_dir / "frozen" / "manifest.json")["freeze"]["selected"]
        for entry in selected:
            path = evidence_dir / "frozen" / entry["checkpoint"]
            if file_hash(path) != entry["sha256"]:
                raise ValueError(f"Modified checkpoint for {entry['name']}")
            yield (entry["name"], path, evidence_dir / "training_evidence" / entry["name"] / "monitoring"
                   / f"epoch_{entry['epoch']:03d}.json")


def linearity_report(output, requested_device, experiment_dirs=(), evidence_dir=None):
    from eiaoar.data import load_split
    from eiaoar.data.monitoring import load_monitor, monitor_tensors
    from eiaoar.training.monitored import load_payload, write_csv_atomic

    device = resolve_device(requested_device)
    rows = []
    for name, path, record_path in find_checkpoints(experiment_dirs, evidence_dir):
        payload = load_payload(path)
        config = restored_config(payload["config"])
        if config.attack["method"] == "clean":
            continue
        seed_everything(config.randomness["seed"], config.randomness["deterministic"])
        split, manifest = load_split(config), load_monitor(config)
        model = load_model(path, config, payload, split["hash"])
        if payload["monitor_hash"] != manifest["hash"]:
            raise ValueError(f"Monitoring subset mismatch for {path}")
        monitor = monitor_tensors(config, manifest)
        residuals, losses = measure_linearity(model.to(device), monitor, config)
        epoch = payload["completed_epoch"]
        saved = read_json(record_path)["images"]
        if ([row["source_id"] for row in saved] != monitor[2]
                or digest(saved) != payload["history"][epoch - 1]["monitor_artifact_hash"]):
            raise ValueError(f"Saved monitor record does not match {path}")
        difference = max(abs(a - row["training_attack_ce"]) for a, row in zip(losses, saved, strict=True))
        stats = gap_statistics(residuals)
        rows.append({"experiment": name, "method": config.attack["method"],
                     "epsilon": config.attack["epsilon"], "l2": config.optimizer["l2"],
                     "seed": config.randomness["seed"], "epoch": epoch,
                     **{f"residual_{k}": stats[k] for k in ("mean", "median", "p10", "p90")},
                     "training_attack_ce_max_difference": difference, "checkpoint_sha256": file_hash(path)})
        write_json(output / "linearity" / name / f"epoch_{epoch:03d}.json",
                   {"device": str(device), "images": [{"source_id": i, "residual": r} for i, r in zip(monitor[2], residuals)]})
        print(f"{name} epoch {epoch}: mean residual {stats['mean']:.4f}, replay difference {difference:.2e}", flush=True)
    if not rows:
        raise ValueError("No adversarial checkpoints to measure")
    write_csv_atomic(output / "linearity.csv", LINEARITY_FIELDS, rows)
    largest = max(row["training_attack_ce_max_difference"] for row in rows)
    write_json(output / "linearity_summary.json", {
        "status": "passed", "device": str(device), "checkpoints": len(rows), "attack_seed": MONITOR_ATTACK_SEED,
        "max_replay_difference": largest,
        "max_replay_difference_by_method": {m: max(r["training_attack_ce_max_difference"] for r in rows if r["method"] == m)
                                            for m in sorted({r["method"] for r in rows})}, "test_set_used_for_inference": False,
        "note": "The replay difference compares training-attack loss with the saved monitor. Random starts depend on "
                "the device generator, so a large value means the perturbations are not those of the original run."})
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    collapse = commands.add_parser("collapse")
    collapse.add_argument("--history", type=Path, required=True, help="validation_history.csv")
    collapse.add_argument("--output-dir", type=Path, required=True)
    linearity = commands.add_parser("linearity")
    linearity.add_argument("--experiment-dir", type=Path, action="append", default=[],
                           help="Run directory with checkpoints/ and monitoring/ (repeatable, all epochs)")
    linearity.add_argument("--evidence-dir", type=Path, help="Extracted archive evidence (selected epochs only)")
    linearity.add_argument("--device", choices=("cpu", "cuda", "mps", "auto"), default="auto")
    linearity.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "linearity" and not (args.experiment_dir or args.evidence_dir):
        parser.error("linearity needs --experiment-dir or --evidence-dir")
    args.output_dir.mkdir(parents=True)
    if args.command == "collapse":
        report = collapse_report(args.history)
        write_json(args.output_dir / "collapse_flag.json", report)
        print(f"Flagged runs: {report['flagged_runs'] or 'none'}; "
              f"16/255 fallback triggered: {report['eps16_fallback_triggered']}")
    else:
        linearity_report(args.output_dir, args.device, args.experiment_dir, args.evidence_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
