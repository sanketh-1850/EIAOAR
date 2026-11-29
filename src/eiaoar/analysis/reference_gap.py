"""Compare the training attack with the PGD-50 reference on the same validation images."""

import time

import numpy as np
import torch
from torch.nn import functional as F

from eiaoar.attacks import attack_generator, attack_mode, generate_attack
from eiaoar.evaluation.pgd import batched
from eiaoar.runtime import synchronize

MONITOR_ATTACK_SEED = 597


def gap_statistics(values):
    gaps = np.asarray(values, dtype=np.float64)
    if gaps.ndim != 1 or not gaps.size or not np.isfinite(gaps).all():
        raise ValueError("Reference-loss gaps must be a nonempty vector of finite values")
    p10, median, p90 = np.percentile(gaps, [10, 50, 90])
    return {"mean": float(gaps.mean()), "median": float(median), "p10": float(p10), "p90": float(p90),
            "negative_count": int(np.count_nonzero(gaps < 0))}


def measure_reference_gap(model, monitor, pgd, config):
    """Add per-image training-attack outcomes to a completed PGD-50 monitor record."""
    images, labels, ids = monitor
    records = pgd["images"]
    if not len(images) == len(labels) == len(ids) or not ids or len(set(ids)) != len(ids) or any(
            not i.startswith("official_train:") for i in ids):
        raise ValueError("Reference-loss comparison requires unique validation source IDs")
    if [(row["source_id"], row["label"]) for row in records] != list(zip(ids, labels.tolist())):
        raise ValueError("Training-attack and PGD-50 validation IDs or labels differ")
    method = config.attack["method"]
    if method == "clean":
        pgd["training_attack"] = {"status": "not_applicable", "input_gradient_calls": 0}
        return 0.

    device = next(model.parameters()).device
    synchronize(device)
    started = time.perf_counter()
    generator = attack_generator(device, MONITOR_ATTACK_SEED)
    offset, gradient_calls = 0, 0
    for x, y, batch_ids in batched(images, labels, ids, config.monitoring["batch_size"]):
        x, y = x.to(device), y.to(device)
        attack = generate_attack(model, x, y, config, generator)
        if attack.input_gradient_evaluations != config.attack["steps"]:
            raise ValueError("Training-attack monitoring gradient count mismatch")
        gradient_calls += attack.input_gradient_evaluations
        with attack_mode(model), torch.no_grad():
            logits = model(attack.images)
            ce = F.cross_entropy(logits, y, reduction="none")
            if not torch.isfinite(ce).all() or not torch.isfinite(logits).all():
                raise ValueError("Nonfinite training-attack monitoring output")
            correct = (logits.argmax(1) == y).tolist()
        for row, loss, is_correct in zip(records[offset:offset + len(batch_ids)], ce.tolist(), correct):
            row.update(training_attack_ce=loss, training_attack_correct=row["clean_correct"] and is_correct,
                       reference_loss_gap=row["max_ce"] - loss)
        offset += len(batch_ids)

    pgd["training_attack"] = {
        "status": "measured", "settings": {**config.attack, "seed": MONITOR_ATTACK_SEED,
                                            "generator": "attack_generator(device, seed)"},
        "input_gradient_calls": gradient_calls,
        "correct": sum(row["training_attack_correct"] for row in records),
        "gap": gap_statistics([row["reference_loss_gap"] for row in records]),
    }
    synchronize(device)
    return time.perf_counter() - started
