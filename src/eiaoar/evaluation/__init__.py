"""Clean validation; PGD-50 evaluation lives in eiaoar.evaluation.pgd."""

import torch
from torch.nn import functional as F

from eiaoar.data import validate_batch


def validate_loader(model, loader, expected_ids):
    modes = [(module, module.training) for module in model.modules()]
    device = next(model.parameters()).device
    correct, samples, loss_sum = 0, 0, 0.
    seen = []
    try:
        model.eval()
        with torch.inference_mode():
            for batch in loader:
                validate_batch(batch)
                images, labels, ids = batch
                if any(not identity.startswith("official_train:") for identity in ids):
                    raise ValueError("Clean development validation may not consume official test images")
                images, labels = images.to(device), labels.to(device)
                logits = model(images)
                loss = F.cross_entropy(logits, labels, reduction="sum")
                if not torch.isfinite(logits).all() or not torch.isfinite(loss):
                    raise ValueError("Nonfinite clean-validation output")
                loss_sum += loss.item()
                correct += (logits.argmax(1) == labels).sum().item()
                samples += len(images)
                seen.extend(ids)
    finally:
        for module, training in modes:
            module.training = training
    if not samples or seen != list(expected_ids) or len(set(seen)) != len(seen):
        raise ValueError("Validation membership/order/coverage mismatch")
    return {"sample_count": samples, "correct": correct, "accuracy": correct / samples,
            "cross_entropy": loss_sum / samples}
