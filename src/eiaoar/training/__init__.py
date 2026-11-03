"""Shared clean/adversarial outer SGD step and regularization policy."""

from dataclasses import dataclass
import math
import time

import torch
from torch.nn import functional as F

from eiaoar.attacks import generate_attack
from eiaoar.data import validate_batch


def make_optimizer(model, config):
    import torch
    weights, biases = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (biases if name.endswith("bias") else weights).append(parameter)
    return torch.optim.SGD([
        {"params": weights, "weight_decay": config.optimizer["l2"]},
        {"params": biases, "weight_decay": 0.},
    ], lr=config.optimizer["learning_rate"], momentum=config.optimizer["momentum"])


def make_scheduler(optimizer, config):
    milestones = [math.ceil(part * config.training["epochs"]) for part in config.training["lr_milestones"]]
    return torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=config.training["lr_factor"])


@dataclass
class StepMetrics:
    cross_entropy: float
    l2_penalty: float
    objective: float
    correct: int
    sample_count: int
    input_gradient_evaluations: int
    outer_backward_passes: int
    optimizer_updates: int
    compute_seconds: float


def train_step(model, optimizer, batch, config, generator):
    validate_batch(batch)
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    images, labels, _ = batch
    images = images.to(device, non_blocking=device.type == "cuda")
    labels = labels.to(device, non_blocking=device.type == "cuda")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    attacked = generate_attack(model, images, labels, config, generator)
    logits = model(attacked.images)
    loss = F.cross_entropy(logits, labels)
    if not torch.isfinite(logits).all() or not torch.isfinite(loss):
        raise ValueError("Nonfinite outer logits/loss")
    # This is a logged objective component only. SGD applies its gradient once.
    with torch.no_grad():
        penalty = config.optimizer["l2"] / 2 * sum(
            p.double().square().sum().item() for name, p in model.named_parameters()
            if p.requires_grad and not name.endswith("bias"))
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.requires_grad]
    if any(g is None or not torch.isfinite(g).all() for g in gradients):
        raise ValueError("Missing or nonfinite outer gradient")
    optimizer.step()
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Nonfinite weights after outer update")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return StepMetrics(loss.item(), penalty, loss.item() + penalty,
                       (logits.argmax(1) == labels).sum().item(), len(images),
                       attacked.input_gradient_evaluations, 1, 1, time.perf_counter() - started)
