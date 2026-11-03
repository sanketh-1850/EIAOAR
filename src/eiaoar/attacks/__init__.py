"""Untargeted pixel-space attacks with isolated input gradients."""

from contextlib import contextmanager
from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F


@dataclass
class AttackResult:
    images: torch.Tensor
    input_gradient_evaluations: int
    max_linf: float
    pixel_min: float
    pixel_max: float


def project(candidate, original, epsilon):
    if not math.isfinite(epsilon) or epsilon < 0:
        raise ValueError("Projection epsilon must be finite and nonnegative")
    lower = (original - epsilon).clamp(0, 1)
    upper = (original + epsilon).clamp(0, 1)
    return torch.maximum(torch.minimum(candidate, upper), lower)


@contextmanager
def attack_mode(model):
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        yield
    finally:
        for module, training in modes:
            module.training = training


def attack_generator(device, training_seed):
    return torch.Generator(device=device).manual_seed((training_seed + 10000) % 2**32)


def gradient_statistics(gradient):
    """Per-step input-gradient diagnostics computed from an already available gradient."""
    gradient = gradient.detach()
    flat = (gradient.cpu() if gradient.device.type == "mps" else gradient).flatten(1).double()
    return {"l1_mean": flat.abs().sum(1).mean().item(), "l2_mean": flat.norm(dim=1).mean().item(),
            "linf_mean": flat.abs().amax(1).mean().item(),
            "zero_fraction": (flat == 0).double().mean().item(),
            "all_zero_images": int((flat == 0).all(1).sum().item())}


def generate_attack(model, images, labels, config, generator=None, diagnostics=None):
    """Construct an approximate inner maximizer; never update model weights.

    Passing a list as ``diagnostics`` appends per-step gradient statistics; ordinary training passes None.
    """
    if torch.is_inference_mode_enabled():
        raise RuntimeError("Input attacks cannot run inside torch.inference_mode(); use torch.no_grad() if needed")
    if images.dtype != torch.float32 or images.ndim != 4 or tuple(images.shape[1:]) != (3, 32, 32) or len(images) == 0:
        raise ValueError("Attack inputs must be nonempty float32 [B,3,32,32] images")
    if not torch.isfinite(images).all() or images.min() < 0 or images.max() > 1:
        raise ValueError("Attack inputs must be finite pixels in [0,1]")
    if labels.dtype != torch.int64 or labels.shape != (len(images),) or labels.device != images.device or labels.min() < 0 or labels.max() > 9:
        raise ValueError("Attack labels must be device-matched int64 [B] values in 0..9")
    original = images.detach()
    method = config.attack["method"]
    epsilon = config.attack["epsilon"]
    if method == "clean":
        return AttackResult(original, 0, 0., original.min().item(), original.max().item())
    if config.attack["random_start"] and generator is None:
        raise ValueError("Random-start attacks require an explicit generator")
    work = original.clone()
    if config.attack["random_start"]:
        perturbation = torch.empty_like(work).uniform_(-epsilon, epsilon, generator=generator)
        work = project(work + perturbation, original, epsilon).detach()
    count = 0
    with attack_mode(model), torch.enable_grad():
        for _ in range(config.attack["steps"]):
            work = work.detach().requires_grad_(True)
            loss = F.cross_entropy(model(work), labels)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite attack loss")
            gradient, = torch.autograd.grad(loss, work, create_graph=False, retain_graph=False)
            count += 1
            if not torch.isfinite(gradient).all():
                raise ValueError("Nonfinite attack input gradient")
            if diagnostics is not None:
                diagnostics.append({"step": count, "loss": loss.item(), **gradient_statistics(gradient)})
            with torch.no_grad():
                work = project(work + config.attack["alpha"] * gradient.sign(), original, epsilon).detach()
    maximum = (work - original).abs().max().item()
    low, high = work.min().item(), work.max().item()
    if not torch.isfinite(work).all() or maximum > epsilon + 1e-6 or low < 0 or high > 1:
        raise ValueError("Attack violated the pixel-space threat model")
    return AttackResult(work.detach(), count, maximum, low, high)
