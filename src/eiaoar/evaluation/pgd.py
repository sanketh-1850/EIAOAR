"""PGD-50 empirical reference evaluator with per-image restart aggregation.

PGD-50 is an evaluator only, never a training method, and not a certificate.
"""

from dataclasses import asdict, dataclass
import hashlib
import time

import torch
from torch.nn import functional as F

from eiaoar.attacks import attack_mode, gradient_statistics, project
from eiaoar.runtime import digest, synchronize

CANDIDATE_POLICY = (
    "An image is robustly correct only if it is cleanly correct and every evaluated candidate is "
    "correctly classified: the projected random start, every intermediate iterate (scored by the same "
    "eval-mode forward used for its input gradient) and the final iterate, for every restart. Restart "
    "failures are combined per image (logical OR), never by averaging restart accuracies. The "
    "highest-cross-entropy candidate (clean input included) is tracked separately with its example.")
START_NOISE_ALGORITHM = "sha256('eiaoar-pgd-start:v1:{seed}:{source_id}:{restart}')[:8] -> CPU torch.Generator -> uniform(-eps, eps)"


@dataclass(frozen=True)
class PGDSettings:
    epsilon: float
    alpha: float
    steps: int
    restarts: int
    start_seed: int

    @classmethod
    def from_config(cls, config, restarts):
        if restarts not in (config.evaluation["validation_starts"], config.evaluation["test_restarts"]):
            raise ValueError("PGD-50 restarts must be 1 (monitoring) or 3 (final-evaluation capability)")
        if config.monitoring is None:
            raise ValueError("PGD-50 evaluation requires the Week 3 monitoring section for its start seed")
        return cls(config.attack["epsilon"], config.evaluation["alpha"], config.evaluation["steps"],
                   restarts, config.monitoring["start_seed"])

    def metadata(self):
        return {**asdict(self), "norm": "linf", "loss": "cross_entropy", "targeted": False,
                "step_rule": "x <- Proj_{B_inf(x0, eps) ∩ [0,1]}(x + alpha * sign(grad_x CE))",
                "candidate_policy": CANDIDATE_POLICY, "start_noise": START_NOISE_ALGORITHM,
                "early_stopping": False}


def stable_seed(seed, source_id, restart):
    text = f"eiaoar-pgd-start:v1:{seed}:{source_id}:{restart}".encode()
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "big") & (2**63 - 1)


def start_noise(source_ids, restart, seed, epsilon):
    """Per-image local generators: independent of batching, training RNG, and device."""
    noise = []
    for source_id in source_ids:
        generator = torch.Generator().manual_seed(stable_seed(seed, source_id, restart))
        noise.append(torch.empty(3, 32, 32).uniform_(-epsilon, epsilon, generator=generator))
    return torch.stack(noise)


def _check_inputs(model, images, labels, source_ids):
    if torch.is_inference_mode_enabled():
        raise RuntimeError("PGD evaluation needs input gradients and cannot run inside torch.inference_mode()")
    if images.dtype != torch.float32 or images.ndim != 4 or tuple(images.shape[1:]) != (3, 32, 32) or len(images) == 0:
        raise ValueError("PGD inputs must be nonempty float32 [B,3,32,32] images")
    if not torch.isfinite(images).all() or images.min() < 0 or images.max() > 1:
        raise ValueError("PGD inputs must be finite pixels in [0,1]")
    if labels.dtype != torch.int64 or labels.shape != (len(images),) or labels.min() < 0 or labels.max() > 9:
        raise ValueError("PGD labels must be int64 [B] values in 0..9")
    if len(source_ids) != len(images) or len(set(source_ids)) != len(source_ids):
        raise ValueError("PGD inputs need one unique source identifier per image")


def pgd_batch(model, images, labels, source_ids, settings, keep_examples=False, diagnostics=None):
    """Evaluate one batch; returns per-image CPU tensors and the actual input-gradient count."""
    _check_inputs(model, images, labels, source_ids)
    device = next(model.parameters()).device
    original = images.detach().to(device)
    labels = labels.to(device)
    epsilon, alpha = settings.epsilon, settings.alpha
    gradient_calls = 0
    with attack_mode(model):
        with torch.no_grad():
            clean_logits = model(original)
            clean_ce = F.cross_entropy(clean_logits, labels, reduction="none")
        if not torch.isfinite(clean_logits).all() or not torch.isfinite(clean_ce).all():
            raise ValueError("Nonfinite clean logits during PGD evaluation")
        clean_correct = clean_logits.argmax(1) == labels
        max_ce = clean_ce.clone()
        max_example = original.clone()
        final_ce, final_correct, restart_outcomes = [], [], []
        # Index of first failing candidate per image: -1 clean failure, k = restart*(steps+1)+step, else None.
        first_failure = torch.where(clean_correct, torch.full_like(labels, -2), torch.full_like(labels, -1))

        def score(candidate, logits, ce, index):
            nonlocal restart_survived, max_ce, max_example, first_failure
            wrong = logits.argmax(1) != labels
            first_failure = torch.where((first_failure == -2) & wrong, torch.full_like(first_failure, index), first_failure)
            restart_survived = restart_survived & ~wrong
            better = ce > max_ce
            max_ce = torch.where(better, ce, max_ce)
            max_example = torch.where(better[:, None, None, None], candidate, max_example)

        with torch.enable_grad():
            for restart in range(settings.restarts):
                restart_survived = torch.ones_like(clean_correct)
                noise = start_noise(source_ids, restart, settings.start_seed, epsilon).to(device)
                work = project(original + noise, original, epsilon).detach()
                base = restart * (settings.steps + 1)
                for step in range(settings.steps):
                    work = work.detach().requires_grad_(True)
                    logits = model(work)
                    ce = F.cross_entropy(logits, labels, reduction="none")
                    if not torch.isfinite(logits).all() or not torch.isfinite(ce).all():
                        raise ValueError("Nonfinite PGD-50 loss")
                    # Summed per-image losses keep each image's gradient independent of batch size.
                    gradient, = torch.autograd.grad(ce.sum(), work, create_graph=False, retain_graph=False)
                    gradient_calls += 1
                    if not torch.isfinite(gradient).all():
                        raise ValueError("Nonfinite PGD-50 input gradient")
                    if diagnostics is not None:
                        diagnostics.append({"restart": restart, "step": step, "mean_loss": ce.mean().item(),
                                            **gradient_statistics(gradient)})
                    with torch.no_grad():
                        score(work.detach(), logits.detach(), ce.detach(), base + step)
                        work = project(work.detach() + alpha * gradient.sign(), original, epsilon).detach()
                with torch.no_grad():
                    logits = model(work)
                    ce = F.cross_entropy(logits, labels, reduction="none")
                    if not torch.isfinite(logits).all() or not torch.isfinite(ce).all():
                        raise ValueError("Nonfinite PGD-50 final logits")
                    score(work, logits, ce, base + settings.steps)
                    final_ce.append(ce)
                    final_correct.append(logits.argmax(1) == labels)
                    restart_outcomes.append(restart_survived)
                maximum = (work - original).abs().max().item()
                if maximum > epsilon + 1e-6 or work.min() < 0 or work.max() > 1 or not torch.isfinite(work).all():
                    raise ValueError("PGD-50 violated the pixel-space threat model")
        with torch.no_grad():
            max_loss_correct = model(max_example).argmax(1) == labels
    synchronize(device)
    survived = torch.stack(restart_outcomes)
    robust = clean_correct & survived.all(dim=0)
    result = {"clean_correct": clean_correct.cpu(), "clean_ce": clean_ce.cpu(), "robust_correct": robust.cpu(),
              "max_ce": max_ce.cpu(), "max_loss_example_correct": (clean_correct & max_loss_correct).cpu(),
              "final_ce": torch.stack(final_ce).cpu(), "final_correct": torch.stack(final_correct).cpu(),
              "restart_survived": survived.cpu(),
              "first_failure": first_failure.cpu(), "input_gradient_calls": gradient_calls,
              "max_linf": (max_example - original).abs().max().item()}
    if keep_examples:
        result["max_ce_examples"] = max_example.detach().cpu()
    return result


def describe_failure(index, steps):
    if index == -2:
        return None
    if index == -1:
        return "clean"
    restart, step = divmod(int(index), steps + 1)
    return f"restart{restart}:" + ("start" if step == 0 else f"iterate{step}")


def evaluate_pgd(model, batches, expected_ids, settings, subset_name, keep_examples=False):
    """Evaluate ordered batches of (images, labels, ids); never averages restart accuracies."""
    started = time.perf_counter()
    records, batch_calls, batch_sizes, seen, examples = [], [], [], [], []
    for images, labels, ids in batches:
        ids = list(ids)
        if any(not identity.startswith("official_train:") for identity in ids):
            raise ValueError("Week 3 PGD evaluation may not consume official test images")
        result = pgd_batch(model, images, labels, ids, settings, keep_examples)
        if result["input_gradient_calls"] != settings.steps * settings.restarts:
            raise ValueError("PGD-50 input-gradient count mismatch")
        batch_calls.append(result["input_gradient_calls"])
        batch_sizes.append(len(ids))
        seen.extend(ids)
        if keep_examples:
            examples.append(result["max_ce_examples"])
        for i, identity in enumerate(ids):
            records.append({
                "source_id": identity, "label": int(labels[i]),
                "clean_correct": bool(result["clean_correct"][i]), "clean_ce": float(result["clean_ce"][i]),
                "robust_correct": bool(result["robust_correct"][i]), "max_ce": float(result["max_ce"][i]),
                "max_loss_example_correct": bool(result["max_loss_example_correct"][i]),
                "final_ce": [float(x) for x in result["final_ce"][:, i]],
                "final_correct": [bool(x) for x in result["final_correct"][:, i]],
                "first_failure": describe_failure(result["first_failure"][i], settings.steps)})
    if seen != list(expected_ids) or len(set(seen)) != len(seen):
        raise ValueError(f"PGD evaluation membership/order mismatch for {subset_name}")
    n = len(records)
    clean = sum(r["clean_correct"] for r in records)
    robust = sum(r["robust_correct"] for r in records)
    summary = {
        "subset": subset_name, "sample_count": n, "ordered_ids_hash": digest(seen),
        "batch_count": len(batch_calls), "batch_sizes": batch_sizes, "settings": settings.metadata(),
        "clean_correct": clean, "clean_accuracy": clean / n,
        "robust_correct": robust, "robust_accuracy": robust / n,
        "max_loss_selection_robust_correct": sum(r["max_loss_example_correct"] for r in records),
        "mean_clean_ce": sum(r["clean_ce"] for r in records) / n,
        "mean_max_ce": sum(r["max_ce"] for r in records) / n,
        "final_iterate_by_restart": [
            {"restart": k, "mean_final_ce": sum(r["final_ce"][k] for r in records) / n,
             "final_iterate_robust_correct": sum(r["clean_correct"] and r["final_correct"][k] for r in records)}
            for k in range(settings.restarts)],
        "input_gradient_calls": sum(batch_calls), "input_gradient_calls_per_batch": batch_calls,
        "elapsed_seconds": time.perf_counter() - started,
        "aggregation": "per-image OR of failures across restarts and candidates; restart accuracies are never averaged"}
    output = {"summary": summary, "images": records}
    if keep_examples:
        output["max_ce_examples"] = torch.cat(examples)
    return output


def batched(images, labels, ids, batch_size):
    for start in range(0, len(images), batch_size):
        yield images[start:start + batch_size], labels[start:start + batch_size], ids[start:start + batch_size]
