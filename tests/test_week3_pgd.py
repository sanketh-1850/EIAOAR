import hashlib

import pytest
import torch
from torch import nn

import eiaoar.evaluation.pgd as pgd
from eiaoar.config import PROJECT_ROOT, load_config
from eiaoar.evaluation.pgd import PGDSettings, batched, evaluate_pgd, pgd_batch, stable_seed, start_noise
from eiaoar.week2_diagnostics import assert_unchanged, snapshot


@pytest.fixture
def week3():
    return load_config(PROJECT_ROOT / "configs" / "week3" / "pgd7.yaml")


def settings(week3, restarts=1):
    return PGDSettings.from_config(week3, restarts)


def toy(seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Flatten(), nn.Linear(3072, 10))


def ids(n, offset=0):
    return [f"official_train:{i + offset}" for i in range(n)]


def test_settings_follow_fixed_protocol(week3):
    s = settings(week3, 3)
    assert (s.epsilon, s.alpha, s.steps, s.restarts, s.start_seed) == (8/255, 2/255, 50, 3, 596)
    with pytest.raises(ValueError, match="restarts"):
        PGDSettings.from_config(week3, 2)


@pytest.mark.parametrize("restarts", [1, 3])
def test_exact_gradient_counts_and_final_scoring(week3, monkeypatch, restarts):
    calls = []
    real = torch.autograd.grad
    def counted(*args, **kwargs):
        calls.append(1)
        assert kwargs["create_graph"] is False
        return real(*args, **kwargs)
    monkeypatch.setattr(torch.autograd, "grad", counted)
    model = toy()
    x, y = torch.rand(5, 3, 32, 32), torch.randint(0, 10, (5,))
    result = pgd_batch(model, x, y, ids(5), settings(week3, restarts))
    assert len(calls) == result["input_gradient_calls"] == 50 * restarts
    assert result["final_ce"].shape == (restarts, 5)
    # Final iterate is scored: independently recompute restart 0 by hand.
    work = pgd.project(x + start_noise(ids(5), 0, 596, 8/255), x, 8/255)
    for _ in range(50):
        work = work.detach().requires_grad_(True)
        g, = real(nn.functional.cross_entropy(model(work), y, reduction="sum"), work)
        work = pgd.project(work.detach() + 2/255 * g.sign(), x, 8/255)
    with torch.no_grad():
        expected = nn.functional.cross_entropy(model(work), y, reduction="none")
    torch.testing.assert_close(result["final_ce"][0], expected, rtol=1e-5, atol=1e-6)


def test_projection_after_every_update_near_pixel_bounds(week3, monkeypatch):
    x = torch.rand(4, 3, 32, 32)
    x[0], x[1] = 0., 1.
    x[2, :, :16] = 0.001
    x[3, :, :16] = 0.999
    real = pgd.project
    seen = []
    def checked(candidate, original, epsilon):
        result = real(candidate, original, epsilon)
        assert result.min() >= 0 and result.max() <= 1
        assert (result - x).abs().max() <= epsilon + 1e-6
        seen.append(1)
        return result
    monkeypatch.setattr(pgd, "project", checked)
    pgd_batch(toy(), x, torch.zeros(4, dtype=torch.long), ids(4), settings(week3, 3))
    assert len(seen) == 3 * (1 + 50)  # random start + every ascent update, for each restart


def test_no_model_or_input_mutation(week3):
    model = nn.Sequential(nn.BatchNorm2d(3), nn.Dropout(.3), nn.Flatten(), nn.Linear(3072, 10)).train()
    model[0].eval()
    model[3].bias.requires_grad_(False)
    for p in model.parameters():
        p.grad = torch.full_like(p, .5)
    before = snapshot(model)
    x, y = torch.rand(3, 3, 32, 32), torch.tensor([1, 2, 3])
    kept_x, kept_y = x.clone(), y.clone()
    result = pgd_batch(model, x, y, ids(3), settings(week3))
    assert_unchanged(model, before)
    assert torch.equal(x, kept_x) and torch.equal(y, kept_y)
    assert all(torch.isfinite(result[k]).all() for k in ("clean_ce", "max_ce", "final_ce"))


def test_inference_mode_rejected_and_nonfinite_detected(week3):
    x, y = torch.rand(1, 3, 32, 32), torch.zeros(1, dtype=torch.long)
    with torch.inference_mode(), pytest.raises(RuntimeError, match="inference_mode"):
        pgd_batch(toy(), x, y, ids(1), settings(week3))
    class Nan(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.ones(()))
        def forward(self, z):
            out = z.flatten(1)[:, :10] * self.w
            return out * float("nan") if z.requires_grad else out
    with pytest.raises(ValueError, match="Nonfinite PGD-50"):
        pgd_batch(Nan(), x, y, ids(1), settings(week3))


class Scripted(nn.Module):
    """Returns scripted logits per forward call; differentiable but with zero input gradient."""
    def __init__(self, script):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.script, self.calls = script, 0

    def forward(self, x):
        logits = self.script(self.calls).expand(len(x), -1).clone()
        self.calls += 1
        return logits + 0 * x.flatten(1).sum(1, keepdim=True) + self.anchor


def probs_to_logits(p):
    return torch.tensor(p).log()[None]


def test_max_loss_selection_alone_would_miss_a_misclassification(week3):
    misclassified_low_ce = [.40, .45] + [.15 / 8] * 8      # wrong, CE = -log .40 = 0.92
    correct_high_ce = [.35] + [.65 / 9] * 9                 # right, CE = -log .35 = 1.05
    confident = [.9] + [.1 / 9] * 9

    def script(call):
        if call == 1:   # random-start candidate
            return probs_to_logits(misclassified_low_ce)
        if call == 2:   # first intermediate iterate
            return probs_to_logits(correct_high_ce)
        return probs_to_logits(confident)
    result = pgd_batch(Scripted(script), torch.full((1, 3, 32, 32), .5), torch.zeros(1, dtype=torch.long),
                       ids(1), settings(week3))
    assert bool(result["clean_correct"][0])
    assert bool(result["max_loss_example_correct"][0])        # max-CE candidate is classified correctly
    assert not bool(result["robust_correct"][0])              # ...but another candidate revealed a failure
    assert result["max_ce"][0].item() == pytest.approx(-torch.tensor(.35).log().item(), rel=1e-5)
    assert pgd.describe_failure(result["first_failure"][0], 50) == "restart0:start"


def test_clean_misclassified_images_still_run_fixed_steps(week3, monkeypatch):
    calls = []
    real = torch.autograd.grad
    monkeypatch.setattr(torch.autograd, "grad", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    wrong = [.1, .8] + [.1 / 8] * 8
    result = pgd_batch(Scripted(lambda c: probs_to_logits(wrong)), torch.rand(2, 3, 32, 32),
                       torch.zeros(2, dtype=torch.long), ids(2), settings(week3))
    assert not result["clean_correct"].any() and not result["robust_correct"].any()
    assert len(calls) == 50 and pgd.describe_failure(result["first_failure"][0], 50) == "clean"


def test_restart_failures_combine_per_image(week3):
    # Restart 1 (calls 53..) flips image 0 only at one iterate; restart 0 and 2 never do.
    good, bad = [.9] + [.1 / 9] * 9, [.2, .7] + [.1 / 8] * 8
    def script(call):
        restart_call = call - 1  # call 0 is the clean forward
        if 51 <= restart_call < 102 and restart_call == 60:
            return probs_to_logits(bad)
        return probs_to_logits(good)
    result = pgd_batch(Scripted(script), torch.rand(1, 3, 32, 32), torch.zeros(1, dtype=torch.long), ids(1), settings(week3, 3))
    assert not result["robust_correct"][0]
    assert result["final_correct"].all()  # every restart's final iterate is correct; failure is intermediate
    assert pgd.describe_failure(result["first_failure"][0], 50) == "restart1:iterate9"


def test_additional_restarts_cannot_improve_robust_mask(week3):
    model = toy(3)
    x, y = torch.rand(16, 3, 32, 32), torch.randint(0, 10, (16,))
    one = pgd_batch(model, x, y, ids(16), settings(week3, 1))
    three = pgd_batch(model, x, y, ids(16), settings(week3, 3))
    assert not (three["robust_correct"] & ~one["robust_correct"]).any()
    assert torch.equal(one["final_ce"][0], three["final_ce"][0])
    assert (three["max_ce"] >= one["max_ce"]).all()


def test_start_noise_stable_hash_partition_and_restart_distinct():
    assert stable_seed(596, "official_train:7", 2) == int.from_bytes(
        hashlib.sha256(b"eiaoar-pgd-start:v1:596:official_train:7:2").digest()[:8], "big") & (2**63 - 1)
    names = ids(6)
    whole = start_noise(names, 0, 596, 8/255)
    split = torch.cat([start_noise(names[:2], 0, 596, 8/255), start_noise(names[2:], 0, 596, 8/255)])
    assert torch.equal(whole, split)
    assert not torch.equal(whole, start_noise(names, 1, 596, 8/255))
    assert whole.abs().max() <= 8/255


def test_evaluation_partition_independent_and_leaves_global_rng(week3):
    model = toy(1)
    x, y, names = torch.rand(6, 3, 32, 32), torch.randint(0, 10, (6,)), ids(6)
    state = torch.get_rng_state()
    a = evaluate_pgd(model, batched(x, y, names, 6), names, settings(week3), "fixture")
    b = evaluate_pgd(model, batched(x, y, names, 4), names, settings(week3), "fixture")
    assert torch.equal(state, torch.get_rng_state())
    assert [r["robust_correct"] for r in a["images"]] == [r["robust_correct"] for r in b["images"]]
    for ra, rb in zip(a["images"], b["images"]):
        assert ra["max_ce"] == pytest.approx(rb["max_ce"], rel=1e-5, abs=1e-6)
    assert a["summary"]["input_gradient_calls"] == 50 and b["summary"]["input_gradient_calls"] == 100
    assert b["summary"]["batch_sizes"] == [4, 2]


def test_caller_no_grad_cannot_disable_attack_and_fixed_seed_repeats(week3):
    model = toy(2)
    x, y = torch.rand(4, 3, 32, 32), torch.randint(0, 10, (4,))
    plain = pgd_batch(model, x, y, ids(4), settings(week3))
    with torch.no_grad():
        guarded = pgd_batch(model, x, y, ids(4), settings(week3))
    again = pgd_batch(model, x, y, ids(4), settings(week3))
    for key in ("robust_correct", "max_ce", "final_ce", "first_failure"):
        assert torch.equal(plain[key], guarded[key]) and torch.equal(plain[key], again[key])
    assert guarded["input_gradient_calls"] == 50
    assert (plain["max_ce"] >= plain["clean_ce"]).all()       # the attack actually ascended
    assert not (plain["robust_correct"] & ~plain["clean_correct"]).any()


def test_evaluation_rejects_test_ids_and_order_mismatch(week3):
    model, x, y = toy(), torch.rand(2, 3, 32, 32), torch.zeros(2, dtype=torch.long)
    with pytest.raises(ValueError, match="official test"):
        evaluate_pgd(model, [(x, y, ["official_test:0", "official_test:1"])], [], settings(week3), "bad")
    with pytest.raises(ValueError, match="order"):
        evaluate_pgd(model, [(x, y, ids(2))], list(reversed(ids(2))), settings(week3), "bad")


@pytest.mark.cuda
def test_cuda_pgd_matches_cpu_counts_and_bounds(week3):
    if not torch.cuda.is_available():
        pytest.fail("CUDA explicitly requested by the CUDA test group")
    model = toy()
    x, y = torch.rand(4, 3, 32, 32), torch.randint(0, 10, (4,))
    before = snapshot(model.cuda())
    result = pgd_batch(model, x.cuda(), y.cuda(), ids(4), settings(week3, 3))
    assert result["input_gradient_calls"] == 150 and result["max_linf"] <= 8/255 + 1e-6
    assert_unchanged(model, before)
