from copy import deepcopy
from dataclasses import replace
import math
import pytest
import torch
from torch import nn

from eiaoar.attacks import attack_generator
from eiaoar.config import with_method
from eiaoar.training import make_optimizer, make_scheduler, train_step


def toy_model():
    return nn.Sequential(nn.Flatten(), nn.Linear(3072, 10))


@pytest.mark.parametrize("method,count", [("clean", 0), ("fgsm", 1), ("rfgsm", 1), ("pgd7", 7)])
def test_one_outer_backward_and_update(config, monkeypatch, method, count):
    cfg = with_method(config, method)
    model = toy_model()
    optimizer = make_optimizer(model, cfg)
    calls = {"backward": 0, "step": 0}
    backward, step = torch.Tensor.backward, optimizer.step
    def counted_backward(tensor, *args, **kwargs):
        calls["backward"] += 1
        return backward(tensor, *args, **kwargs)
    def counted_step(*args, **kwargs):
        calls["step"] += 1
        return step(*args, **kwargs)
    monkeypatch.setattr(torch.Tensor, "backward", counted_backward)
    monkeypatch.setattr(optimizer, "step", counted_step)
    images = torch.rand(3, 3, 32, 32)
    original = images.clone()
    observed = []
    hook = model.register_forward_pre_hook(lambda model, args: observed.append(args[0].detach().clone()))
    result = train_step(model, optimizer, (images, torch.tensor([0, 1, 2]), [f"official_train:{i}" for i in range(3)]), cfg, attack_generator("cpu", 0))
    hook.remove()
    assert calls == {"backward": 1, "step": 1}
    assert result.input_gradient_evaluations == count and result.optimizer_updates == 1
    assert result.sample_count == 3 and torch.equal(images, original)
    if method == "clean":
        assert len(observed) == 1 and torch.equal(observed[0], images)


@pytest.mark.parametrize("l2", [0., .0005])
def test_two_step_sgd_matches_explicit_objective(config, l2):
    cfg = replace(config, optimizer={**config.optimizer, "l2": l2})
    actual = toy_model()
    expected = deepcopy(actual)
    implicit = make_optimizer(actual, cfg)
    explicit = torch.optim.SGD(expected.parameters(), lr=cfg.optimizer["learning_rate"], momentum=.9)
    x, y = torch.rand(2, 3, 32, 32), torch.tensor([1, 2])
    for _ in range(2):
        implicit.zero_grad()
        explicit.zero_grad()
        nn.functional.cross_entropy(actual(x), y).backward()
        loss = nn.functional.cross_entropy(expected(x), y)
        penalty = l2 / 2 * sum(p.square().sum() for n, p in expected.named_parameters() if not n.endswith("bias"))
        (loss + penalty).backward()
        implicit.step()
        explicit.step()
    for a, b in zip(actual.parameters(), expected.parameters()):
        torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-7)


def test_optimizer_groups_trainable_disjoint(config):
    model = toy_model()
    model[1].bias.requires_grad_(False)
    optimizer = make_optimizer(model, config)
    ids = [id(p) for group in optimizer.param_groups for p in group["params"]]
    assert len(ids) == len(set(ids))
    assert set(ids) == {id(p) for p in model.parameters() if p.requires_grad}
    assert optimizer.param_groups[1]["weight_decay"] == 0


@pytest.mark.parametrize("epochs", [20, 5])
def test_scheduler_epoch_boundaries(config, epochs):
    cfg = replace(config, training={**config.training, "epochs": epochs})
    model = toy_model()
    optimizer = make_optimizer(model, cfg)
    scheduler = make_scheduler(optimizer, cfg)
    rates = []
    for epoch in range(1, epochs + 1):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    milestones = [math.ceil(epochs * part) for part in [.5, .75]]
    expected = [cfg.optimizer["learning_rate"] * .1 ** sum(m < e for m in milestones) for e in range(1, epochs + 1)]
    assert rates == pytest.approx(expected)
