import pytest
import torch
from torch import nn

from eiaoar.attacks import attack_generator, generate_attack, project
from eiaoar.config import with_method
from eiaoar.week2_diagnostics import snapshot, assert_unchanged


class DirectionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.))

    def forward(self, x):
        score = x.flatten(1).mean(1) * self.scale
        return torch.stack([-score, score] + [score * 0] * 8, dim=1)


@pytest.mark.parametrize("epsilon", [0., 8/255])
def test_projection_intersection(epsilon):
    original = torch.tensor([0., .001, .5, .999, 1.])
    for candidate in (torch.full_like(original, -100), torch.full_like(original, 100), torch.rand_like(original)):
        result = project(candidate, original, epsilon)
        assert result.min() >= 0 and result.max() <= 1
        assert (result - original).abs().max() <= epsilon + 1e-6
    if epsilon == 0:
        assert torch.equal(project(torch.rand_like(original), original, epsilon), original)


def test_fgsm_analytic_direction_and_boundary(config):
    images = torch.full((2, 3, 32, 32), .5)
    images[0, :, 0] = 1
    cfg = with_method(config, "fgsm")
    result = generate_attack(DirectionModel(), images, torch.zeros(2, dtype=torch.long), cfg)
    torch.testing.assert_close(result.images, (images + 8/255).clamp(0, 1), rtol=0, atol=1e-7)
    assert result.input_gradient_evaluations == 1


@pytest.mark.parametrize("method,expected", [("fgsm", 1), ("rfgsm", 1), ("pgd7", 7)])
def test_gradient_calls_projection_and_detach(config, monkeypatch, method, expected):
    import eiaoar.attacks as attacks
    cfg = with_method(config, method)
    images = torch.rand(2, 3, 32, 32, requires_grad=True)
    labels = torch.zeros(2, dtype=torch.long)
    original, original_labels = images.detach().clone(), labels.clone()
    calls, projections = [], []
    real_grad, real_project = torch.autograd.grad, attacks.project
    def grad(*args, **kwargs):
        assert args[1].is_leaf and args[1].requires_grad
        assert kwargs["create_graph"] is False and kwargs["retain_graph"] is False
        calls.append(1)
        return real_grad(*args, **kwargs)
    def projected(candidate, reference, epsilon):
        result = real_project(candidate, reference, epsilon)
        assert torch.isfinite(result).all() and result.min() >= 0 and result.max() <= 1
        assert (result - original).abs().max() <= epsilon + 1e-6
        projections.append(result.detach().clone())
        return result
    monkeypatch.setattr(torch.autograd, "grad", grad)
    monkeypatch.setattr(attacks, "project", projected)
    result = generate_attack(DirectionModel(), images, labels, cfg, attack_generator("cpu", 0))
    assert len(calls) == result.input_gradient_evaluations == expected
    assert len(projections) == expected + int(cfg.attack["random_start"])
    assert not result.images.requires_grad and result.images.grad_fn is None
    assert torch.equal(images.detach(), original) and images.requires_grad
    assert torch.equal(labels, original_labels)


@pytest.mark.parametrize("method", ["fgsm", "rfgsm", "pgd7"])
def test_model_weights_buffers_gradients_and_modes_preserved(config, method):
    model = nn.Sequential(nn.BatchNorm2d(3), nn.Dropout(.2), nn.Flatten(), nn.Linear(3072, 10))
    model.train()
    model[0].eval()  # Mixed flags must be restored individually.
    for parameter in model.parameters():
        parameter.grad = torch.full_like(parameter, .25)
    before = snapshot(model)
    with torch.no_grad():
        generate_attack(model, torch.rand(2, 3, 32, 32), torch.zeros(2, dtype=torch.long),
                        with_method(config, method), attack_generator("cpu", 0))
    assert_unchanged(model, before)


@pytest.mark.parametrize("method", ["rfgsm", "pgd7"])
def test_random_start_generator_reproducible_and_advances(config, method):
    cfg = with_method(config, method)
    x, y = torch.full((2, 3, 32, 32), .5), torch.zeros(2, dtype=torch.long)
    model = DirectionModel()
    generator = attack_generator("cpu", 0)
    a = generate_attack(model, x, y, cfg, generator).images
    b = generate_attack(model, x, y, cfg, attack_generator("cpu", 0)).images
    c = generate_attack(model, x, y, cfg, generator).images
    d = generate_attack(model, x, y, cfg, attack_generator("cpu", 1)).images
    assert torch.equal(a, b) and not torch.equal(a, c) and not torch.equal(a, d)


def test_exception_restores_modes(config):
    class Failure(DirectionModel):
        def forward(self, x):
            raise RuntimeError("injected forward failure")
    model = Failure().train()
    with pytest.raises(RuntimeError, match="injected"):
        generate_attack(model, torch.rand(1, 3, 32, 32), torch.zeros(1, dtype=torch.long), with_method(config, "fgsm"))
    assert model.training


def test_nonfinite_input_and_inference_mode_rejected(config):
    x, y = torch.rand(1, 3, 32, 32), torch.zeros(1, dtype=torch.long)
    cfg = with_method(config, "fgsm")
    x[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite pixels"):
        generate_attack(DirectionModel(), x, y, cfg)
    with torch.inference_mode(), pytest.raises(RuntimeError, match="inference_mode"):
        generate_attack(DirectionModel(), torch.zeros_like(x), y, cfg)


def test_zero_gradient_is_valid(config):
    model = DirectionModel()
    model.scale.data.zero_()
    x = torch.rand(1, 3, 32, 32)
    result = generate_attack(model, x, torch.zeros(1, dtype=torch.long), with_method(config, "fgsm"))
    assert torch.equal(x, result.images)


@pytest.mark.parametrize("failure", ["loss", "gradient"])
def test_nonfinite_computations_rejected(config, failure):
    class BadGradient(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x.clone()

        @staticmethod
        def backward(ctx, gradient):
            return torch.full_like(gradient, float("nan"))
    class Nonfinite(DirectionModel):
        def forward(self, x):
            logits = super().forward(BadGradient.apply(x) if failure == "gradient" else x)
            return logits * float("nan") if failure == "loss" else logits
    with pytest.raises(ValueError, match=f"Nonfinite attack {'loss' if failure == 'loss' else 'input gradient'}"):
        generate_attack(Nonfinite(), torch.rand(1, 3, 32, 32), torch.zeros(1, dtype=torch.long), with_method(config, "fgsm"))


@pytest.mark.cuda
@pytest.mark.parametrize("method", ["fgsm", "rfgsm", "pgd7"])
def test_cuda_attack_invariants(config, method):
    if not torch.cuda.is_available():
        pytest.fail("CUDA explicitly requested by the CUDA test group")
    model = DirectionModel().cuda().train()
    before = snapshot(model)
    result = generate_attack(model, torch.rand(4, 3, 32, 32, device="cuda"),
                             torch.zeros(4, dtype=torch.long, device="cuda"), with_method(config, method), attack_generator("cuda", 0))
    assert result.max_linf <= 8/255 + 1e-6
    assert_unchanged(model, before)
