from dataclasses import replace
import pytest
import torch
from torch import nn

from eiaoar.diagnostics import smoke
from eiaoar.models import build_model, describe_model
from eiaoar.runtime import resolve_device, seed_everything
from eiaoar.training import make_optimizer


@pytest.mark.parametrize("size", [1, 7])
def test_logits_and_gradients(config, size):
    seed_everything(0)
    model = build_model(config)
    logits = model(torch.rand(size, 3, 32, 32))
    assert logits.shape == (size, 10)
    assert describe_model(model)["parameter_count"] == 356810
    assert not any(isinstance(layer, (nn.Softmax, nn.Dropout, nn.BatchNorm2d)) for layer in model.modules())
    loss = nn.functional.cross_entropy(logits, torch.zeros(size, dtype=torch.long))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_weight_decay_once_bias_excluded(config):
    model = nn.Linear(2, 1)
    with torch.no_grad():
        model.weight.fill_(2.)
        model.bias.fill_(3.)
    optimizer = make_optimizer(model, config)
    model.weight.grad = torch.zeros_like(model.weight)
    model.bias.grad = torch.zeros_like(model.bias)
    optimizer.step()
    expected = 2 - config.optimizer["learning_rate"] * config.optimizer["l2"] * 2
    torch.testing.assert_close(model.weight, torch.full_like(model.weight, expected), rtol=0, atol=1e-7)
    torch.testing.assert_close(model.bias, torch.full_like(model.bias, 3.), rtol=0, atol=0)


def test_week3_initialization_preserves_layers_with_smaller_hidden_weights(config):
    seed_everything(0)
    original = build_model(config)
    seed_everything(0)
    updated = build_model(replace(config, model={**config.model, "name": "small_cnn_v2"}))
    assert describe_model(updated)["parameter_count"] == 356810
    assert describe_model(original)["layers"] == describe_model(updated)["layers"]
    assert updated.architecture_id == "small_cnn_v2"
    gain = nn.init.calculate_gain("relu")
    torch.testing.assert_close(original.features[0].weight, updated.features[0].weight * gain)
    torch.testing.assert_close(original.classifier[-1].weight, updated.classifier[-1].weight, rtol=0, atol=0)


def test_week3_hidden_normalization_preserves_shape_and_parameter_count(config):
    model = build_model(replace(config, model={**config.model, "name": "small_cnn_v3"}))
    assert isinstance(model.classifier[2], nn.LayerNorm)
    assert isinstance(model.classifier[3], nn.ReLU)
    assert describe_model(model)["parameter_count"] == 356810
    assert model(torch.rand(2, 3, 32, 32)).shape == (2, 10)


def test_seeded_cpu_optimizer_diagnostic(config):
    config = replace(config, loader={**config.loader, "batch_size": 2})
    a, b = smoke(config), smoke(config)
    assert a["initial_model_hash"] == b["initial_model_hash"]
    assert a["updated_model_hash"] == b["updated_model_hash"]
    assert a["initial_model_hash"] != a["updated_model_hash"]
    assert a["logits"] == b["logits"] and a["loss"] == b["loss"]
    seed_everything(1)
    other = build_model(config)
    from eiaoar.diagnostics import model_hash
    assert model_hash(other) != a["initial_model_hash"]


def test_cuda_unavailable_explicit_failure(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA requested"):
        resolve_device("cuda")
    assert resolve_device("auto") == "cpu"


@pytest.mark.cuda
def test_cuda_optimizer_diagnostic(config):
    # Explicit invocation on a CUDA target must fail, not skip, if unavailable.
    result = smoke(config, "cuda")
    assert result["actual_device"] == "cuda"
    assert result["peak_allocated_bytes"] > 0
