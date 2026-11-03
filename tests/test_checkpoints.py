from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import json
import pytest
import torch
from torch.utils.data import Dataset, DataLoader

from eiaoar.data import load_split
from eiaoar.diagnostics import model_hash
from eiaoar.evaluation import validate_loader
from eiaoar.models import build_model
from eiaoar.runtime import provenance, seed_everything
from eiaoar.training import make_optimizer, make_scheduler
from eiaoar.training.baseline import run_epochs, load_checkpoint


class Images(Dataset):
    def __init__(self, indices):
        self.indices = list(indices)
        generator = torch.Generator().manual_seed(123)
        self.images = torch.rand(len(self.indices), 3, 32, 32, generator=generator)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.images[index], index % 10, f"official_train:{self.indices[index]}"


def tiny_run(config, tmp_path, monkeypatch=None):
    cfg = replace(config, data={**config.data, "root": str(tmp_path / "data")},
                  training={**config.training, "epochs": 4})
    manifest = load_split(cfg, create=True)
    train, validation = Images(manifest["train"][:5]), Images(manifest["validation"][:3])
    loaders = {"train": DataLoader(train, batch_size=4), "validation": DataLoader(validation, batch_size=2)}
    seed_everything(0)
    model = build_model(cfg)
    optimizer = make_optimizer(model, cfg)
    scheduler = make_scheduler(optimizer, cfg)
    context = provenance(cfg, "test_fixture", "test-run")
    result = run_epochs(model, optimizer, scheduler, loaders, cfg, tmp_path / "out", context, manifest,
                        [f"official_train:{i}" for i in train.indices], [f"official_train:{i}" for i in validation.indices])
    return cfg, model, optimizer, scheduler, loaders, result


def test_tiny_end_to_end_and_checkpoint_roundtrip(config, tmp_path):
    cfg, model, optimizer, scheduler, loaders, result = tiny_run(config, tmp_path)
    assert result["completed_epochs"] == 4 and result["global_step"] == 8
    assert result["training_examples_processed"] == 20
    loaded, payload = load_checkpoint(tmp_path / "out/checkpoint_last.pt", cfg)
    assert model_hash(model) == model_hash(loaded)
    x = next(iter(loaders["validation"]))[0]
    with torch.no_grad():
        torch.testing.assert_close(model(x), loaded(x), rtol=0, atol=0)
    restored_optimizer = make_optimizer(loaded, cfg)
    restored_scheduler = make_scheduler(restored_optimizer, cfg)
    restored_optimizer.load_state_dict(payload["optimizer_state"])
    restored_scheduler.load_state_dict(payload["scheduler_state"])
    assert restored_scheduler.state_dict() == scheduler.state_dict()
    for before, after in zip(optimizer.state.values(), restored_optimizer.state.values()):
        torch.testing.assert_close(before["momentum_buffer"], after["momentum_buffer"], rtol=0, atol=0)
    assert payload["completed_epoch"] == 4 and payload["run_id"] == "test-run"
    assert result["epochs"][0]["train_samples"] == 5
    assert result["epochs"][0]["optimizer_updates"] == 2


def test_best_checkpoint_earlier_tie_and_no_live_reference(config, tmp_path, monkeypatch):
    import eiaoar.training.baseline as baseline
    def constant_validation(model, loader, ids):
        return {"sample_count": len(ids), "correct": 1, "accuracy": 1/len(ids), "cross_entropy": 2.}
    monkeypatch.setattr(baseline, "validate_loader", constant_validation)
    cfg, model, optimizer, scheduler, loaders, result = tiny_run(config, tmp_path)
    best, payload = load_checkpoint(tmp_path / "out/checkpoint_best.pt", cfg)
    assert payload["completed_epoch"] == result["best_epoch"] == 1
    assert model_hash(best) != model_hash(model)
    snapshot = model_hash(best)
    with torch.no_grad():
        next(model.parameters()).add_(1)
    assert model_hash(best) == snapshot


def test_validation_preserves_state_and_rejects_test_source(config):
    model = build_model(config).train()
    for p in model.parameters():
        p.grad = torch.full_like(p, .1)
    before = deepcopy(model.state_dict())
    gradients = [p.grad.clone() for p in model.parameters()]
    loader = DataLoader(Images([10, 11, 12]), batch_size=2)
    result = validate_loader(model, loader, [f"official_train:{i}" for i in [10, 11, 12]])
    assert result["sample_count"] == 3 and model.training
    assert all(torch.equal(before[n], p) for n, p in model.state_dict().items())
    assert all(torch.equal(a, p.grad) for a, p in zip(gradients, model.parameters()))
    batch = next(iter(loader))
    with pytest.raises(ValueError, match="official test"):
        validate_loader(model, [(batch[0], batch[1], ["official_test:0", "official_test:1"])], [])


def test_checkpoint_config_and_state_mismatch_rejected(config, tmp_path):
    cfg, *_ = tiny_run(config, tmp_path)
    path = tmp_path / "out/checkpoint_last.pt"
    wrong = replace(cfg, optimizer={**cfg.optimizer, "learning_rate": .05})
    with pytest.raises(ValueError, match="configuration hash"):
        load_checkpoint(path, wrong)
    payload = torch.load(path, weights_only=True)
    next(iter(payload["model_state"].values())).add_(1)
    torch.save(payload, path)
    with pytest.raises(ValueError, match="model hash"):
        load_checkpoint(path, cfg)


def test_interrupted_training_preserves_completed_checkpoint(config, tmp_path, monkeypatch):
    import eiaoar.training.baseline as baseline
    original = baseline.train_step
    calls = []
    def interrupt(*args, **kwargs):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("injected interruption")
        return original(*args, **kwargs)
    monkeypatch.setattr(baseline, "train_step", interrupt)
    with pytest.raises(RuntimeError, match="injected"):
        tiny_run(config, tmp_path)
    payload = torch.load(tmp_path / "out/checkpoint_last.pt", weights_only=True)
    assert payload["completed_epoch"] == 1 and payload["global_step"] == 2
    assert not (tmp_path / "out/training.json").exists()


def test_atomic_checkpoint_failure_keeps_previous_file(tmp_path, monkeypatch):
    from eiaoar.training.baseline import save_checkpoint
    path = tmp_path / "last.pt"
    save_checkpoint(path, {"epoch": 1})
    original = path.read_bytes()
    def fail(payload, target):
        Path(target).write_bytes(b"incomplete write")
        raise OSError("injected disk error")
    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError, match="injected"):
        save_checkpoint(path, {"epoch": 2})
    assert path.read_bytes() == original
