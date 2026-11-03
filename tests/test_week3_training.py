from dataclasses import replace
import csv
import json

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

import eiaoar.training.monitored as monitored
from eiaoar.attacks import attack_generator
from eiaoar.config import PROJECT_ROOT, load_config
from eiaoar.data import load_split
from eiaoar.data.monitoring import load_monitor
from eiaoar.models import build_model
from eiaoar.runtime import provenance, seed_everything
from eiaoar.training import NonfiniteTrainingError, make_optimizer, make_scheduler
from eiaoar.training.monitored import (capture_rng, load_payload, restore_model_state, run_monitored,
                                       validate_resume)

WEEK3 = PROJECT_ROOT / "configs" / "week3"


class Flipping(Dataset):
    """Synthetic images with random flips drawn from the global torch RNG (like real augmentation)."""
    def __init__(self, indices, seed):
        self.indices = list(indices)
        self.images = torch.rand(len(self.indices), 3, 32, 32, generator=torch.Generator().manual_seed(seed))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        image = self.images[index]
        if torch.rand(()) < .5:
            image = image.flip(-1)
        return image, index % 10, f"official_train:{self.indices[index]}"


def fixture(tmp_path, method="pgd7", epochs=4, lr=None):
    config = load_config(WEEK3 / f"{method}.yaml")
    cfg = replace(config, data={**config.data, "root": str(tmp_path / "data")},
                  training={**config.training, "epochs": epochs},
                  optimizer={**config.optimizer, "learning_rate": lr or config.optimizer["learning_rate"]})
    split = load_split(cfg, create=True)
    monitor = load_monitor(cfg, create=True)
    return cfg, split, monitor


def build(cfg, split, monitor, device="cpu"):
    seed_everything(0)
    model = build_model(cfg).to(device)
    optimizer = make_optimizer(model, cfg)
    scheduler = make_scheduler(optimizer, cfg)
    train, validation = Flipping(split["train"][:6], 1), Flipping(split["validation"][:3], 2)
    validation.__class__ = type("Fixed", (Flipping,), {"__getitem__": lambda s, i: (s.images[i], i % 10, f"official_train:{s.indices[i]}")})
    loaders = {"train": DataLoader(train, batch_size=4, shuffle=True, generator=torch.Generator().manual_seed(0)),
               "validation": DataLoader(validation, batch_size=2, generator=torch.Generator().manual_seed(0))}
    images = torch.rand(5, 3, 32, 32, generator=torch.Generator().manual_seed(3))
    monitor_batch = (images, torch.arange(5) % 10, [f"official_train:{i}" for i in monitor["indices"][:5]])
    run = {"purpose": "verification", "stop_epoch": cfg.training["epochs"], "data_limits": {"train": 6, "validation": 3},
           "train_ids": [f"official_train:{i}" for i in train.indices],
           "validation_ids": [f"official_train:{i}" for i in validation.indices],
           "split_hash": split["hash"], "monitor_hash": monitor["hash"]}
    return model, optimizer, scheduler, loaders, monitor_batch, run


def straight(tmp_path, cfg, split, monitor, name="straight", stop=None, device="cpu"):
    model, optimizer, scheduler, loaders, batch, run = build(cfg, split, monitor, device)
    run["stop_epoch"] = stop or cfg.training["epochs"]
    context = provenance(cfg, "test", "fixture-run")
    result = run_monitored(model, optimizer, scheduler, loaders, batch, cfg, tmp_path / name, context, run)
    return model, optimizer, result


def resume(tmp_path, cfg, split, monitor, name, stop, device="cpu"):
    payload = load_payload(tmp_path / name / "checkpoint_last.pt")
    model, optimizer, scheduler, loaders, batch, run = build(cfg, split, monitor, device)
    restore_model_state(model, optimizer, scheduler, payload)
    run["stop_epoch"] = stop
    result = run_monitored(model, optimizer, scheduler, loaders, batch, cfg, tmp_path / name, payload["provenance"], run, payload)
    return model, optimizer, result


def strip(history):
    return [{k: v for k, v in r.items()} for r in history]


@pytest.mark.parametrize("stops", [(1,), (2,), (3,), (2, 3)])
def test_exact_cpu_resume_matches_uninterrupted(tmp_path, stops):
    cfg, split, monitor = fixture(tmp_path)
    model_a, optimizer_a, result_a = straight(tmp_path, cfg, split, monitor)
    straight(tmp_path, cfg, split, monitor, "resumed", stop=stops[0])
    for stop in stops[1:] + (4,):
        model_b, optimizer_b, result_b = resume(tmp_path, cfg, split, monitor, "resumed", stop)
    for (name, a), b in zip(model_a.state_dict().items(), model_b.state_dict().values()):
        assert torch.equal(a, b), name
    for a, b in zip(optimizer_a.state.values(), optimizer_b.state.values()):
        assert torch.equal(a["momentum_buffer"], b["momentum_buffer"])
    assert strip(result_a["history"]) == strip(result_b["history"])
    assert [r["learning_rate"] for r in result_a["history"]] == pytest.approx([.01, .01, .001, .0001])
    a = load_payload(tmp_path / "straight" / "checkpoint_last.pt")
    b = load_payload(tmp_path / "resumed" / "checkpoint_last.pt")
    assert a["best"] == b["best"] and torch.equal(a["rng"]["attack_generator"], b["rng"]["attack_generator"])
    assert torch.equal(a["rng"]["loader_generators"]["train"], b["rng"]["loader_generators"]["train"])
    assert len(result_b["attempts"]) == len(stops) + 1
    rows = list(csv.DictReader((tmp_path / "resumed" / "epochs.csv").open()))
    assert [int(r["epoch"]) for r in rows] == [1, 2, 3, 4]


def test_monitored_epoch_counts_and_outer_updates(tmp_path):
    cfg, split, monitor = fixture(tmp_path, epochs=2)
    _, _, result = straight(tmp_path, cfg, split, monitor)
    for record in result["history"]:
        assert record["train_samples"] == 6 and record["optimizer_updates"] == record["outer_backward_calls"] == 2
        assert record["train_input_gradient_calls"] == 14 and record["monitor_input_gradient_calls"] == 50
    costs = [json.loads(line) for line in (tmp_path / "straight" / "costs.jsonl").read_text().splitlines()]
    assert [c["epoch"] for c in costs] == [1, 2]
    assert all(c["train_attack_seconds"] > 0 and c["monitoring_seconds"] > 0 for c in costs)
    assert (tmp_path / "straight" / "initial_measurement.json").exists()


def test_monitoring_does_not_touch_training_rng(tmp_path):
    cfg, split, monitor = fixture(tmp_path)
    model, optimizer, scheduler, loaders, batch, run = build(cfg, split, monitor)
    generator = attack_generator("cpu", 0)
    before = capture_rng(generator, loaders)
    from eiaoar.evaluation.pgd import PGDSettings
    monitored.measure(model, loaders, batch, cfg, PGDSettings.from_config(cfg, 1), run["validation_ids"], "cpu")
    after = capture_rng(generator, loaders)
    assert torch.equal(before["torch_cpu"], after["torch_cpu"])
    assert torch.equal(before["attack_generator"], after["attack_generator"])
    assert torch.equal(before["loader_generators"]["train"], after["loader_generators"]["train"])
    assert before["python"] == after["python"]


def test_pilot_stop_keeps_full_schedule(tmp_path):
    cfg, split, monitor = fixture(tmp_path, method="fgsm", epochs=20, lr=.05)
    _, optimizer, result = straight(tmp_path, cfg, split, monitor, stop=5)
    assert result["completed_epochs"] == 5 and result["run_status"] == "stopped_at_requested_epoch"
    assert [r["learning_rate"] for r in result["history"]] == [.05] * 5
    assert optimizer.param_groups[0]["lr"] == .05


def test_selection_uses_earlier_epoch_for_ties(tmp_path, monkeypatch):
    cfg, split, monitor = fixture(tmp_path, epochs=3)
    real = monitored.measure
    def constant(*args):
        validation, vs, result, ms = real(*args)
        result["summary"]["robust_correct"] = 2
        return validation, vs, result, ms
    monkeypatch.setattr(monitored, "measure", constant)
    _, _, result = straight(tmp_path, cfg, split, monitor)
    assert result["best"]["epoch"] == 1 and result["best"]["metric"] == "monitor_robust_correct"
    assert load_payload(tmp_path / "straight" / "checkpoint_best.pt")["completed_epoch"] == 1


def test_clean_selection_uses_full_validation(tmp_path):
    cfg, split, monitor = fixture(tmp_path, method="clean", epochs=2)
    _, _, result = straight(tmp_path, cfg, split, monitor)
    assert result["best"]["metric"] == "validation_correct" and result["best"]["sample_count"] == 3


def test_injected_write_failure_preserves_checkpoint_and_recovers(tmp_path, monkeypatch):
    cfg, split, monitor = fixture(tmp_path)
    real = monitored.save_checkpoint
    calls = {"n": 0}
    def failing(path, payload):
        if payload["completed_epoch"] == 3:
            raise OSError("injected disk failure")
        return real(path, payload)
    monkeypatch.setattr(monitored, "save_checkpoint", failing)
    with pytest.raises(OSError, match="injected"):
        straight(tmp_path, cfg, split, monitor, "resumed")
    assert load_payload(tmp_path / "resumed" / "checkpoint_last.pt")["completed_epoch"] == 2
    assert (tmp_path / "resumed" / "monitoring" / "epoch_003.json").exists()  # orphan of the failed epoch
    monkeypatch.setattr(monitored, "save_checkpoint", real)
    _, _, result = resume(tmp_path, cfg, split, monitor, "resumed", 4)
    _, _, reference = straight(tmp_path, cfg, split, monitor)
    assert strip(result["history"]) == strip(reference["history"])
    assert list((tmp_path / "resumed" / "orphaned").rglob("epoch_003.json"))
    rows = list(csv.DictReader((tmp_path / "resumed" / "epochs.csv").open()))
    assert [int(r["epoch"]) for r in rows] == [1, 2, 3, 4]
    statuses = sorted(a["status"] for a in result["attempts"])
    assert statuses == ["completed", "failed"]


def test_abrupt_termination_flagged_and_best_repaired(tmp_path):
    cfg, split, monitor = fixture(tmp_path)
    straight(tmp_path, cfg, split, monitor, "resumed", stop=2)
    out = tmp_path / "resumed"
    attempt = next((out / "attempts").glob("*.json"))
    record = json.loads(attempt.read_text())
    record.update(status="running", epoch=3, completed_batches=1)  # simulate a killed process
    attempt.write_text(json.dumps(record))
    payload = load_payload(out / "checkpoint_last.pt")
    if payload["best"]["epoch"] == 2:
        (out / "checkpoint_best.pt").unlink()   # crash between the last and best writes
    _, _, result = resume(tmp_path, cfg, split, monitor, "resumed", 4)
    flagged = [a for a in result["attempts"] if a["status"] == "interrupted"]
    assert len(flagged) == 1 and "unknown" in flagged[0]["note"]
    assert load_payload(out / "checkpoint_best.pt")["completed_epoch"] == result["best"]["epoch"]


def test_nonfinite_candidate_marked_invalid(tmp_path, monkeypatch):
    cfg, split, monitor = fixture(tmp_path, method="clean", epochs=2)
    real = monitored.train_step
    def diverging(model, *args):
        with torch.no_grad():
            next(model.parameters()).fill_(float("nan"))   # a diverged candidate
        return real(model, *args)
    monkeypatch.setattr(monitored, "train_step", diverging)
    with pytest.raises(NonfiniteTrainingError, match="Nonfinite outer"):
        straight(tmp_path, cfg, split, monitor)
    attempt = json.loads(next((tmp_path / "straight" / "attempts").glob("*.json")).read_text())
    assert attempt["status"] == "invalid_nonfinite"


def test_resume_validation_rejects_incompatible_and_legacy(tmp_path):
    cfg, split, monitor = fixture(tmp_path, epochs=2)
    straight(tmp_path, cfg, split, monitor, stop=1)
    payload = load_payload(tmp_path / "straight" / "checkpoint_last.pt")
    limits = payload["data_limits"]
    validate_resume(payload, cfg, "verification", limits, "cpu", 2)
    with pytest.raises(ValueError, match="configuration"):
        validate_resume(payload, replace(cfg, optimizer={**cfg.optimizer, "learning_rate": .1}), "verification", limits, "cpu", 2)
    with pytest.raises(ValueError, match="purpose"):
        validate_resume(payload, cfg, "pilot", limits, "cpu", 2)
    with pytest.raises(ValueError, match="data limits"):
        validate_resume(payload, cfg, "verification", {"train": None, "validation": None}, "cpu", 2)
    with pytest.raises(ValueError, match="stop epoch"):
        validate_resume(payload, cfg, "verification", limits, "cpu", 3)
    with pytest.raises(ValueError, match="legacy"):
        validate_resume({**payload, "format_version": 1}, cfg, "verification", limits, "cpu", 2)
    with pytest.raises(ValueError, match="Environment"):
        validate_resume({**payload, "environment": {**payload["environment"], "torch": "0.0"}}, cfg, "verification", limits, "cpu", 2)


def test_checkpoint_loads_weights_only_and_for_evaluation(tmp_path):
    cfg, split, monitor = fixture(tmp_path, epochs=1)
    model, _, _ = straight(tmp_path, cfg, split, monitor)
    payload = torch.load(tmp_path / "straight" / "checkpoint_last.pt", weights_only=True)
    assert payload["format_version"] == 2 and payload["exact_resume_supported"]
    loaded, _, train_config = monitored.load_for_evaluation(tmp_path / "straight" / "checkpoint_last.pt", split["hash"])
    assert train_config.attack["method"] == "pgd7"
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), loaded.state_dict().values()))


def test_week2_checkpoint_evaluable_without_week3_hash(config, tmp_path):
    from test_checkpoints import tiny_run
    cfg, model, *_ = tiny_run(config, tmp_path)
    split = load_split(cfg)
    loaded, payload, train_config = monitored.load_for_evaluation(tmp_path / "out/checkpoint_last.pt", split["hash"])
    assert payload.get("format_version") == 1 and train_config.monitoring is None
    with pytest.raises(ValueError, match="legacy"):
        week3, *_ = fixture(tmp_path / "w3")
        validate_resume(payload, week3, "verification", {}, "cpu", 4)


def accelerator_continuation(tmp_path, device):
    cfg, split, monitor = fixture(tmp_path)
    model_a, _, result_a = straight(tmp_path, cfg, split, monitor, device=device)
    straight(tmp_path, cfg, split, monitor, "resumed", stop=2, device=device)
    model_b, _, result_b = resume(tmp_path, cfg, split, monitor, "resumed", 4, device)
    worst = 0.
    for a, b in zip(model_a.state_dict().values(), model_b.state_dict().values()):
        worst = max(worst, (a.cpu().double() - b.cpu().double()).abs().max().item())
        torch.testing.assert_close(a.cpu(), b.cpu(), rtol=1e-6, atol=1e-7)
    for ra, rb in zip(result_a["history"], result_b["history"]):
        assert ra["train_cross_entropy"] == pytest.approx(rb["train_cross_entropy"], rel=1e-6, abs=1e-7)
    print(f"{device} continuation max |difference| = {worst:.3g}")


@pytest.mark.cuda
def test_cuda_continuation_within_tolerance(tmp_path):
    if not torch.cuda.is_available():
        pytest.fail("CUDA explicitly requested by the CUDA test group")
    accelerator_continuation(tmp_path, "cuda")


def test_mps_continuation_within_tolerance(tmp_path):
    if not torch.backends.mps.is_available():
        pytest.skip("Apple-silicon MPS unavailable")
    accelerator_continuation(tmp_path, "mps")
