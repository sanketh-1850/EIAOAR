import json

import pytest
import torch

from eiaoar.analysis.reference_gap import gap_statistics, measure_reference_gap
from eiaoar.analysis.robustness import screen_fgsm
from eiaoar.config import PROJECT_ROOT, load_config, with_learning_rate
from eiaoar.evaluation.pgd import PGDSettings, batched, evaluate_pgd
from eiaoar.runtime import digest, write_json
from eiaoar.training import monitored
from eiaoar.week2_diagnostics import assert_unchanged, snapshot
from eiaoar.week4 import LEARNING_RATES, WEEK3_STORIES, selected_presets
from test_week3_training import build, fixture, provenance


def test_gap_statistics_preserve_negative_values():
    assert gap_statistics([-4., -1., 0., 2., 3.]) == pytest.approx(
        {"mean": 0., "median": 0., "p10": -2.8, "p90": 2.6, "negative_count": 2})
    with pytest.raises(ValueError, match="finite"):
        gap_statistics([float("nan")])


@pytest.mark.parametrize("method", ["clean", "fgsm", "rfgsm", "pgd7"])
def test_monitor_compares_same_images_without_mutating_model_or_rng(tmp_path, method):
    config, split, manifest = fixture(tmp_path, method=method)
    model, _, _, _, batch, _ = build(config, split, manifest)
    images, labels, ids = batch
    pgd = evaluate_pgd(model, batched(images, labels, ids, 128), ids, PGDSettings.from_config(config, 1), "monitor")
    original = snapshot(model)
    rng = torch.get_rng_state()
    measure_reference_gap(model, batch, pgd, config)
    assert_unchanged(model, original)
    assert torch.equal(rng, torch.get_rng_state())
    if method == "clean":
        assert pgd["training_attack"] == {"status": "not_applicable", "input_gradient_calls": 0}
        assert all("reference_loss_gap" not in row for row in pgd["images"])
    else:
        assert pgd["training_attack"]["input_gradient_calls"] == config.attack["steps"]
        assert pgd["training_attack"]["settings"]["seed"] == 597
        for image, identity, label in zip(pgd["images"], ids, labels.tolist()):
            assert (image["source_id"], image["label"]) == (identity, label)
            assert image["reference_loss_gap"] == image["max_ce"] - image["training_attack_ce"]
    with pytest.raises(ValueError, match="IDs or labels"):
        measure_reference_gap(model, (images, labels.roll(1), ids), pgd, config)
    with pytest.raises(ValueError, match="IDs or labels"):
        measure_reference_gap(model, (images, labels, ids[::-1]), pgd, config)
    with pytest.raises(ValueError, match="validation source IDs"):
        measure_reference_gap(model, (images, labels, ["official_test:0", *ids[1:]]), pgd, config)


def test_fgsm_drop_screen_threshold_window_and_companion_check():
    def row(epoch, pgd, clean, fgsm):
        return {"epoch": epoch, "monitor_samples": 100, "monitor_robust_correct": pgd,
                "monitor_clean_correct": clean, "monitor_training_attack_correct": fgsm,
                "reference_loss_gap_mean": .4, "reference_loss_gap_median": .3}

    before = row(1, 40, 70, 65)
    assert not screen_fgsm([before, row(2, 31, 70, 65)])
    assert not screen_fgsm([before, row(2, 20, 64, 59)])
    flags = screen_fgsm([before, row(2, 30, 64, 60)])
    assert flags[0]["drop_pp"] == {"pgd50": 10., "clean": 6., "fgsm": 5.}
    assert not screen_fgsm([before, row(2, 35, 70, 65), row(3, 35, 70, 65), row(4, 35, 70, 65), row(5, 29, 70, 65)])


def experiment(tmp_path, config, split, monitor, device, name, resume=False):
    model, optimizer, scheduler, loaders, batch, run = build(config, split, monitor, device)
    run["purpose"] = "experiment"
    output = tmp_path / name
    payload = monitored.load_payload(output / "checkpoint_last.pt") if resume else None
    context = payload["provenance"] if resume else provenance(config, "test", "fixture-experiment")
    if payload:
        monitored.restore_model_state(model, optimizer, scheduler, payload)
    return monitored.run_monitored(model, optimizer, scheduler, loaders, batch, config, output, context, run, payload)


def verify_recovery(tmp_path, monkeypatch, device, after_commit):
    config, split, monitor = fixture(tmp_path, epochs=4)
    uninterrupted = experiment(tmp_path, config, split, monitor, device, "uninterrupted")
    copy = monitored.copy_checkpoint

    def interrupt(source, target):
        if source.name == "epoch_002.pt" and target.name == "checkpoint_last.pt":
            if after_commit:
                copy(source, target)
            raise OSError("injected checkpoint interruption")
        copy(source, target)

    monkeypatch.setattr(monitored, "copy_checkpoint", interrupt)
    with pytest.raises(OSError, match="injected"):
        experiment(tmp_path, config, split, monitor, device, "resumed")
    output = tmp_path / "resumed"
    committed = monitored.load_payload(output / "checkpoint_last.pt")["completed_epoch"]
    assert committed == (2 if after_commit else 1)
    (output / "checkpoint_best.pt").unlink()
    monkeypatch.setattr(monitored, "copy_checkpoint", copy)
    resumed = experiment(tmp_path, config, split, monitor, device, "resumed", resume=True)
    assert resumed["best"] == uninterrupted["best"]
    assert [row["learning_rate"] for row in resumed["history"]] == pytest.approx([.01, .01, .001, .0001])
    assert [row["epoch"] for row in monitored.read_cost_ledger(output)] == [1, 2, 3, 4]
    assert len(list((output / "checkpoints").glob("*.pt"))) == 4
    if not after_commit:
        assert list((output / "orphaned").rglob("epoch_002.pt"))
    a = monitored.load_payload(tmp_path / "uninterrupted" / "checkpoint_last.pt")
    b = monitored.load_payload(output / "checkpoint_last.pt")
    tolerances = {"rtol": 1e-6, "atol": 1e-7} if device == "cuda" else {"rtol": 0, "atol": 0}
    for key, value in a["model_state"].items():
        torch.testing.assert_close(value, b["model_state"][key], **tolerances)
    for key, value in a["optimizer_state"]["state"].items():
        torch.testing.assert_close(value["momentum_buffer"], b["optimizer_state"]["state"][key]["momentum_buffer"], **tolerances)
    assert a["scheduler_state"] == b["scheduler_state"]
    assert torch.equal(a["rng"]["attack_generator"], b["rng"]["attack_generator"])
    for epoch in range(1, 5):
        tail = f"monitoring/epoch_{epoch:03d}.json"
        first = json.loads((tmp_path / "uninterrupted" / tail).read_text())["images"]
        second = json.loads((output / tail).read_text())["images"]
        assert [(row["source_id"], row["robust_correct"]) for row in first] == [
            (row["source_id"], row["robust_correct"]) for row in second]
        assert [row["reference_loss_gap"] for row in first] == pytest.approx(
            [row["reference_loss_gap"] for row in second], rel=tolerances["rtol"], abs=tolerances["atol"])


@pytest.mark.parametrize("after_commit", [False, True])
def test_experiment_recovery_cpu(tmp_path, monkeypatch, after_commit):
    verify_recovery(tmp_path, monkeypatch, "cpu", after_commit)


@pytest.mark.cuda
def test_experiment_recovery_cuda(tmp_path, monkeypatch):
    verify_recovery(tmp_path, monkeypatch, "cuda", True)


def test_week3_handoff_uses_relative_presets_and_verifies_hashes(tmp_path):
    selections = {}
    for method, rate in LEARNING_RATES.items():
        config = with_learning_rate(load_config(PROJECT_ROOT / "configs" / "week3" / f"{method}.yaml"), rate)
        write_json(tmp_path / "pilots" / "selected_configs" / f"{method}.yaml", config.resolved())
        selections[method] = {"status": "selected", "uninformative": False, "learning_rate": rate,
                              "config_hash": digest(config.resolved()), "config_path": "/old-machine/preset.yaml"}
    write_json(tmp_path / "summary.json", {"status": "passed", "stories": {s: {"status": "passed"} for s in WEEK3_STORIES},
                                           "checks": {"test_set_untouched": True}, "selections": selections})
    pilots = {"status": "passed", "candidate_count": 12, "plan": {"pilot_epochs": 5}, "selections": selections}
    write_json(tmp_path / "pilots" / "pilot_lrs.json", pilots)
    assert list(selected_presets(tmp_path)) == list(LEARNING_RATES)
    pilots["selections"]["pgd7"]["config_hash"] = "tampered"
    write_json(tmp_path / "pilots" / "pilot_lrs.json", pilots)
    with pytest.raises(ValueError, match="preset hash mismatch for pgd7"):
        selected_presets(tmp_path)
