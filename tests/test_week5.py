from dataclasses import replace

import pytest
import torch
from torch.utils.data import Dataset

from eiaoar.analysis.week5_results import ablation_pairs, seed_statistics
from eiaoar.config import PROJECT_ROOT, load_config, with_learning_rate
from eiaoar.evaluation import frozen
from eiaoar.evaluation.pgd import evaluate_pgd, pgd_batch
from eiaoar.runtime import digest, seed_everything, write_json
from eiaoar.week4 import LEARNING_RATES, file_hash, read_json
from eiaoar.week5 import evaluate, experiment_matrix, load_freeze


def base_configs():
    return {method: with_learning_rate(load_config(PROJECT_ROOT / "configs" / "week3" / f"{method}.yaml"), lr)
            for method, lr in LEARNING_RATES.items()}


def test_experiment_matrix_has_eight_new_runs_and_matched_ablations():
    base = base_configs()
    matrix = experiment_matrix(base)
    assert len(matrix) == 12
    assert sum(c.randomness["seed"] == 0 and c.optimizer["l2"] == .0005 for c in matrix.values()) == 4
    for name, config in matrix.items():
        method = config.attack["method"]
        expected = base[method].resolved()
        expected["randomness"]["seed"] = config.randomness["seed"]
        expected["optimizer"]["l2"] = config.optimizer["l2"]
        assert config.resolved() == expected, name
    assert {name for name in matrix if "no_decay" in name} == {
        "fgsm_no_decay_s0", "fgsm_no_decay_s1", "fgsm_no_decay_s2", "pgd7_no_decay_s0"}


class DifferentFailures(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(()))
        self.calls = 0

    def forward(self, x):
        logits = x.flatten(1).mean(1, keepdim=True).repeat(1, 10) * self.weight
        logits[:, 0] += 1
        # The first and second random starts break different images. The rest are correct.
        if self.calls == 1:
            logits[0, 1] += 2
        if self.calls == 3:
            logits[1, 1] += 2
        self.calls += 1
        return logits


def test_robust_accuracy_is_same_image_survival_across_all_candidates():
    ids = ["official_test:0", "official_test:1", "official_test:2"]
    x, y = torch.full((3, 3, 32, 32), .5), torch.zeros(3, dtype=torch.int64)
    settings = replace(frozen.FINAL_SETTINGS, steps=1)
    result = pgd_batch(DifferentFailures(), x, y, ids, settings)
    assert result["restart_survived"].tolist() == [[False, True, True], [True, False, True], [True, True, True]]
    assert result["robust_correct"].tolist() == [False, False, True]
    assert result["final_correct"].all()
    assert result["input_gradient_calls"] == 3
    with pytest.raises(ValueError, match="may not consume official test"):
        evaluate_pgd(DifferentFailures(), [(x, y, ids)], ids, settings, "monitor")


class TestImages(Dataset):
    __test__ = False

    def __init__(self, n):
        self.targets = [i % 10 for i in range(n)]
        self.requests = []

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        self.requests.append(i)
        return torch.full((3, 32, 32), .5), self.targets[i], f"official_test:{i}"


def test_batch_resume_verifies_identity_and_scores_only_missing_samples(tmp_path):
    seed_everything(0)
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3072, 10))
    dataset = TestImages(5)
    protocol = frozen.BatchProtocol("seal", "checkpoint", "official_test", dataset.targets,
                                    batch_size=2, settings=replace(frozen.FINAL_SETTINGS, steps=1))
    ids = protocol.ids(1)
    batch = (torch.full((2, 3, 32, 32), .5), torch.tensor(dataset.targets[2:4]), ids)
    frozen.write_batch(tmp_path, protocol, 1, frozen.score_batch(model, batch, ids, protocol.settings))
    batches = frozen.load_batches(tmp_path, protocol)
    with pytest.raises(ValueError, match="Incomplete"):
        frozen.summarize_batches(batches, protocol)
    config = base_configs()["clean"]
    frozen.evaluate_missing(model, dataset, config, tmp_path, protocol, batches, "cpu")
    assert dataset.requests == [0, 1, 4]
    summary = frozen.summarize_batches(frozen.load_batches(tmp_path, protocol), protocol)
    assert summary["batch_sizes"] == [2, 2, 1] and summary["input_gradient_calls"] == 9
    with pytest.raises(ValueError, match="another checkpoint or protocol"):
        frozen.load_batches(tmp_path, replace(protocol, checkpoint_sha256="wrong"))
    path = frozen.batch_path(tmp_path, 1)
    data = read_json(path)
    data["record"]["images"][0]["robust_correct"] = not data["record"]["images"][0]["robust_correct"]
    write_json(path, data)
    with pytest.raises(ValueError, match="digest mismatch"):
        frozen.load_batches(tmp_path, protocol)


def test_official_batch_budget():
    p = frozen.BatchProtocol("seal", "checkpoint", "official_test", [0] * 10000)
    assert p.batch_count == 79 and p.bounds(78) == (9984, 10000)
    assert p.ids(78)[-1] == "official_test:9999"
    assert p.batch_count * p.settings.steps * p.settings.restarts == 11850


def test_missing_or_modified_freeze_cannot_access_the_official_loader(tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("Do not open test data during freeze checks")

    monkeypatch.setattr("torchvision.datasets.CIFAR10", unexpected)
    with pytest.raises(ValueError, match="freeze the checkpoints"):
        evaluate(tmp_path)
    write_json(tmp_path / "campaign.json", {"plan": {}})
    write_json(tmp_path / "frozen" / "manifest.json", {"freeze": {"sample_count": 10000}, "digest": "not the digest"})
    with pytest.raises(ValueError, match="Frozen campaign identity"):
        evaluate(tmp_path)


def test_load_freeze_checks_all_files_before_exposing_test_identity(tmp_path, monkeypatch):
    matrix = experiment_matrix(base_configs())
    root = tmp_path / "frozen"
    (root / "checkpoints").mkdir(parents=True)
    configs, entries, training = {}, [], {}
    for name, config in matrix.items():
        configs[name] = digest(config.resolved())
        write_json(root / "configs" / f"{name}.yaml", config.resolved())
        checkpoint = root / "checkpoints" / f"{name}.pt"
        checkpoint.write_bytes(b"checkpoint fixture " + name.encode())
        selection = {"epoch": 1, "metric": "validation", "score": 1, "sample_count": 256, "sha256": file_hash(checkpoint)}
        entry = {**selection, "name": name, "method": config.attack["method"], "l2": config.optimizer["l2"],
                 "seed": config.randomness["seed"], "run_id": name, "origin": "fixture", "config_hash": configs[name],
                 "checkpoint": f"checkpoints/{name}.pt", "config": f"configs/{name}.yaml"}
        entries.append(entry)
        training[name] = {"selection": selection, "run_id": name, "origin": "fixture"}
    plan = {"config_hashes": configs, "split_hash": "split", "monitor_hash": "monitor"}
    write_json(tmp_path / "campaign.json", {"plan": plan})
    training_path = root / "training_results.json"
    write_json(training_path, training)
    identity = {"source": "fixture"}
    body = {"campaign_digest": digest(plan), "split_hash": "split", "monitor_hash": "monitor", "selected": entries,
            "settings": frozen.FINAL_SETTINGS.metadata(), "batch_size": 128, "test_set_used_for_inference": False,
            "training_results_sha256": file_hash(training_path), "test_dataset": identity}
    write_json(root / "manifest.json", {"freeze": body, "digest": digest(body)})
    calls = []
    monkeypatch.setattr(frozen, "test_dataset_identity", lambda _: (calls.append(True), identity)[1])
    load_freeze(tmp_path)
    assert len(calls) == 1
    (root / entries[-1]["checkpoint"]).write_bytes(b"modified fixture")
    with pytest.raises(ValueError, match="Frozen checkpoint or validation evidence mismatch"):
        load_freeze(tmp_path)
    assert len(calls) == 1


def test_seed_statistics_use_sample_sd_and_l2_deltas_are_matched():
    def row(l2, seed, score):
        return {"method": "fgsm", "l2": l2, "seed": seed, "name": f"{l2}-{seed}", "learning_rate": .05,
                "training_epochs": 20, "train_examples": 900000, "optimizer_updates": 7040,
                "train_input_gradient_calls": 7040, "train_seconds": 100., "clean_validation_accuracy": score,
                "monitor_robust_accuracy": score, "test_clean_accuracy": score, "test_robust_accuracy": score}

    rows = [row(.0005, 0, .1), row(.0005, 1, .2), row(.0005, 2, .3), row(0., 0, .15)]
    first, single = seed_statistics(rows)
    assert first["test_robust_accuracy_mean"] == pytest.approx(.2)
    assert first["test_robust_accuracy_sample_sd"] == pytest.approx(.1)
    assert single["test_robust_accuracy_sample_sd"] is None
    pair, = ablation_pairs(rows)
    assert pair["delta_test_robust_accuracy_pp"] == pytest.approx(5.)
    assert pair["delta_train_input_gradient_calls"] == 0
