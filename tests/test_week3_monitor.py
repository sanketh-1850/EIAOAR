from dataclasses import replace
import json

import pytest
import yaml

from eiaoar.config import PROJECT_ROOT, load_config, validate_config, with_method
from eiaoar.data import load_split
from eiaoar.data.monitoring import expected_monitor, load_monitor, monitor_path
from eiaoar.runtime import digest

WEEK3 = PROJECT_ROOT / "configs" / "week3"


def local(config, tmp_path):
    cfg = replace(config, data={**config.data, "root": str(tmp_path / "data")})
    load_split(cfg, create=True)
    return cfg


def test_subset_membership_order_and_stability(tmp_path):
    cfg = local(load_config(WEEK3 / "clean.yaml"), tmp_path)
    monitor = load_monitor(cfg, create=True)
    split = load_split(cfg)
    assert len(monitor["indices"]) == len(set(monitor["indices"])) == 256
    assert monitor["indices"] == sorted(monitor["indices"])
    assert set(monitor["indices"]) <= set(split["validation"]) and not set(monitor["indices"]) & set(split["train"])
    assert monitor["parent_split_hash"] == split["hash"] and monitor["seed"] == 595
    # Independent of training seed and method.
    other = replace(with_method(cfg, "pgd7"), randomness={**cfg.randomness, "seed": 7})
    assert load_monitor(other)["hash"] == monitor["hash"]
    assert expected_monitor(split, 595, 256) == monitor


def test_conflicting_manifest_refused_and_preserved(tmp_path):
    cfg = local(load_config(WEEK3 / "fgsm.yaml"), tmp_path)
    load_monitor(cfg, create=True)
    path = monitor_path(cfg)
    stored = json.loads(path.read_text())
    stored["indices"][0] = stored["indices"][1] - 1
    path.write_text(json.dumps(stored))
    tampered = path.read_text()
    with pytest.raises(ValueError, match="Conflicting monitoring manifest"):
        load_monitor(cfg, create=True)
    assert path.read_text() == tampered


def test_missing_manifest_requires_creation(tmp_path):
    cfg = local(load_config(WEEK3 / "clean.yaml"), tmp_path)
    with pytest.raises(FileNotFoundError):
        load_monitor(cfg)


def test_legacy_presets_load_without_monitoring_and_keep_hashes():
    for name in ("week1.yaml", "week2.yaml"):
        config = load_config(PROJECT_ROOT / "configs" / name)
        assert config.monitoring is None and "monitoring" not in config.resolved()
    # Hash recorded for the committed Week 2 preset before Week 3 changes.
    assert digest(load_config(PROJECT_ROOT / "configs" / "week2.yaml").resolved()) == \
        "9b7ba6732013babd830a536317c8739ddb25a9cc666d893d215823fd0d152a54"


@pytest.mark.parametrize("key,value", [("subset_seed", 1), ("start_seed", 595), ("batch_size", 64),
                                       ("validation_workers", 2), ("typo", 0)])
def test_monitoring_section_validated(key, value):
    raw = yaml.safe_load((WEEK3 / "clean.yaml").read_text())
    raw["monitoring"][key] = value
    with pytest.raises(ValueError, match="monitoring"):
        validate_config(raw)


def test_week3_presets_share_all_but_method():
    from eiaoar.week3 import preset_paths
    paths, configs = preset_paths(WEEK3)
    assert set(configs) == {"clean", "fgsm", "rfgsm", "pgd7"}
    for method, config in configs.items():
        assert config.attack["method"] == method and config.loader["batch_size"] == 128
        assert config.loader["workers"] == 2 and config.training["epochs"] == 20
        assert config.monitoring == {"subset_seed": 595, "start_seed": 596, "batch_size": 128, "validation_workers": 0}


def test_pgd50_is_not_a_training_method():
    raw = yaml.safe_load((WEEK3 / "pgd7.yaml").read_text())
    raw["attack"].update(method="pgd50", steps=50)
    with pytest.raises(ValueError, match="attack.method"):
        validate_config(raw)
    with pytest.raises(ValueError, match="Unsupported"):
        with_method(load_config(WEEK3 / "pgd7.yaml"), "pgd50")


def test_evaluation_subsets_exclude_official_test():
    from eiaoar.week3 import subset_tensors
    with pytest.raises(ValueError, match="validation data only"):
        subset_tensors(load_config(WEEK3 / "clean.yaml"), "test")


@pytest.mark.integration
def test_real_monitor_subset_tensors(config):
    from eiaoar.data.monitoring import monitor_ids, monitor_tensors
    cfg = load_config(WEEK3 / "clean.yaml")
    monitor = load_monitor(cfg, create=True)
    a = monitor_tensors(cfg, monitor)
    b = monitor_tensors(cfg, monitor)
    assert a[2] == b[2] == monitor_ids(monitor)
    assert a[0].shape == (256, 3, 32, 32) and (a[0] == b[0]).all()
