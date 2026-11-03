import pytest
import yaml

from eiaoar.config import DEFAULT_CONFIG, load_config, number, require_clean


def save(tmp_path, data):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_default_config(config):
    assert config.attack["epsilon"] == 8/255
    assert config.loader["batch_size"] == 64


@pytest.mark.parametrize("section,key,value", [
    ("loader", "batch_size", 0), ("loader", "workers", -1),
    ("loader", "batch_size", True), ("randomness", "seed", -1),
    ("randomness", "seed", 2**32), ("randomness", "deterministic", "yes"),
    ("training", "epochs", 0), ("attack", "steps", -1),
    ("attack", "method", "autoattack"), ("attack", "epsilon", "8/0"),
    ("attack", "epsilon", float("nan")), ("optimizer", "learning_rate", float("inf")),
    ("model", "classes", 100), ("model", "name", "resnet"),
    ("data", "validation_size", 4000), ("data", "image_shape", [32, 32, 3]),
    ("loader", "validation_shuffle", True), ("loader", "test_shuffle", True),
    ("attack", "alpha", "8/255"), ("evaluation", "test_restarts", 0),
    ("evaluation", "validation_starts", 2), ("pixels", "flip_probability", .7),
    ("optimizer", "l2", -.1), ("training", "lr_milestones", [.25, .5]),
])
def test_reject_invalid(tmp_path, section, key, value):
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text())
    raw[section][key] = value
    with pytest.raises(ValueError):
        load_config(save(tmp_path, raw))


def test_unknown_and_duplicate_keys(tmp_path):
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text())
    raw["loader"]["typo"] = 1
    with pytest.raises(ValueError):
        load_config(save(tmp_path, raw))
    path = tmp_path / "duplicate.yaml"
    path.write_text(DEFAULT_CONFIG.read_text() + "\nmodel: {}\n")
    with pytest.raises(ValueError, match="Duplicate"):
        load_config(path)


@pytest.mark.parametrize("method,steps,alpha,start", [
    ("clean", 0, None, False), ("fgsm", 1, "8/255", False),
    ("rfgsm", 1, "10/255", True), ("pgd7", 7, "2/255", True),
])
def test_method_contract(tmp_path, method, steps, alpha, start):
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text())
    raw["attack"].update(method=method, steps=steps, alpha=alpha, random_start=start)
    config = load_config(save(tmp_path, raw))
    if method != "clean":
        with pytest.raises(ValueError, match="Week 1"):
            require_clean(config)


def test_fraction_parser_never_evaluates_code():
    with pytest.raises(ValueError):
        number("__import__('os').system('whoami')", "epsilon")
