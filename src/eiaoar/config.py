"""Strict, dependency-light experiment configuration validation."""

from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
import math
import re

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "week1.yaml"


@dataclass(frozen=True)
class ExperimentConfig:
    data: dict
    randomness: dict
    model: dict
    loader: dict
    pixels: dict
    attack: dict
    optimizer: dict
    training: dict
    evaluation: dict
    monitoring: dict | None = None

    def resolved(self):
        values = asdict(self)
        # Legacy presets omit the section entirely so their configuration hashes are unchanged.
        if values["monitoring"] is None:
            del values["monitoring"]
        return values

    @property
    def data_root(self):
        root = Path(self.data["root"])
        return root if root.is_absolute() else PROJECT_ROOT / root


FIELDS = {
    "data": {"name", "root", "validation_size", "split_seed", "image_shape"},
    "randomness": {"seed", "deterministic"},
    "model": {"name", "input_channels", "classes"},
    "loader": {"batch_size", "workers", "train_shuffle", "validation_shuffle", "test_shuffle"},
    "pixels": {"crop_padding", "flip_probability", "dtype", "minimum", "maximum"},
    "attack": {"method", "norm", "epsilon", "alpha", "steps", "random_start"},
    "optimizer": {"name", "momentum", "learning_rate", "l2"},
    "training": {"epochs", "lr_milestones", "lr_factor"},
    "evaluation": {"steps", "alpha", "monitoring_size", "validation_starts", "test_restarts"},
}
OPTIONAL_FIELDS = {
    "monitoring": {"subset_seed", "start_seed", "batch_size", "validation_workers"},
}
MONITORING_PROTOCOL = {"subset_seed": 595, "start_seed": 596, "batch_size": 128, "validation_workers": 0}
METHOD_CONTRACTS = {"clean": (0, None, False), "fgsm": (1, 8/255, False),
                    "rfgsm": (1, 10/255, True), "pgd7": (7, 2/255, True)}


def number(value, name):
    if isinstance(value, str):
        if not re.fullmatch(r"[0-9]+/[1-9][0-9]*", value):
            raise ValueError(f"{name}: only unsigned integer fractions such as 8/255 are accepted")
        value = float(Fraction(value))
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name}: expected a finite number")
    return float(value)


def load_config(path=DEFAULT_CONFIG):
    class UniqueLoader(yaml.SafeLoader):
        pass

    def mapping(loader, node):
        result = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node)
            if not isinstance(key, str) or key in result:
                raise ValueError(f"Duplicate or non-string configuration key: {key!r}")
            result[key] = loader.construct_object(value_node)
        return result

    UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping)
    values = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=UniqueLoader)
    return validate_config(values)


def validate_config(values):
    from copy import deepcopy
    values = deepcopy(values)
    if not isinstance(values, dict) or not set(FIELDS) <= set(values) <= set(FIELDS) | set(OPTIONAL_FIELDS):
        raise ValueError("Configuration sections must be exactly: " + ", ".join(FIELDS)
                         + " (optional: " + ", ".join(OPTIONAL_FIELDS) + ")")
    if values.get("monitoring") is not None:
        monitoring = values["monitoring"]
        if not isinstance(monitoring, dict) or set(monitoring) != OPTIONAL_FIELDS["monitoring"]:
            raise ValueError(f"monitoring: required fields are {sorted(OPTIONAL_FIELDS['monitoring'])}; unknown/missing keys rejected")
        for key, expected in MONITORING_PROTOCOL.items():
            if type(monitoring[key]) is not int or monitoring[key] != expected:
                raise ValueError(f"monitoring.{key}: fixed protocol requires {expected!r}")
    else:
        values.pop("monitoring", None)
    for section, fields in FIELDS.items():
        if not isinstance(values[section], dict) or set(values[section]) != fields:
            raise ValueError(f"{section}: required fields are {sorted(fields)}; unknown/missing keys rejected")

    def integer(section, key, low=0, high=None):
        v = values[section][key]
        if type(v) is not int or v < low or (high is not None and v > high):
            raise ValueError(f"{section}.{key}: invalid integer {v!r}")

    def equal(section, key, expected):
        if type(values[section][key]) is not type(expected) or values[section][key] != expected:
            raise ValueError(f"{section}.{key}: fixed protocol requires {expected!r}")

    for section, keys in {"data": ["split_seed"], "randomness": ["seed"]}.items():
        for key in keys:
            integer(section, key, 0, 2**32 - 1)
    integer("loader", "batch_size", 1)
    integer("loader", "workers")
    integer("training", "epochs", 1)
    integer("attack", "steps")
    for key in ("train_shuffle", "validation_shuffle", "test_shuffle"):
        if type(values["loader"][key]) is not bool:
            raise ValueError(f"loader.{key}: expected boolean")
    if type(values["randomness"]["deterministic"]) is not bool:
        raise ValueError("randomness.deterministic: expected boolean")
    if type(values["attack"]["random_start"]) is not bool:
        raise ValueError("attack.random_start: expected boolean")
    for section, key, expected in [
        ("data", "name", "CIFAR-10"), ("data", "validation_size", 5000),
        ("model", "input_channels", 3), ("model", "classes", 10),
        ("pixels", "crop_padding", 4), ("pixels", "dtype", "float32"),
        ("attack", "norm", "linf"), ("optimizer", "name", "sgd"),
        ("loader", "train_shuffle", True), ("loader", "validation_shuffle", False),
        ("loader", "test_shuffle", False), ("evaluation", "steps", 50),
        ("evaluation", "monitoring_size", 256), ("evaluation", "validation_starts", 1),
        ("evaluation", "test_restarts", 3),
    ]:
        equal(section, key, expected)
    if values["model"]["name"] not in ("small_cnn_v1", "small_cnn_v2", "small_cnn_v3"):
        raise ValueError("model.name must be small_cnn_v1, small_cnn_v2, or small_cnn_v3")
    if values["data"]["image_shape"] != [3, 32, 32] or any(type(x) is not int for x in values["data"]["image_shape"]):
        raise ValueError("data.image_shape must be [3, 32, 32]")
    if not isinstance(values["data"]["root"], str) or not values["data"]["root"].strip():
        raise ValueError("data.root must be a nonempty path")
    for section, keys in {
        "pixels": ["minimum", "maximum", "flip_probability"],
        "attack": ["epsilon"], "optimizer": ["momentum", "learning_rate", "l2"],
        "training": ["lr_factor"], "evaluation": ["alpha"],
    }.items():
        for key in keys:
            values[section][key] = number(values[section][key], f"{section}.{key}")
    for section, key, expected in [
        ("pixels", "minimum", 0.), ("pixels", "maximum", 1.), ("pixels", "flip_probability", .5),
        ("attack", "epsilon", 8/255), ("optimizer", "momentum", .9),
        ("training", "lr_factor", .1), ("evaluation", "alpha", 2/255),
    ]:
        if values[section][key] != expected:
            raise ValueError(f"{section}.{key}: fixed protocol requires {expected}")
    if values["optimizer"]["learning_rate"] not in (.01, .05, .1):
        raise ValueError("learning_rate must be one of 0.01, 0.05, 0.1")
    if values["optimizer"]["l2"] not in (0., .0005):
        raise ValueError("l2 must be 0 or 0.0005")
    milestones = values["training"]["lr_milestones"]
    if not isinstance(milestones, list) or [number(x, "lr_milestones") for x in milestones] != [.5, .75]:
        raise ValueError("lr_milestones must be [0.5, 0.75]")
    methods = METHOD_CONTRACTS
    method = values["attack"]["method"]
    if not isinstance(method, str) or method not in methods:
        raise ValueError("attack.method must be clean, fgsm, rfgsm, or pgd7")
    if values["attack"]["alpha"] is not None:
        values["attack"]["alpha"] = number(values["attack"]["alpha"], "attack.alpha")
    actual = tuple(values["attack"][k] for k in ("steps", "alpha", "random_start"))
    if actual != methods[method]:
        raise ValueError(f"Incompatible settings for {method}: expected steps/alpha/random_start={methods[method]}")
    if values["optimizer"]["l2"] == 0 and method not in ("fgsm", "pgd7"):
        raise ValueError("No-decay ablations are specified only for fgsm and pgd7")
    return ExperimentConfig(**values)


def with_method(config, method, batch_size=None, workers=None):
    """Derive diagnostics through the same validator used by YAML loading."""
    if method not in METHOD_CONTRACTS:
        raise ValueError(f"Unsupported method: {method}")
    values = config.resolved()
    steps, alpha, start = METHOD_CONTRACTS[method]
    values["attack"].update(method=method, steps=steps, alpha=alpha, random_start=start)
    if batch_size is not None:
        values["loader"]["batch_size"] = batch_size
    if workers is not None:
        values["loader"]["workers"] = workers
    return validate_config(values)


def with_learning_rate(config, learning_rate):
    values = config.resolved()
    values["optimizer"]["learning_rate"] = learning_rate
    return validate_config(values)


def require_monitoring(config):
    if config.monitoring is None:
        raise ValueError("Week 3 commands require a preset with a monitoring section (configs/week3/*.yaml)")


def require_clean(config):
    if config.attack["method"] != "clean":
        raise ValueError("Week 1 diagnostics support clean mode only; adversarial training starts in Week 2")
