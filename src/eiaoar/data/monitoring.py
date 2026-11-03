"""Persisted 256-image validation monitoring subset (never the official test set)."""

import json

import numpy as np
from torch.utils.data import DataLoader

from eiaoar.data import IndexedImages, load_split, make_loader, validate_batch
from eiaoar.runtime import canonical, digest, write_json

ALGORITHM = "numpy.default_rng.PCG64.choice(validation_indices, size, replace=False).sorted.v1"


def expected_monitor(split, seed, size):
    chosen = np.random.default_rng(seed).choice(np.asarray(split["validation"]), size=size, replace=False)
    indices = sorted(int(x) for x in chosen)
    body = {"dataset": "CIFAR-10", "source": "official_train", "parent_subset": "validation",
            "parent_split_seed": split["seed"], "parent_split_hash": split["hash"],
            "algorithm": ALGORITHM, "seed": seed, "size": size, "order": "ascending source index",
            "indices": indices}
    return {**body, "hash": digest(body)}


def monitor_path(config):
    return (config.data_root / "manifests" /
            f"cifar10_seed{config.data['split_seed']}_monitor{config.monitoring['subset_seed']}_n{config.evaluation['monitoring_size']}.json")


def verify_membership(monitor, split):
    indices = monitor["indices"]
    validation, train = set(split["validation"]), set(split["train"])
    if len(indices) != monitor["size"] or len(set(indices)) != len(indices) or indices != sorted(indices):
        raise ValueError("Monitoring subset must contain unique, canonically sorted indices")
    if not set(indices) <= validation or set(indices) & train:
        raise ValueError("Monitoring subset must lie entirely within validation and outside training")


def load_monitor(config, create=False):
    if config.monitoring is None:
        raise ValueError("Monitoring subset requires a Week 3 preset")
    split = load_split(config)
    expected = expected_monitor(split, config.monitoring["subset_seed"], config.evaluation["monitoring_size"])
    verify_membership(expected, split)
    path = monitor_path(config)
    if path.exists():
        stored = json.loads(path.read_text(encoding="utf-8"))
        if canonical(stored) != canonical(expected):
            raise ValueError(f"Conflicting monitoring manifest; preserved without changes: {path}")
        verify_membership(stored, split)
        return stored
    if not create:
        raise FileNotFoundError("Monitoring manifest missing; run prepare-monitor (or train-monitored) first")
    write_json(path, expected)
    return expected


def monitor_ids(monitor):
    return [f"official_train:{i}" for i in monitor["indices"]]


def deterministic_tensors(config, indices):
    """Deterministic validation preprocessing: no augmentation, no shuffling, no dropped batch."""
    from torchvision.datasets import CIFAR10
    base = CIFAR10(str(config.data_root), train=True, download=False)
    dataset = IndexedImages(base, indices, training=False)
    loader = DataLoader(dataset, batch_size=len(indices), shuffle=False, drop_last=False, num_workers=0)
    images, labels, ids = next(iter(loader))
    validate_batch((images, labels, ids))
    return images, labels, list(ids)


def monitor_tensors(config, monitor):
    images, labels, ids = deterministic_tensors(config, monitor["indices"])
    if ids != monitor_ids(monitor):
        raise ValueError("Monitoring tensors do not match manifest order")
    return images, labels, ids


def validation_loader(config, device="cpu", limit=None):
    split = load_split(config)
    from torchvision.datasets import CIFAR10
    base = CIFAR10(str(config.data_root), train=True, download=False)
    indices = split["validation"] if limit is None else split["validation"][:limit]
    workers = config.monitoring["validation_workers"] if config.monitoring else config.loader["workers"]
    loader = make_loader(IndexedImages(base, indices, training=False), config, False, device, workers=workers)
    return loader, [f"official_train:{i}" for i in indices]


