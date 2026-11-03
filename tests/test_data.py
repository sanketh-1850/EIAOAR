from dataclasses import replace
import json
import numpy as np
import pytest
import torch
from PIL import Image
from torchvision.datasets import CIFAR10
from torchvision.transforms import v2

from eiaoar.data import (IndexedImages, check_data, development_loaders, expected_split,
                        load_split, make_loader, manifest_path, prepare_data, transform, validate_batch)
from eiaoar.runtime import seed_everything


class TinyImages:
    def __len__(self):
        return 11

    def __getitem__(self, index):
        pixels = np.zeros((32, 32, 3), dtype=np.uint8)
        pixels[:, :16] = 255
        return Image.fromarray(pixels), index % 10


def test_split_membership_and_seed_isolation(config):
    a = expected_split(config.data["split_seed"])
    assert len(a["train"]) == 45000 and len(a["validation"]) == 5000
    assert len(set(a["train"])) == 45000
    assert not set(a["train"]) & set(a["validation"])
    assert set(a["train"]) | set(a["validation"]) == set(range(50000))
    changed = replace(config, randomness={**config.randomness, "seed": 7})
    assert a == expected_split(changed.data["split_seed"])


def test_manifest_conflict_preserved(config, tmp_path):
    config = replace(config, data={**config.data, "root": str(tmp_path)})
    initial = load_split(config, create=True)
    path = manifest_path(config)
    content = path.read_bytes()
    assert load_split(config) == initial
    assert path.read_bytes() == content
    bad = json.loads(content)
    bad["train"][0] = bad["validation"][0]
    path.write_text(json.dumps(bad))
    corrupted = path.read_bytes()
    with pytest.raises(ValueError, match="Conflicting"):
        load_split(config, create=True)
    assert path.read_bytes() == corrupted


def test_transform_protocol_and_validation_determinism():
    image, label = TinyImages()[0]
    validation = transform(False)
    a, b = validation(image), validation(image)
    assert torch.equal(a, b)
    assert a.dtype == torch.float32 and a.shape == (3, 32, 32)
    assert a.min() == 0 and a.max() == 1
    training = transform(True)
    crop = next(t for t in training.transforms if isinstance(t, v2.RandomCrop))
    flip = next(t for t in training.transforms if isinstance(t, v2.RandomHorizontalFlip))
    assert crop.padding == [4, 4, 4, 4] and crop.padding_mode == "constant" and flip.p == .5
    samples = [training(image) for _ in range(10)]
    assert any(not torch.equal(samples[0], item) for item in samples[1:])


def test_loader_coverage_partial_batch_order_and_repeatability(config):
    dataset = IndexedImages(TinyImages(), range(11))
    batches = list(make_loader(dataset, config, batch_size=4))
    assert [len(batch[0]) for batch in batches] == [4, 4, 3]
    assert [i for b in batches for i in b[2]] == [f"official_train:{i}" for i in range(11)]
    for batch in batches:
        validate_batch(batch)
    def draw():
        seed_everything(0)
        train = IndexedImages(TinyImages(), range(11), training=True)
        return list(make_loader(train, config, training=True, batch_size=4))
    a, b = draw(), draw()
    assert all(torch.equal(x[0], y[0]) and x[2] == y[2] for x, y in zip(a, b))


def test_invalid_batch_rejected():
    with pytest.raises(ValueError):
        validate_batch((torch.full((2, 3, 32, 32), 2.), torch.zeros(2, dtype=torch.long), ["a", "b"]))


def test_missing_or_bad_checksum_fails_without_download(config, tmp_path, monkeypatch):
    config = replace(config, data={**config.data, "root": str(tmp_path)})
    calls = []
    def fail(*args, **kwargs):
        calls.append(kwargs["download"])
        raise RuntimeError("Dataset not found or corrupted")
    monkeypatch.setattr("eiaoar.data.CIFAR10.__init__", fail)
    with pytest.raises(RuntimeError, match="missing or corrupt"):
        prepare_data(config)
    assert calls == [False]


def test_development_interface_never_loads_official_test(config, tmp_path, monkeypatch):
    config = replace(config, data={**config.data, "root": str(tmp_path)})
    load_split(config, create=True)
    def fake(root, train, download):
        assert train is True and download is False
        return TinyImages()
    monkeypatch.setattr("eiaoar.data.CIFAR10", fake)
    assert set(development_loaders(config)) == {"train", "validation"}


@pytest.mark.integration
def test_real_dataset_integrity_and_manifest(config):
    result = prepare_data(config)
    assert result["integrity"] is True
    assert result["splits"]["official_train"]["count"] == 50000
    assert result["splits"]["official_test"]["count"] == 10000
    assert result["manifest_hash"] == load_split(config)["hash"]


@pytest.mark.integration
def test_real_windows_two_worker_loader(config):
    seed_everything(0)
    loader = development_loaders(config, workers=2, batch_size=8)["train"]
    iterator = iter(loader)
    try:
        batch = next(iterator)
        validate_batch(batch)
        assert all(i.startswith("official_train:") for i in batch[2])
    finally:
        del iterator
