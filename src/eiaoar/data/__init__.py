"""Verified CIFAR-10, immutable split membership and pixel-space loaders."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import CIFAR10
from torchvision.transforms import v2

from eiaoar.runtime import canonical, digest, seed_worker, write_json


def expected_split(seed):
    indices = np.random.default_rng(seed).permutation(50000)
    membership = {"train": sorted(indices[5000:].tolist()), "validation": sorted(indices[:5000].tolist())}
    body = {"dataset": "CIFAR-10", "source": "official_train", "source_count": 50000,
            "algorithm": "numpy.default_rng.PCG64.permutation.first5000.v1", "seed": seed,
            "counts": {"train": 45000, "validation": 5000, "official_test": 10000}, **membership}
    return {**body, "hash": digest(body)}


def manifest_path(config):
    return config.data_root / "manifests" / f"cifar10_seed{config.data['split_seed']}.json"


def load_split(config, create=False):
    import json
    path = manifest_path(config)
    expected = expected_split(config.data["split_seed"])
    if path.exists():
        stored = json.loads(path.read_text(encoding="utf-8"))
        if canonical(stored) != canonical(expected):
            raise ValueError(f"Conflicting split manifest; preserved without changes: {path}")
        return stored
    if not create:
        raise FileNotFoundError("Split manifest missing; run prepare-data first")
    write_json(path, expected)
    return expected


def transform(training):
    operations = [v2.ToImage()]
    if training:
        operations += [v2.RandomCrop(32, padding=4, padding_mode="constant", fill=0), v2.RandomHorizontalFlip(.5)]
    return v2.Compose(operations + [v2.ToDtype(torch.float32, scale=True), v2.ToPureTensor()])


class IndexedImages(Dataset):
    def __init__(self, base, indices, training=False, source="official_train"):
        self.base = base
        self.indices = list(indices)
        self.transform = transform(training)
        self.source = source

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        original = self.indices[index]
        image, label = self.base[original]
        return self.transform(image), label, f"{self.source}:{original}"


def make_loader(dataset, config, training=False, device="cpu", batch_size=None, workers=None):
    generator = torch.Generator().manual_seed(config.randomness["seed"])
    return DataLoader(dataset, batch_size=batch_size or config.loader["batch_size"],
                      num_workers=config.loader["workers"] if workers is None else workers,
                      shuffle=training and config.loader["train_shuffle"], drop_last=False,
                      pin_memory=device == "cuda", persistent_workers=False,
                      worker_init_fn=seed_worker, generator=generator)


def development_loaders(config, device="cpu", batch_size=None, workers=None):
    split = load_split(config)
    base = CIFAR10(str(config.data_root), train=True, download=False)
    train = IndexedImages(base, split["train"], training=True)
    validation = IndexedImages(base, split["validation"], training=False)
    return {"train": make_loader(train, config, True, device, batch_size, workers),
            "validation": make_loader(validation, config, False, device, batch_size, workers)}


def prepare_data(config, download=False):
    # Check an existing manifest before any download; a conflict must never be replaced.
    if manifest_path(config).exists():
        load_split(config)
    root = config.data_root
    extracted = root / CIFAR10.base_folder
    if download and extracted.exists():
        # Existing extracted data must pass integrity instead of being silently repaired.
        download = False
    try:
        train = CIFAR10(str(root), train=True, download=download)
        test = CIFAR10(str(root), train=False, download=False)
    except RuntimeError as error:
        raise RuntimeError(f"CIFAR-10 missing or corrupt at {root}; use prepare-data --download for a missing dataset. {error}") from error
    report = {"source_url": CIFAR10.url, "archive_md5": CIFAR10.tgz_md5,
              "integrity": True, "splits": {}}
    for name, dataset, count in (("official_train", train, 50000), ("official_test", test, 10000)):
        labels = np.asarray(dataset.targets)
        if dataset.data.shape != (count, 32, 32, 3) or dataset.data.dtype != np.uint8:
            raise ValueError(f"Invalid {name} image count/shape/dtype")
        if labels.shape != (count,) or labels.dtype.kind not in "iu" or set(labels.tolist()) != set(range(10)):
            raise ValueError(f"Invalid {name} labels")
        if dataset.classes != ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']:
            raise ValueError("Unexpected CIFAR-10 class mapping")
        class_counts = np.bincount(labels, minlength=10).tolist()
        if class_counts != [count // 10] * 10:
            raise ValueError(f"Unexpected {name} class counts")
        report["splits"][name] = {"count": count, "shape": list(dataset.data.shape),
                                        "dtype": str(dataset.data.dtype), "class_counts": class_counts}
    import torchvision
    report["torchvision_version"] = torchvision.__version__
    split = load_split(config, create=True)
    report["manifest_hash"] = split["hash"]
    report["manifest_path"] = str(manifest_path(config))
    acquisition = root / "acquisition.json"
    if acquisition.exists():
        import json
        report["acquisition"] = json.loads(acquisition.read_text(encoding="utf-8"))
    return report


def validate_batch(batch):
    images, labels, ids = batch
    if images.ndim != 4 or tuple(images.shape[1:]) != (3, 32, 32) or images.dtype != torch.float32:
        raise ValueError("Invalid batch image shape/dtype")
    if not torch.isfinite(images).all() or images.min() < 0 or images.max() > 1:
        raise ValueError("Images must be finite pixels in [0,1]")
    if labels.shape != (images.shape[0],) or labels.dtype != torch.int64 or labels.min() < 0 or labels.max() > 9:
        raise ValueError("Invalid batch labels")
    if len(ids) != len(images):
        raise ValueError("Missing source identifiers")


def check_data(config):
    report = prepare_data(config, download=False)
    loaders = development_loaders(config)
    # The official test loader exists only for structural traversal, never model inference.
    test = CIFAR10(str(config.data_root), train=False, download=False)
    loaders["official_test"] = make_loader(IndexedImages(test, range(10000), source="official_test"), config)
    split = load_split(config)
    coverage = {}
    for name, loader in loaders.items():
        seen = []
        for batch in loader:
            validate_batch(batch)
            seen.extend(batch[2])
        source = "official_test" if name == "official_test" else "official_train"
        indices = range(10000) if name == "official_test" else split[name]
        expected = [f"{source}:{index}" for index in indices]
        if len(seen) != len(expected) or len(set(seen)) != len(seen) or set(seen) != set(expected):
            raise ValueError(f"Invalid loader coverage: {name}")
        if name != "train" and seen != expected:
            raise ValueError(f"Unexpected evaluation ordering: {name}")
        coverage[name] = {"count": len(seen), "unique": len(set(seen)), "order_hash": digest(seen)}
    report["coverage"] = coverage
    report["test_use"] = "Structural checks only; no model inference, losses, accuracy or previews"
    return report


def save_previews(config, output):
    from PIL import Image, ImageDraw
    split = load_split(config)
    base = CIFAR10(str(config.data_root), train=True, download=False)
    for name in ("train", "validation"):
        dataset = IndexedImages(base, split[name][:16], training=name == "train")
        canvas = Image.new("RGB", (4 * 180, 4 * 165), "white")
        draw = ImageDraw.Draw(canvas)
        for i in range(16):
            image, label, source_id = dataset[i]
            pixels = (image.permute(1, 2, 0).numpy() * 255).round().astype("uint8")
            x, y = (i % 4) * 180, (i // 4) * 165
            canvas.paste(Image.fromarray(pixels).resize((128, 128), Image.Resampling.NEAREST), (x, y))
            draw.text((x, y + 129), f"{label}: {base.classes[label]}", fill="black")
            draw.text((x, y + 144), source_id, fill="black")
        canvas.save(Path(output) / f"{name}_preview.png")
