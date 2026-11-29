"""Batch evidence and restart accounting for a sealed final evaluation."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import math
import time

from torch.utils.data import Subset
from torchvision.datasets import CIFAR10
from torchvision.datasets.utils import check_integrity

from eiaoar.data import make_loader, validate_batch
from eiaoar.evaluation.pgd import PGDSettings, batched, describe_failure, pgd_batch
from eiaoar.runtime import digest, write_json
from eiaoar.week2_diagnostics import assert_unchanged, snapshot

TEST_COUNT = 10000
TEST_BATCH_SIZE = 128
TEST_SOURCE = "official_test"
FINAL_SETTINGS = PGDSettings(epsilon=8/255, alpha=2/255, steps=50, restarts=3, start_seed=596)


def test_dataset_identity(config):
    """Bind evaluation to the verified source bytes without opening a test loader."""
    root = config.data_root / CIFAR10.base_folder
    files = {}
    for filename, md5 in [*CIFAR10.test_list, (CIFAR10.meta["filename"], CIFAR10.meta["md5"])]:
        path = root / filename
        if not check_integrity(str(path), md5):
            raise ValueError(f"Missing or corrupt official CIFAR-10 test source: {path}")
        with path.open("rb") as handle:
            files[filename] = {"md5": md5, "sha256": hashlib.file_digest(handle, "sha256").hexdigest()}
    return {"dataset": "CIFAR-10", "source": TEST_SOURCE, "sample_count": TEST_COUNT, "files": files,
            "ordered_ids_hash": digest([f"{TEST_SOURCE}:{i}" for i in range(TEST_COUNT)])}


def score_batch(model, batch, expected_ids, settings):
    expected_ids = list(expected_ids)
    images, labels, ids = batch
    validate_batch(batch)
    if list(ids) != expected_ids or len(set(expected_ids)) != len(expected_ids):
        raise ValueError("Evaluation batch IDs do not match the expected order")
    started = time.perf_counter()
    result = pgd_batch(model, images, labels, ids, settings)
    rows = []
    for identity, label, clean, survived, robust, clean_ce, max_ce, failure in zip(
        ids, labels.tolist(), result["clean_correct"].tolist(), result["restart_survived"].T.tolist(),
        result["robust_correct"].tolist(), result["clean_ce"].tolist(), result["max_ce"].tolist(),
        result["first_failure"].tolist(), strict=True,
    ):
        rows.append({"source_id": identity, "label": label, "clean_correct": clean, "restart_survived": survived,
                     "robust_correct": robust, "clean_ce": clean_ce, "max_ce": max_ce,
                     "first_failure": describe_failure(failure, settings.steps)})
    return {"images": rows, "input_gradient_calls": result["input_gradient_calls"], "max_linf": result["max_linf"],
            "elapsed_seconds": time.perf_counter() - started}


@dataclass(frozen=True)
class BatchProtocol:
    """The complete correspondence between stored shards and a fixed evaluation set."""

    freeze_digest: str
    checkpoint_sha256: str
    source: str
    labels: Sequence[int]
    batch_size: int = TEST_BATCH_SIZE
    settings: PGDSettings = FINAL_SETTINGS
    evaluator_source_hash: str | None = None

    @property
    def batch_count(self):
        return math.ceil(len(self.labels) / self.batch_size)

    def bounds(self, number):
        if not 0 <= number < self.batch_count:
            raise ValueError(f"Unexpected evaluation batch {number}")
        return number * self.batch_size, min((number + 1) * self.batch_size, len(self.labels))

    def ids(self, number):
        first, last = self.bounds(number)
        return [f"{self.source}:{i}" for i in range(first, last)]

    def identity(self, number):
        return {"freeze_digest": self.freeze_digest, "checkpoint_sha256": self.checkpoint_sha256,
                "batch": number, "settings_digest": digest(self.settings.metadata()),
                "evaluator_source_hash": self.evaluator_source_hash}

    def validate(self, body, number):
        if any(body.get(k) != v for k, v in self.identity(number).items()):
            raise ValueError(f"Batch {number} belongs to another checkpoint or protocol")
        first, last = self.bounds(number)
        rows = body["images"]
        if ([row["source_id"] for row in rows] != self.ids(number)
                or [row["label"] for row in rows] != list(self.labels[first:last])):
            raise ValueError(f"Batch {number} has incorrect data membership or labels")
        if (body["input_gradient_calls"] != self.settings.steps * self.settings.restarts
                or not 0 <= body["max_linf"] <= self.settings.epsilon + 1e-6
                or not math.isfinite(body["elapsed_seconds"]) or body["elapsed_seconds"] < 0):
            raise ValueError(f"Batch {number} has invalid timing, bounds or gradient counts")
        for row in rows:
            clean, survived, robust = row["clean_correct"], row["restart_survived"], row["robust_correct"]
            if (type(clean) is not bool or type(robust) is not bool or len(survived) != self.settings.restarts
                    or any(type(value) is not bool for value in survived) or robust != (clean and all(survived))
                    or robust != (row["first_failure"] is None)
                    or not math.isfinite(row["clean_ce"]) or not math.isfinite(row["max_ce"])
                    or not 0 <= row["clean_ce"] <= row["max_ce"]):
                raise ValueError(f"Batch {number} has inconsistent per-image evaluation results")


def batch_path(directory, number):
    return directory / f"batch_{number:03d}.json"


def write_batch(directory, protocol, number, scored):
    body = {**scored, **protocol.identity(number)}
    protocol.validate(body, number)
    write_json(batch_path(directory, number), {"record": body, "digest": digest(body)})
    return body


def load_batches(directory, protocol):
    expected = {batch_path(directory, n): n for n in range(protocol.batch_count)}
    batches = {}
    for path in sorted(directory.glob("batch_*.json")):
        if path not in expected:
            raise ValueError(f"Unexpected evaluation shard: {path}")
        saved = json.loads(path.read_text(encoding="utf-8"))
        record = saved["record"]
        if saved["digest"] != digest(record):
            raise ValueError(f"Evaluation shard digest mismatch: {path}")
        number = expected[path]
        protocol.validate(record, number)
        batches[number] = record
    return batches


def summarize_batches(batches, protocol):
    if set(batches) != set(range(protocol.batch_count)):
        raise ValueError("Incomplete evaluation batch coverage")
    images = [row for n in range(protocol.batch_count) for row in batches[n]["images"]]
    count = len(protocol.labels)
    if len(images) != count:
        raise ValueError("Incorrect number of evaluated images")
    clean = sum(row["clean_correct"] for row in images)
    robust = sum(row["robust_correct"] for row in images)
    return {"source": protocol.source, "sample_count": count,
            "ordered_ids_hash": digest([row["source_id"] for row in images]),
            "clean_correct": clean, "robust_correct": robust, "clean_accuracy": clean / count,
            "robust_accuracy": robust / count, "batch_count": protocol.batch_count,
            "batch_sizes": [len(batches[n]["images"]) for n in range(protocol.batch_count)],
            "input_gradient_calls": sum(record["input_gradient_calls"] for record in batches.values()),
            "scoring_seconds": sum(record["elapsed_seconds"] for record in batches.values()),
            "restart_correct_counts": [sum(row["restart_survived"][k] for row in images)
                                       for k in range(protocol.settings.restarts)]}


def evaluate_missing(model, dataset, config, directory, protocol, batches, device):
    missing = [n for n in range(protocol.batch_count) if n not in batches]
    if not missing:
        return
    indices = [index for n in missing for index in range(*protocol.bounds(n))]
    loader = make_loader(Subset(dataset, indices), config, device=device, batch_size=protocol.batch_size, workers=0)
    before = snapshot(model)
    for n, batch in zip(missing, loader, strict=True):
        scored = score_batch(model, batch, protocol.ids(n), protocol.settings)
        assert_unchanged(model, before)
        batches[n] = write_batch(directory, protocol, n, scored)
        if len(batches) % 20 == 0 or len(batches) == protocol.batch_count:
            print(f"Verified official-test batches: {len(batches)}/{protocol.batch_count}", flush=True)


def rehearse_on_validation(model, monitor, output):
    images, labels, ids = monitor
    before = snapshot(model)
    results = [score_batch(model, (x, y, part), part, FINAL_SETTINGS)
               for x, y, part in batched(images, labels, ids, TEST_BATCH_SIZE)]
    assert_unchanged(model, before)
    if sum(batch["input_gradient_calls"] for batch in results) != len(results) * FINAL_SETTINGS.steps * FINAL_SETTINGS.restarts:
        raise ValueError("Final evaluation rehearsal had incorrect gradient counts")
    write_json(Path(output), {"status": "passed", "subset": "validation_monitor", "sample_count": len(ids),
                              "ordered_ids_hash": digest(ids), "settings": FINAL_SETTINGS.metadata(),
                              "batch_sizes": [len(batch["images"]) for batch in results],
                              "test_set_used_for_inference": False})
