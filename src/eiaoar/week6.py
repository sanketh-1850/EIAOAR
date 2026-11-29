"""Audit the frozen study and package the evidence for offline replay."""

import argparse
from collections import Counter
import csv
import hashlib
import math
from pathlib import Path
import shutil
from statistics import mean, stdev
import subprocess
import sys
import traceback
from zipfile import ZIP_DEFLATED, ZipFile

from eiaoar.config import PROJECT_ROOT, load_config
from eiaoar.runtime import digest, write_json
from eiaoar.week4 import file_hash, preflight, read_json, run_stage
from eiaoar.week5 import DECAY, GROUPS, experiment_id

FREEZE = "9b451a7ebe6a4b1b1df6f4ef14c4b74d005e49e2813b6fed845048916dcc22cc"
SOURCE_COMMITS = {"week4": "1df2e831d349144bcfb252d7fb33b4ac399c71da",
                  "week5": "14dec027e1f16cf38f4ae661edb05bdcd6a4770b"}
TABLES = ("final_test_metrics.csv", "main_comparison.csv", "seed_statistics.csv",
          "l2_comparison.csv", "validation_history.csv", "fgsm_drop_screen.json")
STEPS = {"clean": 0, "fgsm": 1, "rfgsm": 1, "pgd7": 7}
RATES = {"clean": .05, "fgsm": .05, "rfgsm": .01, "pgd7": .01}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def manifests(evidence, body):
    import numpy as np

    split = read_json(evidence / "split_manifest.json")
    monitor = read_json(evidence / "monitor_manifest.json")
    for manifest, key in ((split, "split_hash"), (monitor, "monitor_hash")):
        require(digest({k: v for k, v in manifest.items() if k != "hash"}) == manifest["hash"] == body[key],
                f"Invalid {key}")
    indices = np.random.default_rng(594).permutation(50000)
    validation = sorted(indices[:5000].tolist())
    require(split["seed"] == 594 and split["source"] == "official_train"
            and split["validation"] == validation and split["train"] == sorted(indices[5000:].tolist())
            and split["counts"] == {"train": 45000, "validation": 5000, "official_test": 10000},
            "Split does not reproduce the frozen 45,000 / 5,000 split")
    expected = sorted(np.random.default_rng(595).choice(validation, 256, replace=False).tolist())
    require(monitor["seed"] == 595 and monitor["source"] == "official_train"
            and monitor["parent_split_hash"] == split["hash"] and monitor["indices"] == expected,
            "Monitor must be the frozen 256-image validation subset")
    return [f"official_train:{i}" for i in expected]


def training_directory(evidence, name, run):
    archived = evidence / "training_evidence" / name
    return archived if archived.is_dir() else Path(run["experiment_dir"])


def audit_training(evidence, entry, run, body, monitor_ids, source_hash):
    from eiaoar.analysis.reference_gap import gap_statistics
    from eiaoar.training.monitored import load_for_evaluation

    name, method = entry["name"], entry["method"]
    frozen = evidence / "frozen"
    config_path, checkpoint_path = f"configs/{name}.yaml", f"checkpoints/{name}.pt"
    require((entry["config"], entry["checkpoint"]) == (config_path, checkpoint_path),
            f"Unexpected frozen artifact paths for {name}")
    config = load_config(frozen / config_path)
    checkpoint = frozen / checkpoint_path
    steps = STEPS[method]
    require(digest(config.resolved()) == entry["config_hash"] and config.model["name"] == "small_cnn_v3"
            and (config.attack["method"], config.attack["steps"], config.randomness["seed"],
                 config.optimizer["l2"], config.optimizer["learning_rate"])
            == (method, steps, entry["seed"], entry["l2"], RATES[method])
            and entry["learning_rate"] == RATES[method],
            f"Configuration differs from the frozen protocol for {name}")
    require(file_hash(checkpoint) == entry["sha256"], f"Modified checkpoint for {name}")
    _, payload, stored_config = load_for_evaluation(checkpoint, body["split_hash"])
    require(stored_config.resolved() == config.resolved()
            and (payload["run_id"], payload["completed_epoch"], payload["monitor_hash"], payload["source_hash"])
            == (entry["run_id"], entry["epoch"], body["monitor_hash"], source_hash),
            f"Checkpoint provenance mismatch for {name}")
    history = run["history"]
    metric = "validation_correct" if method == "clean" else "monitor_robust_correct"
    sample_count = 5000 if method == "clean" else 256
    selection = max(history, key=lambda row: (row[metric], -row["epoch"]))
    require([row["epoch"] for row in history] == list(range(1, 21))
            and run["status"] == "passed" and entry["run_id"] == run["run_id"]
            and (entry["epoch"], entry["metric"], entry["score"], entry["sample_count"])
            == (selection["epoch"], metric, selection[metric], sample_count)
            and entry["sha256"] == run["epoch_archives"][entry["epoch"] - 1]["sha256"]
            and payload["history"] == history[:entry["epoch"]],
            f"Selection does not match validation history for {name}")

    directory = training_directory(evidence, name, run)
    totals = Counter()
    counts = {"train_examples": 45000, "optimizer_updates": 352, "outer_backward_calls": 352,
              "validation_examples": 5000, "monitor_examples": 256, "train_input_gradient_calls": steps * 352,
              "monitor_input_gradient_calls": 100, "monitor_training_attack_input_gradient_calls": steps * 2}
    for row in history:
        epoch = row["epoch"]
        suffix = f"epoch_{epoch:03d}.json"
        cost = read_json(directory / "epoch_costs" / suffix)
        measurement = read_json(directory / "monitoring" / suffix)
        images = measurement["images"]
        settings = measurement["summary"]["settings"]
        context = f"{name}, epoch {epoch}"
        expected_lr = RATES[method] * .1 ** (int(epoch > 10) + int(epoch > 15))
        require(cost["epoch"] == epoch and cost["run_id"] == entry["run_id"] and cost["device"] == "cuda:0"
                and all(cost[k] == v for k, v in counts.items()) and row["global_step"] == 352 * epoch
                and math.isclose(row["learning_rate"], expected_lr, rel_tol=1e-12)
                and row["validation_accuracy"] == row["validation_correct"] / 5000,
                f"Budget, scheduler or phase counts differ for {context}")
        require([image["source_id"] for image in images] == monitor_ids
                and digest(images) == row["monitor_artifact_hash"]
                and (settings["steps"], settings["restarts"], settings["epsilon"], settings["alpha"],
                     settings["start_seed"]) == (50, 1, 8/255, 2/255, 596)
                and sum(image["clean_correct"] for image in images) == row["monitor_clean_correct"]
                and sum(image["robust_correct"] for image in images) == row["monitor_robust_correct"]
                and row["monitor_robust_accuracy"] == row["monitor_robust_correct"] / 256,
                f"Validation monitor differs for {context}")
        companion = measurement["training_attack"]
        if steps:
            gaps = [image["max_ce"] - image["training_attack_ce"] for image in images]
            require(companion["status"] == "measured" and companion["settings"]["seed"] == 597
                    and all(companion["settings"][k] == v for k, v in config.attack.items())
                    and all(math.isfinite(gap) and gap == i["reference_loss_gap"] for gap, i in zip(gaps, images))
                    and companion["gap"] == gap_statistics(gaps)
                    and all(row[f"reference_loss_gap_{k}"] == v for k, v in companion["gap"].items())
                    and sum(image["training_attack_correct"] for image in images) == row["monitor_training_attack_correct"],
                    f"Signed paired loss-gap evidence differs for {context}")
        else:
            require(companion["status"] == "not_applicable" and row["monitor_training_attack_correct"] is None,
                    f"Clean training has companion attack evidence for {context}")
        for key in run["committed_cost"]:
            require(math.isfinite(cost[key]) and cost[key] >= 0, f"Invalid {key} for {context}")
            totals[key] += cost[key]
    require(totals == run["committed_cost"], f"Phase totals differ for {name}")
    return {"epoch": selection["epoch"], "metric": metric, "score": selection[metric],
            "sample_count": sample_count, "epochs_audited": len(history), "cost": dict(totals)}


def score_saved_images(images, ids):
    """Count the intersection of correctness masks in saved evidence."""
    require([row["source_id"] for row in images] == ids, "Unexpected test ID order or coverage")
    clean_count = robust_count = 0
    for row in images:
        clean, survived = row["clean_correct"], row["restart_survived"]
        label = row["label"]
        require(type(clean) is bool and type(row["robust_correct"]) is bool and len(survived) == 3
                and all(type(value) is bool for value in survived) and type(label) is int and 0 <= label <= 9,
                f"Malformed image evidence for {row['source_id']}")
        robust = clean and all(survived)
        require(robust == row["robust_correct"] == (row["first_failure"] is None)
                and 0 <= row["clean_ce"] <= row["max_ce"] < math.inf,
                f"Invalid restart intersection or loss for {row['source_id']}")
        clean_count += clean
        robust_count += robust
    return clean_count, robust_count


def audit_test(directory, entry, ids, settings, source_hash, reference_labels):
    paths = [directory / f"batch_{batch:03d}.json" for batch in range(79)]
    require(set(directory.glob("batch_*.json")) == set(paths), f"Incorrect shard coverage in {directory}")
    clean = robust = calls = 0
    times, labels = [], []
    for batch, path in enumerate(paths):
        envelope = read_json(path)
        record = envelope["record"]
        require(envelope["digest"] == digest(record) and record["freeze_digest"] == FREEZE
                and record["settings_digest"] == digest(settings) and record["checkpoint_sha256"] == entry["sha256"]
                and record["evaluator_source_hash"] == source_hash and type(record["batch"]) is int
                and record["batch"] == batch and record["input_gradient_calls"] == 150
                and 0 <= record["elapsed_seconds"] < math.inf and 0 <= record["max_linf"] <= 8/255 + 1e-6,
                f"Invalid shard, bounds, timing or provenance: {path}")
        rows = record["images"]
        clean_batch, robust_batch = score_saved_images(rows, ids[batch * 128:(batch + 1) * 128])
        clean += clean_batch
        robust += robust_batch
        calls += record["input_gradient_calls"]
        times.append(record["elapsed_seconds"])
        labels.extend(row["label"] for row in rows)
    require(Counter(labels) == {i: 1000 for i in range(10)} and (reference_labels is None or labels == reference_labels),
            f"Label sequence differs across checkpoints in {directory}")
    return {"sample_count": len(ids), "batch_count": len(paths), "clean_correct": clean, "robust_correct": robust,
            "clean_accuracy": clean / len(ids), "robust_accuracy": robust / len(ids),
            "input_gradient_calls": calls, "scoring_seconds": sum(times)}, labels


def source_snapshot(evidence, run, wave, expected, destination):
    portable = evidence / "scoring_sources" / wave
    name, record = next((name, value) for name, value in run.items() if value["origin"] == wave)
    training = training_directory(evidence, name, record)
    path = portable / "provenance.json" if portable.is_dir() else training / "provenance.json"
    provenance = read_json(path)
    hashes = provenance["source_hashes"]
    require(digest(hashes) == expected, f"{wave} scoring-source inventory changed")
    for filename, sha in hashes.items():
        relative = Path(filename.replace("\\", "/"))
        require(not relative.is_absolute() and ".." not in relative.parts, f"Invalid source path: {filename}")
        if portable.is_dir():
            require(file_hash(portable / relative) == sha, f"Archived source changed: {relative}")
            continue
        blob = subprocess.check_output(["git", "show", f"{SOURCE_COMMITS[wave]}:{relative.as_posix()}"],
                                       cwd=PROJECT_ROOT)
        lf = blob.replace(b"\r\n", b"\n")
        if wave == "week5" and relative.as_posix() == "src/eiaoar/analysis/week5_results.py":
            # The post-run change only adjusted plot labels and an axis limit.
            lf = (lf.replace(b'"rfgsm": (7, -14)', b'"rfgsm": (-7, -12)')
                  .replace(b'xytext=(dx, dy), textcoords="offset points", fontsize=8)',
                           b'xytext=(dx, dy), textcoords="offset points",\n'
                           b'                          ha="right" if dx < 0 else "left", fontsize=8)')
                  .replace(b"        axis.set_ylim(bottom=-1)\n", b""))
        verified = next((data for data in (blob, lf, lf.replace(b"\n", b"\r\n"))
                         if hashlib.sha256(data).hexdigest() == sha), None)
        require(verified is not None, f"Could not reconstruct the exact {wave} source bytes for {relative}")
        target = destination / wave / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(verified)
    if not portable.is_dir():
        write_json(destination / wave / "provenance.json", provenance)
    return {"source_hash": expected, "files": len(hashes), "recorded_git": provenance["git"],
            "reconstruction_commit": SOURCE_COMMITS[wave]}


def audit_analysis(evidence, report, runs, metrics):
    with (report / "seed_statistics.csv").open(encoding="utf-8", newline="") as handle:
        seed_rows = {(row["method"], float(row["l2"])): row for row in csv.DictReader(handle)}
    require(len(seed_rows) == len(GROUPS), "Incorrect seed-summary coverage")
    for method, l2, seeds in GROUPS:
        row = seed_rows[method, l2]
        require(int(row["n"]) == len(seeds) and row["seeds"] == ",".join(map(str, seeds)),
                f"Incorrect seed summary for {method}, L2={l2}")
        for kind in ("clean_accuracy", "robust_accuracy"):
            values = [metrics[experiment_id(method, l2, seed)][kind] for seed in seeds]
            sd = row[f"test_{kind}_sample_sd"]
            require(math.isclose(float(row[f"test_{kind}_mean"]), mean(values), abs_tol=1e-12)
                    and (math.isclose(float(sd), stdev(values), abs_tol=1e-12) if len(values) > 1 else sd == ""),
                    f"Incorrect seed mean or sample deviation for {method}, L2={l2}")

    with (report / "l2_comparison.csv").open(encoding="utf-8", newline="") as handle:
        pairs = list(csv.DictReader(handle))
    require({(row["method"], int(row["seed"])) for row in pairs}
            == {(method, seed) for method, l2, seeds in GROUPS if l2 == 0 for seed in seeds}
            and len(pairs) == 4, "Incorrect matched L2 coverage")
    for row in pairs:
        method, seed = row["method"], int(row["seed"])
        before, after = experiment_id(method, DECAY, seed), experiment_id(method, 0, seed)
        require((row["default_run"], row["no_decay_run"]) == (before, after), f"Incorrect L2 pair for {method}, seed {seed}")
        configs = evidence / "frozen" / "configs"
        matched = load_config(configs / f"{before}.yaml").resolved()
        matched["optimizer"]["l2"] = 0.
        require(matched == load_config(configs / f"{after}.yaml").resolved(),
                f"More than L2 changed in the paired configs for {method}, seed {seed}")
        for kind in ("clean_accuracy", "robust_accuracy"):
            delta = 100 * (metrics[after][kind] - metrics[before][kind])
            require(math.isclose(float(row[f"delta_test_{kind}_pp"]), delta, abs_tol=1e-12),
                    f"Incorrect matched L2 change for {method}, seed {seed}")

    screen = read_json(report / "fgsm_drop_screen.json")
    require(screen["rule"] == {"max_epoch_interval": 3, "min_pgd50_drop_pp": 10, "max_clean_or_fgsm_drop_pp": 5},
            "Unexpected monitoring drop rule")
    cases = {row["name"]: row for row in screen["runs"]}
    names = {name for name, run in runs.items() if run["method"] in ("fgsm", "rfgsm")}
    require(len(names) == 9 and set(cases) == names, "Incorrect FGSM screen coverage")
    flagged = []
    for name in sorted(names):
        history = runs[name]["history"]
        intervals = []
        for i, before in enumerate(history):
            for after in history[i + 1:i + 4]:
                robust, clean, companion = (before[k] - after[k] for k in (
                    "monitor_robust_correct", "monitor_clean_correct", "monitor_training_attack_correct"))
                if 100 * robust >= 10 * 256 and 100 * min(clean, companion) <= 5 * 256:
                    intervals.append((before["epoch"], after["epoch"]))
        require(intervals == [(row["before_epoch"], row["after_epoch"]) for row in cases[name]["flagged_intervals"]],
                f"Inconsistent sudden-drop screen for {name}")
        if intervals:
            flagged.append(name)
    require(flagged == sorted(screen["flagged_runs"]), "Inconsistent sudden-drop summary")
    return {"seed_groups": len(seed_rows), "matched_l2_pairs": len(pairs), "screened_runs": len(cases),
            "flagged_runs": flagged}


def audit(evidence, output):
    from eiaoar.analysis.week5_results import write_final_report
    from eiaoar.evaluation.frozen import FINAL_SETTINGS

    sealed = read_json(evidence / "frozen" / "manifest.json")
    body = sealed["freeze"]
    plan = read_json(evidence / "campaign.json")["plan"]
    previous = read_json(evidence / "summary.json")
    state = read_json(evidence / "final_test" / "evaluation.json")
    require(sealed["digest"] == digest(body) == FREEZE and body["campaign_digest"] == digest(plan)
            and body["test_set_used_for_inference"] is False and body["settings"] == FINAL_SETTINGS.metadata()
            and body["batch_size"] == 128, "Invalid frozen campaign")
    require(state["status"] == previous["status"] == "passed" and state["freeze_digest"] == previous["freeze_digest"] == FREEZE
            and state["checkpoint_count"] == 12 and state["sample_count"] == 10000 and not previous["evaluation_revision"]
            and state["evaluator_source_hash"] == plan["source_hash"], "Invalid or revised official evaluation")
    ids = [f"official_test:{i}" for i in range(10000)]
    require(body["test_dataset"]["source"] == "official_test" and body["test_dataset"]["sample_count"] == len(ids)
            and body["test_dataset"]["ordered_ids_hash"] == digest(ids), "Incorrect official test identity")
    monitor = manifests(evidence, body)
    entries = body["selected"]
    identities = [(experiment_id(m, l2, seed), m, l2, seed) for m, l2, seeds in GROUPS for seed in seeds]
    require([(e["name"], e["method"], e["l2"], e["seed"]) for e in entries] == identities
            and len({e["run_id"] for e in entries}) == 12, "Incorrect experiment matrix")
    frozen_runs = evidence / "frozen" / "training_results.json"
    require(file_hash(frozen_runs) == body["training_results_sha256"], "Modified training results")
    runs = read_json(frozen_runs)
    require(set(runs) == {entry["name"] for entry in entries}, "Training evidence coverage differs from the freeze")
    week4 = read_json(evidence / "week4_trace" / "campaign.json")["plan"]
    selections = read_json(evidence / "week4_trace" / "checkpoint_manifest.json")
    inherited = {row["method"]: row for row in selections["selected"]}
    require(digest(week4) == plan["week4_plan_digest"]
            and digest(inherited) == plan["week4_selections_digest"]
            and selections["test_set_used_for_inference"] is False, "Week 4 trace does not match the campaign")
    source = {"week4": week4["source_hash"], "week5": plan["source_hash"]}
    snapshots = {wave: source_snapshot(evidence, runs, wave, sha, output / "scoring_sources")
                 for wave, sha in source.items()}
    metrics, selections_audited, labels = {}, {}, None
    for entry in entries:
        name = entry["name"]
        origin = "week4" if entry["seed"] == 0 and entry["l2"] == DECAY else "week5"
        require(entry["origin"] == runs[name]["origin"] == origin and entry["config_hash"] == plan["config_hashes"][name],
                f"Incorrect training origin or config hash: {name}")
        if origin == "week4":
            earlier = inherited[entry["method"]]
            require(all(earlier[k] == entry[k] for k in ("run_id", "epoch", "sha256", "config_hash", "score")),
                    f"Inherited checkpoint does not match Week 4: {name}")
        selections_audited[name] = audit_training(evidence, entry, runs[name], body, monitor, source[origin])
        metrics[name], labels = audit_test(evidence / "final_test" / name, entry, ids, body["settings"],
                                           source["week5"], labels)
        print(f"Audited {name}: {metrics[name]['robust_correct']:,}/10,000 robust", flush=True)
    report = output / "results"
    report.mkdir()
    write_final_report(evidence, sealed, runs, metrics, state, report_dir=report)
    for name in TABLES:
        require((report / name).read_text(encoding="utf-8") == (evidence / name).read_text(encoding="utf-8"),
                f"Regenerated evidence differs: {name}")
    analysis = audit_analysis(evidence, report, runs, metrics)
    result = {"status": "passed", "freeze_digest": FREEZE, "split_hash": body["split_hash"],
              "monitor_hash": body["monitor_hash"], "matrix": metrics, "validation_selection": selections_audited,
              "verified_sources": snapshots, "verified_tables": list(TABLES), "analysis": analysis,
              "test_model_inference_this_run": False,
              "test_shards": sum(row["batch_count"] for row in metrics.values()),
              "test_model_image_pairs": sum(row["sample_count"] for row in metrics.values())}
    write_json(output / "audit.json", result)
    return result


def portable_bundle(evidence, output):
    bundle = output / "bundle"
    portable = bundle / "evidence"
    portable.mkdir(parents=True)
    for name in ("campaign.json", "split_manifest.json", "monitor_manifest.json", "summary.json",
                 "training_summary.json", "validation_rehearsal.json", *TABLES):
        shutil.copy2(evidence / name, portable / name)
    for name in ("frozen", "final_test", "week4_trace"):
        shutil.copytree(evidence / name, portable / name)
    shutil.copytree(output / "scoring_sources", portable / "scoring_sources")
    shutil.copytree(output / "results", bundle / "results", ignore=shutil.ignore_patterns(".matplotlib"))
    shutil.copy2(output / "audit.json", bundle / "audit.json")
    preflight_record = read_json(output / "preflight.json")
    qa = bundle / "verification"
    qa.mkdir()
    checks = output / preflight_record["checks_dir"]
    for path in checks.glob("*.xml"):
        shutil.copy2(path, qa / path.name)
    write_json(qa / "preflight.json", {"status": preflight_record["status"], "stages": [
        {k: stage[k] for k in ("name", "status", "exit_code", "elapsed_seconds")} for stage in preflight_record["stages"]
    ]})
    for name, run in read_json(evidence / "frozen" / "training_results.json").items():
        directory = training_directory(evidence, name, run)
        for artifact in ("monitoring", "epoch_costs"):
            shutil.copytree(directory / artifact, portable / "training_evidence" / name / artifact)
    tracked = subprocess.check_output(
        ["git", "ls-files", "--", "src", "scripts", "tests", "configs", "README.md", "pyproject.toml",
         "requirements.windows-cu126.lock.txt"], cwd=PROJECT_ROOT, text=True).splitlines()
    files = set(tracked) | {"src/eiaoar/week6.py", "scripts/run_week6.ps1", "tests/test_week6.py", "RUNBOOK.txt"}
    shutil.copy2(PROJECT_ROOT / "RUNBOOK.txt", bundle / "RUNBOOK.txt")
    for name in sorted(files):
        target = bundle / "source" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PROJECT_ROOT / name, target)
    checksums = {path.relative_to(bundle).as_posix(): file_hash(path) for path in sorted(bundle.rglob("*")) if path.is_file()}
    write_json(bundle / "sha256.json", checksums)
    archive = output / "EIAOAR_reproducibility.zip"
    with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=5) as package:
        for name in (*checksums, "sha256.json"):
            package.write(bundle / name, name)
    extracted = output / "extracted_replay"
    with ZipFile(archive) as package:
        package.extractall(extracted)
    for name, sha in read_json(extracted / "sha256.json").items():
        require(file_hash(extracted / name) == sha, f"ZIP checksum mismatch: {name}")
    # Import from the freshly extracted source and keep the replay independent of the editable install path.
    launch = "import runpy,sys; sys.path.insert(0,sys.argv.pop(1)); runpy.run_module('eiaoar.week6',run_name='__main__')"
    run_stage(output, "extracted_audit", ["-c", launch, str(extracted / "source" / "src"), "--audit-only",
              "--evidence-dir", str(extracted / "evidence"), "--output-dir", str(output / "replay")])
    replay = read_json(output / "replay" / "audit.json")
    require(replay == read_json(output / "audit.json"), "The extracted audit did not reproduce the source audit")
    return {"path": archive.name, "sha256": file_hash(archive), "files_verified": len(checksums),
            "replay": "passed in a fresh extraction using the local Python environment"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--week4-run-dir", type=Path, help="Original validation campaign, for the full release")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--audit-only", action="store_true", help="Verify extracted evidence without loading CIFAR-10 or CUDA")
    args = parser.parse_args(argv)
    evidence, output = args.evidence_dir.resolve(), args.output_dir.resolve()
    if not args.audit_only and not args.week4_run_dir:
        parser.error("the full release requires --week4-run-dir")
    output.mkdir(parents=True)
    summary = {"status": "running", "mode": "audit_only" if args.audit_only else "release"}
    try:
        if not args.audit_only:
            # Keep the original campaign untouched. Only the new evidence directory gets the trace.
            staged = output / "campaign_evidence"
            staged.mkdir()
            for name in ("frozen", "final_test"):
                shutil.copytree(evidence / name, staged / name)
            for name in ("campaign.json", "split_manifest.json", "monitor_manifest.json", "summary.json",
                         "training_summary.json", "validation_rehearsal.json", *TABLES):
                shutil.copy2(evidence / name, staged / name)
            trace = staged / "week4_trace"
            trace.mkdir()
            for name in ("campaign.json", "checkpoint_manifest.json"):
                shutil.copy2(args.week4_run_dir / name, trace / name)
            evidence = staged
        result = audit(evidence, output)
        summary["audit"] = {k: result[k] for k in ("freeze_digest", "test_shards", "test_model_image_pairs",
                                                   "verified_tables", "analysis", "test_model_inference_this_run")}
        if not args.audit_only:
            config = evidence / "frozen" / "configs" / "fgsm_default_s0.yaml"
            preflight(output, config)
            smoke = output / "cpu_smoke"
            run_stage(output, "cpu_fgsm_smoke", ["-m", "eiaoar", "train-monitored", "--config", str(config),
                      "--device", "cpu", "--purpose", "verification", "--train-limit", "16", "--validation-limit", "16",
                      "--stop-epoch", "1", "--output-dir", str(smoke)])
            row, = read_json(smoke / "training.json")["history"]
            require((row["train_samples"], row["optimizer_updates"], row["train_input_gradient_calls"],
                     row["validation_samples"], row["monitor_samples"]) == (16, 1, 1, 16, 256),
                    "CPU smoke did not execute the expected real-data FGSM and validation path")
            summary["cpu_smoke"] = {"status": "passed", "training_images": 16, "optimizer_updates": 1,
                                    "input_gradient_calls": 1, "clean_validation_images": 16, "monitor_images": 256}
            summary["bundle"] = portable_bundle(evidence, output)
        summary["status"] = "passed"
    except BaseException as exc:
        summary.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                       error=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        write_json(output / "summary.json", summary)
    print(f"Week 6 {summary['mode']} passed: {output}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
