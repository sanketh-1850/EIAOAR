"""Run and verify the four default-decay experiments using the completed Week 3 pilots."""

import argparse
from contextlib import contextmanager
import hashlib
from importlib import metadata
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import uuid

from eiaoar.config import PROJECT_ROOT, load_config, with_learning_rate
from eiaoar.runtime import digest, new_output, provenance, write_json

LEARNING_RATES = {"clean": .05, "fgsm": .05, "rfgsm": .01, "pgd7": .01}
WEEK3_STORIES = {"E04-US05", "E05-US01", "E05-US02", "E05-US03", "E05-US04", "E07-US01", "E07-US02", "E07-US05"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def selected_presets(week3):
    acceptance = read_json(week3 / "summary.json")
    if (acceptance["status"] != "passed" or not WEEK3_STORIES <= set(acceptance["stories"])
            or any(acceptance["stories"][story]["status"] != "passed" for story in WEEK3_STORIES)
            or not acceptance["checks"]["test_set_untouched"]):
        raise ValueError("Week 4 requires a passed, validation-only Week 3 acceptance summary")
    pilots = read_json(week3 / "pilots" / "pilot_lrs.json")
    if (pilots["status"] != "passed" or pilots["candidate_count"] != 12
            or pilots["plan"]["pilot_epochs"] != 5 or set(pilots["selections"]) != set(LEARNING_RATES)):
        raise ValueError("Week 3 pilot evidence does not match the accepted learning-rate experiment")

    configs = {}
    for method, rate in LEARNING_RATES.items():
        selection = pilots["selections"][method]
        config = load_config(week3 / "pilots" / "selected_configs" / f"{method}.yaml")
        preset = with_learning_rate(load_config(PROJECT_ROOT / "configs" / "week3" / f"{method}.yaml"), rate)
        if (selection["status"] != "selected" or selection["uninformative"] or selection["learning_rate"] != rate
                or acceptance["selections"][method]["learning_rate"] != rate
                or digest(config.resolved()) != selection["config_hash"]
                or config.resolved() != preset.resolved()):
            raise ValueError(f"Week 3 selected settings or preset hash mismatch for {method}")
        if (config.model["name"] != "small_cnn_v3" or config.attack["method"] != method
                or config.randomness != {"seed": 0, "deterministic": True} or config.data["split_seed"] != 594
                or config.training["epochs"] != 20 or config.loader["batch_size"] != 128 or config.loader["workers"] != 2
                or config.optimizer["l2"] != .0005):
            raise ValueError(f"Preset does not match the Week 4 experiment budget for {method}")
        configs[method] = config
    return configs


def campaign_plan(week3, configs):
    from eiaoar.analysis.reference_gap import MONITOR_ATTACK_SEED
    from eiaoar.analysis.robustness import DROP_SCREEN
    from eiaoar.data import load_split
    from eiaoar.data.monitoring import load_monitor
    from eiaoar.runtime import resolve_device, seed_everything
    from eiaoar.training.monitored import environment_identity, hardware, source_identity

    config = configs["clean"]
    split, monitor = load_split(config), load_monitor(config)
    old_monitor = read_json(week3 / "prepare_monitor" / "monitor_manifest.json")
    old_split = read_json(week3 / "prepare_data" / "prepare_data.json")
    if old_monitor != monitor or old_split["manifest_hash"] != split["hash"]:
        raise ValueError("CIFAR-10 split or monitoring manifest differs from the accepted Week 3 run")
    seed_everything(config.randomness["seed"], config.randomness["deterministic"])
    device = resolve_device("cuda")
    context = provenance(config)
    plan = {
        "week3_summary_hash": digest(read_json(week3 / "summary.json")),
        "week3_pilots_hash": digest(read_json(week3 / "pilots" / "pilot_lrs.json")),
        "methods": list(LEARNING_RATES), "config_hashes": {m: digest(c.resolved()) for m, c in configs.items()},
        "epochs": config.training["epochs"], "split_hash": split["hash"], "monitor_hash": monitor["hash"],
        "monitor_attack_seed": MONITOR_ATTACK_SEED, "fgsm_drop_screen": DROP_SCREEN,
        "selection": {"clean": "validation_correct on all 5000 validation images", "adversarial": "monitor_robust_correct",
                      "ties": "earlier epoch", "epoch_zero_eligible": False},
        "source_hash": source_identity(context), "environment": environment_identity(device),
        "versions": {**context["versions"], "matplotlib": metadata.version("matplotlib")},
        "hardware": hardware(device), "test_set_used_for_inference": False,
    }
    return plan, split, monitor


@contextmanager
def campaign_lock(output):
    with (output / "campaign.lock").open("a+b") as lock:
        try:
            if sys.platform == "win32":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Another campaign is using {output}") from error
        yield


def run_stage(output, name, arguments):
    stage = output / "stages" / f"{name}-{uuid.uuid4().hex[:8]}"
    stage.mkdir(parents=True)
    log = stage / "console.log"
    result = {"name": name, "status": "running", "arguments": arguments}
    write_json(stage / "stage.json", result)
    started = time.perf_counter()
    print(f"Running {name}: {stage}", flush=True)
    try:
        with log.open("w", encoding="utf-8") as handle, subprocess.Popen(
            [sys.executable, *arguments], cwd=PROJECT_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, errors="replace", bufsize=1,
        ) as process:
            try:
                for line in process.stdout:
                    handle.write(line)
                    handle.flush()
                    print(line, end="", flush=True)
                code = process.wait()
            except BaseException:
                process.terminate()
                raise
        result.update(status="passed" if code == 0 else "failed", exit_code=code)
        if code != 0:
            raise RuntimeError(f"{name} exited with code {code}. See {log}")
    except BaseException:
        if result["status"] == "running":
            result["status"] = "interrupted"
        raise
    finally:
        result["elapsed_seconds"] = time.perf_counter() - started
        write_json(stage / "stage.json", result)
    return result


def preflight(output, config_file):
    # On resume a successful preflight can be reused with the verified campaign identity.
    done = output / "preflight.json"
    if done.exists() and read_json(done)["status"] == "passed":
        return
    checks = output / f"checks-{uuid.uuid4().hex[:8]}"
    checks.mkdir()
    results = [
        run_stage(output, "dependencies", ["-m", "pip", "check"]),
        run_stage(output, "environment", ["-m", "eiaoar", "environment", "--config", str(config_file),
                                         "--output-dir", str(checks / "environment")]),
        run_stage(output, "dataset", ["-m", "eiaoar", "prepare-data", "--config", str(config_file),
                                     "--output-dir", str(checks / "dataset")]),
    ]
    markers = {"unit_tests": "not integration and not cuda", "integration_tests": "integration and not cuda",
               "cuda_tests": "cuda"}
    for name, marker in markers.items():
        arguments = ["-m", "pytest", "-q", "tests", "-m", marker, "--basetemp", str(checks / name),
                     f"--junitxml={checks / (name + '.xml')}"]
        if name != "unit_tests":
            arguments += ["--experiment-config", str(PROJECT_ROOT / "configs" / "week2.yaml")]
        results.append(run_stage(output, name, arguments))
    write_json(done, {"status": "passed", "checks_dir": str(checks.relative_to(output)), "stages": results})


def file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_experiment(directory, config, plan, monitor):
    from eiaoar.analysis.reference_gap import gap_statistics
    from eiaoar.data.monitoring import monitor_ids
    from eiaoar.training.monitored import (archive_path, epoch_cost_path, load_for_evaluation, load_payload,
                                          read_cost_ledger, selection_metric)

    result = read_json(directory / "training.json")
    method = config.attack["method"]
    count = plan["epochs"]
    config_hash = plan["config_hashes"][method]
    history = result["history"]
    epochs = list(range(1, count + 1))
    if (result["status"] != "passed" or result["run_status"] != "completed" or result["hardware"] != plan["hardware"]
            or result["method"] != method or result["purpose"] != "experiment" or result["completed_epochs"] != count
            or [row["epoch"] for row in history] != epochs):
        raise ValueError(f"Incomplete or incompatible experiment in {directory}")
    costs = read_cost_ledger(directory)
    if [row["epoch"] for row in costs] != epochs:
        raise ValueError(f"Missing or repeated cost entries in {directory}")
    ids = monitor_ids(monitor)
    steps, rate = config.attack["steps"], config.optimizer["learning_rate"]
    archives = []
    for epoch, row, cost in zip(epochs, history, costs):
        path = archive_path(directory, epoch)
        state = load_payload(path)
        if (state["completed_epoch"] != epoch or state["config_hash"] != config_hash
                or digest(state["config"]) != config_hash or state["source_hash"] != plan["source_hash"]
                or state["environment"] != plan["environment"] or state["purpose"] != "experiment"
                or state["manifest_hash"] != plan["split_hash"] or state["monitor_hash"] != plan["monitor_hash"]
                or state["run_id"] != result["run_id"] or state["history"] != history[:epoch]):
            raise ValueError(f"Inconsistent archived checkpoint: {path}")
        expected_count = {"train_examples": 45000, "optimizer_updates": 352, "outer_backward_calls": 352,
                          "train_input_gradient_calls": 352 * steps, "validation_examples": 5000,
                          "monitor_examples": 256, "monitor_input_gradient_calls": 100,
                          "monitor_training_attack_input_gradient_calls": 2 * steps}
        expected_lr = rate * (.1 ** (int(epoch > 10) + int(epoch > 15)))
        if (cost != read_json(epoch_cost_path(directory, epoch)) or cost["device"] != "cuda:0"
                or cost["run_id"] != result["run_id"] or cost["attempt_id"] != state["attempt_id"]
                or any(cost[k] != expected for k, expected in expected_count.items())
                or row["global_step"] != epoch * 352 or abs(row["learning_rate"] - expected_lr) > 1e-12):
            raise ValueError(f"Incorrect budget, scheduler or cost ledger for {method}, epoch {epoch}")

        measurement = read_json(directory / "monitoring" / f"epoch_{epoch:03d}.json")
        records = measurement["images"]
        reference = measurement["summary"]
        if ([image["source_id"] for image in records] != ids or digest(records) != row["monitor_artifact_hash"]
                or reference["settings"]["restarts"] != 1 or reference["settings"]["steps"] != 50
                or reference["settings"]["epsilon"] != 8/255 or reference["settings"]["alpha"] != 2/255
                or reference["settings"]["start_seed"] != config.monitoring["start_seed"]
                or reference["input_gradient_calls"] != 100 or reference["sample_count"] != 256
                or sum(image["robust_correct"] for image in records) != row["monitor_robust_correct"]
                or sum(image["clean_correct"] for image in records) != row["monitor_clean_correct"]):
            raise ValueError(f"Incorrect PGD-50 monitor evidence for {method}, epoch {epoch}")
        companion = measurement["training_attack"]
        if steps:
            gaps = [image["max_ce"] - image["training_attack_ce"] for image in records]
            stats = gap_statistics(gaps)
            if (companion["status"] != "measured" or companion["settings"]["seed"] != plan["monitor_attack_seed"]
                    or any(companion["settings"][k] != v for k, v in config.attack.items())
                    or companion["input_gradient_calls"] != 2 * steps or companion["gap"] != stats
                    or any(image["reference_loss_gap"] != gap for image, gap in zip(records, gaps))
                    or sum(image["training_attack_correct"] for image in records) != row["monitor_training_attack_correct"]
                    or any(row[f"reference_loss_gap_{k}"] != value for k, value in stats.items())):
                raise ValueError(f"Incorrect paired loss-gap evidence for {method}, epoch {epoch}")
        elif companion["status"] != "not_applicable" or row["monitor_training_attack_correct"] is not None:
            raise ValueError("The clean experiment must have no training-attack gap")
        archives.append({"epoch": epoch, "path": path.relative_to(directory).as_posix(), "sha256": file_hash(path)})

    metric = selection_metric(method)
    winner = max(history, key=lambda row: (row[metric], -row["epoch"]))
    largest = winner["epoch"]
    best, last = directory / "checkpoint_best.pt", directory / "checkpoint_last.pt"
    for checkpoint, epoch in ((best, largest), (last, count)):
        if file_hash(checkpoint) != archives[epoch - 1]["sha256"]:
            raise ValueError(f"Checkpoint disagrees with selected archive: {checkpoint}")
        load_for_evaluation(checkpoint, plan["split_hash"])
    sample_count = 5000 if method == "clean" else 256
    if result["best"] != {"metric": metric, "epoch": largest, "score": winner[metric], "sample_count": sample_count}:
        raise ValueError(f"Saved best checkpoint doesn't follow the validation rule for {method}")
    return {"method": method, "status": "passed", "run_id": result["run_id"], "learning_rate": rate,
            "epochs": count, "seed": config.randomness["seed"], "config_hash": config_hash,
            "selection": {**result["best"], "accuracy": winner[metric] / sample_count,
                          "checkpoint": best.name, "sha256": archives[largest - 1]["sha256"],
                          "clean_validation_accuracy": winner["validation_accuracy"],
                          "monitor_robust_accuracy": winner["monitor_robust_accuracy"]},
            "last_checkpoint": {"epoch": count, "checkpoint": last.name, "sha256": archives[-1]["sha256"]},
            "epoch_archives": archives, "history": history, "hardware": result["hardware"],
            "committed_cost": {key: sum(row[key] for row in costs) for key in (
                *expected_count, "train_seconds", "validation_seconds", "monitoring_seconds", "checkpoint_logging_seconds",
                "monitor_training_attack_seconds", "epoch_wall_seconds")}}


def write_report(output, plan, results, elapsed):
    from eiaoar.analysis.robustness import plot_validation, screen_fgsm
    from eiaoar.training.monitored import EXPERIMENT_EPOCH_FIELDS, write_csv_atomic

    histories = {method: run["history"] for method, run in results.items()}
    flags = screen_fgsm(histories["fgsm"])
    for flag in flags:
        for side in ("before", "after"):
            archived = results["fgsm"]["epoch_archives"][flag[f"{side}_epoch"] - 1]
            flag[f"{side}_checkpoint"] = {**archived, "path": f"experiments/fgsm/{archived['path']}"}
    write_json(output / "fgsm_drop_screen.json", {
        "rule": plan["fgsm_drop_screen"], "flagged_intervals": flags,
        "finding": "Review flagged intervals with the validation and gap histories" if flags else
                   "No FGSM interval met the predeclared screen",
        "interpretation": "An interval flag and its loss-gap change are descriptive evidence, not a causal conclusion",
    })
    write_csv_atomic(output / "validation_curves.csv", ["method", *EXPERIMENT_EPOCH_FIELDS],
                     [{"method": m, **row} for m, rows in histories.items() for row in rows])
    plot_validation(histories, output)

    selections = [{"method": m, "seed": r["seed"], "config": f"configs/{m}.yaml", "config_hash": r["config_hash"],
                   "run_id": r["run_id"], **r["selection"], "checkpoint": f"experiments/{m}/checkpoint_best.pt"}
                  for m, r in results.items()]
    write_json(output / "checkpoint_manifest.json", {"split_hash": plan["split_hash"], "monitor_hash": plan["monitor_hash"],
                                                     "device": "cuda", "test_set_used_for_inference": False,
                                                     "selection_rule": plan["selection"], "selected": selections})
    stories = {
        "E05-US01": "campaign.json and four completed experiments", "E05-US02": "campaign.json and frozen presets",
        "E05-US03": "epoch archives, best/last checkpoints and recovery tests", "E05-US04": "per-epoch cost ledgers",
        "E07-US03": "checkpoint_manifest.json and validation_curves.csv", "E08-US01 (start)": "per-image monitoring JSON and validation_curves.csv",
        "E08-US02 (start)": "fgsm_drop_screen.json and validation_curves.png",
    }
    write_json(output / "summary.json", {
        "status": "passed", "mode": "campaign", "stories": {k: {"status": "passed", "evidence": v} for k, v in stories.items()},
        "runs": {m: {k: v for k, v in r.items() if k != "history"} for m, r in results.items()},
        "epoch_archives": sum(len(r["epoch_archives"]) for r in results.values()),
        "epoch_time_boundary": "Through archival and per-image logging, before publishing latest checkpoint and derived tables",
        "preflight": read_json(output / "preflight.json"), "fgsm_flagged_intervals": len(flags),
        "invocation_elapsed_seconds": elapsed, "test_set_used_for_inference": False,
    })


def run_campaign(week3, output, checks_only=False, resume=False):
    from eiaoar.week3 import train_arguments

    started = time.perf_counter()
    configs = selected_presets(week3)
    plan, split, monitor = campaign_plan(week3, configs)
    if resume and not (output / "campaign.json").is_file():
        raise FileNotFoundError(f"No campaign to resume in {output}")
    if not resume:
        output.mkdir(parents=True)
    with campaign_lock(output):
        if resume:
            if read_json(output / "campaign.json")["plan"] != plan:
                raise ValueError("The saved Week 4 source, device, environment or validation protocol differs")
        else:
            (output / "configs").mkdir()
            for method in configs:
                shutil.copyfile(week3 / "pilots" / "selected_configs" / f"{method}.yaml", output / "configs" / f"{method}.yaml")
            write_json(output / "split_manifest.json", split)
            write_json(output / "monitor_manifest.json", monitor)
            write_json(output / "campaign.json", {"plan": plan, "week3_run": str(week3), "checks_only": checks_only})

        for method in configs:
            frozen = load_config(output / "configs" / f"{method}.yaml")
            if digest(frozen.resolved()) != plan["config_hashes"][method]:
                raise ValueError(f"Frozen Week 4 preset was modified: {method}")
        if read_json(output / "campaign.json")["checks_only"] != checks_only:
            raise ValueError("Checks-only and full campaign directories are distinct")

        try:
            preflight(output, output / "configs" / "clean.yaml")
            if checks_only:
                write_json(output / "summary.json", {"status": "checks_passed", "mode": "checks_only",
                                                     "preflight": read_json(output / "preflight.json"), "full_runs": 0})
                return
            results = {}
            for method, config in configs.items():
                directory = output / "experiments" / method
                if (directory / "training.json").exists() and read_json(directory / "training.json")["run_status"] == "completed":
                    print(f"Verifying completed {method} experiment", flush=True)
                else:
                    has_checkpoint = (directory / "checkpoint_last.pt").exists()
                    if directory.exists() and not has_checkpoint:
                        previous = output / "interrupted" / f"{method}-{uuid.uuid4().hex[:8]}"
                        if not all(p.resolve().is_relative_to(output) for p in (directory, previous)):
                            raise ValueError("Experiment and recovery directories must be inside the campaign")
                        previous.parent.mkdir(exist_ok=True)
                        shutil.move(str(directory), str(previous))
                    args = train_arguments(output / "configs" / f"{method}.yaml", "cuda", "experiment",
                                           directory, plan["epochs"], resume=has_checkpoint)
                    run_stage(output, method, ["-m", "eiaoar", *args])
                results[method] = verify_experiment(directory, config, plan, monitor)
                write_json(output / "completed_runs.json", {m: {k: v for k, v in r.items() if k != "history"}
                                                            for m, r in results.items()})
            write_report(output, plan, results, time.perf_counter() - started)
        except BaseException as error:
            write_json(output / "summary.json", {"status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                                                 "error": str(error), "traceback": traceback.format_exc()})
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--week3-run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--checks-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.resume and args.output_dir is None:
        parser.error("--resume requires the existing --output-dir")
    output = (args.output_dir or new_output("week4-checks" if args.checks_only else "week4")).resolve()
    try:
        run_campaign(args.week3_run_dir.resolve(), output, args.checks_only, args.resume)
    except (Exception, KeyboardInterrupt) as error:
        print(f"Week 4: {error}\nEvidence: {output}", file=sys.stderr)
        return 1
    print(f"Week 4 {'preflight' if args.checks_only else 'campaign'} passed. Evidence: {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
