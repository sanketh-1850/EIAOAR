"""Run the remaining Week 5 experiments, seal the checkpoints, and evaluate the frozen set."""

import argparse
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
import shutil
import sys
import time
import traceback
import uuid

from eiaoar.config import PROJECT_ROOT, load_config, validate_config, with_learning_rate
from eiaoar.runtime import digest, new_output, provenance, write_json
from eiaoar.week4 import (LEARNING_RATES, campaign_lock, file_hash, preflight, read_json, run_stage,
                          verify_experiment)

DECAY = .0005
GROUPS = (("clean", DECAY, (0,)), ("fgsm", DECAY, (0, 1, 2)), ("rfgsm", DECAY, (0, 1, 2)),
          ("pgd7", DECAY, (0,)), ("fgsm", 0., (0, 1, 2)), ("pgd7", 0., (0,)))
WEEK4_STORIES = {"E05-US01", "E05-US02", "E05-US03", "E05-US04", "E07-US03", "E08-US01 (start)", "E08-US02 (start)"}


def experiment_id(method, l2, seed):
    return f"{method}_{'default' if l2 else 'no_decay'}_s{seed}"


def experiment_matrix(base_configs):
    matrix = {}
    for method, l2, seeds in GROUPS:
        for seed in seeds:
            values = base_configs[method].resolved()
            values["optimizer"]["l2"] = l2
            values["randomness"]["seed"] = seed
            matrix[experiment_id(method, l2, seed)] = validate_config(values)
    return matrix


def week4_inputs(week4):
    from eiaoar.data import load_split
    from eiaoar.data.monitoring import load_monitor

    summary = read_json(week4 / "summary.json")
    plan = read_json(week4 / "campaign.json")["plan"]
    manifest = read_json(week4 / "checkpoint_manifest.json")
    if (summary["status"] != "passed" or summary["mode"] != "campaign" or summary["epoch_archives"] != 80
            or any(summary["stories"].get(story, {}).get("status") != "passed" for story in WEEK4_STORIES)
            or summary["test_set_used_for_inference"] is not False or manifest["test_set_used_for_inference"] is not False):
        raise ValueError("Week 5 requires a passed validation-only Week 4 campaign")
    selected = {row["method"]: row for row in manifest["selected"]}
    if len(manifest["selected"]) != 4 or set(selected) != set(LEARNING_RATES):
        raise ValueError("Week 4 must provide exactly the four default-decay checkpoints")
    configs = {}
    for method, lr in LEARNING_RATES.items():
        entry = selected[method]
        expected_config = f"configs/{method}.yaml"
        expected_checkpoint = f"experiments/{method}/checkpoint_best.pt"
        if (entry["config"] != expected_config or entry["checkpoint"] != expected_checkpoint or entry["seed"] != 0
                or file_hash(week4 / expected_checkpoint) != entry["sha256"]):
            raise ValueError(f"Invalid or modified Week 4 selection for {method}")
        config = load_config(week4 / expected_config)
        expected = with_learning_rate(load_config(PROJECT_ROOT / "configs" / "week3" / f"{method}.yaml"), lr)
        if (config.resolved() != expected.resolved()
                or digest(config.resolved()) != entry["config_hash"]
                or plan["config_hashes"][method] != entry["config_hash"]):
            raise ValueError(f"Week 4 frozen configuration mismatch for {method}")
        configs[method] = config
    split, monitor = load_split(configs["clean"]), load_monitor(configs["clean"])
    if (split != read_json(week4 / "split_manifest.json") or monitor != read_json(week4 / "monitor_manifest.json")
            or not plan["split_hash"] == manifest["split_hash"] == split["hash"]
            or not plan["monitor_hash"] == manifest["monitor_hash"] == monitor["hash"]):
        raise ValueError("Current development manifests disagree with Week 4")
    return configs, plan, selected, split, monitor


def execution_environment(config):
    from eiaoar.runtime import resolve_device, seed_everything
    from eiaoar.training.monitored import environment_identity, hardware, source_identity

    seed_everything(config.randomness["seed"], config.randomness["deterministic"])
    device = resolve_device("cuda")
    context = provenance(config)
    return {"source_hash": source_identity(context), "environment": environment_identity(device),
            "versions": {**context["versions"], "matplotlib": metadata.version("matplotlib")},
            "hardware": hardware(device), "python": context["python"],
            "determinism": {"enabled": context["deterministic"], "cublas_workspace_config": context["cublas_workspace_config"]}}


def decorate_run(run, config, directory, inherited):
    return {**run, "l2": config.optimizer["l2"], "origin": "week4" if inherited else "week5",
            "experiment_dir": str(directory)}


def inherit_runs(week4, configs, plan, selected, monitor):
    results = {}
    for method, config in configs.items():
        directory = week4 / "experiments" / method
        run = verify_experiment(directory, config, plan, monitor)
        entry = selected[method]
        for key in ("metric", "epoch", "score", "sample_count", "sha256"):
            if entry[key] != run["selection"][key]:
                raise ValueError(f"Week 4 selection does not match the verified history for {method}")
        if entry["run_id"] != run["run_id"]:
            raise ValueError(f"Week 4 run ID mismatch for {method}")
        results[experiment_id(method, DECAY, 0)] = decorate_run(run, config, directory, inherited=True)
    return results


def run_experiment(output, name, config, plan, monitor):
    from eiaoar.week3 import train_arguments

    directory = output / "experiments" / name
    progress = directory / "training.json"
    if progress.exists() and read_json(progress)["run_status"] == "completed":
        print(f"Verifying completed experiment {name}", flush=True)
    else:
        saved = (directory / "checkpoint_last.pt").exists()
        if directory.exists() and not saved:
            previous = output / "interrupted" / f"{name}-{uuid.uuid4().hex[:8]}"
            if not all(p.resolve().is_relative_to(output) for p in (directory, previous)):
                raise ValueError("Interrupted experiment must be inside the campaign")
            previous.parent.mkdir(exist_ok=True)
            shutil.move(str(directory), str(previous))
        args = train_arguments(output / "configs" / f"{name}.yaml", "cuda", "experiment", directory, 20, resume=saved)
        run_stage(output, name, ["-m", "eiaoar", *args])
    verification_plan = {**plan, "config_hashes": {config.attack["method"]: plan["config_hashes"][name]}}
    result = verify_experiment(directory, config, verification_plan, monitor)
    return decorate_run(result, config, directory, inherited=False)


def write_freeze(output, plan, matrix, results, started):
    from eiaoar.evaluation.frozen import FINAL_SETTINGS, TEST_BATCH_SIZE, test_dataset_identity
    from eiaoar.training.monitored import copy_checkpoint

    if set(matrix) != set(results):
        raise ValueError("Cannot freeze an incomplete experiment matrix")
    frozen = output / "frozen"
    (frozen / "checkpoints").mkdir(parents=True, exist_ok=True)
    selected = []
    for name, config in matrix.items():
        result = results[name]
        entry = result["selection"]
        config_path = f"configs/{name}.yaml"
        checkpoint = f"checkpoints/{name}.pt"
        write_json(frozen / config_path, config.resolved())
        source = Path(result["experiment_dir"]) / "checkpoint_best.pt"
        if file_hash(source) != entry["sha256"]:
            raise ValueError(f"Selected checkpoint changed during freeze: {name}")
        copy_checkpoint(source, frozen / checkpoint)
        if file_hash(frozen / checkpoint) != entry["sha256"]:
            raise ValueError(f"Checkpoint copy failed verification: {name}")
        selected.append({**entry, "name": name, "method": result["method"], "run_id": result["run_id"],
                         "origin": result["origin"], "seed": result["seed"], "l2": result["l2"],
                         "learning_rate": result["learning_rate"], "config": config_path,
                         "config_hash": result["config_hash"], "checkpoint": checkpoint})
    write_json(frozen / "training_results.json", results)
    body = {"campaign_digest": digest(plan), "split_hash": plan["split_hash"], "monitor_hash": plan["monitor_hash"],
            "selected": selected, "batch_size": TEST_BATCH_SIZE, "settings": FINAL_SETTINGS.metadata(),
            "test_dataset": test_dataset_identity(matrix["clean_default_s0"]),
            "training_results_sha256": file_hash(frozen / "training_results.json"),
            "test_set_used_for_inference": False}
    write_json(output / "training_summary.json", {
        "status": "frozen", "reused_runs": 4, "new_runs": 8, "selected_checkpoints": len(selected),
        "elapsed_seconds": time.perf_counter() - started, "test_set_used_for_inference": False,
        "preflight": read_json(output / "preflight.json"),
    })
    write_json(frozen / "manifest.json", {"freeze": body, "digest": digest(body)})


def load_freeze(output):
    from eiaoar.evaluation.frozen import FINAL_SETTINGS, TEST_BATCH_SIZE, test_dataset_identity

    plan = read_json(output / "campaign.json")["plan"]
    frozen = output / "frozen"
    saved = read_json(frozen / "manifest.json")
    body = saved["freeze"]
    if (saved["digest"] != digest(body) or body["campaign_digest"] != digest(plan)
            or body["split_hash"] != plan["split_hash"] or body["monitor_hash"] != plan["monitor_hash"]
            or body["batch_size"] != TEST_BATCH_SIZE or body["settings"] != FINAL_SETTINGS.metadata()
            or body["test_set_used_for_inference"] is not False):
        raise ValueError("Frozen campaign identity or evaluation settings do not verify")
    entries = body["selected"]
    identities = [(m, l2, seed) for m, l2, seeds in GROUPS for seed in seeds]
    if [(e["method"], e["l2"], e["seed"]) for e in entries] != identities:
        raise ValueError("Freeze must contain the exact planned matrix of 12 unique runs")
    if body["training_results_sha256"] != file_hash(frozen / "training_results.json"):
        raise ValueError("Frozen training evidence changed")
    results = read_json(frozen / "training_results.json")
    if len({e["run_id"] for e in entries}) != len(entries):
        raise ValueError("Frozen runs must have distinct run identities")
    configs = {}
    for entry in entries:
        name = experiment_id(entry["method"], entry["l2"], entry["seed"])
        if (entry["name"] != name or entry["config"] != f"configs/{name}.yaml"
                or entry["checkpoint"] != f"checkpoints/{name}.pt"):
            raise ValueError("Unexpected path or identity in the freeze")
        config = load_config(frozen / entry["config"])
        result = results[name]
        if (digest(config.resolved()) != entry["config_hash"] or entry["config_hash"] != plan["config_hashes"][name]
                or file_hash(frozen / entry["checkpoint"]) != entry["sha256"]
                or entry["run_id"] != result["run_id"] or entry["origin"] != result["origin"]
                or any(entry[k] != result["selection"][k] for k in ("sha256", "epoch", "metric", "score", "sample_count"))):
            raise ValueError(f"Frozen checkpoint or validation evidence mismatch: {name}")
        configs[name] = config
    if set(configs) != set(results) or body["test_dataset"] != test_dataset_identity(configs["clean_default_s0"]):
        raise ValueError("Frozen evidence coverage or test data identity changed")
    return saved, configs, results


def prepare_training(week4, output, phase, resume=False):
    from eiaoar.data.monitoring import monitor_tensors
    from eiaoar.evaluation.frozen import rehearse_on_validation
    from eiaoar.training.monitored import load_for_evaluation

    started = time.perf_counter()
    configs, previous_plan, selected, split, monitor = week4_inputs(week4)
    matrix = experiment_matrix(configs)
    runtime = execution_environment(configs["clean"])
    if runtime["hardware"] != previous_plan["hardware"] or runtime["environment"] != previous_plan["environment"]:
        raise ValueError("Use the Week 4 hardware and torch environment for comparable training costs")
    expected_versions = previous_plan["versions"]
    if any(runtime["versions"][k] != v for k, v in expected_versions.items()):
        raise ValueError("Week 5 training packages differ from the Week 4 environment")
    plan = {**runtime, "week4_plan_digest": digest(previous_plan), "week4_selections_digest": digest(selected),
            "config_hashes": {name: digest(c.resolved()) for name, c in matrix.items()},
            **{k: previous_plan[k] for k in ("epochs", "split_hash", "monitor_hash", "monitor_attack_seed",
                                             "fgsm_drop_screen", "selection")}}
    if not resume:
        output.mkdir(parents=True)
    with campaign_lock(output):
        if resume:
            prior = read_json(output / "campaign.json")
            if prior["plan"] != plan or prior["phase"] != phase:
                raise ValueError("Cannot resume a different phase, experiment matrix, source or environment")
            if (output / "frozen" / "manifest.json").exists():
                load_freeze(output)
                print("Training is frozen and the 12 selected checkpoints verify", flush=True)
                return
        else:
            for name, config in matrix.items():
                write_json(output / "configs" / f"{name}.yaml", config.resolved())
            write_json(output / "split_manifest.json", split)
            write_json(output / "monitor_manifest.json", monitor)
            write_json(output / "campaign.json", {"plan": plan, "phase": phase, "week4_run": str(week4)})
        if any(digest(load_config(output / "configs" / f"{name}.yaml").resolved()) != plan["config_hashes"][name]
               for name in matrix):
            raise ValueError("A saved Week 5 preset was modified")

        try:
            results = inherit_runs(week4, configs, previous_plan, selected, monitor)
            preflight(output, output / "configs" / "clean_default_s0.yaml")
            rehearsal = output / "validation_rehearsal.json"
            if not rehearsal.exists():
                config = configs["pgd7"]
                model, _, _ = load_for_evaluation(week4 / selected["pgd7"]["checkpoint"], split["hash"])
                rehearse_on_validation(model.to("cuda"), monitor_tensors(config, monitor), rehearsal)
                del model
            if phase == "check":
                write_json(output / "summary.json", {"status": "checks_passed", "preflight": read_json(output / "preflight.json"),
                                                     "rehearsal": read_json(rehearsal), "test_set_used_for_inference": False})
                return

            for name, config in matrix.items():
                if name not in results:
                    results[name] = run_experiment(output, name, config, plan, monitor)
                    write_json(output / "training_progress.json", {"completed": list(results), "planned": list(matrix)})
            write_freeze(output, plan, matrix, results, started)
        except BaseException as error:
            write_json(output / "training_error.json", {"error": str(error), "traceback": traceback.format_exc()})
            raise


def evaluate(output, resume=False, revision_reason=None):
    from torchvision.datasets import CIFAR10
    from eiaoar.analysis.week5_results import write_final_report
    from eiaoar.data import IndexedImages
    from eiaoar.evaluation.frozen import (BatchProtocol, TEST_COUNT, TEST_SOURCE, evaluate_missing,
                                         load_batches, summarize_batches)
    from eiaoar.training.monitored import load_for_evaluation

    if not (output / "frozen" / "manifest.json").is_file():
        raise ValueError("Complete the Week 5 Train phase and freeze the checkpoints before evaluation")
    started = time.perf_counter()
    with campaign_lock(output):
        sealed, configs, results = load_freeze(output)
        body = sealed["freeze"]
        plan = read_json(output / "campaign.json")["plan"]
        config = configs["clean_default_s0"]
        runtime = execution_environment(config)
        if any(plan[k] != value for k, value in runtime.items() if k != "source_hash"):
            raise ValueError("The GPU or package environment differs from the freeze")
        base = output / "final_test"
        revision = {}
        report = output
        if revision_reason:
            previous = base / "evaluation.json"
            if not previous.is_file() or runtime["source_hash"] == plan["source_hash"]:
                raise ValueError("A revision requires earlier official evaluation evidence and an evaluator source correction")
            if read_json(previous)["freeze_digest"] != sealed["digest"]:
                raise ValueError("Prior evaluation does not belong to this freeze")
            revision = {"revision_reason": revision_reason, "supersedes": previous.relative_to(output).as_posix()}
            base = output / f"final_test_revision-{runtime['source_hash'][:12]}"
            report = base
        elif runtime["source_hash"] != plan["source_hash"]:
            raise ValueError("Evaluator source differs from the freeze. A correction requires a documented revision")
        if base.exists() and not resume:
            raise ValueError("The official test phase has already started. Use -Resume to verify and finish it")
        base.mkdir(exist_ok=True)
        state_path = base / "evaluation.json"
        identity = {"freeze_digest": sealed["digest"], "evaluator_source_hash": runtime["source_hash"], **revision}
        if state_path.exists():
            state = read_json(state_path)
            if any(state.get(k) != v for k, v in identity.items()):
                raise ValueError("Existing test inference belongs to a different freeze or evaluator revision")
        else:
            state = {**identity, "started_utc": datetime.now(timezone.utc).isoformat()}
        if "error" in state:
            state.setdefault("previous_errors", []).append({"error": state.pop("error"), "traceback": state.pop("traceback")})
        state.update(status="running")
        write_json(state_path, state)

        try:
            source = CIFAR10(str(config.data_root), train=False, download=False)
            if len(source) != TEST_COUNT:
                raise ValueError("Incorrect number of official CIFAR-10 test samples")
            dataset = IndexedImages(source, range(TEST_COUNT), training=False, source=TEST_SOURCE)
            metrics = {}
            for entry in body["selected"]:
                name = entry["name"]
                directory = base / name
                protocol = BatchProtocol(sealed["digest"], entry["sha256"], TEST_SOURCE, source.targets,
                                         evaluator_source_hash=runtime["source_hash"])
                batches = load_batches(directory, protocol)
                print(f"Frozen test evaluation {name} ({len(batches)}/{protocol.batch_count} batches already verified)", flush=True)
                if len(batches) < protocol.batch_count:
                    checkpoint = output / "frozen" / entry["checkpoint"]
                    if file_hash(checkpoint) != entry["sha256"]:
                        raise ValueError(f"Frozen checkpoint changed: {name}")
                    model, payload, _ = load_for_evaluation(checkpoint, body["split_hash"])
                    if (payload["run_id"] != entry["run_id"] or payload["completed_epoch"] != entry["epoch"]
                            or payload["monitor_hash"] != body["monitor_hash"] or payload["config_hash"] != entry["config_hash"]):
                        raise ValueError(f"Frozen checkpoint metadata mismatch: {name}")
                    evaluate_missing(model.to("cuda"), dataset, configs[name], directory, protocol, batches, "cuda")
                    del model, payload
                metrics[name] = summarize_batches(batches, protocol)
                if metrics[name]["ordered_ids_hash"] != body["test_dataset"]["ordered_ids_hash"]:
                    raise ValueError(f"Test coverage disagrees with the freeze: {name}")
            state.update(status="passed", checkpoint_count=len(metrics), sample_count=TEST_COUNT,
                         invocation_elapsed_seconds=time.perf_counter() - started)
            write_json(state_path, state)
            write_final_report(output, sealed, results, metrics, state, report_dir=report)
        except BaseException as error:
            state.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                         error=str(error), traceback=traceback.format_exc())
            write_json(state_path, state)
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("check", "train", "evaluate"), required=True)
    parser.add_argument("--week4-run-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--revision-reason", help="Document an evaluator correction and re-score the complete frozen set")
    args = parser.parse_args(argv)
    if args.phase in ("check", "train") and args.week4_run_dir is None:
        parser.error("--week4-run-dir is required for check and train")
    if (args.resume or args.phase == "evaluate") and args.output_dir is None:
        parser.error("--output-dir is required for evaluate or resume")
    if args.revision_reason is not None and (args.phase != "evaluate" or not args.revision_reason.strip()):
        parser.error("--revision-reason requires evaluate and a specific correction")
    output = (args.output_dir or new_output("week5-checks" if args.phase == "check" else "week5")).resolve()
    try:
        if args.phase == "evaluate":
            evaluate(output, args.resume, args.revision_reason)
        else:
            prepare_training(args.week4_run_dir.resolve(), output, args.phase, args.resume)
    except (Exception, KeyboardInterrupt) as error:
        print(f"Week 5 {args.phase}: {error}\nEvidence: {output}", file=sys.stderr)
        return 1
    print(f"Week 5 {args.phase} passed. Evidence: {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
