"""Explicit diagnostic commands; parsing/help never import PyTorch."""

import argparse
from pathlib import Path
import json
import subprocess
import sys
import time
import traceback


def parser():
    root = argparse.ArgumentParser(description="CIFAR-10 infrastructure, attack diagnostics and clean development training. No test-set model evaluation.")
    commands = root.add_subparsers(dest="command", required=True)
    descriptions = {
        "validate-config": "Validate and print resolved settings; no dataset or GPU access.",
        "environment": "Capture Python, dependencies and available CPU/CUDA hardware.",
        "prepare-data": "Verify CIFAR-10 and immutable 45k/5k split; download only with --download.",
        "check-data": "Traverse all splits structurally; no model inference on test data.",
        "smoke": "One disposable clean optimizer update on synthetic or training images.",
        "check-reproducibility": "Compare independent fresh-process diagnostic runs.",
        "benchmark": "Measure disposable clean-step throughput; no research accuracy metrics.",
        "attack-check": "Audit FGSM, random-start FGSM and PGD-7 constraints without weight updates.",
        "train-smoke": "Compare two fresh-process single-step runs for all four methods.",
        "train": "Train a complete clean development baseline; adversarial runs remain deferred.",
        "validate-clean": "Reload a clean checkpoint and verify its full validation result.",
    }
    for name, description in descriptions.items():
        p = commands.add_parser(name, help=description, description=description)
        p.add_argument("--config", type=Path, help="YAML preset (default: project configs/week1.yaml)")
        p.add_argument("--output-dir", type=Path, help="Evidence directory (default: unique ignored runs directory)")
        if name == "prepare-data":
            p.add_argument("--download", action="store_true", help="Download missing official CIFAR-10 data")
        if name == "check-data":
            p.add_argument("--preview", action="store_true", help="Save 16-image training and validation previews")
        if name in ("smoke", "benchmark", "attack-check", "train-smoke", "train", "validate-clean"):
            p.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
        if name == "smoke":
            p.add_argument("--source", choices=("synthetic", "train"), default="synthetic")
        if name == "check-reproducibility":
            p.add_argument("--include-cuda", action="store_true")
        if name == "benchmark":
            p.add_argument("--batch-sizes", type=int, nargs="+", default=None)
            p.add_argument("--workers", type=int, nargs="+", default=[0])
        if name in ("attack-check", "train-smoke"):
            p.add_argument("--source", choices=("synthetic", "train"), default="synthetic")
            p.add_argument("--batch-size", type=int, default=None)
        if name == "attack-check":
            p.add_argument("--checkpoint", type=Path)
            p.add_argument("--preview", action="store_true")
        if name == "validate-clean":
            p.add_argument("--checkpoint", type=Path, required=True)
    week3 = {
        "prepare-monitor": "Create or verify the persisted 256-image validation monitoring manifest.",
        "evaluate-pgd": "PGD-50 evaluation of a checkpoint on validation data (monitor subset or full validation).",
        "attack-sanity": "Compare clean/FGSM/random-start FGSM/PGD-7/PGD-50 losses on a fixed validation batch.",
        "train-monitored": "Train any supported method with epoch monitoring, checkpointing and exact resume.",
        "resume-check": "Compare bounded uninterrupted and resumed PGD-7 verification runs.",
        "profile-methods": "Measure one full epoch plus monitoring cost for all four methods.",
        "pilot-lrs": "Execute or resume the 12-candidate five-epoch LR pilot suite and select LRs.",
    }
    devices = ("cpu", "cuda", "mps", "auto")
    for name, description in week3.items():
        p = commands.add_parser(name, help=description, description=description + " Validation data only; no official-test evaluation.")
        if name in ("profile-methods", "pilot-lrs"):
            p.add_argument("--config-dir", type=Path, help="Directory holding clean/fgsm/rfgsm/pgd7.yaml (default: configs/week3)")
        else:
            p.add_argument("--config", type=Path, help="Week 3 YAML preset (default: configs/week3/clean.yaml)")
        p.add_argument("--output-dir", type=Path, help="Evidence directory (default: unique ignored runs directory)")
        if name != "prepare-monitor":
            p.add_argument("--device", choices=devices, default="cpu")
        if name in ("evaluate-pgd", "attack-sanity"):
            p.add_argument("--checkpoint", type=Path, required=True, help="Week 2 or Week 3 checkpoint (never modified)")
        if name == "evaluate-pgd":
            p.add_argument("--subset", choices=("monitor", "validation"), default="monitor")
            p.add_argument("--restarts", type=int, choices=(1, 3), default=1)
            p.add_argument("--repeat-check", action="store_true", help="Evaluate twice and require identical outcomes")
        if name == "train-monitored":
            p.add_argument("--purpose", choices=("profiling", "verification", "pilot", "experiment"), required=True)
            p.add_argument("--stop-epoch", type=int, help="Stop after this epoch without rescaling the planned schedule")
            p.add_argument("--learning-rate", type=float, help="Override the preset initial LR (0.01, 0.05 or 0.1)")
            p.add_argument("--resume", action="store_true", help="Continue the run in --output-dir from its last committed epoch")
            p.add_argument("--train-limit", type=int, help="Verification only: first N training-manifest images")
            p.add_argument("--validation-limit", type=int, help="Verification only: first N validation images")
        if name == "resume-check":
            p.add_argument("--train-limit", type=int, default=1024)
            p.add_argument("--validation-limit", type=int, default=500)
        if name == "pilot-lrs":
            p.add_argument("--pilot-epochs", type=int, default=5)
            p.add_argument("--resume-suite", action="store_true", help="Validate the suite in --output-dir and continue it")
    return root


WEEK3_COMMANDS = ("prepare-monitor", "evaluate-pgd", "attack-sanity", "train-monitored", "resume-check",
                  "profile-methods", "pilot-lrs")


def week3_main(args):
    from eiaoar.config import PROJECT_ROOT, load_config, require_monitoring, with_learning_rate
    default = PROJECT_ROOT / "configs" / "week3" / "clean.yaml"
    try:
        if args.command in ("profile-methods", "pilot-lrs"):
            config_dir = (args.config_dir or default.parent).resolve()
            for method in ("clean", "fgsm", "rfgsm", "pgd7"):
                candidate = load_config(config_dir / f"{method}.yaml")
                require_monitoring(candidate)
                if candidate.attack["method"] != method:
                    raise ValueError(f"{method}.yaml configures {candidate.attack['method']}")
            config = load_config(config_dir / "clean.yaml")
            if args.command == "pilot-lrs" and args.pilot_epochs < 1:
                raise ValueError("--pilot-epochs must be positive")
            if args.command == "pilot-lrs" and args.resume_suite and args.output_dir is None:
                raise ValueError("--resume-suite requires --output-dir of the existing suite")
        else:
            config_path = (args.config or default).resolve()
            config = load_config(config_path)
            require_monitoring(config)
        if args.command == "train-monitored":
            if args.learning_rate is not None:
                config = with_learning_rate(config, args.learning_rate)
            if args.stop_epoch is not None and not 1 <= args.stop_epoch <= config.training["epochs"]:
                raise ValueError("--stop-epoch must lie within the planned schedule")
            limits = (args.train_limit, args.validation_limit)
            if any(x is not None for x in limits) and args.purpose != "verification":
                raise ValueError("--train-limit/--validation-limit are restricted to --purpose verification")
            if any(x is not None and x < 1 for x in limits):
                raise ValueError("Data limits must be positive")
            if args.resume and args.output_dir is None:
                raise ValueError("--resume requires --output-dir of the existing run")
        if args.command == "resume-check" and (args.train_limit < 1 or args.validation_limit < 1):
            raise ValueError("Data limits must be positive")
    except Exception as error:
        print(f"Configuration error: {error}", file=sys.stderr)
        return 2
    from eiaoar.runtime import new_output, provenance, seed_everything, write_json
    output = (args.output_dir or new_output(args.command)).resolve()
    resuming = (args.command == "train-monitored" and args.resume) or (args.command == "pilot-lrs" and args.resume_suite)
    if resuming:
        if not output.exists():
            print(f"Nothing to resume at {output}", file=sys.stderr)
            return 2
    elif output.exists() and args.command != "prepare-monitor":
        print(f"Use a new evidence directory: {output}", file=sys.stderr)
        return 2
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    stage_name = "stage.json" if not resuming else f"stage_resume_{int(time.time())}.json"
    if not resuming:
        write_json(output / "config.json", config.resolved())
    try:
        if args.command == "prepare-monitor":
            seed_everything(config.randomness["seed"], config.randomness["deterministic"])
            from eiaoar.data.monitoring import load_monitor, monitor_path
            from eiaoar.data import load_split
            existed = monitor_path(config).exists()
            monitor = load_monitor(config, create=True)
            split = load_split(config)
            write_json(output / "monitor_manifest.json", monitor)
            result = {"status": "passed", "manifest_path": str(monitor_path(config)), "created": not existed,
                      "hash": monitor["hash"], "size": len(monitor["indices"]), "parent_split_hash": split["hash"],
                      "within_validation": True, "disjoint_from_training": True, "official_test_used": False}
        elif args.command == "evaluate-pgd":
            from eiaoar.week3 import evaluate_checkpoint
            result = evaluate_checkpoint(config, args.checkpoint.resolve(), args.device, args.subset, args.restarts,
                                         args.repeat_check, output)
        elif args.command == "attack-sanity":
            from eiaoar.week3 import attack_sanity
            result = attack_sanity(config, args.checkpoint.resolve(), args.device, output)
        elif args.command == "train-monitored":
            from eiaoar.training import NonfiniteTrainingError
            from eiaoar.training.monitored import train_monitored
            try:
                result = train_monitored(config, output, args.device, args.purpose, args.stop_epoch, args.resume,
                                         args.train_limit, args.validation_limit)
            except NonfiniteTrainingError as error:
                write_json(output / "invalid.json", {"status": "invalid_nonfinite", "error": str(error),
                                                     "learning_rate": config.optimizer["learning_rate"],
                                                     "method": config.attack["method"]})
                write_json(output / stage_name, {"status": "invalid", "command": args.command, "error": str(error),
                                                 "elapsed_seconds": time.perf_counter() - started})
                print(f"{args.command}: candidate invalid (nonfinite training values): {error}", file=sys.stderr)
                return 3
        elif args.command == "resume-check":
            from eiaoar.week3 import resume_check
            result = resume_check(config, args.device, output, args.train_limit, args.validation_limit)
        elif args.command == "profile-methods":
            from eiaoar.week3 import profile_methods
            result = profile_methods(config_dir, args.device, output)
        else:
            from eiaoar.week3 import pilot_lrs
            result = pilot_lrs(config_dir, args.device, output, args.pilot_epochs, args.resume_suite)
        write_json(output / (args.command.replace("-", "_") + ".json"), result)
        if not resuming:
            write_json(output / "command_provenance.json", provenance(config, purpose=f"Week 3 {args.command}"))
        write_json(output / stage_name, {"status": result["status"], "command": args.command,
                                         "elapsed_seconds": time.perf_counter() - started})
        print(f"{args.command}: {result['status']}; evidence: {output}")
        return 0 if result["status"] == "passed" else 4
    except Exception as error:
        write_json(output / stage_name, {"status": "failed", "command": args.command, "error": str(error),
                                         "elapsed_seconds": time.perf_counter() - started,
                                         "traceback": traceback.format_exc()})
        print(f"{args.command}: failed: {error}\nEvidence: {output}", file=sys.stderr)
        return 1


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command in WEEK3_COMMANDS:
        return week3_main(args)
    # Invalid configurations fail before importing data/torch or creating outputs.
    from eiaoar.config import DEFAULT_CONFIG, load_config, require_clean
    config_path = (args.config or DEFAULT_CONFIG).resolve()
    try:
        config = load_config(config_path)
        if args.command in ("smoke", "benchmark", "check-reproducibility", "train", "validate-clean", "attack-check", "train-smoke"):
            require_clean(config)
        if args.command in ("attack-check", "train-smoke") and args.batch_size is not None and args.batch_size < 1:
            raise ValueError("Diagnostic batch size must be positive")
        if args.command == "attack-check" and args.checkpoint is not None and args.source != "train":
            raise ValueError("Checkpoint attack audits require --source train")
        if args.command == "benchmark":
            if args.batch_sizes is not None and any(x < 1 for x in args.batch_sizes):
                raise ValueError("Benchmark batch sizes must be positive")
            if any(x < 0 for x in args.workers):
                raise ValueError("Benchmark workers must be nonnegative")
    except Exception as error:
        print(f"Configuration error: {error}", file=sys.stderr)
        return 2
    if args.command == "validate-config" and args.output_dir is None:
        print(json.dumps(config.resolved(), indent=2, sort_keys=True))
        return 0
    from eiaoar.runtime import environment, new_output, provenance, seed_everything, write_json
    output = (args.output_dir or new_output(args.command)).resolve()
    if args.command in ("attack-check", "train-smoke", "train", "validate-clean") and output.exists():
        print(f"Use a new evidence directory: {output}", file=sys.stderr)
        return 2
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    write_json(output / "config.json", config.resolved())
    try:
        if args.command == "validate-config":
            result = {"status": "passed", "config": config.resolved()}
        elif args.command == "environment":
            result = {"status": "passed", **environment()}
        else:
            seed_everything(config.randomness["seed"], config.randomness["deterministic"])
            if args.command == "prepare-data":
                from eiaoar.data import prepare_data, load_split
                result = {"status": "passed", **prepare_data(config, args.download)}
                write_json(output / "split_manifest.json", load_split(config))
            elif args.command == "check-data":
                from eiaoar.data import check_data
                result = {"status": "passed", **check_data(config)}
                if args.preview:
                    subprocess.run([sys.executable, "-m", "eiaoar.preview_worker", str(config_path), str(output)], check=True)
                    result["visual_inspection"] = "pending manual inspection of train_preview.png and validation_preview.png"
            elif args.command == "smoke":
                from eiaoar.diagnostics import smoke
                result = smoke(config, args.device, args.source)
            elif args.command == "check-reproducibility":
                from eiaoar.diagnostics import check_reproducibility
                result = check_reproducibility(config_path, output, args.include_cuda)
            elif args.command == "attack-check":
                from eiaoar.week2_diagnostics import attack_check
                result = attack_check(config, output, args.device, args.source,
                                      args.batch_size or config.loader["batch_size"], args.checkpoint, args.preview)
            elif args.command == "train-smoke":
                from eiaoar.week2_diagnostics import train_smoke
                result = train_smoke(config_path, config, output, args.device, args.source,
                                     args.batch_size or config.loader["batch_size"])
            elif args.command == "train":
                from eiaoar.training.baseline import train_baseline
                result = train_baseline(config, output, args.device)
            elif args.command == "validate-clean":
                from eiaoar.training.baseline import validate_checkpoint
                result = validate_checkpoint(config, args.checkpoint, args.device)
            else:
                from eiaoar.diagnostics import benchmark
                result = benchmark(config_path, output, args.device, args.batch_sizes or [config.loader["batch_size"]], args.workers)
        write_json(output / (args.command.replace("-", "_") + ".json"), result)
        if args.command != "train":
            purpose = "Week 2 development diagnostics" if args.command in ("attack-check", "train-smoke", "validate-clean") else "Week 1 diagnostics, not a research training run"
            write_json(output / "provenance.json", provenance(config, purpose=purpose))
        write_json(output / "stage.json", {"status": "passed", "command": args.command, "elapsed_seconds": time.perf_counter() - started})
        print(f"{args.command}: passed; evidence: {output}")
        return 0
    except Exception as error:
        write_json(output / "stage.json", {"status": "failed", "command": args.command,
                   "elapsed_seconds": time.perf_counter() - started, "error": str(error), "traceback": traceback.format_exc()})
        if args.command == "train":
            progress_path = output / "progress.json"
            progress = json.loads(progress_path.read_text()) if progress_path.exists() else {"completed_epochs": 0}
            progress.update(status="failed", error=str(error))
            write_json(progress_path, progress)
        print(f"{args.command}: failed: {error}\nEvidence: {output}", file=sys.stderr)
        return 1
