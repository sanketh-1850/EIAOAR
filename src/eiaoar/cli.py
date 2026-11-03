"""Explicit diagnostic commands; parsing/help never import PyTorch."""

import argparse
from pathlib import Path
import json
import subprocess
import sys
import time
import traceback


def parser():
    root = argparse.ArgumentParser(description="Week 1 CIFAR-10 infrastructure and clean diagnostics. No full training or test-set model evaluation.")
    commands = root.add_subparsers(dest="command", required=True)
    descriptions = {
        "validate-config": "Validate and print resolved settings; no dataset or GPU access.",
        "environment": "Capture Python, dependencies and available CPU/CUDA hardware.",
        "prepare-data": "Verify CIFAR-10 and immutable 45k/5k split; download only with --download.",
        "check-data": "Traverse all splits structurally; no model inference on test data.",
        "smoke": "One disposable clean optimizer update on synthetic or training images.",
        "check-reproducibility": "Compare independent fresh-process diagnostic runs.",
        "benchmark": "Measure disposable clean-step throughput; no research accuracy metrics.",
    }
    for name, description in descriptions.items():
        p = commands.add_parser(name, help=description, description=description)
        p.add_argument("--config", type=Path, help="YAML preset (default: project configs/week1.yaml)")
        p.add_argument("--output-dir", type=Path, help="Evidence directory (default: unique ignored runs directory)")
        if name == "prepare-data":
            p.add_argument("--download", action="store_true", help="Download missing official CIFAR-10 data")
        if name == "check-data":
            p.add_argument("--preview", action="store_true", help="Save 16-image training and validation previews")
        if name in ("smoke", "benchmark"):
            p.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
        if name == "smoke":
            p.add_argument("--source", choices=("synthetic", "train"), default="synthetic")
        if name == "check-reproducibility":
            p.add_argument("--include-cuda", action="store_true")
        if name == "benchmark":
            p.add_argument("--batch-sizes", type=int, nargs="+", default=None)
            p.add_argument("--workers", type=int, nargs="+", default=[0])
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    # Invalid configurations fail before importing data/torch or creating outputs.
    from eiaoar.config import DEFAULT_CONFIG, load_config, require_clean
    config_path = (args.config or DEFAULT_CONFIG).resolve()
    try:
        config = load_config(config_path)
        if args.command in ("smoke", "benchmark", "check-reproducibility"):
            require_clean(config)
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
            else:
                from eiaoar.diagnostics import benchmark
                result = benchmark(config_path, output, args.device, args.batch_sizes or [config.loader["batch_size"]], args.workers)
        write_json(output / (args.command.replace("-", "_") + ".json"), result)
        write_json(output / "provenance.json", provenance(config))
        write_json(output / "stage.json", {"status": "passed", "command": args.command, "elapsed_seconds": time.perf_counter() - started})
        print(f"{args.command}: passed; evidence: {output}")
        return 0
    except Exception as error:
        write_json(output / "stage.json", {"status": "failed", "command": args.command,
                   "elapsed_seconds": time.perf_counter() - started, "error": str(error), "traceback": traceback.format_exc()})
        print(f"{args.command}: failed: {error}\nEvidence: {output}", file=sys.stderr)
        return 1
