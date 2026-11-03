"""Isolated benchmark process; failures preserve their evidence."""

import sys
import traceback
from pathlib import Path

from eiaoar.config import load_config, require_clean
from eiaoar.runtime import write_json


def main():
    config_path, target, device, size, workers = sys.argv[1:]
    try:
        config = load_config(config_path)
        require_clean(config)
        from eiaoar.diagnostics import benchmark_one
        result = benchmark_one(config, device, int(size), int(workers))
    except Exception as error:
        import torch
        text = str(error)
        recoverable = isinstance(error, torch.OutOfMemoryError) or (int(workers) > 0 and "DataLoader worker" in text)
        result = {"status": "incomplete" if recoverable else "failed", "error": text,
                  "batch_size": int(size), "workers": int(workers), "requested_device": device,
                  "traceback": traceback.format_exc()}
    write_json(Path(target), result)
    return 0 if result["status"] == "passed" else (3 if result["status"] == "incomplete" else 1)


if __name__ == "__main__":
    raise SystemExit(main())
