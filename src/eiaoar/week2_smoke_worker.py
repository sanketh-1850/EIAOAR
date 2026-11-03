"""Fresh process for repeatable four-method shared-step diagnostics."""

from pathlib import Path
import sys
import traceback

from eiaoar.config import load_config
from eiaoar.runtime import write_json


def main():
    config_path, output, device, source, size = sys.argv[1:]
    try:
        from eiaoar.week2_diagnostics import train_smoke_once
        train_smoke_once(load_config(config_path), Path(output), device, source, int(size))
    except Exception as error:
        write_json(Path(output) / "failure.json", {"status": "failed", "error": str(error), "traceback": traceback.format_exc()})
        print(traceback.format_exc(), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
