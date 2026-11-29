"""Reproducible initialization and machine-readable diagnostic provenance."""

from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
import hashlib
import json
import os
import random
import subprocess
import sys
import time
import uuid

from eiaoar.config import PROJECT_ROOT


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    replace_file(temporary, path)


def replace_file(temporary, path):
    """Publish a complete file atomically, including during transient Windows file locks."""
    for delay in (.05, .1, .2, .4, None):
        try:
            temporary.replace(path)
            return
        except PermissionError as error:
            # A transient Windows file lock can block an otherwise valid atomic replacement.
            if delay is None or getattr(error, "winerror", None) not in (5, 32, 33):
                raise
            time.sleep(delay)


def new_output(command):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return PROJECT_ROOT / "runs" / f"{command}-{stamp}-{uuid.uuid4().hex[:8]}"


def seed_everything(seed, deterministic=True):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import numpy as np
    import torch

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic)
    # Use FP32 throughout the diagnostic comparison.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def seed_worker(worker_id):
    import numpy as np
    import torch
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)
    torch.set_num_threads(1)


def resolve_device(requested):
    import torch
    if requested == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but unavailable; requires Apple-silicon PyTorch")
        return "mps"
    available = torch.cuda.is_available()
    if requested == "cuda" and not available:
        raise RuntimeError("CUDA requested but unavailable; verify the CUDA wheel and NVIDIA driver")
    actual = "cuda" if requested in ("cuda", "auto") and available else "cpu"
    return actual


def synchronize(device):
    import torch
    kind = getattr(device, "type", device)
    if kind == "cuda":
        torch.cuda.synchronize()
    elif kind == "mps":
        torch.mps.synchronize()


def reset_peak_memory(device):
    import torch
    if getattr(device, "type", device) == "cuda":
        torch.cuda.reset_peak_memory_stats()


def peak_memory(device):
    import torch
    kind = getattr(device, "type", device)
    if kind == "cuda":
        return {"peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
    if kind == "mps":
        # MPS exposes no peak counter; report current driver allocation as a lower bound.
        return {"peak_allocated_bytes": torch.mps.driver_allocated_memory(), "peak_reserved_bytes": 0}
    return {"peak_allocated_bytes": 0, "peak_reserved_bytes": 0}


def git_info():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, stderr=subprocess.DEVNULL, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=PROJECT_ROOT, text=True).strip())
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


def environment():
    import torch
    packages = {p.metadata["Name"]: p.version for p in metadata.distributions()}
    result = {"python": sys.version, "interpreter": sys.executable, "platform": sys.platform,
              "packages": dict(sorted(packages.items())), "torch_cuda_build": torch.version.cuda,
              "cuda_available": torch.cuda.is_available(), "git": git_info(),
              "cpu_threads": torch.get_num_threads()}
    if result["cuda_available"]:
        free, total = torch.cuda.mem_get_info()
        result["gpu"] = {"name": torch.cuda.get_device_name(), "total_bytes": total, "free_bytes": free,
                         "compute_capability": list(torch.cuda.get_device_capability())}
    try:
        result["nvidia_smi"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free", "--format=csv,noheader"],
            text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.SubprocessError):
        result["nvidia_smi"] = None
    return result


def provenance(config, purpose="Week 1 diagnostics, not a research training run", run_id=None):
    versions = {name: metadata.version(name) for name in ("eiaoar", "torch", "torchvision", "numpy", "PyYAML")}
    files = sorted((PROJECT_ROOT / "src" / "eiaoar").rglob("*.py"))
    files += [PROJECT_ROOT / "pyproject.toml", PROJECT_ROOT / "requirements.windows-cu126.lock.txt"]
    source_hashes = {str(path.relative_to(PROJECT_ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    return {"run_id": run_id or uuid.uuid4().hex, "created_utc": datetime.now(timezone.utc).isoformat(),
            "python": sys.version, "interpreter": sys.executable, "versions": versions,
            "config": config.resolved(), "config_hash": digest(config.resolved()), "git": git_info(),
            "seed": config.randomness["seed"], "split_seed": config.data["split_seed"],
            "deterministic": config.randomness["deterministic"],
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "source_hashes": source_hashes, "purpose": purpose}
