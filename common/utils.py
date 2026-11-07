"""Shared helpers used by every pair: seeding, device selection, run folders,
environment capture and JSON/CSV saving.

Every experiment writes into results/<pair>/<timestamp>/ together with the
exact config and the hardware/software it ran on, so each number in the
report can be traced back to a run.
"""
from __future__ import annotations

import json
import os
import platform
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU + CUDA) for repeatable runs."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device(prefer: str = "auto"):
    import torch

    if prefer == "cpu":
        return torch.device("cpu")
    if prefer in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def env_info() -> dict:
    """Record the software and hardware used for a run."""
    info = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_memory_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / 1e9, 2
            )
            info["cuda_version"] = torch.version.cuda
    except ImportError:
        pass
    try:
        import torch_geometric

        info["torch_geometric"] = torch_geometric.__version__
    except ImportError:
        pass
    return info


def make_run_dir(pair: str, tag: str | None = None) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"{stamp}_{tag}" if tag else stamp
    path = RESULTS_DIR / pair / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def latest_run_dir(pair: str, tag: str | None = None) -> Path | None:
    """Newest run folder for a pair; with tag, only folders named <stamp>_<tag>."""
    base = RESULTS_DIR / pair
    if not base.exists():
        return None
    runs = sorted(p for p in base.iterdir() if p.is_dir() and (tag is None or p.name.endswith("_" + tag)))
    return runs[-1] if runs else None


def save_json(obj, path: Path) -> None:
    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return str(o)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=default)


def load_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class Timer:
    """Context manager: `with Timer() as t: ...; t.seconds`."""

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self._start
        return False
