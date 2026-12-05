"""
Where runs write their data, and what they record about themselves.

Every run gets a dated folder under ``data_dir()``.  On the laptop that is
``results/`` in the repo (git ignores it); on a cluster, point ``LAB_DATA``
at scratch space:

    export LAB_DATA=/scratch/$USER/lab

``provenance()`` returns what is needed to trace a figure back to the code
and machine that made it: the git commit (and whether the tree had
uncommitted changes), the device, and the library versions.
"""

import os
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def data_dir():
    """Root folder for run outputs: ``$LAB_DATA`` or ``<repo>/results``."""
    return Path(os.environ.get("LAB_DATA", REPO_ROOT / "results"))


def run_dir(name):
    """Create and return a new dated folder ``<data_dir>/<stamp>_<name>``."""
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    path = data_dir() / f"{stamp}_{name}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _git(*args):
    try:
        out = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True,
                             text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _device():
    try:
        from numba import cuda
        if cuda.is_available():
            return f"cuda:{cuda.get_current_device().name.decode()}"
    except Exception:  # no numba, no driver, or no GPU: all mean "CPU"
        pass
    return "cpu"


def provenance():
    """A JSON-ready record of the code, machine and libraries of this run."""
    import numpy as np
    status = _git("status", "--porcelain")
    return {
        "time": datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(status) if status is not None else None,
        "host": platform.node(),
        "device": _device(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
    }
