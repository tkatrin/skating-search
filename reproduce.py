"""Recreate all results from the data snapshot."""

import os
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    for step in [
        "baseline.py",
        "-m unittest -q",
        "vectors.py",
        "train.py",
        "offline.py",
        "augment.py",
        "upgrade.py",
        "evaluate.py",
        "dashboard.py",
        "tie_check.py",
        "verify.py",
        "check_programs.py",
        "probes.py",
        "compare.py",
        "checkpoints.py",
    ]:
        print(step, flush=True)
        subprocess.run(
            [sys.executable, "-u", *step.split()],
            check=True,
            cwd=Path(__file__).resolve().parent,
            env={**os.environ, "TOKENIZERS_PARALLELISM": "false"},
        )
