"""Write a run.json provenance record beside benchmark outputs."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

#: Benchmark outputs, left out of the recorded diff so a rerun does not record its own
#: previous outputs.
OUTPUTS = (":!benchmarks/**/*.run.json", ":!benchmarks/**/*.csv", ":!benchmarks/**/*.png")


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True).stdout.strip()


def write_run_json(path: Path, config: dict, started: datetime, extra: dict | None = None) -> None:
    """Record commit, dirty diff, config, command, environment and timing in ``path``."""
    ended = datetime.now(UTC)
    lock = (REPO / "uv.lock").read_bytes()
    record = {
        "commit": _git("rev-parse", "HEAD"),
        "dirty_diff": _git("diff", "HEAD", "--", ".", *OUTPUTS),
        "command": " ".join(sys.argv),
        "config": config,
        "uv_lock_sha256": hashlib.sha256(lock).hexdigest(),
        "python": platform.python_version(),
        "machine": f"{platform.system()} {platform.machine()}, {os.cpu_count()} CPUs",
        "started": started.isoformat(),
        "ended": ended.isoformat(),
        "wall_clock_s": (ended - started).total_seconds(),
        **(extra or {}),
    }
    path.write_text(json.dumps(record, indent=2) + "\n")
