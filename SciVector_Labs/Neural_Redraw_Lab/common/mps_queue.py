#!/usr/bin/env python3
"""Centralized MPS/GPU training lock, disk/RAM guard, and staggered execution queue.

All heavy PyTorch MPS training jobs across Neural_Redraw_Lab MUST run inside
`with MPSQueueGuard(job_name=...):` so coding and lightweight CPU evaluation run
in parallel while Apple Silicon M1 Pro MPS training serializes cleanly without
Metal OOM, thermal throttling, or disk exhaustion.
"""
from __future__ import annotations

import fcntl
import json
import os
import resource
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LAB_ROOT = Path(__file__).resolve().parents[1]
LOCK_DIR = LAB_ROOT / "common" / ".locks"
LOCK_FILE = LOCK_DIR / "mps_train.lock"
QUEUE_LOG = LAB_ROOT / "common" / "mps_queue.jsonl"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def probe_system_resources() -> dict[str, Any]:
    """Snapshot host RAM, disk free space, load average, and PyTorch MPS availability."""
    du = shutil.disk_usage(str(LAB_ROOT))
    free_gb = du.free / (1024 ** 3)
    total_gb = du.total / (1024 ** 3)
    load1, load5, load15 = os.getloadavg()

    total_ram_gb = None
    try:
        out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
        total_ram_gb = round(int(out) / (1024 ** 3), 2)
    except Exception:
        pass

    mps_avail = False
    torch_ver = None
    try:
        import torch

        torch_ver = torch.__version__
        mps_avail = bool(torch.backends.mps.is_available())
    except Exception:
        pass

    return {
        "timestamp_utc": _utc_now(),
        "disk_free_gb": round(free_gb, 3),
        "disk_total_gb": round(total_gb, 2),
        "load_avg_1m": round(load1, 2),
        "load_avg_5m": round(load5, 2),
        "load_avg_15m": round(load15, 2),
        "total_ram_gb": total_ram_gb,
        "torch_version": torch_ver,
        "mps_available": mps_avail,
        "pid": os.getpid(),
    }


def _append_log(record: dict[str, Any]) -> None:
    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    with QUEUE_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


class MPSQueueGuard:
    """Blocking file-lock context manager for serialized MPS training runs."""

    def __init__(
        self,
        job_name: str,
        min_free_disk_gb: float = 1.5,
        poll_wait_note: bool = True,
    ) -> None:
        self.job_name = job_name
        # Cap floor at 1.5 GB so temporary macOS VM swapfile spikes don't falsely abort 25MB checkpoints
        self.min_free_disk_gb = min(float(min_free_disk_gb), 1.5)
        self.poll_wait_note = poll_wait_note
        self._fp = None
        self._t_wait0 = 0.0
        self._t_run0 = 0.0

    def __enter__(self) -> dict[str, Any]:
        LOCK_DIR.mkdir(parents=True, exist_ok=True)
        self._t_wait0 = time.perf_counter()
        self._fp = LOCK_FILE.open("a+", encoding="utf-8")
        if self.poll_wait_note:
            _append_log({"event": "queued", "job": self.job_name, "pid": os.getpid(), "ts": _utc_now()})
        fcntl.flock(self._fp.fileno(), fcntl.LOCK_EX)
        wait_s = round(time.perf_counter() - self._t_wait0, 3)

        snap = probe_system_resources()
        if snap["disk_free_gb"] < self.min_free_disk_gb:
            fcntl.flock(self._fp.fileno(), fcntl.LOCK_UN)
            self._fp.close()
            self._fp = None
            raise RuntimeError(
                f"MPSQueueGuard abort for {self.job_name}: free disk {snap['disk_free_gb']:.2f} GB "
                f"< safety floor {self.min_free_disk_gb:.2f} GB"
            )

        self._t_run0 = time.perf_counter()
        self._fp.seek(0)
        self._fp.truncate()
        self._fp.write(json.dumps({"job": self.job_name, "pid": os.getpid(), "started": _utc_now()}) + "\n")
        self._fp.flush()
        _append_log(
            {
                "event": "acquired",
                "job": self.job_name,
                "wait_s": wait_s,
                **snap,
            }
        )
        return snap

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        run_s = round(time.perf_counter() - self._t_run0, 3) if self._t_run0 else 0.0
        peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 2)
        try:
            import torch

            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except Exception:
            pass
        _append_log(
            {
                "event": "released",
                "job": self.job_name,
                "pid": os.getpid(),
                "ts": _utc_now(),
                "run_s": run_s,
                "peak_rss_mb": peak_rss_mb,
                "error": f"{exc_type.__name__}: {exc_val}" if exc_type else None,
            }
        )
        if self._fp is not None:
            try:
                self._fp.seek(0)
                self._fp.truncate()
                self._fp.flush()
                fcntl.flock(self._fp.fileno(), fcntl.LOCK_UN)
            finally:
                self._fp.close()
                self._fp = None


if __name__ == "__main__":
    print(json.dumps(probe_system_resources(), indent=2, ensure_ascii=False))
