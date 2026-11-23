"""Wall-clock time and resident memory for one image process.

These records describe the run. They do not enter the row fit.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path


SAMPLE_INTERVAL_S = 0.5


class RunMeter:
    """Sample this process while a caller marks pipeline stages.

    ``prior_stages`` are completed stages from an earlier process. Their times
    stay in the total, so the clock does not count the gap between runs.
    A stage is recorded only after ``close_stage``. An interrupted stage is omitted.
    """

    def __init__(self, prior_stages: dict | None = None) -> None:
        self._prior = {
            name: dict(record)
            for name, record in (prior_stages or {}).items()
            if record.get("completed")
        }
        self.stage_name: str | None = None
        self._open = False
        self._stage_started = 0.0
        self._stage_seconds: dict[str, float] = {}
        self._samples: list[tuple[str, int]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="run-meter", daemon=True)
        self._thread.start()

    def stage(self, name: str) -> None:
        self.close_stage()
        self.stage_name = name
        self._stage_started = time.perf_counter()
        self._open = True
        self._mark()

    def close_stage(self) -> None:
        if not self._open or self.stage_name is None:
            return
        elapsed = time.perf_counter() - self._stage_started
        self._stage_seconds[self.stage_name] = self._stage_seconds.get(self.stage_name, 0.0) + elapsed
        self._open = False
        self.stage_name = None

    def report(self) -> dict:
        stages = {name: dict(record) for name, record in self._prior.items()}
        for name, seconds in self._stage_seconds.items():
            values = [value for stage, value in self._samples if stage == name]
            stages[name] = {
                "runtime_s": round(seconds, 3),
                "peak_rss_mib": _mib(max(values) if values else None),
                "mean_rss_mib": _mib(_mean(values)),
                "completed": True,
            }
        runtime = sum(record["runtime_s"] for record in stages.values())
        weighted = [
            (record["mean_rss_mib"], record["runtime_s"])
            for record in stages.values()
            if record.get("mean_rss_mib") is not None and record["runtime_s"]
        ]
        mean = None
        if weighted and sum(weight for _mean_value, weight in weighted):
            mean = round(sum(value * weight for value, weight in weighted) / sum(weight for _value, weight in weighted), 1)
        peaks = [record["peak_rss_mib"] for record in stages.values() if record.get("peak_rss_mib") is not None]
        hwm = _mib(_status_kib("VmHWM"))
        if hwm is not None:
            peaks.append(hwm)
        return {
            "runtime_s": round(runtime, 3),
            "peak_rss_mib": max(peaks) if peaks else None,
            "mean_rss_mib": mean,
            "sample_interval_s": SAMPLE_INTERVAL_S,
            "stages": stages,
        }

    def stop(self) -> None:
        self._open = False
        self.stage_name = None
        self._stop.set()
        self._thread.join(timeout=1.0)

    def _loop(self) -> None:
        while not self._stop.wait(SAMPLE_INTERVAL_S):
            self._mark()

    def _mark(self) -> None:
        if self.stage_name is None:
            return
        rss = _status_kib("VmRSS")
        if rss is not None:
            self._samples.append((self.stage_name, rss))


class ProcessGroupMeter:
    """Peak and mean of the summed resident memory of worker processes."""

    def __init__(self, pids) -> None:
        self._pids = pids
        self._samples: list[int] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="group-meter", daemon=True)
        self._thread.start()

    def finish(self) -> dict:
        self._stop.set()
        self._thread.join(timeout=1.0)
        self._mark()
        return {
            "simultaneous_peak_rss_mib": _mib(max(self._samples) if self._samples else None),
            "simultaneous_mean_rss_mib": _mib(_mean(self._samples)),
        }

    def _loop(self) -> None:
        while not self._stop.wait(SAMPLE_INTERVAL_S):
            self._mark()

    def _mark(self) -> None:
        try:
            pids = list(self._pids())
        except RuntimeError:
            return
        total = 0
        found = False
        for pid in pids:
            rss = _status_kib("VmRSS", pid)
            if rss is None:
                continue
            total += rss
            found = True
        if found:
            self._samples.append(total)


def _status_kib(field: str, pid: int | None = None) -> int | None:
    path = Path("/proc/self/status" if pid is None else f"/proc/{pid}/status")
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    prefix = field + ":"
    for line in lines:
        if line.startswith(prefix):
            parts = line.split()
            if len(parts) >= 2:
                return int(parts[1])
    return None


def _mean(values: list[int]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _mib(kib: float | None) -> float | None:
    if kib is None:
        return None
    return round(kib / 1024.0, 1)

