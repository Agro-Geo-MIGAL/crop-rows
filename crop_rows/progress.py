"""Terminal progress for a run. This display does not enter the row fit."""

from __future__ import annotations

import json
import shutil
import sys
import threading
import time
from pathlib import Path

from crop_rows.fs_retry import retry_fs


STAGE_LABEL = {
    "load": "loading image",
    "soil_mask": "soil mask",
    "global_alignment": "global alignment",
    "periodic_fit": "periodic fit",
    "line_extraction": "line extraction",
    "projective": "projective fit",
    "quality": "quality score",
    "final": "saving result",
}
DETAIL_LABEL = {
    "fft": "spectrum",
    "angles": "angle",
    "tiles": "tile",
}
# One bar covers the whole image, from 0 to 100. The shares are the mean
# fraction of runtime on the example images. Loading sits in the first
# sixth and saving the result in the last, so the note is k/6.
STAGE_SHARE = {
    "load": 0.1,
    "soil_mask": 8.0,
    "global_alignment": 18.6,
    "periodic_fit": 72.3,
    "line_extraction": 0.2,
    "projective": 0.2,
    "quality": 0.4,
    "final": 0.2,
}
STAGE_NUMBER = {
    "load": 1,
    "soil_mask": 1,
    "global_alignment": 2,
    "periodic_fit": 3,
    "line_extraction": 4,
    "projective": 5,
    "quality": 6,
    "final": 6,
}
N_SHOWN_STAGES = 6


class Progress:
    """One image writes its current stage where the parent process can read it."""

    def __init__(self, path: Path, image: str, n_stages: int) -> None:
        self.path = path
        self.image = image
        self.n_stages = n_stages
        self.stage = ""
        self.stage_index = 0
        self.done = 0
        self.total = 0
        self.detail = ""
        self.status = "running"
        self.error = None
        self.s_m = None
        self.runtime_s = None
        self._stage_started = time.perf_counter()
        self._last_write = 0.0

    def begin(self, stage: str, stage_index: int) -> None:
        self.stage = stage
        self.stage_index = stage_index
        self.done = 0
        self.total = 0
        self.detail = ""
        self.status = "running"
        self.error = None
        self._stage_started = time.perf_counter()
        self._write(force=True)

    def step(self, done: int, total: int, detail: str = "") -> None:
        force = detail != self.detail or done == total or done == 1
        self.done = done
        self.total = total
        self.detail = detail
        self._write(force=force)

    def mark_done(self, score=None, runtime_s=None) -> None:
        self.status = "done"
        self.s_m = None if score is None else float(score)
        self.runtime_s = None if runtime_s is None else float(runtime_s)
        self._write(force=True)

    def fail(self, message: str) -> None:
        self.status = "error"
        self.error = message
        self._write(force=True)

    def _write(self, force: bool) -> None:
        now = time.monotonic()
        if not force and now - self._last_write < 0.5:
            return
        self._last_write = now
        payload = {
            "image": self.image,
            "status": self.status,
            "stage": self.stage,
            "stage_index": self.stage_index,
            "n_stages": self.n_stages,
            "done": self.done,
            "total": self.total,
            "detail": self.detail,
            "elapsed_s": round(time.perf_counter() - self._stage_started, 1),
            "error": self.error,
            "S_M": self.s_m,
            "runtime_s": self.runtime_s,
        }
        temporary = self.path.with_name(self.path.name + ".tmp")

        def _persist() -> None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary.write_text(json.dumps(payload) + "\n", encoding="utf-8")
            temporary.replace(self.path)

        retry_fs(_persist, what=f"progress {self.path}")


class ProgressScreen:
    """Keep one bar per image and overwrite those same lines."""

    def __init__(self, images: list[tuple[str, Path]]) -> None:
        self._images = images
        self._drawn = 0
        self._stream = _progress_stream()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="progress-screen", daemon=True)

    def start(self) -> None:
        self._write("\033[?25l")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        with self._lock:
            self._render()
            self._write("\033[?25h")
        self._stream.flush()

    def _loop(self) -> None:
        while not self._stop.wait(0.5):
            with self._lock:
                self._render()

    def _render(self) -> None:
        lines = [_fit_line(_line_for(image, path), self._stream) for image, path in self._images]
        if self._drawn:
            self._write(f"\033[{self._drawn}F")
        for line in lines:
            self._write("\033[2K" + line + "\n")
        self._stream.flush()
        self._drawn = len(lines)

    def _write(self, text: str) -> None:
        self._stream.write(text)


def format_progress(info: dict) -> str:
    image = _short_name(str(info.get("image") or ""))
    status = info.get("status")
    if status == "done":
        return _row(image, 100, _done_label(info))
    if status == "error":
        return _row(image, 0, f"error: {info.get('error')}")
    if status != "running":
        return _row(image, 0, "waiting")
    done = int(info.get("done") or 0)
    total = int(info.get("total") or 0)
    stage = str(info.get("stage") or "")
    number = STAGE_NUMBER.get(stage, 0)
    label = STAGE_LABEL.get(stage, stage.replace("_", " ") or "starting")
    if number:
        label = f"{label}  {number}/{N_SHOWN_STAGES}"
    detail = str(info.get("detail") or "")
    if detail and total:
        unit = DETAIL_LABEL.get(detail, detail)
        label = f"{label}, {unit} {done}/{total}"
    return _row(image, _overall_percent(stage, done, total), label)


def _done_label(info: dict) -> str:
    score = info.get("S_M")
    if score is None:
        score_text = "S_M=none"
    else:
        score_text = f"S_M={float(score):.4f}"
    runtime = info.get("runtime_s")
    if runtime is None:
        return f"done  {score_text}"
    return f"done  {score_text}  {_clock(float(runtime))}"


def _overall_percent(stage: str, done: int, total: int) -> float:
    """Position on the single 0–100 bar, including earlier stages."""
    start = 0.0
    for name, share in STAGE_SHARE.items():
        if name != stage:
            start += share
            continue
        fraction = 0.0 if total <= 0 else min(1.0, max(0.0, done / total))
        return start + share * fraction
    return start


def _row(image: str, percent: float, label: str) -> str:
    shown = min(100, max(0, int(round(percent))))
    return f"{image:<28}  {_bar(shown, 100)}  {shown:3d}%  {label}"


def _line_for(image: str, path: Path) -> str:
    info = _read_progress(path) or {"status": "waiting"}
    info["image"] = image
    return format_progress(info)


def _progress_stream():
    return sys.stderr


def _fit_line(line: str, stream) -> str:
    columns = _columns(stream)
    if len(line) <= columns:
        return line
    return line[:columns]


def _columns(stream) -> int:
    try:
        if stream.isatty():
            return max(40, shutil.get_terminal_size(stream).columns - 1)
    except OSError:
        pass
    return 120


def _short_name(name: str, width: int = 28) -> str:
    if len(name) <= width:
        return name
    keep = width - 1
    left = keep // 2
    right = keep - left
    return name[:left] + "…" + name[-right:]


def _read_progress(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _bar(done: int, total: int, width: int = 20) -> str:
    if total <= 0:
        return "[" + "-" * width + "]"
    filled = int(round(width * done / total))
    filled = min(width, max(0, filled))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def _clock(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


