"""Retry filesystem calls when a network mount is briefly unreachable.

Lab runs write under a NAS path. When the mount drops, Linux often raises
OSError with errno 112 (Host is down). Without a retry the whole sweep
dies, even though the same path works again a few minutes later.

Set ROWS_NAS_RETRY_MAX_S (default 7200) and ROWS_NAS_RETRY_SLEEP_S
(default 15) to tune how long a call waits for the mount to return.
"""

from __future__ import annotations

import errno
import os
import sys
import time
from typing import Callable, TypeVar

T = TypeVar("T")

TRANSIENT_ERRNOS = {
    errno.EIO,
    errno.ENXIO,
    errno.ENODEV,
    errno.ECONNRESET,
    errno.ENOTCONN,
    errno.ETIMEDOUT,
    errno.EHOSTDOWN,
    getattr(errno, "ESTALE", 116),
    getattr(errno, "EREMOTEIO", 121),
    getattr(errno, "EHOSTUNREACH", 113),
    getattr(errno, "ENETUNREACH", 101),
}

_TRANSIENT_TEXT = (
    "host is down",
    "stale file handle",
    "input/output error",
    "connection timed out",
    "network is unreachable",
    "no route to host",
    "resource temporarily unavailable",
)


def is_transient_oserror(exc: BaseException) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    if not isinstance(exc, OSError):
        return False
    if exc.errno in TRANSIENT_ERRNOS:
        return True
    message = str(exc).lower()
    return any(token in message for token in _TRANSIENT_TEXT)


def retry_fs(
    op: Callable[[], T],
    *,
    what: str = "filesystem",
    max_wait_s: float | None = None,
    sleep_s: float | None = None,
    quiet: bool = False,
) -> T:
    """Call ``op`` until it succeeds or the wait budget is exhausted."""
    max_wait = float(
        os.environ.get(
            "ROWS_NAS_RETRY_MAX_S",
            str(7200.0 if max_wait_s is None else max_wait_s),
        )
    )
    pause = float(
        os.environ.get(
            "ROWS_NAS_RETRY_SLEEP_S",
            str(15.0 if sleep_s is None else sleep_s),
        )
    )
    started = time.monotonic()
    attempt = 0
    while True:
        attempt += 1
        try:
            return op()
        except OSError as exc:
            if not is_transient_oserror(exc):
                raise
            waited = time.monotonic() - started
            remaining = max_wait - waited
            if remaining <= 0:
                raise
            delay = pause if pause > 0 else min(0.05, remaining)
            delay = min(delay, remaining)
            if not quiet:
                print(
                    f"NAS/transient I/O on {what} "
                    f"(attempt {attempt}, errno={exc.errno}): {exc}; "
                    f"retry in {delay:.0f}s, {remaining:.0f}s budget left",
                    file=sys.stderr,
                    flush=True,
                )
            time.sleep(delay)


def unlink_quiet(path, *, missing_ok: bool = True) -> None:
    """Best-effort unlink that waits for the mount, then ignores leftover errors."""

    def _unlink() -> None:
        path.unlink(missing_ok=missing_ok)

    try:
        retry_fs(_unlink, what=f"unlink {path}", quiet=True)
    except OSError as exc:
        if missing_ok and (
            getattr(exc, "errno", None) == errno.ENOENT or is_transient_oserror(exc)
        ):
            print(
                f"warning: could not unlink {path} after NAS retries: {exc}",
                file=sys.stderr,
                flush=True,
            )
            return
        raise
