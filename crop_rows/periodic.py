"""Semi-local periodic pattern fitting and score-weighted fusion."""

from __future__ import annotations

import numpy as np
from scipy.signal import detrend

from crop_rows.alignment import column_profile, refine_angle, rotate_omit
from crop_rows.config import ImageParams
from crop_rows.soil_mask import StageError


def periodic_consensus(mask: np.ndarray, params: ImageParams, on_step=None) -> tuple[np.ndarray, np.ndarray, dict]:
    """Fit overlapping tiles and fuse them by a score-weighted majority vote."""
    height, width = mask.shape
    side = int(round(params.tile_periods * params.lambda0))
    if side < 2:
        raise StageError("The tile side is shorter than 2 pixels.")
    origins = tile_origins(height, width, side, params.n_ov)
    if not origins:
        raise StageError(
            f"The image ({width} x {height}) is smaller than one tile of side {side}."
        )

    vote_sum = np.zeros((height, width), dtype=np.float64)
    weight_sum = np.zeros((height, width), dtype=np.float64)
    tiles = []
    periods = []
    n_tiles = len(origins)
    if on_step is not None:
        on_step(0, n_tiles, "tiles")
    for index, (y0, x0) in enumerate(origins, start=1):
        tile = mask[y0:y0 + side, x0:x0 + side]
        fit = fit_tile(tile, params, image_height=height)
        record = {"tile_y": y0, "tile_x": x0, "kept": fit is not None}
        if fit is not None:
            record.update(fit["record"])
            tiles.append(record)
            periods.append(fit["period"])
            weight = fit["weight"]
            if weight > 0:
                rendered = render_template(side, fit["period"], fit["phase"], fit["width"])
                back = rotate_omit(rendered, -fit["theta"])
                covered = np.isfinite(back)
                vote_sum[y0:y0 + side, x0:x0 + side][covered] += weight * back[covered]
                weight_sum[y0:y0 + side, x0:x0 + side][covered] += weight
        else:
            tiles.append(record)
        if on_step is not None:
            on_step(index, n_tiles, "tiles")

    if not periods:
        raise StageError("No tile produced a period inside the search band.")
    lambda_bar = float(np.mean(periods))
    vote = np.full((height, width), np.nan, dtype=np.float64)
    covered = weight_sum > 0
    vote[covered] = vote_sum[covered] / weight_sum[covered]
    consensus = np.zeros((height, width), dtype=np.float64)
    consensus[np.isfinite(vote) & (vote >= params.vote_threshold)] = 1.0
    info = {
        "tile_side": side,
        "stride": side / params.n_ov,
        "n_tiles": len(origins),
        "n_tiles_kept": len(periods),
        "lambda_bar": lambda_bar,
        "tiles": tiles,
    }
    return consensus, vote, info


def tile_origins(height: int, width: int, side: int, n_ov: int) -> list[tuple[int, int]]:
    """Top-left corners of full square tiles. The stride is L / N_ov.

    The uniform grid starts at the origin. If it does not already reach the
    right or bottom edge, one extra column or row is locked to that edge so
    the margin is covered. A tile is added only when the whole square fits.
    """
    stride = side / float(n_ov)
    origins = []
    seen = set()

    def add(y0: int, x0: int) -> None:
        if y0 < 0 or x0 < 0 or y0 + side > height or x0 + side > width:
            return
        origin = (int(y0), int(x0))
        if origin in seen:
            return
        seen.add(origin)
        origins.append(origin)

    y = 0.0
    while y + side <= height + 1e-6:
        x = 0.0
        while x + side <= width + 1e-6:
            add(int(round(y)), int(round(x)))
            x += stride
        y += stride
    if side <= width and not any(x0 + side == width for _y0, x0 in origins):
        for y0 in sorted({y0 for y0, _x0 in origins}):
            add(y0, width - side)
    if side <= height and not any(y0 + side == height for y0, _x0 in origins):
        for x0 in sorted({x0 for _y0, x0 in origins}):
            add(height - side, x0)
    return origins


def fit_tile(tile: np.ndarray, params: ImageParams, image_height: int) -> dict | None:
    """Local orientation, period, phase, and stripe width for one tile."""
    try:
        theta, _variance = refine_angle(tile, 0.0, params.lambda0, image_height)
    except StageError:
        return None
    aligned = rotate_omit(tile, theta)
    profile = column_profile(aligned)
    prepared = prepare_profile(profile, params.lambda0, params.period_low, params.period_high)
    if prepared is None:
        return None
    xs, signal, period = prepared
    phase_width = fit_phase_and_width(
        xs,
        signal,
        period,
        params.phase_width_factor,
        params.max_width_factor,
    )
    if phase_width is None:
        return None
    phase, width, score = phase_width
    return {
        "theta": float(theta),
        "period": float(period),
        "phase": float(phase),
        "width": float(width),
        "weight": float(max(0.0, score)),
        "record": {
            "theta_rad": float(theta),
            "lambda_t": float(period),
            "phi": float(phase),
            "w": float(width),
            "r": float(score),
            "omega": float(max(0.0, score)),
            "kept": True,
        },
    }


def prepare_profile(profile: np.ndarray, lambda0: float, period_low: float, period_high: float):
    """Detrend the longest finite run and return the period-maximizing lag."""
    start, end = longest_finite_run(profile)
    if end - start < 3:
        return None
    values = profile[start:end]
    values = detrend(values, type="linear")
    values = values - np.mean(values)
    if not np.isfinite(values).all() or float(np.dot(values, values)) == 0.0:
        return None
    autocorr = autocorrelation(values)
    if autocorr is None:
        return None
    period = best_period(autocorr, lambda0, period_low, period_high)
    if period is None:
        return None
    xs = np.arange(start, end, dtype=np.float64)
    return xs, values, int(period)


def longest_finite_run(profile: np.ndarray) -> tuple[int, int]:
    finite = np.isfinite(profile)
    best = (0, 0)
    start = None
    for index, flag in enumerate(finite):
        if flag and start is None:
            start = index
        if start is not None and (not flag or index == len(finite) - 1):
            end = index + 1 if flag else index
            if end - start > best[1] - best[0]:
                best = (start, end)
            start = None
    return best


def autocorrelation(values: np.ndarray) -> np.ndarray | None:
    """Linear autocorrelation from the Wiener–Khinchin theorem."""
    n = len(values)
    spectrum = np.fft.rfft(values, n=2 * n)
    corr = np.fft.irfft(spectrum * np.conjugate(spectrum), n=2 * n)[:n]
    if not np.isfinite(corr[0]) or corr[0] <= 0:
        return None
    return corr / corr[0]


def best_period(autocorr: np.ndarray, lambda0: float, period_low: float, period_high: float) -> int | None:
    low = max(1, int(np.ceil(period_low * lambda0)))
    high = min(len(autocorr) - 1, int(np.floor(period_high * lambda0)))
    if high < low:
        return None
    lag = low + int(np.argmax(autocorr[low:high + 1]))
    return lag


def fit_phase_and_width(xs, signal, period, phase_width_factor, max_width_factor):
    """Search phase at a fixed width, then width at a fixed phase, and repeat both once."""
    phase = best_phase(xs, signal, period, phase_width_factor * period)
    if phase is None:
        return None
    width = best_width(xs, signal, period, phase, max_width_factor)
    if width is None:
        return None
    phase = best_phase(xs, signal, period, width)
    if phase is None:
        return None
    width = best_width(xs, signal, period, phase, max_width_factor)
    if width is None:
        return None
    score = pearson(signal, periodic_template(xs, period, phase, width))
    if not np.isfinite(score):
        return None
    return phase, width, float(score)


def best_phase(xs, signal, period, width) -> float | None:
    best_score = -np.inf
    best = None
    for phase in range(int(np.ceil(period))):
        score = pearson(signal, periodic_template(xs, period, phase, width))
        if np.isfinite(score) and score > best_score:
            best_score = float(score)
            best = float(phase)
    return best


def best_width(xs, signal, period, phase, max_width_factor) -> float | None:
    limit = int(np.floor(max_width_factor * period))
    best_score = -np.inf
    best = None
    for width in range(0, limit + 1):
        score = pearson(signal, periodic_template(xs, period, phase, width))
        if np.isfinite(score) and score > best_score:
            best_score = float(score)
            best = float(width)
    return best


def periodic_template(x, period, phase, width) -> np.ndarray:
    """One inside a stripe of width ``width`` centered at ``phase`` in each period."""
    if width <= 0 or period <= 0:
        return np.zeros(np.shape(x), dtype=np.float64)
    distance = np.abs((np.asarray(x) - phase + period / 2.0) % period - period / 2.0)
    return (distance <= width / 2.0).astype(np.float64)


def render_template(side: int, period: float, phase: float, width: float) -> np.ndarray:
    row = periodic_template(np.arange(side, dtype=np.float64), period, phase, width)
    return np.broadcast_to(row, (side, side)).copy()


def pearson(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    a = a - np.mean(a)
    b = b - np.mean(b)
    denom = np.sqrt(np.dot(a, a) * np.dot(b, b))
    if not np.isfinite(denom) or denom == 0:
        return float("nan")
    return float(np.dot(a, b) / denom)
