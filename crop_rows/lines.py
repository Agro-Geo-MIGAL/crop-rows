"""Strip-wise linear fits, propagated from a seed row to both sides."""

from __future__ import annotations

import numpy as np

from crop_rows.config import ImageParams
from crop_rows.soil_mask import StageError


def extract_lines(consensus: np.ndarray, lambda_bar: float, params: ImageParams) -> list[dict]:
    """One near-vertical line per detected row, indexed from the seed at i = 0."""
    if not np.isfinite(lambda_bar) or lambda_bar <= 0:
        raise StageError("The mean row period is not positive.")
    height, width = consensus.shape
    profile = consensus_profile(consensus)
    peaks = local_maxima(profile)
    if not peaks:
        raise StageError("The consensus profile has no local maximum.")
    mid = (width - 1) / 2.0
    seed_peak = nearest(peaks, mid)
    seed = fit_strip(consensus, seed_peak, lambda_bar, height)
    if seed is None:
        raise StageError("The seed strip did not determine a line.")
    seed.update(index=0, peak=float(seed_peak))
    lines = [seed]
    used = {int(seed_peak)}
    for direction in (1, -1):
        anchor = seed
        while True:
            nxt = next_line(consensus, peaks, used, anchor, direction, lambda_bar, params.max_gap)
            if nxt is None:
                break
            lines.append(nxt)
            used.add(int(round(nxt["peak"])))
            anchor = nxt
    lines.sort(key=lambda item: item["index"])
    return lines


def consensus_profile(consensus: np.ndarray) -> np.ndarray:
    """Column mean of the consensus mask over the full image height."""
    height = consensus.shape[0]
    return consensus.sum(axis=0) / height


def local_maxima(profile: np.ndarray) -> list[int]:
    peaks = []
    n = len(profile)
    for index in range(n):
        left = profile[index - 1] if index > 0 else -np.inf
        right = profile[index + 1] if index + 1 < n else -np.inf
        if profile[index] > 0 and profile[index] > left and profile[index] >= right:
            peaks.append(index)
    return peaks


def nearest(peaks: list[int], target: float) -> int:
    return min(peaks, key=lambda index: (abs(index - target), index))


def next_line(consensus, peaks, used, anchor, direction, lambda_bar, max_gap):
    """The next row is the nearest still-unused peak at n periods from the anchor."""
    available = [peak for peak in peaks if peak not in used]
    if not available:
        return None
    for step in range(1, max_gap + 1):
        target = anchor["x_c"] + direction * step * lambda_bar
        peak = nearest(available, target)
        if direction * (peak - anchor["peak"]) <= 0:
            continue
        fit = fit_strip(consensus, peak, lambda_bar, consensus.shape[0])
        if fit is None:
            continue
        fit.update(index=int(anchor["index"] + direction * step), peak=float(peak))
        return fit
    return None


def fit_strip(consensus: np.ndarray, center: float, width: float, height: int) -> dict | None:
    """Least squares of positive pixels in a strip, solved by SVD."""
    half = width / 2.0
    x0 = max(0, int(np.ceil(center - half)))
    x1 = min(consensus.shape[1] - 1, int(np.floor(center + half)))
    if x1 < x0:
        return None
    strip = consensus[:, x0:x1 + 1] > 0
    ys, xs = np.nonzero(strip)
    if ys.size < 2:
        return None
    xs = xs.astype(np.float64) + x0
    ys = ys.astype(np.float64)
    y_c = height / 2.0
    design = np.column_stack([np.ones(ys.size), ys - y_c])
    solution = svd_least_squares(design, xs)
    if solution is None:
        return None
    x_c, tan_theta = solution
    return {"x_c": float(x_c), "tan_theta": float(tan_theta), "y_c": float(y_c)}


def svd_least_squares(design: np.ndarray, target: np.ndarray) -> tuple[float, float] | None:
    _u, singular, vt = np.linalg.svd(design, full_matrices=False)
    if singular.size < 2 or singular[-1] <= np.finfo(float).eps * singular[0] * max(design.shape):
        return None
    # economy SVD solution of design @ beta = target
    beta = vt.T @ ((_u.T @ target) / singular)
    return float(beta[0]), float(beta[1])
