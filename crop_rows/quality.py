"""Unsupervised score against the rotated soil mask, and the annotation score."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from crop_rows.alignment import map_points


def assess(mask, lines, lambda_bar, tau, angle_rad, annotations) -> dict:
    """S_M from the soil mask, and S_tag when annotated lines are supplied."""
    found = run_centers(mask, lines, lambda_bar)
    if found is None:
        return _empty(tau, "no valid row pattern")
    xs, ys, residuals, per_line = found
    if not residuals:
        return _empty(tau, "the score has no residuals")
    s_m = float(np.sqrt(np.mean(np.square(residuals))) / lambda_bar)
    accepted = int(np.isfinite(s_m) and s_m < tau)
    result = {
        "S_M": s_m,
        "S_tag": None,
        "tau": float(tau),
        "accepted": accepted,
        "n_lines_scored": len(per_line),
        "n_residuals": len(residuals),
        "per_line": per_line,
        "error": None,
        "_run_xy": (xs, ys),
    }
    if annotations:
        result["S_tag"] = annotation_score(annotations, lines, lambda_bar, angle_rad, mask.shape)
    return result


def run_centers(mask, lines, lambda_bar):
    """Centers r_i(y) of the positive runs that enter S_M, in the rotated frame.

    The two outermost lines are omitted, matching the score. Each returned x is
    the center of the run nearest to the line and within half a period.
    """
    if not np.isfinite(lambda_bar) or lambda_bar <= 0 or len(lines) < 3:
        return None
    scored = lines[1:-1]
    half = lambda_bar / 2.0
    xs = []
    ys = []
    residuals = []
    per_line = []
    for line in scored:
        count = 0
        for y in range(mask.shape[0]):
            x_hat = line["x_c"] + line["tan_theta"] * (y - line["y_c"])
            center = nearest_positive_run_center(mask[y], x_hat, half)
            if center is None:
                continue
            residuals.append(center - x_hat)
            xs.append(center)
            ys.append(float(y))
            count += 1
        per_line.append({"index": line["index"], "n_rows": count})
    return (
        np.asarray(xs, dtype=np.float64),
        np.asarray(ys, dtype=np.float64),
        residuals,
        per_line,
    )


def nearest_positive_run_center(row: np.ndarray, x_hat: float, half_width: float) -> float | None:
    """Center of the positive run nearest to the line, inside half a period."""
    width = len(row)
    x0 = max(0, int(np.ceil(x_hat - half_width)))
    x1 = min(width - 1, int(np.floor(x_hat + half_width)))
    if x1 < x0:
        return None
    positive = row[x0:x1 + 1] > 0
    if not np.any(positive):
        return None
    padded = np.concatenate(([False], positive, [False]))
    changes = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1) - 1
    centers = x0 + (starts + ends) / 2.0
    return float(centers[np.argmin(np.abs(centers - x_hat))])


def annotation_score(path, lines, lambda_bar, angle_rad, shape) -> float | None:
    """Root-mean-square lateral distance of annotated lines, in units of the period."""
    annotated = read_annotated_lines(path)
    if not annotated:
        return None
    height = shape[0]
    y_c = height / 2.0
    residuals = []
    half = lambda_bar / 2.0
    y = np.arange(height, dtype=np.float64)
    for x1, y1, x2, y2 in annotated:
        mapped = map_annotation((x1, y1, x2, y2), angle_rad, shape)
        if mapped is None:
            continue
        mx1, my1, mx2, my2 = mapped
        if abs(my2 - my1) < 1e-9:
            continue
        x_gt = mx1 + (y - my1) * (mx2 - mx1) / (my2 - my1)
        x_mid = float(mx1 + (y_c - my1) * (mx2 - mx1) / (my2 - my1))
        matched = match_line(lines, x_mid, y_c, half)
        if matched is None:
            continue
        x_hat = matched["x_c"] + matched["tan_theta"] * (y - matched["y_c"])
        residuals.extend((x_gt - x_hat).tolist())
    if not residuals:
        return None
    return float(np.sqrt(np.mean(np.square(residuals))) / lambda_bar)


def match_line(lines, x_mid, y_c, half):
    best = None
    best_distance = np.inf
    for line in lines:
        x_hat = line["x_c"] + line["tan_theta"] * (y_c - line["y_c"])
        distance = abs(x_mid - x_hat)
        if distance < best_distance:
            best_distance = distance
            best = line
    if best is None or best_distance > half:
        return None
    return best


def map_annotation(segment, angle_rad, shape):
    x1, y1, x2, y2 = segment
    mx, my = map_points([x1, x2], [y1, y2], angle_rad, shape, forward=True)
    return float(mx[0]), float(my[0]), float(mx[1]), float(my[1])


def read_annotated_lines(path) -> list[tuple[float, float, float, float]]:
    lines = []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for row in csv.reader(handle):
            if len(row) < 4:
                continue
            try:
                lines.append(tuple(float(value) for value in row[:4]))
            except ValueError:
                continue
    return lines


def _empty(tau, reason) -> dict:
    return {
        "S_M": None,
        "S_tag": None,
        "tau": float(tau),
        "accepted": 0,
        "n_lines_scored": 0,
        "n_residuals": 0,
        "per_line": [],
        "error": reason,
    }


def accepted_rate(flags) -> float:
    if not flags:
        return 0.0
    return float(np.mean(np.asarray(flags, dtype=np.float64)))
