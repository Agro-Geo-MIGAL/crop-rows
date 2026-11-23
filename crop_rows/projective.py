"""Projective regularization of the detected row lines."""

from __future__ import annotations

import numpy as np

from crop_rows.soil_mask import StageError


def regularize_lines(lines: list[dict], height: int, width: int) -> tuple[list[dict], dict]:
    """Fit the planar row family and evaluate it on every index that crosses the image."""
    if len(lines) < 3:
        raise StageError("The projective model needs at least three detected lines.")
    params = fit_parameters(lines)
    detected = {int(line["index"]) for line in lines}
    indices = spanning_indices(params, detected, height, width)
    if len(indices) < 3:
        raise StageError("The fitted row pattern does not span the image.")
    y_c = height / 2.0
    regularized = []
    for index in indices:
        predicted = predict(index, params)
        if predicted is None:
            continue
        x_c, tan_theta = predicted
        regularized.append({
            "index": int(index),
            "x_c": float(x_c),
            "tan_theta": float(tan_theta),
            "y_c": float(y_c),
            "reconstructed": int(index) not in detected,
        })
    if len(regularized) < 3:
        raise StageError("The fitted row pattern does not span the image.")
    names = ("a0", "a1", "b0", "b1", "c0", "c1")
    return regularized, {name: float(value) for name, value in zip(names, params)}


def fit_parameters(lines: list[dict]) -> np.ndarray:
    """Null vector of the homogeneous row-family equations, up to a common scale."""
    rows = []
    for line in lines:
        index = float(line["index"])
        x_c = float(line["x_c"])
        tan_theta = float(line["tan_theta"])
        rows.append([-1.0, -index, 0.0, 0.0, x_c, index * x_c])
        rows.append([0.0, 0.0, -1.0, -index, tan_theta, index * tan_theta])
    matrix = np.asarray(rows, dtype=np.float64)
    _u, _singular, vt = np.linalg.svd(matrix, full_matrices=True)
    params = vt[-1].astype(np.float64)
    low = min(lines, key=lambda line: line["index"])
    high = max(lines, key=lambda line: line["index"])
    x_low = predict(low["index"], params)
    x_high = predict(high["index"], params)
    if x_low is None or x_high is None:
        raise StageError("The projective denominator vanishes on a detected row.")
    if x_high[0] < x_low[0]:
        params = -params
    return params


def predict(index: float, params: np.ndarray) -> tuple[float, float] | None:
    a0, a1, b0, b1, c0, c1 = params
    denominator = c1 * index + c0
    if abs(denominator) < 1e-12:
        return None
    x_c = (a1 * index + a0) / denominator
    tan_theta = (b1 * index + b0) / denominator
    if not np.isfinite(x_c) or not np.isfinite(tan_theta):
        return None
    return float(x_c), float(tan_theta)


def spanning_indices(params, detected: set[int], height: int, width: int) -> list[int]:
    def hits(index: int) -> bool:
        predicted = predict(index, params)
        if predicted is None:
            return False
        return line_hits_image(predicted[0], predicted[1], height, width)

    present = sorted(index for index in detected if hits(index))
    if not present:
        return []
    low = present[0]
    high = present[-1]
    guard = max(width, height) + 2
    while low - present[0] > -guard and hits(low - 1):
        low -= 1
    while high - present[-1] < guard and hits(high + 1):
        high += 1
    return [index for index in range(low, high + 1) if hits(index)]


def line_hits_image(x_c: float, tan_theta: float, height: int, width: int) -> bool:
    y_c = height / 2.0
    y = np.arange(height, dtype=np.float64)
    x = x_c + tan_theta * (y - y_c)
    return bool(np.any((x >= 0.0) & (x < width)))
