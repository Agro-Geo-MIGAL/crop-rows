"""Global alignment of the soil mask so that crop rows are approximately vertical."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from crop_rows.config import ImageParams
from crop_rows.soil_mask import StageError


def align_mask(mask: np.ndarray, params: ImageParams, on_step=None) -> tuple[np.ndarray, dict]:
    """FFT orientation, then the variance-of-column-profile refinement."""
    height = mask.shape[0]
    theta_fft = fft_orientation(
        mask,
        params.lambda0,
        params.period_low,
        params.period_high,
        params.fft_iters,
        on_step=on_step,
    )
    theta, variance = refine_angle(mask, theta_fft, params.lambda0, height, on_step=on_step)
    rotated = rotate_omit(mask, theta)
    profile = column_profile(rotated)
    info = {
        "theta_fft_rad": theta_fft,
        "theta_rad": theta,
        "variance": variance,
        "height": int(height),
        "width": int(mask.shape[1]),
        "n_angle_candidates": max(int(round(params.lambda0)), 1),
        "search_half_width_rad": float(params.lambda0) / float(height),
    }
    return rotated, {**info, "profile": profile}


def fft_orientation(mask, lambda0, period_low, period_high, n_iter, on_step=None) -> float:
    """Five rotate-estimate-update iterations on the magnitude spectrum."""
    theta = 0.0
    for index in range(n_iter):
        rotated = rotate_omit(mask, theta)
        theta = theta + spectral_delta(rotated, lambda0, period_low, period_high)
        if on_step is not None:
            on_step(index + 1, n_iter, "fft")
    return float(theta)


def spectral_delta(mask: np.ndarray, lambda0: float, period_low: float, period_high: float) -> float:
    """Rotation that brings the strongest in-band spectral peak onto the horizontal frequency axis.

    The row direction is perpendicular to that peak, so this rotation makes the rows vertical.
    Pixels outside the rotated support are replaced by the mean of the valid pixels and
    therefore do not form an extra edge in the spectrum.
    """
    valid = np.isfinite(mask)
    if not np.any(valid):
        return 0.0
    fill = float(np.mean(mask[valid]))
    values = np.where(valid, mask, fill)
    height, width = values.shape
    magnitude = np.abs(np.fft.fftshift(np.fft.fft2(values)))
    fy = (np.arange(height) - height // 2) / height
    fx = (np.arange(width) - width // 2) / width
    frequency_y, frequency_x = np.meshgrid(fy, fx, indexing="ij")
    radius = np.hypot(frequency_x, frequency_y)
    period = np.full(radius.shape, np.inf)
    np.divide(1.0, radius, out=period, where=radius > 0)
    band = (period >= period_low * lambda0) & (period <= period_high * lambda0)
    if not np.any(band):
        return 0.0
    band_magnitude = np.where(band, magnitude, 0.0)
    peak = int(np.argmax(band_magnitude))
    row, col = np.unravel_index(peak, magnitude.shape)
    ky = (row - height // 2) / height
    kx = (col - width // 2) / width
    # This rotation moves the peak angle by the opposite amount, so the folded
    # peak angle itself puts the peak on the horizontal frequency axis.
    # Folding by half a turn treats a peak and its conjugate as one orientation.
    phi = float(np.arctan2(ky, kx))
    return float((phi + np.pi / 2) % np.pi - np.pi / 2)


def refine_angle(mask: np.ndarray, theta0: float, lambda0: float, image_height: int, on_step=None) -> tuple[float, float]:
    """Maximize the variance of the column profile on the paper's angle grid."""
    n_candidates = max(int(round(lambda0)), 1)
    half_width = float(lambda0) / float(image_height)
    candidates = np.linspace(theta0 - half_width, theta0 + half_width, n_candidates)
    best_theta = float(theta0)
    best_variance = -np.inf
    for index, theta in enumerate(candidates, start=1):
        profile = column_profile(rotate_omit(mask, float(theta)))
        variance = profile_variance(profile)
        if variance > best_variance:
            best_variance = variance
            best_theta = float(theta)
        if on_step is not None:
            on_step(index, n_candidates, "angles")
    if not np.isfinite(best_variance):
        raise StageError("The column profile has no finite pixels.")
    return best_theta, float(best_variance)


def column_profile(mask: np.ndarray) -> np.ndarray:
    """Mean of finite pixels in each column. Columns with none are NaN."""
    valid = np.isfinite(mask)
    count = valid.sum(axis=0)
    total = np.where(valid, mask, 0.0).sum(axis=0)
    profile = np.full(mask.shape[1], np.nan, dtype=np.float64)
    ok = count > 0
    profile[ok] = total[ok] / count[ok]
    return profile


def profile_variance(profile: np.ndarray) -> float:
    values = profile[np.isfinite(profile)]
    if values.size < 2:
        return -np.inf
    return float(np.var(values))


def rotate_omit(image: np.ndarray, angle_rad: float) -> np.ndarray:
    """Bilinear rotation about the center. Pixels outside the support are NaN.

    The rotated values are divided by the rotated support, so the empty
    surround does not darken valid pixels. The result is not re-binarized.
    """
    values = np.where(np.isfinite(image), image, 0.0)
    support = np.isfinite(image).astype(np.float64)
    angle_deg = float(np.degrees(angle_rad))
    rotated_values = ndimage.rotate(
        values, angle_deg, reshape=False, order=1, cval=0.0, prefilter=False
    )
    rotated_support = ndimage.rotate(
        support, angle_deg, reshape=False, order=1, cval=0.0, prefilter=False
    )
    out = np.full(rotated_values.shape, np.nan, dtype=np.float64)
    ok = rotated_support > 1e-3
    out[ok] = rotated_values[ok] / rotated_support[ok]
    return out


def map_points(xs, ys, angle_rad: float, shape: tuple[int, int], forward: bool):
    """Map points by the same centered rotation as ``rotate_omit``.

    ``forward=True`` maps original-image coordinates into the rotated image.
    """
    height, width = shape
    center_y = (height - 1) / 2.0
    center_x = (width - 1) / 2.0
    cosine = np.cos(angle_rad)
    sine = np.sin(angle_rad)
    dy = np.asarray(ys, dtype=np.float64) - center_y
    dx = np.asarray(xs, dtype=np.float64) - center_x
    if forward:
        y_out = center_y + cosine * dy - sine * dx
        x_out = center_x + sine * dy + cosine * dx
    else:
        y_out = center_y + cosine * dy + sine * dx
        x_out = center_x - sine * dy + cosine * dx
    return x_out, y_out
