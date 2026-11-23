"""Display images for the stage folders. These figures do not change the fit."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from crop_rows.alignment import map_points


def save_mask(path: Path, mask: np.ndarray) -> None:
    image = _gray(mask)
    Image.fromarray(image).save(path)


def save_vote(path: Path, vote: np.ndarray) -> None:
    shown = np.where(np.isfinite(vote), vote, 0.0)
    Image.fromarray(_unit_to_u8(shown)).save(path)


def save_mask_overlay(path: Path, rgb: np.ndarray, mask: np.ndarray) -> None:
    base = rgb.astype(np.float64)
    soil = np.isfinite(mask) & (mask > 0)
    tint = np.zeros_like(base)
    tint[:, :] = (255, 210, 40)
    out = base.copy()
    out[soil] = 0.45 * base[soil] + 0.55 * tint[soil]
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(path)


def save_profile(path: Path, profile: np.ndarray, peaks: list[int] | None = None) -> None:
    fig, ax = plt.subplots(figsize=(8, 3))
    x = np.arange(len(profile))
    ax.plot(x, profile, color="black", linewidth=1)
    if peaks:
        ax.plot(peaks, profile[peaks], "o", color="tab:orange", markersize=3)
    ax.set_xlabel("column")
    ax.set_ylabel("column mean")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_lines_overlay(
    path: Path,
    rgb: np.ndarray,
    lines: list[dict],
    angle_rad: float | None = None,
    run_centers: tuple[np.ndarray, np.ndarray] | None = None,
) -> None:
    """Dashed lines. ``angle_rad`` maps rotated-frame lines back onto the original image.

    ``run_centers`` are the rotated-frame positions r_i(y) used by S_M. They are
    mapped with the same inverse rotation as the lines.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(rgb)
    height, width = rgb.shape[:2]
    for line in lines:
        xs, ys = line_points(line, height, width)
        if angle_rad is not None:
            xs, ys = map_points(xs, ys, angle_rad, (height, width), forward=False)
        if len(xs) < 2:
            continue
        color = "white" if line.get("reconstructed") else "yellow"
        ax.plot(xs, ys, linestyle="--", color=color, linewidth=1)
    if run_centers is not None:
        rx, ry = run_centers
        if len(rx):
            if angle_rad is not None:
                rx, ry = map_points(rx, ry, angle_rad, (height, width), forward=False)
            ax.scatter(rx, ry, s=2, c="#00e5ff", linewidths=0, zorder=3)
    ax.set_xlim(-0.5, width - 0.5)
    ax.set_ylim(height - 0.5, -0.5)
    ax.axis("off")
    fig.tight_layout(pad=0)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def line_points(line: dict, height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    y = np.arange(height, dtype=np.float64)
    x = line["x_c"] + line["tan_theta"] * (y - line["y_c"])
    inside = (x >= 0.0) & (x < width)
    return x[inside], y[inside]


def rotated_rgb(rgb: np.ndarray, angle_rad: float) -> np.ndarray:
    from crop_rows.alignment import rotate_omit

    channels = [rotate_omit(rgb[:, :, channel].astype(np.float64), angle_rad) for channel in range(3)]
    stacked = np.stack(channels, axis=-1)
    stacked = np.where(np.isfinite(stacked), stacked, 0.0)
    return np.clip(stacked, 0, 255).astype(np.uint8)


def _gray(mask: np.ndarray) -> np.ndarray:
    shown = np.where(np.isfinite(mask), mask, 0.0)
    return _unit_to_u8(np.clip(shown, 0.0, 1.0))


def _unit_to_u8(values: np.ndarray) -> np.ndarray:
    return np.clip(np.round(values * 255.0), 0, 255).astype(np.uint8)
