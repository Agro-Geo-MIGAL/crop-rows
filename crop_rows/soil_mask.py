"""Exposed-soil mask from GRVI features and K-means."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from crop_rows.config import ImageParams


class StageError(RuntimeError):
    """A pipeline stage could not produce the quantity defined in the methods."""


def green_red_vegetation_index(rgb: np.ndarray, delta: float) -> np.ndarray:
    """GRVI = (G - R) / (G + R + delta)."""
    red = rgb[:, :, 0].astype(np.float64)
    green = rgb[:, :, 1].astype(np.float64)
    return (green - red) / (green + red + delta)


def soil_mask(rgb: np.ndarray, params: ImageParams) -> tuple[np.ndarray, dict]:
    """Binary exposed-soil mask. Soil is the cluster with the lower mean GRVI."""
    grvi = green_red_vegetation_index(rgb, params.delta)
    sigma = params.sigma_factor * params.lambda0
    smoothed = ndimage.gaussian_filter(grvi, sigma=sigma, mode="nearest")
    features = np.column_stack([grvi.ravel(), smoothed.ravel()])
    labels, centers = kmeans(features, params.k)
    # Mean of the original GRVI, which is the first feature.
    soil_label = int(np.argmin(centers[:, 0]))
    mask = (labels == soil_label).reshape(grvi.shape).astype(np.float64)
    info = {
        "sigma": sigma,
        "cluster_mean_grvi": [float(v) for v in centers[:, 0]],
        "soil_label": soil_label,
        "soil_fraction": float(mask.mean()),
    }
    return mask, info


def kmeans(features: np.ndarray, k: int, max_iter: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Lloyd K-means. Centers start on quantiles of the GRVI feature."""
    if features.ndim != 2 or features.shape[1] != 2:
        raise StageError("K-means expects a two-dimensional feature vector per pixel.")
    n = features.shape[0]
    if k > n:
        raise StageError("K is larger than the number of pixels.")
    centers = _initial_centers(features, k)
    labels = np.full(n, -1, dtype=np.int32)
    for _ in range(max_iter):
        distances = _squared_distances(features, centers)
        new_labels = np.argmin(distances, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            labels = new_labels
            break
        labels = new_labels
        for label in range(k):
            selected = features[labels == label]
            if len(selected) == 0:
                farthest = int(np.argmax(distances.min(axis=1)))
                centers[label] = features[farthest]
            else:
                centers[label] = selected.mean(axis=0)
    return labels, centers


def _initial_centers(features: np.ndarray, k: int) -> np.ndarray:
    grvi = features[:, 0]
    quantiles = np.linspace(0.0, 100.0, k)
    targets = np.percentile(grvi, quantiles)
    taken: set[int] = set()
    centers = []
    for target in targets:
        order = np.argsort(np.abs(grvi - target))
        for index in order:
            index = int(index)
            if index not in taken:
                taken.add(index)
                centers.append(features[index])
                break
    return np.vstack(centers)


def _squared_distances(features: np.ndarray, centers: np.ndarray) -> np.ndarray:
    feature_norm = np.sum(features * features, axis=1, keepdims=True)
    center_norm = np.sum(centers * centers, axis=1)
    return feature_norm + center_norm - 2.0 * (features @ centers.T)
