"""Spatial feature extraction for land-cover classification.

Features are physically scaled (slope in m/m) so downstream rules and ML
agree on units. Curvature separates ridges from valleys — the single most
predictive feature for water vs. soil.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage


FEATURE_NAMES = (
    "elevation_m",
    "slope_m_per_m",
    "curvature_1_per_m",
    "aspect_sin",
    "aspect_cos",
    "detrended_roughness_m",
)


@dataclass(frozen=True)
class FeatureStack:
    """Typed container: (H*W, F) matrix + shape + names."""
    matrix: NDArray[np.float64]          # shape (H*W, F)
    shape: tuple[int, int]
    names: tuple[str, ...]

    def as_raster(self) -> NDArray[np.float64]:
        """Return (H, W, F) for visualization / per-pixel plotting."""
        return self.matrix.reshape(self.shape[0], self.shape[1], -1)

    @property
    def num_features(self) -> int:
        return len(self.names)


def extract_features(elevation_m: NDArray[np.float64],
                     resolution_m: float = 30.0) -> FeatureStack:
    """Compute 6 physically-scaled terrain features."""
    if elevation_m.ndim != 2:
        raise ValueError("elevation_m must be 2-D")
    if resolution_m <= 0:
        raise ValueError("resolution_m must be > 0")

    dem = elevation_m.astype(np.float64, copy=False)

    # --- slope & aspect via central differences (m/m) --------------------
    gy, gx = np.gradient(dem, resolution_m)   # gradient with physical spacing
    slope = np.hypot(gx, gy)
    aspect = np.arctan2(gy, gx)               # radians, north-up convention
    aspect_sin = np.sin(aspect)
    aspect_cos = np.cos(aspect)

    # --- curvature: Laplacian with physical spacing (1/m) ----------------
    # Positive = valley (concave up), negative = ridge.
    d2y = np.gradient(gy, resolution_m, axis=0)
    d2x = np.gradient(gx, resolution_m, axis=1)
    curvature = d2x + d2y

    # --- detrended roughness: std of (dem - local plane) ----------------
    # Subtract a local mean BEFORE std so slope isn't double-counted.
    win = max(3, int(round(5)))               # 5-cell window
    local_mean = ndimage.uniform_filter(dem, size=win, mode="nearest")
    residual = dem - local_mean
    local_mean_sq = ndimage.uniform_filter(residual * residual,
                                           size=win, mode="nearest")
    roughness = np.sqrt(np.maximum(local_mean_sq - residual.mean() ** 2, 0.0))

    stack = np.stack([dem, slope, curvature,
                      aspect_sin, aspect_cos, roughness], axis=-1)
    h, w, f = stack.shape
    return FeatureStack(
        matrix=stack.reshape(h * w, f).astype(np.float64, copy=False),
        shape=(h, w),
        names=FEATURE_NAMES,
    )