"""Load terrain rasters from .npy / PNG into TerrainGrid.

No datasets shipped — used only when the user provides their own file.
PNG grayscale is mapped to [0, elevation_range_m].
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .map_generator import TerrainGrid


def load_elevation(path: str | Path,
                   *, resolution_m: float = 30.0,
                   elevation_range_m: float | None = None) -> TerrainGrid:
    """Load from .npy or .png. PNGs are normalized to elevation_range_m."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)

    if p.suffix.lower() == ".npy":
        arr = np.load(p).astype(np.float64)
        if elevation_range_m is not None:
            arr = arr - arr.min()
            span = arr.max() - arr.min()
            if span > 0:
                arr = arr / span * elevation_range_m
        return TerrainGrid(arr, resolution_m=resolution_m,
                           seed=-1, method="loaded", beta=0.0)

    if p.suffix.lower() in (".png", ".jpg", ".tif", ".tiff"):
        from PIL import Image
        img = Image.open(p).convert("L")
        arr = np.asarray(img, dtype=np.float64)
        span = arr.max() - arr.min()
        if span > 0 and elevation_range_m is not None:
            arr = (arr - arr.min()) / span * elevation_range_m
        return TerrainGrid(arr, resolution_m=resolution_m,
                           seed=-1, method="loaded", beta=0.0)

    raise ValueError(f"unsupported extension: {p.suffix}")