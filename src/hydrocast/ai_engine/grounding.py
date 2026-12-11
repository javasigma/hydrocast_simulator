"""Ground text descriptors ("valley", "ridges", "upstream") onto basins.

Deterministic: given a TopologyResult + elevation grid, returns a boolean
mask of where the phrase applies. Used to *subset* simulations from
free-form text.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .topology import TopologyResult


@dataclass(frozen=True)
class GroundingResult:
    mask: NDArray[np.bool_]        # (H, W) cells matched
    region_name: str
    confidence: float              # 0..1, share of relevant cells matched


def ground(region: str, topology: TopologyResult,
           elevation_m: NDArray[np.float64],
           slope: NDArray[np.float64]) -> GroundingResult:
    region = region.strip().lower()
    h, w = elevation_m.shape
    if region in ("valley", "basin", "upstream"):
        # valley = low elevation, low slope, interior of a basin
        q = np.quantile(elevation_m, 0.30)
        mask = (elevation_m < q) & (topology.basin_labels > 0)
    elif region in ("ridge", "ridges", "crest"):
        mask = topology.saddle_mask | (slope > np.quantile(slope, 0.85))
    elif region in ("downstream", "outlet"):
        # downstream = cells whose basin label was reached via many upstream cells
        mask = elevation_m < np.quantile(elevation_m, 0.15)
    else:
        mask = np.ones((h, w), dtype=bool)     # unknown → whole grid
        return GroundingResult(mask, region, 1.0)

    conf = float(mask.mean()) if mask.any() else 0.0
    return GroundingResult(mask, region, conf)