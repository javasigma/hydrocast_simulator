"""Quantitative metrics for the report: flood extent, mass balance, ML scores."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class FloodMetrics:
    peak_depth_mm: float
    flood_extent_frac: float          # fraction of cells > threshold
    total_runoff_mm: float
    total_infiltrated_mm: float
    mass_balance_error_pct: float     # |in - out| / in, should be < 5%

    def as_dict(self) -> dict[str, float]:
        return self.__dict__.copy()


def flood_extent(depth_mm: NDArray[np.float64],
                 threshold_mm: float = 1.0) -> float:
    """Fraction of the grid with water above threshold."""
    if depth_mm.size == 0:
        return 0.0
    return float((depth_mm > threshold_mm).mean())


def mass_balance(rainfall_total_mm: float,
                 runoff_total_mm: float,
                 infiltrated_total_mm: float) -> float:
    """100 * |rain - (runoff + infil)| / rain. Should be small."""
    if rainfall_total_mm <= 0:
        return 0.0
    return 100.0 * abs(rainfall_total_mm - runoff_total_mm - infiltrated_total_mm) \
        / rainfall_total_mm


def summarise_simulation(*, peak_depth_mm: float,
                         depth_mm: NDArray[np.float64],
                         runoff_total_mm: float,
                         infiltrated_total_mm: float,
                         rainfall_total_mm: float,
                         flood_threshold_mm: float = 1.0) -> FloodMetrics:
    return FloodMetrics(
        peak_depth_mm=float(peak_depth_mm),
        flood_extent_frac=flood_extent(depth_mm, flood_threshold_mm),
        total_runoff_mm=float(runoff_total_mm),
        total_infiltrated_mm=float(infiltrated_total_mm),
        mass_balance_error_pct=mass_balance(
            rainfall_total_mm, runoff_total_mm, infiltrated_total_mm,
        ),
    )