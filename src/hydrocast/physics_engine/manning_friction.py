"""Surface friction & infiltration properties per land-cover class.

Manning's n is used ONLY as a velocity multiplier; the actual velocity
comes from Manning's equation in cellular_flow.py using terrain slope.
Infiltration is a per-step capacity that fills a soil-moisture store;
once full, infiltration stops and runoff jumps — so the *same* rainfall
produces different hydrographs on saturated vs. dry ground.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

# class id -> (manning_n [s/m^(1/3)], max_infiltration_mm_per_hr)
# Values from Chow (1988) and Rawls et al. (1983).
CLASS_PROPERTIES: dict[int, dict[str, float]] = {
    0: {"manning_n": 0.030, "infil_mm_hr": 0.0},    # open water
    1: {"manning_n": 0.100, "infil_mm_hr": 25.0},   # forest
    2: {"manning_n": 0.035, "infil_mm_hr": 12.0},   # bare soil
    3: {"manning_n": 0.015, "infil_mm_hr": 3.0},    # urban
}
CLASS_NAMES = ("water", "forest", "bare_soil", "urban")


@dataclass(frozen=True)
class SurfaceProperties:
    manning_n: NDArray[np.float64]            # (H, W), dimless-ish s/m^(1/3)
    infiltration_capacity_mm_hr: NDArray[np.float64]  # (H, W)
    soil_moisture_mm: NDArray[np.float64]     # (H, W), mutable store (mm)

    @property
    def shape(self) -> tuple[int, int]:
        return self.manning_n.shape


def build_surface(classified: NDArray[np.int32]) -> SurfaceProperties:
    """Convert a classified land-cover raster into surface properties."""
    if classified.ndim != 2:
        raise ValueError("classified must be 2-D")

    h, w = classified.shape
    n_map = np.zeros((h, w), dtype=np.float64)
    infil = np.zeros((h, w), dtype=np.float64)

    for cls_id, props in CLASS_PROPERTIES.items():
        mask = classified == cls_id
        n_map[mask] = props["manning_n"]
        infil[mask] = props["infil_mm_hr"]

    # Default any unknown class to soil (safety)
    unknown = ~np.isin(classified, list(CLASS_PROPERTIES))
    n_map[unknown] = CLASS_PROPERTIES[2]["manning_n"]
    infil[unknown] = CLASS_PROPERTIES[2]["infil_mm_hr"]

    # Soil moisture store starts at 60% capacity (not bone dry, not saturated)
    soil_moisture = 0.6 * infil * 1.0  # hours-to-mm factor handled per step

    return SurfaceProperties(
        manning_n=n_map,
        infiltration_capacity_mm_hr=infil,
        soil_moisture_mm=soil_moisture,
    )


def effective_runoff(surface: SurfaceProperties,
                     rainfall_mm_per_hr: float,
                     dt_seconds: float) -> tuple[NDArray[np.float64],
                                                  NDArray[np.float64]]:
    """Split rainfall into (runoff_depth_mm, infiltration_depth_mm) for one step.

    Infiltration is capped by remaining soil-moisture capacity. Once soil
    saturates, runoff fraction → 1. This is the mechanism by which the
    *same* rainfall produces a different hydrograph on wet vs. dry ground.
    """
    dt_hr = dt_seconds / 3600.0
    rain_mm = rainfall_mm_per_hr * dt_hr        # depth this step
    capacity_mm = surface.infiltration_capacity_mm_hr  # per-hour capacity
    remaining_capacity = np.maximum(capacity_mm - surface.soil_moisture_mm, 0.0)
    infiltrated_mm = np.minimum(rain_mm, remaining_capacity * dt_hr)
    runoff_mm = np.maximum(rain_mm - infiltrated_mm, 0.0)

    # Mutate the store (soil_moisture is intentionally mutable across steps)
    surface.soil_moisture_mm[...] = np.minimum(
        surface.soil_moisture_mm + infiltrated_mm,
        capacity_mm,
    )
    return runoff_mm, infiltrated_mm


# --- backwards-compat shims for old run_physics.py ---
def get_friction_map(classified: NDArray[np.int32]) -> NDArray[np.float64]:
    """DEPRECATED: returns bare Manning's n raster."""
    return build_surface(classified).manning_n


def get_runoff_map(classified: NDArray[np.int32]) -> NDArray[np.float64]:
    """DEPRECATED: returns class-based runoff coefficient (dry-soil baseline)."""
    coefficients = {0: 0.0, 1: 0.2, 2: 0.4, 3: 0.9}
    out = np.zeros(classified.shape, dtype=np.float64)
    for k, v in coefficients.items():
        out[classified == k] = v
    return out