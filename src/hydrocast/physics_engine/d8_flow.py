"""D8 flow direction and pit detection."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

# D8 direction codes (clockwise from North: N, NE, E, SE, S, SW, W, NW)
D8_OFFSETS = [
    (-1, 0), (-1, 1), (0, 1), (1, 1),
    (1, 0), (1, -1), (0, -1), (-1, -1)
]
PIT = 9  # Standard D8 code for a local minimum (pit)

@dataclass(frozen=True)
class D8Result:
    direction: NDArray[np.int32]
    pit_mask: NDArray[np.bool_]
    slope: NDArray[np.float64]
    resolution_m: float
    shape: tuple[int, int]

def calculate_d8(elevation_m: NDArray[np.float64], resolution_m: float = 30.0) -> D8Result:
    if elevation_m.ndim != 2:
        raise ValueError("elevation_m must be 2-D")
    
    h, w = elevation_m.shape
    direction = np.full((h, w), PIT, dtype=np.int32)
    pit_mask = np.ones((h, w), dtype=bool)
    
    gy, gx = np.gradient(elevation_m, resolution_m)
    slope = np.hypot(gx, gy)
    
    # Calculate D8 direction for interior cells
    for i in range(1, h - 1):
        for j in range(1, w - 1):
            center = elevation_m[i, j]
            max_drop = 0.0
            max_dir = PIT
            
            for k, (dy, dx) in enumerate(D8_OFFSETS):
                ni, nj = i + dy, j + dx
                drop = center - elevation_m[ni, nj]
                if drop > max_drop:
                    max_drop = drop
                    max_dir = k
            
            direction[i, j] = max_dir
            if max_dir != PIT:
                pit_mask[i, j] = False

    # --- BORDER DRAIN FIX ---
    # Make outer borders point off the map (negative index in receiver map)
    # This prevents the edge of the screen from acting like a giant wall.
    direction[0, :] = 0    # Top edge flows North (off map)
    direction[-1, :] = 4   # Bottom edge flows South (off map)
    direction[:, 0] = 6    # Left edge flows West (off map)
    direction[:, -1] = 2   # Right edge flows East (off map)
    pit_mask[0, :] = pit_mask[-1, :] = False
    pit_mask[:, 0] = pit_mask[:, -1] = False
                
    return D8Result(
        direction=direction,
        pit_mask=pit_mask,
        slope=slope,
        resolution_m=resolution_m,
        shape=(h, w)
    )

def calculate_d8_flow_direction(dem: NDArray[np.float64]) -> NDArray[np.int32]:
    return calculate_d8(dem, resolution_m=30.0).direction

def get_next_cell(i: int, j: int, direction: int) -> tuple[int, int]:
    dy, dx = D8_OFFSETS[direction]
    return i + dy, j + dx