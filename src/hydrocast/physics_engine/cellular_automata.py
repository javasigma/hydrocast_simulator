"""Step-based cellular water-flow simulator."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from .d8_flow import D8Result, D8_OFFSETS, PIT
from .manning_friction import SurfaceProperties, effective_runoff

@dataclass
class SimulationResult:
    water_depth_mm: NDArray[np.float64]
    history_mm: list[NDArray[np.float64]] = field(default_factory=list)
    runoff_total_mm: float = 0.0
    infiltrated_total_mm: float = 0.0
    peak_depth_mm: float = 0.0
    steps_run: int = 0

def simulate(
    d8: D8Result,
    surface: SurfaceProperties,
    *,
    rainfall_mm_per_hr: float,
    num_steps: int = 100,
    dt_seconds: float = 300.0,
    save_every: int | None = None,
    drain_borders: bool = True,
) -> SimulationResult:
    if num_steps <= 0:
        raise ValueError("num_steps must be > 0")
    if dt_seconds <= 0:
        raise ValueError("dt_seconds must be > 0")

    h, w = d8.shape
    depth_mm = np.zeros((h, w), dtype=np.float64)
    history: list[NDArray[np.float64]] = [depth_mm.copy()]
    runoff_acc = 0.0
    infiltrated_acc = 0.0
    peak = 0.0

    if save_every is None:
        save_every = max(1, num_steps // 200)

    receiver_flat = _build_receiver_flat(d8, drain_borders)

    for step in range(num_steps):
        runoff_mm, infiltrated_mm = effective_runoff(surface, rainfall_mm_per_hr, dt_seconds)
        depth_mm += runoff_mm
        runoff_acc += float(runoff_mm.mean())
        infiltrated_acc += float(infiltrated_mm.mean())

        flat_depth = depth_mm.ravel()
        new_flat = np.zeros_like(flat_depth)

        slope = d8.slope.ravel()
        n = surface.manning_n.ravel()
        
        # --- FLOW SPEED FIX ---
        # v = (1/n) * S^(1/2). We keep it realistic, no artificial *100 multiplier.
        # This allows water to travel down valleys over several frames.
        v_mps = (1.0 / np.maximum(n, 1e-3)) * np.sqrt(np.maximum(slope, 1e-6))
        distance_m = d8.resolution_m * np.where(
            np.isin(d8.direction.ravel(), (1, 3, 5, 7)), np.sqrt(2.0), 1.0,
        )
        
        travel_frac = np.clip(v_mps * dt_seconds / distance_m, 0.0, 1.0)
        move = flat_depth * travel_frac

        valid = receiver_flat >= 0
        np.add.at(new_flat, receiver_flat[valid], move[valid])
        
        keep = flat_depth - move
        keep[valid & (d8.pit_mask.ravel())] = flat_depth[valid & (d8.pit_mask.ravel())]
        new_flat += np.where(valid, keep, flat_depth)

        depth_mm = new_flat.reshape(h, w)
        peak = max(peak, float(depth_mm.max()))

        if step % save_every == 0 or step == num_steps - 1:
            history.append(depth_mm.copy())

    return SimulationResult(
        water_depth_mm=depth_mm,
        history_mm=history,
        runoff_total_mm=runoff_acc,
        infiltrated_total_mm=infiltrated_acc,
        peak_depth_mm=peak,
        steps_run=num_steps,
    )

def _build_receiver_flat(d8: D8Result, drain_borders: bool) -> NDArray[np.int64]:
    h, w = d8.shape
    n = h * w
    receiver = np.full(n, -1, dtype=np.int64)

    for code, (dy, dx) in enumerate(D8_OFFSETS):
        mask = d8.direction == code
        if not mask.any():
            continue
        idx = np.nonzero(mask)[0]
        i, j = idx // w, idx % w
        ni, nj = i + dy, j + dx
        inside = (ni >= 0) & (ni < h) & (nj >= 0) & (nj < w)
        
        if drain_borders:
            # Water leaving the map goes to index -1 (lost)
            receiver[idx[inside]] = ni[inside] * w + nj[inside]
            # Border cells with direction pointing OUT get receiver = -1
            border_out = ~inside
            receiver[idx[border_out]] = -1
        else:
            receiver[idx[inside]] = ni[inside] * w + nj[inside]

    receiver[d8.pit_mask.ravel()] = -1
    return receiver

def simulate_water_flow(dem, classified_map, flow_direction, friction_map,
                        runoff_map, rainfall_mm, num_steps=100):
    from .d8_flow import calculate_d8
    from .manning_friction import build_surface

    d8 = calculate_d8(dem, resolution_m=30.0)
    surface = build_surface(classified_map.astype(np.int32))
    res = simulate(
        d8, surface,
        rainfall_mm_per_hr=rainfall_mm,
        num_steps=num_steps,
    )
    return res.water_depth_mm, res.history_mm