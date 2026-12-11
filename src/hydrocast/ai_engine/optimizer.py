"""Optional tiny random-search tuner for terrain beta / elevation range."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from ..terrain.map_generator import generate_terrain

log = logging.getLogger(__name__)

@dataclass(frozen=True)
class TuneResult:
    beta: float
    elevation_range_m: float
    mean_slope_deg: float
    score: float


def random_search(target_slope_deg: float = 10.0, *, n_trials: int = 12, seed: int = 0, size: int = 128) -> TuneResult:
    rng = np.random.default_rng(seed)
    best: TuneResult | None = None
    
    log.info(f"[search] Starting random search: {n_trials} trials, target={target_slope_deg}°")
    
    for i in range(n_trials):
        beta = float(rng.uniform(2.2, 3.0))
        rng_m = float(rng.uniform(300.0, 1200.0))
        grid = generate_terrain(size, size, beta=beta, elevation_range_m=rng_m, seed=seed)
        slope = float(np.degrees(np.arctan(grid.slope_deg.mean())))
        score = -abs(slope - target_slope_deg)
        
        cand = TuneResult(beta=beta, elevation_range_m=rng_m, mean_slope_deg=slope, score=score)
        
        msg = f"[trial {i+1}/{n_trials}] beta={beta:.2f} range={rng_m:.0f}m -> slope={slope:.2f}° (score={score:.2f})"
        
        if best is None or cand.score > best.score:
            best = cand
            log.info(msg + "  << NEW BEST")
        else:
            log.info(msg)
            
    assert best is not None
    log.info(f"[search] Best params: beta={best.beta:.2f}, range={best.elevation_range_m:.0f}m (slope={best.mean_slope_deg:.2f}°)")
    return best