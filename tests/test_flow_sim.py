import numpy as np
from src.hydrocast.terrain.map_generator import generate_terrain
from src.hydrocast.physics_engine.d8_flow import calculate_d8
from src.hydrocast.physics_engine.manning_friction import build_surface
from src.hydrocast.physics_engine.cellular_automata import simulate


def test_higher_rainfall_yields_higher_peak():
    g = generate_terrain(96, 96, seed=2)
    d8 = calculate_d8(g.elevation, g.resolution_m)
    cls = np.ones(g.shape, dtype=np.int32)     # all forest for stable comparison

    low  = simulate(d8, build_surface(cls),
                    rainfall_mm_per_hr=10.0, num_steps=30, dt_seconds=300.0)
    high = simulate(d8, build_surface(cls),
                    rainfall_mm_per_hr=100.0, num_steps=30, dt_seconds=300.0)

    assert high.peak_depth_mm > low.peak_depth_mm
    assert high.runoff_total_mm > low.runoff_total_mm