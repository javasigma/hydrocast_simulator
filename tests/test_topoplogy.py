import numpy as np
from src.hydrocast.physics_engine.d8_flow import calculate_d8
from src.hydrocast.ai_engine.topology import detect_basins


def test_basin_labels_and_saddles():
    dem = np.random.default_rng(0).random((64, 64)) * 100.0
    d8 = calculate_d8(dem)
    t = detect_basins(d8, n_basins=4)
    assert t.basin_labels.shape == dem.shape
    assert t.n_basins == 4
    assert 0.0 <= t.saddle_mask.mean() <= 1.0
    assert set(np.unique(t.basin_labels)).issubset(set(range(0, 5)))