from src.hydrocast.terrain.map_generator import generate_terrain
from src.hydrocast.ai_engine.features_extractor import extract_features
from src.hydrocast.ai_engine.map_classifier import (
    generate_ground_truth, train_and_predict,
)


def test_pipeline_runs_and_holdout_accuracy_plausible():
    g = generate_terrain(96, 96, seed=1)
    f = extract_features(g.elevation, g.resolution_m)
    assert f.matrix.shape[1] == len(f.names)
    gt = generate_ground_truth(f, seed=1)
    res = train_and_predict(f, gt, seed=1)
    assert res.raster.shape == (96, 96)
    assert 0.5 < res.accuracy_holdout < 1.0