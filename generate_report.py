# generate_report.py
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.hydrocast.terrain.map_generator import generate_terrain
from src.hydrocast.ai_engine.features_extractor import extract_features
from src.hydrocast.ai_engine.map_classifier import generate_ground_truth, train_and_predict
from src.hydrocast.physics_engine.d8_flow import calculate_d8
from src.hydrocast.physics_engine.manning_friction import build_surface
from src.hydrocast.physics_engine.cellular_automata import simulate
from src.hydrocast.ui.charts import RainfallComparison, compare_rainfall, plot_hydrographs, plot_summary

print("Generating report assets...")
os.makedirs("outputs", exist_ok=True)

# 1. Build pipeline
grid = generate_terrain(192, 192, seed=42)
feats = extract_features(grid.elevation, grid.resolution_m)
gt = generate_ground_truth(feats, seed=42)
cls = train_and_predict(feats, gt, seed=42).raster
d8 = calculate_d8(grid.elevation, grid.resolution_m)

# 2. Run simulations
rates = (10.0, 40.0, 100.0)
results = []
for rate in rates:
    surface = build_surface(cls)
    res = simulate(d8, surface, rainfall_mm_per_hr=rate, num_steps=60, dt_seconds=300.0)
    results.append(res)

cmp = RainfallComparison(rates, tuple(results))

# 3. Save figures
compare_rainfall(grid.elevation, cls, cmp, save_path="outputs/compare_rainfall.png")
plot_hydrographs(cmp, save_path="outputs/hydrographs.png")
plot_summary(cmp, save_path="outputs/summary_panel.png")

print("✅ Report assets saved to 'outputs/' folder!")