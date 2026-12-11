"""Hydrocast CLI — terrain + classification + rainfall-driven flood sim."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.hydrocast.core.log import setup_logging
setup_logging()
from src.hydrocast.terrain.map_generator import generate_terrain
from src.hydrocast.ai_engine.features_extractor import extract_features
from src.hydrocast.ai_engine.map_classifier import generate_ground_truth, train_and_predict
from src.hydrocast.physics_engine.d8_flow import calculate_d8
from src.hydrocast.physics_engine.manning_friction import build_surface
from src.hydrocast.physics_engine.cellular_automata import simulate
from src.hydrocast.ui.charts import (
    RainfallComparison, animate_flow,
    compare_rainfall, plot_hydrographs, plot_summary,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Hydrocast Flood Simulation")
    p.add_argument("--size", type=int, default=192)
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--rainfall-mm", type=float, nargs="+", default=None)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--dt-seconds", type=float, default=300.0)
    p.add_argument("--outdir", type=str, default="outputs")
    p.add_argument("--no-anim", action="store_true")
    p.add_argument("--text", type=str, default=None)
    p.add_argument("--gui", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    # --- GUI mode (must come first) ------------------------------------
    if args.gui:
        from src.hydrocast.ui.gui_app import run as run_gui
        print("Launching Interactive GUI...")
        run_gui(size=args.size, seed=args.seed)
        return 0

    # --- text mode overrides rainfall --------------------------------
    if args.text:
        from src.hydrocast.core.text_parser import parse
        parsed = parse(args.text)
        args.rainfall_mm = [r.intensity_mm_hr for r in parsed.scenario.rainfall]
        args.steps = parsed.scenario.physics.num_steps
        args.dt_seconds = parsed.scenario.physics.dt_seconds
        print(f"[parse] region={parsed.target_region} | "
              f"rates={args.rainfall_mm} | "
              f"terrain={parsed.matched_terrain_words}")

    # --- fallback default when no rainfall given ---------------------
    if args.rainfall_mm is None:
        args.rainfall_mm = [10.0, 40.0, 100.0]

    # --- pipeline ----------------------------------------------------
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] terrain {args.size}x{args.size} seed={args.seed}")
    grid = generate_terrain(args.size, args.size, seed=args.seed)

    print("[2/4] features + classification")
    feats = extract_features(grid.elevation, grid.resolution_m)
    gt = generate_ground_truth(feats, seed=args.seed)
    cls = train_and_predict(feats, gt, seed=args.seed).raster

    print("[3/4] D8 routing")
    d8 = calculate_d8(grid.elevation, grid.resolution_m)

    print(f"[4/4] simulating {len(args.rainfall_mm)} rainfall rate(s)")
    results = []
    for rate in args.rainfall_mm:
        surface = build_surface(cls)
        res = simulate(
            d8, surface,
            rainfall_mm_per_hr=rate,
            num_steps=args.steps,
            dt_seconds=args.dt_seconds,
        )
        print(f"     {rate:>6.1f} mm/hr  peak={res.peak_depth_mm:6.2f} mm  "
              f"runoff={res.runoff_total_mm:7.2f} mm  "
              f"infil={res.infiltrated_total_mm:7.2f} mm")
        results.append(res)

    cmp = RainfallComparison(tuple(args.rainfall_mm), tuple(results))
    compare_rainfall(grid.elevation, cls, cmp, save_path=str(out / "compare.png"))
    plot_hydrographs(cmp, save_path=str(out / "hydrographs.png"))
    plot_summary(cmp, save_path=str(out / "summary.png"))

    if not args.no_anim:
        animate_flow(grid.elevation, cls, results[-1],
                     save_path=str(out / f"flow_{int(args.rainfall_mm[-1])}mm.gif"))

    print(f"\nDONE — outputs in {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())