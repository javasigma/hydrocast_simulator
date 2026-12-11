"""Interactive tkinter GUI for Hydrocast rainfall-runoff simulation."""
from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib.colors import Normalize

from ..terrain.map_generator import generate_terrain
from ..ai_engine.features_extractor import extract_features
from ..ai_engine.map_classifier import generate_ground_truth, train_and_predict
from ..physics_engine.d8_flow import calculate_d8
from ..physics_engine.manning_friction import build_surface
from ..physics_engine.cellular_automata import simulate, SimulationResult
from .charts import LAND_COLORS, RainfallComparison, plot_hydrographs


class PipelineCache:
    def __init__(self, size: int = 160, seed: int = 3):
        self.size = size
        self.seed = seed
        print(f"[gui] building pipeline {size}x{size} seed={seed} ...")
        self.grid = generate_terrain(size, size, seed=seed)
        self.feats = extract_features(self.grid.elevation, self.grid.resolution_m)
        gt = generate_ground_truth(self.feats, seed=seed)
        self.cls = train_and_predict(self.feats, gt, seed=seed).raster
        self.d8 = calculate_d8(self.grid.elevation, self.grid.resolution_m)
        print("[gui] pipeline ready.")


class HydrocastApp(ttk.Frame):
    def __init__(self, master: tk.Tk, pipeline: PipelineCache):
        super().__init__(master)
        self.pipeline = pipeline
        self.pack(fill="both", expand=True)

        self.current_result: SimulationResult | None = None
        self.current_rates: tuple[float, ...] = ()
        self._anim_job: str | None = None
        self._frame_idx = 0

        self._build_controls()
        self._build_canvas()

    def _build_controls(self) -> None:
        bar = ttk.Frame(self, padding=8)
        bar.pack(side="top", fill="x")

        ttk.Label(bar, text="Rainfall (mm/hr):").pack(side="left")
        self.rainfall = tk.DoubleVar(value=40.0)
        self.slider = ttk.Scale(
            bar, from_=1.0, to=200.0, variable=self.rainfall,
            orient="horizontal", length=260,
            command=lambda _v: self._on_slider(),
        )
        self.slider.pack(side="left", padx=6)
        self.rain_label = ttk.Label(bar, text="40 mm/hr", width=10)
        self.rain_label.pack(side="left")

        ttk.Button(bar, text="Run", command=self._run_single).pack(side="left", padx=4)
        ttk.Button(bar, text="Compare 10/40/100", command=self._run_compare).pack(side="left", padx=4)
        ttk.Button(bar, text="▶ Play", command=self._play).pack(side="left", padx=4)
        ttk.Button(bar, text="■ Stop", command=self._stop).pack(side="left", padx=4)
        ttk.Button(bar, text="Save PNG", command=self._save_png).pack(side="left", padx=4)
        ttk.Button(bar, text="Save GIF", command=self._save_gif).pack(side="left", padx=4)

        self.status = ttk.Label(self, text="ready", anchor="w")
        self.status.pack(side="bottom", fill="x", padx=8, pady=(0, 4))

    def _build_canvas(self) -> None:
        self.fig = Figure(figsize=(10, 6), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        toolbar = NavigationToolbar2Tk(self.canvas, self)
        toolbar.update()
        self._draw_idle_landcover()

    def _draw_idle_landcover(self) -> None:
        self.fig.clear()
        ax = self.fig.add_subplot(1, 1, 1)
        ax.imshow(self.pipeline.grid.elevation, cmap="terrain", interpolation="bilinear")
        ax.imshow(self.pipeline.cls, cmap=LAND_COLORS, alpha=0.35, interpolation="nearest")
        ax.set_title("Terrain + land cover  —  press Run")
        ax.axis("off")
        self.canvas.draw_idle()

    def _render_single(self, res: SimulationResult, rate: float) -> None:
        self.fig.clear()
        ax = self.fig.add_subplot(1, 1, 1)
        ax.imshow(self.pipeline.grid.elevation, cmap="terrain", alpha=0.8, interpolation="bilinear")
        ax.contour(self.pipeline.grid.elevation, levels=12, colors="black", alpha=0.2, linewidths=0.5)
        vmax = max(res.peak_depth_mm, 1e-3)
        im = ax.imshow(res.water_depth_mm, cmap="Blues", norm=Normalize(0, vmax), interpolation="bilinear", alpha=0.85)
        self.fig.colorbar(im, ax=ax, shrink=0.75, label="Depth (mm)")
        ax.set_title(f"{rate:.0f} mm/hr  |  peak {res.peak_depth_mm:.1f} mm  |  runoff {res.runoff_total_mm:.1f} mm")
        ax.axis("off")
        self.canvas.draw_idle()

    def _render_compare(self, cmp: RainfallComparison) -> None:
        self.fig.clear()
        n = len(cmp.results)
        self.fig.set_size_inches(12, 5) 
        
        axes = [self.fig.add_subplot(1, n, k + 1) for k in range(n)]
        vmax = max(cmp.peaks_mm.max(), 1e-3)
        im = None
        
        for ax, rate, res in zip(axes, cmp.rates_mm_per_hr, cmp.results):
            # 1. Draw the terrain base (100% opacity, crisp)
            ax.imshow(self.pipeline.grid.elevation, cmap="terrain", alpha=1.0, interpolation="bilinear")
            ax.contour(self.pipeline.grid.elevation, levels=10, colors="black", alpha=0.15, linewidths=0.5)
            
            # 2. Draw the water ONLY if it is raining
            if rate > 0.0:
                im = ax.imshow(res.water_depth_mm, cmap="Blues", norm=Normalize(0, vmax), interpolation="bilinear", alpha=0.85)
            
            title = "Baseline\n(No Rain)" if rate == 0.0 else f"{rate:.0f} mm/hr\npeak {res.peak_depth_mm:.1f} mm"
            ax.set_title(title)
            ax.axis("off")
            
        if im is not None:
            self.fig.colorbar(im, ax=axes, shrink=0.7, label="Depth (mm)")
        self.fig.suptitle("Flood extent vs rainfall intensity", fontsize=14)
        self.canvas.draw_idle()

    def _on_slider(self) -> None:
        v = self.rainfall.get()
        self.rain_label.configure(text=f"{v:.0f} mm/hr")

    def _run_single(self) -> None:
        rate = float(self.rainfall.get())
        self._stop()
        self.status.configure(text=f"simulating {rate:.0f} mm/hr ...")
        self.update_idletasks()
        surface = build_surface(self.pipeline.cls)
        res = simulate(self.pipeline.d8, surface, rainfall_mm_per_hr=rate, num_steps=60, dt_seconds=300.0)
        self.current_result = res
        self.current_rates = (rate,)
        self._render_single(res, rate)
        self.status.configure(text=f"done: peak {res.peak_depth_mm:.1f} mm")

    def _run_compare(self) -> None:
        # We include 0.0 mm/hr to show the dry baseline map
        rates = (0.0, 10.0, 40.0, 100.0)
        self._stop()
        self.status.configure(text="simulating rainfall rates (including dry baseline) ...")
        self.update_idletasks()
        
        results = []
        for rate in rates:
            if rate == 0.0:
                # Create a dummy result filled with zeros for the baseline map
                dry_res = SimulationResult(
                    water_depth_mm=np.zeros(self.pipeline.grid.shape),
                    peak_depth_mm=0.0,
                    runoff_total_mm=0.0,
                    infiltrated_total_mm=0.0,
                )
                results.append(dry_res)
            else:
                surface = build_surface(self.pipeline.cls)
                results.append(simulate(
                    self.pipeline.d8, surface,
                    rainfall_mm_per_hr=rate, num_steps=60, dt_seconds=300.0,
                ))
                
        cmp = RainfallComparison(rates, tuple(results))
        self.current_result = results[-1]
        self.current_rates = rates
        self._render_compare(cmp)
        
        # Update status to reflect all 4 scenarios
        peaks_str = " | ".join(f"{r}mm: {res.peak_depth_mm:.1f}" for r, res in zip(rates, results))
        self.status.configure(text=f"compare done  |  peaks: {peaks_str}")

    def _play(self) -> None:
        if self.current_result is None:
            messagebox.showinfo("Hydrocast", "Run a simulation first.")
            return
        self._stop()
        self._frame_idx = 0
        self._advance()

    def _advance(self) -> None:
        res = self.current_result
        if res is None or not res.history_mm:
            return
        if self._frame_idx >= len(res.history_mm):
            self._frame_idx = 0
        frame = res.history_mm[self._frame_idx]

        self.fig.clear()
        ax = self.fig.add_subplot(1, 1, 1)
        # FIXED: uses 'terrain' colormap instead of 'gray' so you see the map
        ax.imshow(self.pipeline.grid.elevation, cmap="terrain", alpha=0.8, interpolation="bilinear")
        vmax = max(res.peak_depth_mm, 1e-3)
        im = ax.imshow(frame, cmap="Blues", norm=Normalize(0, vmax), interpolation="bilinear", alpha=0.85)
        self.fig.colorbar(im, ax=ax, shrink=0.75, label="Depth (mm)")
        ax.set_title(f"frame {self._frame_idx + 1}/{len(res.history_mm)}  |  rates {self.current_rates}")
        ax.axis("off")
        self.canvas.draw_idle()

        self._frame_idx += 1
        self._anim_job = self.after(120, self._advance)

    def _stop(self) -> None:
        if self._anim_job is not None:
            self.after_cancel(self._anim_job)
            self._anim_job = None

    def _save_png(self) -> None:
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png")])
        if path:
            self.fig.savefig(path, dpi=140, bbox_inches="tight")
            self.status.configure(text=f"saved {path}")

    def _save_gif(self) -> None:
        if self.current_result is None or not self.current_result.history_mm:
            messagebox.showinfo("Hydrocast", "Run a simulation first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".gif", filetypes=[("GIF", "*.gif")])
        if not path:
            return
        self._export_gif(self.current_result, self.current_rates[-1], path)
        self.status.configure(text=f"saved {path}")

    def _export_gif(self, res: SimulationResult, rate: float, path: str) -> None:
        from matplotlib.animation import FuncAnimation
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.imshow(self.pipeline.grid.elevation, cmap="terrain", alpha=0.8, interpolation="bilinear")
        vmax = max(res.peak_depth_mm, 1e-3)
        artist = ax.imshow(res.history_mm[0], cmap="Blues", norm=Normalize(0, vmax), interpolation="bilinear", alpha=0.85)
        fig.colorbar(artist, ax=ax, shrink=0.75, label="Depth (mm)")
        ax.set_title(f"{rate:.0f} mm/hr")
        ax.axis("off")

        def update(k: int):
            artist.set_array(res.history_mm[k])
            return (artist,)

        ani = FuncAnimation(fig, update, frames=len(res.history_mm), interval=120, blit=True)
        ani.save(path, writer="pillow", fps=8)
        plt.close(fig)


def run(size: int = 160, seed: int = 3) -> None:
    from ..core.log import setup_logging
    setup_logging()

    pipeline = PipelineCache(size=size, seed=seed)
    root = tk.Tk()
    root.title("Hydrocast — rainfall-driven flood simulation")
    root.geometry("1100x720")
    HydrocastApp(root, pipeline)
    root.mainloop()

if __name__ == "__main__":
    run()