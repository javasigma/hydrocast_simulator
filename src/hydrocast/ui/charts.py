"""Visualization for hydrocast: terrain, water depth, hydrographs.

Pure rendering — no simulation logic here. Every function takes already-
computed arrays/results and returns a matplotlib Figure (so callers can
save or display as they like). Headless-safe via Agg fallback.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import matplotlib
if os.environ.get("HYDROCAST_HEADLESS") or not os.environ.get("DISPLAY") and os.name != "nt":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.figure import Figure
from numpy.typing import NDArray

from ..physics_engine.cellular_automata import SimulationResult


LAND_COLORS = ListedColormap(["#1f6feb", "#2ea043", "#8b5a2b", "#6e7681"])
LAND_LABELS = ["water", "forest", "bare soil", "urban"]


# ---------------------------------------------------------------------------
# 1. Animation: terrain + water depth overlay
# ---------------------------------------------------------------------------
def animate_flow(
    elevation_m: NDArray[np.float64],
    classified: NDArray[np.int32],
    sim: SimulationResult,
    *,
    interval_ms: int = 80,
    save_path: str | None = None,   # e.g. "outputs/flow.gif"
) -> FuncAnimation:
    """Animate water depth over a shaded terrain + land-cover underlay."""
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(elevation_m, cmap="terrain", interpolation="bilinear")
    ax.imshow(classified, cmap=LAND_COLORS, alpha=0.35, interpolation="nearest")

    peak = max(sim.peak_depth_mm, 1e-3)
    water_artist = ax.imshow(
        sim.history_mm[0], cmap="Blues",
        norm=Normalize(vmin=0, vmax=peak),
        alpha=0.85, interpolation="bilinear",
    )
    cbar = fig.colorbar(water_artist, ax=ax, shrink=0.75)
    cbar.set_label("Water depth (mm)")
    ax.set_title(f"Hydrocast — rainfall-runoff  (peak {sim.peak_depth_mm:.1f} mm)")
    ax.axis("off")

    def update(frame: int):
        water_artist.set_array(sim.history_mm[frame])
        return (water_artist,)

    ani = FuncAnimation(
        fig, update, frames=len(sim.history_mm),
        interval=interval_ms, blit=True, repeat=True,
    )
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        ani.save(save_path, writer="pillow", fps=max(1, 1000 // interval_ms))
        print(f"[charts] saved animation → {save_path}")
    return ani


# ---------------------------------------------------------------------------
# 2. Side-by-side final depth for multiple rainfall rates
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RainfallComparison:
    rates_mm_per_hr: tuple[float, ...]
    results: tuple[SimulationResult, ...]

    @property
    def peaks_mm(self) -> NDArray[np.float64]:
        return np.array([r.peak_depth_mm for r in self.results])


def compare_rainfall(
    elevation_m: NDArray[np.float64],
    classified: NDArray[np.int32],
    comparison: RainfallComparison,
    *,
    save_path: str | None = None,
) -> Figure:
    """Side-by-side final-depth rasters: the 'rainfall changes flow' picture."""
    n = len(comparison.results)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5), squeeze=False)
    vmax = max(comparison.peaks_mm.max(), 1e-3)

    for ax, rate, res in zip(axes[0], comparison.rates_mm_per_hr, comparison.results):
        # 1. Draw the terrain base (darker, so it shows through)
        ax.imshow(elevation_m, cmap="terrain", alpha=0.7, interpolation="bilinear")
        
        # 2. Draw contour lines for elevation (makes mountains/valleys obvious)
        ax.contour(elevation_m, levels=10, colors="black", alpha=0.15, linewidths=0.5)

        # 3. Overlay the water
        im = ax.imshow(
            res.water_depth_mm, cmap="Blues",
            norm=Normalize(vmin=0, vmax=vmax), interpolation="bilinear", alpha=0.85
        )
        
        ax.set_title(f"{rate:.0f} mm/hr\npeak {res.peak_depth_mm:.1f} mm\n"
                     f"runoff {res.runoff_total_mm:.1f} mm")
        ax.axis("off")

    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.75, label="Depth (mm)")
    fig.suptitle("Flood extent vs rainfall intensity", fontsize=14)
    if save_path:
        _save(fig, save_path)
    return fig

# ---------------------------------------------------------------------------
# 3. Hydrographs: peak & totals vs rainfall rate
# ---------------------------------------------------------------------------
def plot_hydrographs(comparison: RainfallComparison,
                     *,
                     save_path: str | None = None) -> Figure:
    """Peak depth / total runoff / total infiltration vs rainfall rate."""
    x = np.asarray(comparison.rates_mm_per_hr)
    peaks = np.array([r.peak_depth_mm for r in comparison.results])
    runoff = np.array([r.runoff_total_mm for r in comparison.results])
    infil = np.array([r.infiltrated_total_mm for r in comparison.results])

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(x, peaks, "o-", color="#1f6feb", label="peak depth (mm)")
    ax1.set_xlabel("Rainfall intensity (mm/hr)")
    ax1.set_ylabel("Peak water depth (mm)", color="#1f6feb")
    ax1.tick_params(axis="y", labelcolor="#1f6feb")
    ax1.grid(alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(x, runoff, "s--", color="#d2691e", label="runoff total (mm)")
    ax2.plot(x, infil, "^:", color="#2ea043", label="infiltration total (mm)")
    ax2.set_ylabel("Volume-equivalent depth (mm)")
    ax2.legend(loc="upper left")

    ax1.set_title("Rainfall response: peak vs runoff vs infiltration")
    fig.tight_layout()
    if save_path:
        _save(fig, save_path)
    return fig


# ---------------------------------------------------------------------------
# 4. 2x2 summary panel for the report
# ---------------------------------------------------------------------------
def plot_summary(comparison: RainfallComparison,
                 *,
                 save_path: str | None = None) -> Figure:
    """Four-panel summary suitable for a thesis/report figure."""
    x = np.asarray(comparison.rates_mm_per_hr)
    peaks = np.array([r.peak_depth_mm for r in comparison.results])
    runoff = np.array([r.runoff_total_mm for r in comparison.results])
    infil = np.array([r.infiltrated_total_mm for r in comparison.results])
    volume = runoff - infil    # net surface volume; may be negative on dry soil

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes[0, 0].plot(x, peaks, "o-", color="#1f6feb")
    axes[0, 0].set_title("Peak water depth")
    axes[0, 0].set_ylabel("mm")

    axes[0, 1].plot(x, runoff, "s-", color="#d2691e")
    axes[0, 1].set_title("Cumulative runoff")
    axes[0, 1].set_ylabel("mm")

    axes[1, 0].plot(x, infil, "^-", color="#2ea043")
    axes[1, 0].set_title("Cumulative infiltration")
    axes[1, 0].set_ylabel("mm")

    axes[1, 1].bar([f"{int(r)}" for r in x], volume, color="#6e7681")
    axes[1, 1].set_title("Net surface volume (runoff − infiltration)")
    axes[1, 1].set_ylabel("mm")

    for ax in axes.ravel():
        ax.grid(alpha=0.3)
    fig.suptitle("Hydrocast — rainfall sensitivity summary", fontsize=14)
    fig.tight_layout()
    if save_path:
        _save(fig, save_path)
    return fig


def _save(fig: Figure, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    print(f"[charts] saved → {path}")