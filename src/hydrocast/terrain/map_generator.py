"""Procedural terrain generation via spectral fractal Brownian motion.

Produces physically-scaled elevation grids suitable for D8 flow routing:
connected valleys, realistic slope distributions, and tunable roughness.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class TerrainGrid:
    """Immutable elevation grid + physical metadata."""
    elevation: NDArray[np.float64]   # shape (H, W), meters above datum
    resolution_m: float              # cell size in meters
    seed: int
    method: str                      # "spectral_fbm" | "ridged"
    beta: float

    @property
    def shape(self) -> tuple[int, int]:
        return self.elevation.shape

    @property
    def slope_deg(self) -> NDArray[np.float64]:
        """Central-difference slope in degrees. Used by features & D8."""
        gy, gx = np.gradient(self.elevation, self.resolution_m)
        return np.degrees(np.arctan(np.hypot(gx, gy)))


def _spectral_noise(h: int, w: int, beta: float, rng: np.random.Generator) -> NDArray[np.float64]:
    """1/f^beta power-law noise via inverse FFT. beta=2 -> Brownian, >2 -> mountainous."""
    # Radial frequency grid, avoid DC singularity
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    f = np.hypot(fx, fy)
    f[0, 0] = 1.0
    amplitude = f ** (-beta / 2.0)
    amplitude[0, 0] = 0.0  # remove mean

    # Random phase, Hermitian-symmetric for real output
    phase = rng.standard_normal((h, w)) + 1j * rng.standard_normal((h, w))
    spectrum = amplitude * phase
    field = np.real(np.fft.ifft2(spectrum))
    return (field - field.mean()) / (field.std() + 1e-12)


def _ridged(noise: NDArray[np.float64], sharpness: float = 2.0) -> NDArray[np.float64]:
    """Musgrave ridged transform: 1-|n| creates sharp ridges (drainage divides)."""
    return (1.0 - np.abs(noise)) ** sharpness


def generate_terrain(
    width: int = 512,
    height: int = 512,
    *,
    seed: int = 0,
    method: str = "spectral_fbm",     # "spectral_fbm" | "ridged"
    beta: float = 2.6,                 # 2.0=smooth, 2.6=alpine, 3.0=harsh
    elevation_range_m: float = 800.0,  # total relief (valley->peak)
    resolution_m: float = 30.0,        # ~SRTM 1-arcsec scale
) -> TerrainGrid:
    """Generate a fractal elevation grid with physical scaling."""
    if method not in ("spectral_fbm", "ridged"):
        raise ValueError(f"unknown method: {method!r}")
    if width < 8 or height < 8:
        raise ValueError("grid must be at least 8x8")

    rng = np.random.default_rng(seed)
    noise = _spectral_noise(height, width, beta, rng)
    if method == "ridged":
        noise = _ridged(noise) - 0.5

    # Normalize to [0, elevation_range_m]
    noise = noise - noise.min()
    noise = noise / (noise.max() + 1e-12) * elevation_range_m

    return TerrainGrid(
        elevation=noise.astype(np.float64),
        resolution_m=resolution_m,
        seed=seed,
        method=method,
        beta=beta,
    )


# --- backwards-compatible shim so old run_ai.py / run_physics.py still work ---
def generate_fractal_terrain(width=500, height=500, **kwargs) -> NDArray[np.float64]:
    """DEPRECATED: returns bare ndarray. Use generate_terrain().elevation."""
    return generate_terrain(width=width, height=height, **kwargs).elevation