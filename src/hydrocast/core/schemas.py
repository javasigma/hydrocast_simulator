"""Typed configuration + validation for scenarios and results."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class RainfallEvent:
    intensity_mm_hr: float
    duration_s: float = 5 * 3600.0

    def __post_init__(self) -> None:
        if not (0.0 <= self.intensity_mm_hr <= 500.0):
            raise ValueError("intensity_mm_hr must be in [0, 500]")
        if self.duration_s <= 0:
            raise ValueError("duration_s must be > 0")

    @property
    def total_mm(self) -> float:
        return self.intensity_mm_hr * (self.duration_s / 3600.0)


@dataclass(frozen=True)
class TerrainSpec:
    size: int = 192
    seed: int = 3
    method: Literal["spectral_fbm", "ridged"] = "spectral_fbm"
    beta: float = 2.6
    resolution_m: float = 30.0
    elevation_range_m: float = 800.0


@dataclass(frozen=True)
class PhysicsSpec:
    dt_seconds: float = 300.0
    num_steps: int = 60
    drain_borders: bool = True


@dataclass(frozen=True)
class Scenario:
    terrain: TerrainSpec = field(default_factory=TerrainSpec)
    rainfall: tuple[RainfallEvent, ...] = field(
        default_factory=lambda: (
            RainfallEvent(10.0), RainfallEvent(40.0), RainfallEvent(100.0),
        )
    )
    physics: PhysicsSpec = field(default_factory=PhysicsSpec)
    label: str = "default"