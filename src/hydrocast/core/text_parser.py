"""Deterministic text-to-scenario parser.

Recognises rainfall intensity words and terrain descriptors. No ML,
no LLM — pure keyword matching so the same sentence always gives the
same Scenario. Kept short on purpose; extend the tables to add vocab.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .schemas import RainfallEvent, Scenario, TerrainSpec, PhysicsSpec


# Word -> (intensity_mm_hr, duration_hours)
_RAIN_TABLE: dict[str, tuple[float, float]] = {
    "drizzle":   (2.0,   2.0),
    "light":     (5.0,   3.0),
    "moderate":  (20.0,  3.0),
    "heavy":     (80.0,  2.0),
    "storm":     (150.0, 1.5),
    "torrential": (250.0, 1.0),
}

_TERRAIN_KEYWORDS = {
    "mountainous": dict(beta=2.9, elevation_range_m=1400.0),
    "alpine":      dict(beta=2.9, elevation_range_m=1600.0),
    "hilly":       dict(beta=2.5, elevation_range_m=600.0),
    "coastal":     dict(beta=2.3, elevation_range_m=300.0),
    "flat":        dict(beta=2.1, elevation_range_m=150.0),
    "valley":      dict(beta=2.6, elevation_range_m=700.0),
    "ridge":       dict(method="ridged", beta=2.7),
}


@dataclass(frozen=True)
class ParsedRequest:
    scenario: Scenario
    target_region: str | None        # e.g. "valley", "ridges", "upstream"
    matched_rain_word: str | None
    matched_terrain_words: tuple[str, ...]


def parse(text: str, *, base: Scenario | None = None) -> ParsedRequest:
    """Parse a free-form sentence into a fully-typed Scenario."""
    text = text.strip().lower()
    if not text:
        raise ValueError("empty text")

    matched_rain = None
    intensity = None
    duration = None
    for word, (i, h) in _RAIN_TABLE.items():
        if re.search(rf"\b{re.escape(word)}\b", text):
            matched_rain, intensity, duration = word, i, h
            break

    # Numeric override: "80 mm/hr", "120mm"
    m = re.search(r"(\d+(?:\.\d+)?)\s*mm(?:\s*/\s*hr)?", text)
    if m:
        intensity = float(m.group(1))
        duration = duration or 2.0
        matched_rain = matched_rain or f"{intensity:g} mm/hr"

    if intensity is None:
        intensity, duration = 40.0, 2.0

    # Terrain keywords
    matched_terrain: list[str] = []
    terrain_kwargs: dict = {}
    for word, kwargs in _TERRAIN_KEYWORDS.items():
        if re.search(rf"\b{re.escape(word)}\b", text):
            matched_terrain.append(word)
            terrain_kwargs.update(kwargs)

    terrain_spec = TerrainSpec(**terrain_kwargs)
    physics_spec = PhysicsSpec()

    scenario = Scenario(
        terrain=terrain_spec,
        rainfall=(RainfallEvent(intensity, duration * 3600.0),),
        physics=physics_spec,
        label=text[:40],
    )

    # Region cue for grounding
    region = None
    for word in ("valley", "ridges", "ridge", "upstream", "downstream", "basin"):
        if re.search(rf"\b{word}\b", text):
            region = word
            break

    return ParsedRequest(
        scenario=scenario,
        target_region=region,
        matched_rain_word=matched_rain,
        matched_terrain_words=tuple(matched_terrain),
    )