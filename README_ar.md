# Hydrocast

Rainfall-driven flood simulation on procedurally generated terrain,
with ML-based land-cover classification and D8 routing.

## What it does

1. Generate fractal terrain (spectral fBm, physical units)
2. Extract 6 physical features (elevation, slope, curvature, aspect, roughness)
3. Classify land cover (Random Forest, honest holdout)
4. Route water via D8 (distance-corrected, pit-aware)
5. Simulate rainfall-runoff (`v = (1/n)·√S`, saturation-aware infiltration)
6. Visualize: flood extent at multiple rainfall intensities + hydrographs

## Quick start

```bash
pip install -r requirements.txt
python main.py


src/hydrocast/
├── terrain/map_generator.py       fractal DEM
├── ai_engine/
│   ├── feature_extractor.py       6 physical features
│   └── map_classifier.py          ground truth + Random Forest
├── physics_engine/
│   ├── d8_flow.py                 flow direction + accumulation
│   ├── manning_friction.py        Manning n + infiltration
│   └── cellular_automata.py       rainfall-runoff simulator
└── ui/charts.py                   matplotlib figures & GIF


---

## Step 8 — PowerShell to create all four, then verify

```powershell
Set-Location "E:\workspace\academy\AI\20231141_project\code"

# pyproject.toml
New-Item -ItemType File -Path "pyproject.toml" -Force | Out-Null
code "pyproject.toml"

# config.yaml
New-Item -ItemType File -Path "config.yaml" -Force | Out-Null
code "config.yaml"

# requirements.txt
New-Item -ItemType File -Path "requirements.txt" -Force | Out-Null
code "requirements.txt"

# README.md
New-Item -ItemType File -Path "README.md" -Force | Out-Null
code "README.md"

# main.py
code "main.py"

# paste each, save, then:
pip install -r requirements.txt
$env:MPLBACKEND = "Agg"
python main.py