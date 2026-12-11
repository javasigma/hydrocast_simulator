"""Land-cover classifier: honest train/test split, physical ground truth."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from .features_extractor import FeatureStack

log = logging.getLogger(__name__)
CLASS_NAMES = ("water", "forest", "bare_soil", "urban")


@dataclass(frozen=True)
class ClassificationResult:
    raster: NDArray[np.int32]
    feature_importances: dict[str, float] = field(default_factory=dict)
    accuracy_holdout: float = 0.0
    report: str = ""


def generate_ground_truth(features: FeatureStack, seed: int = 0, flat_quantile: float = 0.80) -> NDArray[np.int32]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    h, w = features.shape
    f = features.as_raster()

    elev, slope, curv = f[..., 0], f[..., 1], f[..., 2]
    rough = f[..., 5]

    # normalize helper
    def pct(x, q): return np.quantile(x, q)

    elev_norm = (elev - elev.min()) / (np.ptp(elev) + 1e-12)
    slope_norm = slope / (pct(slope, 0.99) + 1e-12)
    rough_norm = rough / (pct(rough, 0.99) + 1e-12)

    gt = np.full((h, w), 1, dtype=np.int32)  # default forest

    # water: low + concave (curv > 0) + flat
    water = (elev_norm < 0.28) & (curv > 0) & (slope_norm < 0.15)
    gt[water] = 0

    # bare soil: steep OR strongly convex ridges
    soil = (slope_norm > 0.55) | ((curv < 0) & (slope_norm > 0.30))
    gt[soil] = 2

    # urban: flat patches (morphological opening keeps them compact, not speckle)
    flat = (slope_norm < 0.12) & (rough_norm < 0.30) & (elev_norm < 0.55)
    blob = ndimage.binary_opening(flat, structure=np.ones((3, 3)))
    lbl, n = ndimage.label(blob)
    
    if n:
        sizes = ndimage.sum(blob, lbl, range(1, n + 1))
        keep = set(np.argsort(sizes)[-max(3, n // 5):] + 1)
        blob = np.isin(lbl, list(keep))
        
    gt[blob] = 3

    # tiny jitter to prevent perfectly separated classes
    jitter = rng.random((h, w)) < 0.02
    gt[jitter] = rng.integers(0, 4, size=jitter.sum())

    ms = (time.perf_counter() - t0) * 1000
    log.info(f"[gt] Generated GT in {ms:.1f}ms | water={water.mean():.2%} soil={soil.mean():.2%} "
             f"urban={blob.mean():.2%} jitter={jitter.mean():.2%}")
    return gt


def train_and_predict(
    features: FeatureStack,
    ground_truth: NDArray[np.int32],
    *,
    seed: int = 42,
    test_size: float = 0.2,
    n_estimators: int = 120,
    max_depth: int | None = 14,
) -> ClassificationResult:
    if features.shape != ground_truth.shape:
        raise ValueError("features/ground_truth shape mismatch")

    X, y = features.matrix, ground_truth.ravel()

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y,
    )
    
    log.info(f"[split] Train={len(X_tr)} px, Test={len(X_te)} px | Train classes={np.bincount(y_tr)}")

    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=seed,
        n_jobs=-1,
        class_weight=None,
    )
    
    t0 = time.perf_counter()
    rf.fit(X_tr, y_tr)
    fit_ms = (time.perf_counter() - t0) * 1000
    log.info(f"[rf] Trained {n_estimators} trees (depth={max_depth}) in {fit_ms:.1f}ms")

    acc = float(rf.score(X_te, y_te))
    report = classification_report(y_te, rf.predict(X_te), target_names=CLASS_NAMES, zero_division=0)

    raster = rf.predict(X).reshape(features.shape).astype(np.int32)
    importances = dict(zip(features.names, rf.feature_importances_.tolist()))

    log.info(f"[rf] Holdout accuracy = {acc:.3f}")
    log.info(f"[rf] Importances = " + ", ".join(f"{k}={v:.3f}" for k, v in importances.items()))
    log.info(f"\n{report}")
    
    return ClassificationResult(
        raster=raster,
        feature_importances=importances,
        accuracy_holdout=acc,
        report=report,
    )