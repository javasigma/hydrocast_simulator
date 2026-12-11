"""Unsupervised basin detection via spectral embedding on the D8 graph."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh
from sklearn.cluster import KMeans

from ..physics_engine.d8_flow import D8Result, D8_OFFSETS, PIT

log = logging.getLogger(__name__)

@dataclass(frozen=True)
class TopologyResult:
    basin_labels: NDArray[np.int32]
    n_basins: int
    saddle_mask: NDArray[np.bool_]
    embedding: NDArray[np.float64] | None


def _d8_adjacency(d8: D8Result) -> coo_matrix:
    h, w = d8.shape
    n = h * w
    rows, cols = [], []
    for code, (dy, dx) in enumerate(D8_OFFSETS):
        idx = np.nonzero(d8.direction == code)
        i, j = idx
        ni, nj = i + dy, j + dx
        ok = (ni >= 0) & (ni < h) & (nj >= 0) & (nj < w)
        rows.append(i[ok] * w + j[ok])
        cols.append(ni[ok] * w + nj[ok])
    rows = np.concatenate(rows) if rows else np.array([], dtype=int)
    cols = np.concatenate(cols) if cols else np.array([], dtype=int)
    data = np.ones_like(rows, dtype=np.float64)
    A = coo_matrix((data, (rows, cols)), shape=(n, n))
    return (A + A.T).tocsr()


def detect_basins(d8: D8Result, *, n_basins: int = 8, seed: int = 0) -> TopologyResult:
    t0 = time.perf_counter()
    A = _d8_adjacency(d8)
    n = A.shape[0]
    
    if n_basins >= n:
        raise ValueError("n_basins must be < number of cells")

    log.info(f"[graph] Built D8 adjacency: shape={A.shape}, nnz={A.nnz}")

    # normalised Laplacian top-k smallest eigenvectors
    deg = np.asarray(A.sum(axis=1)).ravel()
    deg[deg == 0] = 1.0
    D_inv = 1.0 / np.sqrt(deg)
    Dm = coo_matrix((D_inv, (np.arange(n), np.arange(n))), shape=(n, n)).tocsr()
    L = Dm @ (coo_matrix(np.eye(n)) - A) @ Dm
    
    t1 = time.perf_counter()
    log.info(f"[laplacian] Built sparse Laplacian in {(t1-t0)*1000:.1f}ms")
    
    _, vecs = eigsh(L, k=n_basins, which="SM")
    log.info(f"[eigsh] Computed {n_basins} smallest eigenvectors in {(time.perf_counter()-t1)*1000:.1f}ms")

    kmeans = KMeans(n_clusters=n_basins, random_state=seed, n_init=10).fit(vecs)
    log.info(f"[kmeans] Converged in {kmeans.n_iter_} iters | inertia={kmeans.inertia_:.2f}")

    labels = kmeans.labels_.reshape(d8.shape).astype(np.int32) + 1
    labels[d8.pit_mask] = 0

    saddle = _detect_saddles(labels)
    log.info(f"[topology] Found {n_basins} basins | saddle cells: {saddle.sum()} ({saddle.mean():.2%})")
    
    return TopologyResult(
        basin_labels=labels,
        n_basins=n_basins,
        saddle_mask=saddle,
        embedding=vecs,
    )


def _detect_saddles(labels: NDArray[np.int32]) -> NDArray[np.bool_]:
    h, w = labels.shape
    saddle = np.zeros((h, w), dtype=bool)
    for di, dj in ((1, 0), (0, 1)):
        a = labels[: h - di, : w - dj]
        b = labels[di:, dj:]
        diff = (a != b) & (a > 0) & (b > 0)
        saddle[: h - di, : w - dj] |= diff
        saddle[di:, dj:] |= diff
    return saddle