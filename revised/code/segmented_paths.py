"""Retain internal restart boundaries when paths become regression rows.

Input segment labels need only be consistent within each individual path.
Outer path boundaries are always boundaries, even if labels happen to match.
"""
from __future__ import annotations
import numpy as np

BOUNDARY_VERSION = 1

def flatten_paths(P, segments=None):
    P = np.asarray(P)
    if P.ndim != 3:
        raise ValueError("paths must have shape (K,H,N)")
    K, H, N = P.shape
    if segments is None:
        return P.reshape(-1, N).astype(np.float64), np.repeat(np.arange(K), H)
    S = np.asarray(segments)
    if S.shape != (K, H):
        raise ValueError("segment labels must have shape (K,H)")
    starts = np.ones((K, H), dtype=bool)
    starts[:, 1:] = (S[:, 1:] != S[:, :-1]) | (S[:, 1:] < 0) | (S[:, :-1] < 0)
    ids = np.cumsum(starts.reshape(-1)) - 1
    ids[S.reshape(-1) < 0] = -1
    return P.reshape(-1, N).astype(np.float64), ids

def segment_lengths(P, segments=None):
    _, ids = flatten_paths(P, segments)
    starts = np.r_[True, ids[1:] != ids[:-1]]
    loc = np.flatnonzero(starts)
    lengths = np.diff(np.r_[loc, len(ids)])
    return lengths[ids[loc] >= 0]

def usable_rows(P, segments=None, burn=24):
    return int(np.maximum(segment_lengths(P, segments) - burn, 0).sum())

def aggregate_paths(P, segments, frequency, scale=None):
    """Aggregate without allowing a bar to bridge an internal restart.

    Bars containing a restart are marked unusable (-1). Remaining bars retain
    the underlying segment identity; no lag may bridge a discarded bar.
    """
    P = np.asarray(P)
    K, H, N = P.shape
    if H % frequency:
        raise ValueError("frequency must divide path length")
    _, ids = flatten_paths(P, segments)
    S = ids.reshape(K, H // frequency, frequency)
    good = (S == S[:, :, :1]).all(axis=2) & (S[:, :, 0] >= 0)
    Q = P.reshape(K, H // frequency, frequency, N).sum(axis=2)
    if scale is not None:
        Q = Q * np.asarray(scale)
    labels = np.where(good, S[:, :, 0], -1)
    Q = Q.astype(np.float64)
    Q[~good] = np.nan
    return Q, labels
