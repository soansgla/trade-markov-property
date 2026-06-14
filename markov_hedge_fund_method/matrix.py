"""Transition matrices, stationary distribution, signal.

FIX 1 (stride sampling) lives here. Two estimators are provided:

  build_matrix_overlapping  — legacy: counts transitions between CONSECUTIVE
      daily labels. Consecutive 20-day windows share 19 days, so the diagonal
      (persistence) is inflated by autocorrelation. Kept for the side-by-side.

  build_matrix_strided      — honest: counts transitions between NON-overlapping
      windows (sample every `stride` bars, default = the window length). Each
      observation is independent, so the diagonal reflects real stickiness.
"""

from __future__ import annotations

import numpy as np

from .regime import BULL, BEAR

N = 3


def transition_counts(seq) -> np.ndarray:
    """Raw 3x3 count matrix of state[i] -> state[i+1] over a label sequence."""
    seq = np.asarray(seq, dtype=int)
    counts = np.zeros((N, N), dtype=float)
    for a, b in zip(seq[:-1], seq[1:]):
        counts[a, b] += 1.0
    return counts


def normalize_counts(counts: np.ndarray) -> np.ndarray:
    """Row-normalise to a stochastic matrix. Empty rows fall back to uniform."""
    P = np.empty((N, N), dtype=float)
    for i in range(N):
        total = counts[i].sum()
        P[i] = counts[i] / total if total > 0 else np.full(N, 1.0 / N)
    return P


def build_matrix_overlapping(labels) -> np.ndarray:
    """Legacy estimator — transitions between consecutive daily labels."""
    return normalize_counts(transition_counts(np.asarray(labels)))


def build_matrix_strided(labels, stride: int = 20) -> np.ndarray:
    """FIX 1 — transitions between non-overlapping windows (stride-sampled)."""
    sub = np.asarray(labels)[::max(1, stride)]
    return normalize_counts(transition_counts(sub))


def stationary_distribution(P: np.ndarray) -> np.ndarray:
    """Left eigenvector of P for eigenvalue 1, normalised to sum to 1."""
    vals, vecs = np.linalg.eig(P.T)
    idx = int(np.argmin(np.abs(vals - 1.0)))
    vec = np.abs(np.real(vecs[:, idx]))
    total = vec.sum()
    return vec / total if total > 0 else np.full(N, 1.0 / N)


def n_step(P: np.ndarray, n: int) -> np.ndarray:
    """Chapman-Kolmogorov: P^n is the n-step transition matrix."""
    return np.linalg.matrix_power(P, n)


def signal_from_matrix(P: np.ndarray, state: int) -> float:
    """P(Bull tomorrow | state) - P(Bear tomorrow | state).

    Sign is direction, magnitude is conviction.
    """
    return float(P[state, BULL] - P[state, BEAR])


def persistence(P: np.ndarray) -> np.ndarray:
    """Diagonal of P — the probability each regime stays put for one step."""
    return np.diag(P).copy()
