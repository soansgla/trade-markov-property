"""Correctness checks for Markov 2.0. Run: `uv run pytest`."""

import numpy as np
import pandas as pd

from markov_hedge_fund_method.regime import (
    SIDEWAYS, BULL, BEAR, label_regimes, verify_labels_intrinsic,
)
from markov_hedge_fund_method.matrix import (
    build_matrix_overlapping, build_matrix_strided, normalize_counts,
    transition_counts, stationary_distribution, signal_from_matrix, persistence,
)
from markov_hedge_fund_method.backtest import walk_forward, position_from_signal
from markov_hedge_fund_method.run import synthetic_ohlcv


def _data():
    df = synthetic_ohlcv(years=8, seed=11)
    close = df["Close"].dropna()
    labels = label_regimes(close, window=20, threshold=0.05)
    return df, close, labels


def test_labels_are_valid_states():
    _, close, labels = _data()
    assert set(labels.unique()).issubset({SIDEWAYS, BULL, BEAR})
    # warm-up dropped: labels start no earlier than window bars in
    assert labels.index[0] >= close.index[20]


def test_intrinsic_verification_passes():
    _, close, labels = _data()
    rep = verify_labels_intrinsic(close, labels, window=20)
    assert rep["ok"], rep


def test_intrinsic_verification_catches_swap():
    """FIX 2 must FAIL when Bull and Bear are swapped in a display."""
    _, close, labels = _data()
    swapped = labels.replace({BULL: BEAR, BEAR: BULL})
    rep = verify_labels_intrinsic(close, swapped, window=20)
    assert not rep["ok"]


def test_rows_sum_to_one():
    _, _, labels = _data()
    for P in (build_matrix_overlapping(labels), build_matrix_strided(labels, 20)):
        assert np.allclose(P.sum(axis=1), 1.0)


def test_stride_lowers_the_diagonal():
    """FIX 1: overlapping windows inflate persistence vs stride-sampled."""
    _, _, labels = _data()
    over = persistence(build_matrix_overlapping(labels)).mean()
    stride = persistence(build_matrix_strided(labels, 20)).mean()
    assert over > stride


def test_empty_row_falls_back_to_uniform():
    counts = np.array([[0, 0, 0], [1, 2, 1], [0, 3, 1]], dtype=float)
    P = normalize_counts(counts)
    assert np.allclose(P[0], 1.0 / 3.0)
    assert np.allclose(P.sum(axis=1), 1.0)


def test_stationary_sums_to_one():
    _, _, labels = _data()
    pi = stationary_distribution(build_matrix_strided(labels, 20))
    assert np.isclose(pi.sum(), 1.0)
    assert (pi >= 0).all()


def test_signal_definition():
    P = np.array([[0.5, 0.3, 0.2], [0.1, 0.7, 0.2], [0.2, 0.1, 0.7]])
    assert np.isclose(signal_from_matrix(P, BULL), P[BULL, BULL] - P[BULL, BEAR])


def test_position_modes():
    # filter: discrete gate
    assert position_from_signal(0.4, "filter", entry=0.05) == 1.0
    assert position_from_signal(-0.4, "filter", entry=0.05, allow_short=True) == -1.0
    assert position_from_signal(0.0, "filter", entry=0.05) == 0.0
    # standalone: scaled and capped
    assert position_from_signal(1.0, "standalone", gain=2.0, cap=1.0) == 1.0
    assert position_from_signal(0.1, "standalone", gain=2.0, cap=1.0) == 0.2


def test_walk_forward_runs_without_lookahead():
    _, close, labels = _data()
    res = walk_forward(close, labels, mode="filter", estimator="strided", stride=20)
    assert res["ok"]
    assert res["n"] > 0
    assert np.isfinite(res["max_drawdown"])
