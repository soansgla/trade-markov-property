"""Optional enhanced states (offer, don't force).

Price-only labels can't tell "bear and violent" from "bear and asleep". This
clusters each bar on three features — window return, volatility (ATR/price),
and relative volume — with KMeans(3), then maps clusters back to the canonical
Sideways/Bull/Bear encoding by mean return. Requires scikit-learn; returns
(None, None) if it isn't installed so the core skill still runs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .regime import SIDEWAYS, BULL, BEAR


def _atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    high, low, close = df["High"], df["Low"], df["Close"]
    prev_close = close.shift(1)
    true_range = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return true_range.rolling(window).mean()


def _zscore(a: np.ndarray) -> np.ndarray:
    mu = a.mean(axis=0)
    sd = a.std(axis=0)
    sd[sd == 0] = 1.0
    return (a - mu) / sd


def enhanced_labels(
    df: pd.DataFrame, window: int = 20, random_state: int = 42
):
    """Return (labels, mapping) clustered on return + volatility + relative volume.

    `mapping` is cluster-id -> canonical state, derived by ordering clusters on
    mean window return (lowest -> Bear, highest -> Bull, middle -> Sideways).
    """
    try:
        from sklearn.cluster import KMeans
    except ImportError:
        return None, None

    close = df["Close"]
    volume = df["Volume"] if "Volume" in df else pd.Series(1.0, index=df.index)
    feat = pd.DataFrame({
        "ret": close.pct_change(window),
        "vol": _atr(df) / close,
        "relvol": volume / volume.rolling(window).mean(),
    }).replace([np.inf, -np.inf], np.nan).dropna()

    if len(feat) < 50:
        return None, None

    km = KMeans(n_clusters=3, n_init=10, random_state=random_state)
    clusters = km.fit_predict(_zscore(feat.to_numpy()))

    means = [feat["ret"].to_numpy()[clusters == k].mean() for k in range(3)]
    order = np.argsort(means)  # ascending mean return
    mapping = {int(order[0]): BEAR, int(order[1]): SIDEWAYS, int(order[2]): BULL}

    labels = pd.Series([mapping[int(c)] for c in clusters], index=feat.index, dtype=int)
    return labels, mapping
