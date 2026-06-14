"""Walk-forward backtest with the two explicit modes (FIX 3).

No lookahead: at each step t the matrix is rebuilt from labels STRICTLY before
t, the signal is read off the current state, and it is scored against the
t -> t+1 return. The matrix estimator can be 'strided' (honest, FIX 1) or
'overlapping' (legacy) so the demo can show before-fix vs after-fix.

Modes:
  FILTER     — the regime gates a long/short: go long only when conviction
               clears +entry, short only below -entry, flat in chop. Your own
               strategy stays yours; Markov 2.0 decides WHEN it may act.
  STANDALONE — trade the differential directly: position size scales with
               |signal|, leverage `gain`, hard-capped at `cap`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .matrix import (
    build_matrix_overlapping,
    build_matrix_strided,
    signal_from_matrix,
)


def position_from_signal(
    signal: float,
    mode: str = "filter",
    *,
    entry: float = 0.05,
    allow_short: bool = True,
    gain: float = 2.0,
    cap: float = 1.0,
) -> float:
    """Map a signal to a position according to the chosen mode."""
    if mode == "standalone":
        return float(np.clip(signal * gain, -cap, cap))
    # filter (default)
    if signal > entry:
        return 1.0
    if allow_short and signal < -entry:
        return -1.0
    return 0.0


def _metrics(rets: np.ndarray, positions: np.ndarray, dates) -> dict:
    active = positions != 0
    n_active = int(active.sum())

    active_rets = rets[active]
    win_rate = float((active_rets > 0).mean()) if n_active else float("nan")

    gains = rets[rets > 0].sum()
    losses = -rets[rets < 0].sum()
    if losses > 0:
        profit_factor = float(gains / losses)
    elif gains > 0:
        profit_factor = float("inf")
    else:
        profit_factor = float("nan")

    sd = rets.std(ddof=1)
    sharpe = float(rets.mean() / sd * np.sqrt(252)) if sd > 0 else float("nan")

    equity = np.cumprod(1.0 + rets)
    peak = np.maximum.accumulate(equity)
    drawdown = (equity - peak) / peak
    max_dd = float(drawdown.min()) if len(drawdown) else float("nan")

    return {
        "ok": True,
        "returns": rets,
        "positions": positions,
        "equity": equity,
        "dates": dates,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "exposure": float(active.mean()) if len(positions) else float("nan"),
        "n_active": n_active,
        "total_return": float(equity[-1] - 1.0) if len(equity) else float("nan"),
        "n": int(len(rets)),
    }


def walk_forward(
    close: pd.Series,
    labels: pd.Series,
    *,
    mode: str = "filter",
    estimator: str = "strided",
    stride: int = 20,
    min_train: int = 252,
    entry: float = 0.05,
    allow_short: bool = True,
    gain: float = 2.0,
    cap: float = 1.0,
) -> dict:
    """Walk-forward backtest. Returns a metrics dict (or ok=False if too short)."""
    daily = close.pct_change().dropna()
    idx = labels.index.intersection(daily.index)
    labels = labels.loc[idx]
    daily = daily.loc[idx]
    n = len(labels)
    if n < min_train + 30:
        return {"ok": False, "reason": "insufficient data", "n": n}

    lab = labels.to_numpy()
    ret = daily.to_numpy()
    positions, rets, dates = [], [], []
    for t in range(min_train, n - 1):
        train = lab[:t]
        if estimator == "overlapping":
            P = build_matrix_overlapping(train)
        else:
            P = build_matrix_strided(train, stride)
        s = signal_from_matrix(P, int(lab[t]))
        pos = position_from_signal(
            s, mode, entry=entry, allow_short=allow_short, gain=gain, cap=cap
        )
        positions.append(pos)
        rets.append(pos * float(ret[t + 1]))
        dates.append(labels.index[t + 1])

    out = _metrics(np.asarray(rets), np.asarray(positions), pd.DatetimeIndex(dates))
    out["mode"] = mode
    out["estimator"] = estimator
    return out


def compare_before_after(close, labels, *, mode="filter", stride=20, **kw) -> dict:
    """Run the same walk-forward with the legacy and the fixed estimator."""
    before = walk_forward(close, labels, mode=mode, estimator="overlapping",
                          stride=stride, **kw)
    after = walk_forward(close, labels, mode=mode, estimator="strided",
                         stride=stride, **kw)
    return {"before": before, "after": after}
