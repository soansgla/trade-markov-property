"""State labelling and label verification (FIX 2).

Canonical state encoding used everywhere in this skill:

    0 = Sideways    1 = Bull    2 = Bear

The encoding is defined ONCE, here, and every matrix / table / chart imports
these constants instead of hard-coding 0/1/2. `verify_labels` then proves the
days we *call* Bull really do carry the highest returns and Bear the lowest —
the check that stops a swapped-label display from ever reaching the user.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SIDEWAYS, BULL, BEAR = 0, 1, 2
STATE_NAMES = ["Sideways", "Bull", "Bear"]
STATE_ABBR = ["SIDE", "BULL", "BEAR"]


def window_return(close: pd.Series, window: int = 20) -> pd.Series:
    """Cumulative simple return over `window` bars: P_t / P_(t-window) - 1."""
    return close.pct_change(window)


def label_regimes(
    close: pd.Series, window: int = 20, threshold: float = 0.05
) -> pd.Series:
    """Label each bar Sideways(0) / Bull(1) / Bear(2) from the window return.

    Bull     : window return >= +threshold
    Bear     : window return <= -threshold
    Sideways : otherwise

    The leading `window` warm-up bars (undefined return) are dropped.
    """
    r = window_return(close, window)
    labels = pd.Series(SIDEWAYS, index=close.index, dtype=int)
    labels[r >= threshold] = BULL
    labels[r <= -threshold] = BEAR
    labels[r.isna()] = -1  # warm-up region — no defined window return yet
    return labels[labels >= 0].astype(int)


# --- FIX 2: label verification -------------------------------------------------

def verify_labels_intrinsic(
    close: pd.Series, labels: pd.Series, window: int = 20
) -> dict:
    """Self-check the mapping from the data itself.

    Days labelled Bull must have the highest mean window-return, Bear the
    lowest, and Bull must be positive while Bear is negative. If the labels
    were swapped in a display, this ordering breaks and `ok` is False.
    """
    r = window_return(close, window).reindex(labels.index)
    means = {}
    for s in (SIDEWAYS, BULL, BEAR):
        sel = r[labels == s]
        means[s] = float(sel.mean()) if len(sel) else float("nan")

    ordered = means[BULL] > means[SIDEWAYS] > means[BEAR]
    signed = means[BULL] > 0 > means[BEAR]
    return {
        "ok": bool(ordered and signed),
        "mean_window_return": {STATE_NAMES[s]: means[s] for s in (SIDEWAYS, BULL, BEAR)},
    }


# Known historical regimes for SPY-like series. Checked only when the data's
# date range actually covers them; skipped (not failed) otherwise so the
# verification still degrades cleanly on synthetic or short histories.
KNOWN_PERIODS = [
    ("GFC crash 2008-09 -> 2009-03", "2008-09-01", "2009-03-09", BEAR),
    ("COVID crash 2020-02 -> 2020-03", "2020-02-19", "2020-03-23", BEAR),
    ("Post-COVID bull 2020-05 -> 2021-12", "2020-05-01", "2021-12-31", BULL),
]


def verify_labels_historical(labels: pd.Series) -> list[dict]:
    """Cross-check labels against famous bull / crash periods when present."""
    out: list[dict] = []
    if not isinstance(labels.index, pd.DatetimeIndex):
        return out
    for name, start, end, expected in KNOWN_PERIODS:
        seg = labels[(labels.index >= start) & (labels.index <= end)]
        if len(seg) < 10:
            out.append({"period": name, "status": "skipped (outside data range)"})
            continue
        plurality = int(seg.value_counts().idxmax())
        out.append({
            "period": name,
            "expected": STATE_NAMES[expected],
            "observed": STATE_NAMES[plurality],
            "status": "PASS" if plurality == expected else "WARN",
        })
    return out


def label_report(close: pd.Series, labels: pd.Series, window: int = 20) -> dict:
    """Combined FIX-2 report: intrinsic ordering check + historical spot checks."""
    intrinsic = verify_labels_intrinsic(close, labels, window)
    historical = verify_labels_historical(labels)
    historical_ok = all(h.get("status") != "WARN" for h in historical)
    return {
        "intrinsic": intrinsic,
        "historical": historical,
        "ok": bool(intrinsic["ok"] and historical_ok),
    }
