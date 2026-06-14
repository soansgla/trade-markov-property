"""Optional Hidden Markov mode — labels learned, not hand-made.

Fits a Gaussian HMM on daily returns (no thresholds), then measures where the
learned hidden states AGREE with the threshold labels. High agreement is the
green light: two independent methods landing on the same regimes. hmmlearn is
imported lazily, so the observable model still runs if it isn't installed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .regime import SIDEWAYS, BULL, BEAR


def fit_hmm(returns: pd.Series, n_components: int = 3, random_state: int = 42):
    """Fit a Gaussian HMM on daily returns. Returns (model, hidden_states).

    Caveat: Baum-Welch finds local maxima. For production, fit several
    random_state values and keep the best by log-likelihood.
    """
    try:
        from hmmlearn.hmm import GaussianHMM
    except Exception:  # ImportError, or a failed native build on Windows
        return None, None

    r = returns.dropna()
    X = r.to_numpy().reshape(-1, 1)
    model = GaussianHMM(
        n_components=n_components,
        covariance_type="diag",
        n_iter=200,
        random_state=random_state,
    )
    model.fit(X)
    return model, pd.Series(model.predict(X), index=r.index)


def hmm_agreement(threshold_labels: pd.Series, returns: pd.Series, hmm_states: pd.Series) -> dict:
    """Map HMM states to canonical regimes by mean return, then report the
    fraction of days where HMM and threshold labels agree."""
    r = returns.reindex(hmm_states.index)
    k = int(hmm_states.max()) + 1
    means = [float(r[hmm_states == s].mean()) for s in range(k)]
    order = np.argsort(means)
    mapping = {int(order[0]): BEAR, int(order[-1]): BULL}
    if k >= 3:
        mapping[int(order[1])] = SIDEWAYS

    mapped = hmm_states.map(mapping)
    idx = threshold_labels.index.intersection(mapped.index)
    if len(idx) == 0:
        return {"agreement": float("nan"), "n": 0}
    agree = threshold_labels.loc[idx].to_numpy() == mapped.loc[idx].to_numpy()
    return {"agreement": float(agree.mean()), "n": int(len(idx))}
