"""Markov 2.0 — Hedge Fund Method (corrected).

Observable Markov regime model with three documented fixes over the original:

  FIX 1 — stride sampling: build the transition matrix from NON-overlapping
          windows so the diagonal isn't faked by autocorrelation.
  FIX 2 — label verification: prove the state mapping isn't swapped before
          any matrix or table is shown.
  FIX 3 — two explicit modes: FILTER (regime gates a strategy) and
          STANDALONE (trade the differential directly, size by conviction).

Optional Hidden Markov Model and enhanced (volatility / volume) states.
"""

__version__ = "2.0.0"
