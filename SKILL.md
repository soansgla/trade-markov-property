---
name: markov-2-hedge-fund-method
description: Markov 2.0 regime model (corrected) for any ticker. Labels Bull/Bear/Sideways from a rolling window return, builds the transition matrix with stride sampling (no autocorrelation-faked diagonal), verifies the state labels, solves the stationary distribution, and runs a walk-forward backtest in FILTER or STANDALONE mode reporting win rate, profit factor, Sharpe and max drawdown. Optional Hidden Markov mode and enhanced (volatility/volume) states.
---

# markov-2-hedge-fund-method

The upgraded Markov hedge fund method: same core (states -> transition matrix ->
stickiness -> signal) with three documented flaws fixed.

Install location: `~/.claude/skills/markov-2-hedge-fund-method/`.

## Invocation

Natural language in Claude Code, e.g.:

- "run the markov-2-hedge-fund-method skill on SPY"
- "run markov-2 on AAPL in standalone mode"
- "run markov-2 on BTC-USD with a 60-day window and enhanced states"

To run it, execute the module from the skill directory with its pinned env:

    cd ~/.claude/skills/markov-2-hedge-fund-method
    uv run python -m markov_hedge_fund_method.run --ticker SPY --years 10

Useful flags: `--mode filter|standalone`, `--window 20`, `--threshold 0.05`,
`--stride 20`, `--enhanced`, `--no-hmm`, `--no-short`, `--synthetic`.

## The method

1. **States.** Window return >= +5% = Bull, <= -5% = Bear, else Sideways.
2. **Transition matrix.** Count state->state transitions, row-normalise.
3. **Signal.** P(Bull tomorrow) - P(Bear tomorrow): sign = direction, magnitude = conviction.
4. **Multi-day forecasts** via matrix powers; the conditional edge decays to the
   stationary distribution, so long-horizon forecasts carry no signal.
5. **Hidden Markov mode (optional).** Fit an HMM with no hand-made labels and
   report agreement with the threshold labels — agreement is the green light.

## The three fixes (this is what makes it 2.0)

- **FIX 1 — stride sampling.** Overlapping 20-day windows share 19 days and fake
  persistence on the diagonal. The matrix is built from NON-overlapping windows
  (stride = window). Both matrices are shown side by side with a warning that
  only the stride-sampled one is honest.
- **FIX 2 — label verification.** The state mapping (0=Sideways, 1=Bull, 2=Bear)
  is checked against the data — Bull days must carry the highest returns, Bear
  the lowest — plus famous bull/crash periods when the history covers them. A
  mislabelled matrix is never shown.
- **FIX 3 — two explicit modes.** FILTER (default): the regime gates a strategy —
  long only above +entry, short below -entry, flat in chop; your strategy stays
  yours, Markov decides *when* it may act. STANDALONE: trade the differential
  directly, size scaled to |signal| and hard-capped.

## Outputs

Label-verification result, both transition matrices with persistence diagonals,
the stationary distribution, the signal decay by horizon, walk-forward metrics
(legacy vs fixed, both modes), an equity-curve image, and the caveat:
*"Backtests flatter. The fixed matrix shows uglier, truer numbers — those are
the only ones worth trading."*

## Dependencies

`uv`-managed env with `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `yfinance`,
and optional `hmmlearn`. No keys, no accounts; the only network call is
`yfinance` -> Yahoo Finance. Not financial advice; backtests are historical.

## TradingView companion

`tradingview/markov_regime.pine` renders the regime ribbon, transition matrix and
stationary distribution live on a chart (label-verified — FIX 2 applied).
