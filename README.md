# Markov 2.0 — Hedge Fund Method (corrected)

An observable Markov regime model for any ticker, packaged as a Claude Code
skill. Same core as the original method — **states → transition matrix →
stickiness → signal** — with three documented flaws fixed.

> **Not financial advice.** Backtests are historical and flatter reality. This is
> a research/education tool. Past performance does not predict future returns.

## The three fixes (what makes it 2.0)

| # | Flaw in the original | Fix here |
|---|----------------------|----------|
| **1** | Overlapping rolling windows share `window-1` days, faking persistence on the diagonal. | **Stride sampling** — build the matrix from non-overlapping windows (stride = window). Both matrices are shown side by side; only the stride-sampled one is honest. |
| **2** | A display once shipped with Bull/Bear swapped. | **Label verification** — the mapping `0=Sideways, 1=Bull, 2=Bear` is checked against the data (and famous bull/crash periods) before any matrix is shown. |
| **3** | Ambiguous about how the signal is traded. | **Two explicit modes** — `filter` (regime gates your strategy) and `standalone` (trade the differential, size by conviction). |

## Install as a skill

```bash
# from this repo
ln -s "$(pwd)" ~/.claude/skills/markov-2-hedge-fund-method
# or copy:  cp -r . ~/.claude/skills/markov-2-hedge-fund-method
```

Then in any Claude Code session: *"run the markov-2-hedge-fund-method skill on SPY"*.

## Run it directly

```bash
uv run python -m markov_hedge_fund_method.run --ticker SPY --years 10
# offline demo (no network), standalone mode, enhanced states:
uv run python -m markov_hedge_fund_method.run --synthetic --mode standalone --enhanced
```

| Flag | Default | Meaning |
|------|---------|---------|
| `--ticker` | `SPY` | Any yfinance ticker (`AAPL`, `BTC-USD`, …) |
| `--years` | `10` | Years of daily history |
| `--window` | `20` | Rolling-return window (bars) |
| `--threshold` | `0.05` | Bull/Bear label threshold |
| `--stride` | `20` | Non-overlapping sample stride (FIX 1) |
| `--mode` | `filter` | `filter` or `standalone` (FIX 3) |
| `--entry` | `0.05` | FILTER conviction gate |
| `--gain` / `--cap` | `2.0` / `1.0` | STANDALONE leverage / position cap |
| `--no-short` | off | FILTER longs only |
| `--enhanced` | off | Add volatility/volume states (KMeans) |
| `--no-hmm` | off | Skip the HMM agreement check |
| `--synthetic` | off | Use a synthetic series (no network) |

## What it prints

1. **Label verification** (FIX 2) — intrinsic ordering + historical spot checks.
2. **Both transition matrices** (FIX 1) — legacy vs stride-sampled, with the
   persistence diagonal and an honesty warning.
3. **Stationary distribution** and the **signal decay** by horizon.
4. **Walk-forward backtest** (FIX 3) — win rate, profit factor, Sharpe, max
   drawdown; legacy vs fixed, both modes; plus an equity-curve image.
5. The caveat: *"Backtests flatter. The fixed matrix shows uglier, truer numbers
   — those are the only ones worth trading."*

## Layout

```
markov_hedge_fund_method/
  regime.py          states + label verification (FIX 2)
  matrix.py          overlapping vs stride-sampled matrices (FIX 1), stationary, signal
  backtest.py        walk-forward, FILTER/STANDALONE modes (FIX 3)
  enhanced_states.py optional vol/volume states (KMeans)
  hmm_extension.py   optional Hidden Markov mode + agreement check
  run.py             CLI / demo
tradingview/
  markov_regime.pine live chart companion (label-verified)
tests/
  test_regime.py     correctness checks (run: uv run pytest)
```

**Framework:** Roan (@RohOnChain). Packaged and corrected as a Claude Code skill.
