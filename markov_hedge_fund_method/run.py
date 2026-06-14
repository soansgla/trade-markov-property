"""CLI entry point — the honest demo.

    fetch/generate -> label -> verify (FIX 2) -> matrices (FIX 1) ->
    stationary -> signal -> multi-day decay -> walk-forward (FIX 3, with
    before-fix vs after-fix) -> equity image -> caveat.

Examples:
    python -m markov_hedge_fund_method.run --ticker SPY --years 10
    python -m markov_hedge_fund_method.run --synthetic --mode standalone --enhanced
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

from .regime import (
    SIDEWAYS, BULL, BEAR, STATE_NAMES, STATE_ABBR,
    label_regimes, label_report,
)
from .matrix import (
    build_matrix_overlapping, build_matrix_strided,
    stationary_distribution, n_step, signal_from_matrix, persistence,
)
from .backtest import compare_before_after, walk_forward


# --- data ----------------------------------------------------------------------

def fetch_live(ticker: str, years: int) -> pd.DataFrame:
    """Fetch daily OHLCV via yfinance (lazy import)."""
    import yfinance as yf

    end = pd.Timestamp.now().normalize()
    start = end - pd.DateOffset(years=years)
    df = yf.download(
        ticker, start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"),
        progress=False, auto_adjust=True,
    )
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


def synthetic_ohlcv(years: int = 10, seed: int = 7) -> pd.DataFrame:
    """Regime-switching OHLCV with REAL persistence baked in via a sticky hidden
    driver — exactly the structure that makes overlapping windows lie."""
    rng = np.random.default_rng(seed)
    n = int(years * 252)
    drift = {SIDEWAYS: 0.0, BULL: 0.0007, BEAR: -0.0009}
    vol = {SIDEWAYS: 0.008, BULL: 0.010, BEAR: 0.016}
    sticky = np.array([
        [0.970, 0.015, 0.015],
        [0.020, 0.970, 0.010],
        [0.020, 0.010, 0.970],
    ])
    s, rets = SIDEWAYS, np.empty(n)
    for i in range(n):
        rets[i] = rng.normal(drift[s], vol[s])
        s = int(rng.choice(3, p=sticky[s]))
    close = 100.0 * np.cumprod(1.0 + rets)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    openp = np.concatenate([[close[0]], close[:-1]])
    wick = np.abs(rng.normal(0, 0.004, n)) * close
    high = np.maximum(openp, close) + wick
    low = np.minimum(openp, close) - wick
    volume = rng.lognormal(15, 0.3, n) * (1 + 2.5 * np.abs(rets))
    return pd.DataFrame(
        {"Open": openp, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=idx,
    )


# --- formatting ----------------------------------------------------------------

def fmt_matrix(P: np.ndarray, title: str) -> str:
    head = "             " + "".join(f"{a:>9s}" for a in STATE_ABBR)
    lines = [f"  {title}", head]
    for i, a in enumerate(STATE_ABBR):
        row = "".join(f"{P[i, j] * 100:8.1f}%" for j in range(3))
        lines.append(f"   {a:>6s}   {row}")
    return "\n".join(lines)


def fmt_metrics(m: dict, label: str) -> str:
    if not m.get("ok"):
        return f"  {label:<26s} insufficient data ({m.get('n')} bars)"
    pf = m["profit_factor"]
    pf_s = "inf" if pf == float("inf") else f"{pf:.2f}"
    return (
        f"  {label:<26s} win {m['win_rate']*100:5.1f}%  "
        f"PF {pf_s:>5s}  Sharpe {m['sharpe']:5.2f}  "
        f"maxDD {m['max_drawdown']*100:6.1f}%  "
        f"ret {m['total_return']*100:7.1f}%  exp {m['exposure']*100:4.0f}%"
    )


def make_plot(before, after, close, path, mode) -> str | None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(after["dates"], after["equity"], color="#2E7D32", lw=1.9,
            label=f"Markov 2.0 ({mode}, stride-fixed)")
    ax.plot(before["dates"], before["equity"], color="#C62828", lw=1.2, alpha=0.85,
            label="Legacy (overlapping windows)")
    bh = close.reindex(after["dates"]).pct_change().fillna(0).add(1.0).cumprod()
    ax.plot(after["dates"], bh.to_numpy(), color="#607D8B", lw=1.0, ls="--",
            alpha=0.8, label="Buy & hold")
    ax.axhline(1.0, color="black", lw=0.6, alpha=0.3)
    ax.set_title(f"Walk-forward equity — {mode} mode")
    ax.set_ylabel("Equity (x starting capital)")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


# --- main ----------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="markov-2-hedge-fund-method")
    p.add_argument("--ticker", default="SPY")
    p.add_argument("--years", type=int, default=10)
    p.add_argument("--window", type=int, default=20, help="Rolling-return window (bars)")
    p.add_argument("--threshold", type=float, default=0.05, help="Bull/Bear label threshold")
    p.add_argument("--stride", type=int, default=20, help="Stride for non-overlapping sampling (FIX 1)")
    p.add_argument("--mode", choices=["filter", "standalone"], default="filter")
    p.add_argument("--entry", type=float, default=0.05, help="FILTER mode conviction gate")
    p.add_argument("--gain", type=float, default=2.0, help="STANDALONE leverage on |signal|")
    p.add_argument("--cap", type=float, default=1.0, help="STANDALONE position cap")
    p.add_argument("--no-short", action="store_true", help="FILTER mode: longs only")
    p.add_argument("--enhanced", action="store_true", help="Add enhanced (vol/volume) states")
    p.add_argument("--no-hmm", action="store_true", help="Skip the HMM agreement check")
    p.add_argument("--synthetic", action="store_true", help="Use a synthetic series (no network)")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--plot", default="demo_output/equity_curve.png")
    p.add_argument("--no-plot", action="store_true")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    print(f"\nMarkov 2.0 — Hedge Fund Method (corrected)")
    print(f"  ticker={args.ticker} years={args.years} window={args.window} "
          f"threshold={args.threshold:+.0%} stride={args.stride} mode={args.mode}")

    # --- data ---
    if args.synthetic:
        print("  data: synthetic regime-switching series (offline)")
        df = synthetic_ohlcv(args.years, args.seed)
    else:
        print(f"  data: fetching {args.ticker} from Yahoo Finance...")
        try:
            df = fetch_live(args.ticker, args.years)
            if df.empty:
                raise RuntimeError("empty frame")
        except Exception as exc:  # noqa: BLE001
            print(f"  ! live fetch failed ({exc}); falling back to synthetic series.")
            df = synthetic_ohlcv(args.years, args.seed)
            args.synthetic = True

    close = df["Close"].dropna()
    print(f"  {len(close)} bars | {close.index.min().date()} -> {close.index.max().date()}")

    # --- label + FIX 2 verification ---
    labels = label_regimes(close, window=args.window, threshold=args.threshold)
    report = label_report(close, labels, args.window)
    print("\n[FIX 2] Label verification")
    mr = report["intrinsic"]["mean_window_return"]
    print(f"  intrinsic ordering: "
          + ", ".join(f"{k} {v*100:+.2f}%" for k, v in mr.items())
          + f"   -> {'PASS' if report['intrinsic']['ok'] else 'FAIL'}")
    for h in report["historical"]:
        if h["status"].startswith("skipped"):
            print(f"  {h['period']}: {h['status']}")
        else:
            print(f"  {h['period']}: expected {h['expected']}, "
                  f"observed {h['observed']} -> {h['status']}")
    if not report["intrinsic"]["ok"]:
        print("  ! intrinsic label check FAILED — refusing to show a mislabelled matrix.")
        return 1

    # --- FIX 1: both matrices ---
    P_over = build_matrix_overlapping(labels)
    P_stride = build_matrix_strided(labels, args.stride)
    print("\n[FIX 1] Transition matrix — overlapping (legacy) vs stride-sampled (honest)")
    print(fmt_matrix(P_over, "Overlapping daily windows (LEGACY — inflated diagonal):"))
    print(fmt_matrix(P_stride, f"Non-overlapping, stride={args.stride} (HONEST):"))
    d_over, d_stride = persistence(P_over), persistence(P_stride)
    print("  persistence (diagonal):")
    for i, a in enumerate(STATE_ABBR):
        print(f"    {a}: legacy {d_over[i]*100:5.1f}%  ->  honest {d_stride[i]*100:5.1f}%  "
              f"(legacy over-counts by {(d_over[i]-d_stride[i])*100:+.1f} pts)")
    print("  WARNING: only the stride-sampled matrix is statistically honest; "
          "overlapping\n           windows share window-1 days and fake the diagonal.")

    # --- stationary + multi-day decay ---
    pi = stationary_distribution(P_stride)
    print("\nStationary distribution (long-run regime mix, from honest matrix):")
    print("  " + "  ".join(f"{STATE_NAMES[s]} {pi[s]*100:.1f}%" for s in (SIDEWAYS, BULL, BEAR)))

    current = int(labels.iloc[-1])
    print(f"\nCurrent state: {STATE_NAMES[current]}. Signal = P(Bull)-P(Bear) by horizon:")
    base = pi[BULL] - pi[BEAR]
    for h in (1, 5, 20, 60):
        Ph = n_step(P_stride, h)
        sig = float(Ph[current, BULL] - Ph[current, BEAR])
        print(f"   {h:>3d}-day: {sig:+.3f}   (edge over long-run {sig - base:+.3f})")
    print("  -> the conditional edge decays toward 0; long-horizon forecasts carry no signal.")

    # --- enhanced states (optional) ---
    if args.enhanced:
        from .enhanced_states import enhanced_labels
        elabels, mapping = enhanced_labels(df, window=args.window, random_state=args.seed)
        if elabels is None:
            print("\n[enhanced states] scikit-learn unavailable — skipped.")
        else:
            eP = build_matrix_strided(elabels.reindex(labels.index).dropna(), args.stride)
            print("\n[enhanced states] return + volatility + relative volume (KMeans):")
            print(fmt_matrix(eP, "Enhanced-state stride matrix:"))
            agree = (elabels.reindex(labels.index).dropna()
                     == labels.reindex(elabels.index).dropna())
            print(f"  agreement with price-only labels: {agree.mean()*100:.1f}%")

    # --- FIX 3: walk-forward, before vs after ---
    print(f"\n[FIX 3] Walk-forward backtest — {args.mode.upper()} mode "
          f"(no lookahead, matrix re-estimated each step)")
    cmp = compare_before_after(
        close, labels, mode=args.mode, stride=args.stride,
        entry=args.entry, allow_short=not args.no_short, gain=args.gain, cap=args.cap,
    )
    before, after = cmp["before"], cmp["after"]
    print(fmt_metrics(before, "legacy (overlapping):"))
    print(fmt_metrics(after, "Markov 2.0 (stride-fixed):"))

    # the other mode, for reference
    other = "standalone" if args.mode == "filter" else "filter"
    other_res = walk_forward(close, labels, mode=other, estimator="strided",
                             stride=args.stride, entry=args.entry,
                             allow_short=not args.no_short, gain=args.gain, cap=args.cap)
    print(fmt_metrics(other_res, f"(ref) {other} mode, fixed:"))

    # --- HMM agreement (optional) ---
    if not args.no_hmm:
        from .hmm_extension import fit_hmm, hmm_agreement
        returns = close.pct_change().dropna()
        model, states = fit_hmm(returns, n_components=3, random_state=args.seed)
        if model is None:
            print("\n[HMM] hmmlearn unavailable — observable model already complete.")
        else:
            ag = hmm_agreement(labels, returns, states)
            print(f"\n[HMM] learned states vs threshold labels agree "
                  f"{ag['agreement']*100:.1f}% of {ag['n']} days "
                  f"-> {'green light' if ag['agreement'] > 0.5 else 'divergence — investigate'}")

    # --- equity image ---
    img = None
    if not args.no_plot and after.get("ok"):
        img = make_plot(before, after, close, args.plot, args.mode)
        if img:
            print(f"\nEquity curve saved: {img}")

    # --- the caveat (verbatim) ---
    print("\n----------------------------------------------------------------")
    print(' "Backtests flatter. The fixed matrix shows uglier, truer numbers')
    print('  — those are the only ones worth trading."')
    if args.synthetic:
        print("  (Demo ran on a SYNTHETIC series — run with --ticker SPY on a")
        print("   machine with Yahoo access for live numbers.)")
    print("----------------------------------------------------------------\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
