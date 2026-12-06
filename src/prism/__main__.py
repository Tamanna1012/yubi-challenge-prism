"""PRISM command line.

  python -m prism run       [--seeds 0 1 2 3 4] [--out output]   end-to-end benchmark (default)
  python -m prism sample    [--seed 42] [--out data/sample]   write a sample market CSV
  python -m prism value     --market FILE [--out FILE]        value the blank-price rows of FILE
  python -m prism demo      [--seed 2026] [--pause 0.3]       guided walkthrough, truth revealed
  python -m prism backtest  --market FILE [--splits 5]        hide traded bonds, score vs their marks
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np

from .curve import NelsonSiegel
from .engine import EngineConfig, ValuationEngine
from .evaluate import backtest_observed, run_experiment
from .io_csv import read_market_csv, write_market_csv, write_valuations_csv
from .market import MarketConfig, generate_universe
from .report import aggregate, write_charts, write_json, write_markdown


def cmd_run(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    results = []
    for regime in args.regimes:
        for s in args.seeds:
            r = run_experiment(s, regime, timing=(s == args.seeds[0]))
            results.append(r)
            print(f"[{regime:>6} seed={s}] illiquid={r['n_illiquid']:4d}  MAE={r['mae_bps']:6.1f}bp "
                  f"(matrix {r['mae_bps_matrix']:6.1f}bp)  cov90={r['price_cov90']:.3f}  "
                  f"width90={r['median_width90_bps']:6.1f}bp", flush=True)
    agg = aggregate(results)

    uni = generate_universe(MarketConfig(seed=42))
    write_market_csv(uni, out / "sample_market.csv", out / "sample_truth.csv")
    bonds, prices = read_market_csv(out / "sample_market.csv")
    vals = _value(bonds, prices, uni.settle)
    write_valuations_csv(vals, out / "sample_valuations.csv")
    print("[backtest] hiding 20% of traded bonds, 3 splits, scoring against hidden marks ...", flush=True)
    bt = backtest_observed(bonds, prices, uni.settle, NelsonSiegel(), n_splits=3)

    write_json({"runs": results, "summary": agg, "backtest_observed": bt}, out / "report.json")
    write_markdown(agg, out / "REPORT.md", list(args.seeds), bt)
    charts = write_charts(agg, out)

    print("\n" + (out / "REPORT.md").read_text(encoding="utf-8"))
    print(f"artifacts: {', '.join(str(p) for p in [out / 'report.json', out / 'REPORT.md', *charts])}")
    print(f"total wall time: {time.perf_counter() - t0:.1f}s")
    return 0


def _value(bonds, prices, settle):
    prices = np.asarray(prices, dtype=float)
    have = ~np.isnan(prices)
    liquid = [b for b, h in zip(bonds, have) if h]
    targets = [b for b, h in zip(bonds, have) if not h]
    eng = ValuationEngine(NelsonSiegel(), settle, EngineConfig()).fit(liquid, prices[have], inventory=bonds)
    for bid, why in eng.quarantined_:
        print(f"quarantined {bid}: {why}", file=sys.stderr)
    return eng.value(targets)


def cmd_sample(args) -> int:
    uni = generate_universe(MarketConfig(seed=args.seed))
    out = Path(args.out)
    write_market_csv(uni, out / "market.csv", out / "truth.csv")
    print(f"wrote {out / 'market.csv'} ({len(uni.bonds)} bonds, {int(uni.liquid.sum())} with prices)")
    return 0


def cmd_value(args) -> int:
    bonds, prices = read_market_csv(Path(args.market))
    vals = _value(bonds, prices, date.fromisoformat(args.settle))
    write_valuations_csv(vals, Path(args.out))
    print(f"valued {len(vals)} illiquid bonds -> {args.out}")
    return 0


def cmd_backtest(args) -> int:
    bonds, prices = read_market_csv(Path(args.market))
    bt = backtest_observed(bonds, prices, date.fromisoformat(args.settle), NelsonSiegel(), n_splits=args.splits)
    print(f"scored {bt['n_scored']} hidden marks over {bt['n_splits']} splits: "
          f"price MAE {bt['mae_price']:.3f}, spread MAE {bt['mae_bps']:.1f} bp")
    for lv, c in bt["coverage"].items():
        lo, hi = bt["coverage_ci95"][lv]
        print(f"  {float(lv):.0%} interval covered {c:.1%} of hidden marks  (95% CI {lo:.1%} to {hi:.1%})")
    return 0


def cmd_demo(args) -> int:
    from .demo import run_demo
    run_demo(Path(args.out), seed=args.seed, pause=args.pause)
    print(f"saved {Path(args.out) / 'demo.txt'} and {Path(args.out) / 'demo_intervals.png'}")
    return 0


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="prism", description="Conformally calibrated valuation of illiquid bonds")
    sub = ap.add_subparsers(dest="cmd")
    r = sub.add_parser("run", help="end-to-end benchmark on fresh synthetic markets")
    r.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    r.add_argument("--regimes", nargs="+", default=["normal", "stress"], choices=["normal", "stress"])
    r.add_argument("--out", default="output")
    s = sub.add_parser("sample", help="write a sample market CSV")
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--out", default="data/sample")
    v = sub.add_parser("value", help="value blank-price rows of a market CSV")
    v.add_argument("--market", required=True)
    v.add_argument("--out", default="output/valuations.csv")
    v.add_argument("--settle", default="2026-12-04")
    d = sub.add_parser("demo", help="guided walkthrough with the hidden truth revealed")
    d.add_argument("--seed", type=int, default=2026)
    d.add_argument("--out", default="output")
    d.add_argument("--pause", type=float, default=0.3, help="seconds between lines (0 = instant)")
    bt = sub.add_parser("backtest", help="validate on observed marks only (works on real data)")
    bt.add_argument("--market", required=True)
    bt.add_argument("--splits", type=int, default=5)
    bt.add_argument("--settle", default="2026-12-04")
    args = ap.parse_args(argv)
    if args.cmd is None:
        args = ap.parse_args(["run", *(argv or [])])
    return {"run": cmd_run, "sample": cmd_sample, "value": cmd_value, "demo": cmd_demo,
            "backtest": cmd_backtest}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
