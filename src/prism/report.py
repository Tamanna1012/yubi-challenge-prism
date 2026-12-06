"""Benchmark aggregation, Markdown report and charts."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .evaluate import CURVE_LEVELS, wilson

SUMMARY_KEYS = [
    ("mae_bps", "Spread MAE, PRISM (bps)"),
    ("mae_bps_no_issuer", "Spread MAE, no issuer pooling (bps)"),
    ("mae_bps_matrix", "Spread MAE, matrix pricing baseline (bps)"),
    ("mae_price", "Clean-price MAE (per 100 face)"),
    ("price_cov90", "Empirical coverage of 90% price interval"),
    ("median_width90_bps", "Median 90% interval width (bps)"),
    ("winkler90_bps", "Winkler interval score @90% (bps, lower=better)"),
    ("unbounded90_frac", "Share of 90% intervals left unbounded"),
    ("cal_ess", "Calibration effective sample size"),
    ("fit_seconds", "Fit time (s)"),
    ("batch_bonds_per_sec", "Batch valuation throughput (bonds/s)"),
    ("latency_ms_p50", "Single-bond latency p50 (ms)"),
    ("latency_ms_p99", "Single-bond latency p99 (ms)"),
]


def aggregate(results: list[dict]) -> dict:
    out = {}
    for regime in sorted({r["regime"] for r in results}):
        rs = [r for r in results if r["regime"] == regime]
        agg = {}
        for k, _ in SUMMARY_KEYS:
            vals = [r[k] for r in rs if k in r and math.isfinite(r[k])]
            if vals:
                agg[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
        for key in ("coverage_weighted", "coverage_unweighted"):
            agg[key] = {str(lv): float(np.mean([r[key][lv] for r in rs])) for lv in CURVE_LEVELS.tolist()}
        agg["n_runs"] = len(rs)
        agg["n_illiquid_per_run"] = float(np.mean([r["n_illiquid"] for r in rs]))
        hits, n = sum(r["cov90_hits"] for r in rs), sum(r["n_illiquid"] for r in rs)
        agg["cov90_pooled"] = {"hits": hits, "n": n, "rate": hits / n, "ci95": wilson(hits, n)}
        groups = {}
        for r in rs:
            for g, (h, m) in r["cov90_by_rating"].items():
                gh, gm = groups.get(g, (0, 0))
                groups[g] = (gh + h, gm + m)
        agg["cov90_by_rating"] = {g: {"hits": h, "n": m, "rate": h / m if m else float("nan"),
                                      "ci95": wilson(h, m)} for g, (h, m) in groups.items()}
        out[regime] = agg
    return out


def _pct_ci(d) -> str:
    lo, hi = d["ci95"]
    return f"{d['rate']:.1%} [{lo:.1%}, {hi:.1%}] (n={d['n']})"


def write_markdown(agg: dict, path: Path, seeds: list[int], backtest: dict | None = None) -> None:
    lines = ["# PRISM benchmark report", "",
             f"Seeds: {seeds}. Every seed is a fresh, out-of-sample synthetic market; "
             "metrics are computed on the **illiquid** bonds only, against the simulator's ground truth.", ""]
    regimes = list(agg)
    lines.append("| Metric | " + " | ".join(regimes) + " |")
    lines.append("|---|" + "---|" * len(regimes))
    for k, label in SUMMARY_KEYS:
        cells = []
        for rg in regimes:
            m = agg[rg].get(k)
            cells.append("n/a" if m is None else f"{m['mean']:.3f} ± {m['std']:.3f}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", "## Calibration (nominal vs empirical coverage, illiquid bonds)", "",
              "| Nominal | " + " | ".join(f"{rg} weighted | {rg} unweighted" for rg in regimes) + " |",
              "|---|" + "---|---|" * len(regimes)]
    for lv in (0.5, 0.8, 0.9, 0.95):
        cells = []
        for rg in regimes:
            cells += [f"{agg[rg]['coverage_weighted'][str(lv)]:.3f}", f"{agg[rg]['coverage_unweighted'][str(lv)]:.3f}"]
        lines.append(f"| {lv:.2f} | " + " | ".join(cells) + " |")
    lines += ["", "## 90% coverage with 95% Wilson confidence interval (pooled over seeds)", "",
              "| Group | " + " | ".join(regimes) + " |", "|---|" + "---|" * len(regimes),
              "| All illiquid bonds | " + " | ".join(_pct_ci(agg[rg]["cov90_pooled"]) for rg in regimes) + " |"]
    for g in agg[regimes[0]]["cov90_by_rating"]:
        lines.append(f"| {g} | " + " | ".join(_pct_ci(agg[rg]["cov90_by_rating"][g]) for rg in regimes) + " |")
    if backtest:
        lines += ["", "## Backtest on observed marks only (no ground truth needed; runs on real data)", "",
                  f"{backtest['n_splits']} random splits, 20% of traded bonds hidden each time, "
                  f"{backtest['n_scored']} hidden marks scored. Price MAE {backtest['mae_price']:.3f}, "
                  f"spread MAE {backtest['mae_bps']:.1f} bp.", "",
                  "| Nominal | Coverage of hidden marks | 95% Wilson CI |", "|---|---|---|"]
        for lv, c in backtest["coverage"].items():
            lo, hi = backtest["coverage_ci95"][lv]
            lines.append(f"| {float(lv):.2f} | {c:.1%} | [{lo:.1%}, {hi:.1%}] |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_charts(agg: dict, out_dir: Path) -> list[Path]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:  # charts are optional; numbers are always written
        return []
    paths = []
    ink, muted, grid = "#1f2937", "#6b7280", "#e5e7eb"
    colors = {"normal": "#2563eb", "stress": "#dc2626"}
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": muted, "axes.labelcolor": ink,
                         "xtick.color": muted, "ytick.color": muted})

    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=150)
    ax.plot([0, 1], [0, 1], color=muted, lw=1, ls="--", label="perfect calibration")
    for rg, a in agg.items():
        x = CURVE_LEVELS
        ax.plot(x, [a["coverage_weighted"][str(v)] for v in x], color=colors.get(rg, ink), lw=2.2,
                marker="o", ms=3.5, label=f"{rg}: weighted conformal")
        ax.plot(x, [a["coverage_unweighted"][str(v)] for v in x], color=colors.get(rg, ink), lw=1.2,
                ls=":", label=f"{rg}: unweighted split conformal")
    ax.set(xlim=(0.05, 1), ylim=(0.05, 1), xlabel="Nominal coverage (1 - alpha)",
           ylabel="Empirical coverage on illiquid bonds", title="Calibration of PRISM confidence intervals")
    ax.grid(color=grid, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    p = out_dir / "calibration.png"
    fig.savefig(p)
    plt.close(fig)
    paths.append(p)

    fig, ax = plt.subplots(figsize=(6.6, 3.8), dpi=150)
    labels = ["Matrix pricing\n(industry baseline)", "GBM structural\nmodel", "PRISM\n(+ issuer pooling)"]
    keys = ["mae_bps_matrix", "mae_bps_no_issuer", "mae_bps"]
    width = 0.38
    for j, (rg, a) in enumerate(agg.items()):
        vals = [a[k]["mean"] for k in keys]
        errs = [a[k]["std"] for k in keys]
        xs = np.arange(3) + (j - (len(agg) - 1) / 2) * width
        bars = ax.bar(xs, vals, width, yerr=errs, color=colors.get(rg, ink), alpha=0.9, label=rg,
                      error_kw={"elinewidth": 1, "ecolor": ink})
        for b, v, e in zip(bars, vals, errs):
            ax.text(b.get_x() + b.get_width() / 2, v + e + max(vals) * 0.02, f"{v:.0f}", ha="center",
                    va="bottom", fontsize=8.5, color=ink)
    ax.set_xticks(np.arange(3), labels)
    ax.set_ylabel("Spread MAE on illiquid bonds (bps)")
    ax.set_title("Point-estimate accuracy (lower is better)")
    ax.grid(axis="y", color=grid, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, title="regime")
    fig.tight_layout()
    p = out_dir / "accuracy.png"
    fig.savefig(p)
    plt.close(fig)
    paths.append(p)
    return paths


def write_json(obj, path: Path) -> None:
    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [clean(v) for v in o]
        if isinstance(o, float) and not math.isfinite(o):
            return None
        return o
    path.write_text(json.dumps(clean(obj), indent=2), encoding="utf-8")
