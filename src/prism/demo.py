"""Guided walkthrough: value bonds that never traded, then reveal the hidden truth."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .engine import ValuationEngine
from .market import MarketConfig, generate_universe

SHOWCASE = (0, 40, 90, 150, 220, 300, 410, 520)


def run_demo(out_dir: Path, seed: int = 2026, pause: float = 0.0) -> list[str]:
    """Print the walkthrough, save it to ``out_dir/demo.txt`` and draw ``demo_intervals.png``."""
    lines: list[str] = []

    def say(msg: str = "") -> None:
        print(msg, flush=True)
        lines.append(msg)
        if pause:
            time.sleep(pause)

    out_dir.mkdir(parents=True, exist_ok=True)
    say("=== PRISM live demo: valuing bonds that never trade ===")
    say()
    uni = generate_universe(MarketConfig(seed=seed))
    liq, ill = uni.liquid_idx, uni.illiquid_idx
    n_issuers = len({b.issuer for b in uni.bonds})
    say(f"Step 1  Market loaded: {len(uni.bonds)} bonds from {n_issuers} issuers (seed {seed})")
    say(f"        {len(liq)} traded today (have a price) | {len(ill)} did NOT trade (need a price)")
    say()
    say("Step 2  Learning from the traded bonds ...")
    t = time.perf_counter()
    eng = ValuationEngine(uni.curve, uni.settle).fit(
        [uni.bonds[i] for i in liq], uni.observed_clean[liq], inventory=uni.bonds)
    say(f"        done in {time.perf_counter() - t:.1f}s  (train {eng.n_train_}, calibration {eng.n_cal_})")
    say()
    say("Step 3  Pricing bonds that never traded (true price hidden from the engine):")
    say()
    pick = [ill[k] for k in SHOWCASE if k < len(ill)]
    vals = eng.value([uni.bonds[i] for i in pick])
    say(f"{'Bond':<12}{'Rating':<7}{'Sector':<15}{'Yrs':>5} | {'PRISM price':>11} {'90% range':>17} "
        f"| {'TRUE':>7}  in range?")
    say("-" * 92)
    for i, v in zip(pick, vals):
        b = uni.bonds[i]
        iv = v.interval(0.9)
        yrs = (b.maturity - uni.settle).days / 365
        ok = "YES" if iv.price_lo <= uni.true_clean[i] <= iv.price_hi else "no"
        say(f"{b.bond_id:<12}{b.rating:<7}{b.sector:<15}{yrs:5.1f} | {v.clean_price:11.2f} "
            f"[{iv.price_lo:7.2f},{iv.price_hi:7.2f}] | {uni.true_clean[i]:7.2f}  {ok}")
    say()
    say("Step 4  Scoring ALL untraded bonds against the hidden truth ...")
    all_bonds = [uni.bonds[i] for i in ill]
    t = time.perf_counter()
    allv = eng.value(all_bonds)
    elapsed = time.perf_counter() - t
    truth = uni.true_clean[ill]
    for lv in (0.8, 0.9, 0.95):
        hit = int(sum(v.interval(lv).price_lo <= p <= v.interval(lv).price_hi for v, p in zip(allv, truth)))
        say(f"        {int(lv * 100)}% ranges contained the true price for {hit}/{len(ill)} bonds = {hit / len(ill):.1%}")
    err = np.abs(np.array([v.clean_price for v in allv]) - truth)
    say(f"        Median price error: {np.median(err):.2f} per 100 face")
    grades = {g: sum(v.grade == g for v in allv) for g in "ABC"}
    say(f"        Confidence grades: A={grades['A']}  B={grades['B']}  C={grades['C']}")
    say()
    say(f"        Speed: {len(ill)} bonds priced in {elapsed:.2f}s")
    say()
    say("=== Demo complete ===")

    (out_dir / "demo.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _chart(uni, ill, allv, out_dir / "demo_intervals.png")
    return lines


def _chart(uni, ill, vals, path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    rng = np.random.default_rng(0)
    k = rng.choice(len(ill), 30, replace=False)
    rows = []
    for j in k:
        v, i = vals[j], ill[j]
        iv = v.interval(0.9)
        if not iv.bounded:
            continue
        p = v.clean_price
        rows.append((uni.bonds[i], (iv.price_lo - p) / p * 100, (iv.price_hi - p) / p * 100,
                     (uni.true_clean[i] - p) / p * 100))
    rows.sort(key=lambda r: r[2] - r[1])
    ink, muted, grid, band = "#1f2937", "#6b7280", "#e5e7eb", "#bfdbfe"
    fig, ax = plt.subplots(figsize=(7.2, 7.6), dpi=150)
    for y, (b, lo, hi, tr) in enumerate(rows):
        ax.plot([lo, hi], [y, y], color=band, lw=7, solid_capstyle="round", zorder=1)
        ax.plot([0], [y], marker="|", color="#2563eb", ms=12, mew=2, zorder=2)
        inside = lo <= tr <= hi
        ax.plot([tr], [y], marker="o", ms=6, zorder=3,
                color="#16a34a" if inside else "#dc2626", mec="white", mew=0.8)
    ax.set_yticks(range(len(rows)), [f"{b.bond_id}  {b.rating}" for b, *_ in rows], fontsize=7.5, color=ink)
    ax.axvline(0, color=muted, lw=0.8, ls="--", zorder=0)
    ax.set_xlabel("Price relative to PRISM estimate (%)", color=ink)
    hits = sum(lo <= tr <= hi for _, lo, hi, tr in rows)
    ax.set_title(f"30 random untraded bonds: 90% ranges vs hidden true price ({hits}/{len(rows)} inside)",
                 fontsize=10, color=ink)
    ax.grid(axis="x", color=grid, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    from matplotlib.lines import Line2D
    ax.legend(handles=[
        Line2D([], [], color=band, lw=7, label="PRISM 90% range"),
        Line2D([], [], color="#2563eb", marker="|", ls="", ms=12, mew=2, label="PRISM price"),
        Line2D([], [], color="#16a34a", marker="o", ls="", label="true price (inside)"),
        Line2D([], [], color="#dc2626", marker="o", ls="", label="true price (outside)"),
    ], frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
