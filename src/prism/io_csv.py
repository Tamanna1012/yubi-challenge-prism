"""CSV boundary: term sheets + optional observed clean price per row."""
from __future__ import annotations

import csv
import math
from datetime import date
from pathlib import Path

from .bond import Bond
from .engine import Valuation
from .market import Universe

FIELDS = ["bond_id", "issuer", "sector", "rating", "coupon", "issue_date", "maturity", "freq",
          "day_count", "issue_size_cr", "subordinated", "clean_price"]


def write_market_csv(uni: Universe, path: Path, truth_path: Path | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for b, p in zip(uni.bonds, uni.observed_clean):
            w.writerow([b.bond_id, b.issuer, b.sector, b.rating, f"{b.coupon:.6f}", b.issue_date.isoformat(),
                        b.maturity.isoformat(), b.freq, b.day_count.value, b.issue_size_cr,
                        int(b.subordinated), "" if math.isnan(p) else f"{p:.6f}"])
    if truth_path is not None:
        with truth_path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["bond_id", "true_spread_bps", "true_clean_price"])
            for b, s, p in zip(uni.bonds, uni.true_spread_bps, uni.true_clean):
                w.writerow([b.bond_id, f"{s:.4f}", f"{p:.6f}"])


def read_market_csv(path: Path) -> tuple[list[Bond], list[float]]:
    """Rows with a blank ``clean_price`` are the illiquid bonds to be valued."""
    bonds, prices = [], []
    with Path(path).open(newline="") as f:
        reader = csv.DictReader(f)
        missing = set(FIELDS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"market file missing columns: {sorted(missing)}")
        for line, row in enumerate(reader, start=2):
            try:
                bonds.append(Bond(
                    bond_id=row["bond_id"], issuer=row["issuer"], sector=row["sector"], rating=row["rating"],
                    coupon=float(row["coupon"]), issue_date=date.fromisoformat(row["issue_date"]),
                    maturity=date.fromisoformat(row["maturity"]), freq=int(row["freq"]),
                    day_count=row["day_count"], issue_size_cr=float(row["issue_size_cr"]),
                    subordinated=row["subordinated"].strip() in ("1", "true", "True"),
                ))
            except (ValueError, KeyError) as exc:
                raise ValueError(f"{path}:{line}: {exc}") from exc
            cp = row["clean_price"].strip()
            prices.append(float(cp) if cp else math.nan)
    return bonds, prices


def write_valuations_csv(vals: list[Valuation], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    levels = [iv.level for iv in vals[0].intervals] if vals else []
    head = ["bond_id", "clean_price", "spread_bps", "accrued", "grade", "issuer_comps", "shift_weight"]
    for lv in levels:
        p = int(round(lv * 100))
        head += [f"price_lo_{p}", f"price_hi_{p}", f"spread_lo_{p}", f"spread_hi_{p}"]
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        for v in vals:
            row = [v.bond_id, f"{v.clean_price:.4f}", f"{v.spread_bps:.2f}", f"{v.accrued:.4f}", v.grade,
                   v.issuer_comps, f"{v.shift_weight:.3f}"]
            for iv in v.intervals:
                row += [f"{iv.price_lo:.4f}", f"{iv.price_hi:.4f}", f"{iv.spread_lo_bps:.2f}",
                        f"{iv.spread_hi_bps:.2f}" if iv.bounded else "inf"]
            w.writerow(row)
