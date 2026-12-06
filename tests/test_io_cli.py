import csv
import math

import pytest

from prism.__main__ import main
from prism.io_csv import read_market_csv, write_market_csv
from prism.market import MarketConfig, generate_universe


def test_csv_round_trip(tmp_path):
    uni = generate_universe(MarketConfig(seed=3, n_issuers=40))
    write_market_csv(uni, tmp_path / "m.csv")
    bonds, prices = read_market_csv(tmp_path / "m.csv")
    assert [b.bond_id for b in bonds] == [b.bond_id for b in uni.bonds]
    assert bonds == uni.bonds
    for p, q in zip(prices, uni.observed_clean):
        assert (math.isnan(p) and math.isnan(q)) or p == pytest.approx(q, abs=1e-6)


def test_cli_sample_then_value(tmp_path):
    assert main(["sample", "--seed", "4", "--out", str(tmp_path)]) == 0
    out = tmp_path / "vals.csv"
    assert main(["value", "--market", str(tmp_path / "market.csv"), "--out", str(out)]) == 0
    rows = list(csv.DictReader(out.open()))
    assert rows and all(float(r["price_lo_90"]) <= float(r["clean_price"]) <= float(r["price_hi_90"]) for r in rows)


def test_cli_demo_writes_transcript_and_chart(tmp_path):
    assert main(["demo", "--seed", "5", "--pause", "0", "--out", str(tmp_path)]) == 0
    text = (tmp_path / "demo.txt").read_text(encoding="utf-8")
    assert "Demo complete" in text and "90% ranges contained" in text
    assert (tmp_path / "demo_intervals.png").stat().st_size > 10_000


def test_malformed_csv_reports_line(tmp_path):
    uni = generate_universe(MarketConfig(seed=3, n_issuers=10))
    path = tmp_path / "m.csv"
    write_market_csv(uni, path)
    lines = path.read_text().splitlines()
    lines[2] = lines[2].replace(",AA", ",XX", 1) if ",AA" in lines[2] else lines[2].replace(",A", ",XX", 1)
    path.write_text("\n".join(lines))
    with pytest.raises(ValueError, match=r"m\.csv:3"):
        read_market_csv(path)
