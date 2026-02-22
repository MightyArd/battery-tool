
from __future__ import annotations

import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import argparse
import pandas as pd

from battery_model.builder import TypicalYearConfig, build_typical_year

def main():
    ap = argparse.ArgumentParser(description="Build a 5-minute typical year using slot-based averaging (Option A).")
    ap.add_argument("--prices", required=True, help="Parquet with timestamp, spot_price_kwh (5-min).")
    ap.add_argument("--truth", required=True, help="Parquet with timestamp, ev_kwh, load_non_ev_kwh (5-min).")
    ap.add_argument("--price_years", type=int, default=1, help="Number of years to average prices over (1-5). Default 1.")
    ap.add_argument("--ev_months", type=int, default=4, help="Number of months to average EV over (1-12). Default 4.")
    ap.add_argument("--non_ev_years", type=int, default=1, help="Number of years to average non-EV load over (1-5). Default 1.")
    ap.add_argument("--include_dow", type=int, default=1, help="Include day-of-week in slot key (1/0). Default 1.")
    ap.add_argument("--canonical_year", type=int, default=2021, help="Canonical (non-leap) year to emit. Default 2021.")
    ap.add_argument("--out", default="data/typical_year_5min.parquet", help="Output parquet path.")
    args = ap.parse_args()

    if not (1 <= args.price_years <= 5): raise ValueError("price_years must be 1..5")
    if not (1 <= args.ev_months <= 12): raise ValueError("ev_months must be 1..12")
    if not (1 <= args.non_ev_years <= 5): raise ValueError("non_ev_years must be 1..5")

    prices = pd.read_parquet(args.prices)
    truth = pd.read_parquet(args.truth)

    cfg = TypicalYearConfig(
        price_years=args.price_years,
        ev_months=args.ev_months,
        non_ev_years=args.non_ev_years,
        include_dow=bool(args.include_dow),
        canonical_year=args.canonical_year
    )

    out = build_typical_year(prices, truth, cfg)
    out.to_parquet(args.out, index=False)
    print("Wrote:", args.out)
    print("Rows:", len(out))
    print(out.head())
    print(out.describe())

if __name__ == "__main__":
    main()
