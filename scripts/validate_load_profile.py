"""
validate_load_profile.py
========================
Validates the calculated household load profile in interval_truth_5min.parquet
against four independent checks:

  1. Zero-solar / zero-export days  — load must equal grid_import exactly
  2. Away period baseload           — flat 300–500 W during known-unoccupied period
  3. Daily energy conservation      — (import - export + pv) must equal load_total
  4. Solar independence             — load must not correlate with solar on sunny days

Usage:
    python validate_load_profile.py
    python validate_load_profile.py --parquet C:\\other\\path\\interval_truth_5min.parquet
    python validate_load_profile.py --plots    (saves PNG charts to same folder)

Outputs:
    Console summary with PASS / WARN / FAIL for each check
    validation_report.csv  — per-day detail for checks 1 and 3
    PNG charts (optional, with --plots flag)
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

# ─── CONFIG ──────────────────────────────────────────────────────────────────

DEFAULT_PARQUET = r"C:\dev\battery-tool\data\interval_truth_5min.parquet"

# Check 1 — zero solar / zero export days
# Source: solar_zero_and_zero_export.csv analysis (Feb 2026)
# Only dates confirmed within Jemena data range (≤ 2024-01-01)
ZERO_SOLAR_ZERO_EXPORT_DAYS = [
    "2020-12-26",
    "2021-12-19", "2021-12-20", "2021-12-21", "2021-12-22", "2021-12-23",
    "2022-04-19", "2022-05-30",
    "2022-09-13", "2022-09-14",
    "2023-02-26", "2023-02-27", "2023-02-28",
    "2023-03-01", "2023-03-02", "2023-03-03", "2023-03-04", "2023-03-05",
    "2023-03-22",
    "2023-09-20", "2023-10-03",
    "2023-10-05", "2023-10-06",
]

# Check 2 — away period (house unoccupied 2–9 Jan 2021)
AWAY_START          = "2021-01-02"
AWAY_END            = "2021-01-09"
AWAY_EXCLUDE_DATES  = ["2021-01-05"]   # known Jemena data anomaly
BASELOAD_MIN_KW     = 0.300
BASELOAD_MAX_KW     = 0.500
BASELOAD_WARN_KW    = 0.600            # tolerable upper bound before FAIL

# Check 3 — energy conservation tolerance
ENERGY_BALANCE_WARN_KWH  = 0.05       # kWh/day — warn above this
ENERGY_BALANCE_FAIL_KWH  = 0.20       # kWh/day — fail above this

# Check 4 — solar independence (correlation)
SOLAR_CORR_WARN  = 0.20    # |r| above this on away+sunny days → warn
SOLAR_CORR_FAIL  = 0.40    # |r| above this → fail
SOLAR_MIN_KWH    = 5.0     # min daily solar to count as "sunny" test day

# ─── HELPERS ─────────────────────────────────────────────────────────────────

def _status(label: str, result: str, detail: str) -> None:
    icons = {"PASS": "✓", "WARN": "!", "FAIL": "✗", "SKIP": "-"}
    icon  = icons.get(result, "?")
    print(f"  [{icon}] {label:<45} {result}  {detail}")


def _section(title: str) -> None:
    print(f"\n{'─' * 65}")
    print(f"  {title}")
    print(f"{'─' * 65}")


# ─── CHECK 1: ZERO-SOLAR / ZERO-EXPORT DAYS ──────────────────────────────────

def check_zero_solar_days(df: pd.DataFrame) -> pd.DataFrame:
    """
    On days where solar = 0 and Jemena export = 0, load must equal grid_import.
    load_total_kwh = (grid_import - grid_export + pv) = grid_import when both
    export and pv are zero.  Any deviation is a weighting or alignment bug.
    """
    _section("CHECK 1 — Zero-solar / zero-export days")
    print("  On these days: load_total_kwh should equal grid_import_kwh exactly.")
    print(f"  Test dates: {len(ZERO_SOLAR_ZERO_EXPORT_DAYS)} confirmed days\n")

    results = []
    available = []

    for d in ZERO_SOLAR_ZERO_EXPORT_DAYS:
        day = df[df["date_str"] == d].copy()
        if len(day) == 0:
            results.append({"date": d, "status": "SKIP",
                            "n_intervals": 0, "max_diff_kwh": None,
                            "mean_diff_kwh": None, "sum_import_kwh": None,
                            "sum_load_kwh": None})
            continue

        available.append(d)
        day["diff"] = (day["load_total_kwh"] - day["grid_import_kwh"]).abs()
        max_diff  = day["diff"].max()
        mean_diff = day["diff"].mean()
        sum_imp   = day["grid_import_kwh"].sum()
        sum_load  = day["load_total_kwh"].sum()

        if max_diff < 1e-9:
            status = "PASS"
        elif max_diff < 0.001:
            status = "WARN"
        else:
            status = "FAIL"

        results.append({
            "date": d, "status": status,
            "n_intervals": len(day),
            "max_diff_kwh": round(max_diff, 6),
            "mean_diff_kwh": round(mean_diff, 6),
            "sum_import_kwh": round(sum_imp, 4),
            "sum_load_kwh": round(sum_load, 4),
        })

    res_df = pd.DataFrame(results)

    # Print per-date results
    for _, row in res_df.iterrows():
        if row["status"] == "SKIP":
            _status(row["date"], "SKIP", "not in parquet date range")
        else:
            detail = (f"max_diff={row['max_diff_kwh']:.6f} kWh  "
                      f"import={row['sum_import_kwh']:.3f}  "
                      f"load={row['sum_load_kwh']:.3f}")
            _status(row["date"], row["status"], detail)

    # Overall
    tested = res_df[res_df["status"] != "SKIP"]
    if len(tested) == 0:
        print("\n  OVERALL: SKIP — no test dates found in parquet")
    else:
        n_fail = (tested["status"] == "FAIL").sum()
        n_warn = (tested["status"] == "WARN").sum()
        n_pass = (tested["status"] == "PASS").sum()
        overall = "PASS" if n_fail == 0 and n_warn == 0 else \
                  "WARN" if n_fail == 0 else "FAIL"
        print(f"\n  OVERALL: {overall}  "
              f"({n_pass} pass, {n_warn} warn, {n_fail} fail, "
              f"{len(res_df) - len(tested)} skipped)")

    return res_df


# ─── CHECK 2: AWAY PERIOD BASELOAD ───────────────────────────────────────────

def check_away_period(df: pd.DataFrame) -> dict:
    """
    2–9 Jan 2021 (excl. 5 Jan anomaly): house unoccupied.
    Load should be flat at ~300–500 W (fridges, standby, networking).
    """
    _section("CHECK 2 — Away period baseload (2–9 Jan 2021, excl. 5 Jan)")
    print(f"  Expected: mean load {BASELOAD_MIN_KW:.0f}–{BASELOAD_MAX_KW:.0f} W, "
          f"low variability, no solar correlation.\n")

    away = df[
        (df["timestamp"] >= AWAY_START) &
        (df["timestamp"] <= AWAY_END) &
        (~df["date_str"].isin(AWAY_EXCLUDE_DATES))
    ].copy()

    if len(away) == 0:
        print("  SKIP — away period not in parquet date range")
        return {"status": "SKIP"}

    away["load_kw"] = away["load_total_kwh"] * 12.0

    mean_kw = away["load_kw"].mean()
    std_kw  = away["load_kw"].std()
    min_kw  = away["load_kw"].min()
    max_kw  = away["load_kw"].max()
    neg_n   = (away["load_kw"] < 0).sum()
    pv_sum  = away["pv_generation_kwh"].sum()

    # Solar correlation
    if away["pv_generation_kwh"].std() > 0 and away["load_total_kwh"].std() > 0:
        corr = away["load_total_kwh"].corr(away["pv_generation_kwh"])
    else:
        corr = 0.0

    print(f"  Intervals analysed : {len(away):,} ({len(away)//288} days × 288)")
    print(f"  Mean load          : {mean_kw:.3f} kW")
    print(f"  Std dev            : {std_kw:.3f} kW")
    print(f"  Min / Max          : {min_kw:.3f} / {max_kw:.3f} kW")
    print(f"  Negative intervals : {neg_n}")
    print(f"  Solar during period: {pv_sum:.2f} kWh  "
          f"({'solar present — check for artefacts' if pv_sum > 0.1 else 'minimal solar as expected'})")
    print(f"  Load vs solar corr : {corr:+.3f}  "
          f"({'|r| > 0.2 — possible artefact' if abs(corr) > SOLAR_CORR_WARN else 'OK'})")
    print()

    # Determine status
    if mean_kw < BASELOAD_MIN_KW or mean_kw > BASELOAD_FAIL_KW if (
            BASELOAD_FAIL_KW := BASELOAD_WARN_KW * 1.5) else False:
        status = "FAIL"
    elif BASELOAD_MIN_KW <= mean_kw <= BASELOAD_MAX_KW and neg_n == 0 and abs(corr) < SOLAR_CORR_WARN:
        status = "PASS"
    else:
        status = "WARN"

    reason = []
    if mean_kw < BASELOAD_MIN_KW:
        reason.append(f"mean {mean_kw:.3f} kW below expected {BASELOAD_MIN_KW:.3f} kW")
    if mean_kw > BASELOAD_WARN_KW:
        reason.append(f"mean {mean_kw:.3f} kW above expected {BASELOAD_WARN_KW:.3f} kW")
    if neg_n > 0:
        reason.append(f"{neg_n} negative intervals")
    if abs(corr) > SOLAR_CORR_WARN:
        reason.append(f"solar correlation {corr:+.3f} (possible artefact)")
    if not reason:
        reason.append("all metrics within expected range")

    _status("Away period overall", status, " | ".join(reason))

    # Per-day detail
    print()
    away["date_str"] = away["date_str"]
    for d, grp in away.groupby("date_str"):
        d_mean = grp["load_kw"].mean()
        d_neg  = (grp["load_kw"] < 0).sum()
        d_pv   = grp["pv_generation_kwh"].sum()
        d_stat = "PASS" if BASELOAD_MIN_KW <= d_mean <= BASELOAD_WARN_KW and d_neg == 0 \
                 else "WARN"
        _status(f"  {d}", d_stat,
                f"mean={d_mean:.3f} kW  neg={d_neg}  solar={d_pv:.2f} kWh")

    return {
        "status": status, "mean_kw": mean_kw, "std_kw": std_kw,
        "min_kw": min_kw, "max_kw": max_kw, "neg_intervals": neg_n,
        "solar_corr": corr,
    }


# ─── CHECK 3: DAILY ENERGY CONSERVATION ──────────────────────────────────────

def check_energy_conservation(df: pd.DataFrame) -> pd.DataFrame:
    """
    Daily: (grid_import - grid_export + pv_generation) should equal load_total.
    By construction this should be near-zero; any imbalance indicates a bug.
    """
    _section("CHECK 3 — Daily energy conservation")
    print("  Expected: (import - export + pv) - load_total ≈ 0 every day.\n")

    daily = df.groupby("date_str").agg(
        import_kwh  =("grid_import_kwh",  "sum"),
        export_kwh  =("grid_export_kwh",  "sum"),
        pv_kwh      =("pv_generation_kwh","sum"),
        load_kwh    =("load_total_kwh",   "sum"),
        n_intervals =("timestamp",        "count"),
    ).reset_index()

    daily["balance_kwh"] = (
        daily["import_kwh"] - daily["export_kwh"] + daily["pv_kwh"] - daily["load_kwh"]
    )
    daily["abs_balance"] = daily["balance_kwh"].abs()
    daily["status"] = daily["abs_balance"].apply(
        lambda x: "PASS" if x < ENERGY_BALANCE_WARN_KWH
                  else "WARN" if x < ENERGY_BALANCE_FAIL_KWH
                  else "FAIL"
    )

    n_pass = (daily["status"] == "PASS").sum()
    n_warn = (daily["status"] == "WARN").sum()
    n_fail = (daily["status"] == "FAIL").sum()
    mean_imb = daily["abs_balance"].mean()
    max_imb  = daily["abs_balance"].max()
    max_date = daily.loc[daily["abs_balance"].idxmax(), "date_str"]

    print(f"  Days analysed  : {len(daily):,}")
    print(f"  Pass (<{ENERGY_BALANCE_WARN_KWH:.2f} kWh/day)  : {n_pass:,}")
    print(f"  Warn (<{ENERGY_BALANCE_FAIL_KWH:.2f} kWh/day)  : {n_warn:,}")
    print(f"  Fail (≥{ENERGY_BALANCE_FAIL_KWH:.2f} kWh/day)  : {n_fail:,}")
    print(f"  Mean imbalance : {mean_imb:.4f} kWh/day")
    print(f"  Max imbalance  : {max_imb:.4f} kWh/day on {max_date}")
    print()

    # Show worst offenders
    worst = daily[daily["status"] != "PASS"].nlargest(10, "abs_balance")
    if len(worst):
        print("  Largest imbalances:")
        for _, row in worst.iterrows():
            _status(f"  {row['date_str']}", row["status"],
                    f"balance={row['balance_kwh']:+.4f} kWh  "
                    f"load={row['load_kwh']:.2f}  pv={row['pv_kwh']:.2f}")
    else:
        print("  All days within tolerance.")

    overall = "PASS" if n_fail == 0 and n_warn == 0 else \
              "WARN" if n_fail == 0 else "FAIL"
    print()
    _status("Energy conservation overall", overall,
            f"mean={mean_imb:.4f} kWh/day  max={max_imb:.4f} kWh/day on {max_date}")

    return daily[["date_str", "import_kwh", "export_kwh", "pv_kwh",
                  "load_kwh", "balance_kwh", "abs_balance", "status"]]


# ─── CHECK 4: SOLAR INDEPENDENCE ─────────────────────────────────────────────

def check_solar_independence(df: pd.DataFrame) -> pd.DataFrame:
    """
    On sunny occupied days, load_kw should not correlate with solar_kw.
    A high correlation means the solar weighting is leaking into the load shape.
    Away+sunny days are the purest test (load is flat, any correlation is artefact).
    Also tested on a sample of sunny occupied days.
    """
    _section("CHECK 4 — Solar independence")
    print("  Load should not mirror or inversely mirror the solar curve.\n")

    df = df.copy()
    df["load_kw"]  = df["load_total_kwh"] * 12.0
    df["solar_kw"] = df["pv_generation_kwh"] * 12.0

    results = []

    # Sub-check A: away period (if solar present)
    away = df[
        (df["timestamp"] >= AWAY_START) &
        (df["timestamp"] <= AWAY_END) &
        (~df["date_str"].isin(AWAY_EXCLUDE_DATES))
    ]
    away_pv = away["pv_generation_kwh"].sum()
    if away_pv > 0.5:
        corr = away["load_kw"].corr(away["solar_kw"])
        status = "PASS" if abs(corr) < SOLAR_CORR_WARN else \
                 "WARN" if abs(corr) < SOLAR_CORR_FAIL else "FAIL"
        _status("Away period (purest artefact test)", status,
                f"r={corr:+.3f}  solar={away_pv:.1f} kWh")
        results.append({"period": "away_period", "corr": corr,
                         "solar_kwh": away_pv, "status": status})
    else:
        _status("Away period solar test", "SKIP",
                f"only {away_pv:.2f} kWh solar — not enough to test")

    # Sub-check B: per-day on sunny days (pv > SOLAR_MIN_KWH)
    print()
    print(f"  Per-day correlation on sunny days (daily PV > {SOLAR_MIN_KWH:.0f} kWh):")

    daily_pv = df.groupby("date_str")["pv_generation_kwh"].sum()
    sunny_days = daily_pv[daily_pv >= SOLAR_MIN_KWH].index.tolist()

    if not sunny_days:
        print("  SKIP — no sunny days in parquet")
    else:
        day_corrs = []
        for d in sunny_days:
            day = df[df["date_str"] == d]
            if day["solar_kw"].std() < 0.01:
                continue
            corr = day["load_kw"].corr(day["solar_kw"])
            day_corrs.append({"date": d, "corr": corr,
                               "solar_kwh": daily_pv[d]})

        corr_df = pd.DataFrame(day_corrs)
        if len(corr_df) == 0:
            print("  SKIP — no usable sunny days")
        else:
            mean_corr = corr_df["corr"].mean()
            pct_high  = (corr_df["corr"].abs() > SOLAR_CORR_WARN).mean() * 100

            # Show distribution
            bins = [-1, -0.4, -0.2, 0.2, 0.4, 1]
            labels = ["Strong neg (FAIL)", "Weak neg (WARN)", "Independent (PASS)",
                      "Weak pos (WARN)", "Strong pos (FAIL)"]
            corr_df["bucket"] = pd.cut(corr_df["corr"], bins=bins, labels=labels)
            dist = corr_df["bucket"].value_counts().sort_index()
            for label, count in dist.items():
                print(f"    {label:<25} : {count:>4} days  "
                      f"({100*count/len(corr_df):.0f}%)")

            print()
            print(f"  Days analysed : {len(corr_df):,}")
            print(f"  Mean |r|      : {corr_df['corr'].abs().mean():.3f}")
            print(f"  Mean r        : {mean_corr:+.3f}")
            print(f"  |r| > {SOLAR_CORR_WARN:.1f}      : {pct_high:.1f}% of days")

            # Worst 5
            print()
            print("  5 days with largest |correlation|:")
            for _, row in corr_df.nlargest(5, corr_df["corr"].abs().rename("abs_corr")
                                            if False else "corr").head(5).iterrows():
                pass
            for _, row in corr_df.assign(abs_c=corr_df["corr"].abs()).nlargest(5, "abs_c").iterrows():
                status = "PASS" if abs(row["corr"]) < SOLAR_CORR_WARN else \
                         "WARN" if abs(row["corr"]) < SOLAR_CORR_FAIL else "FAIL"
                _status(f"  {row['date']}", status,
                        f"r={row['corr']:+.3f}  solar={row['solar_kwh']:.1f} kWh")

            overall = "PASS" if pct_high < 10 else "WARN" if pct_high < 25 else "FAIL"
            print()
            _status("Solar independence overall", overall,
                    f"mean r={mean_corr:+.3f}  {pct_high:.0f}% of days |r|>{SOLAR_CORR_WARN}")

            results.extend(day_corrs)

    return pd.DataFrame(results)


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Validate interval_truth_5min load profile.")
    ap.add_argument("--parquet", default=DEFAULT_PARQUET,
                    help="Path to interval_truth_5min.parquet")
    ap.add_argument("--plots", action="store_true",
                    help="Save PNG diagnostic charts alongside the parquet")
    args = ap.parse_args()

    if not os.path.exists(args.parquet):
        print(f"ERROR: File not found: {args.parquet}")
        sys.exit(1)

    print("=" * 65)
    print("  LOAD PROFILE VALIDATION")
    print("=" * 65)
    print(f"  Input: {args.parquet}")

    df = pd.read_parquet(args.parquet)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["date_str"]  = df["timestamp"].dt.strftime("%Y-%m-%d")

    print(f"  Rows : {len(df):,}")
    print(f"  Range: {df['timestamp'].min().date()} → {df['timestamp'].max().date()}")

    # Run all checks
    check1_df  = check_zero_solar_days(df)
    check2_res = check_away_period(df)
    check3_df  = check_energy_conservation(df)
    check4_df  = check_solar_independence(df)

    # ── Summary ──────────────────────────────────────────────────────────────
    print(f"\n{'═' * 65}")
    print("  SUMMARY")
    print(f"{'═' * 65}")

    c1_tested = check1_df[check1_df["status"] != "SKIP"]
    c1_overall = "SKIP" if len(c1_tested) == 0 else \
                 "FAIL" if (c1_tested["status"] == "FAIL").any() else \
                 "WARN" if (c1_tested["status"] == "WARN").any() else "PASS"

    c2_overall = check2_res.get("status", "SKIP")

    c3_overall = "FAIL" if (check3_df["status"] == "FAIL").any() else \
                 "WARN" if (check3_df["status"] == "WARN").any() else "PASS"

    if len(check4_df) == 0:
        c4_overall = "SKIP"
    else:
        pct_high = (check4_df["corr"].abs() > SOLAR_CORR_WARN).mean() * 100 \
                   if "corr" in check4_df.columns else 0
        c4_overall = "PASS" if pct_high < 10 else "WARN" if pct_high < 25 else "FAIL"

    _status("1. Zero-solar / zero-export days", c1_overall, "")
    _status("2. Away period baseload",          c2_overall, "")
    _status("3. Daily energy conservation",     c3_overall, "")
    _status("4. Solar independence",            c4_overall, "")

    overall = "FAIL"  if "FAIL" in [c1_overall, c2_overall, c3_overall, c4_overall] else \
              "WARN"  if "WARN" in [c1_overall, c2_overall, c3_overall, c4_overall] else \
              "SKIP"  if all(s == "SKIP" for s in [c1_overall, c2_overall, c3_overall, c4_overall]) else \
              "PASS"
    print(f"\n  {'═'*30}")
    print(f"  OVERALL: {overall}")
    print(f"  {'═'*30}")

    # ── Write report CSV ─────────────────────────────────────────────────────
    out_dir  = os.path.dirname(args.parquet)
    rpt_path = os.path.join(out_dir, "validation_report.csv")

    report = check3_df.rename(columns={"status": "energy_conservation_status"})
    c1_merge = check1_df[["date", "status", "max_diff_kwh"]].rename(
        columns={"date": "date_str", "status": "zero_solar_status",
                 "max_diff_kwh": "zero_solar_max_diff_kwh"})
    report = report.merge(c1_merge, on="date_str", how="left")
    report.to_csv(rpt_path, index=False)
    print(f"\n  Report written: {rpt_path}")

    # ── Optional plots ────────────────────────────────────────────────────────
    if args.plots:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import matplotlib.dates as mdates

            # Plot 1: away period load profile
            away = df[
                (df["timestamp"] >= AWAY_START) &
                (df["timestamp"] <= AWAY_END) &
                (~df["date_str"].isin(AWAY_EXCLUDE_DATES))
            ].copy()
            if len(away):
                fig, ax = plt.subplots(figsize=(14, 4))
                away["load_kw"] = away["load_total_kwh"] * 12
                ax.plot(away["timestamp"], away["load_kw"],
                        color="steelblue", linewidth=0.8, label="Load (kW)")
                ax.axhline(BASELOAD_MIN_KW, color="green", linestyle="--",
                           linewidth=0.8, label=f"Min expected ({BASELOAD_MIN_KW} kW)")
                ax.axhline(BASELOAD_MAX_KW, color="orange", linestyle="--",
                           linewidth=0.8, label=f"Max expected ({BASELOAD_MAX_KW} kW)")
                ax.set_title("Check 2 — Away period load (2–9 Jan 2021, excl. 5 Jan)")
                ax.set_ylabel("Load (kW)")
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
                ax.legend(); ax.grid(True, alpha=0.3)
                plt.tight_layout()
                p = os.path.join(out_dir, "validation_away_period.png")
                plt.savefig(p, dpi=150); plt.close()
                print(f"  Plot saved: {p}")

            # Plot 2: energy conservation — histogram of daily imbalance
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.hist(check3_df["balance_kwh"], bins=80, color="steelblue",
                    edgecolor="white", linewidth=0.3)
            ax.axvline(0, color="black", linewidth=1)
            ax.axvline( ENERGY_BALANCE_WARN_KWH, color="orange",
                        linestyle="--", label=f"Warn ±{ENERGY_BALANCE_WARN_KWH}")
            ax.axvline(-ENERGY_BALANCE_WARN_KWH, color="orange", linestyle="--")
            ax.axvline( ENERGY_BALANCE_FAIL_KWH, color="red",
                        linestyle="--", label=f"Fail ±{ENERGY_BALANCE_FAIL_KWH}")
            ax.axvline(-ENERGY_BALANCE_FAIL_KWH, color="red", linestyle="--")
            ax.set_title("Check 3 — Daily energy conservation (import - export + pv - load)")
            ax.set_xlabel("Daily balance (kWh)")
            ax.set_ylabel("Days")
            ax.legend(); ax.grid(True, alpha=0.3)
            plt.tight_layout()
            p = os.path.join(out_dir, "validation_energy_conservation.png")
            plt.savefig(p, dpi=150); plt.close()
            print(f"  Plot saved: {p}")

            # Plot 3: solar correlation distribution
            if "corr" in check4_df.columns and len(check4_df) > 0:
                fig, ax = plt.subplots(figsize=(10, 4))
                ax.hist(check4_df["corr"], bins=60, color="steelblue",
                        edgecolor="white", linewidth=0.3)
                ax.axvline(0, color="black", linewidth=1)
                for val, col, lbl in [
                    ( SOLAR_CORR_WARN, "orange", f"Warn ±{SOLAR_CORR_WARN}"),
                    (-SOLAR_CORR_WARN, "orange", None),
                    ( SOLAR_CORR_FAIL, "red",    f"Fail ±{SOLAR_CORR_FAIL}"),
                    (-SOLAR_CORR_FAIL, "red",    None),
                ]:
                    ax.axvline(val, color=col, linestyle="--", label=lbl)
                ax.set_title("Check 4 — Load vs solar correlation (sunny days)")
                ax.set_xlabel("Pearson r (load vs solar)")
                ax.set_ylabel("Days")
                handles = [h for h in ax.get_legend_handles_labels()[0]]
                ax.legend(handles=handles[:4])
                ax.grid(True, alpha=0.3)
                plt.tight_layout()
                p = os.path.join(out_dir, "validation_solar_correlation.png")
                plt.savefig(p, dpi=150); plt.close()
                print(f"  Plot saved: {p}")

        except ImportError:
            print("  NOTE: matplotlib not installed — skipping plots.")
            print("        pip install matplotlib  to enable charts.")

    print("\nDone.")
    return 0 if overall in ("PASS", "WARN") else 1


if __name__ == "__main__":
    sys.exit(main())
