"""
diagnose_load_profile.py
========================
Investigates the two issues identified in validation:

  1. Energy conservation failure — systematic ±0.2 kWh/day imbalance
     Root cause check: is pv_generation_kwh consistent with the solar
     term used inside load_total_kwh?

  2. Solar correlation bimodal — two distinct populations suggest
     the DST shift is producing two different alignment regimes
     (summer vs winter).

Usage:
    python scripts\diagnose_load_profile.py
    python scripts\diagnose_load_profile.py --parquet C:\\other\\path\\interval_truth_5min.parquet
    python scripts\diagnose_load_profile.py --plots

Outputs:
    Console diagnostics
    diagnose_pv_diff.csv       — per-day pv implied vs recorded
    diagnose_corr_by_month.csv — monthly solar correlation statistics
    PNG charts (optional, with --plots flag)
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

DEFAULT_PARQUET = r"C:\dev\battery-tool\data\interval_truth_5min.parquet"

# Victorian DST boundaries (for season labelling)
DST_MONTHS = [10, 11, 12, 1, 2, 3]   # Oct–Mar inclusive


def _section(title: str) -> None:
    print(f"\n{'─' * 65}")
    print(f"  {title}")
    print(f"{'─' * 65}")


def _status(label: str, result: str, detail: str = "") -> None:
    icons = {"PASS": "✓", "WARN": "!", "FAIL": "✗", "INFO": "·"}
    icon  = icons.get(result, "?")
    print(f"  [{icon}] {label:<48} {result}  {detail}")


# ═══════════════════════════════════════════════════════════════════
# ISSUE 1 — PV SOURCE CONSISTENCY
# ═══════════════════════════════════════════════════════════════════

def diagnose_pv_consistency(df: pd.DataFrame, out_dir: str) -> pd.DataFrame:
    """
    If load_total_kwh was built as (import - export + solar), then:
        implied_pv = load_total - grid_import + grid_export
    should equal pv_generation_kwh at every interval.

    A non-zero pv_diff means the solar data feeding the load calculation
    and the pv_generation_kwh column are from different sources, different
    time alignments, or have different DST treatment.
    """
    _section("ISSUE 1 — PV source consistency")
    print("  Testing: implied_pv = load_total - grid_import + grid_export")
    print("           should equal pv_generation_kwh at every interval.\n")

    df = df.copy()
    df["implied_pv_kwh"] = (
        df["load_total_kwh"] - df["grid_import_kwh"] + df["grid_export_kwh"]
    )
    df["pv_diff_kwh"] = df["implied_pv_kwh"] - df["pv_generation_kwh"]

    # Interval-level stats
    print("  Interval-level pv_diff_kwh (should be ~0):")
    desc = df["pv_diff_kwh"].describe(percentiles=[.01, .05, .25, .5, .75, .95, .99])
    for k, v in desc.items():
        print(f"    {k:<10}: {v:>10.6f}")

    n_nonzero = (df["pv_diff_kwh"].abs() > 1e-9).sum()
    n_material = (df["pv_diff_kwh"].abs() > 0.001).sum()
    print(f"\n  Non-zero intervals (>1e-9) : {n_nonzero:,}  ({100*n_nonzero/len(df):.1f}%)")
    print(f"  Material intervals (>0.001): {n_material:,}  ({100*n_material/len(df):.1f}%)")

    # Daily aggregation
    daily = df.groupby("date").agg(
        pv_recorded_kwh  =("pv_generation_kwh", "sum"),
        pv_implied_kwh   =("implied_pv_kwh",    "sum"),
        pv_diff_sum_kwh  =("pv_diff_kwh",       "sum"),
        pv_diff_abs_kwh  =("pv_diff_kwh",       lambda x: x.abs().sum()),
        n_material_slots =("pv_diff_kwh",        lambda x: (x.abs() > 0.001).sum()),
    ).reset_index()

    print(f"\n  Daily pv_diff_sum_kwh (should be ~0):")
    desc2 = daily["pv_diff_sum_kwh"].describe(percentiles=[.01, .05, .25, .5, .75, .95, .99])
    for k, v in desc2.items():
        print(f"    {k:<10}: {v:>10.4f}")

    # Characterise whether bias is systematic
    mean_diff = daily["pv_diff_sum_kwh"].mean()
    std_diff  = daily["pv_diff_sum_kwh"].std()
    pct_pos   = (daily["pv_diff_sum_kwh"] > 0.01).mean() * 100
    pct_neg   = (daily["pv_diff_sum_kwh"] < -0.01).mean() * 100

    print(f"\n  Bias analysis:")
    print(f"    Mean daily diff : {mean_diff:+.4f} kWh")
    print(f"    Std daily diff  : {std_diff:.4f} kWh")
    print(f"    Days with +ve diff > 0.01 kWh : {pct_pos:.1f}%")
    print(f"    Days with -ve diff < -0.01 kWh: {pct_neg:.1f}%")

    if abs(mean_diff) < 0.001 and std_diff < 0.01:
        _status("PV source consistency", "PASS",
                f"mean={mean_diff:+.4f} std={std_diff:.4f} kWh/day")
    elif abs(mean_diff) > 0.05 or std_diff > 0.1:
        _status("PV source consistency", "FAIL",
                "Solar term in load calc does not match pv_generation_kwh column")
        print("\n  LIKELY CAUSE:")
        print("    The solar data was loaded/aligned differently for:")
        print("      a) the load_total_kwh calculation  (in build_load_5min_solar_weighted)")
        print("      b) the pv_generation_kwh column    (re-loaded in build_interval_truth)")
        print()
        print("  POSSIBLE SOURCES OF DIVERGENCE:")
        print("    - ffill(limit=3) applied in one path but not the other")
        print("    - DST correction applied to solar in one path only")
        print("    - grid_5min reindex resolves differently for the two paths")
        print("    - Solar timestamps were shifted in one path")
    else:
        _status("PV source consistency", "WARN",
                f"mean={mean_diff:+.4f} std={std_diff:.4f} kWh/day — small but non-zero")

    # Show worst days
    worst = daily.nlargest(10, "pv_diff_abs_kwh")
    print(f"\n  10 worst days (largest |pv_diff|):")
    print(f"    {'Date':<12} {'Recorded':>10} {'Implied':>10} {'Diff':>10} {'|Slots|':>8}")
    for _, r in worst.iterrows():
        print(f"    {str(r['date']):<12} {r['pv_recorded_kwh']:>10.3f} "
              f"{r['pv_implied_kwh']:>10.3f} {r['pv_diff_sum_kwh']:>+10.3f} "
              f"{r['n_material_slots']:>8}")

    # Check for temporal pattern in diff — DST transition dates?
    daily["month"] = pd.to_datetime(daily["date"]).dt.month
    daily["season"] = daily["month"].apply(
        lambda m: "Summer (AEDT)" if m in DST_MONTHS else "Winter (AEST)"
    )
    monthly_diff = daily.groupby("month")["pv_diff_sum_kwh"].agg(["mean","std","count"])
    print(f"\n  Monthly mean pv_diff (looking for seasonal pattern):")
    months = ["","Jan","Feb","Mar","Apr","May","Jun",
              "Jul","Aug","Sep","Oct","Nov","Dec"]
    for m, row in monthly_diff.iterrows():
        dst = "← DST" if m in DST_MONTHS else ""
        print(f"    {months[m]:<4} : mean={row['mean']:>+7.4f}  "
              f"std={row['std']:>6.4f}  n={int(row['count']):>4}  {dst}")

    out_path = os.path.join(out_dir, "diagnose_pv_diff.csv")
    daily.to_csv(out_path, index=False)
    print(f"\n  Written: {out_path}")

    return daily


# ═══════════════════════════════════════════════════════════════════
# ISSUE 2 — BIMODAL SOLAR CORRELATION (DST REGIME SPLIT)
# ═══════════════════════════════════════════════════════════════════

def diagnose_correlation_regimes(df: pd.DataFrame, out_dir: str) -> pd.DataFrame:
    """
    The bimodal load vs solar correlation histogram suggests two distinct
    alignment regimes — likely summer (DST shift applied) vs winter (no shift).

    This function computes daily load vs solar correlation and stratifies
    by month, season, and year to identify the pattern.
    """
    _section("ISSUE 2 — Solar correlation by season / month")
    print("  Testing: are the two correlation populations split by DST season?\n")

    df = df.copy()
    df["load_kw"]  = df["load_total_kwh"] * 12.0
    df["solar_kw"] = df["pv_generation_kwh"] * 12.0
    df["month"]    = pd.to_datetime(df["timestamp"]).dt.month
    df["year"]     = pd.to_datetime(df["timestamp"]).dt.year
    df["season"]   = df["month"].apply(
        lambda m: "DST (Oct-Mar)" if m in DST_MONTHS else "AEST (Apr-Sep)"
    )

    # Per-day correlation — only on days with meaningful solar
    SOLAR_MIN_KWH = 3.0
    daily_solar = df.groupby("date")["pv_generation_kwh"].sum()
    sunny_dates = set(daily_solar[daily_solar >= SOLAR_MIN_KWH].index)

    results = []
    for date, grp in df.groupby("date"):
        if date not in sunny_dates:
            continue
        if grp["solar_kw"].std() < 0.05:
            continue
        corr = grp["load_kw"].corr(grp["solar_kw"])
        results.append({
            "date":        date,
            "month":       grp["month"].iloc[0],
            "year":        grp["year"].iloc[0],
            "season":      grp["season"].iloc[0],
            "corr":        corr,
            "solar_kwh":   daily_solar[date],
            "load_kwh":    grp["load_total_kwh"].sum(),
            "import_kwh":  grp["grid_import_kwh"].sum(),
        })

    corr_df = pd.DataFrame(results)
    if len(corr_df) == 0:
        print("  SKIP — no sunny days found")
        return pd.DataFrame()

    # Season-level summary
    print("  Correlation by season:")
    print(f"  {'Season':<18} {'Days':>6} {'Mean r':>8} {'Std r':>8} "
          f"{'|r|>0.4':>9} {'|r|>0.7':>9}")
    print(f"  {'─'*18} {'─'*6} {'─'*8} {'─'*8} {'─'*9} {'─'*9}")
    for season, grp in corr_df.groupby("season"):
        n       = len(grp)
        mean_r  = grp["corr"].mean()
        std_r   = grp["corr"].std()
        pct_04  = (grp["corr"].abs() > 0.4).mean() * 100
        pct_07  = (grp["corr"].abs() > 0.7).mean() * 100
        print(f"  {season:<18} {n:>6} {mean_r:>+8.3f} {std_r:>8.3f} "
              f"{pct_04:>8.0f}% {pct_07:>8.0f}%")

    # Monthly breakdown
    print(f"\n  Correlation by month:")
    months = ["","Jan","Feb","Mar","Apr","May","Jun",
              "Jul","Aug","Sep","Oct","Nov","Dec"]
    print(f"  {'Month':<6} {'Days':>5} {'Mean r':>8} {'Std r':>7} "
          f"{'% >0.4':>8} {'Season':>15}")
    print(f"  {'─'*6} {'─'*5} {'─'*8} {'─'*7} {'─'*8} {'─'*15}")
    for m, grp in corr_df.groupby("month"):
        n      = len(grp)
        mean_r = grp["corr"].mean()
        std_r  = grp["corr"].std()
        pct    = (grp["corr"].abs() > 0.4).mean() * 100
        dst    = "← DST (AEDT)" if m in DST_MONTHS else "  AEST"
        print(f"  {months[m]:<6} {n:>5} {mean_r:>+8.3f} {std_r:>7.3f} "
              f"{pct:>7.0f}% {dst:>15}")

    # Year-level
    print(f"\n  Correlation by year:")
    for yr, grp in corr_df.groupby("year"):
        n      = len(grp)
        mean_r = grp["corr"].mean()
        print(f"    {yr}: n={n:>4}  mean r={mean_r:>+.3f}")

    # Test: are the two populations statistically distinct by season?
    dst_corr  = corr_df[corr_df["season"] == "DST (Oct-Mar)"]["corr"]
    aest_corr = corr_df[corr_df["season"] == "AEST (Apr-Sep)"]["corr"]

    print(f"\n  Distribution comparison:")
    print(f"    DST  (Oct-Mar): mean={dst_corr.mean():>+.3f}  "
          f"median={dst_corr.median():>+.3f}  std={dst_corr.std():.3f}  n={len(dst_corr)}")
    print(f"    AEST (Apr-Sep): mean={aest_corr.mean():>+.3f}  "
          f"median={aest_corr.median():>+.3f}  std={aest_corr.std():.3f}  n={len(aest_corr)}")

    sep = abs(dst_corr.mean() - aest_corr.mean())
    print(f"\n  Mean separation between seasons: {sep:.3f}")
    if sep > 0.3:
        _status("DST season split", "FAIL",
                f"Δmean={sep:.3f} — two distinct populations confirm DST misalignment")
        print()
        print("  INTERPRETATION:")
        print("    The load vs solar correlation splits cleanly by DST season.")
        print("    This strongly indicates the +60 min Jemena shift should be")
        print("    applied year-round, not only during DST periods.")
        print("    In winter (AEST), Jemena and solar are misaligned and the")
        print("    solar-weighted distribution is introducing solar shape into load.")
        print()
        print("  RECOMMENDED FIX:")
        print("    In build_data_pipeline.py, _apply_jemena_timeshift():")
        print("    Change the conditional shift to a flat year-round +60 min shift:")
        print()
        print("      # Replace DST-conditional logic with:")
        print("      shifted['interval_start'] += pd.Timedelta(minutes=shift_minutes)")
    elif sep > 0.15:
        _status("DST season split", "WARN",
                f"Δmean={sep:.3f} — some seasonal difference, inspect monthly breakdown")
    else:
        _status("DST season split", "PASS",
                f"Δmean={sep:.3f} — no clear seasonal split")

    # Away period correlation detail
    away_days = ["2021-01-02","2021-01-03","2021-01-04",
                 "2021-01-06","2021-01-07","2021-01-08","2021-01-09"]
    away_corrs = corr_df[corr_df["date"].astype(str).isin(away_days)]
    if len(away_corrs):
        print(f"\n  Away period correlations (purest test — load should be flat):")
        for _, r in away_corrs.iterrows():
            flag = " ← ARTEFACT" if abs(r["corr"]) > 0.2 else ""
            print(f"    {r['date']}  r={r['corr']:>+.3f}  "
                  f"solar={r['solar_kwh']:.1f} kWh{flag}")

    out_path = os.path.join(out_dir, "diagnose_corr_by_month.csv")
    corr_df.to_csv(out_path, index=False)
    print(f"\n  Written: {out_path}")

    return corr_df


# ═══════════════════════════════════════════════════════════════════
# OPTIONAL PLOTS
# ═══════════════════════════════════════════════════════════════════

def make_plots(pv_daily: pd.DataFrame, corr_df: pd.DataFrame,
               df: pd.DataFrame, out_dir: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib not installed — skipping plots (pip install matplotlib)")
        return

    # Plot 1: monthly mean pv_diff
    if len(pv_daily):
        pv_daily["month"] = pd.to_datetime(pv_daily["date"]).dt.month
        monthly = pv_daily.groupby("month")["pv_diff_sum_kwh"].agg(["mean","std"])
        months_lbl = ["Jan","Feb","Mar","Apr","May","Jun",
                      "Jul","Aug","Sep","Oct","Nov","Dec"]
        fig, ax = plt.subplots(figsize=(12, 4))
        colors = ["#e07b54" if m in DST_MONTHS else "#5b8db8"
                  for m in monthly.index]
        bars = ax.bar(monthly.index, monthly["mean"], color=colors,
                      yerr=monthly["std"], capsize=4, width=0.7)
        ax.axhline(0, color="black", linewidth=1)
        ax.set_xticks(range(1, 13))
        ax.set_xticklabels(months_lbl)
        ax.set_xlabel("Month")
        ax.set_ylabel("Mean daily pv_diff (kWh)")
        ax.set_title("Issue 1 — PV implied vs recorded: monthly mean ± std\n"
                     "(orange = DST months, blue = AEST months)")
        ax.grid(True, alpha=0.3, axis="y")
        plt.tight_layout()
        p = os.path.join(out_dir, "diagnose_pv_diff_monthly.png")
        plt.savefig(p, dpi=150); plt.close()
        print(f"  Plot saved: {p}")

    # Plot 2: correlation by season — overlaid histograms
    if len(corr_df):
        fig, ax = plt.subplots(figsize=(12, 5))
        bins = np.linspace(-1, 1, 61)
        dst_data  = corr_df[corr_df["season"] == "DST (Oct-Mar)"]["corr"]
        aest_data = corr_df[corr_df["season"] == "AEST (Apr-Sep)"]["corr"]
        ax.hist(dst_data,  bins=bins, alpha=0.7, color="#e07b54",
                label=f"DST Oct–Mar  (n={len(dst_data)}, mean={dst_data.mean():+.2f})")
        ax.hist(aest_data, bins=bins, alpha=0.7, color="#5b8db8",
                label=f"AEST Apr–Sep (n={len(aest_data)}, mean={aest_data.mean():+.2f})")
        ax.axvline(0,    color="black", linewidth=1)
        ax.axvline( 0.4, color="red",   linewidth=1, linestyle="--", label="Fail ±0.4")
        ax.axvline(-0.4, color="red",   linewidth=1, linestyle="--")
        ax.set_xlabel("Pearson r (load vs solar)")
        ax.set_ylabel("Days")
        ax.set_title("Issue 2 — Load vs solar correlation split by DST season\n"
                     "(separation confirms winter Jemena shift needed)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        p = os.path.join(out_dir, "diagnose_corr_by_season.png")
        plt.savefig(p, dpi=150); plt.close()
        print(f"  Plot saved: {p}")

    # Plot 3: correlation heatmap by month and year
    if len(corr_df):
        pivot = corr_df.pivot_table(values="corr", index="year",
                                    columns="month", aggfunc="mean")
        months_lbl = ["Jan","Feb","Mar","Apr","May","Jun",
                      "Jul","Aug","Sep","Oct","Nov","Dec"]
        fig, ax = plt.subplots(figsize=(14, max(3, len(pivot) * 0.8)))
        im = ax.imshow(pivot.values, aspect="auto", cmap="RdBu_r",
                       vmin=-1, vmax=1, interpolation="nearest")
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([months_lbl[m-1] for m in pivot.columns])
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index.astype(str))
        plt.colorbar(im, ax=ax, label="Mean Pearson r")
        # Annotate cells
        for i in range(len(pivot.index)):
            for j in range(len(pivot.columns)):
                v = pivot.values[i, j]
                if not np.isnan(v):
                    ax.text(j, i, f"{v:+.2f}", ha="center", va="center",
                            fontsize=7, color="white" if abs(v) > 0.5 else "black")
        ax.set_title("Issue 2 — Mean load vs solar correlation by year × month\n"
                     "(red = positive, blue = negative; orange border = DST months)")
        # Highlight DST month columns
        for j, m in enumerate(pivot.columns):
            if m in DST_MONTHS:
                ax.add_patch(plt.Rectangle(
                    (j - 0.5, -0.5), 1, len(pivot.index),
                    fill=False, edgecolor="#e07b54", linewidth=2
                ))
        plt.tight_layout()
        p = os.path.join(out_dir, "diagnose_corr_heatmap.png")
        plt.savefig(p, dpi=150); plt.close()
        print(f"  Plot saved: {p}")

    # Plot 4: pv_diff over time (scatter)
    if len(pv_daily):
        fig, ax = plt.subplots(figsize=(14, 4))
        pv_daily["date_ts"] = pd.to_datetime(pv_daily["date"])
        colors = pv_daily["month"].apply(
            lambda m: "#e07b54" if m in DST_MONTHS else "#5b8db8"
        )
        ax.scatter(pv_daily["date_ts"], pv_daily["pv_diff_sum_kwh"],
                   c=colors, s=8, alpha=0.6)
        ax.axhline(0,     color="black", linewidth=1)
        ax.axhline( 0.05, color="orange", linewidth=1, linestyle="--", label="Warn ±0.05")
        ax.axhline(-0.05, color="orange", linewidth=1, linestyle="--")
        ax.axhline( 0.20, color="red",    linewidth=1, linestyle="--", label="Fail ±0.20")
        ax.axhline(-0.20, color="red",    linewidth=1, linestyle="--")
        ax.set_ylabel("Daily pv_diff (kWh)")
        ax.set_title("Issue 1 — Daily PV imbalance over time\n"
                     "(orange = DST months, blue = AEST months)")
        ax.legend(); ax.grid(True, alpha=0.3)
        plt.tight_layout()
        p = os.path.join(out_dir, "diagnose_pv_diff_timeseries.png")
        plt.savefig(p, dpi=150); plt.close()
        print(f"  Plot saved: {p}")


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="Diagnose energy conservation and solar correlation issues.")
    ap.add_argument("--parquet", default=DEFAULT_PARQUET,
                    help="Path to interval_truth_5min.parquet")
    ap.add_argument("--plots", action="store_true",
                    help="Save PNG diagnostic charts")
    args = ap.parse_args()

    if not os.path.exists(args.parquet):
        print(f"ERROR: File not found: {args.parquet}")
        sys.exit(1)

    out_dir = os.path.dirname(args.parquet)

    print("=" * 65)
    print("  LOAD PROFILE DIAGNOSTIC")
    print("=" * 65)
    print(f"  Input: {args.parquet}")

    df = pd.read_parquet(args.parquet)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["date"]      = df["timestamp"].dt.date

    print(f"  Rows : {len(df):,}")
    print(f"  Range: {df['timestamp'].min().date()} → {df['timestamp'].max().date()}")

    pv_daily = diagnose_pv_consistency(df, out_dir)
    corr_df  = diagnose_correlation_regimes(df, out_dir)

    if args.plots:
        _section("PLOTS")
        make_plots(pv_daily, corr_df, df, out_dir)

    print(f"\n{'═' * 65}")
    print("  SUMMARY AND RECOMMENDED ACTIONS")
    print(f"{'═' * 65}")
    print()
    print("  Issue 1 — Energy conservation:")
    print("    If pv_diff is consistently non-zero, the fix is to ensure")
    print("    pv_generation_kwh in the output is derived from the same")
    print("    solar series that feeds the load calculation — not reloaded")
    print("    separately. In build_data_pipeline.py, build_interval_truth()")
    print("    should compute pv_generation_kwh from the same solar_kw")
    print("    series used inside build_load_5min_solar_weighted().")
    print()
    print("  Issue 2 — Solar correlation bimodal:")
    print("    If DST and AEST seasons show different mean correlations,")
    print("    the Jemena +60 min shift should be applied year-round.")
    print("    In build_data_pipeline.py, _apply_jemena_timeshift(), remove")
    print("    the DST condition and shift all intervals unconditionally:")
    print()
    print("      shifted['interval_start'] += pd.Timedelta(minutes=shift_minutes)")
    print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
