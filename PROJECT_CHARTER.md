BATTERY MODELLING TOOL Master Handover Document Updated: 22 February
2026 1. Purpose and Goal A locally run Python modelling tool that uses
real household solar, grid, tariff, and EV data to simulate how
different home battery sizes and control strategies perform financially.
The goal is an accurate, auditable model --- not a simplified estimator
--- that determines whether installing a battery makes economic sense
across five distinct operational paradigms, from passive rule-based
control through to wholesale market arbitrage and VPP participation. 2.
Core Principles Accuracy over convenience --- no shortcuts that
sacrifice physical correctness Deterministic and traceable --- every
result must be reproducible from source data No cloud dependency ---
runs entirely on the local machine Explicit DST handling --- never mix
DST-aware and DST-neutral timestamps Financial modelling only --- no
outage or resilience value included Five genuinely distinct scenarios
--- not tariff variations of the same logic Revenue streams never
double-counted across scenarios Degradation cost charged to all
scenarios for like-for-like comparison 3. Project Structure

4.  Data Sources

5.  Critical Time Handling This is the most fragile part of the
    pipeline. All three data sources use different time conventions and
    must be normalised before merging.

6.  Canonical Datasets 6.1 interval_truth_5min.parquet --- Ground Truth
    The merged, physically corrected 5-minute dataset. Currently covers
    2024 only (the only year with complete Jemena split-file data). This
    is the authoritative source used to build the typical year.

6.2 typical_year_5min.parquet --- Forward Simulation Dataset
Slot-averaged synthetic year (canonical year 2021, non-leap) used for
all forward simulations. Built from interval_truth_5min.parquet by
build_typical_year.py.

Important: The typical year uses slot averages and is appropriate for
Scenarios A, B, C, and E. For the wholesale arbitrage scenario (D),
slot-averaged prices suppress the volatility spikes that generate most
arbitrage value. Results for Scenario D will therefore be conservative
--- they represent a lower bound on wholesale returns.

7.  The Five Battery Scenarios Each scenario implements a genuinely
    different control paradigm. They are not tariff variations of the
    same logic.

Scenario A --- Passive / Rule-Based Represents how most batteries behave
on factory firmware. Charges from PV surplus; discharges to meet load
deficit. No optimisation, no price awareness, no grid charging. Used as
the behavioural baseline --- the minimum realistic outcome of any
installation. Scenario B --- PV Buffer (Self-Consumption) Classic solar
self-consumption configuration. Identical rules to Passive but the EV
scheduler reallocates daily EV demand to hours of maximum PV surplus.
Battery never grid-charges. Export occurs only when PV exceeds load and
battery is full. This is what most residential battery systems are
actually configured to do. Scenario C --- Time-of-Use Optimisation
Battery acts as a tariff arbitrage device. Grid-charges during off-peak
windows when the peak/off-peak spread exceeds a minimum threshold (2 ×
degradation cost / round-trip efficiency) to avoid false arbitrage.
Discharges during the peak window (3 pm--9 pm weekdays by default). EV
is shifted to off-peak intervals. Scenario D --- Wholesale Arbitrage
(Amber-style) Battery responds to 5-minute spot prices. Each day a plan
is built at midnight identifying the cheapest intervals to charge and
most expensive to discharge. Dispatch only occurs when the expected
spread covers round-trip losses plus degradation cost. EV is
co-optimised to charge in the cheapest intervals of the day. Uses retail
tariff as import price (spot-pass-through model). Note on foresight: The
day plan uses the day's price series as a 24-hour ahead forecast. For
the typical year this is reasonable since the typical year IS the
expected future. For historical backtesting, only use lagged prices to
avoid look-ahead bias. Scenario E --- VPP / Aggregated Control Wraps the
ToU strategy with an external dispatch override. During VPP events (full
discharge commanded, 60-minute duration by default) the homeowner's
strategy is suspended. During pre-event buffer windows (60 minutes by
default) the battery pre-charges to ensure headroom. Revenue includes
both bill savings and event payments (default: \$0.50/kWh dispatched).
Events are generated deterministically from a fixed random seed ---
results are fully reproducible.

8.  EV Scheduling EV load is scenario-specific --- never static across
    scenarios. Each EVScheduler preserves total daily EV energy while
    reshaping when during the day it is drawn.

9.  Physics and Energy Balance 9.1 Efficiency Symmetric round-trip
    model. Each side of the round-trip applies √(η_rt), so charging and
    discharging carry equal fractional losses. Default round-trip
    efficiency: 90% → one-way efficiency: 94.9%.

9.2 Energy Balance (per interval) The bus equation enforced every
interval:

grid_import = max(0, load_total + charge_consumed − pv −
discharge_delivered) grid_export = max(0, pv + discharge_delivered −
load_total − charge_consumed)

Exactly one of grid_import or grid_export is non-zero per interval. Both
being zero is possible (self-sufficient interval).

9.3 SOC Constraints Min SOC: 10% of capacity (reserve --- never
dispatched) Max SOC: 100% of usable nameplate capacity Power limits:
Default C/2 charge and discharge rate (2-hour fill time) SOC clamped:
Hard clamp after every interval --- no scenario can 'relax physics'

9.4 Degradation A degradation cost of \$0.12/kWh throughput (charge +
discharge) is applied to all scenarios in evaluation.py. This makes
cross-scenario comparisons like-for-like. The wholesale strategy
additionally accounts for degradation in its dispatch decision logic to
prevent over-cycling.

10. Configuration Parameters BatteryConfig

TariffConfig --- Update these before drawing conclusions

VPPConfig

11. Running the Model 11.1 Rebuild the data pipeline (when source data
    changes)

cd C:`\dev`{=tex}`\battery`{=tex}-tool python
scripts`\download`{=tex}\_prices.py python
scripts`\normalise`{=tex}\_prices_to_5min.py python
scripts`\build`{=tex}\_interval_truth.py --jemena_import
data`\Jemena`{=tex}\_import.csv --jemena_export
data`\Jemena`{=tex}\_export.csv --solar_csv data`\Solar`{=tex}\_data.csv
--ev_csv data`\EV`{=tex}\_charger_transactions.csv --out
data`\interval`{=tex}\_truth_5min.parquet python
scripts`\build`{=tex}\_typical_year.py --prices
data`\prices`{=tex}\_vic1_trading_5min_20200101_20251130.parquet --truth
data`\interval`{=tex}\_truth_5min.parquet --out
data`\typical`{=tex}\_year_5min.parquet

11.2 Run all five scenarios

python run_scenarios.py --data typical --sizes 5 10 13.5 15
--installed-cost 6000 10000 13500 15000

Key flags: --data typical Uses typical_year_5min.parquet (forward
simulation) --data truth Uses interval_truth_5min.parquet (historical
backtest --- 2024 only) --no-detail Skips writing per-interval Parquet
files (faster) --flat-rate, --peak-rate, --offpeak-rate, --fit Override
tariff rates from the command line

11.3 Outputs

12. KPI Reference

13. Module Status

14. Non-Negotiable Rules Never mix DST-aware and DST-neutral timestamps
    --- all pipeline timestamps are tz-naive AEST Never include EV load
    in the historical non-EV baseline --- it was not present before
    April 2025 Never smooth real demand or generation peaks --- slot
    averaging is only applied in build_typical_year.py All data
    corrections must be explicit and reversible --- no silent clamping
    without a warning Scenario dispatch logic lives only in strategy
    classes --- never in conditional branches in the simulation loop
    Each scenario uses its own EVScheduler --- EV load is never static
    across scenarios Revenue streams are never double-counted --- bill
    savings, VPP payments, and degradation are tracked separately No
    scenario relaxes physics --- SOC limits and power limits apply
    identically regardless of strategy Degradation cost is charged to
    all scenarios in evaluation.py, even if the strategy does not
    account for it The typical year is not appropriate for the wholesale
    scenario --- it suppresses price volatility that drives arbitrage
    value; results are a lower bound

15. Project Maintenance 15.1 Git --- local version control Git is
    initialised at C:`\dev`{=tex}`\battery`{=tex}-tool. Commit after
    every session: git add . git commit -m "Brief description of
    changes"

The .gitignore excludes data files and virtual environment: .venv/
**pycache**/ *.pyc data/aemo_cache/ data/*.parquet results/ \*.parquet

15.2 Claude project --- session context The Claude project stores source
files so Claude has accurate codebase context without re-explanation
each session. Git and the Claude project are completely independent ---
they do not interact.

At the end of each session that changes source files: Run python
scripts`\export`{=tex}\_for_claude.py Open the Claude project → remove
all existing files Upload everything from claude_upload\

15.3 Tariff rates The default tariff values in TariffConfig are
representative Victorian residential rates. They must be updated to
match the actual retailer tariff before the model is used to make
investment decisions. Pass overrides via run_scenarios.py flags or edit
TariffConfig defaults directly in config.py.

Battery Modelling Tool \| Master Handover \| 22/02/2026
