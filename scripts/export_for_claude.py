"""
export_for_claude.py
--------------------
Copies all project source files into a single flat folder ready for
uploading to the Claude project.

Run from the project root:
    python scripts\export_for_claude.py

Or from the scripts folder:
    cd scripts
    python export_for_claude.py

Output folder: claude_upload\  (created if it doesn't exist, cleared each run)
"""

import shutil
from pathlib import Path

# ---------------------------------------------------------------------------
# Files to include - add or remove entries as the project grows
# ---------------------------------------------------------------------------

FILES = [
    # Project root scripts
    "app.py",
    "run_scenarios.py",

    # scripts\ folder
    "scripts/export_for_claude.py",
    "scripts/build_typical_year.py",
    "scripts/build_interval_truth.py",
    "scripts/build_dummy_jemena.py",
    "scripts/download_prices.py",
    "scripts/normalise_prices_to_5min.py",
    "scripts/validate_nem.py",

    # Core battery_model package
    "battery_model/config.py",
    "battery_model/strategies.py",
    "battery_model/simulation.py",
    "battery_model/evaluation.py",
    "battery_model/ev_scheduler.py",
    "battery_model/builder.py",
    "battery_model/io.py",
    "battery_model/utils.py",

    # Data subpackage
    "battery_model/data/jemena.py",
    "battery_model/data/solar.py",
    "battery_model/data/ev.py",
    "battery_model/data/dst_rules.py",

    # Docs
    "battery_model_handover.md",
]

# ---------------------------------------------------------------------------

ROOT = Path(__file__).parent.parent   # scripts\ -> project root
OUT  = ROOT / "claude_upload"

def main():
    # Clear and recreate output folder
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()

    copied, skipped = [], []

    for rel in FILES:
        src = ROOT / rel
        if not src.exists():
            skipped.append(rel)
            continue

        # Flatten path: battery_model/data/jemena.py -> battery_model.data.jemena.py
        # so all files sit in one folder with unique names
        flat_name = rel.replace("/", ".").replace("\\", ".")
        dst = OUT / flat_name

        shutil.copy2(src, dst)
        copied.append((rel, flat_name))

    # Report
    print(f"Output folder: {OUT}\n")
    print(f"Copied {len(copied)} files:")
    for src_rel, flat in copied:
        print(f"  {src_rel:50s} -> {flat}")

    if skipped:
        print(f"\nSkipped {len(skipped)} missing files (not yet created):")
        for rel in skipped:
            print(f"  {rel}")

    print(f"\nDone. Upload everything in {OUT}\\ to the Claude project.")

if __name__ == "__main__":
    main()