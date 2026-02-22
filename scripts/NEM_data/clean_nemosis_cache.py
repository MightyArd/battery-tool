from pathlib import Path

CACHE_DIR = Path("data/aemo_cache")

def main():
    if not CACHE_DIR.exists():
        print("Cache directory does not exist:", CACHE_DIR)
        return

    # Feather files smaller than ~1KB are almost certainly corrupted/truncated
    bad = []
    for p in CACHE_DIR.rglob("*.feather"):
        if p.stat().st_size < 1024:
            bad.append(p)

    if not bad:
        print("No obviously corrupted feather files found.")
        return

    print(f"Found {len(bad)} suspicious feather files. Deleting them...")
    for p in bad:
        print("Deleting:", p)
        p.unlink()

    print("Done. Re-run your download script.")

if __name__ == "__main__":
    main()
