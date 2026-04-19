"""
Pipeline Orchestrator — runs all steps in sequence.

Usage:
  python run_pipeline.py                   # Run full pipeline
  python run_pipeline.py --skip-scrape     # Skip Sketchfab scraping
  python run_pipeline.py --skip-embed      # Skip embedding step

Steps:
  01_scrape.py        — Scrape Sketchfab API
  02_init_db.py       — Initialize SQLite + seed facets + import models
    03_classify_tags.py — Classify raw tags into faceted taxonomy
    04_embed_upsert.py  — Embed tag descriptions + model thumbnails → Qdrant
  """
import subprocess
import sys
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent
PYTHON = sys.executable

STEPS = [
    ("01_scrape.py",        "Scrape Sketchfab API",        "scrape"),
    ("02_init_db.py",       "Initialize SQLite DB",        None),
    ("03_classify_tags.py", "Classify Raw Tags (LLM)",     None),
    ("04_embed_upsert.py",  "Embed → Qdrant",             "embed"),
]


def run_step(filename: str, label: str):
    script = PIPELINE_DIR / filename
    print(f"\n{'='*60}")
    print(f"  >>> {label} ({filename})")
    print(f"{'='*60}")
    result = subprocess.run(
        [PYTHON, str(script)],
        cwd=str(PIPELINE_DIR.parent),   # data/ directory
    )
    if result.returncode != 0:
        print(f"  ❌ {filename} failed (exit {result.returncode})")
        sys.exit(result.returncode)
    print(f"  ✅ {filename} done")


def main():
    skip = set()
    if "--skip-scrape" in sys.argv:
        skip.add("scrape")
    if "--skip-embed" in sys.argv:
        skip.add("embed")

    print("=" * 60)
    print("  AIdesignRoom — Faceted Taxonomy Pipeline")
    print("=" * 60)

    for filename, label, skip_key in STEPS:
        if skip_key and skip_key in skip:
            print(f"\n  ⏭️  {label} (SKIPPED)")
            continue
        run_step(filename, label)

    print(f"\n{'='*60}")
    print("  ✅ Pipeline complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
