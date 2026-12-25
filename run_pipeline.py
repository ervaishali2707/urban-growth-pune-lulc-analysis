"""Command-line entry point:  python run_pipeline.py [options]

Examples
  python run_pipeline.py                      # run everything (finished stages are skipped)
  python run_pipeline.py --force              # recompute every stage
  python run_pipeline.py --from classify      # recompute from classification onwards
  python run_pipeline.py --only report        # just rebuild the PDF
  python run_pipeline.py --backend gee        # use Google Earth Engine (needs authentication)
  python run_pipeline.py --backend landsat    # Landsat 8/9 via Planetary Computer (default in config.yaml)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from lulc.pipeline import STAGE_KEYS, run_pipeline  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="LULC change-detection and urban-growth pipeline")
    ap.add_argument("--config", default=None, help="path to config.yaml")
    ap.add_argument("--force", action="store_true", help="recompute all stages")
    ap.add_argument("--from", dest="start_from", choices=STAGE_KEYS, help="start from this stage (forces the rest)")
    ap.add_argument("--only", nargs="+", choices=STAGE_KEYS, help="run only these stages")
    ap.add_argument("--force-stage", nargs="+", choices=STAGE_KEYS, default=None, dest="force_stages")
    ap.add_argument("--backend", choices=["landsat", "stac", "gee", "auto"], default=None)
    ap.add_argument("--resolution", type=float, default=None, help="analysis resolution in metres")
    a = ap.parse_args()
    ok = run_pipeline(a.config, force=a.force, only=a.only, start_from=a.start_from, backend=a.backend,
                      resolution=a.resolution, force_stages=a.force_stages)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
