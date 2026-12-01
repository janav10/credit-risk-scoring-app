"""Run the full pipeline.

    python -m credit_risk            # real Home Credit data in data/raw/
    python -m credit_risk --demo     # small synthetic dataset, to try the pipeline quickly
"""
import argparse
from pathlib import Path

from . import features, train
from .config import FEATURES_PATH, MODELS_DIR, RAW_DIR, RESULTS_DIR, ROOT


def main() -> None:
    p = argparse.ArgumentParser(prog="credit_risk")
    p.add_argument("--demo", action="store_true",
                   help="use synthetic data (results are NOT meaningful; for trying the code only)")
    args = p.parse_args()
    if args.demo:
        from .synthetic import generate
        demo = ROOT / "data" / "demo"
        generate(demo / "raw", n=20_000)
        features.main(demo / "raw", demo / "features.parquet")
        train.main(demo / "features.parquet", demo / "models", demo / "results", charts=False)
        print("\nDemo finished. Outputs are in data/demo/ (synthetic, not the project's results).")
        return
    features.main(RAW_DIR, FEATURES_PATH)
    train.main(FEATURES_PATH, MODELS_DIR, RESULTS_DIR)


if __name__ == "__main__":
    main()
