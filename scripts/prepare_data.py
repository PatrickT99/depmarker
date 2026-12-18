"""Build data/processed from the raw DepMap files (run download_data.py first)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import yaml

from depmarker.config import DEFAULT_CONFIG, PROCESSED_DIR, RAW_DIR
from depmarker.data import build_dataset, save_dataset

log = logging.getLogger("prepare_data")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--raw", type=Path, default=RAW_DIR)
    parser.add_argument("--out", type=Path, default=PROCESSED_DIR)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    data, screened = build_dataset(args.raw, cfg)
    save_dataset(data, screened, args.out)

    log.info("%d cell lines, %d lineages", len(data.lines), data.lines["lineage"].nunique())
    log.info("features:\n%s", data.features["type"].value_counts().to_string())
    log.info("screened genes:\n%s", screened["status"].value_counts().to_string())
    log.info("written to %s", args.out)


if __name__ == "__main__":
    main()
