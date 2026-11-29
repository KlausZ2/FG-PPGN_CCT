#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from molecule_gnn.config import load_config
from molecule_gnn.preprocess import preprocess_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess ZINC-250K molecular graphs")
    parser.add_argument("--config", default="configs/experiment.json")
    parser.add_argument("--limit", type=int, default=None, help="Development-only row limit")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    preprocess_dataset(cfg, limit=args.limit, workers=args.workers)


if __name__ == "__main__":
    main()
