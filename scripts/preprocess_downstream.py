#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from molecule_gnn.config import load_config
from molecule_gnn.downstream import preprocess_downstream_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess configured MoleculeNet datasets")
    parser.add_argument("--config", default="configs/downstream.json")
    parser.add_argument(
        "--dataset", default="all", help="all or a comma-separated dataset list"
    )
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    names = (
        list(cfg["datasets"])
        if args.dataset == "all"
        else [name.strip() for name in args.dataset.split(",") if name.strip()]
    )
    unknown = sorted(set(names) - set(cfg["datasets"]))
    if unknown:
        raise ValueError(f"Unknown datasets: {unknown}")
    for name in names:
        preprocess_downstream_dataset(cfg, name, args.workers)


if __name__ == "__main__":
    main()
