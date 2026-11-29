#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from molecule_gnn.config import load_config
from molecule_gnn.training import run_training


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one ZINC-250K model")
    parser.add_argument("--config", default="configs/experiment.json")
    parser.add_argument(
        "--model", required=True, choices=("fg_ppgn", "ppgn", "gin_plus_rwse")
    )
    args = parser.parse_args()
    run_training(load_config(args.config), args.model)


if __name__ == "__main__":
    main()
