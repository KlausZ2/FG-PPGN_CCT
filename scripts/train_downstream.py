#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from molecule_gnn.config import load_config
from molecule_gnn.downstream_training import (
    INITIALIZATIONS,
    MODELS,
    run_downstream_training,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune one MoleculeNet run")
    parser.add_argument("--config", default="configs/downstream.json")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--initialization", choices=INITIALIZATIONS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.dataset not in cfg["datasets"]:
        raise ValueError(f"Unknown dataset: {args.dataset}")
    run_downstream_training(
        cfg,
        args.dataset,
        args.model,
        args.initialization,
        args.seed,
    )


if __name__ == "__main__":
    main()
