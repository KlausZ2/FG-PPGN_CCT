#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from molecule_gnn.config import load_config
from molecule_gnn.downstream_reporting import build_downstream_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the MoleculeNet transfer report")
    parser.add_argument("--config", default="configs/downstream.json")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    build_downstream_report(load_config(args.config), require_all=not args.allow_partial)


if __name__ == "__main__":
    main()
