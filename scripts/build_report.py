#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from molecule_gnn.config import load_config
from molecule_gnn.reporting import build_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build result tables and ML diagnostic plots")
    parser.add_argument("--config", default="configs/experiment.json")
    args = parser.parse_args()
    build_report(load_config(args.config))


if __name__ == "__main__":
    main()
