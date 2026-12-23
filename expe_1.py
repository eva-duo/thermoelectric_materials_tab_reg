#!/usr/bin/env python3
"""Experiment 1: fair ZT interpolation comparison on ESTM.

All methods use the same shuffled row-level 3-fold split and full training fold.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tabpfgen"))

from compare_all_zt_baselines import parse_args, run

if __name__ == "__main__":
    args = parse_args()
    args.output = ROOT / "results" / "expe_1"
    run(args)
