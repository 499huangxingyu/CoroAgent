#!/usr/bin/env python3
"""Evaluate report-based MACE scores (AUC, risk stratification, survival)."""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from corofound.reporting import analysis  # noqa: E402
from corofound.utils import load_config  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", nargs="*", default=[], help="key=value overrides")
    args = parser.parse_args()
    analysis.run(load_config(args.config, args.set))


if __name__ == "__main__":
    main()
