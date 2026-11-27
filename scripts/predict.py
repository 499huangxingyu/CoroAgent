#!/usr/bin/env python3
"""Inference / evaluation with an existing downstream checkpoint.

Example:
    python scripts/predict.py --config configs/predict_mace.yaml --set threshold=youden
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from corofound.engine import predict  # noqa: E402
from corofound.utils import load_config  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", nargs="*", default=[], help="key=value overrides")
    args = parser.parse_args()
    predict.run(load_config(args.config, args.set))


if __name__ == "__main__":
    main()
