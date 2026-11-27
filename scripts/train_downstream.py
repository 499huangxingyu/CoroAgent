#!/usr/bin/env python3
"""Downstream adaptation (frozen encoder + MLP head).

Examples:
    python scripts/train_downstream.py --config configs/downstream_mace.yaml
    python scripts/train_downstream.py --config configs/downstream_plaque.yaml \
        --set device=cuda:1 epochs=60
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from corofound.engine import train_downstream  # noqa: E402
from corofound.utils import load_config  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", nargs="*", default=[], help="key=value overrides")
    args = parser.parse_args()
    train_downstream.run(load_config(args.config, args.set))


if __name__ == "__main__":
    main()
