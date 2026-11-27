#!/usr/bin/env python3
"""Stage-1 pretraining entry point.

Usage:
    torchrun --nproc_per_node=4 scripts/train_stage1.py --config configs/stage1.yaml
    python scripts/train_stage1.py --config configs/stage1.yaml --set lr=1e-6 batch_size=2
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from corofound.engine import train_stage1  # noqa: E402
from corofound.utils import load_config  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", nargs="*", default=[], help="key=value overrides")
    args = parser.parse_args()
    train_stage1.run(load_config(args.config, args.set))


if __name__ == "__main__":
    main()
