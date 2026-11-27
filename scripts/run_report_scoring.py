#!/usr/bin/env python3
"""Report-based MACE risk scoring (prob-interval mapping).

Example:
    export DEEPSEEK_API_KEY=sk-...
    python scripts/run_report_scoring.py --config configs/report_scoring_mace.yaml
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from corofound.reporting import scorer  # noqa: E402
from corofound.utils import load_config  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", nargs="*", default=[], help="key=value overrides")
    args = parser.parse_args()
    scorer.run(load_config(args.config, args.set))


if __name__ == "__main__":
    main()
