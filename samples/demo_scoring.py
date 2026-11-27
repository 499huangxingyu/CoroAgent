#!/usr/bin/env python3
"""End-to-end demo: report + DL probability -> MACE prognosis decision score.

Reads ``samples/samples.csv`` (5 Shanghai MACE patients), runs the adaptive
prob-interval-mapping scorer on each one, and prints the risk score (0/1/2)
together with the ESC-CCS-based recommendation and follow-up plan.

Usage:
    python samples/demo_scoring.py                # rule-based fallback (no key)
    DEEPSEEK_API_KEY=sk-... python samples/demo_scoring.py   # LLM scoring
"""

import csv
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from corofound.reporting.scorer import ReportScorer  # noqa: E402


PROMPT_PATH = os.path.join(
    REPO_ROOT, "corofound", "reporting", "prompts", "adaptive_prob_interval_mapping.md"
)


def prob_band(prob: float) -> str:
    if prob < 0.20:
        return "low (<0.20)"
    if prob < 0.55:
        return "mid (0.20-0.55)"
    return "high (>=0.55)"


def main():
    csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples.csv")
    scorer = ReportScorer(prompt_path=PROMPT_PATH)

    with open(csv_path, "r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))

    print("=" * 88)
    print("MACE prognosis decision scoring (adaptive prob-interval mapping)")
    print(f"LLM scoring: {'enabled' if scorer.available() else 'disabled -> rule-based fallback'}")
    print("=" * 88)

    for row in rows:
        pid = row["patient_id"]
        prob = float(row["prob"])
        result = scorer.score(row["report_text"], prob)

        print(f"\n--- patient {pid} ---")
        print(f"  DL MACE probability : {prob:.4f}  ({prob_band(prob)} band)")
        print(f"  Age {row['Age_years']} | Sex {row['Sex_0F_1M']} | "
              f"DM {row['Diabetes_0No_1Yes']} | HTN {row['Hypertension_0No_1Yes']} | "
              f"HLP {row['Dyslipidemia_0No_1Yes']} | Smoking {row['Smoking_0NonCurrent_1Current']}")
        print(f"  Follow-up {row['interval_month']} months | MACE {row['MACE_label_0No_1Yes_49mo']}")
        print(f"  RISK SCORE : {result['score']}  (prob_influence={result['prob_influence']}, "
              f"uncertainty={result['uncertainty']})")
        print(f"  reason     : {result['reason']}")
        if result.get("recommended_next_step"):
            print(f"  next step  : {result['recommended_next_step']}")
        if result.get("follow_up_plan"):
            print(f"  follow-up  : {result['follow_up_plan']}")

    print("\n" + "=" * 88)
    print("Score legend: 0 = normal/none, 1 = mild (medical mgmt), 2 = moderate-severe (intervention)")


if __name__ == "__main__":
    main()
