"""Report-based MACE risk scoring with adaptive prob-interval mapping.

Pipeline: CCTA report text + deep-learning MACE probability -> LLM (or rule-based
fallback) -> integer risk score in {0, 1, 2} plus recommendation fields.
"""

from __future__ import annotations

import csv
import json
import os
import re
import time
from typing import Dict, List, Optional

# Clinically oriented keywords for the deterministic fallback scorer (bilingual).
_SEVERE_TERMS = (
    "闭塞", "重度狭窄", "中重度", "左主干", "近段重度", "建议介入", "pci", "cabg",
    "支架内血栓", "再狭窄", "桥血管闭塞", "高危斑块", "斑块破裂", "溃疡", "夹层",
    "acs", "stemi", "nstemi", "急性心肌梗死", "急诊", "危急值", "≥50%", ">=50%",
    "occlusion", "severe stenosis", "moderate to severe", "moderate-severe",
    "left main", "in-stent", "restenosis", "high-risk plaque", "rupture", "ulcer",
    "dissection", "emergency", "critical value", "revascularization",
)
_MILD_TERMS = (
    "轻度狭窄", "斑块", "钙化", "内膜增厚", "心肌桥", "狭窄<50%", "<50%", "非钙化斑块",
    "mild stenosis", "plaque", "calcification", "calcified", "wall thickening",
    "myocardial bridge", "non-obstructive",
)
_NEGATIONS = ("无", "未见", "未见明确", "不存在", "阴性", "未发现", "no ", "without ", "not ", "absent")


def _extract_report(text: str) -> str:
    text = str(text)
    match = re.search(r"description\s*[:：](.*)", text, flags=re.S | re.I)
    if match:
        return match.group(1).strip()
    return text.strip()


def _has_negated(term: str, sentence: str) -> bool:
    idx = sentence.lower().find(term.lower())
    if idx <= 0:
        return False
    window = sentence[max(0, idx - 6): idx]
    return any(neg in window for neg in _NEGATIONS)


def rule_based_score(report: str, prob: float) -> Dict:
    """Deterministic fallback following the paper's adaptive prob-interval mapping.

    The severity described by the text decides the score *within* the band
    selected by ``prob`` (thresholds 0.20 / 0.55):
      * prob < 0.20   -> score in {0, 1}  (min(text_base, 1))
      * 0.20..0.55    -> score = 1        (text only checks consistency)
      * prob >= 0.55  -> score in {1, 2}  (max(text_base, 1))
    """
    text = _extract_report(report)
    sentences = [s for s in re.split(r"[。；;\n]", text) if s.strip()]

    text_base = 1 if any(term in text.lower() for term in _MILD_TERMS) else 0
    for sentence in sentences:
        low = sentence.lower()
        if any(term in low and not _has_negated(term, sentence) for term in _SEVERE_TERMS):
            text_base = 2
            break

    prob = float(prob)
    if prob < 0.20:
        score = min(text_base, 1)
        influence = "confirm"
    elif prob < 0.55:
        score = 1
        influence = "confirm"
    else:
        score = max(text_base, 1)
        influence = "upgrade" if score == 2 else "confirm"

    return {
        "score": int(score),
        "prob_influence": influence,
        "uncertainty": False,
        "reason": (f"rule-based fallback: prob={prob:.4f}, text-base={text_base}, "
                   f"band={'low' if prob < 0.20 else ('mid' if prob < 0.55 else 'high')}"),
        "recommended_next_step": "",
        "follow_up_plan": "",
        "_fallback": True,
    }


class ReportScorer:
    def __init__(
        self,
        prompt_path: str,
        model: str = "deepseek-v4-flash",
        base_url: str = "https://api.deepseek.com/v1",
        temperature: float = 0.0,
        max_tokens: int = 8000,
        timeout: int = 60,
        retries: int = 1,
        api_key: Optional[str] = None,
    ):
        self.prompt_template = open(prompt_path, "r", encoding="utf-8").read()
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.retries = retries
        self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")
        self.base_url = base_url
        self._client = None

    @property
    def client(self):
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=self.timeout)
        return self._client

    def available(self) -> bool:
        return bool(self.api_key)

    def _call_llm(self, report: str, prob: float) -> Dict:
        prompt = self.prompt_template.format(report_text=_extract_report(report), prob_value=prob)
        last_error = None
        for _ in range(self.retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                content = response.choices[0].message.content.strip()
                content = re.sub(r"^```(?:json)?|```$", "", content, flags=re.M).strip()
                payload = json.loads(content)
                return self._validate(payload, prob)
            except Exception as exc:  # network / parse errors -> retry then fallback
                last_error = exc
                time.sleep(0.5)
        raise RuntimeError(f"LLM scoring failed: {last_error}")

    @staticmethod
    def _validate(payload: Dict, prob: float) -> Dict:
        score = max(0, min(2, int(payload.get("score", 1))))
        # enforce the adaptive prob-interval hard constraints
        if prob < 0.20:
            score = min(score, 1)
        elif prob < 0.55:
            score = 1
        else:
            score = max(score, 1)
        return {
            "score": int(score),
            "prob_influence": str(payload.get("prob_influence", "confirm")),
            "uncertainty": bool(payload.get("uncertainty", False)),
            "reason": str(payload.get("reason", "")),
            "recommended_next_step": str(payload.get("recommended_next_step", "")),
            "follow_up_plan": str(payload.get("follow_up_plan", "")),
            "_fallback": False,
        }

    def score(self, report: str, prob: float) -> Dict:
        if not self.available():
            return rule_based_score(report, prob)
        try:
            return self._call_llm(report, prob)
        except Exception as exc:
            print(f"[warn] LLM failed ({exc}); using rule-based fallback", flush=True)
            return rule_based_score(report, prob)


def _load_labels(csv_path: Optional[str], id_col: str, time_col: str, label_col: str) -> Dict[str, Dict]:
    if not csv_path:
        return {}
    table = {}
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            key = str(row[id_col]).strip().lstrip("0") or "0"
            table[key] = {
                "time": row.get(time_col, ""),
                "cutoff_mace": row.get(label_col, ""),
            }
    return table


def run(cfg) -> None:
    out_dir = cfg.out_dir
    os.makedirs(out_dir, exist_ok=True)

    with open(cfg.input_json, "r", encoding="utf-8") as fh:
        records = json.load(fh)
    if cfg.get("limit"):
        records = records[: int(cfg.get("limit"))]
    labels = _load_labels(
        cfg.get("labels_csv"),
        cfg.get("id_column", "ID"),
        cfg.get("time_column", "interval_month"),
        cfg.get("label_column", "Cutoff_MACE"),
    )

    scorer = ReportScorer(
        prompt_path=cfg.prompt_path,
        model=cfg.get("model", "deepseek-v4-flash"),
        base_url=cfg.get("base_url", "https://api.deepseek.com/v1"),
        temperature=float(cfg.get("temperature", 0.0)),
        max_tokens=int(cfg.get("max_tokens", 8000)),
        retries=int(cfg.get("retries", 1)),
    )

    checkpoint_path = os.path.join(out_dir, "progress.json")
    done = {}
    if os.path.exists(checkpoint_path):
        with open(checkpoint_path, "r", encoding="utf-8") as fh:
            done = json.load(fh)

    results: List[Dict] = list(done.values())
    done_ids = set(done)
    for index, record in enumerate(records):
        record_id = str(record.get("id"))
        if record_id in done_ids:
            continue
        prob = float(record.get("prob", 0.5))
        result = scorer.score(record.get("pred", ""), prob)
        row = {
            "id": record_id,
            "gt": record.get("gt", "None"),
            "pred": record.get("pred", ""),
            "prob": prob,
            "interval_month": labels.get(record_id.lstrip("0"), {}).get("time", ""),
            "cutoff_mace": labels.get(record_id.lstrip("0"), {}).get("cutoff_mace", ""),
            **result,
        }
        results.append(row)
        done[record_id] = row
        with open(checkpoint_path, "w", encoding="utf-8") as fh:
            json.dump(done, fh, ensure_ascii=False)
        if (index + 1) % 10 == 0:
            print(f"[score] {index + 1}/{len(records)}", flush=True)

    name = cfg.get("name", "MACE_scores")
    with open(os.path.join(out_dir, f"{name}.json"), "w", encoding="utf-8") as fh:
        json.dump([{k: v for k, v in row.items() if not k.startswith("_")} for row in results], fh, indent=2, ensure_ascii=False)

    columns = [
        "id", "gt", "pred", "prob", "interval_month", "cutoff_mace", "score",
        "prob_influence", "reason", "uncertainty", "recommended_next_step", "follow_up_plan",
    ]
    with open(os.path.join(out_dir, f"{name}_summary.csv"), "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    print(f"[done] {len(results)} records -> {out_dir}", flush=True)
