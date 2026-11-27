# Samples — Shanghai MACE (5 patients)

Five de-identified Shanghai MACE test patients, ready to run the report-based
prognosis scoring pipeline end-to-end. Each patient has:

* a 3D CCTA volume `{patient_id}_SMART_PHASE.nii` (`96 x 128 x 128`);
* a `samples.csv` row with the DL MACE probability, the CTA report text, the
  clinical variables and the follow-up outcome.

## File layout

```
samples/
├── 10010189_SMART_PHASE.nii   # low  prob band (<0.20),  MACE = 0
├── 10169159_SMART_PHASE.nii   # low  prob band (<0.20),  MACE = 0
├── 10046930_SMART_PHASE.nii   # mid  prob band (0.20-0.55), MACE = 0
├── 10177269_SMART_PHASE.nii   # high prob band (>=0.55), MACE = 1
├── 10175222_SMART_PHASE.nii   # high prob band (>=0.55), MACE = 1
├── samples.csv
└── demo_scoring.py
```

## `samples.csv` columns

| column | meaning |
|---|---|
| `patient_id` | patient identifier |
| `image_file` | CCTA volume file name |
| `prob` | deep-learning MACE probability (softmax, class 1) |
| `report_text` | CTA report (`description: ... conclusion: ...`), input to the LLM scorer |
| `Age_years` / `Sex_0F_1M` | demographics |
| `Diabetes_0No_1Yes` / `Hypertension_0No_1Yes` / `Dyslipidemia_0No_1Yes` / `Smoking_0NonCurrent_1Current` | clinical risk factors |
| `interval_month` | follow-up time (months) |
| `MACE` / `Cutoff_MACE` / `MACE_label_0No_1Yes_49mo` | outcome labels |

## Run the prognosis decision scoring

```bash
cd CoroFound

# rule-based fallback (no API key needed)
python samples/demo_scoring.py

# or with the LLM (DeepSeek / OpenAI-compatible)
export DEEPSEEK_API_KEY=sk-...
python samples/demo_scoring.py
```

The demo reads `samples.csv`, applies the adaptive prob-interval mapping
(`<0.20 → {0,1}`, `0.20–0.55 → {1}`, `≥0.55 → {1,2}`) and prints, for each
patient, the risk score (0/1/2), the prob influence, uncertainty flag, and the
ESC-CCS recommendation + follow-up plan.

The same inputs (`report_text` + `prob`) drive the full batch pipeline:

```bash
# write an input json from the samples, then score + analyse
python - <<'PY'
import csv, json
rows = list(csv.DictReader(open("samples/samples.csv", encoding="utf-8-sig")))
records = [{"id": r["patient_id"], "gt": "None", "pred": r["report_text"], "prob": float(r["prob"])} for r in rows]
json.dump(records, open("samples/sample_input.json", "w"), indent=2, ensure_ascii=False)
PY

python scripts/run_report_scoring.py --config configs/report_scoring_mace.yaml \
    --set input_json=samples/sample_input.json labels_csv=samples/samples.csv \
         id_column=patient_id time_column=interval_month label_column=Cutoff_MACE \
         name=MACE_scores out_dir=outputs/report_scoring_demo
```

> Note: the CCTA volumes are provided for completeness / downstream-feature
> extraction. The prognosis scoring demo only needs `prob` + `report_text`
> (both already in `samples.csv`), so it runs without loading the images.
