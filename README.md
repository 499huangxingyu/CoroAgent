# CoroFound & CoroAgent

**CoroFound** is a coronary-specific 3D vision–language foundation model, and **CoroAgent** is a dual-agent framework that turns CCTA images into structured reports, longitudinal risk assessment, and guideline-informed management plans.

- **Two-stage pretraining** — Stage 1 learns cardiac priors from large-scale non-contrast chest CT; Stage 2 learns coronary-specific representations from CCTA with vessel-level and *unreality* supervision.
- **Strong transfer** — a frozen 1024-d image encoder powers vessel-level plaque/stenosis detection, in-stent restenosis, rapid plaque progression and MACE prediction.
- **Decision-making** — a report-based agent maps the four-year MACE probability to a 0/1/2 risk score and produces ESC-CCS-grounded next-step and follow-up plans.

---

## Highlights

| Component | Description |
|---|---|
| `CoroFoundCLIP` | 3D Swin Transformer image encoder + BERT text encoder, 768-d shared space |
| Stage 1 | cardiac-focused report restructuring + cardiac-relevance-weighted InfoNCE |
| Stage 2 | global InfoNCE + vessel-level unreality supervision (LM/LAD/LCX/RCA) |
| `CoroFoundClassifier` | frozen encoder + MLP head for downstream tasks |
| Report scoring | adaptive probability-interval mapping → risk score 0/1/2 + management plan |

---

## Installation

```bash
conda create -n corofound python=3.10 -y
conda activate corofound
pip install -r requirements.txt
pip install -e .
```

`torchvision` downloads the Kinetics-400 + ImageNet-22k Swin3D-B weights on first use
(set `image_weights: none` in a config when a CoroFound checkpoint is loaded immediately).

---

## Quick start

### 1. Inference with a released checkpoint

```bash
python scripts/predict.py --config configs/predict_mace.yaml
```

Outputs per-sample predictions (`test_log.csv`) and a summary to `outputs/predict_mace/`.

### 2. Report-based MACE scoring (prognosis decision)

```bash
# deterministic rule fallback (no API key needed)
python samples/demo_scoring.py

# LLM scoring (DeepSeek)
export DEEPSEEK_API_KEY=sk-...
python scripts/run_report_scoring.py --config configs/report_scoring_mace.yaml
python scripts/analyze_report_scores.py --config configs/analyze_scores_mace.yaml
```

The scorer combines the CTA report with the DL MACE probability via **adaptive
probability-interval mapping** (`<0.20 → {0,1}`, `0.20–0.55 → {1}`, `≥0.55 → {1,2}`)
and enforces the 2024 ESC CCS + 2023 Multimodality AUC guidelines. A Chinese prompt is
used by default; an English variant is available at
`corofound/reporting/prompts/adaptive_prob_interval_mapping_en.md`.

---

## Data formats

**Pretraining** — a JSON with `train` / `test` splits:

```json
{
  "train": [
    {"image": "path/to/volume_or_dir", "text": "path/to/report.txt",
     "hr": 1, "vessels": [0, 1, 0, 0]}
  ],
  "test": []
}
```

`image` may be a single `.nii(.gz)` file or a directory (one volume is sampled per epoch);
`vessels` are LMCA / LAD / LCX / RCA binary labels (Stage 2 only).

**Downstream classification** — a JSON with `path` / `label` records:

```json
{"train": [{"path": "path/to/volume.nii.gz", "label": 0}], "test": []}
```

Patient identity is the parent directory of `path`, used for patient-level splitting and bootstrap.

---

## Pretraining

```bash
# Stage 1 (chest CT)
torchrun --nproc_per_node=4 scripts/train_stage1.py --config configs/stage1.yaml

# Stage 2 (CCTA, initialised from Stage 1)
torchrun --nproc_per_node=4 scripts/train_stage2.py --config configs/stage2.yaml
```

Checkpoints are written to `outputs/stageN/checkpoint-<step>/model.safetensors` with the same
key layout as the released weights.

---

## Downstream tasks

```bash
# MACE prediction
python scripts/train_downstream.py --config configs/downstream_mace.yaml

# plaque progression prediction
python scripts/train_downstream.py --config configs/downstream_plaque.yaml

# export 1024-d features for LASSO-Cox survival modelling
python scripts/export_features.py --config configs/export_features_mace.yaml
```

The downstream engine follows the paper protocol: patient-level stratified 90/10 split →
select the best epoch on the internal validation subset → retrain on the full cohort → evaluate
once on the independent test set.

---

## Weights

Released checkpoints live in `weights/`:

| File | Purpose |
|---|---|
| `corofound_stage1.safetensors` | Stage-1 (chest CT) pretrained weights |
| `corofound_stage2.safetensors` | Stage-2 (CCTA) pretrained weights |
| `corofound_downstream_mace.pth` | downstream MACE classifier (example) |

Loading is shape-checked; legacy keys (`cls_linear.*`) and non-persistent buffers
(`relative_position_index`) are ignored automatically.

---

## Repository layout

```
CoroFound/
├── corofound/
│   ├── models/        # Swin3D encoder, CLIP model, classifier
│   ├── data/          # report restructuring, HU windowing, datasets
│   ├── engine/        # stage1/2 training, downstream train/predict/export
│   ├── evaluation/    # metrics, Youden, bootstrap, survival
│   ├── reporting/     # report scorer (LLM + rule fallback), analysis, prompts
│   └── utils/         # config, seed, checkpoint I/O, distributed
├── weights/           # released checkpoints
├── configs/           # ready-to-run YAML configs (edit paths to your data)
├── scripts/           # CLI entry points
└── samples/           # 5 demo patients + demo_scoring.py
```

---

## Configuration

All configs live in `configs/*.yaml`. Paths to *your* data are placeholders
(`your_path/...`); repo-relative paths (`weights/`, `corofound/reporting/prompts/`,
`outputs/`) work out of the box. Every script accepts `--set key=value` overrides, e.g.:

```bash
python scripts/predict.py --config configs/predict_mace.yaml --set device=cuda:1 threshold=youden
```

---

## License

Code is released for research use. Medical images, reports and labels are not included;
edit the `your_path/...` placeholders in `configs/` for your own data.
