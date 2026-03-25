# admet-prediction

**Phase 17 — ADMET Property Prediction**
Track 1 — Cheminformatics Core

Computes six ADMET-relevant physicochemical descriptors, derives Lipinski RO5 and
Veber rule labels, then trains RandomForest classifiers to predict those labels.
Bridges Phase 10's rule-based filtering with an ML layer.

## Descriptors and rules

| Descriptor | RDKit function | RO5 threshold | Veber threshold |
|---|---|---|---|
| MW | `Descriptors.MolWt` | ≤ 500 | — |
| LogP | `Descriptors.MolLogP` | ≤ 5 | — |
| HBD | `Descriptors.NumHDonors` | ≤ 5 | — |
| HBA | `Descriptors.NumHAcceptors` | ≤ 10 | — |
| TPSA | `Descriptors.TPSA` | — | ≤ 140 |
| RotBonds | `Descriptors.NumRotatableBonds` | — | ≤ 10 |

- **ro5_pass**: number of RO5 violations ≤ 1
- **veber_pass**: TPSA ≤ 140 AND RotBonds ≤ 10

## Seed data

> The dataset mixes three compound types:
> - **4 real drug names** (sotorasib, adagrasib, divarasib, olomorasib) — blank SMILES, skipped by loader
> - **7 synthetic acrylamide-aniline analogues** from Phases 15–16 — small fragments, all pass RO5 and Veber
> - **3 non-drug-like negatives** (decaglycine, PEG-12 diol, eicosane) — designed to fail at least one rule, providing class diversity for ML

## Quickstart

```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt

PYTHONUTF8=1 .venv\Scripts\python main.py --input data/kras_g12c_inhibitors.csv
```

On Windows PowerShell:

```powershell
$env:PYTHONUTF8=1
.venv\Scripts\python main.py --input data/kras_g12c_inhibitors.csv
```

## CLI flags

| Flag | Default | Description |
|---|---|---|
| `--input` | required | Path to compound CSV (compound_name, smiles) |
| `--output-dir` | output | Output directory |

## Outputs

| File | Description |
|---|---|
| `output/admet_descriptors.csv` | 6 descriptors + ro5_violations + ro5_pass + veber_pass per compound |
| `output/admet_radar.png` | Polar radar of 6 normalized descriptors, one polygon per compound |
| `output/admet_importance.png` | Feature importance bar charts (one per trained label, Blues colormap) |

## ML notes

- **Two separate RandomForest models** (one per label): cleaner than `MultiOutputClassifier`
  for per-label importance extraction
- **LOO-CV** (Leave-One-Out cross-validation): honest accuracy estimate for small N
- **Training accuracy = 1.0** is expected — the model memorizes the training set;
  LOO-CV accuracy is the only meaningful metric here
- With ≤12 compounds, LOO-CV accuracy is noisy — treat it as directional, not absolute
- If all compounds share one class for a label, training is skipped with a warning

## Import ordering notes

Preserved from prior phases in this series:
- Windows UTF-8 fix applied before all other imports
- `matplotlib.use("Agg")` called after `import matplotlib`, before `import matplotlib.pyplot`
- `RDLogger.DisableLog("rdApp.*")` suppresses RDKit C++ output

## RDKit install

`conda install -c conda-forge rdkit` is the recommended path.
`pip install rdkit` works on most modern systems (Python 3.8+).
