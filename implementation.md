# Phase 17 — ADMET Property Prediction

**Version:** 1.1 (as-built)
**Author:** Kerwyn Medrano
**Date:** 2026-03-25
**Track:** Track 1 — Cheminformatics Core
**Tier:** Micro (2–3 hrs)
**API Cost:** $0.00 — pure RDKit + pandas + sklearn + matplotlib

---

## 1. Project Overview

### Goal

Compute ADMET-relevant physicochemical descriptors for a set of compounds, then
train a simple multi-label classifier to predict which Lipinski/Veber rules each
compound passes or fails. Extend Phase 10's rule-based filter with an ML layer that
can score novel compounds without recomputing all descriptors.

```bash
python main.py --input data/kras_g12c_inhibitors.csv
```

Outputs:
- `output/admet_descriptors.csv` — per-compound descriptor values + rule pass/fail labels
- `output/admet_radar.png` — radar chart of normalized descriptors (Phase 10 pattern)
- `output/admet_importance.png` — feature importance bar chart from RandomForest

### What This Phase Teaches

| Concept | Detail |
|---|---|
| ADMET descriptors | MW, LogP, HBD, HBA, TPSA, RotBonds — standard Lipinski/Veber set |
| Rule-based labels | RO5 pass/fail (≤1 violation), Veber pass/fail (TPSA≤140, RotBonds≤10) |
| Multi-label classification | Train one RandomForestClassifier per rule; predict on same set |
| Feature importance | `model.feature_importances_` reveals which descriptors drive each rule |
| Training-set evaluation | With small N, use LOO-CV to get honest accuracy estimate |

### Domain Context

ADMET (Absorption, Distribution, Metabolism, Excretion, Toxicity) properties
determine whether a drug can reach its target and be safely dosed. The Lipinski
Rule of Five (MW≤500, LogP≤5, HBD≤5, HBA≤10) and Veber rules (TPSA≤140,
RotBonds≤10) are the canonical oral bioavailability filters.

This phase bridges rule-based filtering (Phase 10) and predictive ML — a compound
not yet synthesized can be scored by descriptors alone.

---

## 2. Architecture

```
admet-prediction/
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   └── kras_g12c_inhibitors.csv
└── output/
    ├── admet_descriptors.csv
    ├── admet_radar.png
    └── admet_importance.png
```

---

## Key Concepts
- **ADMET descriptors**: Six physicochemical properties (MW, LogP, HBD, HBA, TPSA, RotBonds) computed via `RDKit.Chem.Descriptors` for oral bioavailability prediction
- **Rule-based classification**: Lipinski RO5 (violations <= 1) and Veber rules (TPSA <= 140, RotBonds <= 10) applied as binary pass/fail labels
- **Multi-label RandomForest**: One `RandomForestClassifier(n_estimators=100, random_state=42)` trained per rule label to predict pass/fail from descriptors
- **Leave-One-Out cross-validation**: `sklearn.model_selection.LeaveOneOut` provides honest accuracy estimates on small datasets (N=10)
- **Radar chart visualization**: Polar subplot with 6 normalized descriptor axes per compound, following the Phase 10/14 pattern

---

## 3. Input Format

Reuse the extended KRAS G12C CSV from Phases 15–16 (7 synthetic analogues + 4 real
drug blank rows), but only the SMILES column is needed for descriptor computation.
Real drugs are skipped (blank SMILES).

```csv
compound_name,smiles,pic50
sotorasib,,
...
analog_F,C=CC(=O)Nc1ccc(F)cc1,7.20
```

---

## 4. Descriptor Set

| Descriptor | RDKit function | Lipinski threshold | Veber threshold |
|---|---|---|---|
| MW | `Descriptors.MolWt` | ≤500 | — |
| LogP | `Descriptors.MolLogP` | ≤5 | — |
| HBD | `Descriptors.NumHDonors` | ≤5 | — |
| HBA | `Descriptors.NumHAcceptors` | ≤10 | — |
| TPSA | `Descriptors.TPSA` | — | ≤140 |
| RotBonds | `Descriptors.NumRotatableBonds` | — | ≤10 |

### Rule labels

```
ro5_pass = (violations ≤ 1)   # where violation = exceeding any of MW/LogP/HBD/HBA threshold
veber_pass = (TPSA ≤ 140) AND (RotBonds ≤ 10)
```

---

## 5. Module Specification

### `load_compounds(path)` → pd.DataFrame
- Validate compound_name, smiles; skip invalid/blank SMILES
- No pic50 required (ADMET is purely structure-based)
- Return df with compound_name, smiles, mol

### `compute_descriptors(df)` → pd.DataFrame
- Compute MW, LogP, HBD, HBA, TPSA, RotBonds for each mol
- Add rule labels: ro5_violations (int count), ro5_pass (bool), veber_pass (bool)
- Return descriptor df with compound_name as index

### `train_classifiers(desc_df)` → dict
- For each binary label (ro5_pass, veber_pass):
  - Features X = descriptor columns (MW, LogP, HBD, HBA, TPSA, RotBonds)
  - Label y = binary column
  - If all labels are the same class: log warning, skip training (cannot evaluate)
  - Fit `RandomForestClassifier(n_estimators=100, random_state=42)`
  - Compute LOO-CV accuracy with `cross_val_score(cv=LeaveOneOut())`
  - Return dict: {label: {"model": model, "loo_accuracy": float, "importances": Series}}

### `plot_radar(desc_df, output_path)`
- Same polar radar pattern as Phase 10 and Phase 14
- Axes = 6 descriptors normalized to [0,1] per axis (per-compound max)
- One polygon per compound
- `theta_offset=π/2`, `theta_direction=-1`
- Save 150 dpi

### `plot_importance(classifiers, output_path)`
- One subplot per trained label
- Horizontal bar chart of feature importances sorted descending
- Color bars by importance magnitude (RdYlGn or Blues)
- Title: "Feature Importances — {label}"
- Save 150 dpi

### `main()`
- `--input` (required)
- `--output-dir` (default: output)
- Print: descriptor table, rule labels, LOO-CV accuracy per label

---

## 6. Seed Data Note

The 7 synthetic analogues are small acrylamide-aniline fragments (MW ~150–300).
They will all pass RO5 and Veber trivially. This means all labels will be constant
(all True), making ML training impossible for those labels.

**Mitigation:** Add a small set of "drug-like negative" compounds that fail RO5
(e.g., a high-MW peptide-like molecule) and "non-drug-like" compounds that fail Veber
(high RotBonds, high TPSA). Use a mixed seed with 5 passes and 3 fails per rule to
ensure both classes are present.

Extended seed CSV: ~10–12 compounds mixing fragment hits (pass), drug-like leads
(pass), and non-drug-like reference compounds (fail).

---

## 7. Verification Checklist

```bash
python main.py --input data/kras_g12c_inhibitors.csv

# Expected:
# - admet_descriptors.csv: compound_name + 6 descriptors + ro5_violations + ro5_pass + veber_pass
# - At least 1 label has both True and False values (required for LOO-CV)
# - admet_radar.png: one polygon per compound saved
# - admet_importance.png: one subplot per label with feature importances
# - LOO-CV accuracy printed per label
```

---

## 8. Risks / Assumptions / Next Step

**Risks:**
- Small N (≤12 compounds) means LOO-CV accuracy is noisy — document clearly
- If all labels are one class after seed design, skip training and print warning
- RandomForest with 6 features on 10 rows is trivially overfittable — training
  accuracy will be 1.0; LOO-CV is the honest metric

**Assumptions:**
- All SMILES are valid RDKit-parseable structures
- Descriptors computed from 2D structures only (no 3D conformers needed)
- RO5 uses standard thresholds (no "2 of 5" variant)

**Next step:** Phase 18 — Docking Score vs Ligand Efficiency Analysis. Correlate
docking scores with pIC50 and compute ligand efficiency (LE = pIC50 / heavy atom count).

---

## 9. Actual Results (as-built)

### Run command
```bash
PYTHONUTF8=1 python main.py --input data/kras_g12c_inhibitors.csv
```

### Label distribution

| Label | True | False |
|---|---|---|
| ro5_pass | 8 | 2 (gly10, peg12_diol) |
| veber_pass | 7 | 3 (gly10, peg12_diol, eicosane) |

Note: eicosane passes RO5 (1 violation = LogP 8.05, which is ≤1 violation count) but
fails Veber (RotBonds=17 > 10).

### LOO-CV accuracy
- ro5_pass: 0.900 (9/10 correct)
- veber_pass: 0.800 (8/10 correct)

### Key insight
The one LOO miss for ro5_pass is likely peg12_diol (2 violations → False) being
mispredicted as True when it's held out — the model's only signal for distinguishing
peg12 from the True compounds is MW and HBA, both of which are borderline.

### Deviations from plan
- No deviations — all code patterns (matplotlib.colormaps, DataFrame.map, RDLogger)
  transferred cleanly from Phases 13–16.
- radar uses `squeeze=False` on the `plt.subplots(1,1,...)` call as specified.
