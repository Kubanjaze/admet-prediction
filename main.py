import sys

if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneOut, cross_val_score

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")


DESCRIPTOR_COLS = ["mw", "logp", "hbd", "hba", "tpsa", "rotbonds"]
LABEL_COLS = ["ro5_pass", "veber_pass"]


# ---------------------------------------------------------------------------
# 1. Data loading
# ---------------------------------------------------------------------------

def load_compounds(path: str) -> "pd.DataFrame":
    """
    Requires columns: compound_name, smiles.
    Skips rows with empty/invalid SMILES.
    Returns df with columns: compound_name, smiles, mol.
    """
    df = pd.read_csv(path)

    for col in ("compound_name", "smiles"):
        if col not in df.columns:
            print(f"ERROR: CSV missing required column: {col}")
            sys.exit(1)

    n_total = len(df)

    def _parse(row):
        smi = str(row["smiles"]) if pd.notna(row["smiles"]) else ""
        return Chem.MolFromSmiles(smi.strip()) if smi.strip() else None

    df["mol"] = df.apply(_parse, axis=1)
    invalid = df["mol"].isna().sum()

    for _, row in df[df["mol"].isna()].iterrows():
        reason = ("empty/blank SMILES"
                  if (pd.isna(row["smiles"]) or not str(row["smiles"]).strip())
                  else "invalid SMILES")
        print(f"  [SKIP] '{row['compound_name']}': {reason}")

    df = df[df["mol"].notna()].reset_index(drop=True)
    print(f"Loaded {n_total} rows — {len(df)} valid, {invalid} invalid/empty SMILES skipped.")
    return df[["compound_name", "smiles", "mol"]]


# ---------------------------------------------------------------------------
# 2. Descriptor computation + rule labels
# ---------------------------------------------------------------------------

def compute_descriptors(df: "pd.DataFrame") -> "pd.DataFrame":
    """
    Compute MW, LogP, HBD, HBA, TPSA, RotBonds and derive:
      ro5_violations, ro5_pass (violations <= 1), veber_pass.
    """
    rows = []
    for _, row in df.iterrows():
        mol = row["mol"]
        mw       = Descriptors.MolWt(mol)
        logp     = Descriptors.MolLogP(mol)
        hbd      = Descriptors.NumHDonors(mol)
        hba      = Descriptors.NumHAcceptors(mol)
        tpsa     = Descriptors.TPSA(mol)
        rotbonds = Descriptors.NumRotatableBonds(mol)

        violations = (
            int(mw > 500) + int(logp > 5) + int(hbd > 5) + int(hba > 10)
        )
        ro5_pass   = violations <= 1
        veber_pass = (tpsa <= 140) and (rotbonds <= 10)

        rows.append({
            "compound_name":  row["compound_name"],
            "smiles":         row["smiles"],
            "mw":             round(mw, 2),
            "logp":           round(logp, 3),
            "hbd":            int(hbd),
            "hba":            int(hba),
            "tpsa":           round(tpsa, 2),
            "rotbonds":       int(rotbonds),
            "ro5_violations": violations,
            "ro5_pass":       ro5_pass,
            "veber_pass":     veber_pass,
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. Classifier training with LOO-CV
# ---------------------------------------------------------------------------

def train_classifiers(desc_df: "pd.DataFrame") -> dict:
    """
    Train one RandomForestClassifier per label (ro5_pass, veber_pass).
    Uses LeaveOneOut CV for honest accuracy estimate.
    Skips labels where all examples share one class.
    Returns {label: {"model", "loo_accuracy", "importances"}}.
    """
    X = desc_df[DESCRIPTOR_COLS]
    classifiers: dict = {}

    for label in LABEL_COLS:
        y = desc_df[label].astype(int)
        unique_classes = y.unique()

        if len(unique_classes) < 2:
            print(f"  [WARN] '{label}': only one class ({bool(unique_classes[0])}) present — skipping training.")
            continue

        model = RandomForestClassifier(n_estimators=100, random_state=42)
        loo   = LeaveOneOut()
        loo_scores   = cross_val_score(model, X, y, cv=loo, scoring="accuracy")
        loo_accuracy = float(loo_scores.mean())

        # Fit on full dataset to extract feature importances
        model.fit(X, y)
        importances = pd.Series(model.feature_importances_, index=DESCRIPTOR_COLS)

        classifiers[label] = {
            "model":        model,
            "loo_accuracy": loo_accuracy,
            "importances":  importances,
        }
        print(f"  {label}: LOO accuracy = {loo_accuracy:.3f} (n={len(y)})")

    return classifiers


# ---------------------------------------------------------------------------
# 4. Radar chart  (Phase 10 / 14 pattern)
# ---------------------------------------------------------------------------

def plot_radar(desc_df: "pd.DataFrame", output_path: str) -> None:
    """
    Polar radar: one polygon per compound, axes = 6 descriptors.
    Per-axis normalization to [0, 1]; Phase 10 theta_offset / direction.
    """
    if desc_df.empty:
        print("  [SKIP] Radar: no data.")
        return

    N      = len(DESCRIPTOR_COLS)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]  # close polygon

    fig, axes = plt.subplots(1, 1, figsize=(8, 8),
                             subplot_kw=dict(polar=True), squeeze=False)
    ax = axes[0, 0]
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    # Per-axis max (guard against zero)
    max_vals = {d: (desc_df[d].max() if desc_df[d].max() > 0 else 1.0)
                for d in DESCRIPTOR_COLS}

    colors = ["#2196F3", "#4CAF50", "#F44336", "#FF9800", "#9C27B0",
              "#00BCD4", "#FF5722", "#795548", "#607D8B", "#E91E63"]

    for i, (_, row) in enumerate(desc_df.iterrows()):
        values  = [row[d] / max_vals[d] for d in DESCRIPTOR_COLS]
        values += values[:1]
        color   = colors[i % len(colors)]
        ax.plot(angles, values, color=color, linewidth=1.6, label=row["compound_name"])
        ax.fill(angles, values, color=color, alpha=0.07)

    # Max reference circle
    ax.plot(angles, [1.0] * (N + 1), color="#2c3e50", linestyle="--",
            linewidth=0.9, label="Max (1.0)")

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([d.upper() for d in DESCRIPTOR_COLS],
                       fontsize=10, fontweight="bold")
    ax.set_ylim(0, 1.15)
    ax.set_yticklabels([])
    ax.set_title("ADMET Descriptor Radar\n(per-axis normalized to max)",
                 fontsize=12, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.45, 1.15), fontsize=8)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output_path}")


# ---------------------------------------------------------------------------
# 5. Feature importance plot
# ---------------------------------------------------------------------------

def plot_importance(classifiers: dict, output_path: str) -> None:
    """
    One subplot per trained label; horizontal bar chart colored by Blues colormap.
    Placeholder figure if no classifiers were trained.
    """
    if not classifiers:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5,
                "No classifiers trained.\n"
                "(All labels had only one class — insufficient class diversity.)",
                ha="center", va="center", transform=ax.transAxes, fontsize=10)
        ax.axis("off")
        plt.tight_layout()
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved placeholder: {output_path}")
        return

    cmap = matplotlib.colormaps["Blues"]
    n    = len(classifiers)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5), squeeze=False)

    for i, (label, info) in enumerate(classifiers.items()):
        ax   = axes[0, i]
        imps = info["importances"].sort_values(ascending=False)

        # Normalize to [0.3, 0.9] of colormap range for contrast
        max_imp = imps.max() if imps.max() > 0 else 1.0
        bar_colors = [cmap(0.3 + 0.6 * (v / max_imp)) for v in imps]

        y_pos = list(range(len(imps)))
        ax.barh(y_pos, imps.tolist(), color=bar_colors,
                edgecolor="#333", linewidth=0.5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(imps.index.tolist(), fontsize=9)
        ax.set_xlabel("Feature Importance", fontsize=9)
        ax.set_title(
            f"Feature Importances — {label}\n(LOO acc: {info['loo_accuracy']:.2f})",
            fontsize=10, fontweight="bold",
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", linestyle="--", alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output_path}")


# ---------------------------------------------------------------------------
# 6. Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="ADMET Property Prediction — descriptors, rule labels, RF classifier",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input",      required=True,
                        help="Path to compound CSV (compound_name, smiles)")
    parser.add_argument("--output-dir", default="output",
                        help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    desc_csv  = os.path.join(args.output_dir, "admet_descriptors.csv")
    radar_png = os.path.join(args.output_dir, "admet_radar.png")
    imp_png   = os.path.join(args.output_dir, "admet_importance.png")

    # --- Load ---
    df = load_compounds(args.input)
    if df.empty:
        print("No valid compounds — exiting.")
        sys.exit(0)

    # --- Descriptors + labels ---
    desc_df = compute_descriptors(df)

    print("\nDescriptor + Label Summary:")
    print(
        desc_df[["compound_name"] + DESCRIPTOR_COLS +
                ["ro5_violations", "ro5_pass", "veber_pass"]].to_string(index=False)
    )

    print("\nLabel distribution:")
    for label in LABEL_COLS:
        counts = desc_df[label].value_counts().to_dict()
        print(f"  {label}: {counts}")

    desc_df.to_csv(desc_csv, index=False)
    print(f"\nSaved: {desc_csv}")

    # --- Train ---
    print("\nTraining classifiers (LOO-CV)...")
    classifiers = train_classifiers(desc_df)

    # --- Plots ---
    print("\nGenerating plots...")
    plot_radar(desc_df, radar_png)
    plot_importance(classifiers, imp_png)

    print("\nDone.")


if __name__ == "__main__":
    main()
