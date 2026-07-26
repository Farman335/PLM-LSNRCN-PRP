"""
Stage-1 feature selection: LASSO (LassoCV) applied independently to each PLM
embedding, followed by fusion of the selected feature subsets.
"""

from __future__ import annotations
import argparse
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectFromModel


def load_and_label(feature_csvs: List[str], labels_fasta: str) -> pd.DataFrame:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from utils.dataset import parse_fasta_with_labels, load_feature_csv

    dfs = [load_feature_csv(p) for p in feature_csvs]
    merged = dfs[0]
    for df in dfs[1:]:
        merged = merged.merge(df, on="Sequence_ID", how="inner")

    ids, _, labels = parse_fasta_with_labels(labels_fasta)
    lab_df = pd.DataFrame({"Sequence_ID": ids, "label": labels})
    merged["Sequence_ID"] = merged["Sequence_ID"].astype(str)
    lab_df["Sequence_ID"] = lab_df["Sequence_ID"].astype(str)
    return merged.merge(lab_df, on="Sequence_ID", how="inner")


def lasso_select(X: np.ndarray, y: np.ndarray, feature_names: List[str], max_features: int = 150):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = LassoCV(cv=5, max_iter=5000, n_jobs=-1, random_state=42)
    model.fit(X_scaled, y)
    # Keep non-zero coefficients, then truncate to max_features by absolute weight
    coef = np.abs(model.coef_)
    nonzero_idx = np.where(coef > 1e-6)[0]
    if len(nonzero_idx) == 0:
        nonzero_idx = np.argsort(coef)[-max_features:]
    ranked = nonzero_idx[np.argsort(coef[nonzero_idx])[::-1]]
    selected = ranked[:max_features]
    return [feature_names[i] for i in selected], coef


def main():
    parser = argparse.ArgumentParser(description="LASSO feature selection + fusion")
    parser.add_argument("--features", nargs="+", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max_features_per_plm", type=int, default=100)
    args = parser.parse_args()

    df = load_and_label(args.features, args.labels)
    feature_cols = [c for c in df.columns if c not in ("Sequence_ID", "label")]
    X = df[feature_cols].values.astype(np.float32)
    y = df["label"].values.astype(np.float32)

    selected, coef = lasso_select(X, y, feature_cols, max_features=args.max_features_per_plm * 4)
    print(f"LASSO retained {len(selected)} features")

    ranking = pd.DataFrame({
        "Feature": selected,
        "Abs_Coefficient": [coef[feature_cols.index(f)] for f in selected],
    })
    ranking["Rank"] = range(1, len(ranking) + 1)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    ranking.to_csv(Path(args.output).with_name("lasso_ranking.csv"), index=False)

    reduced = df[["Sequence_ID", "label"] + selected]
    reduced.to_csv(args.output, index=False)
    print(f"Saved fused LASSO-selected matrix → {args.output}")


if __name__ == "__main__":
    main()
