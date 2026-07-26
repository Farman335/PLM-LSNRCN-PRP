#!/usr/bin/env python
"""
Independent-test evaluation + optional SHAP for LSNRCN.
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models.lsnrcn import LSNRCN, FeatureDataset
from utils.metrics import compute_all_metrics, print_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_features", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--shap", action="store_true")
    parser.add_argument("--output_dir", default="results")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device)

    df = pd.read_csv(args.test_features)
    feature_cols = [c for c in df.columns if c not in ("Sequence_ID", "label")]
    X = df[feature_cols].values.astype(np.float32)
    y = df["label"].values.astype(np.int64) if "label" in df.columns else None
    ids = df["Sequence_ID"].tolist() if "Sequence_ID" in df.columns else list(range(len(df)))

    scaler = StandardScaler()
    scaler.mean_ = ckpt["scaler_mean"]
    scaler.scale_ = ckpt["scaler_scale"]
    scaler.n_features_in_ = len(scaler.mean_)
    X = scaler.transform(X).astype(np.float32)

    model = LSNRCN(
        input_channels=1,
        seq_len=ckpt.get("seq_len", X.shape[1]),
        num_classes=2,
    ).to(device)
    model.load_state_dict(ckpt["model_state"], strict=False)
    model.eval()

    loader = DataLoader(
        FeatureDataset(X, y if y is not None else np.zeros(len(X), dtype=np.int64)),
        batch_size=args.batch_size,
    )

    all_pred, all_true, all_proba = [], [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            logits = model(xb)
            proba = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            pred = logits.argmax(dim=1).cpu().numpy()
            all_pred.append(pred)
            all_true.append(yb.numpy())
            all_proba.append(proba)

    y_pred = np.concatenate(all_pred)
    y_proba = np.concatenate(all_proba)

    if y is not None:
        y_true = np.concatenate(all_true)
        metrics = compute_all_metrics(y_true, y_pred, y_proba)
        print_metrics(metrics, title="Independent Test Set")
        out = pd.DataFrame({
            "Sequence_ID": ids,
            "True_Label": y_true,
            "Predicted_Label": y_pred,
            "Probability": y_proba,
        })
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        out.to_csv(Path(args.output_dir) / "predictions.csv", index=False)
        print(f"Predictions → {args.output_dir}/predictions.csv")

    if args.shap:
        try:
            import shap
            print("Computing SHAP values …")
            background = X[: min(50, len(X))]
            def f(x):
                t = torch.tensor(x, dtype=torch.float32).unsqueeze(1).to(device)
                with torch.no_grad():
                    return torch.softmax(model(t), dim=1)[:, 1].cpu().numpy()
            explainer = shap.KernelExplainer(f, background)
            shap_vals = explainer.shap_values(X[: min(80, len(X))], nsamples=80)
            mean_abs = np.abs(shap_vals).mean(axis=0)
            shap_df = pd.DataFrame({
                "Feature": feature_cols,
                "Mean_Abs_SHAP": mean_abs,
            }).sort_values("Mean_Abs_SHAP", ascending=False)
            shap_df.to_csv(Path(args.output_dir) / "shap_importance.csv", index=False)
            print(shap_df.head(20).to_string(index=False))
        except Exception as e:
            print(f"SHAP failed: {e}")


if __name__ == "__main__":
    main()
