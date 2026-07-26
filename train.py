#!/usr/bin/env python
"""
End-to-end training script for LSNRCN (PLM-LSNRCN-PRP).
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models.lsnrcn import LSNRCN, FeatureDataset
from utils.metrics import compute_all_metrics, print_metrics


def load_features(csv_path: str):
    df = pd.read_csv(csv_path)
    if "label" not in df.columns:
        raise ValueError("CSV must contain a 'label' column")
    feature_cols = [c for c in df.columns if c not in ("Sequence_ID", "label")]
    X = df[feature_cols].values.astype(np.float32)
    y = df["label"].values.astype(np.int64)
    return X, y, feature_cols


def main():
    parser = argparse.ArgumentParser(description="Train LSNRCN")
    parser.add_argument("--train_features", required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--save_dir", default="results/checkpoints")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    X, y, feat_names = load_features(args.train_features)
    print(f"Loaded {X.shape[0]} samples, {X.shape[1]} features")

    scaler = StandardScaler()
    X = scaler.fit_transform(X).astype(np.float32)

    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=args.val_ratio, stratify=y, random_state=args.seed
    )

    train_loader = DataLoader(FeatureDataset(X_tr, y_tr), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(FeatureDataset(X_val, y_val), batch_size=args.batch_size)

    model = LSNRCN(
        input_channels=1,
        seq_len=X.shape[1],
        num_classes=2,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    best_acc = 0.0
    Path(args.save_dir).mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        # Validation
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb).argmax(dim=1)
                correct += (pred == yb).sum().item()
                total += yb.numel()
        acc = correct / max(1, total)
        print(f"[Epoch {epoch:03d}] loss={total_loss/len(train_loader):.4f}  val_acc={acc*100:.2f}%")

        if acc > best_acc:
            best_acc = acc
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "scaler_mean": scaler.mean_,
                    "scaler_scale": scaler.scale_,
                    "feature_names": feat_names,
                    "seq_len": X.shape[1],
                },
                Path(args.save_dir) / "best_lsnrcn.pt",
            )

    print(f"Best validation accuracy: {best_acc*100:.2f}%")
    print(f"Model saved to {args.save_dir}/best_lsnrcn.pt")


if __name__ == "__main__":
    main()
