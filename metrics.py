"""
Dataset utilities for PLM-LSNRCN-PRP.
"""

from __future__ import annotations
from pathlib import Path
from typing import Tuple, List, Optional

import numpy as np
import pandas as pd
from Bio import SeqIO


def parse_fasta_with_labels(fasta_path: str | Path) -> Tuple[List[str], List[str], List[int]]:
    """
    Parse FASTA-style file. Header format: >ID|label  (1 = PRP, 2 = non-PRP).
    Returns ids, sequences, binary labels (0 = PRP, 1 = non-PRP).
    """
    ids, sequences, labels = [], [], []
    for rec in SeqIO.parse(str(fasta_path), "fasta"):
        header = rec.id
        if "|" in header:
            seq_id, lab = header.rsplit("|", 1)
            try:
                lab_int = int(lab)
            except ValueError:
                lab_int = 1
        else:
            seq_id = header
            lab_int = 1
        binary = 0 if lab_int == 1 else 1
        ids.append(seq_id)
        sequences.append(str(rec.seq).replace(" ", "").upper())
        labels.append(binary)
    return ids, sequences, labels


def load_feature_csv(csv_path: str | Path, id_col: str = "Sequence_ID") -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if id_col not in df.columns:
        for alt in ["Sequence ID", "ID", "id", "header"]:
            if alt in df.columns:
                df = df.rename(columns={alt: id_col})
                break
    return df


def merge_features(feature_dfs: List[pd.DataFrame], id_col: str = "Sequence_ID") -> pd.DataFrame:
    merged = feature_dfs[0]
    for df in feature_dfs[1:]:
        merged = merged.merge(df, on=id_col, how="inner")
    return merged


def features_to_numpy(
    df: pd.DataFrame,
    id_col: str = "Sequence_ID",
    label_col: Optional[str] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], List[str]]:
    ids = df[id_col].tolist() if id_col in df.columns else list(range(len(df)))
    drop = [id_col]
    y = None
    if label_col and label_col in df.columns:
        y = df[label_col].values.astype(np.int64)
        drop.append(label_col)
    X = df.drop(columns=[c for c in drop if c in df.columns], errors="ignore")
    X = X.select_dtypes(include=[np.number]).values.astype(np.float32)
    return X, y, ids
