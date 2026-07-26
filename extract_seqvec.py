"""
Extract ESM-2 (650M) embeddings for PLM-LSNRCN-PRP.
Output: CSV with Sequence_ID + ESM2_F1 … ESM2_F1280
"""

from __future__ import annotations
import argparse
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm
from Bio import SeqIO

try:
    import esm
except ImportError:
    raise ImportError("Install fair-esm:  pip install fair-esm")


def embed_sequences(fasta_path: str, output_csv: str, batch_size: int = 4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model = model.to(device).eval()
    batch_converter = alphabet.get_batch_converter()

    records = list(SeqIO.parse(fasta_path, "fasta"))
    ids, embeddings = [], []

    for i in tqdm(range(0, len(records), batch_size), desc="ESM-2"):
        batch = records[i : i + batch_size]
        data = [(rec.id, str(rec.seq).replace(" ", "").upper()) for rec in batch]
        _, batch_strs, batch_tokens = batch_converter(data)
        batch_tokens = batch_tokens.to(device)

        with torch.no_grad():
            results = model(batch_tokens, repr_layers=[33], return_contacts=False)
        token_repr = results["representations"][33]

        for j, rec in enumerate(batch):
            seq_len = len(batch_strs[j])
            emb = token_repr[j, 1 : seq_len + 1].mean(0).cpu().numpy()
            ids.append(rec.id.split("|")[0])
            embeddings.append(emb)

    df = pd.DataFrame(embeddings, columns=[f"ESM2_F{k+1}" for k in range(1280)])
    df.insert(0, "Sequence_ID", ids)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"Saved {df.shape} → {output_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fasta", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch_size", type=int, default=4)
    args = parser.parse_args()
    embed_sequences(args.fasta, args.output, args.batch_size)
