"""
Extract TAPE-Transformer (ProtBERT-style) embeddings for PLM-LSNRCN-PRP.
Uses Rostlab/prot_bert as a practical TAPE-compatible backbone.
Output dimension: 1024
"""

from __future__ import annotations
import argparse
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm
from Bio import SeqIO
from transformers import BertModel, BertTokenizer


def embed_sequences(fasta_path: str, output_csv: str, batch_size: int = 4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    tokenizer = BertTokenizer.from_pretrained("Rostlab/prot_bert", do_lower_case=False)
    model = BertModel.from_pretrained("Rostlab/prot_bert").to(device).eval()

    records = list(SeqIO.parse(fasta_path, "fasta"))
    ids, embeddings = [], []

    for i in tqdm(range(0, len(records), batch_size), desc="TAPE"):
        batch = records[i : i + batch_size]
        seqs = [" ".join(list(str(r.seq).replace(" ", "").upper())) for r in batch]
        tokens = tokenizer(
            seqs, return_tensors="pt", padding=True, truncation=True, max_length=512
        )
        input_ids = tokens.input_ids.to(device)
        attention_mask = tokens.attention_mask.to(device)

        with torch.no_grad():
            out = model(input_ids=input_ids, attention_mask=attention_mask)
            # CLS token representation
            for j, rec in enumerate(batch):
                emb = out.last_hidden_state[j, 0].cpu().numpy()
                ids.append(rec.id.split("|")[0])
                embeddings.append(emb)

    dim = embeddings[0].shape[0]
    df = pd.DataFrame(embeddings, columns=[f"TAPE_F{k+1}" for k in range(dim)])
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
