# PLM–LSNRCN–PRP: Plant Resistance Protein Prediction

**PLM–LSNRCN–PRP** is a two-tier feature-selection deep-learning framework for accurate identification of **Plant Resistance Proteins (PRPs)** from primary amino-acid sequences. It integrates multi-view protein language model (PLM) embeddings with LASSO + Local Fisher Discriminant Analysis (LFDA) and a **Lightweight Semi-Normalized Residual Capsule Network (LSNRCN)**.

> Paper: *A Two-Tier Feature Selection-based Deep Learning Model for Plant Resistance Protein Prediction via Protein Language Models and Lightweight Semi-Normalized Residual Capsule Network*

**Authors**: Wajdi Alghamdi, Farman Ali*, Tamim Alkhalifah, Amel Ksibi, Omar Alghushairy, Wided Bouchelligua

---

## Key Results (Independent Test Set)

| Model     | Accuracy | Sensitivity | Specificity | AUC   | MCC   |
|-----------|----------|-------------|-------------|-------|-------|
| CNN       | 83.14 %  | 81.41 %     | 82.75 %     | 88.31 | 0.724 |
| TCN       | 84.26 %  | 84.63 %     | 84.26 %     | 89.13 | 0.732 |
| PCNN      | 85.36 %  | 84.75 %     | 86.18 %     | 89.86 | 0.742 |
| **LSNRCN**| **87.81 %** | **86.38 %** | **87.93 %** | **91.43** | **0.767** |

---

## Repository Structure

```
PLM-LSNRCN-PRP/
├── data/
│   ├── Training_dataset.txt              # 1,724 PRP + 1,643 non-PRP
│   ├── Testing_dataset.txt               # 739 PRP + 704 non-PRP
│   ├── supplementary_file1_LASSO_ranks.xlsx
│   └── supplementary_file2_LFDA_ranks.csv
├── feature_extraction/
│   ├── extract_tape.py
│   ├── extract_seqvec.py
│   ├── extract_unirep.py
│   └── extract_esm2.py
├── feature_selection/
│   ├── lasso_selection.py
│   └── lfda_reduction.py
├── models/
│   └── lsnrcn.py                         # Lightweight Semi-Normalized Residual Capsule Network
├── utils/
│   ├── dataset.py
│   └── metrics.py
├── train.py
├── evaluate.py
├── requirements.txt
└── README.md
```

---

## Installation

```bash
git clone https://github.com/Farman335/PLM-LSNRCN-PRP.git
cd PLM-LSNRCN-PRP
pip install -r requirements.txt
```

**Notes**
- ESM-2 (650M), UniRep and TAPE require significant disk space and preferably a GPU.
- First run downloads pretrained weights from Hugging Face / TAPE.

---

## Quick Start

### 1. Extract PLM embeddings

```bash
# TAPE-Transformer
python feature_extraction/extract_tape.py \
    --fasta data/Training_dataset.txt \
    --output results/tape_train.csv

# SeqVec
python feature_extraction/extract_seqvec.py \
    --fasta data/Training_dataset.txt \
    --output results/seqvec_train.csv

# UniRep (1900-D)
python feature_extraction/extract_unirep.py \
    --fasta data/Training_dataset.txt \
    --output results/unirep_train.csv

# ESM-2 (1280-D)
python feature_extraction/extract_esm2.py \
    --fasta data/Training_dataset.txt \
    --output results/esm2_train.csv
```

Repeat for the independent test set.

### 2. Two-tier feature selection

```bash
# Stage 1 – LASSO (per PLM, then fuse)
python feature_selection/lasso_selection.py \
    --features results/tape_train.csv results/seqvec_train.csv \
               results/unirep_train.csv results/esm2_train.csv \
    --labels data/Training_dataset.txt \
    --output results/lasso_selected.csv

# Stage 2 – LFDA
python feature_selection/lfda_reduction.py \
    --input results/lasso_selected.csv \
    --output results/lfda_features.csv \
    --n_components 100
```

### 3. Train LSNRCN

```bash
python train.py \
    --train_features results/lfda_features.csv \
    --epochs 50 \
    --batch_size 32 \
    --save_dir results/checkpoints
```

### 4. Evaluate + SHAP

```bash
python evaluate.py \
    --test_features results/lfda_features_test.csv \
    --checkpoint results/checkpoints/best_lsnrcn.pt \
    --shap
```

---

## Model Architecture (LSNRCN)

1. **Residual Blocks** – two residual convolutional blocks that extract hierarchical local patterns while improving gradient flow.
2. **Primary Capsule Layer** – converts feature maps into capsules with dynamic routing and squash nonlinearity.
3. **Semi-Normalization** – constrains capsule vector magnitudes to stabilize training and reduce routing overhead.
4. **Fully-connected head** – produces the final binary prediction (PRP vs non-PRP).

---

## Datasets

Sequences were retrieved from UniProt, filtered with CD-HIT at 40 % identity, and cleaned of ambiguous residues and extreme lengths.

| Set               | PRP   | non-PRP | Total |
|-------------------|-------|---------|-------|
| Training          | 1 724 | 1 643   | 3 367 |
| Independent Test  | 739   | 704     | 1 443 |

Labels in headers: `|1` = PRP, `|2` = non-PRP.

---

## Citation

```bibtex
@article{alghamdi2026plm,
  title={A Two-Tier Feature Selection-based Deep Learning Model for Plant Resistance Protein Prediction via Protein Language Models and Lightweight Semi-Normalized Residual Capsule Network},
  author={Alghamdi, Wajdi and Ali, Farman and Alkhalifah, Tamim and Ksibi, Amel and Alghushairy, Omar and Bouchelligua, Wided},
  journal={Applied Soft Computing},
  year={2026}
}
```

---

## License

MIT License – free for academic and research use.

## Contact

- Farman Ali – farman335@yahoo.com / farman.buic@bahria.edu.pk

**GitHub**: https://github.com/Farman335/PLM-LSNRCN-PRP
