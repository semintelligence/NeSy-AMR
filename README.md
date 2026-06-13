# NeSy-AMR

**Neuro-Symbolic Coverage Routing for Explainable Antimicrobial Resistance Prediction**

*Submitted to WABI 2026*

Sarika Jain · Sourav Yadav · Taha Sadikot

---

## Overview

NeSy-AMR is a neuro-symbolic dual-branch framework for predicting antimicrobial resistance (AMR) from whole-genome sequencing (WGS) data. It fuses raw genomic *k*-mer features with CARD knowledge graph embeddings via bidirectional cross-modal gating and threshold-based coverage routing. When CARD ontology coverage for a genome is low, the model routes it to a genomic fallback head, preventing unreliable symbolic grounding from degrading predictions.

**Key results on our 18,104-genome dataset (4 pathogen–antibiotic pairs):**
- Mean F1-macro: **0.7822** (best among KG-integrated neural methods)
- Mean AUROC: **0.8301**
- Provides named CARD-registered resistance determinants (OXA-23, KPC-2, CTX-M-1, etc.) — impossible with classical RF/SVM SHAP

---

## Repository Structure

```
NeSy-AMR/
├── Notebooks/
│   ├── Main_training.ipynb        # Local Jupyter — main NeSy-AMR training loop
│   ├── wabi-explainability.ipynb  # Kaggle — RF SHAP + entity ablation figures
│   ├── wabi-gnn.ipynb             # Kaggle — AMR-GNN baseline
│   └── wabi-hgt.ipynb             # Kaggle — KG-HGT baseline
│
├── Outputs/
│   ├── figures/                   # All paper figures (PNG)
│   │   ├── FIGURE3_unified_rf_shap.png
│   │   ├── FIGURE4_unified_entity_ablation.png
│   │   ├── roc_abaumannii.png
│   │   ├── roc_ecoli.png
│   │   ├── roc_kpneumoniae.png
│   │   ├── roc_mtuberculosis.png
│   │   ├── tau_ab.png
│   │   ├── tau_ec.png
│   │   ├── tau_kp.png
│   │   └── tau_mt.png
│   │
│   └── results/                   # CSV result files
│       ├── all_pairs_summary.csv
│       ├── amrgnn_vs_Nesyamr.csv
│       ├── kghgt_vs_Nesyamr_final.csv
│       ├── runtime_summary.csv
│       ├── Abaumannii_Carbapenem_tau_sweep.csv
│       ├── Ecoli_Multidrug_tau_sweep.csv
│       ├── Kpneumoniae_Carbapenems_tau_sweep.csv
│       └── Mtuberculosis_Isoniazid_tau_sweep.csv
│
└── README.md
```

---

## Dataset

The 18,104-genome dataset was assembled from three public sources:

| Source | What it provides | URL |
|--------|-----------------|-----|
| BV-BRC | WGS genome sequences (FASTA) + antibiogram phenotype labels | https://www.bv-brc.org/ |
| CARD 2023 | Resistance ontology (ARO entities + relations) | https://card.mcmaster.ca/ |

**The four pathogen–antibiotic pairs:**

| Pair | N | CARD Coverage | Primary Mechanism |
|------|---|---------------|-------------------|
| *K. pneumoniae* + Carbapenem | 4,504 | 64.0% | KPC/OXA carbapenemases |
| *M. tuberculosis* + Isoniazid | 4,528 | 73.6% | katG/inhA SNVs |
| *A. baumannii* + Carbapenem | 4,521 | 89.2% | OXA-23/OXA-24 |
| *E. coli* + Multidrug | 4,551 | 49.1% | MDR efflux; plasmid genes |

> **Note:** Raw FASTA files are large and not included here. Download genomes from BV-BRC using the genome IDs in the dataset. The assembled k-mer feature matrices, gene annotation matrices, and TransE embeddings are available on Kaggle (see below).

---

## Kaggle Datasets

The preprocessed inputs needed to run the notebooks are hosted on Kaggle:

| Dataset | Used by | Link |
|---------|---------|------|
| **KG-AMR 4 Pairs Dataset** | `Main_training.ipynb`, `wabi-gnn.ipynb`, `wabi-hgt.ipynb` | https://www.kaggle.com/datasets/souravydv25/kg-amr-experiment-1c-inputs |
| **nesy-amr-weights** | `wabi-explainability.ipynb` | https://www.kaggle.com/datasets/souravydv25/nesy-amr-weights |

---

## How to Run

### Notebook 1: `Main_training.ipynb` — Local Jupyter (Main NeSy-AMR Training)

This notebook was run locally on a machine with an **NVIDIA RTX 3050 GPU** using Python 3.10.

**Step 1 — Set up your environment**

```bash
# Create and activate a conda environment (recommended)
conda create -n nesyamr python=3.10
conda activate nesyamr

# Install PyTorch with CUDA (adjust cuda version to match your driver)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Install remaining dependencies
pip install numpy pandas scipy scikit-learn matplotlib seaborn xgboost rapidfuzz
```

**Step 2 — Download the dataset from Kaggle**

Download the **KG-AMR 4 Pairs Dataset** from:
https://www.kaggle.com/datasets/souravydv25/kg-amr-experiment-1c-inputs

Extract it so your local folder structure looks like this:

```
KG_AMR_Dataset/
├── kmer_features/
│   ├── Kpneumoniae_Carbapenems/
│   │   ├── X.npz
│   │   ├── y.npy
│   │   └── genome_ids.json
│   ├── Mtuberculosis_Isoniazid/
│   ├── Abaumannii_Carbapenem/
│   └── Ecoli_Multidrug/
│
├── kg_outputs/
│   └── embeddings/
│       ├── gene_embeddings.npy
│       └── gene_to_index.json
│
└── bvbrc_datasets/
    └── gene_annotations/
        ├── Kpneumoniae_Carbapenems/
        │   └── genome_gene_matrix.tsv
        ├── Mtuberculosis_Isoniazid/
        ├── Abaumannii_Carbapenem/
        └── Ecoli_Multidrug/
```

**Step 3 — Update the base path in the notebook**

Open `Main_training.ipynb` and in **Cell 3**, change `BASE_DIR` to point to where you extracted the dataset:

```python
# Change this line:
BASE_DIR = r'C:\Users\sksou\Desktop\KG_AMR_Dataset'

# To your own path, for example:
BASE_DIR = r'C:\Users\YourName\Downloads\KG_AMR_Dataset'
# or on Mac/Linux:
BASE_DIR = '/home/yourname/data/KG_AMR_Dataset'
```

**Step 4 — Run all cells in order**

Launch Jupyter and run all cells top to bottom:

```bash
jupyter notebook Notebooks/Main_training.ipynb
```

The notebook will:
1. Load k-mer features, gene embeddings, and annotations for all four pairs
2. Train NeSy-AMR and all ablation variants (Routing-Disabled, No-Attention, Genomic-Only, KG-Only)
3. Train classical baselines (SVM, XGBoost, Random Forest)
4. Run the τ coverage threshold sweep
5. Evaluate Hits@K on held-out CARD genes
6. Save all results and figures to `KG_AMR_Dataset/outputs_nesy_amr/`

**Expected runtime:** ~2–4 hours on a GPU. CPU-only is possible but will be significantly slower.

---

### Notebook 2: `wabi-explainability.ipynb` — Kaggle

This notebook generates the RF SHAP figure and the NeSy-AMR entity ablation figure used in the paper.

**Kaggle datasets required (attach both to the notebook):**
- `KG-AMR 4 Pairs Dataset` — https://www.kaggle.com/datasets/souravydv25/kg-amr-experiment-1c-inputs
- `nesy-amr-weights` — https://www.kaggle.com/datasets/souravydv25/nesy-amr-weights

**To run on Kaggle:**
1. Go to https://www.kaggle.com and create a new notebook
2. Upload `wabi-explainability.ipynb` or copy-paste the code
3. In the right panel under **Data**, click **Add data** and attach both datasets listed above
4. Enable **GPU** (Notebook settings → Accelerator → GPU T4 x2)
5. Run all cells — outputs will appear in `/kaggle/working/`

---

### Notebook 3: `wabi-gnn.ipynb` — Kaggle (AMR-GNN Baseline)

Reproduces the AMR-GNN baseline results reported in Table 3 of the paper.

**Kaggle dataset required:**
- `KG-AMR 4 Pairs Dataset` — https://www.kaggle.com/datasets/souravydv25/kg-amr-experiment-1c-inputs

**To run on Kaggle:**
1. Create a new Kaggle notebook and upload `wabi-gnn.ipynb`
2. Attach the **KG-AMR 4 Pairs Dataset** under Data
3. Enable GPU and run all cells

---

### Notebook 4: `wabi-hgt.ipynb` — Kaggle (KG-HGT Baseline)

Reproduces the KG-HGT† baseline results. Note: this is a CARD-only re-implementation of KG-HGT (original uses CARD + NCBI + ICEberg + KEGG) to ensure a fair architectural comparison on identical semantic data.

**Kaggle dataset required:**
- `KG-AMR 4 Pairs Dataset` — https://www.kaggle.com/datasets/souravydv25/kg-amr-experiment-1c-inputs

**To run on Kaggle:**
1. Create a new Kaggle notebook and upload `wabi-hgt.ipynb`
2. Attach the **KG-AMR 4 Pairs Dataset** under Data
3. Enable GPU and run all cells

---

## Key Hyperparameters

| Parameter | Value |
|-----------|-------|
| k-mer size | 15 |
| k-mer features | 50,000 |
| Train/Val/Test split | 70 / 15 / 15 |
| Batch size | 64 |
| Epochs (max) | 60 |
| Early stopping patience | 12 |
| Coverage threshold τ | 0.10 |
| Max gene variants per genome | 50 |
| TransE embedding dim | 128 |
| Random seed | 42 |
| CARD 80/20 split seed | 42 |

---

## Requirements

Core packages needed for `Main_training.ipynb`:

```
torch>=2.0
numpy
pandas
scipy
scikit-learn
matplotlib
seaborn
xgboost
rapidfuzz
```

The Kaggle notebooks install their own dependencies automatically via the first cell.

---

## Trained Weights

Trained model weights (`.pth` files) for all four pairs are available at:
https://www.kaggle.com/datasets/souravydv25/nesy-amr-weights

These are required to run `wabi-explainability.ipynb` without re-training.

---

## Citation

```
To be added after publication.
```

---

## Acknowledgements

Funded by the Anusandhan National Research Foundation (ANRF) PAIR scheme,
File No. ANRF/PAIR/2025/000018/PAIR-A(G).
