# COSMO-NET: Neural Network Prediction of COSMO Sigma Profiles

A machine learning framework for predicting **COSMO sigma profiles** from molecular structures using three neural network architectures — DMPNN, ECFP, and GCN. Predicted sigma profiles are directly usable in COSMO-SAC thermodynamic models for fast, differentiable solubility and partition coefficient predictions.

**Author:** Saman Naseri Boroujeni (s.naseri-boroujeni@imperial.ac.uk)
**License:** MIT (2026)

---

## Overview

Quantum mechanical COSMO calculations are accurate but computationally expensive. This project trains deep neural networks to predict sigma profiles — the surface charge density distributions that encode molecular polarity and hydrogen bonding character — from SMILES strings alone, replacing expensive DFT calculations with millisecond inference.

Three architectures are compared across four data-splitting strategies to assess generalization to unseen chemical space:

| Model | Backend | Molecular Representation |
|-------|---------|--------------------------|
| DMPNN | PyTorch | Directed message-passing graph |
| ECFP  | PyTorch | Extended connectivity fingerprint (RDKit) |
| GCN   | TensorFlow | Graph convolutional network |

Predicted sigma profiles feed into **COSMO-SAC 2002** and **COSMO-SAC 2010** activity coefficient models (implemented in `Evaluations/easy_COSMOSAC.py`) to compute:
- Aqueous solubility across diverse solvents
- Water–octanol partition coefficients (log*P*)
- Molecular surface area and volume

---

## Repository Structure

```
COSMO-NET-Paper/
├── Data/
│   ├── CSAC-2002.csv              # 16,131 molecules — COSMO-SAC 2002 sigma profiles
│   ├── CSAC-2010.csv              # 16,131 molecules — COSMO-SAC 2010 sigma profiles
│   ├── Molecules.csv              # SMILES, InChI, and identifiers for 16,199 molecules
│   ├── compounds_with_hfus.csv    # 1,806 compounds with heat of fusion (solubility)
│   ├── filtered_chem21_solvents.csv  # 69 solvents for solubility evaluation
│   └── Profiles/                  # Computed sigma profiles for test compounds
│
├── Training/
│   ├── DMPNN/                     # Directed MPNN training scripts (PyTorch / DeepChem)
│   ├── ECFP/                      # Fingerprint MLP training scripts (PyTorch / RDKit)
│   ├── GCN/                       # Graph convolutional network scripts (TensorFlow)
│   └── cleanup_checkpoints.py     # Reduce checkpoint storage after training
│
├── Evaluations/
│   ├── easy_COSMOSAC.py           # COSMO-SAC 2002 & 2010 activity coefficient engine
│   ├── scSolubility.py            # Solubility calculations across model/split combinations
│   ├── scSolubilityConcurrent.py  # Parallelised version of the above
│   ├── nbParity*.ipynb            # Parity plots (predicted vs. DFT reference)
│   ├── nbCreateErrorTable*.ipynb  # MAE/RMSE/R² error tables
│   ├── nbSolubility*.ipynb        # Solubility prediction evaluation
│   ├── nbCalcPartition*.ipynb     # log P calculation notebooks
│   └── nbError*.ipynb             # Error analysis by molecular features
│
├── Plots/                         # Generated figures (parity, solubility, logP, error)
├── requirements.txt
└── LICENSE
```

---

## Installation

### Prerequisites

- Python 3.8+
- Conda or virtualenv recommended
- GPU optional but beneficial for training

### Install Dependencies

```bash
pip install -r requirements.txt
```

**requirements.txt** installs:

```
numpy
pandas
scipy
matplotlib
scikit-learn
torch          # DMPNN and ECFP models
tensorflow     # GCN model
deepchem       # Molecular models and splitters
rdkit          # Molecular fingerprints and operations
```

> **Note:** For GPU-accelerated training, install the CUDA-compatible versions of PyTorch and TensorFlow manually before running `pip install -r requirements.txt`.

---

## Data

The main datasets live in `Data/` and are based on COSMO-RS calculations at the BP-TZVP level.

### CSAC-2002.csv / CSAC-2010.csv

Each row is one molecule with:

| Column | Description |
|--------|-------------|
| `ID`, `FORMULA`, `CAS`, `NAME` | Molecular identifiers |
| `CanonicalSMILES`, `INCHI`, `INCHIKEY` | Structural representations |
| `CATEGORY` | `Training` / `Validation` / `Test` split label |
| `area [A^2]`, `volume [A^3]` | Molecular surface area and volume |
| `p(σ)` at −0.025 … +0.025 | 51 sigma profile values (surface charge density histogram) |

CSAC-2002 uses the COSMO-SAC 2002 parameterisation; CSAC-2010 uses the 2010 update with refined hydrogen bonding descriptors.

### compounds_with_hfus.csv

1,806 compounds with experimental heat of fusion (kJ/mol) and melting temperature (K), used together with predicted sigma profiles to estimate solid solubility via the COSMO-SAC model.

---

## Training

Each architecture has five training scripts covering different prediction targets:

| Script suffix | Prediction target |
|---------------|-------------------|
| `-pSigma`     | Full 51-point sigma profile |
| `-pSigma-NHB` | Non-hydrogen bonding component |
| `-pSigma-OH`  | OH component |
| `-pSigma-OT`  | Other hydrogen bonding component |
| `-V-A`        | Molecular volume and surface area |

### DMPNN (recommended)

```bash
cd Training/DMPNN
python DMPNN-Train-pSigma.py \
  --data_path ../../Data/CSAC-2002.csv \
  --splitter 4 \
  --n_epochs 100 \
  --batch_size 64 \
  --split_seed 42 \
  --model_seed 0 \
  --n_folds 1
```

### ECFP

```bash
cd Training/ECFP
python ECFP-Train-pSigma.py \
  --data_path ../../Data/CSAC-2002.csv \
  --splitter 4 \
  --n_epochs 100 \
  --batch_size 64 \
  --split_seed 42 \
  --model_seed 0 \
  --n_folds 1
```

### GCN

```bash
cd Training/GCN
python GCN-Train-pSigma.py \
  --data_path ../../Data/CSAC-2002.csv \
  --splitter 4 \
  --n_epochs 100 \
  --batch_size 64 \
  --split_seed 42 \
  --model_seed 0 \
  --n_folds 1
```

### Splitting strategies (`--splitter`)

| Value | Strategy | Description |
|-------|----------|-------------|
| `1` | FingerprintSplitter | Groups similar molecules together (easy split) |
| `2` | MaxMinSplitter | Maximises chemical diversity between splits |
| `3` | ScaffoldSplitter | Separates by Murcko scaffold (challenging) |
| `4` | StratifiedCATEGORY | Uses the predefined `CATEGORY` column (**default**) |

### Cross-validation

Set `--n_folds 5` to run 5-fold cross-validation over the combined training+validation pool while keeping the test set fully held out. Results are aggregated across folds automatically.

### Output layout

Each training run creates a timestamped directory:

```
Training/{MODEL}/{timestamp}_{splitter}_{CV_tag}/
├── Logs/training_log.txt          # Hyperparameters and per-epoch metrics
├── Results/
│   ├── pSigma-{model}.csv         # Predictions on all splits
│   └── pSigma-error-{model}.csv   # Per-molecule MAE/RMSE
├── Plots/                         # Training curves and parity plots
└── Folds/
    ├── fold_00/best_model/        # Best checkpoint for each fold
    └── fold_01/best_model/
```

### Checkpoint cleanup

After training, remove intermediate checkpoints to reclaim disk space:

```bash
cd Training
python cleanup_checkpoints.py
```

---

## Evaluation

Open the Jupyter notebooks in `Evaluations/` to reproduce paper figures and tables. Key notebooks:

| Notebook | Purpose |
|----------|---------|
| `nbParityDMPNN.ipynb` | Parity plots comparing DMPNN predictions to DFT references |
| `nbParityECFP.ipynb` | Same for ECFP |
| `nbParityGCN.ipynb` | Same for GCN |
| `nbCreateErrorTable*.ipynb` | MAE, RMSE, and R² across models and splitting strategies |
| `nbSolubility*.ipynb` | Solubility prediction from predicted vs. DFT sigma profiles |
| `nbCalcPartitionCoeff.ipynb` | log*P* prediction using COSMO-SAC |
| `nbErrorMatrix.ipynb` | Error heatmap across molecular categories |

### Solubility calculation (batch)

```bash
cd Evaluations
python scSolubility.py          # sequential
python scSolubilityConcurrent.py  # parallel (faster)
```

Both scripts iterate over all model–split combinations and compute solubility in the 69 solvents from `Data/filtered_chem21_solvents.csv`.

---

## COSMO-SAC Implementation

`Evaluations/easy_COSMOSAC.py` provides a self-contained Python implementation of:

- **COSMO-SAC 2002** — original Lin & Sandler formulation
- **COSMO-SAC 2010** — extended version with refined hydrogen bonding terms

The module exposes functions for computing activity coefficients (ln γ) and solubility given sigma profiles, molecular volume/area, and fusion data. It works with both DFT-computed and neural-network-predicted profiles interchangeably.

---

## Model Architecture Details

### DMPNN

- Framework: DeepChem + PyTorch
- Message passing steps: 3
- Hidden size: 51 (matches output dimension)
- FFN layers: 1
- Dropout: 0.1
- Output: 51-dimensional sigma profile vector

### ECFP

- Framework: RDKit (fingerprint generation) + PyTorch (MLP)
- Input: fixed-length ECFP bit vector
- Architecture: fully-connected feedforward network
- Output: 51-dimensional sigma profile vector

### GCN

- Framework: DeepChem + TensorFlow/Keras
- Graph convolutional layers over atom/bond features
- Output: 51-dimensional sigma profile vector

---

## Results

Trained models and evaluation outputs are stored under `Training/{MODEL}/` subdirectories.

---

## Citation

If you use this code or the trained models in your research, please cite:

```bibtex
@article{cosmonet2026,
  title   = {COSMO-NET: Neural Network Prediction of COSMO Sigma Profiles},
  author  = {Naseri Boroujeni, Saman},
  year    = {2026}
}
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.

## Contact

For questions and support, please contact:
- s.naseri-boroujeni@imperial.ac.uk

## Acknowledgments

This work utilizes:
- Gaussian 16 for quantum chemistry calculations and COSMO solvation model computations https://gaussian.com/
- DeepChem library for molecular machine learning https://github.com/deepchem/deepchem 
- COSMO-SAC theory for thermodynamic predictions https://github.com/usnistgov/COSMOSAC/ 
- RDKit for molecular informatics https://github.com/rdkit/rdkit 