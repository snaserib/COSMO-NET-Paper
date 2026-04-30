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

## DeepChem Modifications

Two files in the DeepChem library were modified to better suit the chemistry of COSMO-relevant organic molecules.

### `deepchem/feat/molecule_featurizers/dmpnn_featurizer.py` — `GraphConvConstants`

The DMPNN atom featurisation constants were updated to restrict the atom type vocabulary to the eight elements relevant to the training set and to set the atom feature dimension explicitly.

**Changes vs. original DeepChem:**

| Constant | Original | Modified |
|----------|----------|----------|
| `MAX_ATOMIC_NUM` | 100 (full periodic table) | — (replaced by `ALLOWED_ATOMS`) |
| `ALLOWED_ATOMS` | not defined | `['C', 'N', 'O', 'S', 'F', 'P', 'Cl', 'Br']` |
| `ATOM_FDIM` | computed from feature dict (~72) | hardcoded to `35` |

`ATOM_FDIM = 35` reflects the condensed feature vector: 8 allowed atom types (no unknown bin needed for elements already filtered) + degree (6) + formal charge (5) + chiral tag (4) + num Hs (5) + hybridisation with unknown (6) + aromaticity (1) + scaled mass (1).

---

### `deepchem/models/torch_models/layers.py` — `PositionwiseFeedForward.forward`

The FFN `forward` method used by the DMPNN was modified to apply a `softplus` activation to the final output, ensuring non-negative predictions for sigma profile values.

**Original behaviour (commented out):**
```python
# last layer returns raw logits — can be negative
return self.linears[-1](x)
```

**Modified behaviour:**
```python
x = self.linears[-1](x)
x = torch.nn.functional.softplus(x)  # ensures non-negative output
return x
```

`softplus` (i.e. `log(1 + exp(x))`) is a smooth, non-negative, and everywhere-differentiable surrogate for ReLU. Using it at the output layer enforces the physical constraint that sigma profile densities `p(σ) ≥ 0` without saturating gradients, which would occur with a hard ReLU.

---

### `deepchem/feat/graph_features.py` — `atom_features`

The atom feature vector was restructured to focus on the eight elements that cover the vast majority of organic molecules in the training set, and atom mass was added as an additional continuous feature.

**Changes vs. original DeepChem:**

| Feature | Original | Modified |
|---------|----------|----------|
| Atom symbol list | ~44 elements (includes many metals) | 8 elements: `C, N, O, S, F, P, Cl, Br` |
| Formal charge | `one_of_k_encoding_unk` with range `[-1,1,2,3,-2]` | `one_of_k_encoding` with `[-2,-1,0,1,2]` |
| Atom mass | not included | `atom.GetMass() × 0.01` (appended as scalar) |

The reduced atom type list lowers the input dimensionality while retaining full coverage of the dataset's chemical space. Formal charge is encoded without an "unknown" catch-all bin since charges outside ±2 do not appear in the training data. Scaled atomic mass provides a continuous physicochemical signal that helps distinguish elements with similar graph connectivity (e.g. C vs. Si, N vs. P).

### `deepchem/models/graph_models.py` — `_GraphConvKerasModel`

The Keras subclassing model was modified to expose the graph-level neural fingerprint (the output of `GraphGather`) alongside the task predictions in all operating modes.

**Changes vs. original DeepChem:**

| Mode | Original output | Modified output |
|------|-----------------|-----------------|
| Classification | `[output, logits]` | `[output, logits, neural_fingerprint]` |
| Regression (no uncertainty) | `[output]` | `[output, neural_fingerprint]` |
| Regression (with uncertainty) | `[output, var, output, log_var]` | `[output, var, output, log_var, neural_fingerprint]` |

Additionally, the regression head uses a `tf.nn.softplus` activation so that raw predictions are strictly non-negative, which is appropriate for sigma profile values that represent surface charge density magnitudes. Exposing the `neural_fingerprint` tensor enables downstream analysis (e.g. UMAP visualisation, latent-space similarity search) without re-running the model.

---

## Results

Trained models and evaluation outputs are stored under `Training/{MODEL}/` subdirectories.

---

## Citation

If you use this code or the trained models in your research, please cite:

```bibtex
@article{
doi:10.26434/chemrxiv.10002069/v1,
author = {Saman Naseri Boroujeni  and George Jackson  and Amparo Galindo  and Claire S Adjiman },
title = {COSMO-NET: Fast and Accurate Machine Learning Surrogates for COSMO-based Molecular Descriptors},
journal = {ChemRxiv},
volume = {2026},
number = {0209},
pages = {},
year = {2026},
doi = {10.26434/chemrxiv.10002069/v1},
URL = {https://chemrxiv.org/doi/abs/10.26434/chemrxiv.10002069/v1},
eprint = {https://chemrxiv.org/doi/pdf/10.26434/chemrxiv.10002069/v1},
abstract = {Accurate predictive thermodynamic models are essential tools for the computational design of new molecules. Models based on COnductor-like Screening Models (COSMO), such as COSMO-SAC and COSMO-RS, are well-suited for this purpose but require computationally expensive quantum mechanical (QM) calculations to generate key properties-the surface charge density distribution (p(σ)), the surface area (A) and the cavity volume (V)-for each molecule. Here we develop graph-based neural network surrogate models, based on a directed message passing neural network (DMPNN) and a graph convolutional network (GCN), to predict these molecular properties rapidly and accurately. We train the models on a dataset of over 16,000 compounds generated through an automated QM calculation pipeline. The DMPNN model outperforms GCN for probability of surface charge density prediction, while the GCN shows higher accuracy for surface area and cavity volume. We build on these strengths to propose a hybrid model, COSMO-NET. When applied to predict octanol-water partition coefficients, COSMO-NET achieves a mean absolute error (MAE) of 0.31 compared to 0.34 and 0.36 for DMPNN and GCN, respectively. These results demonstrate that machine learning surrogates can replace costly QM calculations while maintaining accuracy, supporting the discovery of new molecules and the evaluation of their performance.}}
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