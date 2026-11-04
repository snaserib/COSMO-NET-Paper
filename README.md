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

> **Just want sigma profiles for your own molecules?** Follow **[installation/README.md](installation/README.md)**. It sets up an environment with pinned packages and applies the DeepChem modifications for you. One command then downloads the trained models (about 100 MB) and writes `.sigma` files from SMILES. You don't need to retrain or clone the full repository.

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

The main datasets live in `Data/` and are based on COSMO-SAC calculations at the B3LYP/6-31G(d,p) level.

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

Four files in the installed DeepChem package (`deepchem==2.8.0`) are modified directly in `site-packages` — two for DMPNN, two for GCN — to restrict atom featurisation to the eight elements present in the training set (`C, N, O, S, F, P, Cl, Br`) and to enforce non-negative outputs, consistent with sigma-profile densities `p(σ) ≥ 0`. In each modified module the original DeepChem function is kept in place under a new name (or left untouched but unused) rather than deleted, so the change is additive.

**These are live edits to the installed package, not a vendored fork or patch file** — they do not survive `pip install --upgrade deepchem` or a fresh `pip install -r requirements.txt` into a new environment. The code blocks below are copied verbatim from the currently-installed, working `.venv` (byte-for-byte, verified against the checkpoints under `Training/`), so reproducing them is a matter of locating each file under `site-packages/deepchem/` and applying the edit shown — either by pasting the "add this" blocks in at the indicated location, or replacing the named function/line entirely where noted.

```bash
python -c "import deepchem, os; print(os.path.dirname(deepchem.__file__))"
```

### 1. `deepchem/feat/molecule_featurizers/dmpnn_featurizer.py` (DMPNN)

**Step 1 — rename the existing `atom_features` function** (leave its body untouched) so the new one below can take over the name without deleting the original:

```python
def atom_features_deepchem(   # renamed from: def atom_features(
        atom: RDKitAtom,
        functional_groups: Optional[List[int]] = None,
        only_atom_num: bool = False) -> Sequence[Union[bool, int, float]]:
    ...  # body unchanged
```

**Step 2 — in `GraphConvConstants`**, add `ALLOWED_ATOMS` and hardcode `ATOM_FDIM` (leave `MAX_ATOMIC_NUM` / `ATOM_FEATURES['atomic_num']` in place — they're unused by the new code path but nothing else references removing them):

```python
class GraphConvConstants(object):
    """
    A class for holding featurization parameters.
    """

    MAX_ATOMIC_NUM = 100
    ATOM_FEATURES: Dict[str, List[int]] = {
        'atomic_num': list(range(MAX_ATOMIC_NUM)),
        'degree': [0, 1, 2, 3, 4, 5],
        'formal_charge': [-1, -2, 1, 2, 0],
        'chiral_tag': [0, 1, 2, 3],
        'num_Hs': [0, 1, 2, 3, 4]
    }
    ATOM_FEATURES_HYBRIDIZATION: List[str] = [
        "SP", "SP2", "SP3", "SP3D", "SP3D2"
    ]
    # Dimension of atom feature vector
    #ATOM_FDIM = sum(len(choices) + 1 for choices in ATOM_FEATURES.values()
    #               ) + len(ATOM_FEATURES_HYBRIDIZATION) + 1 + 2
    ALLOWED_ATOMS = ['C', 'N', 'O', 'S', 'F', 'P', 'Cl', 'Br']
    #CUSTOM_ATOM_FEATURE_SIZE = 8  # new atom type vector size
    #ATOM_FDIM = CUSTOM_ATOM_FEATURE_SIZE \
    #    + sum(len(ATOM_FEATURES[k]) for k in ['degree', 'formal_charge', 'chiral_tag', 'num_Hs']) \
    #    + len(ATOM_FEATURES_HYBRIDIZATION) + 1 + 1
    ATOM_FDIM = 35

    # len(choices) +1 and len(ATOM_FEATURES_HYBRIDIZATION) +1 to include room for unknown set
    # + 2 at end for is_in_aromatic and mass
    BOND_FDIM = 14

    # ... FEATURE_GENERATORS dict below is unchanged ...
```

`ATOM_FDIM = 35` = 8 (atom type, no unknown bin) + 6 (degree) + 5 (formal charge) + 4 (chiral tag) + 5 (num Hs) + 5 (hybridization) + 1 (aromaticity) + 1 (scaled mass).

**Step 3 — add this new helper and new `atom_features` function** right after the renamed `atom_features_deepchem` (i.e. directly before `def bond_features(...)`):

```python
def get_atom_type_one_hot(atom: RDKitAtom,
                          allowable_atoms: List[str]) -> List[int]:
    atom_symbol = atom.GetSymbol()
    return one_hot_encode(atom_symbol, allowable_atoms, include_unknown_set=False)

def atom_features(
        atom: RDKitAtom,
        functional_groups: Optional[List[int]] = None,
        only_atom_num: bool = False) -> Sequence[Union[bool, int, float]]:
    """Helper method used to compute atom feature vector.

    Deepchem already contains an atom_features function, however we are defining a new one here due to the need to handle features specific to DMPNN.

    Parameters
    ----------
    atom: RDKitAtom
        Atom to compute features on.
    functional_groups: List[int]
        A k-hot vector indicating the functional groups the atom belongs to.
        Default value is None
    only_atom_num: bool
        Toggle to build a feature vector for an atom containing only the atom number information.

    Returns
    -------
    features: Sequence[Union[bool, int, float]]
        A list of atom features.

    Examples
    --------
    >>> import deepchem as dc
    >>> from rdkit import Chem
    >>> mol = Chem.MolFromSmiles('C')
    >>> atom = mol.GetAtoms()[0]
    >>> features = dc.feat.molecule_featurizers.dmpnn_featurizer.atom_features(atom)
    >>> type(features)
    <class 'list'>
    >>> len(features)
    133

    """

    if atom is None:
        features: Sequence[Union[bool, int,
                                 float]] = [0] * GraphConvConstants.ATOM_FDIM

    elif only_atom_num:
        features = []
        features += get_atomic_num_one_hot(
            atom, GraphConvConstants.ATOM_FEATURES['atomic_num'])
        features += [0] * (
            GraphConvConstants.ATOM_FDIM - GraphConvConstants.MAX_ATOMIC_NUM - 1
        )  # set other features to zero

    else:
        features = []
        features += get_atom_type_one_hot(atom, GraphConvConstants.ALLOWED_ATOMS)
        features += get_atom_total_degree_one_hot(
            atom, GraphConvConstants.ATOM_FEATURES['degree'], include_unknown_set=False)
        features += get_atom_formal_charge_one_hot(
            atom, GraphConvConstants.ATOM_FEATURES['formal_charge'], include_unknown_set=False)
        features += get_atom_chiral_tag_one_hot(
            atom, GraphConvConstants.ATOM_FEATURES['chiral_tag'], include_unknown_set=False)
        features += get_atom_total_num_Hs_one_hot(
            atom, GraphConvConstants.ATOM_FEATURES['num_Hs'], include_unknown_set=False)
        features += get_atom_hybridization_one_hot(
            atom, GraphConvConstants.ATOM_FEATURES_HYBRIDIZATION, include_unknown_set=False)
        features += get_atom_is_in_aromatic_one_hot(atom)
        features = [int(feature) for feature in features]
        features += get_atom_mass(atom)

        if functional_groups is not None:
            features += functional_groups
    return features
```

Note: the `only_atom_num=True` branch above still calls the old atomic-number logic (`get_atomic_num_one_hot` / `MAX_ATOMIC_NUM`) — it was left as-is because it isn't exercised by the standard training path, not updated to use `ALLOWED_ATOMS`. `one_hot_encode` is already imported at the top of this file (`from deepchem.utils.molecule_feature_utils import one_hot_encode`), so no new imports are needed.

---

### 2. `deepchem/models/torch_models/layers.py` — `PositionwiseFeedForward.forward` (DMPNN)

Replace the entire `forward` method of `PositionwiseFeedForward` with:

```python
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.n_layers:
            return x
        if self.n_layers == 1:
            if self.dropout_at_input_no_act:
                x = self.linears[0](self.dropout_p[0](x))
            else:
                x = self.dropout_p[0](self.activation(self.linears[0](x)))
        else:
            if self.dropout_at_input_no_act:
                x = self.dropout_p[0](x)
            for i in range(self.n_layers - 1):
                x = self.dropout_p[i](self.activation(self.linears[i](x)))
            x = self.linears[-1](x)  # last linear, no activation by default
        # Apply ReLU to ensure non-negative outputs explicitly:
        x = torch.nn.functional.softplus(x)
        return x
```

Both the `n_layers == 1` and `n_layers > 1` branches compute into a local `x`, with a single `torch.nn.functional.softplus(x)` applied to the final output before returning — regardless of which branch runs. This matters because the DMPNN readout is configured with `FFN layers: 1` (see [Model Architecture Details](#dmpnn)), which takes the `n_layers == 1` branch — patching only the multi-layer branch would not have affected the model actually used for training.

---

### 3. `deepchem/feat/graph_features.py` — `atom_features_1` (GCN)

**Step 1 — add this new function** directly after the existing `atom_features` function (which is left untouched but becomes unused for GCN):

```python
def atom_features_1(atom,
                  bool_id_feat=False,
                  explicit_H=False,
                  use_chirality=False):
    """Helper method used to compute per-atom feature vectors.

    Many different featurization methods compute per-atom features such as ConvMolFeaturizer, WeaveFeaturizer. This method computes such features.

    Parameters
    ----------
    atom: RDKit.Chem.rdchem.Atom
        Atom to compute features on.
    bool_id_feat: bool, optional
        Return an array of unique identifiers corresponding to atom type.
    explicit_H: bool, optional
        If true, model hydrogens explicitly
    use_chirality: bool, optional
        If true, use chirality information.

    Returns
    -------
    features: np.ndarray
        An array of per-atom features.

    Examples
    --------
    >>> from rdkit import Chem
    >>> mol = Chem.MolFromSmiles('CCC')
    >>> atom = mol.GetAtoms()[0]
    >>> features = dc.feat.graph_features.atom_features(atom)
    >>> type(features)
    <class 'numpy.ndarray'>
    >>> features.shape
    (75,)

    """
    if bool_id_feat:
        return np.array([atom_to_id(atom)])
    else:
        from rdkit import Chem
        results = one_of_k_encoding_unk(
          atom.GetSymbol(),
          [
            'C',
            'N',
            'O',
            'S',
            'F',
            'P',
            'Cl',
            'Br'
          ]) + one_of_k_encoding(atom.GetDegree(), [0, 1, 2, 3, 4, 5]) + \
                one_of_k_encoding(atom.GetFormalCharge(), [-2, -1, 0, 1, 2]) + \
                one_of_k_encoding_unk(atom.GetHybridization(), [
                    Chem.rdchem.HybridizationType.SP, Chem.rdchem.HybridizationType.SP2,
                    Chem.rdchem.HybridizationType.SP3, Chem.rdchem.HybridizationType.SP3D,
                    Chem.rdchem.HybridizationType.SP3D2
                  ]) + [atom.GetIsAromatic()]
        # In case of explicit hydrogen(QM8, QM9), avoid calling `GetTotalNumHs`
        if not explicit_H:
            results = results + one_of_k_encoding_unk(atom.GetTotalNumHs(),
                                                      [0, 1, 2, 3, 4])
        if use_chirality:
            results = results + one_of_k_encoding_unk(
                                atom.GetChiralTag(),
                                [0, 1, 2, 3])
        results = results + [atom.GetMass() * 0.01]
        return np.array(results)
```

**Step 2 — repoint two call sites** from `atom_features` to `atom_features_1`, one in `ConvMolFeaturizer._featurize` (used by GCN — this is the one that matters for this project) and one in `WeaveFeaturizer._featurize` (incidentally touched since it's in the same file; not used here):

```python
# in ConvMolFeaturizer._featurize:
                          (atom_features_1(a, use_chirality=self.use_chirality),   # was: atom_features(a, ...)

# in WeaveFeaturizer._featurize:
                      atom_features_1(a,                                          # was: atom_features(a,
                                    explicit_H=self.explicit_H,
                                    use_chirality=self.use_chirality))
```

| Feature | Original (`atom_features`) | New (`atom_features_1`) |
|---------|------------------------------|--------------------------|
| Atom symbol | ~44 elements incl. metals, via `one_of_k_encoding_unk` | 8 elements `C, N, O, S, F, P, Cl, Br`, still via `one_of_k_encoding_unk` (out-of-vocabulary atoms silently map to the last bucket rather than erroring) |
| Formal charge | Raw scalars: `[atom.GetFormalCharge(), atom.GetNumRadicalElectrons()]` | One-hot: `one_of_k_encoding(atom.GetFormalCharge(), [-2, -1, 0, 1, 2])`; radical electron count dropped |
| Atom mass | Not included | `atom.GetMass() * 0.01` appended at the end |
| Degree / hybridization / aromaticity / num Hs / chirality | unchanged | unchanged |

Resulting feature length is 35-dimensional with `use_chirality=True` (as used in training), matching `number_atom_features=35` passed to `GraphConvModel` in the `Training/GCN/*.py` scripts.

---

### 4. `deepchem/models/graph_models.py` — `_GraphConvKerasModel.__init__` (GCN)

Inside the `else` branch of the mode check (regression mode), change:

```python
# was:
            self.regression_dense = Dense(n_tasks)
# now:
            self.regression_dense = Dense(n_tasks, activation=tf.nn.softplus)
```

This mirrors the DMPNN-side fix, ensuring GCN's regression output (sigma profile / area / volume) is non-negative. `tf` is already imported at the top of this file, so no new imports are needed. (Exposing `neural_fingerprint` in the model outputs is native to this DeepChem version — it is not a project-specific change.)

---

### Verifying the patch

After applying all four edits, confirm the feature dimensions match what training expects:

```python
from rdkit import Chem
import deepchem as dc
from deepchem.feat.molecule_featurizers.dmpnn_featurizer import atom_features as dmpnn_atom_features
from deepchem.feat.graph_features import atom_features_1

atom = Chem.MolFromSmiles('CCOc1ccccc1Cl').GetAtoms()[0]
assert len(dmpnn_atom_features(atom)) == 35
assert len(atom_features_1(atom, use_chirality=True)) == 35

featurizer = dc.feat.ConvMolFeaturizer(per_atom_fragmentation=False, use_chirality=True)
assert featurizer.featurize([Chem.MolFromSmiles('CCOc1ccccc1Cl')])[0].get_atom_features().shape[1] == 35

dmpnn_feat = dc.feat.DMPNNFeaturizer()
assert dmpnn_feat.featurize(['CCOc1ccccc1Cl'])[0].node_features.shape[1] == 35

print("All feature dimensions OK.")
```

---

## Results

Trained models and evaluation outputs are stored under `Training/{MODEL}/` subdirectories.

---

## Citation

If you use this code or the trained models in your research, please cite:

```bibtex
@article{
doi:10.1039/d6me00088f,
author = {Saman Naseri Boroujeni  and George Jackson  and Amparo Galindo  and Claire S Adjiman },
title = {COSMO-NET: fast and accurate machine learning surrogates for COSMO-based molecular descriptors},
journal = {ChemRxiv},
volume = {2026},
number = {0209},
pages = {},
year = {2026},
doi = {https://doi.org/10.1039/d6me00088f},
URL = {https://doi.org/10.1039/d6me00088f,},
eprint = {https://doi.org/10.1039/d6me00088f,},
abstract = {Accurate predictive thermodynamic models are essential tools for the computational design of new molecules. Models based on COnductor-like Screening Models (COSMO), such as COSMO-SAC and COSMO-RS, are well-suited for this purpose but require computationally expensive quantum-mechanical (QM) calculations to generate key properties – the surface charge density distribution (p(σ)), the surface area (A) and the cavity volume (V) – for each molecule. Here we develop graph-based neural network surrogate models, based on a directed message passing neural network (DMPNN) and a graph convolutional network (GCN), to predict these molecular properties rapidly and accurately. We train the models on a dataset of over 16 000 compounds generated with an automated QM calculation pipeline. The DMPNN model outperforms GCN for the prediction of the surface charge density, while the GCN provides a higher accuracy for surface area and cavity volume. We build on these strengths to propose a hybrid model: COSMO-NET. When applied to predict octanol–water partition coefficients and solid–liquid solubility across diverse solvents, COSMO-NET consistently outperforms individual models with the ranking: COSMO-NET > DMPNN > GCN > ECFP–MLP. COSMO-NET demonstrates remarkable robustness with minimal performance variation across different data splitting strategies. These results demonstrate that machine-learning surrogates can reliably replace costly QM calculations while maintaining accuracy, enabling the rapid discovery of new molecules and accurate evaluation of their thermodynamic properties.}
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