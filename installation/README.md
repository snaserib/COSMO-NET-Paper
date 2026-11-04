# COSMO-NET: installation and sigma-profile prediction

This folder lets you use the trained COSMO-NET models to predict **COSMO-SAC sigma profiles (`.sigma` files)** for your own molecules from their SMILES. You don't need to retrain anything, and you don't need to download the full repository (about 10 GB).

For each molecule, COSMO-NET predicts the inputs that COSMO-SAC needs:

| COSMO-SAC version | Sigma profile (DMPNN) | Surface area *A* and cavity volume *V* (GCN) |
|---|---|---|
| 2002 | p(σ), 51 points | *A* [Å²], *V* [Å³] |
| 2010 | p_NHB(σ), p_OH(σ), p_OT(σ), 51 points each | *A* [Å²], *V* [Å³] |

Every prediction is the average of the 5 cross-validation fold models from the paper. By default the models of the `Stratified` split are used; `--split` selects the models of the paper's other split methods (`Fingerprint`, `MaxMin`, `Scaffold`). As in the paper, a fold whose training failed is left out of the average (only one: the Scaffold OH model, fold 3).

Tested on Windows 11 with Python 3.10, CPU only. A GPU is not needed.

---

## What is in this folder

| File | Purpose |
|---|---|
| `requirements.txt` | Pinned Python packages |
| `deepchem_patches/` | The four modified DeepChem 2.8.0 files the models were trained with |
| `apply_deepchem_patches.py` | Copies those files into your DeepChem installation and checks them |
| `predict_sigma.py` | **SMILES in → `.sigma` files out.** Downloads the checkpoints automatically |
| `download_checkpoints.py` | Downloads the checkpoints in advance (optional) |
| `example_molecules.csv` | Example input file |
| `cosmonet_models.json` | List of checkpoint files and the per-fold target scaling for every split method (used by the scripts) |
| `build_model_manifest.py` | Maintainers only: regenerates `cosmonet_models.json` after retraining |
| `test_sigma/` | Reference results for `example_molecules.csv`. For each split method: the stored training results and the output of `predict_sigma.py --split`, with comparison plots. Also the QM profiles (see [For maintainers](#for-maintainers)) |

---

## Step 1: Get the code

You need [Git](https://git-scm.com/downloads) 2.35 or newer (check with `git --version`).

**Option A: only what you need for prediction (recommended, about 1 MB)**

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/snaserib/COSMO-NET-Paper.git
cd COSMO-NET-Paper
git sparse-checkout set --no-cone /installation/ /Evaluations/easy_COSMOSAC.py
```

This downloads only this folder and `Evaluations/easy_COSMOSAC.py`, which you only need for the optional COSMO-SAC step at the end.

**Option B: the full repository.** Use this if you want to reproduce the paper (training data, every trained model, evaluation results). It is a 3.7 GB download and about 10 GB on disk.

```bash
git clone https://github.com/snaserib/COSMO-NET-Paper.git
cd COSMO-NET-Paper
```

> **Windows:** clone into a short path such as `C:\cosmonet`. PyTorch contains deeply nested files. If the folder path is long, `pip install` fails with `[WinError 206] The filename or extension is too long`. See [Troubleshooting](#troubleshooting).

All commands below are run from the `COSMO-NET-Paper` folder.

---

## Step 2: Create the Python environment

You need Python **3.10**. Create a virtual environment inside the repository and install the pinned packages. The environment needs about 2.5 GB of disk space.

**Windows (PowerShell)**

```powershell
py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r installation\requirements.txt
```

**Linux / macOS**

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r installation/requirements.txt
```

**Conda** (any OS), as an alternative to the commands above:

```bash
conda create -n cosmonet python=3.10
conda activate cosmonet
pip install -r installation/requirements.txt
```

> **Linux without a GPU:** the default PyTorch package on Linux bundles CUDA libraries, which take several GB. To install the much smaller CPU-only build, run this *before* `pip install -r ...`:
> `pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu`

Keep the environment activated for all the following steps. To activate it again in a new terminal, run `.venv\Scripts\Activate.ps1` (Windows) or `source .venv/bin/activate` (Linux/macOS).

---

## Step 3: Apply the DeepChem modifications (required)

COSMO-NET was trained with four small changes to DeepChem 2.8.0:
- Atoms are encoded using only the 8 elements in the training data (35 features per atom).
- The output layer ends in a softplus, so predicted profiles cannot be negative.

Without these changes the trained models do not load correctly. Install them with:

```bash
python installation/apply_deepchem_patches.py
```

Expected output (importing DeepChem prints a lot of warnings first, which you can ignore):

```
DeepChem 2.8.0 found at .../site-packages/deepchem
  patched          feat/molecule_featurizers/dmpnn_featurizer.py   (original saved as dmpnn_featurizer.py.orig)
  patched          models/torch_models/layers.py   (original saved as layers.py.orig)
  patched          feat/graph_features.py   (original saved as graph_features.py.orig)
  patched          models/graph_models.py   (original saved as graph_models.py.orig)
Files match. Checking feature sizes (importing DeepChem can take a minute)...
  DMPNN atom_features     35 features  OK
  GCN atom_features_1     35 features  OK
  ConvMolFeaturizer       35 features  OK
  DMPNNFeaturizer         35 features  OK
DeepChem is patched correctly.
```

- This changes only the DeepChem copy inside your `.venv`.
- `--check` verifies the changes without modifying anything.
- `--restore` puts the original DeepChem files back.
- If you ever reinstall or upgrade DeepChem, run the script again.

The changes are described line by line in the [main README](../README.md#deepchem-modifications).

---

## Step 4: Predict sigma profiles

**A few molecules on the command line:**

```bash
python installation/predict_sigma.py --smiles "CCO" "CC(C)=O" --names ethanol acetone
```

**Many molecules from a CSV file** (one molecule per row, a `smiles` column and an optional `name` column; see [example_molecules.csv](example_molecules.csv)):

```bash
python installation/predict_sigma.py --input installation/example_molecules.csv
```

On the first run, the model checkpoints (about 100 MB) are downloaded from GitHub into `installation/checkpoints/`. Later runs reuse them. If you cloned the full repository (Option B), the checkpoints are already in `Training/` and nothing is downloaded. Predicting a handful of molecules takes about 30–60 seconds on a CPU, most of it loading TensorFlow and DeepChem.

### Output

```
cosmonet_output/
├── CSAC-02/                        # COSMO-SAC 2002
│   ├── <INCHIKEY>.sigma            # one file per molecule
│   ├── compounds.txt               # index of the molecules (read by COSMO-SAC, see Step 5)
│   └── predictions_summary.csv     # area, volume, p(σ) and SOURCE of every molecule
├── CSAC-10/                        # COSMO-SAC 2010 (NHB, OH and OT profiles)
│   └── ...
└── predict_sigma.log               # what was printed, settings and versions of each run
```

Each `.sigma` file is named after the molecule's InChIKey. It contains a JSON header (name, SMILES, InChI, area, volume) followed by rows of `sigma [e/Å²]` and `p(σ)·A [Å²]`:

```
# meta: {"name": "ethanol", "CAS": "?", "area [A^2]": 93.62267207275234, "volume [A^3]": 74.1178559190257, ...}
# Rows are given as: sigma [e/A^2] followed by a space, then psigmaA [A^2]
# In the case of three sigma profiles, the order is NHB, OH, then OT
-0.025 0.00000000000000e+00
-0.024 1.02478382259102e-05
...
```

The `SOURCE` column of `predictions_summary.csv` tells you where each profile came from:

| SOURCE | Meaning |
|---|---|
| `predicted (COSMO-NET)` | Predicted by the models |
| `DFT (water reference profile)` | Water always uses the DFT profile from the paper, because water is outside the training data |
| `DFT (COSMO-NET dataset)` | Taken from the DFT dataset (only with `--use-database`) |

### Options

| Option | Default | Description |
|---|---|---|
| `--smiles S1 S2 ...` | | SMILES strings; quote them in the shell |
| `--names N1 N2 ...` | the SMILES | Names for `--smiles`, used in the file headers |
| `--input FILE.csv` | | CSV input instead of `--smiles` |
| `--smiles-column`, `--name-column` | `smiles`, `name` | Column names in the CSV (case-insensitive) |
| `--cosmosac {2002,2010,both}` | `both` | Which COSMO-SAC version to write files for |
| `--split NAME` | `Stratified` | Which split method's models to use: `Stratified`, `Fingerprint`, `MaxMin` or `Scaffold`. Each split's models are downloaded separately (about 100 MB each) |
| `--output DIR` | `cosmonet_output` | Output folder |
| `--log FILE` | `<output>/predict_sigma.log` | Log file. Each run is appended: everything printed, with timestamps, plus the command, package versions, models used and one line per molecule |
| `--use-database` | off | For molecules that are in the DFT dataset (about 16,000 molecules), write the DFT profile instead of a prediction. Downloads the dataset (15–27 MB per COSMO-SAC version) once |
| `--checkpoint-dir DIR` | `installation/checkpoints` | Where checkpoints are stored and downloaded to |
| `--no-download` | off | Never download; stop if files are missing |

### Which molecules can be predicted

- **Elements:** only molecules made of C, H, N, O, S, F, P, Cl and Br. Anything else is skipped with a message.
- **One molecule per SMILES:** salts and mixtures (SMILES containing `.`) are skipped. Invalid SMILES and duplicates are skipped too.
- **Water** always uses the DFT reference profile, as in the paper.
- **Very small molecules** (fewer than 3 non-hydrogen atoms) are predicted less accurately, and the script warns about them. For example, methane's predicted area is 80.5 Å², compared with 56.1 Å² from DFT. If the molecule is in the DFT dataset, `--use-database` gives you the DFT values instead.

### Offline use (e.g. HPC compute nodes without internet)

On a machine with internet access (for example the login node):

```bash
python installation/download_checkpoints.py                  # checkpoints + water profiles, ~100 MB
python installation/download_checkpoints.py --with-database  # also the DFT dataset, for --use-database
python installation/download_checkpoints.py --split Scaffold # another split method's models
```

Then run predictions with `--no-download`. Downloads are pinned to a fixed commit of this repository, and every file is checked against its git hash.

---

## Step 5 (optional): Use the profiles in COSMO-SAC

`Evaluations/easy_COSMOSAC.py` calculates activity coefficients, octanol–water partition coefficients and solubilities from the `.sigma` files. It needs NIST's COSMO-SAC library (`cCOSMO`, [usnistgov/COSMOSAC](https://github.com/usnistgov/COSMOSAC)). That library is compiled from source, so you need CMake and a C++ compiler: Visual Studio Build Tools on Windows, g++ on Linux/macOS. With the environment active, run:

```bash
git clone --recursive --shallow-submodules https://github.com/usnistgov/COSMOSAC
cd COSMOSAC
pip -vv install .
cd ..
```

Then predict every molecule your calculation needs **in one run**, so they all end up in the same folder and `compounds.txt`. For a log *K*ow calculation that means your molecule plus water (`O`) and 1-octanol (`CCCCCCCCO`):

```bash
python installation/predict_sigma.py --smiles "CCO" "O" "CCCCCCCCO" --names ethanol water 1-octanol --cosmosac 2010
```

```python
import sys
sys.path.append("Evaluations")                 # folder that contains easy_COSMOSAC.py
from easy_COSMOSAC import calc_LNAC, calc_kow

db = "cosmonet_output/CSAC-10/"                # keep the trailing slash
compounds = db + "compounds.txt"
ethanol = "LFQSCWFLJHTTHZ-UHFFFAOYSA-N"        # molecules are identified by InChIKey
water = "XLYOFNOQVPJJNP-UHFFFAOYSA-N"          # (see predictions_summary.csv)

ln_gamma = calc_LNAC("COSMOSAC-2010", "B3LYP/6-31G(d,p)", db, compounds,
                     [ethanol, water], composition=[0.2, 0.8], T=298.15)
log_kow = calc_kow("COSMOSAC-2010", "B3LYP/6-31G(d,p)", db, compounds, ethanol, T=298.15)
```

For COSMO-SAC 2002, use the `CSAC-02` folder and `"COSMOSAC-2002"`.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `pip install` fails with `[WinError 206] The filename or extension is too long` | Move the repository to a short path (e.g. `C:\cosmonet`), delete `.venv` and repeat Step 2. Alternatively, enable long paths once in an administrator PowerShell: `New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force` |
| `Activate.ps1 cannot be loaded because running scripts is disabled` | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use `.venv\Scripts\activate.bat` from Command Prompt |
| `DeepChem has not been patched for COSMO-NET` | Run Step 3 in the same environment |
| `Found deepchem X, but these patches are for deepchem 2.8.0` | `pip install deepchem==2.8.0`, then Step 3 |
| Many messages such as `No normalization for ...`, `Skipped loading modules ...`, `oneDNN custom operations are on` | Harmless output from DeepChem and TensorFlow; ignore them |
| Download fails behind a proxy | Set `HTTPS_PROXY` (e.g. `http://proxy.example.org:8080`) before running |
| `checksum mismatch` | The download was interrupted. Run the command again; files that are already complete are kept |

---

## For maintainers

- **After retraining:** commit and push the new checkpoints. Then run the following from a full clone and commit the updated `cosmonet_models.json`:

  ```bash
  python installation/build_model_manifest.py --ref <commit-sha>
  ```

  The per-fold scaling depends only on the data and the split (`StratifiedCATEGORY`, `split_seed=42`, 5 folds), not on the model weights.
- **Changing the DeepChem modifications:** copy the edited files into `deepchem_patches/`, keeping the same paths relative to the `deepchem` package.
- **Checking predictions against the training results:** run the following from a full clone:

  ```bash
  python installation/test_sigma/compare_with_training.py
  ```

  For each split method it does three things:
  1. Copies the example molecules' profiles from the stored training results (`Training/*/…/<split>_CV5/Results`) into `test_sigma/<split>/training_results/`. Those files are the fold means written by `write_fold_average()` in `Evaluations/nbParity.ipynb`, and the script checks this.
  2. Predicts the same molecules with `predict_sigma.py --split <split>` into `test_sigma/<split>/predict_sigma/`.
  3. Plots both against the QM reference (`test_sigma/QM_reference/`): `test_sigma/plots/<split>_sigma_profiles.png` and `<split>_area_volume.png`. The numbers go to `test_sigma/comparison.csv` and `comparison_summary.csv`.

  Results:
  - Every `Results/` file equals the mean of its folds. For the Scaffold OH model, that mean excludes the failed fold 3, and so does `predict_sigma.py`.
  - `predict_sigma.py` reproduces the training results exactly (0.00% difference) for all six quantities (p(σ), NHB, OH, OT, area, volume) in all four splits.
- **Checkpoints that differ from the manifest:** in a full clone, `predict_sigma.py` uses the local `Training/` files. If they differ from the versions pinned in `cosmonet_models.json` (e.g. after retraining), it prints a note and lists the files in the log. Downloads always fetch the pinned versions, so rebuild the manifest after committing new checkpoints.

## Citation

If you use COSMO-NET, please cite the paper listed in the [main README](../README.md#citation).
