"""Build installation/cosmonet_models.json (for maintainers only).

You only need this script if you retrain the models. End users never run it.

The checkpoints store model weights only. They do not store the MinMaxTransformer
that normalised each fold's training targets. For every split method, target and fold,
this script reads that fold's training molecules from the CATEGORY column of
Folds/fold_XX/Results/*.csv and records their min/max. predict_sigma.py can then
un-scale predictions without downloading the training CSVs.

It also lists every checkpoint file with its size and git blob SHA-1 at a given
commit, so download_checkpoints.py can fetch that exact commit and verify each file.

Folds whose training failed are left out, exactly as in Evaluations/nbParity.ipynb
(write_fold_average), so predictions average the same folds as the published results.

Run it from a full clone of the repository:

    python installation/build_model_manifest.py --ref <commit-sha>
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

REPO_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "snaserib/COSMO-NET-Paper"

SPLITS = ["StratifiedCATEGORY", "FingerprintSplitter", "MaxMinSplitter", "ScaffoldSplitter"]
DEFAULT_SPLIT = "StratifiedCATEGORY"
CV_TAG, N_FOLDS, SPLIT_SEED = "CV5", 5, 42

# target -> (model family, training CSV, [first, last) target columns, Results prefix,
#            checkpoint files per fold)
TARGETS = {
    "Sigma": ("DMPNN", "Data/CSAC-2002.csv", (10, 61), "pSigma", ["best_model.pt"]),
    "NHB": ("DMPNN", "Data/CSAC-2010.csv", (10, 61), "pSigma", ["best_model.pt"]),
    "OH": ("DMPNN", "Data/CSAC-2010.csv", (61, 112), "pSigma", ["best_model.pt"]),
    "OT": ("DMPNN", "Data/CSAC-2010.csv", (112, 163), "pSigma", ["best_model.pt"]),
    "VA": ("GCN", "Data/CSAC-2002.csv", (8, 10), "AV",
           ["best_model.index", "best_model.data-00000-of-00001"]),
}
# (target, split) -> {fold: reason}. Same exclusion as write_fold_average() in
# Evaluations/nbParity.ipynb; that fold's logged test R2 is -0.11 (others 0.82-0.86).
EXCLUDED_FOLDS = {("OH", "ScaffoldSplitter"): {3: "failed training (test R2 = -0.11); "
                                                   "skipped in Evaluations/nbParity.ipynb"}}

DATABASES = {"2002": "Data/CSAC-2002.csv", "2010": "Data/CSAC-2010.csv"}
# Water is not in the training data and is badly predicted (area ~82 vs 43 A^2 from DFT).
# As in the paper's evaluation workflow, the DFT water profile is always used instead.
WATER_INCHIKEY = "XLYOFNOQVPJJNP-UHFFFAOYSA-N"
WATER_PROFILES = {"2002": f"Evaluations/Water/CSAC-02/{WATER_INCHIKEY}.sigma",
                  "2010": f"Evaluations/Water/CSAC-10/{WATER_INCHIKEY}.sigma"}


def git_tree_entries(ref, paths):
    """Return {path: (size, blob_sha1)} for the given paths at `ref`."""
    entries = {}
    for start in range(0, len(paths), 200):  # keep the command line short on Windows
        out = subprocess.run(["git", "ls-tree", "-l", ref, "--", *paths[start:start + 200]],
                             cwd=REPO_ROOT, check=True, capture_output=True, text=True).stdout
        for line in out.splitlines():
            meta, path = line.split("\t", 1)
            _mode, _type, sha, size = meta.split()
            entries[path] = (int(size), sha)
    missing = set(paths) - set(entries)
    if missing:
        raise SystemExit(f"Not committed at {ref}: {sorted(missing)[:5]} ...")
    return entries


def stratified_kfold_train_ids(data):
    """The StratifiedCATEGORY folds as the training script builds them (used as a cross-check)."""
    trainval_idx = np.concatenate([data[data["CATEGORY"] == "Training"].index.values,
                                   data[data["CATEGORY"] == "Validation"].index.values])
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SPLIT_SEED)
    return [set(data["ID"].values[trainval_idx[tr]]) for tr, _ in kf.split(trainval_idx)]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ref", required=True,
                        help="Commit SHA whose checkpoints the manifest should point at.")
    args = parser.parse_args()
    ref = subprocess.run(["git", "rev-parse", args.ref], cwd=REPO_ROOT, check=True,
                         capture_output=True, text=True).stdout.strip()

    frames = {path: pd.read_csv(REPO_ROOT / path) for path in set(DATABASES.values())}
    d02, d10 = frames["Data/CSAC-2002.csv"], frames["Data/CSAC-2010.csv"]
    assert np.array_equal(d02.iloc[:, 8:10].to_numpy(float), d10.iloc[:, 8:10].to_numpy(float))
    by_id = {path: df.set_index("ID") for path, df in frames.items()}

    splits = {}
    n_files = 0
    for split in SPLITS:
        targets = {}
        for target, (family, data_path, (c0, c1), prefix, filenames) in TARGETS.items():
            run = f"Training/{family}/{target}_saved_model/{split}_{CV_TAG}"
            excluded = EXCLUDED_FOLDS.get((target, split), {})
            used = [k for k in range(N_FOLDS) if k not in excluded]
            fold_dirs = {k: f"{run}/Folds/fold_{k:02d}/best_model" for k in used}
            paths = [f"{fold_dirs[k]}/{name}" for k in used for name in filenames]
            tree = git_tree_entries(ref, paths)
            y_by_id = by_id[data_path].iloc[:, c0 - 1:c1 - 1]  # ID became the index

            folds = []
            for k in used:
                fold_res = pd.read_csv(REPO_ROOT / f"{run}/Folds/fold_{k:02d}/Results/{prefix}-{family}.csv",
                                       usecols=["ID", "CATEGORY"])
                train_ids = fold_res.loc[fold_res["CATEGORY"] == "Training", "ID"]
                y_tr = y_by_id.loc[train_ids].to_numpy(float)
                folds.append({
                    "fold": k,
                    "files": [{"path": f"{fold_dirs[k]}/{name}",
                               "size": tree[f"{fold_dirs[k]}/{name}"][0],
                               "git_blob_sha1": tree[f"{fold_dirs[k]}/{name}"][1]}
                              for name in filenames],
                    "y_min": y_tr.min(axis=0).tolist(),
                    "y_max": y_tr.max(axis=0).tolist(),
                })
                if split == "StratifiedCATEGORY":  # cross-check against the training script's KFold
                    assert set(train_ids) == stratified_kfold_train_ids(frames[data_path])[k], \
                        f"{run} fold {k}: Results CATEGORY disagrees with KFold reconstruction"
            n_files += len(paths)
            targets[target] = {"family": family, "trained_on": data_path, "columns": [c0, c1],
                               "folds": folds,
                               "excluded_folds": {str(k): why for k, why in excluded.items()}}
        splits[split] = {"targets": targets}
        print(f"  {split}: done")

    db_tree = git_tree_entries(ref, list(DATABASES.values()))
    databases = {version: {"path": path, "size": db_tree[path][0],
                           "git_blob_sha1": db_tree[path][1]}
                 for version, path in DATABASES.items()}
    water_tree = git_tree_entries(ref, list(WATER_PROFILES.values()))
    water = {"inchikey": WATER_INCHIKEY,
             **{version: {"path": path, "size": water_tree[path][0],
                          "git_blob_sha1": water_tree[path][1]}
                for version, path in WATER_PROFILES.items()}}

    manifest = {
        "description": "COSMO-NET inference manifest: checkpoint files and per-fold "
                       "MinMax target scalers for every split method. "
                       "Generated by build_model_manifest.py.",
        "repository": REPOSITORY,
        "ref": ref,
        "default_split": DEFAULT_SPLIT,
        "cv_tag": CV_TAG, "n_folds": N_FOLDS, "split_seed": SPLIT_SEED,
        "splits": splits,
        "databases": databases,
        "water_reference": water,
    }
    out_path = Path(__file__).with_name("cosmonet_models.json")
    out_path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({n_files} checkpoint files, {len(SPLITS)} splits, at {ref[:12]}).")


if __name__ == "__main__":
    main()
