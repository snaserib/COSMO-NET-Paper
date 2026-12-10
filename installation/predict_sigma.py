"""Predict COSMO-SAC sigma profiles (.sigma files) from SMILES with COSMO-NET.

COSMO-NET combines two models, each averaged over its 5 cross-validation folds:
  * DMPNN  -> sigma profile (COSMO-SAC 2002) or NHB/OH/OT profiles (COSMO-SAC 2010)
  * GCN    -> molecular surface area [A^2] and cavity volume [A^3]
The paper trained these for four split methods; --split chooses which models are used
(default: Stratified). Folds whose training failed are skipped, as in the paper.

Missing checkpoints (~100 MB) are downloaded from GitHub on the first run. Water is
outside the training data, so its DFT reference profile is always used instead of a
prediction (as in the paper). With --use-database, any molecule that is in the DFT
training dataset gets its DFT profile too.

Examples
--------
    python predict_sigma.py --smiles "CCO" "CC(C)=O" --names ethanol acetone
    python predict_sigma.py --input example_molecules.csv --cosmosac 2010 --output my_profiles

Output (one folder per COSMO-SAC version: CSAC-02 and/or CSAC-10)
    <output>/CSAC-10/<INCHIKEY>.sigma          one file per molecule
    <output>/CSAC-10/compounds.txt             index read by easy_COSMOSAC.py / cCOSMO
    <output>/CSAC-10/predictions_summary.csv   area, volume, p(sigma) and SOURCE per molecule
    <output>/predict_sigma.log                 everything printed, with timestamps, plus the
                                               settings and package versions of each run
                                               (appended; change with --log)

Requires the patched DeepChem 2.8.0 (see apply_deepchem_patches.py and README.md).
"""
import argparse
import importlib.metadata
import json
import logging
import os
import platform
import shutil
import sys
import tempfile
from pathlib import Path

# deepchem's GraphConvModel (GCN) needs the Keras 2 API (tf_keras); this must be set
# before tensorflow/deepchem are imported. The second line hides TensorFlow's C++ logs.
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from apply_deepchem_patches import PATCH_DIR, PATCHED_FILES, deepchem_dir, same_content
from download_checkpoints import (SPLITS, TARGETS_FOR, checkpoint_entries, ensure_checkpoints,
                                  ensure_database, ensure_water_profile, is_valid, load_manifest,
                                  resolve_split)

# Console: the messages only. Log file: the same messages with timestamps, plus DEBUG
# lines (run settings, versions, checkpoint paths, one line per molecule).
log = logging.getLogger("cosmonet")

# Elements present in the training data. The patched featurizers only encode these,
# so molecules with any other element cannot be predicted reliably.
ALLOWED_ELEMENTS = {"C", "N", "O", "S", "F", "P", "Cl", "Br", "H"}

# Architectures used at training time: MODEL_HPARAMS in Training/DMPNN/DMPNN-Train-*.py
# (deepchem's default DMPNN: 300-wide encoder, 3 FFN layers of 300) and in
# Training/GCN/GCN-Train-V-A.py. They must match the checkpoints, which are loaded strictly.
DMPNN_HPARAMS = dict(n_tasks=51, enc_dropout_p=0.0, ffn_dropout_p=0.0, depth=3, enc_hidden=300,
                     ffn_hidden=300, ffn_layers=3, ffn_activation="relu", atom_fdim=35)
GCN_HPARAMS = dict(graph_conv_layers=[51, 51], dense_layer_size=51, dropout=0.1, n_tasks=2,
                   number_atom_features=35, batch_normalize=False, uncertainty=False)

SIGMA_VALUES = [round(-0.025 + i * 0.001, 3) for i in range(51)]
PROFILE_TARGETS = {"2002": ["Sigma"], "2010": ["NHB", "OH", "OT"]}
LOGGED_PACKAGES = ["deepchem", "torch", "torch-geometric", "tensorflow", "tf_keras", "rdkit",
                   "numpy", "pandas"]


# --------------------------------------------------------------------------- logging
def setup_logging(log_path):
    log.setLevel(logging.DEBUG)
    log.propagate = False
    log.handlers.clear()
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(console)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    to_file = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    to_file.setLevel(logging.DEBUG)
    to_file.setFormatter(logging.Formatter("%(asctime)s  %(levelname)-7s  %(message)s",
                                           "%Y-%m-%d %H:%M:%S"))
    log.addHandler(to_file)


def log_run_settings(args, split, manifest):
    """Write what is needed to reproduce this run to the log file only."""
    def version(package):
        try:
            return importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            return "not installed"

    log.debug("=" * 78)
    log.debug("predict_sigma.py run")
    log.debug(f"command    : {' '.join(sys.argv)}")
    log.debug(f"working dir: {Path.cwd()}")
    log.debug(f"python     : {platform.python_version()} ({sys.executable})")
    log.debug("packages   : " + ", ".join(f"{p} {version(p)}" for p in LOGGED_PACKAGES))
    log.debug(f"manifest   : checkpoints pinned to {manifest['repository']} @ {manifest['ref']}")
    log.debug(f"settings   : split {split}, COSMO-SAC {args.cosmosac}, "
              f"use-database {args.use_database}, batch size {args.batch_size}")
    log.debug(f"output     : {args.output.resolve()}")


# --------------------------------------------------------------------------- checks
def check_deepchem_patched():
    """Stop early with a clear message if DeepChem is missing, the wrong version or unpatched."""
    dc_dir = deepchem_dir()
    unpatched = [rel for rel in PATCHED_FILES if not same_content(PATCH_DIR / rel, dc_dir / rel)]
    if unpatched:
        sys.exit("DeepChem has not been patched for COSMO-NET, so the models cannot be loaded.\n"
                 "Run this once in the same environment:\n"
                 f"    python {Path(__file__).with_name('apply_deepchem_patches.py')}")
    log.debug(f"DeepChem   : patched copy at {dc_dir}")


def check_checkpoint_versions(ckpt_root, split, targets, manifest):
    """Record whether the checkpoints used are the ones pinned in cosmonet_models.json.

    Downloaded files are always verified. A full clone uses its own Training/ files, which
    differ after retraining until the manifest is rebuilt (build_model_manifest.py).
    """
    entries = checkpoint_entries(manifest, split, targets)
    differ = [e["path"] for e in entries if not is_valid(ckpt_root / e["path"], e)]
    if not differ:
        log.debug(f"Checkpoints: all {len(entries)} files match commit {manifest['ref'][:7]}")
        return
    log.warning(f"Note: {len(differ)} of {len(entries)} checkpoint files in {ckpt_root} differ "
                f"from the versions pinned in cosmonet_models.json (commit "
                f"{manifest['ref'][:7]}). This run uses the local files; run "
                f"build_model_manifest.py after committing them.")
    for path in differ:
        log.debug(f"  differs from pinned version: {path}")


# --------------------------------------------------------------------------- input
def read_input(args):
    """Return a list of (name, smiles) pairs from --smiles or --input."""
    if args.smiles:
        names = args.names or args.smiles
        if len(names) != len(args.smiles):
            sys.exit("--names must have the same number of entries as --smiles.")
        return list(zip(names, args.smiles))

    import pandas as pd
    table = pd.read_csv(args.input)
    columns = {c.lower(): c for c in table.columns}
    smiles_col = columns.get(args.smiles_column.lower())
    if smiles_col is None:
        sys.exit(f"Column '{args.smiles_column}' not found in {args.input}. "
                 f"Available columns: {', '.join(table.columns)}. Use --smiles-column.")
    name_col = columns.get(args.name_column.lower())
    smiles = table[smiles_col].astype(str).str.strip().tolist()
    names = table[name_col].astype(str).tolist() if name_col else smiles
    return list(zip(names, smiles))


def prepare_molecules(pairs):
    """Canonicalise SMILES, compute InChI/InChIKey and drop molecules the models can't handle."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import inchi as rd_inchi, rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")

    records, skipped, seen = [], [], set()
    for name, smi in pairs:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            skipped.append((name, smi, "RDKit could not parse the SMILES"))
            continue
        if len(Chem.GetMolFrags(mol)) > 1:
            skipped.append((name, smi, "more than one fragment (salt or mixture)"))
            continue
        unknown = sorted({a.GetSymbol() for a in mol.GetAtoms()} - ALLOWED_ELEMENTS)
        if unknown:
            skipped.append((name, smi, f"element(s) not in the training data: {', '.join(unknown)}"))
            continue
        inchi = rd_inchi.MolToInchi(mol)
        inchikey = rd_inchi.InchiToInchiKey(inchi) if inchi else None
        if not inchikey:
            skipped.append((name, smi, "could not generate an InChIKey"))
            continue
        if inchikey in seen:
            skipped.append((name, smi, "duplicate of an earlier molecule (same InChIKey)"))
            continue
        seen.add(inchikey)
        records.append(dict(NAME=str(name), SMILES=smi, CanonicalSMILES=Chem.MolToSmiles(mol),
                            INCHI=inchi, INCHIKEY=inchikey,
                            FORMULA=rdMolDescriptors.CalcMolFormula(mol),
                            HEAVY_ATOMS=mol.GetNumHeavyAtoms()))
    return records, skipped


def read_sigma_file(path, targets):
    """Read area, volume and p(sigma) profile(s) from a .sigma file."""
    import numpy as np
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    meta = json.loads(lines[0].split("# meta:", 1)[1])
    area = float(meta["area [A^2]"])
    values = np.array([float(line.split()[1]) for line in lines
                       if line.strip() and not line.startswith("#")])
    blocks = values.reshape(len(targets), 51) / area  # stored as p(sigma) * area
    return area, float(meta["volume [A^3]"]), dict(zip(targets, blocks))


# --------------------------------------------------------------------------- models
def featurize(records):
    """Featurize for DMPNN and GCN; returns (X_dmpnn, X_gcn, ok_mask)."""
    import numpy as np
    import deepchem as dc

    smiles = [r["CanonicalSMILES"] for r in records]
    X_dmpnn = dc.feat.DMPNNFeaturizer().featurize(smiles)
    X_gcn = dc.feat.ConvMolFeaturizer(per_atom_fragmentation=False,
                                      use_chirality=True).featurize(smiles)
    # Featurizers put an empty array in place of a molecule they could not featurize.
    failed = np.array([(isinstance(a, np.ndarray) and a.size == 0) or
                       (isinstance(b, np.ndarray) and b.size == 0)
                       for a, b in zip(X_dmpnn, X_gcn)], dtype=bool)
    return X_dmpnn[~failed], X_gcn[~failed], ~failed


# Fold models stay in this process. The Space predicts many molecules; restoring
# every fold from disk on each call is most of the wait.
_FOLD_MODELS = {}


def _fold_model(target, split, fold, spec, ckpt_root, batch_size):
    """Return the restored model for one fold, loading it on first use."""
    import deepchem as dc
    from deepchem.models.torch_models import DMPNNModel

    first_file = Path(ckpt_root) / fold["files"][0]["path"]
    key = (split, target, fold["fold"], str(first_file), int(batch_size))
    cached = _FOLD_MODELS.get(key)
    if cached is not None:
        return cached
    model_dir = os.path.join(tempfile.gettempdir(), "cosmonet_model_dirs",
                             f"{split}_{target}_{fold['fold']}")
    os.makedirs(model_dir, exist_ok=True)
    if spec["family"] == "DMPNN":
        model = DMPNNModel(**DMPNN_HPARAMS, mode="regression", batch_size=batch_size,
                           model_dir=model_dir)
        model.restore(checkpoint=str(first_file))
    else:  # GCN: TensorFlow checkpoint, restored by its prefix (no extension)
        model = dc.models.GraphConvModel(**GCN_HPARAMS, mode="regression",
                                         batch_size=batch_size, model_dir=model_dir)
        model.restore(checkpoint=str(first_file.with_suffix("")))
    _FOLD_MODELS[key] = model
    log.debug(f"  {target:<5} fold {fold['fold']} loaded: {first_file}")
    return model


def load_fold_models(targets, split, manifest, ckpt_root, batch_size):
    """Restore every fold used for `targets` and keep it for later predictions."""
    for target in targets:
        spec = manifest["splits"][split]["targets"][target]
        for fold in spec["folds"]:
            _fold_model(target, split, fold, spec, ckpt_root, batch_size)
            log.info(f"  {target:<5} fold {fold['fold']} ready")
        for k, why in spec.get("excluded_folds", {}).items():
            log.info(f"  {target:<5} fold {k} skipped: {why}")


def _undo_minmax(prediction, y_min, y_max):
    """Map one fold's model output from the unit interval back to physical units.

    One molecule is predicted with shape (1, n_tasks). DeepChem's
    MinMaxTransformer.untransform expands that size-1 axis and returns an
    (n_tasks, n_tasks) outer product. The row kept for the molecule is then
    scaled by task 0. Task 0 of a sigma profile has range 0, so that profile
    is all zeros. Scaling here keeps the prediction shaped (molecules, tasks).
    """
    import numpy as np

    values = np.asarray(prediction, dtype=float)
    low = np.asarray(y_min, dtype=float)
    high = np.asarray(y_max, dtype=float)
    return values * (high - low) + low


def predict_target(target, split, X, manifest, ckpt_root, batch_size, workdir):
    """Fold-averaged prediction for one target, back in physical units.

    `workdir` is unused. Models are restored once per process and reused.
    """
    del workdir
    import numpy as np
    from deepchem.data import NumpyDataset

    spec = manifest["splits"][split]["targets"][target]
    fold_predictions = []
    for fold in spec["folds"]:  # failed folds are not listed, so they are skipped
        model = _fold_model(target, split, fold, spec, ckpt_root, batch_size)
        prediction = model.predict(NumpyDataset(X=X))
        fold_predictions.append(_undo_minmax(prediction, fold["y_min"], fold["y_max"]))
        log.info(f"  {target:<5} fold {fold['fold']} done")
    for k, why in spec.get("excluded_folds", {}).items():
        log.info(f"  {target:<5} fold {k} skipped: {why}")
    # Densities, area and volume are non-negative; fold averaging plus un-scaling can
    # leave tiny negative values near zero, so clip them.
    return np.clip(np.mean(fold_predictions, axis=0), 0, None)


# --------------------------------------------------------------------------- output
def render_sigma_text(row, area, volume, profiles):
    """COSMO-SAC `.sigma` text. `profiles` are p(σ); the table is p(σ)·A."""
    metadata = {
        "name": row["NAME"], "CAS": "?",
        "area [A^2]": float(area), "volume [A^3]": float(volume),
        "r_av [A]": 1.4333857897825393, "f_decay": 3.57, "sigma_hb [e/A^2]": 0.0084,
        "averaging": "B3LYP/6-31G",
        "disp. flag": "NHB", "disp. e/kB [K]": 1.0,  # not used by COSMO-SAC 2002/2010
        "INCHIKEY": row["INCHIKEY"], "SMILES": row["CanonicalSMILES"], "INCHI": row["INCHI"],
    }
    lines = [f"# meta: {json.dumps(metadata)}",
             "# Rows are given as: sigma [e/A^2] followed by a space, then psigmaA [A^2]"]
    if len(profiles) == 3:
        lines.append("# In the case of three sigma profiles, the order is NHB, OH, then OT")
    else:
        lines.append("# Single sigma profile (COSMO-SAC 2002 format)")
    for profile in profiles:
        for sigma, value in zip(SIGMA_VALUES, profile * area):
            lines.append(f"{sigma:+.3f} {float(value):.14e}")
    return "\n".join(lines) + "\n"


def write_sigma_file(path, row, area, volume, profiles):
    with open(path, "w", newline="\n") as f:
        f.write(render_sigma_text(row, area, volume, profiles))


def write_outputs(out_dir, rows, area, volume, profiles, sources, copies):
    import pandas as pd

    out_dir.mkdir(parents=True, exist_ok=True)
    for i, row in enumerate(rows):
        path = out_dir / f"{row['INCHIKEY']}.sigma"
        if row["INCHIKEY"] in copies:  # DFT reference file: copy it unchanged
            shutil.copyfile(copies[row["INCHIKEY"]], path)
        else:
            write_sigma_file(path, row, area[i], volume[i], [p[i] for p in profiles.values()])

    # compounds.txt: space-separated index that cCOSMO.DelawareProfileDatabase reads.
    # NAME holds the InChIKey (the identifier used to look up <INCHIKEY>.sigma).
    compounds = pd.DataFrame({
        "ID": range(1, len(rows) + 1),
        "FORMULA": [r["FORMULA"] for r in rows],
        "CAS": "?",
        "NAME": [r["INCHIKEY"] for r in rows],
        "SMILES": [r["CanonicalSMILES"] for r in rows],
        "INCHI": [r["INCHI"] for r in rows],
        "INCHIKEY": [r["INCHIKEY"] for r in rows],
        "COMP_NAME": ["_".join(r["NAME"].split()) or r["INCHIKEY"] for r in rows],
    })
    compounds.to_csv(out_dir / "compounds.txt", index=False, sep=" ", lineterminator="\n")

    summary = pd.DataFrame({
        "NAME": [r["NAME"] for r in rows],
        "SMILES": [r["SMILES"] for r in rows],
        "CanonicalSMILES": [r["CanonicalSMILES"] for r in rows],
        "INCHIKEY": [r["INCHIKEY"] for r in rows],
        "SOURCE": sources,
        "area [A^2]": area,
        "volume [A^3]": volume,
    })
    blocks = [summary]
    for target, values in profiles.items():
        prefix = "sigma" if target == "Sigma" else target.lower()
        blocks.append(pd.DataFrame(values, columns=[f"{prefix}_{s:+.3f}" for s in SIGMA_VALUES]))
    pd.concat(blocks, axis=1).to_csv(out_dir / "predictions_summary.csv", index=False)


# --------------------------------------------------------------------------- main
def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--smiles", nargs="+", metavar="SMILES",
                        help="One or more SMILES strings (quote them in the shell).")
    source.add_argument("--input", type=Path, metavar="CSV",
                        help="CSV file with one molecule per row.")
    parser.add_argument("--names", nargs="+",
                        help="Names for the --smiles molecules (default: the SMILES).")
    parser.add_argument("--smiles-column", default="smiles",
                        help="SMILES column in --input (case-insensitive, default: smiles).")
    parser.add_argument("--name-column", default="name",
                        help="Optional name column in --input (default: name).")
    parser.add_argument("--cosmosac", choices=["2002", "2010", "both"], default="both",
                        help="Which COSMO-SAC version to write .sigma files for (default: both).")
    parser.add_argument("--split", default="Stratified",
                        help=f"Which split method's models to use: {', '.join(SPLITS)} "
                             f"(default: Stratified).")
    parser.add_argument("--output", type=Path, default=Path("cosmonet_output"),
                        help="Output folder (default: ./cosmonet_output).")
    parser.add_argument("--log", type=Path, default=None,
                        help="Log file; each run is appended (default: <output>/predict_sigma.log).")
    parser.add_argument("--use-database", action="store_true",
                        help="For molecules already in the COSMO-NET DFT dataset, write the DFT "
                             "profile instead of a prediction (downloads Data/CSAC-*.csv once).")
    parser.add_argument("--checkpoint-dir", type=Path, default=None,
                        help="Folder holding (or receiving) the checkpoints "
                             "(default: installation/checkpoints/).")
    parser.add_argument("--no-download", action="store_true",
                        help="Never download; fail if checkpoints are missing.")
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def run(args):
    versions = ["2002", "2010"] if args.cosmosac == "both" else [args.cosmosac]
    targets = TARGETS_FOR[args.cosmosac]
    split = resolve_split(args.split)
    manifest = load_manifest()
    log_run_settings(args, split, manifest)
    check_deepchem_patched()

    # 1. Molecules -----------------------------------------------------------------
    records, skipped = prepare_molecules(read_input(args))
    log.info(f"Read {len(records) + len(skipped)} molecule(s): {len(records)} valid, "
             f"{len(skipped)} skipped.")
    for name, smi, reason in skipped:
        log.warning(f"Skipping {name} ({smi}): {reason}")
    if not records:
        sys.exit("No valid molecules to predict.")

    # 2. DFT reference data (water always; the training dataset with --use-database) ---
    import numpy as np
    import pandas as pd

    # reference[version][inchikey] = (area, volume, {target: p(sigma)}, source, file to copy)
    reference = {v: {} for v in versions}
    water_key = manifest["water_reference"]["inchikey"]
    if any(r["INCHIKEY"] == water_key for r in records):
        for version in versions:
            path = ensure_water_profile(version, manifest, dest=args.checkpoint_dir,
                                        offline=args.no_download)
            area_w, volume_w, profiles_w = read_sigma_file(path, PROFILE_TARGETS[version])
            reference[version][water_key] = (area_w, volume_w, profiles_w,
                                             "DFT (water reference profile)", path)
            log.debug(f"Water reference profile ({version}): {path}")
        log.info("Water: using the DFT reference profile (water is outside the training data).")

    if args.use_database:
        target_specs = manifest["splits"][split]["targets"]
        for version in versions:
            path = ensure_database(version, manifest, dest=args.checkpoint_dir,
                                   offline=args.no_download)
            table = pd.read_csv(path).drop_duplicates(subset="INCHIKEY").set_index("INCHIKEY",
                                                                                    drop=False)
            found = 0
            for r in records:
                if r["INCHIKEY"] in table.index and r["INCHIKEY"] not in reference[version]:
                    row = table.loc[r["INCHIKEY"]]
                    profiles_db = {}
                    for t in PROFILE_TARGETS[version]:
                        c0, c1 = target_specs[t]["columns"]  # column positions in the CSV
                        profiles_db[t] = row.iloc[c0:c1].to_numpy(dtype=float)
                    reference[version][r["INCHIKEY"]] = (
                        float(row["area [A^2]"]), float(row["volume [A^3]"]), profiles_db,
                        "DFT (COSMO-NET dataset)", None)
                    found += 1
            log.info(f"COSMO-SAC {version}: {found} molecule(s) found in the DFT dataset ({path}).")

    # 3. Predict the molecules that are not covered by DFT reference data ------------
    to_predict = [r for r in records if any(r["INCHIKEY"] not in reference[v] for v in versions)]
    for r in to_predict:
        if r["HEAVY_ATOMS"] < 3:
            log.warning(f"Warning: {r['NAME']} has only {r['HEAVY_ATOMS']} heavy atom(s). "
                        f"Predictions for very small molecules are less accurate (see README.md).")

    predicted = {}
    if to_predict:
        ckpt_root = ensure_checkpoints(targets, split, manifest, dest=args.checkpoint_dir,
                                       offline=args.no_download)
        log.info(f"Using the {split} models in {ckpt_root}")
        check_checkpoint_versions(ckpt_root, split, targets, manifest)
        log.info("Loading DeepChem (the first import can take a minute)...")
        log.info(f"Featurizing {len(to_predict)} molecule(s)...")
        X_dmpnn, X_gcn, ok = featurize(to_predict)
        for r, good in zip(to_predict, ok):
            if not good:
                log.warning(f"Skipping {r['NAME']} ({r['SMILES']}): featurization failed")
        to_predict = [r for r, good in zip(to_predict, ok) if good]
        if to_predict:
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as workdir:
                for target in targets:
                    log.info(f"Predicting {target} ...")
                    predicted[target] = predict_target(target, split,
                                                       X_gcn if target == "VA" else X_dmpnn,
                                                       manifest, ckpt_root, args.batch_size, workdir)
    row_of = {r["INCHIKEY"]: i for i, r in enumerate(to_predict)}

    # 4. Assemble and write each COSMO-SAC version ------------------------------------
    for version in versions:
        rows, area, volume, sources, copies = [], [], [], [], {}
        profiles = {t: [] for t in PROFILE_TARGETS[version]}
        for r in records:
            key = r["INCHIKEY"]
            if key in reference[version]:
                a, v, ref_profiles, source, copy_from = reference[version][key]
                for t in profiles:
                    profiles[t].append(ref_profiles[t])
                if copy_from is not None:
                    copies[key] = copy_from
            elif key in row_of:
                j = row_of[key]
                a, v = predicted["VA"][j]
                for t in profiles:
                    profiles[t].append(predicted[t][j])
                source = "predicted (COSMO-NET)"
            else:
                continue  # featurization failed
            rows.append(r)
            area.append(a)
            volume.append(v)
            sources.append(source)

        out_dir = args.output / f"CSAC-{version[2:]}"
        write_outputs(out_dir, rows, np.array(area), np.array(volume),
                      {t: np.array(p) for t, p in profiles.items()}, sources, copies)
        log.info(f"COSMO-SAC {version}: wrote {len(rows)} .sigma file(s), compounds.txt and "
                 f"predictions_summary.csv to {out_dir.resolve()}")
        for r, a, v, s in zip(rows, area, volume, sources):
            log.debug(f"  {version}  {r['NAME']:<25} {r['INCHIKEY']}  A={a:8.2f}  V={v:8.2f}  {s}")


def main():
    args = parse_args()
    log_path = args.log or args.output / "predict_sigma.log"
    setup_logging(log_path)
    try:
        run(args)
    except SystemExit as stop:
        if isinstance(stop.code, str):  # sys.exit("message"): log it, then exit with 1
            log.error(stop.code)
            log.info(f"Log: {log_path.resolve()}")
            raise SystemExit(1) from None
        raise
    except Exception:
        log.exception("predict_sigma.py stopped with an error")
        log.info(f"Log: {log_path.resolve()}")
        raise SystemExit(1) from None
    log.info(f"Log: {log_path.resolve()}")


if __name__ == "__main__":
    main()
