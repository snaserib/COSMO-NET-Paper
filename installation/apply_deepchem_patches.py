"""Install the COSMO-NET modifications to DeepChem 2.8.0 into the active environment.

COSMO-NET was trained with four modified DeepChem files (see "DeepChem Modifications" in
the repository README). They restrict atom featurisation to the eight elements in the
training data (C, N, O, S, F, P, Cl, Br), giving 35 atom features, and add a softplus
output so predicted profiles are non-negative. The trained checkpoints do not load
correctly without them.

This script copies the files from deepchem_patches/ over the installed ones. Each
original is kept next to it as <file>.orig.

    python apply_deepchem_patches.py            # patch, then verify
    python apply_deepchem_patches.py --check    # only verify
    python apply_deepchem_patches.py --restore  # put the original DeepChem files back

Run it with the Python of the environment you will use (activate the venv first).
"""
import argparse
import importlib.metadata
import importlib.util
import os
import shutil
import sys
from pathlib import Path

REQUIRED_VERSION = "2.8.0"
PATCH_DIR = Path(__file__).resolve().parent / "deepchem_patches"
PATCHED_FILES = [
    "feat/molecule_featurizers/dmpnn_featurizer.py",  # DMPNN atom features (35)
    "models/torch_models/layers.py",                  # DMPNN softplus output
    "feat/graph_features.py",                         # GCN atom features (35)
    "models/graph_models.py",                         # GCN softplus output
]


def deepchem_dir():
    spec = importlib.util.find_spec("deepchem")  # locates the package without importing it
    if spec is None or not spec.submodule_search_locations:
        sys.exit(f"DeepChem is not installed for {sys.executable}.\n"
                 f"Install the requirements first: pip install -r requirements.txt")
    version = importlib.metadata.version("deepchem")
    if version != REQUIRED_VERSION:
        sys.exit(f"Found deepchem {version}, but these patches are for deepchem "
                 f"{REQUIRED_VERSION}.\nRun: pip install deepchem=={REQUIRED_VERSION}")
    return Path(list(spec.submodule_search_locations)[0])


def same_content(a, b):
    def normalized(path):
        return path.read_bytes().replace(b"\r\n", b"\n")
    return a.is_file() and b.is_file() and normalized(a) == normalized(b)


def apply(dc_dir):
    for rel in PATCHED_FILES:
        src, dst = PATCH_DIR / rel, dc_dir / rel
        if same_content(src, dst):
            print(f"  already patched  {rel}")
            continue
        backup = dst.with_name(dst.name + ".orig")
        try:
            if not backup.exists():
                shutil.copy2(dst, backup)
            shutil.copyfile(src, dst)  # new mtime, so Python recompiles the cached .pyc
        except PermissionError:
            sys.exit(f"No permission to write {dst}.\n"
                     f"Use a virtual environment you own (see README.md), not a system Python.")
        print(f"  patched          {rel}   (original saved as {backup.name})")


def restore(dc_dir):
    for rel in PATCHED_FILES:
        dst = dc_dir / rel
        backup = dst.with_name(dst.name + ".orig")
        if backup.exists():
            shutil.copyfile(backup, dst)
            backup.unlink()
            print(f"  restored         {rel}")
        else:
            print(f"  no backup found  {rel}   (left unchanged)")


def verify(dc_dir):
    """Check the files match and that featurizers produce the 35 features training used."""
    stale = [rel for rel in PATCHED_FILES if not same_content(PATCH_DIR / rel, dc_dir / rel)]
    if stale:
        print("Not patched:\n  " + "\n  ".join(stale))
        return False

    print("Files match. Checking feature sizes (importing DeepChem can take a minute)...")
    os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    from rdkit import Chem
    import deepchem as dc
    from deepchem.feat.graph_features import atom_features_1
    from deepchem.feat.molecule_featurizers.dmpnn_featurizer import atom_features

    smiles = "CCOc1ccccc1Cl"
    atom = Chem.MolFromSmiles(smiles).GetAtoms()[0]
    checks = {
        "DMPNN atom_features": len(atom_features(atom)),
        "GCN atom_features_1": len(atom_features_1(atom, use_chirality=True)),
        "ConvMolFeaturizer": dc.feat.ConvMolFeaturizer(
            per_atom_fragmentation=False, use_chirality=True
        ).featurize([Chem.MolFromSmiles(smiles)])[0].get_atom_features().shape[1],
        "DMPNNFeaturizer": dc.feat.DMPNNFeaturizer().featurize([smiles])[0].node_features.shape[1],
    }
    for name, size in checks.items():
        print(f"  {name:<22} {size:>3} features  {'OK' if size == 35 else 'WRONG (expected 35)'}")
    return all(size == 35 for size in checks.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Only verify; change nothing.")
    mode.add_argument("--restore", action="store_true", help="Restore the original files.")
    args = parser.parse_args()

    dc_dir = deepchem_dir()
    print(f"DeepChem {REQUIRED_VERSION} found at {dc_dir}")
    if args.restore:
        restore(dc_dir)
        return 0
    if not args.check:
        apply(dc_dir)
    if verify(dc_dir):
        print("DeepChem is patched correctly.")
        return 0
    print("DeepChem is NOT patched correctly.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
