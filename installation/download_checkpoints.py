"""Download the COSMO-NET model checkpoints needed for inference.

Only the checkpoints used for prediction are downloaded (about 100 MB per split
method, rather than the ~10 GB repository): the 5-fold DMPNN sigma-profile models and
the 5-fold GCN area/volume model of one split method (default: Stratified), plus the
DFT water profiles. Files come from the commit pinned in cosmonet_models.json, and each
one is checked against its git blob hash.

    python download_checkpoints.py                   # Stratified, COSMO-SAC 2002 + 2010
    python download_checkpoints.py --cosmosac 2010   # only what COSMO-SAC 2010 needs
    python download_checkpoints.py --split Scaffold  # the models of another split method
    python download_checkpoints.py --dest /scratch/cosmonet_checkpoints

predict_sigma.py calls this automatically, so running it by hand is only needed to
pre-fetch the files, e.g. on a cluster whose compute nodes have no internet access.
"""
import argparse
import hashlib
import json
import logging
import sys
import time
import urllib.request
from pathlib import Path

# Shared with predict_sigma.py, which also sends these messages to its log file.
log = logging.getLogger("cosmonet")

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
MANIFEST_PATH = HERE / "cosmonet_models.json"
DEFAULT_DEST = HERE / "checkpoints"

# Which trained models each COSMO-SAC version needs.
TARGETS_FOR = {
    "2002": ["Sigma", "VA"],              # full sigma profile (DMPNN) + area/volume (GCN)
    "2010": ["NHB", "OH", "OT", "VA"],    # NHB/OH/OT profiles (DMPNN) + area/volume (GCN)
}
TARGETS_FOR["both"] = ["Sigma", "NHB", "OH", "OT", "VA"]

# Split methods of the paper (short name -> name used in Training/). Each has its own
# 5-fold models; Stratified (the predefined CATEGORY split) is the default.
SPLITS = {"Stratified": "StratifiedCATEGORY", "Fingerprint": "FingerprintSplitter",
          "MaxMin": "MaxMinSplitter", "Scaffold": "ScaffoldSplitter"}


def resolve_split(name):
    """Accept a short ('Scaffold') or full ('ScaffoldSplitter') split name."""
    for short, full in SPLITS.items():
        if name.lower() in (short.lower(), full.lower()):
            return full
    raise SystemExit(f"Unknown split '{name}'. Choose one of: {', '.join(SPLITS)}")


def load_manifest():
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        return json.load(f)


def git_blob_sha1(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def is_valid(path, entry):
    """True if `path` is exactly the file the manifest pins (same size and git blob hash)."""
    return path.is_file() and path.stat().st_size == entry["size"] and \
        git_blob_sha1(path.read_bytes()) == entry["git_blob_sha1"]


def _download(url, entry, dest_path, retries=3):
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_name(dest_path.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "cosmonet-installer"})
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                data = response.read()
            if git_blob_sha1(data) != entry["git_blob_sha1"]:
                raise IOError("checksum mismatch (incomplete or altered download)")
            tmp_path.write_bytes(data)
            tmp_path.replace(dest_path)
            return
        except Exception as exc:  # network errors, HTTP errors, checksum mismatch
            if attempt == retries:
                raise RuntimeError(f"Could not download {url}: {exc}") from exc
            log.warning(f"    retrying ({exc})")
            time.sleep(2 * attempt)


def _fetch(entries, dest, manifest, offline):
    """Make sure every file in `entries` exists (and is valid) under `dest`."""
    missing = [e for e in entries if not is_valid(dest / e["path"], e)]
    if not missing:
        return
    if offline:
        raise SystemExit(f"{len(missing)} file(s) missing under {dest} and downloading is "
                         f"disabled. Run download_checkpoints.py first, or drop --no-download.")
    base = f"https://raw.githubusercontent.com/{manifest['repository']}/{manifest['ref']}"
    total_mb = sum(e["size"] for e in missing) / 1e6
    log.info(f"Downloading {len(missing)} file(s), {total_mb:.0f} MB, into {dest}")
    for i, entry in enumerate(missing, 1):
        log.info(f"  [{i}/{len(missing)}] {entry['path']} ({entry['size'] / 1e6:.1f} MB)")
        _download(f"{base}/{entry['path']}", entry, dest / entry["path"])


def checkpoint_entries(manifest, split, targets):
    specs = manifest["splits"][split]["targets"]
    return [f for t in targets for fold in specs[t]["folds"] for f in fold["files"]]


def ensure_checkpoints(targets, split, manifest=None, dest=None, offline=False):
    """Return the directory that holds the Training/... checkpoint tree for `targets`.

    With no explicit `dest`, a full clone's own Training/ folder is used when it already
    has the files; otherwise they are downloaded into installation/checkpoints/.
    """
    manifest = manifest or load_manifest()
    entries = checkpoint_entries(manifest, split, targets)
    if dest is None:
        if all((REPO_ROOT / e["path"]).is_file() for e in entries):
            return REPO_ROOT
        dest = DEFAULT_DEST
    dest = Path(dest)
    _fetch(entries, dest, manifest, offline)
    return dest


def ensure_file(entry, manifest=None, dest=None, offline=False):
    """Return a local path for one manifest file entry, downloading it if needed."""
    manifest = manifest or load_manifest()
    if dest is None:
        if (REPO_ROOT / entry["path"]).is_file():
            return REPO_ROOT / entry["path"]
        dest = DEFAULT_DEST
    dest = Path(dest)
    _fetch([entry], dest, manifest, offline)
    return dest / entry["path"]


def ensure_database(version, manifest=None, dest=None, offline=False):
    """Return the path of Data/CSAC-<version>.csv (the DFT dataset COSMO-NET was trained on)."""
    manifest = manifest or load_manifest()
    return ensure_file(manifest["databases"][version], manifest, dest, offline)


def ensure_water_profile(version, manifest=None, dest=None, offline=False):
    """Return the path of the DFT water .sigma file for COSMO-SAC `version`."""
    manifest = manifest or load_manifest()
    return ensure_file(manifest["water_reference"][version], manifest, dest, offline)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cosmosac", choices=["2002", "2010", "both"], default="both",
                        help="Download the models for this COSMO-SAC version (default: both).")
    parser.add_argument("--split", default="Stratified",
                        help=f"Split method whose models to download: {', '.join(SPLITS)} "
                             f"(default: Stratified).")
    parser.add_argument("--dest", type=Path, default=None,
                        help="Where to store the files (default: installation/checkpoints/, "
                             "or nothing is downloaded if this is a full clone that already "
                             "contains them).")
    parser.add_argument("--with-database", action="store_true",
                        help="Also download the DFT reference data (Data/CSAC-*.csv) used by "
                             "predict_sigma.py --use-database.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)

    manifest = load_manifest()
    root = ensure_checkpoints(TARGETS_FOR[args.cosmosac], resolve_split(args.split), manifest,
                              dest=args.dest)
    versions = ["2002", "2010"] if args.cosmosac == "both" else [args.cosmosac]
    for version in versions:
        ensure_water_profile(version, manifest, dest=args.dest)
        if args.with_database:
            ensure_database(version, manifest, dest=args.dest)
    log.info(f"All files present and verified in {root}")


if __name__ == "__main__":
    sys.exit(main())
