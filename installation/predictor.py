"""COSMO-SAC 2010 sigma profiles for the COSMO-NET Space.

A SMILES string is parsed, then looked up by InChIKey in Data/CSAC-2010.csv.
A hit returns that DFT row. A miss is predicted with the Stratified DMPNN and
GCN folds, which stay loaded for the life of the process. Water always uses
the DFT reference profile.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

# Set before predict_sigma imports TensorFlow on the first prediction.
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd

import predict_sigma as sigma
from download_checkpoints import (TARGETS_FOR, ensure_checkpoints, ensure_database,
                                  ensure_water_profile, load_manifest, resolve_split)

MAX_COMPOUNDS = 100
VERSION = "2010"
SOURCE_DATASET = "DFT (COSMO-NET dataset)"
SOURCE_WATER = "DFT (water reference profile)"
SOURCE_PREDICTED = "predicted (COSMO-NET)"


class InputError(Exception):
    """The request cannot be run. No profile and no zip."""


@dataclass(frozen=True)
class Rejected:
    smiles: str
    reason: str


@dataclass(frozen=True)
class Profile:
    smiles: str
    canonical_smiles: str
    inchikey: str
    inchi: str
    area: float
    volume: float
    profiles: dict
    source: str
    sigma_text: str

    def psigma_a(self):
        """p(σ)·A for NHB, OH, and OT, in that order."""
        return {name: self.profiles[name] * self.area
                for name in sigma.PROFILE_TARGETS[VERSION]}


def user_reason(reason):
    """Short page text for a reason returned by prepare_molecules."""
    if reason.startswith("RDKit could not parse") or reason.startswith("could not generate"):
        return "Not a valid SMILES."
    if reason.startswith("more than one fragment"):
        return "Salt or multi-fragment SMILES."
    if reason.startswith("element"):
        return "Element not in the training data."
    if reason.startswith("duplicate"):
        return "Duplicate of an earlier molecule (same InChIKey)."
    return reason


def parse_smiles_list(text):
    """Non-empty lines of a text area. Blank lines are ignored."""
    return [line.strip() for line in (text or "").splitlines() if line.strip()]


def write_sigma_zip(profiles, path):
    """Zip a `sigma/` folder of `<INCHIKEY>.sigma` files."""
    import zipfile
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for profile in profiles:
            archive.writestr(f"sigma/{profile.inchikey}.sigma", profile.sigma_text)


def parse_smiles_file(path):
    """One SMILES per line, or a CSV with a smiles column."""
    path = sigma.Path(path)
    if path.suffix.lower() == ".csv":
        table = pd.read_csv(path)
        columns = {str(c).lower().strip(): c for c in table.columns}
        if "smiles" not in columns:
            table = pd.read_csv(path, header=None)
            column = table.columns[0]
        else:
            column = columns["smiles"]
        return [str(value).strip() for value in table[column].tolist()
                if str(value).strip() and str(value).strip().lower() != "nan"]
    return parse_smiles_list(path.read_text(encoding="utf-8"))


class CosmoNetPredictor:
    """2010 profiles from the DFT table, then the cached Stratified models."""

    def __init__(self, checkpoint_dir=None, offline=False, batch_size=64, preload=False):
        self.checkpoint_dir = None if checkpoint_dir is None else sigma.Path(checkpoint_dir)
        self.offline = offline
        self.batch_size = batch_size
        self.split = resolve_split("Stratified")
        self.manifest = load_manifest()
        self.targets = TARGETS_FOR[VERSION]
        self._table = None
        self._water_key = self.manifest["water_reference"]["inchikey"]
        self._water = None
        self._ckpt_root = None
        if preload:
            self.load()

    def load(self):
        """Read the DFT table and restore the fold models."""
        self._database()
        self._water_profile()
        root = self._checkpoints()
        sigma.check_deepchem_patched()
        sigma.log.info("Loading Stratified COSMO-SAC 2010 models...")
        sigma.load_fold_models(self.targets, self.split, self.manifest, root, self.batch_size)

    def predict_one(self, smiles):
        """One SMILES. Raises InputError when the string is rejected."""
        text = (smiles or "").strip()
        if not text:
            raise InputError("Enter a SMILES string.")
        results = self.predict_many([text])
        item = results[0]
        if isinstance(item, Rejected):
            raise InputError(item.reason)
        return item

    def predict_many(self, smiles_list):
        """Each input line becomes a Profile or a Rejected, in the same order.

        More than 100 non-empty strings raises InputError before any prediction.
        """
        items = [str(s).strip() for s in smiles_list if str(s).strip()]
        if not items:
            raise InputError("Enter at least one SMILES string.")
        if len(items) > MAX_COMPOUNDS:
            raise InputError(f"At most {MAX_COMPOUNDS} compounds.")

        pending = []
        ordered = []
        seen = set()
        for text in items:
            record, reason = self._classify(text)
            if reason is not None:
                ordered.append(Rejected(text, reason))
                continue
            if record["INCHIKEY"] in seen:
                ordered.append(Rejected(text, user_reason("duplicate of an earlier molecule")))
                continue
            seen.add(record["INCHIKEY"])
            pending.append(record)
            ordered.append(record)

        resolved = {record["INCHIKEY"]: self._from_reference(record) for record in pending}
        missing = [record for record in pending if resolved[record["INCHIKEY"]] is None]
        if missing:
            predicted = self._predict_records(missing)
            resolved.update(predicted)
        return [resolved[item["INCHIKEY"]] if isinstance(item, dict) else item
                for item in ordered]

    def _classify(self, smiles):
        records, skipped = sigma.prepare_molecules([("molecule", smiles)])
        if skipped:
            return None, user_reason(skipped[0][2])
        return records[0], None

    def _from_reference(self, record):
        key = record["INCHIKEY"]
        if key == self._water_key:
            area, volume, profiles = self._water_profile()
            return self._profile(record, area, volume, profiles, SOURCE_WATER)
        table = self._database()
        if key in table.index:
            row = table.loc[key]
            specs = self.manifest["splits"][self.split]["targets"]
            profiles = {}
            for target in sigma.PROFILE_TARGETS[VERSION]:
                start, stop = specs[target]["columns"]
                profiles[target] = row.iloc[start:stop].to_numpy(dtype=float)
            return self._profile(record, float(row["area [A^2]"]), float(row["volume [A^3]"]),
                                 profiles, SOURCE_DATASET)
        return None

    def _predict_records(self, records):
        for record in records:
            if record["HEAVY_ATOMS"] < 3:
                sigma.log.warning(f"Warning: {record['NAME']} has only {record['HEAVY_ATOMS']} "
                                  f"heavy atom(s). Predictions for very small molecules are "
                                  f"less accurate.")
        sigma.check_deepchem_patched()
        sigma.log.info("Loading DeepChem (the first import can take a minute)...")
        features_dmpnn, features_gcn, ok = sigma.featurize(records)
        good = [record for record, keep in zip(records, ok) if keep]
        failed = {record["INCHIKEY"]: Rejected(record["SMILES"], "Featurization failed.")
                  for record, keep in zip(records, ok) if not keep}
        if not good:
            return failed
        root = self._checkpoints()
        sigma.check_checkpoint_versions(root, self.split, self.targets, self.manifest)
        predicted = {}
        for target in self.targets:
            sigma.log.info(f"Predicting {target} ...")
            # featurize already dropped the molecules it could not featurize.
            features = features_gcn if target == "VA" else features_dmpnn
            predicted[target] = sigma.predict_target(
                target, self.split, features, self.manifest, root, self.batch_size, None)
        found = {}
        for index, record in enumerate(good):
            area, volume = predicted["VA"][index]
            profiles = {target: predicted[target][index]
                        for target in sigma.PROFILE_TARGETS[VERSION]}
            found[record["INCHIKEY"]] = self._profile(
                record, float(area), float(volume), profiles, SOURCE_PREDICTED)
        found.update(failed)
        return found

    def _profile(self, record, area, volume, profiles, source):
        ordered = [np.asarray(profiles[target], dtype=float)
                   for target in sigma.PROFILE_TARGETS[VERSION]]
        stored = {target: values for target, values in zip(sigma.PROFILE_TARGETS[VERSION], ordered)}
        return Profile(
            smiles=record["SMILES"],
            canonical_smiles=record["CanonicalSMILES"],
            inchikey=record["INCHIKEY"],
            inchi=record["INCHI"],
            area=float(area),
            volume=float(volume),
            profiles=stored,
            source=source,
            sigma_text=sigma.render_sigma_text(record, area, volume, ordered),
        )

    def _database(self):
        if self._table is None:
            path = ensure_database(VERSION, self.manifest, dest=self.checkpoint_dir,
                                   offline=self.offline)
            self._table = (pd.read_csv(path)
                           .drop_duplicates(subset="INCHIKEY")
                           .set_index("INCHIKEY", drop=False))
            sigma.log.info(f"DFT dataset: {len(self._table)} molecules in {path}")
        return self._table

    def _water_profile(self):
        if self._water is None:
            path = ensure_water_profile(VERSION, self.manifest, dest=self.checkpoint_dir,
                                        offline=self.offline)
            area, volume, profiles = sigma.read_sigma_file(path, sigma.PROFILE_TARGETS[VERSION])
            self._water = (area, volume, profiles)
        return self._water

    def _checkpoints(self):
        if self._ckpt_root is None:
            self._ckpt_root = ensure_checkpoints(
                self.targets, self.split, self.manifest, dest=self.checkpoint_dir,
                offline=self.offline)
        return self._ckpt_root
