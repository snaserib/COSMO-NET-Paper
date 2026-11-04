"""Compare predict_sigma.py with the stored training results, one split method at a time.

Run from a full clone (it reads Training/*/Results and Data/):

    python installation/test_sigma/compare_with_training.py

For each split method (Stratified, Fingerprint, MaxMin, Scaffold):

1. The example molecules' COSMO-NET profiles are copied out of that split's training
   results: DMPNN Sigma/NHB/OH/OT (Results/pSigma-DMPNN.csv) and GCN area/volume
   (Results/AV-GCN.csv). These files are the fold averages written by
   write_fold_average() in Evaluations/nbParity.ipynb, which skips failed folds; the
   script checks that each one equals the mean of the folds listed in
   cosmonet_models.json. Written to test_sigma/<split>/training_results/.
2. predict_sigma.py --split <split> predicts the same molecules with that split's
   checkpoints into test_sigma/<split>/predict_sigma/.
3. Every .sigma file is read back and plotted, one figure pair per split
   (test_sigma/plots/). The numbers go to test_sigma/comparison.csv.

The QM (COSMO) reference is written once to test_sigma/QM_reference/.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
INSTALL = HERE.parent
REPO = INSTALL.parent
sys.path.insert(0, str(INSTALL))
from download_checkpoints import SPLITS
from predict_sigma import (PROFILE_TARGETS, SIGMA_VALUES, prepare_molecules, read_sigma_file,
                           write_outputs)

EXAMPLES = INSTALL / "example_molecules.csv"
QM_DATA = {"2002": "Data/CSAC-2002.csv", "2010": "Data/CSAC-2010.csv"}
PROFILES = ["Sigma", "NHB", "OH", "OT"]
QUANTITIES = PROFILES + ["area", "volume"]
PROFILE_TITLES = {
    "Sigma": r"$p(\sigma)$  (COSMO-SAC 2002)",
    "NHB": r"$p_{NHB}(\sigma)$  (COSMO-SAC 2010)",
    "OH": r"$p_{OH}(\sigma)$  (COSMO-SAC 2010)",
    "OT": r"$p_{OT}(\sigma)$  (COSMO-SAC 2010)",
}

# Reference palette: categorical slot 1 for the training results, a neutral grey for the
# QM reference, primary ink (open rings) for the re-prediction, so it differs by shape too.
TRAIN_COLOR, QM_FILL, QM_MARK, NEW_INK = "#2a78d6", "#d9d8d4", "#898781", "#0b0b0b"
TEXT_PRIMARY, TEXT_SECONDARY, GRID, BASELINE = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
SURFACE = "#fcfcfb"


# --------------------------------------------------------------------------- step 1
def run_dir(split, target):
    family = "GCN" if target == "VA" else "DMPNN"
    return REPO / f"Training/{family}/{target}_saved_model/{split}_CV5"


def results_name(target):
    return "AV-GCN.csv" if target == "VA" else "pSigma-DMPNN.csv"


def value_columns(df):
    return df.columns[df.columns.get_loc("CATEGORY") + 1:]


def rows_for(path, keys):
    df = pd.read_csv(path).drop_duplicates("INCHIKEY").set_index("INCHIKEY")
    missing = [k for k in keys if k not in df.index]
    if missing:
        sys.exit(f"{path} has no rows for {missing}")
    return df.loc[keys]


def training_results(split, keys, manifest):
    """Fold-averaged Results/ values for every target, after checking how they were averaged."""
    values, category, checks = {}, None, []
    for target in ["Sigma", "NHB", "OH", "OT", "VA"]:
        run = run_dir(split, target)
        res = rows_for(run / "Results" / results_name(target), keys)
        values[target] = res[value_columns(res)].to_numpy(float)
        category = res["CATEGORY"].tolist() if target == "Sigma" else category

        spec = manifest["splits"][split]["targets"][target]
        per_fold = {k: rows_for(run / f"Folds/fold_{k:02d}/Results" / results_name(target), keys)
                    for k in range(manifest["n_folds"])}
        per_fold = {k: df[value_columns(df)].to_numpy(float) for k, df in per_fold.items()}
        used = [f["fold"] for f in spec["folds"]]
        diff_used = np.abs(np.mean([per_fold[k] for k in used], axis=0) - values[target]).max()
        diff_all = np.abs(np.mean(list(per_fold.values()), axis=0) - values[target]).max()
        checks.append((target, used, diff_used, diff_all))
    return values, category, checks


def write_sources(records, out_dir, area, volume, profiles_by_target, source):
    for version, targets in PROFILE_TARGETS.items():
        write_outputs(out_dir / f"CSAC-{version[2:]}", records, area, volume,
                      {t: profiles_by_target[t] for t in targets}, [source] * len(records),
                      copies={})


def write_qm(records, manifest):
    keys = [r["INCHIKEY"] for r in records]
    qm_profiles, area, volume = {}, None, None
    for version, path in QM_DATA.items():
        qm = pd.read_csv(REPO / path).drop_duplicates("INCHIKEY").set_index("INCHIKEY", drop=False).loc[keys]
        for t in PROFILE_TARGETS[version]:
            c0, c1 = manifest["splits"][manifest["default_split"]]["targets"][t]["columns"]
            qm_profiles[t] = qm.iloc[:, c0:c1].to_numpy(float)
        area, volume = qm["area [A^2]"].to_numpy(float), qm["volume [A^3]"].to_numpy(float)
    write_sources(records, HERE / "QM_reference", area, volume, qm_profiles,
                  "QM (COSMO, B3LYP/6-31G(d,p))")


# --------------------------------------------------------------------------- step 3
def load_source(folder, records):
    """Read the .sigma files of one source back: {quantity: array}."""
    out = {q: [] for q in QUANTITIES}
    for r in records:
        for version, targets in PROFILE_TARGETS.items():
            area, volume, profiles = read_sigma_file(
                folder / f"CSAC-{version[2:]}" / f"{r['INCHIKEY']}.sigma", targets)
            for t in targets:
                out[t].append(profiles[t])
        out["area"].append(area)  # identical in the CSAC-02 and CSAC-10 files
        out["volume"].append(volume)
    return {q: np.array(v) for q, v in out.items()}


def style_axes(ax):
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8)


def series_labels(label, manifest, split):
    excluded = sorted({k for t in manifest["splits"][split]["targets"].values()
                       for k in t["excluded_folds"]})
    note = f"; OH skips fold {', '.join(excluded)}" if excluded else ""
    return (f"Training results (Results/, mean of the folds{note})",
            f"predict_sigma.py --split {label}")


def plot_profiles(records, qm, train, new, category, label, labels, path):
    sigma = np.array(SIGMA_VALUES)
    n = len(records)
    column_max = {q: max(d[q].max() for d in (qm, train, new)) for q in PROFILES}
    fig = plt.figure(figsize=(16, 2.45 * n + 1.3), layout="constrained", facecolor=SURFACE)
    fig.suptitle(f"{label} split: sigma profiles", x=0.005, ha="left", fontsize=15,
                 color=TEXT_PRIMARY)
    rows = np.atleast_1d(fig.subfigures(n, 1))
    for i, (sub, r) in enumerate(zip(rows, records)):
        where = "test set" if category[i] == "Test" else "train/val"
        sub.set_facecolor(SURFACE)
        sub.suptitle(f"{r['NAME']}   {r['CanonicalSMILES']}   ({where} in this split)",
                     x=0.005, ha="left", fontsize=10.5, color=TEXT_PRIMARY)
        axes = sub.subplots(1, len(PROFILES))
        for ax, q in zip(axes, PROFILES):
            ax.fill_between(sigma, qm[q][i], color=QM_FILL, lw=0, label="QM (COSMO)")
            ax.plot(sigma, train[q][i], color=TRAIN_COLOR, lw=2, label=labels[0])
            ax.plot(sigma, new[q][i], ls="none", marker="o", ms=3.6, mfc="none", mec=NEW_INK,
                    mew=0.9, label=labels[1])
            top = max(max(d[q][i].max() for d in (qm, train, new)), 0.1 * column_max[q])
            ax.set_xlim(sigma[0], sigma[-1])
            ax.set_ylim(0, 1.08 * top)
            ax.set_facecolor(SURFACE)
            style_axes(ax)
            if i == 0:
                ax.set_title(PROFILE_TITLES[q], fontsize=11)
            if i == n - 1:
                ax.set_xlabel(r"$\sigma$  [e/Å$^2$]", fontsize=9, color=TEXT_SECONDARY)
        axes[0].set_ylabel(r"$p(\sigma)$", fontsize=9, color=TEXT_SECONDARY)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="outside upper center", ncol=3, frameon=False,
               fontsize=10)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_area_volume(records, qm, train, new, label, labels, path):
    names = [r["NAME"] for r in records]
    x = np.arange(len(names))
    fig, axes = plt.subplots(2, 2, figsize=(15, 8.8), layout="constrained", facecolor=SURFACE)
    fig.suptitle(f"{label} split: surface area and cavity volume", x=0.005, ha="left",
                 fontsize=15, color=TEXT_PRIMARY)
    styles = {
        "QM": dict(marker="D", ms=6, color=QM_MARK, ls="none", label="QM (COSMO)"),
        "train": dict(marker="o", ms=7, color=TRAIN_COLOR, ls="none", label=labels[0]),
        "new": dict(marker="o", ms=10, mfc="none", mec=NEW_INK, mew=1.4, ls="none",
                    label=labels[1]),
    }
    for col, (q, unit) in enumerate([("area", "Å$^2$"), ("volume", "Å$^3$")]):
        title = "Surface area $A$" if q == "area" else "Cavity volume $V$"
        top, bottom = axes[0, col], axes[1, col]
        top.plot(x - 0.15, qm[q], **styles["QM"])
        top.plot(x + 0.15, train[q], **styles["train"])
        top.plot(x + 0.15, new[q], **styles["new"])
        bottom.plot(x, train[q] - qm[q], **styles["train"])
        bottom.plot(x, new[q] - qm[q], **styles["new"])
        bottom.axhline(0, color=BASELINE, lw=1)
        top.set_title(f"{title}  [{unit}]", fontsize=11)
        bottom.set_title(f"{title}: difference from QM  [{unit}]", fontsize=11)
        for ax in (top, bottom):
            ax.set_xticks(x, names, rotation=25, ha="right", fontsize=9)
            ax.set_facecolor(SURFACE)
            style_axes(ax)
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="outside lower center", ncol=3, frameon=False,
               fontsize=10)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def rel_diff(a, b):
    return np.abs(a - b).max() / np.abs(b).max()


def main():
    manifest = json.loads((INSTALL / "cosmonet_models.json").read_text(encoding="utf-8"))
    table = pd.read_csv(EXAMPLES)
    records, skipped = prepare_molecules(list(zip(table["name"], table["smiles"])))
    if skipped:
        sys.exit(f"Example molecules could not be prepared: {skipped}")
    keys = [r["INCHIKEY"] for r in records]

    write_qm(records, manifest)
    qm = load_source(HERE / "QM_reference", records)
    (HERE / "plots").mkdir(exist_ok=True)

    table_rows, summary_rows = [], []
    for label, split in SPLITS.items():
        print(f"\n=== {label} split ({split}) ===")
        out = HERE / split

        print("1. Copying the training results ...")
        values, category, checks = training_results(split, keys, manifest)
        for target, used, diff_used, diff_all in checks:
            extra = "" if len(used) == manifest["n_folds"] else \
                f"   (with all 5 folds it would differ by {diff_all:.2g})"
            print(f"   {target:<5} Results/ = mean of folds {used}: max |diff| {diff_used:.1e}{extra}")
        write_sources(records, out / "training_results", values["VA"][:, 0], values["VA"][:, 1],
                      values, f"training results, {split} (Results/, fold mean)")

        print(f"2. predict_sigma.py --split {label} ...")
        (out / "predict_sigma" / "predict_sigma.log").unlink(missing_ok=True)  # log of this run only
        subprocess.run([sys.executable, str(INSTALL / "predict_sigma.py"), "--input", str(EXAMPLES),
                        "--split", label, "--output", str(out / "predict_sigma")],
                       check=True, stdout=subprocess.DEVNULL)

        print("3. Reading the .sigma files back and plotting ...")
        train = load_source(out / "training_results", records)
        new = load_source(out / "predict_sigma", records)
        labels = series_labels(label, manifest, split)
        plot_profiles(records, qm, train, new, category, label, labels,
                      HERE / "plots" / f"{label}_sigma_profiles.png")
        plot_area_volume(records, qm, train, new, label, labels,
                         HERE / "plots" / f"{label}_area_volume.png")

        row = {"split": label}
        for q in QUANTITIES:
            row[f"{q}: max diff, re-predicted vs training results"] = rel_diff(new[q], train[q])
        for q in QUANTITIES:
            row[f"{q}: MAE vs QM, training results"] = np.abs(train[q] - qm[q]).mean()
            row[f"{q}: MAE vs QM, re-predicted"] = np.abs(new[q] - qm[q]).mean()
        summary_rows.append(row)
        for i, r in enumerate(records):
            for name, d in (("training results", train), ("re-predicted", new)):
                entry = {"split": label, "molecule": r["NAME"], "set in this split": category[i],
                         "source": name}
                for q in PROFILES:
                    entry[f"MAE {q} vs QM"] = np.abs(d[q][i] - qm[q][i]).mean()
                for q in ("area", "volume"):
                    entry[q] = d[q][i]
                    entry[f"{q} - QM"] = d[q][i] - qm[q][i]
                table_rows.append(entry)

    pd.DataFrame(table_rows).to_csv(HERE / "comparison.csv", index=False)
    summary = pd.DataFrame(summary_rows).set_index("split")
    pd.DataFrame(summary_rows).to_csv(HERE / "comparison_summary.csv", index=False)

    print("\nRe-predicted vs training results: max |difference| / max value")
    diff_cols = [c for c in summary.columns if "max diff" in c]
    print(summary[diff_cols].rename(columns=lambda c: c.split(":")[0])
          .to_string(float_format=lambda v: f"{v:.2%}"))
    print("\nMean absolute error vs QM over the example molecules (training results -> re-predicted)")
    for label in summary.index:
        cells = [f"{q} {summary.loc[label, f'{q}: MAE vs QM, training results']:.3g} -> "
                 f"{summary.loc[label, f'{q}: MAE vs QM, re-predicted']:.3g}" for q in QUANTITIES]
        print(f"  {label:<11} " + " | ".join(cells))
    print(f"\nPlots: {HERE / 'plots'}\nTables: {HERE / 'comparison.csv'}, "
          f"{HERE / 'comparison_summary.csv'}")


if __name__ == "__main__":
    main()
