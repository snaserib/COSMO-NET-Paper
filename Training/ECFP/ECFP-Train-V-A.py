#!/usr/bin/env python
"""
ECFP Training Script for Volume and Area Profiles

Usage:
  python ECFP-Train-V-A.py [--splitter {1,2,3,4}] [--data_path PATH]
                           [--n_epochs N] [--batch_size N]
                           [--split_seed INT] [--model_seed INT]
                              [--n_folds INT]

Splitter options:
  1 - FingerprintSplitter
  2 - MaxMinSplitter
  3 - ScaffoldSplitter
  4 - Stratified from CATEGORY column (default)

Seeds:
  --split_seed  controls dataset splitting (default 42)
  --model_seed  controls weight init, dropout, batch shuffle (default 0)
  Keeping --split_seed fixed while varying --model_seed lets you study model
  variance on the exact same train/val/test split.

Cross-validation:
  --n_folds N   K-fold CV on the train+val pool (default 1 = no CV, single run).
                The test set is always held out before folding.
                Each fold k uses seed model_seed + k for reproducibility.
                For splitter 4 (CATEGORY), the predefined Test split is the
                held-out set and Training+Validation form the CV pool.
                For splitters 1-3, a test set is carved out first (10 %),
                then K-fold CV is performed on the remaining data.
"""

import argparse
import os
import random
import datetime
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from sklearn.metrics import r2_score, mean_absolute_error

from deepchem.data import NumpyDataset
from deepchem.splits import FingerprintSplitter, MaxMinSplitter, ScaffoldSplitter
from deepchem.trans import MinMaxTransformer, undo_transforms

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for script execution
import matplotlib.pyplot as plt
import logging

plt.rcParams['font.size'] = 20
plt.rcParams['font.family'] = 'serif'
plt.rcParams["text.usetex"] = True  # Requires a LaTeX installation

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

SPLITTER_NAMES = {
    1: 'FingerprintSplitter',
    2: 'MaxMinSplitter',
    3: 'ScaffoldSplitter',
    4: 'StratifiedCATEGORY',
}


def parse_args():
    parser = argparse.ArgumentParser(
        description='ECFP training for volume and area profiles',
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        '--splitter', type=int, default=4, choices=[1, 2, 3, 4],
        help=(
            'Splitting method:\n'
            '  1 - FingerprintSplitter\n'
            '  2 - MaxMinSplitter\n'
            '  3 - ScaffoldSplitter\n'
            '  4 - Stratified from CATEGORY column (default)'
        ),
    )
    parser.add_argument(
        '--data_path', type=str, default='../../Data/CSAC-2002.csv',
        help='Path to the input CSV file.',
    )
    parser.add_argument('--n_epochs',   type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument(
        '--split_seed', type=int, default=42,
        help='Random seed for dataset splitting (default 42). '
             'Keep fixed across runs to compare models on the same split.',
    )
    parser.add_argument(
        '--model_seed', type=int, default=0,
        help='Random seed for model weight init, dropout, and batch shuffling (default 0). '
             'Vary this while keeping --split_seed fixed to measure model variance.',
    )
    parser.add_argument(
        '--n_folds', type=int, default=1,
        help=(
            'Number of K-fold CV folds on the train+val pool (default 1 = single run, no CV).\n'
            'The test set is always held out before folding.\n'
            'For splitter 4, Training+Validation rows form the CV pool.\n'
            'Each fold k re-seeds the model with model_seed + k.'
        ),
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Reproducibility helpers
# ---------------------------------------------------------------------------

def set_seeds(seed: int) -> None:
    """Set all relevant RNG seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Callback: track train + validation RMS history for plotting
# ---------------------------------------------------------------------------

class TrackHistoryCallback:
    """Container for train/validation RMS history from MLP."""

    def __init__(self, train_scores, val_scores):
        self.train_scores = train_scores
        self.val_scores = val_scores
        self.steps = list(range(1, len(train_scores) + 1))


# ---------------------------------------------------------------------------
# Helper: build result DataFrame from predictions + metadata lookup
# ---------------------------------------------------------------------------

def build_result_df(preds, smiles_arr, category, data, sigma_cols):
    df = pd.DataFrame(preds, columns=sigma_cols)
    df['CanonicalSMILES'] = smiles_arr
    lookup = data.set_index('CanonicalSMILES')
    for col in ['ID', 'FORMULA', 'CAS', 'NAME', 'INCHI', 'INCHIKEY']:
        df[col] = df['CanonicalSMILES'].map(lookup[col].to_dict())
    df['CATEGORY'] = category
    return df


def build_error_df(true, pred, smiles_arr, category, data):
    lookup = data.set_index('CanonicalSMILES')
    rows = []
    for i in range(len(true)):
        smi = smiles_arr[i]
        row = {
            'CATEGORY':  category,
            'MAE_a': np.mean(np.abs(true[i, 0] - pred[i, 0])),
            'MSE_a': np.mean((true[i, 0] - pred[i, 0]) ** 2),
            'AAD_a':  np.mean(abs(true[i, 0] - pred[i, 0])) / true[i, 0] if true[i, 0] != 0 else np.nan,
            'MAE_v': np.mean(np.abs(true[i, 1] - pred[i, 1])),
            'MSE_v': np.mean((true[i, 1] - pred[i, 1]) ** 2),
            'AAD_v':  np.mean(abs(true[i, 1] - pred[i, 1])) / true[i, 1] if true[i, 1] != 0 else np.nan,
        }
        row['CanonicalSMILES'] = smi
        for col in ['ID', 'FORMULA', 'CAS', 'NAME', 'INCHI', 'INCHIKEY']:
            row[col] = lookup.at[smi, col] if smi in lookup.index else None
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Per-fold training + evaluation
# ---------------------------------------------------------------------------

MODEL_HPARAMS = dict(
    hidden_dims=[51, 51],
    dropout=0.1,
    learning_rate=1e-3,
    weight_decay=1e-6,
)

class MLPRegressor(nn.Module):
    """Simple MLP for multi-target regression."""

    def __init__(self, input_dim: int, output_dim: int, hidden_dims, dropout: float):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(prev_dim, h), nn.ReLU(), nn.Dropout(dropout)])
            prev_dim = h
        layers.append(nn.Linear(prev_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def train_fold(fold_idx, train_ds, valid_ds, test_ds, transformer,
               n_epochs, batch_size, model_seed, fold_dir):
    """Train one ECFP+MLP model and return per-split metrics + predictions."""

    fold_model_dir = os.path.join(fold_dir, f'fold_{fold_idx:02d}')
    os.makedirs(os.path.join(fold_model_dir, 'best_model'), exist_ok=True)

    set_seeds(model_seed + fold_idx)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    input_dim = train_ds.X.shape[1]
    output_dim = train_ds.y.shape[1]

    model = MLPRegressor(
        input_dim=input_dim,
        output_dim=output_dim,
        hidden_dims=MODEL_HPARAMS['hidden_dims'],
        dropout=MODEL_HPARAMS['dropout'],
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=MODEL_HPARAMS['learning_rate'],
        weight_decay=MODEL_HPARAMS['weight_decay'],
    )
    criterion = nn.MSELoss()

    x_train = torch.tensor(train_ds.X, dtype=torch.float32, device=device)
    y_train_t = torch.tensor(train_ds.y, dtype=torch.float32, device=device)
    x_valid = torch.tensor(valid_ds.X, dtype=torch.float32, device=device)
    y_valid_t = torch.tensor(valid_ds.y, dtype=torch.float32, device=device)

    train_dataset = torch.utils.data.TensorDataset(x_train, y_train_t)
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, drop_last=False
    )

    best_val_rmse = float('inf')
    train_scores = []
    val_scores = []
    best_path = os.path.join(fold_model_dir, 'best_model', 'mlp_best.pt')

    logging.info(f'  Fold {fold_idx} - start: {datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")}')
    for _ in range(n_epochs):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            tr_pred = model(x_train)
            va_pred = model(x_valid)
            tr_rmse = torch.sqrt(torch.mean((tr_pred - y_train_t) ** 2)).item()
            va_rmse = torch.sqrt(torch.mean((va_pred - y_valid_t) ** 2)).item()
        train_scores.append(tr_rmse)
        val_scores.append(va_rmse)

        if va_rmse < best_val_rmse:
            best_val_rmse = va_rmse
            torch.save(model.state_dict(), best_path)
    logging.info(f'  Fold {fold_idx} - end:   {datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")}')

    model.load_state_dict(torch.load(best_path, map_location=device))
    logging.info(f'  Fold {fold_idx} - restored best model from: {best_path}')

    x_test = torch.tensor(test_ds.X, dtype=torch.float32, device=device)
    with torch.no_grad():
        pred_train_n = model(x_train).cpu().numpy()
        pred_valid_n = model(x_valid).cpu().numpy()
        pred_test_n = model(x_test).cpu().numpy()

    pred_test = undo_transforms(pred_test_n, [transformer])
    pred_valid = undo_transforms(pred_valid_n, [transformer])
    pred_train = undo_transforms(pred_train_n, [transformer])
    y_test = undo_transforms(test_ds.y, [transformer])
    y_valid = undo_transforms(valid_ds.y, [transformer])
    y_train = undo_transforms(train_ds.y, [transformer])

    history_cb = TrackHistoryCallback(train_scores, val_scores)

    metrics = {}
    for tag, y_true, y_pred in [
        ('train', y_train, pred_train),
        ('valid', y_valid, pred_valid),
        ('test', y_test, pred_test),
    ]:
        metrics[f'MAE_{tag}'] = mean_absolute_error(y_true, y_pred)
        metrics[f'RMSE_{tag}'] = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
        metrics[f'R2_{tag}'] = r2_score(y_true.flatten(), y_pred.flatten())

    return dict(
        metrics=metrics,
        history_cb=history_cb,
        pred_train=pred_train, pred_valid=pred_valid, pred_test=pred_test,
        pred_train_n=pred_train_n, pred_valid_n=pred_valid_n, pred_test_n=pred_test_n,
        y_train=y_train, y_valid=y_valid, y_test=y_test,
        y_train_n=train_ds.y, y_valid_n=valid_ds.y, y_test_n=test_ds.y,
        smiles_train=train_ds.ids, smiles_valid=valid_ds.ids, smiles_test=test_ds.ids,
    )


def save_fold_outputs(result, fold_idx, fold_dir, data, sigma_cols):
    """Save per-fold learning curve, parity plots, and CSVs."""
    plots_dir   = os.path.join(fold_dir, f'fold_{fold_idx:02d}', 'Plots')
    results_dir = os.path.join(fold_dir, f'fold_{fold_idx:02d}', 'Results')
    os.makedirs(plots_dir,   exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    cb = result['history_cb']

    # Learning curve
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.semilogy(cb.steps, cb.train_scores, label='Train RMS')
    ax.semilogy(cb.steps, cb.val_scores,   label='Validation RMS')
    ax.set_xlabel('Step'); ax.set_ylabel('RMS score (normalised)')
    ax.set_title(f'Fold {fold_idx} — Train vs Validation RMS')
    ax.grid(True); ax.legend(); plt.tight_layout()
    fig.savefig(os.path.join(plots_dir, 'train_val_rmse.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # Parity @ normalised scale
    for i, label in enumerate(['$\tilde{A}$', '$\tilde{V}$']):
        print("Shape of y_train:", result['y_train'].shape)
        print("Shape of pred_train:", result['pred_train'].shape)
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.scatter(result['y_train_n'][:, i], result['pred_train_n'][:, i], marker='.', c='g', alpha=1.00)
        ax.scatter(result['y_valid_n'][:, i], result['pred_valid_n'][:, i], marker='.', c='b', alpha=0.50)
        ax.scatter(result['y_test_n' ][:, i], result['pred_test_n' ][:, i],  marker='.', c='r', alpha=0.25)
        ax.plot([0, 1], [0, 1], c='k')
        ax.set_ylabel(rf'{label} (ECFP)'); ax.set_xlabel(rf'{label} (QM)')
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        m = result['metrics']
        ax.text(0.99, 0.30, 'MAE (Train) = %.3f' % np.mean(np.abs(result['y_train_n'][:, i] - result['pred_train_n'][:, i])),
                ha='right', va='top', transform=ax.transAxes, fontsize=12, color='g')
        ax.text(0.99, 0.20, 'MAE (Valid) = %.3f' % np.mean(np.abs(result['y_valid_n'][:, i] - result['pred_valid_n'][:, i])),
                ha='right', va='top', transform=ax.transAxes, fontsize=12, color='b')
        ax.text(0.99, 0.10, 'MAE (Test)  = %.3f' % np.mean(np.abs(result['y_test_n'][:, i] - result['pred_test_n'][:, i])),
                ha='right', va='top', transform=ax.transAxes, fontsize=12, color='r')
        plt.tight_layout()
        display_label = label.replace("$\tilde{", "").replace("}$", "")
        fig.savefig(os.path.join(plots_dir, f'Parity_ECFP_Normalized_{display_label}.png'), dpi=600)
        fig.savefig(os.path.join(plots_dir, f'Parity_ECFP_Normalized_{display_label}.pdf'), dpi=600)
        plt.close()

    # Parity @ original scale
    for i, label in enumerate(['$A$', '$V$']):
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.scatter(result['y_train'][:, i], result['pred_train'][:, i], marker='.', c='g', alpha=1.00)
        ax.scatter(result['y_valid'][:, i], result['pred_valid'][:, i], marker='.', c='b', alpha=0.50)
        ax.scatter(result['y_test' ][:, i], result['pred_test' ][:, i],  marker='.', c='r', alpha=0.25)
        ax.plot([0, 800], [0, 800], c='k')
        ax.set_ylabel(rf'{label} (ECFP)'); ax.set_xlabel(rf'{label} (QM)')
        ax.set_xlim(0, 800); ax.set_ylim(0, 800)
        ax.set_xticks([0, 200, 400, 600, 800]); ax.set_yticks([0, 200, 400, 600, 800])
        ax.text(0.99, 0.30, 'MAE (Train) = %.3f' % np.mean(np.abs(result['y_train'][:, i] - result['pred_train'][:, i])),
                ha='right', va='top', transform=ax.transAxes, fontsize=12, color='g')
        ax.text(0.99, 0.20, 'MAE (Valid) = %.3f' % np.mean(np.abs(result['y_valid'][:, i] - result['pred_valid'][:, i])),
                ha='right', va='top', transform=ax.transAxes, fontsize=12, color='b')
        ax.text(0.99, 0.10, 'MAE (Test)  = %.3f' % np.mean(np.abs(result['y_test'][:, i] - result['pred_test'][:, i])),
                ha='right', va='top', transform=ax.transAxes, fontsize=12, color='r')
        plt.tight_layout()
        display_label = label.replace("$", "")
        fig.savefig(os.path.join(plots_dir, f'Parity_ECFP_{display_label}.png'), dpi=600)
        fig.savefig(os.path.join(plots_dir, f'Parity_ECFP_{display_label}.pdf'), dpi=600)
        plt.close()

    # CSVs
    cols_order = ['ID', 'FORMULA', 'CAS', 'NAME', 'CanonicalSMILES', 'INCHI', 'INCHIKEY', 'CATEGORY'] + sigma_cols
    df_train = build_result_df(result['pred_train'], result['smiles_train'], 'Training',   data, sigma_cols)
    df_valid = build_result_df(result['pred_valid'], result['smiles_valid'], 'Validation', data, sigma_cols)
    df_test  = build_result_df(result['pred_test'],  result['smiles_test'],  'Test',       data, sigma_cols)
    pd.concat([df_train, df_valid, df_test], ignore_index=True)[cols_order].to_csv(
        os.path.join(results_dir, 'AV-ECFP.csv'), index=False)

    err_train = build_error_df(result['y_train'], result['pred_train'], result['smiles_train'], 'Training',   data)
    err_valid = build_error_df(result['y_valid'], result['pred_valid'], result['smiles_valid'], 'Validation', data)
    err_test  = build_error_df(result['y_test'],  result['pred_test'],  result['smiles_test'],  'Test',       data)
    pd.concat([err_train, err_valid, err_test], ignore_index=True).to_csv(
        os.path.join(results_dir, 'AV-error-ECFP.csv'), index=False)



def featurize_morgan(smiles_list, radius=2, n_bits=2048):
    """Build Morgan fingerprints (ECFP) from SMILES."""
    X = np.zeros((len(smiles_list), n_bits), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits, useChirality=True)
        DataStructs.ConvertToNumpyArray(fp, X[i])
    return X
# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    # -----------------------------------------------------------------------
    # Directory setup
    # -----------------------------------------------------------------------
    current_date = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    cv_tag = f'CV{args.n_folds}' if args.n_folds > 1 else 'single'
    model_dir = f"VA_saved_model/{current_date}_{SPLITTER_NAMES[args.splitter]}_{cv_tag}"
    os.makedirs(os.path.join(model_dir, 'Logs'),    exist_ok=True)
    os.makedirs(os.path.join(model_dir, 'Results'), exist_ok=True)
    os.makedirs(os.path.join(model_dir, 'Plots'),   exist_ok=True)

    # -----------------------------------------------------------------------
    # Logging setup
    # -----------------------------------------------------------------------
    logging.basicConfig(
        filename=os.path.join(model_dir, 'Logs', 'training_log.txt'),
        filemode='w',
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
    )
    sep = '=' * 100
    logging.info(sep)
    logging.info('Starting the script...')
    logging.info(sep)
    logging.info(f'Splitter:    {SPLITTER_NAMES[args.splitter]}')
    logging.info(f'n_folds:     {args.n_folds}')
    logging.info(f'split_seed:  {args.split_seed}')
    logging.info(f'model_seed:  {args.model_seed}')
    logging.info(f'Date/time:   {current_date}')
    logging.info(f'Model dir:   {model_dir}')
    logging.info(sep)

    # -----------------------------------------------------------------------
    # Load & featurize data
    # -----------------------------------------------------------------------
    logging.info('Loading data...')
    data = pd.read_csv(args.data_path)
    logging.info(data.describe())

    smiles_arr     = np.array(data['CanonicalSMILES'].tolist())
    sigma_profiles = data.iloc[:, 8:10].values
    sigma_cols     = data.columns[8:10].tolist()
    X = featurize_morgan(smiles_arr.tolist())
    print(f'Successfully featurized {len(X)} molecules.')

    # -----------------------------------------------------------------------
    # Hold-out test set (always fixed, independent of CV)
    # -----------------------------------------------------------------------
    logging.info(f'Splitting with: {SPLITTER_NAMES[args.splitter]}')
    set_seeds(args.split_seed)

    if args.splitter == 4:
        test_idx    = data[data['CATEGORY'] == 'Test'].index.values
        trainval_idx = np.concatenate([
            data[data['CATEGORY'] == 'Training'].index.values,
            data[data['CATEGORY'] == 'Validation'].index.values,
        ])
    else:
        full_dataset = NumpyDataset(X=X, y=sigma_profiles, ids=smiles_arr)
        splitter_map = {
            1: FingerprintSplitter(),
            2: MaxMinSplitter(),
            3: ScaffoldSplitter(),
        }
        trainval_ds, _, test_ds_tmp = splitter_map[args.splitter].train_valid_test_split(
            full_dataset, frac_train=0.8, frac_valid=0.0, frac_test=0.2,
        )
        # Reconstruct index arrays from ids
        smiles_to_idx = {s: i for i, s in enumerate(smiles_arr)}
        trainval_idx = np.array([smiles_to_idx[s] for s in trainval_ds.ids])
        test_idx     = np.array([smiles_to_idx[s] for s in test_ds_tmp.ids])

    test_dataset = NumpyDataset(X=X[test_idx], y=sigma_profiles[test_idx], ids=smiles_arr[test_idx])

    logging.info(f'Train+Val pool: {len(trainval_idx)}  |  Test (held-out): {len(test_idx)}')

    # -----------------------------------------------------------------------
    # Log model hyper-parameters
    # -----------------------------------------------------------------------
    logging.info(sep)
    logging.info('Model parameters:')
    for k, v in MODEL_HPARAMS.items():
        logging.info(f'  {k}: {v}')
    logging.info(f'  n_epochs:  {args.n_epochs}')
    logging.info(f'  batch_size: {args.batch_size}')
    logging.info(sep)

    # -----------------------------------------------------------------------
    # Cross-validation / single run
    # -----------------------------------------------------------------------
    n_folds  = args.n_folds
    fold_dir = os.path.join(model_dir, 'Folds')

    if n_folds == 1:
        # Single run: use the original train / val split
        if args.splitter == 4:
            tr_idx = data[data['CATEGORY'] == 'Training'].index.values
            va_idx = data[data['CATEGORY'] == 'Validation'].index.values
        else:
            # 80/20 split of the trainval pool
            rng = np.random.RandomState(args.split_seed)
            perm = rng.permutation(len(trainval_idx))
            cut  = int(0.8 * len(trainval_idx))
            tr_idx = trainval_idx[perm[:cut]]
            va_idx = trainval_idx[perm[cut:]]

        train_ds = NumpyDataset(X=X[tr_idx], y=sigma_profiles[tr_idx], ids=smiles_arr[tr_idx])
        valid_ds = NumpyDataset(X=X[va_idx], y=sigma_profiles[va_idx], ids=smiles_arr[va_idx])

        transformer = MinMaxTransformer(transform_y=True, dataset=train_ds)
        train_ds    = transformer.transform(train_ds)
        valid_ds    = transformer.transform(valid_ds)
        test_ds     = transformer.transform(test_dataset)

        print(f'Train: {len(train_ds)}  |  Valid: {len(valid_ds)}  |  Test: {len(test_ds)}')
        logging.info(f'Train: {len(train_ds)}  |  Valid: {len(valid_ds)}  |  Test: {len(test_ds)}')

        result = train_fold(0, train_ds, valid_ds, test_ds, transformer,
                            args.n_epochs, args.batch_size, args.model_seed, fold_dir)
        save_fold_outputs(result, 0, fold_dir, data, sigma_cols)

        m = result['metrics']
        for tag in ('train', 'valid', 'test'):
            line = (f'{tag.capitalize():12s} — '
                    f'MAE: {m[f"MAE_{tag}"]:.4f}  '
                    f'RMSE: {m[f"RMSE_{tag}"]:.4f}  '
                    f'R2: {m[f"R2_{tag}"]:.4f}')
            print(line); logging.info(line)

    else:
        # K-fold CV on the trainval pool; test set is evaluated by every fold model
        from sklearn.model_selection import KFold

        kf = KFold(n_splits=n_folds, shuffle=True, random_state=args.split_seed)
        all_metrics = []

        for fold_idx, (tr_pos, va_pos) in enumerate(kf.split(trainval_idx)):
            tr_idx = trainval_idx[tr_pos]
            va_idx = trainval_idx[va_pos]

            train_ds = NumpyDataset(X=X[tr_idx], y=sigma_profiles[tr_idx], ids=smiles_arr[tr_idx])
            valid_ds = NumpyDataset(X=X[va_idx], y=sigma_profiles[va_idx], ids=smiles_arr[va_idx])

            # Fit transformer on each fold's training data independently
            transformer = MinMaxTransformer(transform_y=True, dataset=train_ds)
            train_ds    = transformer.transform(train_ds)
            valid_ds    = transformer.transform(valid_ds)
            test_ds     = transformer.transform(test_dataset)

            print(f'\n--- Fold {fold_idx + 1}/{n_folds} ---')
            print(f'  Train: {len(train_ds)}  |  Valid: {len(valid_ds)}  |  Test: {len(test_ds)}')
            logging.info(sep)
            logging.info(f'Fold {fold_idx + 1}/{n_folds}  —  '
                         f'Train: {len(train_ds)}  Valid: {len(valid_ds)}  Test: {len(test_ds)}')

            result = train_fold(fold_idx, train_ds, valid_ds, test_ds, transformer,
                                args.n_epochs, args.batch_size, args.model_seed, fold_dir)
            save_fold_outputs(result, fold_idx, fold_dir, data, sigma_cols)

            m = result['metrics']
            all_metrics.append(m)
            for tag in ('train', 'valid', 'test'):
                line = (f'  Fold {fold_idx:2d} {tag.capitalize():12s} — '
                        f'MAE: {m[f"MAE_{tag}"]:.4f}  '
                        f'RMSE: {m[f"RMSE_{tag}"]:.4f}  '
                        f'R2: {m[f"R2_{tag}"]:.4f}')
                print(line); logging.info(line)

        # -----------------------------------------------------------------------
        # CV summary: mean ± std across folds
        # -----------------------------------------------------------------------
        logging.info(sep)
        logging.info('Cross-validation summary (mean ± std):')
        print(f'\n{"=" * 70}')
        print(f'Cross-validation summary ({n_folds} folds) — mean ± std')
        print(f'{"=" * 70}')

        summary_rows = []
        for tag in ('train', 'valid', 'test'):
            for metric_name in ('MAE', 'RMSE', 'R2'):
                key    = f'{metric_name}_{tag}'
                vals   = np.array([m[key] for m in all_metrics])
                line   = f'{tag.capitalize():12s} {metric_name}: {vals.mean():.4f} ± {vals.std():.4f}'
                print(line); logging.info(line)
                summary_rows.append({'split': tag, 'metric': metric_name,
                                     'mean': vals.mean(), 'std': vals.std()})

        pd.DataFrame(summary_rows).to_csv(
            os.path.join(model_dir, 'Results', 'CV_summary.csv'), index=False)
        logging.info(sep)

    print(f'\nDone! Results saved to: {model_dir}')
    logging.info('Script finished successfully.')


if __name__ == '__main__':
    main()








