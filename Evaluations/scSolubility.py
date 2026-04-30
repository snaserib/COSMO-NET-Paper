import pandas as pd
from easy_COSMOSAC import *
from concurrent.futures import ProcessPoolExecutor, as_completed
import os

# This is the path to the project directory, you should change it to your own path
MAIN_DIR = "Path to main directory"

SPLITTINHGS        = ['FingerprintSplitter', 'MaxMinSplitter', 'ScaffoldSplitter', 'StratifiedCATEGORY']
SPLITTINHGS_LABELS = ['Fingerprint', 'MaxMin', 'Scaffold', 'Stratified']
T = 298.15  # Define T here

df_hfus_tfus = pd.read_csv(f"{MAIN_DIR}/Data/compounds_with_hfus.csv")
df_chem21_solvents = pd.read_csv(f"{MAIN_DIR}/Data/filtered_chem21_solvents.csv")
solvent_inchikeys = df_chem21_solvents['InChIKey'].tolist()
solvent_names     = df_chem21_solvents['Name'].tolist()

print(f"Initial dataset size: {len(df_hfus_tfus)}")
df_hfus_tfus = df_hfus_tfus[~df_hfus_tfus['INCHIKEY'].isin(solvent_inchikeys)].reset_index(drop=True)
df_hfus_tfus = df_hfus_tfus[df_hfus_tfus['tfus'] > 300.0].reset_index(drop=True)
print(f"Dataset size after removing solvents: {len(df_hfus_tfus)}")


def process_model_split(args):
    """Process a single model-split combination"""
    model, split_label, split, df_hfus_tfus, solvent_inchikeys, solvent_names, MAIN_DIR, T = args
    
    print(f"[{model}-{split_label}] Starting...")
    dbpath = f"{MAIN_DIR}/Evaluations/Profiles/CSAC-02/{model}-{split_label}/"
    comppath = f"{MAIN_DIR}/Evaluations/Profiles/CSAC-02/compounds.txt"
    
    output_dir = f"{MAIN_DIR}/Evaluations/Solubility/CSAC-02/"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    output_file = f"{output_dir}{model}-{split_label}_with_Solubility.csv"
    
    buffer = []
    buffer_size = 100
    first_write = True
    
    for i, row in df_hfus_tfus.iterrows():
        for solvent_inchikey, solvent_name in zip(solvent_inchikeys, solvent_names):
            sol = solubility_ACT(T, row['tfus'], row['hfus'] * 1e3, 0.0, 
                                'COSMOSAC-2002', row['INCHIKEY'], solvent_inchikey, 
                                dbpath, comppath, dbname='B3LYP/6-31G(d,p)')
            row[f'sol_{solvent_name}'] = sol
        
        buffer.append(row)
        
        if len(buffer) >= buffer_size or i == len(df_hfus_tfus) - 1:
            pd.DataFrame(buffer).to_csv(output_file, mode='a', header=first_write, index=False)
            buffer = []
            first_write = False
        
        if i % 10 == 0:
            print(f"[{model}-{split_label}] Processed {i+1}/{len(df_hfus_tfus)}")
    
    return f"✓ Completed: {model}-{split_label}"


def main():
    tasks = []
    for model in ["DMPNN", "GCN", "ECFP", "Hybrid"]:
        for split, split_label in zip(SPLITTINHGS, SPLITTINHGS_LABELS):
            tasks.append((model, split_label, split, df_hfus_tfus, 
                         solvent_inchikeys, solvent_names, MAIN_DIR, T))
    
    # Use all available CPU cores, or limit to 16
    num_workers = min(os.cpu_count(), 16)
    print(f"\nStarting parallel processing with {len(tasks)} tasks on {num_workers} workers...\n")
    
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(process_model_split, task) for task in tasks]
        
        completed = 0
        for future in as_completed(futures):
            result = future.result()
            completed += 1
            print(f"{result} ({completed}/{len(tasks)})")
    
    print(f"\n✓ All {len(tasks)} tasks completed!")


if __name__ == '__main__':
    main()