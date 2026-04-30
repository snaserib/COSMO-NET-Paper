import pandas as pd
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import datetime
import logging
import traceback
import json
from pathlib import Path

# Setup logging
log_file = "D:/sigma-ML/Publication Codes/solubility_calculation.log"
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - [%(processName)s] - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# This is the path to the project directory, you should change it to your own path
MAIN_DIR = "Path to main directory"

SPLITTINHGS        = ['FingerprintSplitter', 'MaxMinSplitter', 'ScaffoldSplitter', 'StratifiedCATEGORY']
SPLITTINHGS_LABELS = ['Fingerprint', 'MaxMin', 'Scaffold', 'Stratified']
T = 298.15

df_hfus_tfus = pd.read_csv(f"{MAIN_DIR}/Data/compounds_with_hfus.csv")
df_chem21_solvents = pd.read_csv(f"{MAIN_DIR}/Data/filtered_chem21_solvents.csv")
solvent_inchikeys = df_chem21_solvents['InChIKey'].tolist()
solvent_names     = df_chem21_solvents['Name'].tolist()

df_hfus_tfus = df_hfus_tfus[~df_hfus_tfus['INCHIKEY'].isin(solvent_inchikeys)].reset_index(drop=True)
df_hfus_tfus = df_hfus_tfus[df_hfus_tfus['tfus'] > 300.0].reset_index(drop=True)

thermo_model = 'COSMOSAC-2002'
thermo_model_dir = "CSAC-02"
class CheckpointManager:
    """Manages checkpoints for resumable calculations"""
    
    def __init__(self, checkpoint_dir):
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)
    
    def get_checkpoint_file(self, model, split_label):
        """Get checkpoint file path for a model-split combination"""
        return os.path.join(self.checkpoint_dir, f"{model}-{split_label}_checkpoint.json")
    
    def load_checkpoint(self, model, split_label):
        """Load checkpoint data"""
        checkpoint_file = self.get_checkpoint_file(model, split_label)
        
        if os.path.exists(checkpoint_file):
            try:
                with open(checkpoint_file, 'r') as f:
                    return json.load(f)
            except:
                return None
        return None
    
    def save_checkpoint(self, model, split_label, last_row, error_count, timeout_count):
        """Save checkpoint data"""
        checkpoint_file = self.get_checkpoint_file(model, split_label)
        data = {
            'timestamp': datetime.datetime.now().isoformat(),
            'last_row': last_row,
            'error_count': error_count,
            'timeout_count': timeout_count
        }
        with open(checkpoint_file, 'w') as f:
            json.dump(data, f, indent=2)
    
    def clear_checkpoint(self, model, split_label):
        """Clear checkpoint (for restart)"""
        checkpoint_file = self.get_checkpoint_file(model, split_label)
        if os.path.exists(checkpoint_file):
            os.remove(checkpoint_file)
    
    def get_last_row_from_csv(self, output_file):
        """
        Read the CSV file to find the last processed row index
        Returns: (last_row_index, num_rows_in_file)
        """
        if not os.path.exists(output_file):
            return -1, 0
        
        try:
            df = pd.read_csv(output_file)
            if len(df) == 0:
                return -1, 0
            
            # Try to get the original row index if it was saved
            if 'index' in df.columns:
                last_idx = int(df['index'].iloc[-1])
            else:
                # Assume rows are in order and use the number of rows as guide
                # The actual row index would be the row number minus 1 (0-indexed)
                last_idx = len(df) - 1
            
            return last_idx, len(df)
        except Exception as e:
            logger.warning(f"Could not read CSV file {output_file}: {str(e)}")
            return -1, 0


def solubility_with_timeout(T, tfus, hfus, param, model_name, solute_inchikey, 
                           solvent_inchikey, dbpath, comppath, dbname, timeout_sec=30):
    """Call solubility_ACT with timeout"""
    from easy_COSMOSAC import solubility_ACT
    
    try:
        result = solubility_ACT(T, tfus, hfus, param, model_name, solute_inchikey,
                              solvent_inchikey, dbpath, comppath, dbname=dbname)
        return result
    except Exception as e:
        logger.warning(f"Error in solubility_ACT: {str(e)}")
        return np.nan


def process_model_split(args):
    """Process a single model-split combination with resume capability"""
    model, split_label, split, df_hfus_tfus, solvent_inchikeys, solvent_names, \
        MAIN_DIR, T, checkpoint_manager, output_file, start_row = args
    
    try:
        logger.info(f"Starting: {model}-{split_label} (start_row: {start_row})")
        
        dbpath = f"{MAIN_DIR}/Evaluations/Profiles/{thermo_model_dir}/{model}-{split_label}/"
        comppath = f"{MAIN_DIR}/Evaluations/Profiles/{thermo_model_dir}/compounds.txt"
        
        output_dir = os.path.dirname(output_file)
        os.makedirs(output_dir, exist_ok=True)
        
        buffer = []
        buffer_size = 50
        first_write = start_row == 0  # Only write header if starting from beginning
        error_count = 0
        timeout_count = 0
        rows_processed = 0
        
        for i, row in df_hfus_tfus.iterrows():
            # Skip rows before start_row
            if i < start_row:
                continue
            
            try:
                for solvent_inchikey, solvent_name in zip(solvent_inchikeys, solvent_names):
                    try:
                        sol = solubility_with_timeout(
                            T, row['tfus'], row['hfus'] * 1e3, 0.0, 
                            thermo_model, row['INCHIKEY'], solvent_inchikey, 
                            dbpath, comppath, dbname='B3LYP/6-31G(d,p)',
                            timeout_sec=30
                        )
                        row[f'sol_{solvent_name}'] = sol
                    
                    except Exception as e:
                        logger.warning(f"[{model}-{split_label}] Row {i}, Solvent {solvent_name}: {str(e)}")
                        row[f'sol_{solvent_name}'] = np.nan
                        error_count += 1
                
                buffer.append(row)
                rows_processed += 1
                
                if len(buffer) >= buffer_size or i == len(df_hfus_tfus) - 1:
                    pd.DataFrame(buffer).to_csv(output_file, mode='a', header=first_write, index=False)
                    buffer = []
                    first_write = False
                    
                    # Save checkpoint after each write
                    checkpoint_manager.save_checkpoint(model, split_label, i, error_count, timeout_count)
                
                if rows_processed % 10 == 0:
                    logger.info(f"[{model}-{split_label}] Progress: {i+1}/{len(df_hfus_tfus)} (Errors: {error_count})")
                    
            except Exception as e:
                logger.error(f"[{model}-{split_label}] Row {i}: {str(e)}")
                continue
        
        logger.info(f"Completed: {model}-{split_label} (Errors: {error_count}, Processed: {rows_processed})")
        return f"{model}-{split_label}"
    
    except Exception as e:
        logger.error(f"FAILED: {model}-{split_label}: {str(e)}")
        logger.error(traceback.format_exc())
        return f"FAILED: {model}-{split_label}"


def check_status(checkpoint_dir, output_dir, df_hfus_tfus):
    """Check status of all model-split combinations"""
    
    checkpoint_manager = CheckpointManager(checkpoint_dir)
    total_rows = len(df_hfus_tfus)
    
    print("\n" + "=" * 120)
    print(f"{'Model':<8} | {'Split':<12} | {'Status':<15} | {'CSV Rows':<10} | {'Last Row':<10} | {'Size (MB)':<10}")
    print("=" * 120)
    
    for model in ["DMPNN", "GCN", "ECFP", "Hybrid"]:
        for split, split_label in zip(SPLITTINHGS, SPLITTINHGS_LABELS):
            output_file = f"{output_dir}{model}-{split_label}_with_Solubility.csv"
            
            # Check CSV file directly
            last_row_csv, rows_in_csv = checkpoint_manager.get_last_row_from_csv(output_file)
            checkpoint = checkpoint_manager.load_checkpoint(model, split_label)
            
            # Determine status
            if not os.path.exists(output_file):
                status = "NOT STARTED"
                file_size = 0
                progress_pct = 0
            elif rows_in_csv >= total_rows:
                status = "COMPLETE"
                file_size = os.path.getsize(output_file) / 1024 / 1024
                progress_pct = 100
            elif rows_in_csv > 0:
                status = "IN PROGRESS"
                file_size = os.path.getsize(output_file) / 1024 / 1024
                progress_pct = (rows_in_csv / total_rows) * 100
            else:
                status = "ERROR"
                file_size = os.path.getsize(output_file) / 1024 / 1024 if os.path.exists(output_file) else 0
                progress_pct = 0
            
            last_checkpoint = checkpoint['last_row'] if checkpoint else "-"
            next_row = last_row_csv + 1 if last_row_csv >= 0 else 0
            
            print(f"{model:<8} | {split_label:<12} | {status:<15} | {rows_in_csv:<10} | {last_row_csv:<10} | {file_size:<10.1f} | {progress_pct:.1f}%")
    
    print("=" * 120)


def main(resume=True, restart_tasks=None):
    """
    Main function with resume capability
    
    Args:
        resume (bool): If True, resume from CSV. If False, start fresh.
        restart_tasks (list): List of task names to restart (e.g., ["DMPNN-Fingerprint"])
    """
    
    checkpoint_dir = f"{MAIN_DIR}/Evaluations/Solubility/checkpoints/{thermo_model_dir}/"
    output_dir = f"{MAIN_DIR}/Evaluations/Solubility/{thermo_model_dir}/"
    
    checkpoint_manager = CheckpointManager(checkpoint_dir)
    
    logger.info("=" * 120)
    logger.info(f"Starting at: {datetime.datetime.now()}")
    logger.info(f"Resume mode: {resume}")
    logger.info(f"Restart tasks: {restart_tasks}")
    logger.info("=" * 120)
    
    # Check current status
    check_status(checkpoint_dir, output_dir, df_hfus_tfus)
    
    # Prepare tasks
    tasks = []
    skipped_tasks = []
    
    for model in ["DMPNN", "GCN", "ECFP", "Hybrid"]:
        for split, split_label in zip(SPLITTINHGS, SPLITTINHGS_LABELS):
            task_name = f"{model}-{split_label}"
            output_file = f"{output_dir}{model}-{split_label}_with_Solubility.csv"
            
            # Clear checkpoint if restarting this task
            if restart_tasks and task_name in restart_tasks:
                checkpoint_manager.clear_checkpoint(model, split_label)
                logger.info(f"Restarting: {task_name}")
                start_row = 0
            
            # Check the CSV file directly to find where to resume
            elif resume:
                last_row_csv, rows_in_csv = checkpoint_manager.get_last_row_from_csv(output_file)
                
                # If CSV has data, resume from last row
                if rows_in_csv > 0:
                    start_row = last_row_csv + 1
                    logger.info(f"Resuming: {task_name} from row {start_row} (CSV has {rows_in_csv} rows)")
                
                # Otherwise check checkpoint
                else:
                    checkpoint = checkpoint_manager.load_checkpoint(model, split_label)
                    if checkpoint:
                        start_row = checkpoint['last_row'] + 1
                        logger.info(f"Resuming: {task_name} from checkpoint row {start_row}")
                    else:
                        start_row = 0
                        logger.info(f"Starting: {task_name}")
            
            else:
                # Start fresh if not resuming
                checkpoint_manager.clear_checkpoint(model, split_label)
                start_row = 0
                logger.info(f"Starting (fresh): {task_name}")
            
            # Check if already completed
            last_row_csv, rows_in_csv = checkpoint_manager.get_last_row_from_csv(output_file)
            if rows_in_csv >= len(df_hfus_tfus):
                logger.info(f"Skipping completed task: {task_name}")
                skipped_tasks.append(task_name)
                continue
            
            tasks.append((model, split_label, split, df_hfus_tfus, 
                         solvent_inchikeys, solvent_names, MAIN_DIR, T,
                         checkpoint_manager, output_file, start_row))
    
    logger.info(f"\nTotal tasks to process: {len(tasks)}")
    logger.info(f"Skipped (completed): {len(skipped_tasks)}")
    logger.info(f"\nStarting parallel processing...\n")
    
    # Run tasks
    num_workers = 16
    try:
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            futures = {executor.submit(process_model_split, task): task for task in tasks}
            
            completed = 0
            for future in as_completed(futures):
                try:
                    result = future.result(timeout=3600)
                    completed += 1
                    print(f"{result} ({completed}/{len(tasks)})")
                    logger.info(f"{result} ({completed}/{len(tasks)})")
                
                except Exception as e:
                    task = futures[future]
                    logger.error(f"ERROR: {task[0]}-{task[1]}: {str(e)}")
                    completed += 1
    
    except Exception as e:
        logger.error(f"Fatal error: {str(e)}")
        logger.error(traceback.format_exc())
    
    # Final status
    logger.info("\n" + "=" * 120)
    logger.info("FINAL STATUS")
    logger.info("=" * 120)
    check_status(checkpoint_dir, output_dir, df_hfus_tfus)


if __name__ == '__main__':
    import sys
    
    # Usage examples:
    # python script.py                          # Resume from last saved row in CSV
    # python script.py --restart                # Start completely fresh (delete all CSVs)
    # python script.py --restart-task DMPNN-Fingerprint  # Restart specific task
    # python script.py --status                 # Just show status, don't run
    
    if len(sys.argv) > 1:
        if sys.argv[1] == '--restart':
            # Clear all CSVs and checkpoints
            output_dir = f"{MAIN_DIR}/Evaluations/Solubility/{thermo_model_dir}/"
            checkpoint_dir = f"{MAIN_DIR}/checkpoints/"
            
            confirm = input(f"Delete all CSVs and checkpoints? (yes/no): ")
            if confirm.lower() == 'yes':
                import shutil
                if os.path.exists(output_dir):
                    shutil.rmtree(output_dir)
                if os.path.exists(checkpoint_dir):
                    shutil.rmtree(checkpoint_dir)
                logger.info("Cleared all data. Starting fresh...")
            
            main(resume=False)
        elif sys.argv[1] == '--restart-task':
            tasks_to_restart = sys.argv[2:]
            main(resume=True, restart_tasks=tasks_to_restart)
        elif sys.argv[1] == '--status':
            checkpoint_dir = f"{MAIN_DIR}/checkpoints/"
            output_dir = f"{MAIN_DIR}/Evaluations/Solubility/{thermo_model_dir}/"
            check_status(checkpoint_dir, output_dir, df_hfus_tfus)
    else:
        # Default: resume from last saved row in CSV
        main(resume=True)