import os
import pickle
import torch
import pytorch_lightning as pl
import argparse
import yaml


def get_configs():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='Path to config YAML.')
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        configs = yaml.safe_load(f)

    return configs


def setup_seed(seed):
    # Setting the seed for [random.seed, np.random.seed, torch.manual_seed, PL_GLOBAL_SEED]
    pl.seed_everything(seed)

    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # Ensure that all operations are deterministic on GPU (if used) for reproducibility
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# Save and load via .pkl format
def write_pkl(items, pkl_dir, pkl_filename):
    if not os.path.exists(pkl_dir):
        os.makedirs(pkl_dir)

    if pkl_filename.endswith('.pkl'):
        out_path = os.path.join(pkl_dir, pkl_filename)
        with open(out_path, 'wb') as f:
            pickle.dump(items, f)
        print(f"Data written to {out_path}")
    else:
        raise ValueError(f"Unsupported pkl file type, {pkl_filename}")


def read_pkl(pkl_dir, pkl_filename):
    if not os.path.exists(pkl_dir):
        raise FileNotFoundError(f"Directory {pkl_dir} does not exist")

    if pkl_filename.endswith('.pkl'):
        out_path = os.path.join(pkl_dir, pkl_filename)
        with open(out_path, 'rb') as f:
            items = pickle.load(f)
        print(f"Data read from {out_path}")
        return items
    else:
        raise ValueError(f"Unsupported pkl file type, {pkl_filename}")
