"""Loading datasets and the train/validation/test split (shared by training and evaluation)."""
import numpy as np


def split_masks(path, seed=0, frac=(0.8, 0.1)):
    """80/10/10 split by game (human data) or by hand (simulated data), so a game never
    appears in two splits. Returns the loaded arrays and boolean masks for each split."""
    d = np.load(path)
    groups = d["game_id"] if "game_id" in d else d["hand_id"]
    uniq = np.random.default_rng(seed).permutation(np.unique(groups))
    n_tr, n_va = int(frac[0] * len(uniq)), int(frac[1] * len(uniq))
    masks = {"train": np.isin(groups, uniq[:n_tr]),
             "val": np.isin(groups, uniq[n_tr:n_tr + n_va]),
             "test": np.isin(groups, uniq[n_tr + n_va:])}
    return d, masks
