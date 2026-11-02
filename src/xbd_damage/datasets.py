"""PyTorch dataset over cached pre/post crops."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from .splits import split_mask
from .utils import load_shards

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class CropPairs(Dataset):
    """Yields (pre, post, label) with pre/post as normalised float tensors (3, S, S).

    Augmentation applies the SAME random flip/rot90 to the pre and post crop so that the pair stays aligned.
    """

    def __init__(self, data: dict, mask: np.ndarray, augment: bool = False):
        idx = np.flatnonzero(mask)
        self.X = data["X"][idx]
        self.y = data["y"][idx]
        self.disaster = data["disaster"][idx]
        self.tile_id = data["tile_id"][idx]
        self.uid = data["uid"][idx]
        self.area = data["area"][idx]
        self.augment = augment

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        pair = torch.from_numpy(self.X[i]).float().div_(255.0)  # (2, S, S, 3)
        pair = pair.permute(0, 3, 1, 2)  # (2, 3, S, S)
        if self.augment:
            if torch.rand(()) < 0.5:
                pair = pair.flip(-1)
            if torch.rand(()) < 0.5:
                pair = pair.flip(-2)
            pair = torch.rot90(pair, int(torch.randint(0, 4, ())), dims=(-2, -1))
        pre = (pair[0] - MEAN) / STD
        post = (pair[1] - MEAN) / STD
        return pre, post, int(self.y[i])


def make_datasets(shard_dir: str, test_disasters: list[str], val_frac: float = 0.1, seed: int = 0):
    data = load_shards(shard_dir)
    masks = {s: split_mask(data["disaster"], data["tile_id"], s, test_disasters, val_frac, seed)
             for s in ("train", "val", "test")}
    return {
        "train": CropPairs(data, masks["train"], augment=True),
        "val": CropPairs(data, masks["val"]),
        "test": CropPairs(data, masks["test"]),
    }
