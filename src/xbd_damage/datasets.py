"""PyTorch dataset over cached pre/post crops."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from .splits import _tile_bucket, adjacent_label_noise, random_tile_split, split_mask
from .utils import load_shards

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class CropPairs(Dataset):
    """Yields (pre, post, label) with pre/post as normalised float tensors (3, S, S).

    Augmentation applies the SAME random flip/rot90 to the pre and post crop so that the pair stays aligned.

    use_mask : add the building's footprint (crops.py --mask) as a 4th channel to BOTH the pre and the
               post crop, so the model is told which building in the crop it has to judge. The mask
               is in [0, 1] (not normalised) and goes through the same flips / rotations as the image.

    The crops are not copied: the dataset keeps a reference to the full array plus its row indices,
    so train / val / test share one copy of the images in memory.
    """

    def __init__(self, data: dict, mask: np.ndarray, augment: bool = False, use_mask: bool = False):
        idx = np.flatnonzero(mask)
        self.idx = idx
        self._X = data["X"]
        if use_mask and "M" not in data:
            raise ValueError("use_mask needs shards built with `python -m xbd_damage.crops ... --mask`")
        self._M = data["M"] if use_mask else None
        self.use_mask = use_mask
        self.y = data["y"][idx]
        self.disaster = data["disaster"][idx]
        self.tile_id = data["tile_id"][idx]
        self.uid = data["uid"][idx]
        self.area = data["area"][idx]
        self.augment = augment

    @property
    def X(self) -> np.ndarray:
        """The crops of this split (a copy; kept for older code)."""
        return self._X[self.idx]

    @property
    def side(self) -> int:
        return int(self._X.shape[2])

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        j = self.idx[i]
        pair = torch.from_numpy(np.array(self._X[j])).float().div_(255.0)  # (2, S, S, 3); copy: may be a read-only memmap
        pair = pair.permute(0, 3, 1, 2)  # (2, 3, S, S)
        if self.use_mask:
            m = torch.from_numpy(np.array(self._M[j])).float().div_(255.0)  # (S, S)
            pair = torch.cat([pair, m.expand(2, 1, *m.shape)], dim=1)  # (2, 4, S, S)
        if self.augment:
            if torch.rand(()) < 0.5:
                pair = pair.flip(-1)
            if torch.rand(()) < 0.5:
                pair = pair.flip(-2)
            pair = torch.rot90(pair, int(torch.randint(0, 4, ())), dims=(-2, -1))
        if self.use_mask:
            pair = pair.clone()
            pair[:, :3] = (pair[:, :3] - MEAN) / STD
            return pair[0], pair[1], int(self.y[i])
        pre = (pair[0] - MEAN) / STD
        post = (pair[1] - MEAN) / STD
        return pre, post, int(self.y[i])


class CropPairsCtx(CropPairs):
    """CropPairs plus a small context vector per building: yields (pre, post, ctx, label).

    ctx = [feature_1 .. feature_k, missing_flag]. With modality dropout (training only) a random
    share of samples get their features zeroed and the missing flag set, so the model learns to
    work when the context layer is not available and can not lean on it completely.
    """

    def __init__(self, base: CropPairs, ctx: np.ndarray, ctx_dropout: float = 0.0):
        self.__dict__.update(base.__dict__)
        self.ctx = torch.from_numpy(ctx.astype(np.float32))
        self.ctx_dropout = ctx_dropout

    def __getitem__(self, i: int):
        pre, post, y = super().__getitem__(i)
        c = self.ctx[i].clone()
        if self.augment and self.ctx_dropout > 0 and torch.rand(()) < self.ctx_dropout:
            c[:-1] = 0.0
            c[-1] = 1.0
        return pre, post, c, y


FIRE_DISASTERS = ("santa-rosa-wildfire", "socal-fire")


def context_matrix(data: dict, path: str, features: str = "log", mask_disasters=None,
                   noperim: bool = False) -> np.ndarray:
    """Context for the shard rows, joined on tile/uid: [features..., missing flag].

    features "log" / "rank": the 3 GHSL population features (xbd_damage.ghsl).
    features "generic": every column starting with f_ (xbd_damage.hazard); NaN means "does not apply"
    and is filled with the training mean after standardising. "generic_type" also adds the t_ columns.
    """
    import pandas as pd

    if features in ("generic", "generic_type"):
        prefixes = ("f_", "t_") if features == "generic_type" else ("f_",)
        cols = [c for c in pd.read_csv(path, nrows=0).columns if c.startswith(prefixes)]
        ctx = pd.read_csv(path, usecols=["tile_id", "uid"] + cols)
        keys = pd.DataFrame({"tile_id": data["tile_id"], "uid": data["uid"], "disaster": data["disaster"]})
        m = keys.merge(ctx, on=["tile_id", "uid"], how="left")
        if len(m) != len(keys):
            raise ValueError("context file has duplicate buildings")
        if noperim:
            # wildfire perimeters are drawn around the burned area, close to a label proxy for the fires:
            # treat the fires like the hazards we have no footprint for (terrain stays)
            fire = np.isin(m["disaster"].to_numpy(), FIRE_DISASTERS)
            for c in cols:
                if c == "f_hz_missing":
                    m.loc[fire, c] = 1.0
                elif c.startswith("f_hz_"):
                    m.loc[fire, c] = np.nan
        X = m[cols].to_numpy(dtype=np.float64)
        miss = np.isnan(X).all(1).astype(np.float64)
        if mask_disasters:
            miss[np.isin(keys["disaster"], list(mask_disasters))] = 1
        X[miss == 1] = 0.0
        return np.column_stack([X, miss])

    cols = [f"{features}_pop_{k}" for k in ("cell", "3x3", "5x5")]
    ctx = pd.read_csv(path, usecols=["tile_id", "uid"] + cols + ["ghsl_missing"])
    keys = pd.DataFrame({"tile_id": data["tile_id"], "uid": data["uid"], "disaster": data["disaster"]})
    m = keys.merge(ctx, on=["tile_id", "uid"], how="left")
    if len(m) != len(keys):
        raise ValueError("context file has duplicate buildings")
    X = m[cols].to_numpy(dtype=np.float64)
    miss = m["ghsl_missing"].fillna(1).to_numpy(dtype=np.float64)
    miss[np.isnan(X).any(1)] = 1
    if mask_disasters:
        miss[np.isin(keys["disaster"], list(mask_disasters))] = 1
    X[miss == 1] = 0.0
    return np.column_stack([X, miss])


def make_datasets(shard_dir: str, test_disasters: list[str], val_frac: float = 0.1, seed: int = 0,
                  exclude_train: list[str] | None = None, random_split: float | None = None,
                  label_noise: float = 0.0, train_frac: float = 1.0, context: dict | None = None,
                  val_disasters: list[str] | None = None, use_mask: bool = False,
                  diag_tile_val: bool = False, mmap_dir: str | None = None):
    """train / val / test datasets.

    use_mask      : footprint mask as a 4th channel (see CropPairs); needs shards from crops.py --mask.

    val_disasters : if set, validation = ALL buildings of these disasters, which are then left out of
                    training (the usual val tiles of the other disasters go back to training). This
                    picks checkpoints on a disaster the model has never seen, like the test setting.
    diag_tile_val : with val_disasters: do NOT give the usual val tiles back to training; return them
                    as "val_tiles", a second validation that is only recorded (never used to choose
                    anything). Training is then exactly the tile-validation training set minus the
                    val disasters, so old and new runs differ only by those disasters.
    mmap_dir      : read the crops through memory-mapped .npy files in this folder (see load_shards),
                    for machines with too little RAM to hold all crops.

    exclude_train : disasters dropped from train and val (they are not in test either, unless listed
                    in test_disasters). Used for the flood-exclusion experiment.
    random_split  : if set, ignore test_disasters and send this share of random tiles (from all
                    disasters) to test instead.
    label_noise   : share of train AND val labels moved one damage level (test labels stay clean).
                    Val is noisy too because in practice the labels we select models with would be
                    just as imperfect as the training labels.
    train_frac    : keep only this share of the training *tiles* (val and test unchanged). The subsets
                    are nested, so the 10% tiles are inside the 25% tiles, and so on.
    context       : {"path", "features" ("log" or "rank"), "dropout", "mask_disasters"} to add the
                    population context (see xbd_damage.ghsl). Features are standardised with the
                    mean / std of the TRAINING buildings only.
    """
    data = load_shards(shard_dir, mmap_dir=mmap_dir)
    if random_split:
        lab = random_tile_split(data["tile_id"], random_split, val_frac, seed)
        masks = {s: lab == s for s in ("train", "val", "test")}
    else:
        masks = {s: split_mask(data["disaster"], data["tile_id"], s, test_disasters, val_frac, seed)
                 for s in ("train", "val", "test")}
    if val_disasters and not random_split:
        missing = set(val_disasters) - set(np.unique(data["disaster"]))
        if missing:
            raise ValueError(f"--val-disasters not in the shards: {sorted(missing)}")
        if set(val_disasters) & set(test_disasters):
            raise ValueError("a disaster cannot be both validation and test")
        held = np.isin(data["disaster"], list(val_disasters)) & ~masks["test"]
        if diag_tile_val:
            masks["val_tiles"] = masks["val"] & ~held
            masks["train"] = masks["train"] & ~held
        else:
            masks["train"] = (masks["train"] | masks["val"]) & ~held
        masks["val"] = held
    elif diag_tile_val:
        raise ValueError("diag_tile_val needs val_disasters")
    if exclude_train:
        keep = ~np.isin(data["disaster"], list(exclude_train))
        for s in ("train", "val", "val_tiles"):
            if s in masks:
                masks[s] &= keep
    if train_frac < 1.0:
        masks["train"] &= np.array([_tile_bucket(t, "train-frac") < train_frac for t in data["tile_id"]])
    # leakage guards: no validation-disaster or test building may be trained on, and no tile may sit
    # in two splits
    if val_disasters and not random_split:
        leak = set(np.unique(data["disaster"][masks["train"]])) & set(val_disasters)
        assert not leak, f"validation disaster in training: {leak}"
    if not random_split:
        leak = set(np.unique(data["disaster"][masks["train"]])) & set(test_disasters)
        assert not leak, f"test disaster in training: {leak}"
    names = list(masks)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = set(data["tile_id"][masks[a]]) & set(data["tile_id"][masks[b]])
            assert not shared, f"{len(shared)} tiles in both {a} and {b}"
    out = {s: CropPairs(data, masks[s], augment=(s == "train"), use_mask=use_mask) for s in masks}
    out["split_info"] = {s: {"n": int(masks[s].sum()),
                             "disasters": {str(d): int(c) for d, c in
                                           zip(*np.unique(data["disaster"][masks[s]], return_counts=True))},
                             "class_counts": np.bincount(data["y"][masks[s]], minlength=4).tolist()}
                         for s in masks}
    if label_noise > 0:
        for i, s in enumerate(s for s in ("train", "val", "val_tiles") if s in masks):
            ds = out[s]
            ds.y_clean = ds.y.copy()
            ds.y = adjacent_label_noise(ds.y, label_noise, seed + i)
    if context:
        C = context_matrix(data, context["path"], context.get("features", "log"), context.get("mask_disasters"),
                           noperim=context.get("noperim", False))
        tr = masks["train"] & (C[:, -1] == 0)
        # nan-aware so layers that only exist for some disasters work; NaN -> 0 = the training mean
        mu = np.nan_to_num(np.nanmean(C[tr, :-1], 0))
        sd = np.nan_to_num(np.nanstd(C[tr, :-1], 0)) + 1e-6
        C[:, :-1] = np.nan_to_num(np.where(C[:, -1:] == 1, 0.0, (C[:, :-1] - mu) / sd))
        # a column that never varies in training (e.g. "is a fire" when both fires are held out) carries
        # nothing the model could learn, and would explode at test time, so it is switched off
        C[:, :-1][:, sd < 1e-5] = 0.0
        for s in masks:
            out[s] = CropPairsCtx(out[s], C[masks[s]], context.get("dropout", 0.0) if s == "train" else 0.0)
        out["context_stats"] = {"mean": mu.tolist(), "std": sd.tolist(),
                                "missing_share": {s: float(C[masks[s], -1].mean()) for s in masks}}
    return out
