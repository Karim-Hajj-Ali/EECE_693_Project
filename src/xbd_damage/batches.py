"""Fast batches for training: whole batches straight from the crop arrays, augmented on the GPU.

The standard DataLoader builds every batch one image at a time in Python (__getitem__ + collate).
On Windows, num_workers > 0 copies the whole crop array into every worker process, so we used
workers=0 and the GPU waited on that Python loop. Here one batch is a single numpy fancy-index of
the uint8 array (a few MB), prepared by a background thread while the GPU trains on the previous
batch, then moved to the GPU, where the random flips / rotations and the normalisation happen.

The augmentation is the same as CropPairs: per building, horizontal flip with p=0.5, vertical flip
with p=0.5, then rot90 by k in {0,1,2,3}, the SAME for the pre crop, the post crop and the mask.
"""

from __future__ import annotations

import math
import queue
import threading

import numpy as np
import torch

from .datasets import MEAN, STD


def dihedral(x: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
    """Random flip/rot90 per sample of x (B, 2, C, S, S), identical across the pair and channels."""
    b = x.shape[0]
    fx = torch.rand(b, generator=gen) < 0.5
    fy = torch.rand(b, generator=gen) < 0.5
    k = torch.randint(0, 4, (b,), generator=gen)
    code = fx.long() + 2 * fy.long() + 4 * k
    out = torch.empty_like(x)
    for c in code.unique().tolist():
        sel = (code == c).nonzero().squeeze(1).to(x.device)
        t = x.index_select(0, sel)
        if c & 1:
            t = t.flip(-1)
        if c & 2:
            t = t.flip(-2)
        if c >> 2:
            t = torch.rot90(t, c >> 2, dims=(-2, -1))
        out[sel] = t
    return out


def clahe_rgb(x: np.ndarray, clip: float = 2.0, grid: int = 4) -> np.ndarray:
    """CLAHE on the lightness channel (CIE Lab) of every uint8 RGB image in x (..., S, S, 3).

    Contrast-limited adaptive histogram equalisation (OpenCV), clip limit 2.0, a grid x grid tile
    layout (4 x 4 on a 64 px crop = 16 px tiles); colour (a, b) is left as it is. Applied identically
    to pre and post images and to every split, so it is preprocessing, not augmentation.
    """
    import cv2

    op = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid))
    flat = x.reshape(-1, *x.shape[-3:])
    out = np.empty_like(flat)
    for i, im in enumerate(flat):
        lab = cv2.cvtColor(im, cv2.COLOR_RGB2LAB)
        lab[..., 0] = op.apply(lab[..., 0])
        out[i] = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return out.reshape(x.shape)


def photometric_jitter(rgb: torch.Tensor, strength: float) -> torch.Tensor:
    """Mild brightness and contrast change, drawn INDEPENDENTLY for the pre and the post image.

    rgb: (B, 2, 3, S, S) in [0, 1]. Brightness multiplies by b ~ U(1-s, 1+s); contrast scales the
    deviation from the image mean by c ~ U(1-s, 1+s). Pre and post images of a real pair come from
    different acquisitions (sun, haze, sensor), so the two get different draws; geometry stays
    identical (dihedral() above). The footprint mask channel is never touched.
    """
    b, n = rgb.shape[:2]
    r = torch.rand(2, b, n, 1, 1, 1)  # CPU torch RNG: seeded and restored on resume like the rest
    bright = (1 - strength + 2 * strength * r[0]).to(rgb.device)
    contr = (1 - strength + 2 * strength * r[1]).to(rgb.device)
    mean = rgb.mean(dim=(2, 3, 4), keepdim=True)
    return ((rgb - mean) * contr + mean).mul_(bright).clamp_(0, 1)


class FastBatches:
    """Iterable of (pre, post, y) like a DataLoader over a CropPairs dataset (not for context runs).

    pre / post are float tensors already on ``device``; y stays on the CPU (int64), as with the
    DataLoader. Without shuffling, batches come in dataset order, so predictions line up with
    ds.y / ds.uid exactly as before.
    """

    def __init__(self, ds, batch_size: int, shuffle: bool, device: torch.device, augment: bool | None = None,
                 prefetch: int = 3, photometric: float = 0.0, clahe: bool = False):
        if hasattr(ds, "ctx"):
            raise TypeError("FastBatches does not handle context datasets; use the DataLoader")
        self.ds, self.bs, self.shuffle, self.device = ds, batch_size, shuffle, device
        self.augment = ds.augment if augment is None else augment
        self.prefetch = prefetch
        self.photometric = photometric if self.augment else 0.0
        self.clahe = clahe  # preprocessing: applied to every split alike
        self.pin = device.type == "cuda"
        self.mean = MEAN.to(device)
        self.std = STD.to(device)

    def __len__(self) -> int:
        return math.ceil(len(self.ds) / self.bs)

    def _cpu_batches(self, order: np.ndarray):
        ds = self.ds
        for start in range(0, len(order), self.bs):
            sel = order[start:start + self.bs]
            if self.shuffle:
                sel = np.sort(sel)  # sorted rows read faster (memmap); the order inside a batch does not matter
            rows = ds.idx[sel]
            xn = np.ascontiguousarray(ds._X[rows])  # (B, 2, S, S, 3) uint8
            if self.clahe:
                xn = clahe_rgb(xn)
            x = torch.from_numpy(xn)
            m = torch.from_numpy(np.ascontiguousarray(ds._M[rows])) if ds.use_mask else None  # (B, S, S)
            y = torch.from_numpy(np.asarray(ds.y[sel], dtype=np.int64))
            if self.pin:
                x = x.pin_memory()
                m = m.pin_memory() if m is not None else None
            yield x, m, y

    def __iter__(self):
        n = len(self.ds)
        # torch RNG (seeded by seed_everything, saved by --resume) decides the order
        order = torch.randperm(n).numpy() if self.shuffle else np.arange(n)
        q: queue.Queue = queue.Queue(maxsize=self.prefetch)
        stop = threading.Event()

        def work():
            try:
                for item in self._cpu_batches(order):
                    while not stop.is_set():
                        try:
                            q.put(item, timeout=0.5)
                            break
                        except queue.Full:
                            continue
                    if stop.is_set():
                        return
                q.put(None)
            except BaseException as e:  # hand errors to the main thread
                q.put(e)

        t = threading.Thread(target=work, daemon=True)
        t.start()
        try:
            while True:
                item = q.get()
                if item is None:
                    return
                if isinstance(item, BaseException):
                    raise item
                yield self._to_device(*item)
        finally:
            stop.set()

    def _to_device(self, x, m, y):
        x = x.to(self.device, non_blocking=True).permute(0, 1, 4, 2, 3).float().div_(255.0).contiguous()
        if m is not None:
            m = m.to(self.device, non_blocking=True).float().div_(255.0)
            x = torch.cat([x, m[:, None, None].expand(-1, 2, 1, -1, -1)], dim=2)  # (B, 2, 4, S, S)
        if self.augment:
            x = dihedral(x)
        if self.photometric:
            x[:, :, :3] = photometric_jitter(x[:, :, :3], self.photometric)
        x[:, :, :3] = (x[:, :, :3] - self.mean) / self.std
        return x[:, 0], x[:, 1], y
