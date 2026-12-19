"""Minimal PyTorch dataset for PhaseSnap 3D ink labels: crops of the scan + their labels, each centred on a labelled voxel
(half of them on an ink voxel, so batches are not mostly background).

    from load_labels3d import PhaseSnapCrops
    ds = PhaseSnapCrops("PHerc0139_labels3d_merged.zarr", crop=128)
    ct, lab = ds[0]          # ct: float32 (1, 128, 128, 128) in [0, 1];  lab: int64 (128, 128, 128) in {0, 1, 2, 3}
    # loss: ink (1) vs background (2, 3); ignore 0, e.g. torch.nn.functional.cross_entropy(..., ignore_index=-1)
    # with target = torch.where(lab == 0, -1, (lab == 1).long())

The scan is read from the label volume's own 'frame' (the open-data pyramid level it was built in), so labels and CT align
by construction. Pass a local copy of that level with --ct-url to train offline.
"""
import json
from pathlib import Path

import numpy as np
import zarr

import phasesnap_core as C


class PhaseSnapCrops:
    def __init__(self, labels_zarr: str, crop: int = 128, ct_url: str = None, ink_prob: float = 0.5, seed: int = 0):
        self.lab = zarr.open(str(labels_zarr), mode="r")["0"]
        attrs = json.loads((Path(labels_zarr) / ".zattrs").read_text(encoding="utf-8"))
        self.ct = C.ChunkReader(ct_url or attrs["frame"])
        self.crop, self.ink_prob, self.rng = crop, ink_prob, np.random.default_rng(seed)
        ch = self.lab.chunks[0]
        self.chunks = [tuple(int(v) for v in p.relative_to(Path(labels_zarr) / "0").parts)
                       for p in (Path(labels_zarr) / "0").glob("*/*/*")]          # written (= labelled) chunks only
        self.ch = ch

    def __len__(self):
        return len(self.chunks) * 8

    def __getitem__(self, i):
        cz, cy, cx = self.chunks[i % len(self.chunks)]
        c = self.crop; half = c // 2; org = np.array([cz, cy, cx]) * self.ch
        block = np.asarray(self.lab[org[0]:org[0] + self.ch, org[1]:org[1] + self.ch, org[2]:org[2] + self.ch])
        pool = np.argwhere(block == 1) if self.rng.random() < self.ink_prob else np.empty((0, 3), int)
        if len(pool) == 0:
            pool = np.argwhere(block > 0)
        centre = org + (pool[self.rng.integers(len(pool))] if len(pool) else self.rng.integers(0, self.ch, 3))
        o = np.clip(centre - half, 0, np.array(self.lab.shape) - c)
        lab = np.asarray(self.lab[o[0]:o[0] + c, o[1]:o[1] + c, o[2]:o[2] + c]).astype(np.int64)
        ct = self.ct._read(tuple(int(v) for v in o), n=c).astype(np.float32) / 255.0
        import torch
        return torch.from_numpy(ct[None]), torch.from_numpy(lab)


if __name__ == "__main__":
    import sys
    ds = PhaseSnapCrops(sys.argv[1])
    for i in range(4):
        ct, lab = ds[i * 97]
        print("crop", tuple(ct.shape), "labels", {k: int((lab == k).sum()) for k in range(4)}, flush=True)
