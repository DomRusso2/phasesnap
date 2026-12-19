"""PhaseSnap figures from one finished segment (CPU only; reads the scan from the open-data bucket).

  python make_figures.py --seg-dir OUT/PHerc0139/<segment> --out figures/ [--row R] [--col0 C0 --col1 C1]

  1 cross_section_<seg>.png  a real CT slice across several wraps (the plane of one mesh row and its normals):
                             original team mesh in red, PhaseSnap in green (the sheet the labels now sit on)
  2 along_sheet_<seg>.png    the scan straightened along that mesh row (x = along the row, y = offset along the
                             normal, -20..+20 vox): the bright papyrus band wobbles around the straight original
                             mesh (red, y = 0); PhaseSnap (green) follows it
  3 surface_<seg>.png        CT sampled ON the surface at full resolution (1 px per scan voxel), original | PhaseSnap,
                             human ink outline in yellow: gap stripes vs continuous papyrus fibres
"""
import argparse
import json
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion, map_coordinates

import phasesnap_core as C


def load_mesh(d):
    x, y, z = (tifffile.imread(str(d / f"{a}.tif")).astype(np.float64) for a in "xyz")
    return np.stack([z, y, x], -1), (x > 0) & (y > 0) & (z > 0)


class Vol:
    """Small CT cache: fetch the 128^3 chunks a set of points needs, then trilinear sampling."""

    def __init__(self, url):
        self.r = C.ChunkReader(url); self.cache = {}

    def sample(self, P):
        ch = self.r.ch
        keys = {tuple(k) for k in np.unique(np.floor(P / ch).astype(int), axis=0)}
        need = [k for k in keys if k not in self.cache]
        for k, a in self.r.pool.map(self.r._get, need):
            self.cache[k] = a
        lo = np.floor(P.min(0)).astype(int) - 1; hi = np.ceil(P.max(0)).astype(int) + 2
        box = np.zeros(hi - lo, np.float32)
        for k in keys:
            a = self.cache.get(k)
            if a is None:
                continue
            g = np.array(k) * ch; s = np.maximum(lo, g); e = np.minimum(hi, g + ch)
            if np.any(e <= s):
                continue
            box[s[0] - lo[0]:e[0] - lo[0], s[1] - lo[1]:e[1] - lo[1], s[2] - lo[2]:e[2] - lo[2]] = \
                a[s[0] - g[0]:e[0] - g[0], s[1] - g[1]:e[1] - g[1], s[2] - g[2]:e[2] - g[2]]
        return map_coordinates(box, (P - lo).T, order=1, mode="nearest")


def stretch(a, valid, lo_p=1, hi_p=99.5):
    lo, hi = np.percentile(a[valid], lo_p), np.percentile(a[valid], hi_p)
    u = (np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8); u[~valid] = 0
    return u


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg-dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--row", type=int, default=-1); ap.add_argument("--col0", type=int, default=-1); ap.add_argument("--col1", type=int, default=-1)
    ap.add_argument("--surface-size", type=int, default=120, help="surface window side in mesh nodes")
    a = ap.parse_args()
    d = Path(a.seg_dir); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rep = json.loads((d / "report.json").read_text(encoding="utf-8"))
    level = int(rep["level"]); div = 2.0 ** level; F = int(rep["F"]); seg = rep["seg"]; tag = f"{rep['scroll']}_{seg[:40]}"
    P0, v = load_mesh(d / "input" / "mesh")
    P1, _ = load_mesh(next(d.glob("*_phasesnap.tifxyz")))
    P0 /= div; P1 /= div
    ok = tifffile.imread(str(d / "qc_ok.tif")) > 0
    N = C.masked_normals(P0[..., 0], P0[..., 1], P0[..., 2], v)
    vol = Vol(rep["volume_url"] + f"/{level}")
    H, W = v.shape
    # pick the densest labelled, snapped block (unless given)
    if a.row < 0:
        k = a.surface_size
        sc = np.cumsum(np.cumsum(ok.astype(np.int32), 0), 1)
        best, bi, bj = -1, 0, 0
        for i in range(0, H - k, max(1, k // 4)):
            for j in range(0, W - k, max(1, k // 4)):
                s = sc[i + k - 1, j + k - 1] - (sc[i - 1, j + k - 1] if i else 0) - (sc[i + k - 1, j - 1] if j else 0) + (sc[i - 1, j - 1] if i and j else 0)
                if s > best:
                    best, bi, bj = s, i, j
        r0, c0 = bi, bj
        # cross-section row: inside the labelled block, the 60-node stretch with the largest ACCEPTED corrections
        mv = tifffile.imread(str(d / "qc_move.tif")); best2 = (-1, r0 + k // 2, c0)
        for i in range(r0, min(H, r0 + k)):
            for jj0 in range(c0, max(c0 + 1, min(W, c0 + k) - 60), 10):
                o_ = ok[i, jj0:jj0 + 60]
                if o_.all():                                       # a stretch where every node was confirmed
                    m_ = float(mv[i, jj0:jj0 + 60].mean())
                    if m_ > best2[0]:
                        best2 = (m_, i, jj0)
        row, col0 = best2[1], best2[2]; col1 = col0 + 60
    else:
        row, col0, col1 = a.row, a.col0, a.col1; r0, c0 = row - a.surface_size // 2, col0
    # ---------------- 2 along the sheet (straightened along mesh row `row`), dense along the row
    cs = np.arange(col0, col1 - 1, 1.0 / (F // int(div)))      # 1 sample per scan voxel along the row
    j = cs.astype(int); f = (cs - j)[:, None]
    good = v[row, j] & v[row, j + 1]
    cs, j, f = cs[good], j[good], f[good]
    p0 = (1 - f) * P0[row, j] + f * P0[row, j + 1]; p1 = (1 - f) * P1[row, j] + f * P1[row, j + 1]
    n = (1 - f) * N[row, j] + f * N[row, j + 1]; n /= np.linalg.norm(n, axis=-1, keepdims=True)
    T = np.arange(-12, 13)
    img = np.stack([vol.sample(p0 + t * n) for t in T], 0)                 # (41, L)
    u = stretch(img, np.ones_like(img, bool))
    off = ((p1 - p0) * n).sum(-1)                                          # signed PhaseSnap offset along the normal
    sc_ = 7
    im = Image.fromarray(u).resize((u.shape[1] * 3, u.shape[0] * sc_), Image.Resampling.LANCZOS).convert("RGB")
    dr = ImageDraw.Draw(im); Wd = im.size[0]; xs = np.linspace(0, Wd - 1, len(off))
    y_of = lambda t: (t - T[0] + 0.5) * sc_
    dr.line([(0, y_of(0)), (Wd - 1, y_of(0))], fill=(255, 60, 60), width=2)
    dr.line(list(zip(xs, y_of(off))), fill=(60, 255, 90), width=2)
    im.save(out / f"along_sheet_{tag}.png")
    # ---------------- 1 cross section: the plane through the row's mean point spanned by the row direction and the normal
    c_mid = (col0 + col1) // 2
    pc = P0[row, c_mid]; e1 = P0[row, min(col1, W - 1)] - P0[row, col0]; e1 /= np.linalg.norm(e1)
    nn = N[row, c_mid] - (N[row, c_mid] @ e1) * e1; nn /= np.linalg.norm(nn)
    L = np.linalg.norm(P0[row, min(col1, W - 1)] - P0[row, col0]) / 2 + 10
    us = np.arange(-L, L, 0.5); ws = np.arange(-16, 16.5, 0.5)
    G = pc + us[None, :, None] * e1 + ws[:, None, None] * nn               # (61, len(us), 3)
    sl = vol.sample(G.reshape(-1, 3)).reshape(G.shape[:2])
    u = stretch(sl, np.ones_like(sl, bool)); s2 = 6          # 0.5-vox sampling, x3 -> 6 px per voxel
    im = Image.fromarray(u).resize((u.shape[1] * 3, u.shape[0] * 3), Image.Resampling.LANCZOS).convert("RGB")
    dr = ImageDraw.Draw(im)
    for P, col in ((p0, (255, 60, 60)), (p1, (60, 255, 90))):
        q = P - pc; pu = q @ e1; pw = q @ nn
        pts = [((uu + L) * s2, (ww + 16) * s2) for uu, ww in zip(pu, pw) if abs(ww) < 16 and abs(uu) < L]
        if len(pts) > 1:
            dr.line(pts, fill=col, width=2)
    im.save(out / f"cross_section_{tag}.png")
    # ---------------- 3 CT on the surface, full resolution, original | PhaseSnap, ink outline
    k = a.surface_size; rr = np.arange(r0, min(H - 1, r0 + k), 1.0 / (F // int(div))); cc = np.arange(c0, min(W - 1, c0 + k), 1.0 / (F // int(div)))
    gi, gj = np.meshgrid(rr, cc, indexing="ij"); i_, j_ = gi.astype(int), gj.astype(int); fr, fc = (gi - i_)[..., None], (gj - j_)[..., None]
    val = v[i_, j_] & v[i_ + 1, j_] & v[i_, j_ + 1] & v[i_ + 1, j_ + 1]
    def bil(A):
        return (1 - fr) * (1 - fc) * A[i_, j_] + fr * (1 - fc) * A[i_ + 1, j_] + (1 - fr) * fc * A[i_, j_ + 1] + fr * fc * A[i_ + 1, j_ + 1]
    panels = []
    for P in (P0, P1):
        q = bil(P); s = np.zeros(val.shape, np.float32); s[val] = vol.sample(q[val]); panels.append(s)
    allv = np.concatenate([p[val] for p in panels])
    lo, hi = np.percentile(allv, 1), np.percentile(allv, 99.5)
    import zarr
    inkz = zarr.open(str(d / "input" / "inklabels.zarr"), mode="r")["0"]
    ink = np.asarray(inkz[int(r0 * F):int(r0 * F) + len(rr) * int(div), int(c0 * F):int(c0 * F) + len(cc) * int(div)])[::int(div), ::int(div)] > 0
    ink = ink[:val.shape[0], :val.shape[1]]
    edge = ink & ~binary_erosion(ink, iterations=1)
    rows = []
    for s in panels:
        u = (np.clip((s - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8); u[~val] = 0
        rgb = np.stack([u] * 3, -1); rgb[edge[:rgb.shape[0], :rgb.shape[1]]] = (255, 220, 0)
        rows.append(rgb)
    gap = np.full((rows[0].shape[0], 8, 3), 128, np.uint8)
    Image.fromarray(np.concatenate([rows[0], gap, rows[1]], 1)).save(out / f"surface_{tag}.png")
    info = {"seg": seg, "mean_accepted_move_vox_on_row": round(float(np.mean(np.abs(off))), 2), "row": int(row), "col0": int(col0), "col1": int(col1), "surface_r0": int(r0), "surface_c0": int(c0), "size_nodes": k}
    (out / f"figures_{tag}.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    vol.r.close()
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
