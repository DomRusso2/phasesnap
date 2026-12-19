"""Write the 3D ink labels of finished PhaseSnap segments on the INKED (inner, recto) face of the sheet. CPU only.

phasesnap_run.py calls this by itself at the end. It puts every node on the sheet's phase level, the middle of the sheet. Ink sits on the face towards the scroll
centre. In the CT that face (half brightness) lies 1 to 2 voxels from the middle on all 27 released segments. Here:
  1. the inner side of a segment comes from the mesh geometry (centre of curvature), never from the ink; only a piece too flat
     for that is searched on both sides;
  2. every scroll gets one depth, 0 to 2 voxels towards the inner face: where the raw CT separates the human ink from background
     best over all its segments (weighted by labelled nodes). The limit keeps the label in contact with the papyrus: at 4 voxels
     the CT is at the bottom of the air gap;
  3. ink and same-sheet background are written at depth -1 .. +1 around it; air-gap background keeps 1 voxel distance from them.

The final labels are labels3d.zarr; labels3d_sheet.zarr (middle of the sheet) is the intermediate input, not for training.

  python phasesnap_place.py --run OUT [--scroll PHercParis4] [--workers 4]
"""
import argparse
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import tifffile

import phasesnap_core as C
from phasesnap_run import BLOCK, DS, MIN_SPECK_PX, hygiene

T_MAX = 2                       # deepest label centre, voxels from the middle of the sheet towards the inner face
FLAT = 0.75                     # median miss distance of the normals / radius above this: no usable centre of curvature


def read_mesh(p):
    return [tifffile.imread(str(Path(p) / f"{a}.tif")).astype(np.float64) for a in "zyx"]


def inner_sign(z, y, x, ok):
    """+1 if the mesh normal points to the scroll centre, -1 if away from it, 0 if the piece is too flat to tell."""
    N = C.masked_normals(z, y, x, ok)
    st = max(1, int(np.sqrt(ok.sum() / 60000))); m = np.zeros_like(ok); m[::st, ::st] = ok[::st, ::st]
    P = np.stack([x[m], y[m]], -1); n = N[m][:, [2, 1]]; zz = z[m]
    ln = np.linalg.norm(n, axis=1); g = ln > .5; P, n, zz = P[g], (n / np.maximum(ln, 1e-9)[:, None])[g], zz[g]
    sc = max(np.ptp(P, axis=0).max(), 1.0); P0 = P.mean(0); P = (P - P0) / sc; zc = (zz - zz.mean()) / sc
    perp = np.stack([-n[:, 1], n[:, 0]], -1); A = np.concatenate([perp, perp * zc[:, None]], 1); b = (perp * P).sum(1); w = np.ones(len(b))
    for _ in range(15):                                       # axis (linear in z) closest to all normal lines, robust
        s = np.linalg.lstsq(A * w[:, None], b * w, rcond=None)[0]; w = 1 / np.sqrt(np.maximum(np.abs(A @ s - b), 1e-3))
    q = s[:2] + zc[:, None] * s[2:] - P
    share = float(((q * n).sum(1) > 0).mean()); miss = float(np.median(np.abs(A @ s - b)) / np.median(np.linalg.norm(q, axis=1)))
    return (0 if miss > FLAT else 1 if share > .5 else -1), max(share, 1 - share), miss


def ink_curve(rep, sign):
    """CT-only ink AUC at depth 0 .. T_MAX towards the side 'sign'."""
    a = np.array(rep["ct_only_ink_auc_by_t"]["phasesnap"], float); i0 = len(a) // 2
    return np.array([a[i0 + sign * d] for d in range(T_MAX + 1)])


def choose_depths(reps, signs):
    """One depth per scroll (see module doc); returns per segment (sign, depth)."""
    out = {}
    for sc in {r["scroll"] for r in reps}:
        idx = [i for i, r in enumerate(reps) if r["scroll"] == sc]
        sg = {i: signs[i] or max((-1, 1), key=lambda q: np.nanmax(ink_curve(reps[i], q))) for i in idx}
        pooled = np.average([ink_curve(reps[i], sg[i]) for i in idx], axis=0, weights=[reps[i]["labelled_nodes_used"] for i in idx])
        for i in idx:
            out[i] = (sg[i], int(np.nanargmax(pooled)))
    return out


def place(job):
    d, sign, depth, how = job
    import zarr
    import numcodecs
    d = Path(d); t0 = time.perf_counter(); r = json.loads((d / "report.json").read_text(encoding="utf-8")); div, F = 2.0 ** r["level"], r["F"]
    z, y, x = read_mesh(next(d.glob("*_phasesnap.tifxyz"))); v = (x > 0) & (y > 0) & (z > 0)
    ok = (tifffile.imread(str(d / "qc_ok.tif")) > 0) & v; H, W = v.shape
    N = C.masked_normals(z, y, x, ok); X = np.stack([z, y, x], -1) / div
    inkz = zarr.open(str(d / "input/inklabels.zarr"), mode="r")["0"]; supz = zarr.open(str(d / "input/supervision.zarr"), mode="r")["0"]
    ink4 = np.zeros((H * F // DS, W * F // DS), bool); sup4 = np.zeros_like(ink4); off = DS // 2
    for r0 in range(0, H * F, BLOCK):
        ink4[r0 // DS:(r0 + BLOCK) // DS] = np.asarray(inkz[r0:r0 + BLOCK])[off::DS, off::DS] > 0
        sup4[r0 // DS:(r0 + BLOCK) // DS] = np.asarray(supz[r0:r0 + BLOCK])[off::DS, off::DS] > 0
    drop4, _ = hygiene(ink4, sup4, max(1, MIN_SPECK_PX // (DS * DS))); del ink4, sup4
    ok4 = ok[:-1, :-1] & ok[1:, :-1] & ok[:-1, 1:] & ok[1:, 1:]
    old, new = d / "labels3d_sheet.zarr", d / "labels3d.zarr"
    if not old.exists():
        new.rename(old)
    elif new.exists():
        shutil.rmtree(new)                                     # an earlier result of this script
    za = json.loads((old / "0/.zarray").read_text()); cod = numcodecs.get_codec(za["compressor"])
    S = C.SparseLabels(za["shape"]); centre = sign * depth; CLEAR = 8
    for r0 in range(0, H * F, BLOCK):
        sb = np.asarray(supz[r0:r0 + BLOCK])[::2, ::2] > 0; ib = np.asarray(inkz[r0:r0 + BLOCK])[::2, ::2] > 0
        rr, cc = np.nonzero(sb)
        keep = ~drop4[np.minimum((rr * 2 + r0) // DS, drop4.shape[0] - 1), np.minimum(cc * 2 // DS, drop4.shape[1] - 1)]
        ink = ib[rr, cc][keep]; rr, cc = rr[keep] * 2 + r0, cc[keep] * 2
        gi, gj = rr / F, cc / F; i, j = np.minimum(gi.astype(int), H - 2), np.minimum(gj.astype(int), W - 2)
        sel = ok4[i, j]; ink, gi, gj, i, j = ink[sel], gi[sel], gj[sel], i[sel], j[sel]
        if not len(i):
            continue
        fr, fc = (gi - i)[:, None], (gj - j)[:, None]
        mix = lambda G: (1 - fr) * (1 - fc) * G[i, j] + fr * (1 - fc) * G[i + 1, j] + (1 - fr) * fc * G[i, j + 1] + fr * fc * G[i + 1, j + 1]
        p, nn = mix(X), mix(N); nn /= np.maximum(np.linalg.norm(nn, axis=-1, keepdims=True), 1e-9)
        for t in range(centre - 2, centre + 3):
            vox = np.round(p + t * nn).astype(np.int64)
            if abs(t - centre) == 2:
                S.add(vox, CLEAR)
            else:
                S.add(vox[ink], 1); S.add(vox[~ink], 2)
    n_old = 0                                                  # air-gap background: positions do not depend on the ink depth
    for f in (old / "0").glob("*/*/*"):
        cls = np.frombuffer(cod.decode(f.read_bytes()), np.uint8).reshape((S.ch,) * 3); gap = cls == 3
        if not gap.any():
            continue
        k = (int(f.parent.parent.name), int(f.parent.name), int(f.name)); a = S.chunks.setdefault(k, np.zeros((S.ch,) * 3, np.uint8))
        n_old += int(gap.sum()); a[gap & ((a & CLEAR) == 0)] |= 4
    both = int(sum(((a & 1 > 0) & (a & 4 > 0)).sum() for a in S.chunks.values()))
    band = [centre - 1, centre + 1]; at = {k: r[k] for k in ("scroll", "seg", "volume", "label_set", "label_date", "level")}
    info = {"ink_band": band, "ink_depth": depth, "inner_side": "+normal" if sign > 0 else "-normal", "inner_side_from": how}
    counts = S.write(new, {"phasesnap": dict(at, version="1.1", **info), "frame": r["volume_url"] + f"/{r['level']}"})
    if "labels_v1.0" not in r:
        r["labels_v1.0"] = {"ink_band": r["ink_band"], "voxels": r["voxels"]}; r.pop("ink_band_from_data", None)
    r.update(voxels=counts, version="1.1", **info); (d / "report.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    return dict(scroll=r["scroll"], seg=r["seg"], voxels=counts, old_voxels=r["labels_v1.0"]["voxels"], gap_before=n_old, ink_gap_conflicts=both, seconds=round(time.perf_counter() - t0, 1), **info)


def place_all(run, scroll="", segment="", workers=4, plan_only=False):
    """Final labels for every finished segment of a run folder (the depth of a scroll uses all its finished segments)."""
    ds = sorted(p.parent for p in Path(run).glob("PHerc*/*/DONE")); reps = [json.loads((d / "report.json").read_text(encoding="utf-8")) for d in ds]
    geo = []
    for d in ds:
        z, y, x = read_mesh(next(d.glob("*_phasesnap.tifxyz"))); geo.append(inner_sign(z, y, x, (tifffile.imread(str(d / "qc_ok.tif")) > 0) & (x > 0)))
    dep = choose_depths(reps, [g[0] for g in geo]); jobs = []
    for i, d in enumerate(ds):
        sg, k = dep[i]; how = "curvature" if geo[i][0] else "ink contrast (flat piece)"
        print(f"{reps[i]['scroll']:<12}{reps[i]['seg'][:24]:<26} inner {'+' if sg > 0 else '-'}n by {how} ({100 * geo[i][1]:.0f}%, miss {geo[i][2]:.2f})  depth {k}  old band {reps[i].get('labels_v1.0', reps[i])['ink_band']}"
              "  AUC by depth " + " ".join(f"{q:.3f}" for q in ink_curve(reps[i], sg)), flush=True)
        if not (d / "input/inklabels.zarr").exists():          # run with --drop-inputs earlier: its labels are final already
            print("  inputs removed, final labels kept as they are", flush=True); continue
        if scroll in reps[i]["scroll"] and segment in reps[i]["seg"]:
            jobs.append((str(d), sg, k, how))
    if plan_only:
        return
    jobs.sort(key=lambda j: -next(r["labelled_nodes_used"] for d, r in zip(ds, reps) if str(d) == j[0]))
    with ProcessPoolExecutor(workers) as ex:
        res = []
        for q in ex.map(place, jobs):
            res.append(q); print(json.dumps(q), flush=True)
    (Path(run) / "PLACE.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--scroll", default=""); ap.add_argument("--segment", default="")
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--plan-only", action="store_true"); a = ap.parse_args()
    place_all(a.run, a.scroll, a.segment, a.workers, a.plan_only)


if __name__ == "__main__":
    main()
