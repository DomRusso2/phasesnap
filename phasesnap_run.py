"""PhaseSnap runner: one segment, or every ink-labelled segment of the open-data bucket, with resume.

  python phasesnap_run.py segment --scroll PHerc0814 --segment 20260226000000-46527_2um_try2 --out OUT
  python phasesnap_run.py all --inventory inventory.json --out OUT            (skips segments with a DONE marker)

When the GPU part is done, phasesnap_place.py runs by itself and writes the final labels (labels3d.zarr) on the inked face of the
sheet. labels3d_sheet.zarr is only its intermediate input (labels at the middle of the sheet): do not train on it.

Needs: torch + CUDA, the villa repo (VILLA, for the WSM v3 model code), the WSM v3 checkpoint (WSM_CKPT,
huggingface.co/scrollprize/winding_surface_model_v3), numpy scipy tifffile zarr numcodecs pillow.
Optional --lock FILE: a lock file written while the GPU is in use (and refused if another job holds it).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
import traceback
from pathlib import Path

import numpy as np
import tifffile

import phasesnap_core as C

HERE = Path(__file__).resolve().parent
TARGET_UM = 9.3                # read the pyramid level closest to ~9 um (WSM's scale): 2 for the 2.2-2.4 um scans, 0 for 8-9 um
BAND_T_MAX, BAND_AUC_MIN = 1, 0.55   # band of the intermediate sheet-centre labels; the final ink depth is set in phasesnap_place.py
MIN_SPECK_PX = 400             # label hygiene: ink / background islands smaller than this (full canvas px) -> ignore
DS = 4                         # node-level label work on a 4x reduced canvas (canvases reach 5.6 Gpx)
BLOCK = 2048                   # canvas rows per read block
GPU_DEVICE = "cuda"


# ------------------------------------------------------------------------------------------------ label hygiene
def hygiene(ink: np.ndarray, sup: np.ndarray, min_px: int):
    """sean 12-18: pinholes, stray specks, accidental strokes in labels. We never FLIP a label; tiny isolated ink islands
    and tiny background holes inside ink become 'ignore' (removed from supervision). Works on the reduced canvas.
    Returns the drop mask + counts."""
    from scipy.ndimage import label as cc_label
    lab_i, n_i = cc_label(ink & sup)
    sz_i = np.bincount(lab_i.ravel()); small_i = np.flatnonzero(sz_i < min_px); small_i = small_i[small_i > 0]
    drop = np.isin(lab_i, small_i); del lab_i
    lab_b, n_b = cc_label(sup & ~ink)
    sz_b = np.bincount(lab_b.ravel()); small_b = np.flatnonzero(sz_b < min_px); small_b = small_b[small_b > 0]
    drop |= np.isin(lab_b, small_b); del lab_b
    return drop, {"ink_islands": int(n_i), "ink_islands_dropped": int(len(small_i)), "bg_islands": int(n_b),
                  "bg_islands_dropped": int(len(small_b)), "reduced_px_dropped": int(drop.sum()), "reduction": DS}


# ------------------------------------------------------------------------------------------------- one segment
def run_segment(scroll: str, seg: str, out_root: Path, model) -> dict:
    import zarr
    t_start = time.perf_counter()
    info = C.resolve_segment(scroll, seg)
    d = out_root / scroll / seg; inp = d / "input"; d.mkdir(parents=True, exist_ok=True)
    C.s3_get_tree(info["mesh_prefix"], inp / "mesh")
    for z in ("inklabels.zarr", "supervision.zarr"):
        C.s3_get_tree(info["label_prefix"] + z + "/", inp / z)
    meta = json.loads((inp / "mesh" / "meta.json").read_text(encoding="utf-8"))
    x, y, z = (tifffile.imread(str(inp / "mesh" / f"{a}.tif")).astype(np.float64) for a in "xyz")
    v = (x > 0) & (y > 0) & (z > 0)
    F = int(round(1.0 / float(meta["scale"][0])))
    inkz = zarr.open(str(inp / "inklabels.zarr"), mode="r")["0"]; supz = zarr.open(str(inp / "supervision.zarr"), mode="r")["0"]
    H, W = v.shape
    # sean 12-18: 'make sure the label actually is mapping to the correct tifxyz at the correct scale'
    if tuple(inkz.shape) != (H * F, W * F) or tuple(supz.shape) != tuple(inkz.shape):
        raise RuntimeError(f"label canvas {inkz.shape} does not fit mesh grid {v.shape} x {F}")
    assert F % DS == 0
    off = DS // 2                                              # centre sample of each DS x DS block
    ink4 = np.zeros((H * F // DS, W * F // DS), bool); sup4 = np.zeros_like(ink4)
    for r0 in range(0, H * F, BLOCK):
        ink4[r0 // DS:(r0 + BLOCK) // DS] = np.asarray(inkz[r0:r0 + BLOCK])[off::DS, off::DS] > 0
        sup4[r0 // DS:(r0 + BLOCK) // DS] = np.asarray(supz[r0:r0 + BLOCK])[off::DS, off::DS] > 0
    drop4, hyg = hygiene(ink4, sup4, max(1, MIN_SPECK_PX // (DS * DS)))
    sup4 &= ~drop4
    f4 = F // DS
    cell_ink = ink4.reshape(H, f4, W, f4).sum(axis=(1, 3), dtype=np.int32) / float(f4 * f4)
    cell_s = sup4.reshape(H, f4, W, f4).sum(axis=(1, 3), dtype=np.int32) / float(f4 * f4)
    level = max(0, int(round(np.log2(TARGET_UM / info["label_um"]))))
    div = 2.0 ** level
    reader = C.ChunkReader(info["volume_url"] + f"/{level}")
    N = C.masked_normals(z, y, x, v)
    cell_sup = cell_s > 0
    need = np.zeros_like(v)
    for dr in (0, 1):
        for dc in (0, 1):
            need[dr:H - 1 + dr, dc:W - 1 + dc] |= cell_sup[:-1, :-1]
    need = C.binary_dilation(need, iterations=1) & v
    ii, jj = np.nonzero(need)
    P = np.stack([z[ii, jj], y[ii, jj], x[ii, jj]], -1) / div
    inside = np.all((P >= 0) & (P < np.array(reader.shape) - 1), 1)
    ii, jj, P = ii[inside], jj[inside], P[inside]; Nn = N[ii, jj]
    keys = np.floor(P / C.STEP).astype(np.int64)
    uk, inv = np.unique(keys, axis=0, return_inverse=True); inv = inv.ravel()
    tiles = [(tuple(int(t) for t in np.clip(k * C.STEP - C.INNER, 0, np.array(reader.shape) - C.SIDE)), np.flatnonzero(inv == ti))
             for ti, k in enumerate(uk)]
    print(f"[{seg}] grid {v.shape} F {F}, nodes {len(P)}, tiles {len(tiles)}, hygiene {hyg}", flush=True)
    n = len(P)
    R = dict(X=P.copy(), N=Nn.copy(), ok=np.zeros(n, bool), switched=np.zeros(n, bool), move=np.zeros(n, np.float32),
             aniso=np.zeros(n, np.float32), kstar=np.zeros(n, np.int16), prof0=np.zeros((n, len(C.OFFS)), np.float16),
             prof1=np.zeros((n, len(C.OFFS)), np.float16), gapbits=np.zeros(n, np.int32))
    for k in range(min(2, len(tiles))):
        reader.prefetch(tiles[k][0])
    t0 = time.perf_counter()
    try:
        for ti, (o, idx) in enumerate(tiles):
            for k in (ti + 1, ti + 2):
                if k < len(tiles):
                    reader.prefetch(tiles[k][0])
            ct = reader.read(o)
            phi, aniso = C.wsm_tile(model, ct, GPU_DEVICE)
            r = C.snap_tile(phi, aniso, ct.astype(np.float32), P[idx] - np.array(o), Nn[idx])
            R["X"][idx] = r["X"] + np.array(o); R["N"][idx] = r["N"]
            for key in ("ok", "switched", "move", "aniso", "kstar", "prof0", "prof1", "gapbits"):
                R[key][idx] = r[key]
            if ti % 50 == 0 or ti == len(tiles) - 1:
                print(f"  tile {ti + 1}/{len(tiles)}: ok {R['ok'][idx].mean():.3f} ({time.perf_counter() - t0:.0f} s)", flush=True)
    finally:
        reader.close()
    # ---- PhaseSnap tifxyz (same grid, full-res coords; not-OK nodes keep their original position)
    out_mesh = d / (info["mesh"].replace(".tifxyz", "") + "_phasesnap.tifxyz"); out_mesh.mkdir(exist_ok=True)
    G = {a: arr.copy() for a, arr in zip("zyx", (z, y, x))}
    Xw = R["X"] * div
    for k, a in enumerate("zyx"):
        G[a][ii, jj] = Xw[:, k]
        tifffile.imwrite(str(out_mesh / f"{a}.tif"), np.where(v, G[a], -1.0).astype(np.float32))
    (out_mesh / "meta.json").write_text(json.dumps(dict(meta, phasesnap={"source_mesh": info["mesh"], "level_read": level,
                                        "note": "same grid as the source mesh: the team label canvases stay valid"}), indent=1), encoding="utf-8")
    qc = {}
    for key, dt, fill in (("ok", np.uint8, 0), ("switched", np.uint8, 0), ("move", np.float32, -1), ("aniso", np.float32, -1)):
        a = np.full(v.shape, fill, dt); a[ii, jj] = R[key]; qc[key] = a
        tifffile.imwrite(str(d / f"qc_{key}.tif"), a)
    # ---- model-free QC at node level: node label from its canvas cell (ink >= half, or supervised with no ink)
    nl = np.full(n, -1, np.int8)
    ci = np.minimum(ii, H - 1); cj = np.minimum(jj, W - 1)
    nl[(cell_s[ci, cj] > 0.9) & (cell_ink[ci, cj] >= 0.5)] = 1
    nl[(cell_s[ci, cj] > 0.9) & (cell_ink[ci, cj] == 0)] = 0
    lab = (nl >= 0) & R["ok"]
    p0, p1 = R["prof0"][lab].astype(np.float32), R["prof1"][lab].astype(np.float32); L = nl[lab] == 1
    i0 = int(np.flatnonzero(C.OFFS == 0)[0]); m0 = p0.mean(0); gap, peak = float(m0.min()), float(m0.max())
    thr = gap + 0.4 * (peak - gap)
    ink_auc = {tag: [round(C.auc(p[L, i], p[~L, i]), 4) for i in range(len(C.OFFS))] for tag, p in (("original", p0), ("phasesnap", p1))}
    near = slice(i0 - BAND_T_MAX, i0 + BAND_T_MAX + 1)
    a1 = np.array(ink_auc["phasesnap"][near]); t_peak = int(np.nanargmax(a1)) - BAND_T_MAX if np.isfinite(a1).any() else 0
    measurable = bool(np.nanmax(a1) >= BAND_AUC_MIN) if np.isfinite(a1).any() else False
    band = (t_peak - 1, t_peak + 1) if measurable else (-1, 1)
    okg = np.zeros(v.shape, bool); okg[ii, jj] = R["ok"]
    ok4 = okg[:-1, :-1] & okg[1:, :-1] & okg[:-1, 1:] & okg[1:, 1:]
    cov = float(cell_s[:-1, :-1][ok4].sum() / max(1e-9, cell_s.sum()))
    report = dict(info, grid=list(v.shape), F=F, level=level, nodes=n, tiles=len(tiles), hygiene=hyg,
                  nodes_ok=float(R["ok"].mean()), nodes_switched=float(R["switched"].mean()),
                  move_median_vox=float(np.median(R["move"][R["ok"]])) if R["ok"].any() else None,
                  coverage_labelled_px=round(cov, 4), labelled_nodes_used=int(lab.sum()),
                  labels_in_gap={"original": round(float((p0[:, i0] < thr).mean()), 4), "phasesnap": round(float((p1[:, i0] < thr).mean()), 4)},
                  mean_ct_at_surface={"original": round(float(p0[:, i0].mean()), 1), "phasesnap": round(float(p1[:, i0].mean()), 1)},
                  ct_only_ink_auc_by_t=ink_auc, ink_band=list(band), ink_band_from_data=measurable)
    # ---- 3D labels (L2 frame of the label scan), every 2nd canvas px whose 4 nodes snapped OK
    S = C.SparseLabels(reader.shape)
    Xg = np.zeros(v.shape + (3,)); Ng = np.zeros(v.shape + (3,)); Bg = np.zeros(v.shape, np.int32)
    Xg[ii, jj] = R["X"]; Ng[ii, jj] = R["N"]; Bg[ii, jj] = R["gapbits"]
    band_t = np.arange(band[0], band[1] + 1)
    for r0 in range(0, H * F, BLOCK):
        sb = np.asarray(supz[r0:r0 + BLOCK])[::2, ::2] > 0; ib = np.asarray(inkz[r0:r0 + BLOCK])[::2, ::2] > 0
        rr, cc = np.nonzero(sb)
        keep = ~drop4[np.minimum((rr * 2 + r0) // DS, drop4.shape[0] - 1), np.minimum(cc * 2 // DS, drop4.shape[1] - 1)]
        is_ink_all = ib[rr, cc]
        rr, cc, is_ink_all = rr[keep] * 2 + r0, cc[keep] * 2, is_ink_all[keep]
        gi, gj = rr / F, cc / F; i_, j_ = np.minimum(gi.astype(int), H - 2), np.minimum(gj.astype(int), W - 2)
        sel = ok4[i_, j_]
        rr, cc, gi, gj, i_, j_, is_ink = rr[sel], cc[sel], gi[sel], gj[sel], i_[sel], j_[sel], is_ink_all[sel]
        if not len(rr):
            continue
        fr, fc = (gi - i_)[:, None], (gj - j_)[:, None]
        p = (1 - fr) * (1 - fc) * Xg[i_, j_] + fr * (1 - fc) * Xg[i_ + 1, j_] + (1 - fr) * fc * Xg[i_, j_ + 1] + fr * fc * Xg[i_ + 1, j_ + 1]
        nn = (1 - fr) * (1 - fc) * Ng[i_, j_] + fr * (1 - fc) * Ng[i_ + 1, j_] + (1 - fr) * fc * Ng[i_, j_ + 1] + fr * fc * Ng[i_ + 1, j_ + 1]
        nn /= np.maximum(np.linalg.norm(nn, axis=-1, keepdims=True), 1e-9)
        for t in band_t:
            vox = np.round(p + t * nn).astype(np.int64)
            S.add(vox[is_ink], 1); S.add(vox[~is_ink], 2)
        gb = Bg[np.round(gi).astype(int).clip(0, H - 1), np.round(gj).astype(int).clip(0, W - 1)]
        for k, t in enumerate(C.OFFS):
            if band[0] - 1 <= t <= band[1] + 1:          # 1-voxel ignore buffer around the ink band
                continue
            m = ((gb >> k) & 1) > 0
            if m.any():
                S.add(np.round(p[m] + t * nn[m]).astype(np.int64), 4)
    counts = S.write(d / "labels3d_sheet.zarr", {"phasesnap": {k: report[k] for k in ("scroll", "seg", "volume", "label_set", "label_date", "ink_band", "level")},
                                            "frame": info["volume_url"] + f"/{level}"})
    report["voxels"] = counts
    # ---- QC card: CT at the surface (node level) original vs PhaseSnap, ink outline
    try:
        from PIL import Image
        img = np.zeros((2,) + v.shape, np.float32)
        img[0][ii, jj] = R["prof0"][:, i0]; img[1][ii, jj] = R["prof1"][:, i0]
        vv = np.zeros(v.shape, bool); vv[ii, jj] = True            # processed nodes only
        lo, hi = np.percentile(img[:, vv], 1), np.percentile(img[:, vv], 99)
        u = (np.clip((img - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8); u[:, ~vv] = 0
        r_a, r_b, c_a, c_b = ii.min(), ii.max() + 1, jj.min(), jj.max() + 1          # crop to the labelled area
        u = u[:, r_a:r_b, c_a:c_b]
        rgb = np.stack([np.concatenate([u[0], np.full((u.shape[1], 6), 128, np.uint8), u[1]], 1)] * 3, -1)
        Image.fromarray(rgb).save(d / "CARD_ct_on_surface_original_vs_phasesnap.png")
    except Exception as e:                                     # the card is optional
        report["card_error"] = repr(e)
    report["seconds"] = round(time.perf_counter() - t_start, 1)
    (d / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    (d / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"[{seg}] DONE {report['seconds']} s | gap {report['labels_in_gap']} | ink AUC best {np.nanmax(a1) if np.isfinite(a1).any() else None} "
          f"| coverage {report['coverage_labelled_px']} | voxels {counts}", flush=True)
    return report


# ----------------------------------------------------------------------------------------------------------- CLI
def take_lock(path):
    if not path:
        return None
    p = Path(path)
    if p.exists():
        raise SystemExit(f"GPU lock held: {p.read_text(encoding='utf-8', errors='replace')[:200]}")
    p.write_text(json.dumps({"who": "phasesnap", "job": "phasesnap run", "started": time.strftime("%Y-%m-%d %H:%M:%S")}), encoding="utf-8")
    return p


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("segment", "all"):
        s = sub.add_parser(name)
        s.add_argument("--out", required=True)
        s.add_argument("--villa", default=os.environ.get("VILLA", ""))
        s.add_argument("--wsm-ckpt", default=os.environ.get("WSM_CKPT", ""))
        s.add_argument("--lock", default="")
        s.add_argument("--drop-inputs", action="store_true")
        if name == "segment":
            s.add_argument("--scroll", required=True); s.add_argument("--segment", required=True)
        else:
            s.add_argument("--inventory", required=True, help="JSON list of {scroll, seg}")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    lock = take_lock(a.lock)
    try:
        model = C.load_wsm(a.wsm_ckpt, a.villa, str(HERE / "vc_reader_stub"), GPU_DEVICE)
        todo = ([{"scroll": a.scroll, "seg": a.segment}] if a.cmd == "segment"
                else json.loads(Path(a.inventory).read_text(encoding="utf-8")))
        for item in todo:
            d = out / item["scroll"] / item["seg"]
            if (d / "DONE").exists():
                print(f"[{item['seg']}] done before, skip", flush=True)
                continue
            try:
                run_segment(item["scroll"], item["seg"], out, model)
            except Exception:
                d.mkdir(parents=True, exist_ok=True)
                (d / "ERROR.txt").write_text(traceback.format_exc(), encoding="utf-8")
                print(f"[{item['seg']}] ERROR (see ERROR.txt), continuing", flush=True)
    finally:
        if lock:
            lock.unlink(missing_ok=True)
    from phasesnap_place import place_all                      # final labels on the inked face, all finished segments of OUT (CPU)
    place_all(out)
    summary = [json.loads((out / i["scroll"] / i["seg"] / "report.json").read_text(encoding="utf-8")) for i in todo if (out / i["scroll"] / i["seg"] / "DONE").exists()]
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    if a.drop_inputs:
        for i in todo:
            shutil.rmtree(out / i["scroll"] / i["seg"] / "input", ignore_errors=True)


if __name__ == "__main__":
    main()
