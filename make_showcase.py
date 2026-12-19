"""Polished showcase figures for the README / Discord from finished PhaseSnap segments (CPU; scan read from the bucket).

  python make_showcase.py --seg-dirs OUT/PHerc0139/<seg> OUT/PHercParis4/<seg> --out figures

  showcase_cross_section.png   raw CT slice across the wraps per segment: team mesh (red) vs PhaseSnap (green)
  showcase_labels3d.png        the same slices with the PhaseSnap 3D labels on top (ink / sheet background / air-gap background)
  showcase_surface.png         CT sampled on the surface under the human letters: team mesh | PhaseSnap
Row choice per segment: inside the most-confirmed labelled block, the 60-node mesh row stretch where every node is confirmed,
that crosses ink, with the largest accepted correction (a real stretch, chosen automatically; logged in showcase.json).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import tifffile
import zarr
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion

import phasesnap_core as C
from make_figures import Vol, load_mesh

RED, GREEN = (255, 72, 72), (70, 235, 100)
CLS = {1: ((255, 176, 0), 0.62), 2: ((80, 140, 255), 0.38), 3: ((0, 215, 215), 0.34)}
NAMES = {"PHerc0139": "PHerc. 0139", "PHerc0841": "PHerc. 0841", "PHerc0814": "PHerc. 0814", "PHerc0500P2": "PHerc. 500P2",
         "PHerc1667": "PHerc. 1667", "PHercParis4": "PHerc. Paris 4"}


def font(sz):
    for f in ("C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(f, sz)
        except OSError:
            pass
    return ImageFont.load_default()


def strip(width, text, legend, h=46):
    im = Image.new("RGB", (width, h), (18, 18, 22)); dr = ImageDraw.Draw(im); f = font(22); fl = font(18)
    dr.text((14, 11), text, fill=(240, 240, 240), font=f)
    x = width - 14
    for lab, col, kind in reversed(legend):
        w = dr.textlength(lab, font=fl); x -= w; dr.text((x, 14), lab, fill=(225, 225, 225), font=fl); x -= 30
        if kind == "line":
            dr.line([(x, 24), (x + 22, 24)], fill=col, width=4)
        else:
            dr.rectangle([x + 2, 15, x + 20, 33], fill=col)
        x -= 18
    return im


def pick_row(d, rep, ok, mv, v, F, k=120, L=60):
    H, W = v.shape
    sc = np.cumsum(np.cumsum(ok.astype(np.int32), 0), 1)
    best, r0, c0 = -1, 0, 0
    for i in range(0, H - k, k // 4):
        for j in range(0, W - k, k // 4):
            s = sc[i + k - 1, j + k - 1] - (sc[i - 1, j + k - 1] if i else 0) - (sc[i + k - 1, j - 1] if j else 0) + (sc[i - 1, j - 1] if i and j else 0)
            if s > best:
                best, r0, c0 = s, i, j
    inkz = zarr.open(str(d / "input" / "inklabels.zarr"), mode="r")["0"]
    blk = np.asarray(inkz[r0 * F:(r0 + k) * F, c0 * F:(c0 + k) * F]) > 0
    cell_ink = blk[:k * F, :k * F].reshape(k, F, k, F).mean(axis=(1, 3))
    cand = (-1.0, r0 + k // 2, c0)
    for i in range(r0, r0 + k):
        for j in range(c0, c0 + k - L, 5):
            o = ok[i, j:j + L]
            if not o.all():
                continue
            ink = float(cell_ink[i - r0, j - c0:j - c0 + L].mean())
            if not 0.2 <= ink <= 0.8:                              # crosses both ink and background
                continue
            score = float(mv[i, j:j + L].mean())                   # the largest accepted correction
            if score > cand[0]:
                cand = (score, i, j)
    return cand[1], cand[2], cand[2] + L, r0, c0, k


def section(d, out_w=1500, half=20):
    rep = json.loads((d / "report.json").read_text(encoding="utf-8"))
    level = int(rep["level"]); div = 2.0 ** level; F = int(rep["F"])
    P0, v = load_mesh(d / "input" / "mesh"); P1, _ = load_mesh(next(d.glob("*_phasesnap.tifxyz")))
    P0 /= div; P1 /= div
    ok = tifffile.imread(str(d / "qc_ok.tif")) > 0; mv = tifffile.imread(str(d / "qc_move.tif"))
    N = C.masked_normals(P0[..., 0], P0[..., 1], P0[..., 2], v)
    row, col0, col1, r0, c0, k = pick_row(d, rep, ok, mv, v, F)
    vol = Vol(rep["volume_url"] + f"/{level}")
    labz = zarr.open(str(d / "labels3d.zarr"), mode="r")["0"]
    cm = (col0 + col1) // 2
    pc = P0[row, cm]; e1 = P0[row, col1] - P0[row, col0]; e1 /= np.linalg.norm(e1)
    nn = N[row, cm] - (N[row, cm] @ e1) * e1; nn /= np.linalg.norm(nn)
    Lh = np.linalg.norm(P0[row, col1] - P0[row, col0]) / 2
    step = 2 * Lh / out_w * 1.0
    us = np.arange(-Lh, Lh, step); ws = np.arange(-half, half + 1e-6, step)
    G = pc + us[None, :, None] * e1 + ws[:, None, None] * nn
    ct = vol.sample(G.reshape(-1, 3)).reshape(G.shape[:2])
    vi = np.round(G).astype(int).reshape(-1, 3)
    lo = vi.min(0); hi = vi.max(0) + 1
    lab_box = np.asarray(labz[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]])
    lab = lab_box[tuple((vi - lo).T)].reshape(G.shape[:2])
    lo_, hi_ = np.percentile(ct, 1), np.percentile(ct, 99.5)
    g = (np.clip((ct - lo_) / (hi_ - lo_), 0, 1) * 255).astype(np.uint8)
    base = np.stack([g] * 3, -1).astype(np.float32)
    over = base.copy()
    for c, (col, a) in CLS.items():
        m = lab == c; over[m] = (1 - a) * over[m] + a * np.array(col)
    def curves(img):
        im = Image.fromarray(img.astype(np.uint8)); dr = ImageDraw.Draw(im)
        for P, col in ((P0, RED), (P1, GREEN)):
            cs = np.arange(col0, col1, 0.25); j = cs.astype(int); f = (cs - j)[:, None]
            p = (1 - f) * P[row, j] + f * P[row, np.minimum(j + 1, P.shape[1] - 1)]
            q = p - pc; pu = (q @ e1 + Lh) / step; pw = (q @ nn + half) / step
            dr.line(list(zip(pu, pw)), fill=col, width=3)
        return im
    vol.r.close()
    name = NAMES.get(rep["scroll"], rep["scroll"])
    info = {"scroll": rep["scroll"], "seg": rep["seg"], "row": int(row), "col0": int(col0), "col1": int(col1),
            "mean_move_vox": round(float(mv[row, col0:col1].mean()), 2), "slice_vox": [round(2 * Lh, 1), 2 * half]}
    return curves(base), curves(over), name, info, (r0, c0, k)


def surface(d, block, out_w=760):
    rep = json.loads((d / "report.json").read_text(encoding="utf-8"))
    level = int(rep["level"]); div = 2.0 ** level; F = int(rep["F"]); s = F // int(div)
    P0, v = load_mesh(d / "input" / "mesh"); P1, _ = load_mesh(next(d.glob("*_phasesnap.tifxyz"))); P0 /= div; P1 /= div
    r0, c0, k = block; H, W = v.shape
    rr = np.arange(r0, min(H - 1, r0 + k), 1.0 / s); cc = np.arange(c0, min(W - 1, c0 + k), 1.0 / s)
    gi, gj = np.meshgrid(rr, cc, indexing="ij"); i_, j_ = gi.astype(int), gj.astype(int); fr, fc = (gi - i_)[..., None], (gj - j_)[..., None]
    val = v[i_, j_] & v[i_ + 1, j_] & v[i_, j_ + 1] & v[i_ + 1, j_ + 1]
    bil = lambda A: (1 - fr) * (1 - fc) * A[i_, j_] + fr * (1 - fc) * A[i_ + 1, j_] + (1 - fr) * fc * A[i_, j_ + 1] + fr * fc * A[i_ + 1, j_ + 1]
    vol = Vol(rep["volume_url"] + f"/{level}")
    pans = []
    for P in (P0, P1):
        x = np.zeros(val.shape, np.float32); x[val] = vol.sample(bil(P)[val]); pans.append(x)
    vol.r.close()
    allv = np.concatenate([p[val] for p in pans]); lo, hi = np.percentile(allv, 1), np.percentile(allv, 99.5)
    inkz = zarr.open(str(d / "input" / "inklabels.zarr"), mode="r")["0"]
    ink = np.asarray(inkz[int(r0 * F):int(r0 * F) + len(rr) * int(div), int(c0 * F):int(c0 * F) + len(cc) * int(div)])[::int(div), ::int(div)] > 0
    ink = ink[:val.shape[0], :val.shape[1]]; edge = ink & ~binary_erosion(ink, iterations=2)
    out = []
    for x in pans:
        u = (np.clip((x - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8); u[~val] = 0
        rgb = np.stack([u] * 3, -1); rgb[edge] = (255, 210, 0)
        im = Image.fromarray(rgb); sz = (out_w, int(out_w * rgb.shape[0] / rgb.shape[1]))
        out.append(im.resize(sz, Image.Resampling.LANCZOS))
    return out


def candidates(d, L=30, top=12):
    """Confirmed stretches with the largest corrections, ranked later by CT(green) - CT(red)."""
    rep = json.loads((d / "report.json").read_text(encoding="utf-8"))
    ok = tifffile.imread(str(d / "qc_ok.tif")) > 0; mv = tifffile.imread(str(d / "qc_move.tif"))
    H, W = ok.shape; c = []
    for i in range(2, H - 2, 3):
        for j in range(2, W - L - 2, 6):
            o = ok[i, j:j + L]
            if o.all():
                c.append((float(mv[i, j:j + L].mean()), i, j))
    c.sort(reverse=True)
    return rep, c[:top]


def best_winding(seg_dirs, L=30):
    best = None
    for sd in seg_dirs:
        d = Path(sd); rep, cands = candidates(d, L)
        if not cands:
            continue
        level = int(rep["level"]); div = 2.0 ** level
        P0, v = load_mesh(d / "input" / "mesh"); P1, _ = load_mesh(next(d.glob("*_phasesnap.tifxyz"))); P0 /= div; P1 /= div
        vol = Vol(rep["volume_url"] + f"/{level}")
        for m, i, j in cands:
            cs = np.arange(j, j + L, 0.25); jj = cs.astype(int); f = (cs - jj)[:, None]
            p0 = (1 - f) * P0[i, jj] + f * P0[i, jj + 1]; p1 = (1 - f) * P1[i, jj] + f * P1[i, jj + 1]
            a0, a1 = vol.sample(p0), vol.sample(p1)
            score = float(np.mean(a1) - np.mean(a0))                         # papyrus under green vs under red
            if best is None or score > best[0]:
                best = (score, d, i, j, m)
        vol.r.close()
    return best


def winding_figure(d, row, col0, L, out_path, half=14, px_per_vox=9):
    rep = json.loads((d / "report.json").read_text(encoding="utf-8"))
    level = int(rep["level"]); div = 2.0 ** level
    P0, v = load_mesh(d / "input" / "mesh"); P1, _ = load_mesh(next(d.glob("*_phasesnap.tifxyz"))); P0 /= div; P1 /= div
    N = C.masked_normals(P0[..., 0], P0[..., 1], P0[..., 2], v)
    col1 = col0 + L; cm = (col0 + col1) // 2
    pc = P0[row, cm]; e1 = P0[row, col1] - P0[row, col0]; e1 /= np.linalg.norm(e1)
    nn = N[row, cm] - (N[row, cm] @ e1) * e1; nn /= np.linalg.norm(nn)
    Lh = np.linalg.norm(P0[row, col1] - P0[row, col0]) / 2
    st = 1.0 / 3
    us = np.arange(-Lh, Lh, st); ws = np.arange(-half, half + 1e-6, st)
    G = pc + us[None, :, None] * e1 + ws[:, None, None] * nn
    vol = Vol(rep["volume_url"] + f"/{level}")
    ct = vol.sample(G.reshape(-1, 3)).reshape(G.shape[:2]); vol.r.close()
    lo, hi = np.percentile(ct, 1), np.percentile(ct, 99.5)
    g = (np.clip((ct - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    sc = px_per_vox / 3.0
    im = Image.fromarray(np.stack([g] * 3, -1)).resize((int(g.shape[1] * sc), int(g.shape[0] * sc)), Image.Resampling.LANCZOS)
    dr = ImageDraw.Draw(im)
    for P, col in ((P0, RED), (P1, GREEN)):
        cs = np.arange(col0, col1, 0.2); jj = cs.astype(int); f = (cs - jj)[:, None]
        p = (1 - f) * P[row, jj] + f * P[row, np.minimum(jj + 1, P.shape[1] - 1)]
        q = p - pc
        dr.line(list(zip((q @ e1 + Lh) * px_per_vox, (q @ nn + half) * px_per_vox)), fill=col, width=5)
    name = NAMES.get(rep["scroll"], rep["scroll"])
    W = im.size[0]
    hdr = strip(W, f"{name}: raw CT slice across the wraps", [("team mesh: in the air gap", RED, "line"), ("PhaseSnap: on the papyrus", GREEN, "line")], h=52)
    canvas = Image.new("RGB", (W, hdr.size[1] + im.size[1]), (10, 10, 12)); canvas.paste(hdr, (0, 0)); canvas.paste(im, (0, hdr.size[1]))
    canvas.save(out_path)
    return {"scroll": rep["scroll"], "seg": rep["seg"], "row": int(row), "col0": int(col0), "col1": int(col1),
            "slice_vox": [round(2 * Lh, 1), 2 * half]}


def surface_figure(d, out_path, k=120, out_w=760, outline=(255, 40, 255), thick=4):
    rep = json.loads((d / "report.json").read_text(encoding="utf-8"))
    ok = tifffile.imread(str(d / "qc_ok.tif")) > 0; mv = tifffile.imread(str(d / "qc_move.tif"))
    level = int(rep["level"]); div = 2.0 ** level; F = int(rep["F"])
    _, _, _, r0, c0, k = pick_row(d, rep, ok, mv, ok, F, k=k)
    a0, a1 = surface(d, (r0, c0, k), out_w=out_w)
    # thick outline drawn at output resolution
    inkz = zarr.open(str(d / "input" / "inklabels.zarr"), mode="r")["0"]
    s = F // int(div)
    ink = np.asarray(inkz[int(r0 * F):int(r0 * F) + k * F, int(c0 * F):int(c0 * F) + k * F]) > 0
    m = Image.fromarray((ink * 255).astype(np.uint8)).resize(a0.size, Image.Resampling.NEAREST)
    mk = np.asarray(m) > 127
    from scipy.ndimage import binary_dilation
    edge = binary_dilation(mk, iterations=thick // 2) & ~binary_erosion(mk, iterations=thick // 2)
    outs = []
    for im in (a0, a1):
        x = np.asarray(im).copy(); x[edge] = outline; outs.append(Image.fromarray(x))
    gap = Image.new("RGB", (14, outs[0].size[1]), (10, 10, 12))
    body = Image.new("RGB", (outs[0].size[0] * 2 + 14, outs[0].size[1]), (10, 10, 12))
    body.paste(outs[0], (0, 0)); body.paste(gap, (outs[0].size[0], 0)); body.paste(outs[1], (outs[0].size[0] + 14, 0))
    Wb = body.size[0]; name = NAMES.get(rep["scroll"], rep["scroll"])
    hdr = strip(Wb, f"{name}: the scan under the human ink labels", [("ink label outline", outline, "line")], h=52)
    sub = Image.new("RGB", (Wb, 34), (10, 10, 12)); dr = ImageDraw.Draw(sub)
    dr.text((14, 5), "on the team mesh", fill=RED, font=font(20)); dr.text((outs[0].size[0] + 28, 5), "on PhaseSnap", fill=GREEN, font=font(20))
    canvas = Image.new("RGB", (Wb, hdr.size[1] + 34 + body.size[1]), (10, 10, 12))
    canvas.paste(hdr, (0, 0)); canvas.paste(sub, (0, hdr.size[1])); canvas.paste(body, (0, hdr.size[1] + 34))
    canvas.save(out_path)
    return {"scroll": rep["scroll"], "seg": rep["seg"], "block_r0": int(r0), "block_c0": int(c0), "size_nodes": int(k)}


def surface_pair(d, k, out_w, outline, thick):
    rep = json.loads((d / "report.json").read_text(encoding="utf-8"))
    ok = tifffile.imread(str(d / "qc_ok.tif")) > 0; mv = tifffile.imread(str(d / "qc_move.tif"))
    level = int(rep["level"]); div = 2.0 ** level; F = int(rep["F"])
    _, _, _, r0, c0, k = pick_row(d, rep, ok, mv, ok, F, k=k)
    a0, a1 = surface(d, (r0, c0, k), out_w=out_w)
    inkz = zarr.open(str(d / "input" / "inklabels.zarr"), mode="r")["0"]
    ink = np.asarray(inkz[int(r0 * F):int(r0 * F) + k * F, int(c0 * F):int(c0 * F) + k * F]) > 0
    mk = np.asarray(Image.fromarray((ink * 255).astype(np.uint8)).resize(a0.size, Image.Resampling.NEAREST)) > 127
    from scipy.ndimage import binary_dilation
    edge = binary_dilation(mk, iterations=thick // 2) & ~binary_erosion(mk, iterations=thick // 2)
    outs = []
    for im in (a0, a1):
        x = np.asarray(im).copy(); x[edge] = outline; outs.append(Image.fromarray(x))
    return outs, NAMES.get(rep["scroll"], rep["scroll"]), {"scroll": rep["scroll"], "seg": rep["seg"], "block_r0": int(r0), "block_c0": int(c0), "size_nodes": int(k)}


def surfaces_figure(items, out_path, out_w=640, outline=(255, 40, 255), thick=6):
    pairs = [surface_pair(Path(d), k, out_w, outline, thick) for d, k in items]
    Wb = out_w * 2 + 14
    parts = [strip(Wb, "The scan under the human ink labels", [("ink label outline", outline, "line")], h=52)]
    sub = Image.new("RGB", (Wb, 34), (10, 10, 12)); dr = ImageDraw.Draw(sub)
    dr.text((14, 5), "on the team mesh", fill=RED, font=font(20)); dr.text((out_w + 28, 5), "on PhaseSnap", fill=GREEN, font=font(20))
    parts.append(sub)
    infos = []
    for (a0, a1), name, info in pairs:
        tag = Image.new("RGB", (Wb, 30), (10, 10, 12)); ImageDraw.Draw(tag).text((14, 4), name, fill=(215, 215, 215), font=font(19))
        body = Image.new("RGB", (Wb, a0.size[1]), (10, 10, 12)); body.paste(a0, (0, 0)); body.paste(a1, (out_w + 14, 0))
        parts += [tag, body]; infos.append(info)
    H = sum(p.size[1] for p in parts); canvas = Image.new("RGB", (Wb, H), (10, 10, 12)); y = 0
    for p in parts:
        canvas.paste(p, (0, y)); y += p.size[1]
    canvas.save(out_path)
    return infos


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seg-dirs", nargs="+", required=True, help="candidates for the winding figure")
    ap.add_argument("--surface-segs", nargs="+", required=True, help="DIR:K pairs (K = block side in mesh nodes)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    score, d, i, j, m = best_winding(a.seg_dirs)
    info = {"winding": winding_figure(d, i, j, 30, out / "winding.png"), "winding_score_ct_green_minus_red": round(score, 1),
            "winding_mean_move_vox": round(m, 2)}
    items = [(x.rsplit(":", 1)[0], int(x.rsplit(":", 1)[1])) for x in a.surface_segs]
    info["surface"] = surfaces_figure(items, out / "surface.png")
    (out / "showcase.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
