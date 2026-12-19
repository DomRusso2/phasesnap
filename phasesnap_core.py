"""PhaseSnap core: put the team's 2D ink labels onto the papyrus sheet in 3D with the Winding Surface Model v3 phase field.

Pipeline per labelled segment (all coordinates (z, y, x)):
  1. resolve + download the native mesh (tifxyz on the label scan) and the newest ink label set (inklabels + supervision)
  2. read the scan at the pyramid level closest to ~9 um (2 for the ~2.4 um scans = ~9.6 um, WSM's scale); mesh / 2**level
  3. cover the labelled nodes with 192^3 tiles (each node in exactly one 144^3 inner cube); per tile one WSM v3 forward
  4. per tile k* = Q-anisotropy-weighted mode of round(phi) at its nodes; Newton on phi towards phi = k*
     (x <- x - (phi - k*) grad phi / |grad phi|^2, 4 its, step <= 4 vox). A node is OK if |phi - k*| < .05,
     aniso >= .30, |grad phi| >= .03, move <= 7 vox, and it was not more than .45 phase away from k* at the start
     (else 'switched': it is never moved, its labels become 'ignore')
  5. outputs: PhaseSnap tifxyz on the SAME grid (team label canvases stay valid 1:1), per-node QC maps, model-free
     QC numbers, and 3D voxel labels (0 ignore, 1 ink, 2 sure background on the sheet, 3 sure background in the air gap)
No smoothing on purpose (it erases the correction, see README). Viewing / label placement only - nothing is trained.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, map_coordinates

S3 = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
SIDE, INNER = 192, 24
STEP = SIDE - 2 * INNER                      # 144: inner cube of a tile
OFFS = np.arange(-8, 9)                      # profile offsets along the normal (vox)
GATES = dict(phase=0.05, aniso=0.30, grad=0.03, move=7.0, switch=0.45)


# ----------------------------------------------------------------------------------------------------------- S3 / IO
def s3_ls(prefix: str, delim: str = "/"):
    """List an S3 prefix of the open-data bucket: sub-prefixes (str) and keys (key, size)."""
    out, token = [], None
    while True:
        q = {"list-type": "2", "prefix": prefix, "delimiter": delim, "max-keys": "1000"}
        if token:
            q["continuation-token"] = token
        x = urllib.request.urlopen(S3 + "?" + urllib.parse.urlencode(q), timeout=60).read().decode()
        out += re.findall(r"<Prefix>([^<]+)</Prefix>", x)[1:] if delim else []
        out += [(k, int(s)) for k, s in re.findall(r"<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>", x, re.S)]
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", x)
        if not m:
            return out
        token = m.group(1)


def s3_get_tree(prefix: str, dst: Path):
    """Download every key under prefix into dst (skips files already present with the same size)."""
    n = 0
    for k, sz in [i for i in s3_ls(prefix, delim="") if isinstance(i, tuple)]:
        p = dst / k[len(prefix):]
        if p.exists() and p.stat().st_size == sz:
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(S3 + urllib.parse.quote(k), str(p)); n += 1
    return n


def resolve_segment(scroll: str, seg: str) -> dict:
    """Pick the label set (newest date; never the 9.362 um cross-scan copies when a native set exists), its scan, and
    the NATIVE mesh on that scan (not '-t2')."""
    base = f"{scroll}/segments/{seg}/"
    labs = [p.split("/")[-2] for p in s3_ls(base + "ink-labels/") if isinstance(p, str)]
    native = [l for l in labs if "9.362" not in l] or labs
    lab = native[0]
    um = float(lab.split("um")[0]); vol_id = lab.split("volume-")[1]
    date = sorted(p.split("/")[-2] for p in s3_ls(base + f"ink-labels/{lab}/") if isinstance(p, str))[-1]
    vols = [p.split("/")[-2] for p in s3_ls(f"{scroll}/volumes/") if isinstance(p, str)]
    vol = [v for v in vols if v.startswith(vol_id) and "vcd3d" not in v and v.endswith("masked.zarr")][0]
    meshes = [p.split("/")[-2] for p in s3_ls(base + "mesh/") if isinstance(p, str)]
    mesh = [m for m in meshes if f"-on-{vol_id}-" in m and "-t2" not in m and m.endswith(".tifxyz")][0]
    return dict(scroll=scroll, seg=seg, label_set=lab, label_date=date, label_um=um, volume=vol, mesh=mesh,
                label_prefix=base + f"ink-labels/{lab}/{date}/", mesh_prefix=base + f"mesh/{mesh}/",
                volume_url=S3 + f"{scroll}/volumes/{vol}")


class ChunkReader:
    """Reads 192^3 crops of a uint8 zarr v2 level over HTTPS, with prefetch. Missing chunk (HTTP 404, checked on the bucket)
    = air (0); any other error (5xx, timeout, broken read) is retried 6x with backoff, then raised (never silently zero)."""

    def __init__(self, level_url: str):
        self.url = level_url.rstrip("/")
        za = json.loads(urllib.request.urlopen(self.url + "/.zarray", timeout=60).read())
        if za["dtype"] != "|u1":
            raise ValueError(f"only uint8 scan levels are supported, got {za['dtype']} at {self.url}")
        self.codec = None
        if za.get("compressor"):
            import numcodecs
            self.codec = numcodecs.get_codec(za["compressor"])
        self.shape, self.ch = tuple(za["shape"]), int(za["chunks"][0])
        self.sep = za.get("dimension_separator", ".")
        self.pool = ThreadPoolExecutor(32); self.pre = ThreadPoolExecutor(2); self.pending = {}

    def close(self):
        self.pre.shutdown(wait=False, cancel_futures=True); self.pool.shutdown(wait=False, cancel_futures=True)

    def _get(self, key):
        url = f"{self.url}/{self.sep.join(str(k) for k in key)}"
        err = None
        for attempt in range(6):
            try:
                b = urllib.request.urlopen(url, timeout=120).read()
                if self.codec is not None:
                    b = self.codec.decode(b)
                return key, np.frombuffer(b, np.uint8).reshape(self.ch, self.ch, self.ch)
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    return key, None
                err = e
            except Exception as e:                       # timeout, connection reset, truncated body, ...
                err = e
            time.sleep(min(30.0, 2.0 ** attempt))
        raise RuntimeError(f"chunk {url} failed 6x: {err!r}")

    def _read(self, o, n=SIDE):
        ch = self.ch; z0, y0, x0 = o
        keys = [(cz, cy, cx) for cz in range(z0 // ch, (z0 + n - 1) // ch + 1)
                for cy in range(y0 // ch, (y0 + n - 1) // ch + 1) for cx in range(x0 // ch, (x0 + n - 1) // ch + 1)]
        out = np.zeros((n, n, n), np.uint8)
        for (cz, cy, cx), a in self.pool.map(self._get, keys):
            if a is None:
                continue
            g = np.array([cz, cy, cx]) * ch; s = np.maximum(o, g); e = np.minimum(np.array(o) + n, g + ch)
            out[s[0] - z0:e[0] - z0, s[1] - y0:e[1] - y0, s[2] - x0:e[2] - x0] = a[s[0] - g[0]:e[0] - g[0], s[1] - g[1]:e[1] - g[1], s[2] - g[2]:e[2] - g[2]]
        return out

    def prefetch(self, o):
        if o not in self.pending:
            self.pending[o] = self.pre.submit(self._read, o)

    def read(self, o):
        f = self.pending.pop(o, None)
        return f.result() if f is not None else self._read(o)


# ------------------------------------------------------------------------------------------------------- geometry
def masked_normals(z, y, x, v):
    """(nz, ny, nx) unit normals of a node grid; one-sided differences next to holes (no zero-neighbour artefacts)."""
    P = np.stack([z, y, x], -1).astype(np.float64)

    def diff(axis):
        d = np.zeros_like(P); vp = np.zeros_like(v); vn = np.zeros_like(v); Pp = np.zeros_like(P); Pn = np.zeros_like(P)
        if axis == 0:
            vp[1:] = v[:-1]; vn[:-1] = v[1:]; Pp[1:] = P[:-1]; Pn[:-1] = P[1:]
        else:
            vp[:, 1:] = v[:, :-1]; vn[:, :-1] = v[:, 1:]; Pp[:, 1:] = P[:, :-1]; Pn[:, :-1] = P[:, 1:]
        both, fwd, bwd = v & vp & vn, v & vn & ~vp, v & vp & ~vn
        d[both] = .5 * (Pn[both] - Pp[both]); d[fwd] = Pn[fwd] - P[fwd]; d[bwd] = P[bwd] - Pp[bwd]
        return d
    N = np.cross(diff(0), diff(1))
    return N / np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-9)


def tri(vol, p):
    return map_coordinates(vol, p.T, order=1, mode="nearest")


def auc(pos, neg):
    if len(pos) < 50 or len(neg) < 50:
        return float("nan")
    v = np.concatenate([pos, neg]); r = v.argsort().argsort() + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


# ------------------------------------------------------------------------------------------------------------- WSM
def load_wsm(ckpt: str, villa: str, stub: str, device="cuda"):
    """Load WSM v3 exactly as villa atlas_surface/infer_volume.py::load_atlas_checkpoint (EMA, strict)."""
    for p in (stub, str(Path(villa) / "vesuvius" / "src"), str(Path(villa) / "dinovol")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import torch
    from vesuvius.neural_tracing.winding_models.atlas_surface.model import AtlasV9Model
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = dict(ck.get("cfg", {}))
    model = AtlasV9Model(init_backbone="none", pooled_phasor_grid=int(cfg.get("pooled_phasor_grid", 0)),
                         pooled_phasor_max_turns=float(cfg.get("pooled_phasor_max_turns", 0.55)),
                         vit_attention_mode=str(cfg.get("vit_attention_mode", "full")),
                         decoder_96_only=bool(cfg.get("decoder_96_only", False)),
                         ct_norm=str(cfg.get("ct_norm", "zscore"))).to(device)
    raw = ck.get("ema_model") if ck.get("ema_model") else ck.get("model", ck)
    model.load_state_dict({k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in raw.items()}, strict=True)
    if str(device).startswith("cuda") and bool(cfg.get("channels_last_3d", True)):
        model.enable_channels_last_3d()
    model.eval()
    return model


def wsm_tile(model, ct_u8, device="cuda"):
    """One 192^3 tile -> phi (phasor-refined, integer levels = sheets) and Q anisotropy (sean's phase confidence)."""
    import torch
    from vesuvius.neural_tracing.winding_models.atlas_surface.model import align_phase_circular_3d, eigendecomp_Q_3x3
    from vesuvius.neural_tracing.winding_models.triton_kernels import trilinear_upsample_3d
    with torch.no_grad():
        x = torch.from_numpy(np.ascontiguousarray(ct_u8))[None, None].to(device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")):
            out = model(x)
        if "phi_192" in out:
            phi = out["phi_192"].float()
        else:   # older heads: same alignment as villa infer_volume
            phi, _, _ = align_phase_circular_3d(trilinear_upsample_3d(out["phi_96"].float(), (SIDE,) * 3), out["band"].float().sigmoid())
        _, aniso, _, _ = eigendecomp_Q_3x3(out["Q"].float(), channel_dim=1)
    return phi[0, 0].cpu().numpy(), aniso[0].cpu().numpy()


# ------------------------------------------------------------------------------------------------------------ snap
def snap_tile(phi, aniso, ct, P0, N0):
    """Snap the nodes P0 (local tile coords) of one tile. Returns dict of per-node arrays (see module doc)."""
    g = np.stack(np.gradient(phi.astype(np.float32)), 0)
    phi0, a0 = tri(phi, P0), tri(aniso, P0)
    kr = np.round(phi0).astype(int)
    kstar = max(np.unique(kr), key=lambda k: (a0[kr == k] + 1e-6).sum())
    X = P0.copy()
    for _ in range(4):
        ph = tri(phi, X); gg = np.stack([tri(g[k], X) for k in range(3)], -1)
        stp = (ph - kstar)[:, None] * gg / np.maximum((gg ** 2).sum(-1, keepdims=True), 1e-6)
        ns = np.linalg.norm(stp, axis=-1, keepdims=True); stp = np.where(ns > 4, stp * 4 / np.maximum(ns, 1e-9), stp)
        X = np.clip(X - stp, 1, SIDE - 2)
    gX = np.stack([tri(g[k], X) for k in range(3)], -1); gn = np.linalg.norm(gX, axis=-1)
    move = np.linalg.norm(X - P0, axis=-1); switched = np.abs(phi0 - kstar) >= GATES["switch"]
    ok = ((np.abs(tri(phi, X) - kstar) < GATES["phase"]) & (tri(aniso, X) >= GATES["aniso"]) & (gn >= GATES["grad"])
          & (move <= GATES["move"]) & ~switched)
    nphi = gX / np.maximum(gn[:, None], 1e-9)
    nphi *= np.where((nphi * N0).sum(-1) < 0, -1.0, 1.0)[:, None]          # orient like the mesh normal
    Xf = np.where(ok[:, None], X, P0); Nf = np.where(ok[:, None], nphi, N0)
    prof0 = np.stack([tri(ct, P0 + t * N0) for t in OFFS], 1)
    prof1 = np.stack([tri(ct, Xf + t * Nf) for t in OFFS], 1)
    # air gap evidence per node and offset: half-way between sheets per WSM AND dark in CT (per-tile threshold)
    m = (prof1[ok] if ok.any() else prof1).mean(0); thr = m.min() + 0.4 * (m.max() - m.min())   # from good nodes only
    gapbits = np.zeros(len(P0), np.int32)
    for i, t in enumerate(OFFS):
        q = Xf + t * Nf
        dphi = np.abs(tri(phi, q) - kstar)                        # direction-free: half-way to the next sheet either side
        isgap = (dphi >= 0.35) & (dphi <= 0.65) & (tri(ct, q) < thr) & ok
        gapbits |= (isgap.astype(np.int32) << i)
    return dict(X=Xf, N=Nf, ok=ok, switched=switched, move=move.astype(np.float32), aniso=tri(aniso, X).astype(np.float32),
                kstar=np.full(len(P0), kstar, np.int16), prof0=prof0.astype(np.float16), prof1=prof1.astype(np.float16),
                gapbits=gapbits, gap_thr=float(thr))


# ---------------------------------------------------------------------------------------------- 3D label writer
class SparseLabels:
    """uint8 flags per voxel in 128^3 chunks: bit0 ink, bit1 sure-bg (sheet), bit2 sure-bg (air gap)."""

    def __init__(self, shape, ch=128):
        self.shape, self.ch, self.chunks = tuple(shape), ch, {}

    def add(self, vox: np.ndarray, flag: int):
        vox = vox[np.all((vox >= 0) & (vox < np.array(self.shape)), 1)]
        if not len(vox):
            return
        key = vox // self.ch; loc = vox - key * self.ch
        kid = (key[:, 0] * 1_000_000 + key[:, 1]) * 1_000_000 + key[:, 2]
        order = np.argsort(kid, kind="stable"); kid, loc, key = kid[order], loc[order], key[order]
        cut = np.flatnonzero(np.diff(kid)) + 1
        for a, b in zip(np.r_[0, cut], np.r_[cut, len(kid)]):
            k = tuple(int(v) for v in key[a])
            arr = self.chunks.get(k)
            if arr is None:
                arr = self.chunks[k] = np.zeros((self.ch,) * 3, np.uint8)
            l = loc[a:b]; arr[l[:, 0], l[:, 1], l[:, 2]] |= np.uint8(flag)

    def write(self, path: Path, attrs: dict):
        """OME-Zarr v2 (one level '0'), blosc-zstd chunks, classes: 0 ignore, 1 ink, 2 sure-bg sheet, 3 sure-bg air gap.
        A voxel claimed by ink AND background (any) -> 0 (ambiguous: trimmed)."""
        import numcodecs
        codec = numcodecs.Blosc(cname="zstd", clevel=5, shuffle=numcodecs.Blosc.BITSHUFFLE)
        lvl = path / "0"; lvl.mkdir(parents=True, exist_ok=True)
        (path / ".zgroup").write_text(json.dumps({"zarr_format": 2}))
        (lvl / ".zarray").write_text(json.dumps({"zarr_format": 2, "shape": list(self.shape), "chunks": [self.ch] * 3,
                                                 "dtype": "|u1", "compressor": codec.get_config(), "fill_value": 0,
                                                 "order": "C", "filters": None, "dimension_separator": "/"}, indent=1))
        counts = np.zeros(4, np.int64)
        for (cz, cy, cx), f in self.chunks.items():
            ink, bg, gap = (f & 1) > 0, (f & 2) > 0, (f & 4) > 0
            cls = np.zeros_like(f)
            cls[ink & ~bg & ~gap] = 1
            cls[~ink & bg] = 2
            cls[~ink & ~bg & gap] = 3
            counts += np.bincount(cls.ravel(), minlength=4)[:4]
            p = lvl / str(cz) / str(cy); p.mkdir(parents=True, exist_ok=True)
            (p / str(cx)).write_bytes(codec.encode(np.ascontiguousarray(cls)))
        attrs = dict(attrs, multiscales=[{"version": "0.4", "name": "phasesnap_labels",
                                          "axes": [{"name": a, "type": "space"} for a in "zyx"],
                                          "datasets": [{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1.0, 1.0, 1.0]}]}]}],
                     classes={"0": "ignore", "1": "ink", "2": "sure background (same sheet)", "3": "sure background (air gap)"},
                     voxel_counts={"ignore_in_written_chunks": int(counts[0]), "ink": int(counts[1]), "bg_sheet": int(counts[2]), "bg_air": int(counts[3])})
        (path / ".zattrs").write_text(json.dumps(attrs, indent=1))
        return {k: int(v) for k, v in zip(("ignore_in_chunks", "ink", "bg_sheet", "bg_air"), counts)}
