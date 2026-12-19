"""PhaseSnap dry-check (CPU, no GPU): for every segment of an inventory, before the long run:
resolve the label set / scan / native mesh, download the mesh into the run's own input folder (reused by the run),
read the label canvas shape from the zarr metadata, ASSERT canvas == mesh grid x F, read the scan level header
(dtype, compressor, shape) and check that the mesh lies inside that level.
  python phasesnap_dryrun.py --inventory inventory_27.json --out OUT
"""
import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np
import tifffile

import phasesnap_core as C
from phasesnap_run import TARGET_UM


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--inventory", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); rows = []; bad = 0
    for item in json.loads(Path(a.inventory).read_text(encoding="utf-8")):
        r = {"scroll": item["scroll"], "seg": item["seg"]}
        try:
            info = C.resolve_segment(item["scroll"], item["seg"])
            level = max(0, int(round(np.log2(TARGET_UM / info["label_um"]))))
            inp = out / item["scroll"] / item["seg"] / "input"
            C.s3_get_tree(info["mesh_prefix"], inp / "mesh")
            meta = json.loads((inp / "mesh" / "meta.json").read_text(encoding="utf-8"))
            F = int(round(1.0 / float(meta["scale"][0])))
            x = tifffile.imread(str(inp / "mesh" / "x.tif")); y = tifffile.imread(str(inp / "mesh" / "y.tif")); z = tifffile.imread(str(inp / "mesh" / "z.tif"))
            v = (x > 0) & (y > 0) & (z > 0)
            canv = {}
            for zname in ("inklabels.zarr", "supervision.zarr"):
                zj = json.loads(urllib.request.urlopen(C.S3 + info["label_prefix"] + zname + "/0/zarr.json", timeout=60).read())
                canv[zname] = tuple(zj["shape"])
            za = json.loads(urllib.request.urlopen(info["volume_url"] + f"/{level}/.zarray", timeout=60).read())
            div = 2.0 ** level
            P = np.stack([z[v], y[v], x[v]], -1) / div
            inside = float(np.all((P >= 0) & (P < np.array(za["shape"]) - 1), 1).mean())
            fit = canv["inklabels.zarr"] == (v.shape[0] * F, v.shape[1] * F) == canv["supervision.zarr"]
            r.update(label_set=info["label_set"], label_date=info["label_date"], mesh=info["mesh"], volume=info["volume"],
                     level=level, grid=list(v.shape), F=F, canvas=list(canv["inklabels.zarr"]), canvas_fits=bool(fit),
                     scan_dtype=za["dtype"], scan_compressor=za.get("compressor"), scan_level_shape=za["shape"],
                     mesh_valid=round(float(v.mean()), 3), mesh_inside_scan=round(inside, 4),
                     ok=bool(fit and za["dtype"] == "|u1" and inside > 0.95))
        except Exception as e:
            r.update(ok=False, error=repr(e))
        bad += 0 if r["ok"] else 1
        rows.append(r)
        print(f"{'OK ' if r['ok'] else 'BAD'} {r['scroll']:<12} {r['seg'][:38]:<38} level {r.get('level')} grid {r.get('grid')} canvas fits "
              f"{r.get('canvas_fits')} scan {r.get('scan_dtype')}/{r.get('scan_compressor')} inside {r.get('mesh_inside_scan')} {r.get('error', '')}", flush=True)
    (out / "DRYRUN.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"DRY-CHECK: {len(rows) - bad} ok, {bad} bad", flush=True)


if __name__ == "__main__":
    main()
