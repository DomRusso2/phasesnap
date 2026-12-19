"""Merge the per-segment PhaseSnap 3D labels of one scroll into ONE ready-to-train label volume (same frame: the label
scan's pyramid level the segments were read at). Classes as in each segment: 0 ignore, 1 ink, 2 sure background on the
sheet, 3 sure background in the air gap. Where segments disagree (ink in one, any background in another) -> 0.
Chunk by chunk (any scroll size fits in memory).

  python merge_volume_labels.py --run OUT --scroll PHerc0139 --out OUT/PHerc0139_labels3d_merged.zarr
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numcodecs
import numpy as np

import phasesnap_core as C


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--scroll", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    zarrs = sorted(p.parent.parent for p in (Path(a.run) / a.scroll).glob("*/labels3d.zarr/0/.zarray") if (p.parent.parent.parent / "DONE").exists())
    if not zarrs:
        raise SystemExit(f"no finished segments for {a.scroll}")
    shapes, frames, members, codecs, ch, by_key = set(), set(), [], {}, None, defaultdict(list)
    for z in zarrs:
        za = json.loads((z / "0" / ".zarray").read_text()); at = json.loads((z / ".zattrs").read_text())
        shapes.add(tuple(za["shape"])); frames.add(at["frame"]); members.append(at["phasesnap"])
        codecs[z] = numcodecs.get_codec(za["compressor"]); ch = za["chunks"][0]
        for f in (z / "0").glob("*/*/*"):
            by_key[(int(f.parent.parent.name), int(f.parent.name), int(f.name))].append((z, f))
    if len(shapes) != 1 or len(frames) != 1:
        raise SystemExit(f"segments of {a.scroll} are not in one frame: {shapes} {frames}")
    out = Path(a.out); lvl = out / "0"; lvl.mkdir(parents=True, exist_ok=True)
    S = C.SparseLabels(shapes.pop(), ch)
    codec = numcodecs.Blosc(cname="zstd", clevel=5, shuffle=numcodecs.Blosc.BITSHUFFLE)
    counts = np.zeros(4, np.int64)
    for key in sorted(by_key):
        flags = np.zeros((ch,) * 3, np.uint8)
        for z, f in by_key[key]:
            cls = np.frombuffer(codecs[z].decode(f.read_bytes()), np.uint8).reshape((ch,) * 3)
            flags[cls == 1] |= 1; flags[cls == 2] |= 2; flags[cls == 3] |= 4
        ink, bg, gap = (flags & 1) > 0, (flags & 2) > 0, (flags & 4) > 0
        cls = np.zeros_like(flags); cls[ink & ~bg & ~gap] = 1; cls[~ink & bg] = 2; cls[~ink & ~bg & gap] = 3
        counts += np.bincount(cls.ravel(), minlength=4)[:4]
        p = lvl / str(key[0]) / str(key[1]); p.mkdir(parents=True, exist_ok=True)
        (p / str(key[2])).write_bytes(codec.encode(np.ascontiguousarray(cls)))
    S.chunks = {}                                        # metadata via the same writer, no chunks rewritten
    S.write(out, {"frame": frames.pop(), "merged_from": members, "rule": "ink vs any background across segments -> 0"})
    at = json.loads((out / ".zattrs").read_text())
    at["voxel_counts"] = {k: int(v) for k, v in zip(("ignore_in_written_chunks", "ink", "bg_sheet", "bg_air"), counts)}
    (out / ".zattrs").write_text(json.dumps(at, indent=1))
    print(json.dumps({"scroll": a.scroll, "segments": len(zarrs), "chunks": len(by_key), "voxels": at["voxel_counts"]}), flush=True)


if __name__ == "__main__":
    main()
