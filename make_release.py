"""Build the PhaseSnap results tables + headline numbers from the run's report.json files (no number is typed by hand).

  python make_release.py --run OUT --inventory inventory_27.json --readme-template README.template.md --out .
  -> RESULTS.md (per scroll + per segment), results.json, README.md (template placeholders {{...}} filled)
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

SHORT = {"PHerc0139": "PHerc. 0139", "PHerc0841": "PHerc. 0841", "PHerc0814": "PHerc. 0814", "PHerc0500P2": "PHerc. 500P2",
         "PHerc1667": "PHerc. 1667", "PHercParis4": "PHerc. Paris 4"}


def best_near(aucs, tmax=3):
    a = np.array(aucs[8 - tmax:8 + tmax + 1], float)
    return float(np.nanmax(a)) if np.isfinite(a).any() else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--inventory", required=True)
    ap.add_argument("--readme-template", default=""); ap.add_argument("--out", default=".")
    ap.add_argument("--extra", default="", help="JSON file with extra measured values for the template (e.g. the side check)")
    a = ap.parse_args()
    inv = json.loads(Path(a.inventory).read_text(encoding="utf-8"))
    rows, missing = [], []
    for it in inv:
        d = Path(a.run) / it["scroll"] / it["seg"]
        if not (d / "DONE").exists():
            missing.append(it["seg"]); continue
        r = json.loads((d / "report.json").read_text(encoding="utf-8"))
        rows.append(dict(scroll=it["scroll"], seg=it["seg"], sup_cm2=it["sup_cm2"], n=r["labelled_nodes_used"],
                         gap0=r["labels_in_gap"]["original"], gap1=r["labels_in_gap"]["phasesnap"],
                         ct0=r["mean_ct_at_surface"]["original"], ct1=r["mean_ct_at_surface"]["phasesnap"],
                         auc0=best_near(r["ct_only_ink_auc_by_t"]["original"]), auc1=best_near(r["ct_only_ink_auc_by_t"]["phasesnap"]),
                         band=r["ink_band"], band_data=r["ink_band_from_data"], cov=r["coverage_labelled_px"],
                         ok=r["nodes_ok"], sw=r["nodes_switched"], move=r["move_median_vox"], vox=r["voxels"], tiles=r["tiles"],
                         sec=r["seconds"], hyg=r["hygiene"]))
    W = lambda key, rs: float(np.average([x[key] for x in rs], weights=[x["n"] for x in rs]))
    A = lambda rs: float(np.average([x["cov"] for x in rs], weights=[x["sup_cm2"] for x in rs]))   # kept share, by labelled area
    scrolls = []
    for sc in SHORT:
        rs = [x for x in rows if x["scroll"] == sc]
        if not rs:
            continue
        scrolls.append(dict(scroll=sc, name=SHORT[sc], segs=len(rs), sup_cm2=round(sum(x["sup_cm2"] for x in rs), 1),
                            gap0=W("gap0", rs), gap1=W("gap1", rs), cov=A(rs),
                            ink_vox=sum(x["vox"]["ink"] for x in rs), bg_vox=sum(x["vox"]["bg_sheet"] for x in rs),
                            air_vox=sum(x["vox"]["bg_air"] for x in rs)))
    tot = dict(segs=len(rows), scrolls=len(scrolls), sup_cm2=round(sum(x["sup_cm2"] for x in rows), 1),
               gap0=W("gap0", rows), gap1=W("gap1", rows), cov=A(rows),
               ink_vox=sum(x["vox"]["ink"] for x in rows), bg_vox=sum(x["vox"]["bg_sheet"] for x in rows),
               air_vox=sum(x["vox"]["bg_air"] for x in rows), missing=missing)
    tot["ratio"] = tot["gap0"] / max(tot["gap1"], 1e-9)
    tot["segs_better"] = int(sum(x["gap1"] < x["gap0"] for x in rows))
    # CT-only ink separation over ALL segments (no selection by where PhaseSnap shows ink)
    tot["auc_segs_measurable"] = len(rows)
    tot["auc_segs_up"] = int(sum(x["auc1"] > x["auc0"] for x in rows))
    tot["auc_mean_change"] = float(np.mean([x["auc1"] - x["auc0"] for x in rows]))
    pct = lambda v: f"{100 * v:.1f}%"
    md = ["| Scroll | Segments | Labelled papyrus | Labels in the gap: team mesh -> PhaseSnap | Labels kept | Ink / sheet-bg / air-gap voxels |",
          "|---|---|---|---|---|---|"]
    for s in scrolls:
        md.append(f"| {s['name']} | {s['segs']} | {s['sup_cm2']} cm² | {pct(s['gap0'])} -> **{pct(s['gap1'])}** | {pct(s['cov'])} | "
                  f"{s['ink_vox'] / 1e6:.1f}M / {s['bg_vox'] / 1e6:.1f}M / {s['air_vox'] / 1e6:.1f}M |")
    md.append(f"| **All** | **{tot['segs']}** | **{tot['sup_cm2']} cm²** | **{pct(tot['gap0'])} -> {pct(tot['gap1'])}** | {pct(tot['cov'])} | "
              f"{tot['ink_vox'] / 1e6:.1f}M / {tot['bg_vox'] / 1e6:.1f}M / {tot['air_vox'] / 1e6:.1f}M |")
    seg_md = ["| Scroll | Segment | Labelled | In the gap (team -> PhaseSnap) | Bright scan at the surface | CT-only ink AUC (team -> PhaseSnap) | Ink band | Kept | Nodes switched |",
              "|---|---|---|---|---|---|---|---|---|"]
    for x in rows:
        auc = f"{x['auc0']:.3f} -> {x['auc1']:.3f}" if np.isfinite(x["auc0"]) and np.isfinite(x["auc1"]) else "n/a"
        seg_md.append(f"| {SHORT[x['scroll']]} | {x['seg']} | {x['sup_cm2']} cm² | {pct(x['gap0'])} -> {pct(x['gap1'])} | {x['ct0']} -> {x['ct1']} | "
                      f"{auc} | {x['band'][0]:+d}..{x['band'][1]:+d}{'' if x['band_data'] else ' (default)'} | {pct(x['cov'])} | {pct(x['sw'])} |")
    res = "## Per scroll\n\n" + "\n".join(md) + "\n\n## Per segment\n\n" + "\n".join(seg_md) + "\n"
    out = Path(a.out)
    (out / "RESULTS.md").write_text("# PhaseSnap results (generated from the run's report.json files)\n\n" + res, encoding="utf-8")
    (out / "results.json").write_text(json.dumps({"total": tot, "scrolls": scrolls, "segments": rows}, indent=1, default=float), encoding="utf-8")
    fill = {"N_SEGS": str(tot["segs"]), "N_SCROLLS": str(tot["scrolls"]), "SUP_CM2": str(tot["sup_cm2"]),
            "GAP0": pct(tot["gap0"]), "GAP1": pct(tot["gap1"]), "RATIO": f"{tot['ratio']:.1f}", "COV": pct(tot["cov"]),
            "SEGS_BETTER": str(tot["segs_better"]), "INK_VOX": f"{tot['ink_vox'] / 1e6:.1f}M", "BG_VOX": f"{tot['bg_vox'] / 1e6:.1f}M",
            "AIR_VOX": f"{tot['air_vox'] / 1e6:.1f}M", "AUC_UP": f"{tot['auc_segs_up']} of {tot['auc_segs_measurable']}",
            "SCROLL_TABLE": "\n".join(md), "SEGMENT_TABLE": "\n".join(seg_md),
            "RUN_HOURS": f"{sum(x['sec'] for x in rows) / 3600:.1f}",
            "ONPAP0": pct(1 - tot["gap0"]), "ONPAP1": pct(1 - tot["gap1"]),
            "TOTAL_VOX": f"about {round((tot['ink_vox'] + tot['bg_vox'] + tot['air_vox']) / 1e7) * 10} million", "DROPPED": pct(1 - tot["cov"]),
            "INK_CM2": f"{sum(x['ink_cm2'] for x in rows):.1f}" if all('ink_cm2' in x for x in rows) else "n/a"}
    for s in scrolls:
        fill[f"GAP0_{s['scroll']}"] = pct(s["gap0"]); fill[f"GAP1_{s['scroll']}"] = pct(s["gap1"])
        fill[f"SEGS_{s['scroll']}"] = str(s["segs"]); fill[f"SUP_{s['scroll']}"] = str(s["sup_cm2"])
    if a.extra:
        fill.update({k: str(v) for k, v in json.loads(Path(a.extra).read_text(encoding="utf-8")).items()})
    if a.readme_template:
        tdir = Path(a.readme_template).parent
        for tpl, dst in ((Path(a.readme_template), "README.md"), (tdir / "SUBMISSION.template.md", "SUBMISSION.md"),
                         (tdir / "HF_CARD.template.md", "HF_CARD.md")):
            if not tpl.exists():
                continue
            t = tpl.read_text(encoding="utf-8")
            left = set(re.findall(r"\{\{(\w+)\}\}", t)) - set(fill)
            if left:
                raise SystemExit(f"{tpl.name}: placeholders without a value: {sorted(left)}")
            for k, v in fill.items():
                t = t.replace("{{" + k + "}}", v)
            (out / dst).write_text(t, encoding="utf-8")
    print(json.dumps({k: v for k, v in tot.items() if k != "missing"}, default=float), "| missing:", missing, flush=True)


if __name__ == "__main__":
    main()
