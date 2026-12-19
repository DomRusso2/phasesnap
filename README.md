# PhaseSnap: Ready-to-Train 3D Ink Labels, Snapped to Their Winding

**A ready-to-train kit of 3D ink labels for all 27 ink-labelled segments of the open-data bucket** (6 scrolls, 123.6 cm² of labelled papyrus, about 540 million labelled voxels), snapped onto their own winding in 3D with the phase field of the [Winding Surface Model v3](https://huggingface.co/scrollprize/winding_surface_model_v3).

Ink labels are drawn in 2D and reach the volume through segment meshes that do not always follow the sheet. Measured in the CT on the same labels, **38.6%** sit in the dark air gap between windings on the team meshes and **15.4%** on PhaseSnap: **2.5x fewer labels in the air.**

**Dataset:** [huggingface.co/datasets/domenicor046/phasesnap](https://huggingface.co/datasets/domenicor046/phasesnap) · **Code (MIT):** this repository · **3D Ink Prize compatible**

![A raw CT slice across the wraps of PHerc. 0841. Red: the team mesh, in the air gap. Green: PhaseSnap, on the papyrus.](figures/winding.png)

*A raw CT slice across the wraps of PHerc. 0841. **Red:** the team mesh, running through the air gap under the sheet. **Green:** PhaseSnap, sitting on the papyrus winding the letters were written on.*

## Why PhaseSnap

- **Labels on the papyrus, not in the air.** 38.6% -> **15.4%** of the label points in the air gap, better on **27 of 27** segments. A label floating in the air is a label on air, not on ink.
- **One label, one winding.** Each kept label is assigned to its winding by the winding model and written on the inner, inked face of that winding, ready for losses pooled within the winding.
- **Built for 3D ink models.** Every voxel is **ink**, **sure background on the sheet**, **sure background in the air gap** (dense negatives right next to the letters) or **ignore**. One merged volume per scroll plus a PyTorch loader: train on day one.
- **A clean baseline.** Each label canvas is checked against its mesh at the correct scale, the 2D-to-3D mapping follows the sheet instead of interpolating across the gap, and ambiguous labels (sheet switches, half-way points, specks, conflicts) are trimmed to ignore. Nothing is flipped.
- **Drop-in meshes.** PhaseSnap surfaces keep the exact grid of the team meshes: every existing label canvas, renderer and VC3D workflow keeps working.
- **3D Ink Prize compatible.** Nothing in PhaseSnap is trained, every label comes from a non-Grand-Prize scroll (nothing from the reserved top third), and the team has cleared WSM v3 for the 3D Ink Prize.

## Results

| Scroll | Segments | Labelled papyrus | Labels in the gap: team mesh -> PhaseSnap | Labels kept | Ink / sheet-bg / air-gap voxels |
|---|---|---|---|---|---|
| PHerc. 0139 | 8 | 6.8 cm² | 30.0% -> **10.6%** | 90.1% | 7.1M / 14.2M / 16.4M |
| PHerc. 0841 | 3 | 3.4 cm² | 39.9% -> **23.8%** | 65.6% | 2.1M / 5.7M / 5.8M |
| PHerc. 0814 | 1 | 0.5 cm² | 28.5% -> **24.9%** | 90.7% | 0.5M / 1.2M / 1.3M |
| PHerc. 500P2 | 1 | 2.2 cm² | 41.9% -> **30.4%** | 80.6% | 1.6M / 5.7M / 6.8M |
| PHerc. 1667 | 6 | 28.7 cm² | 41.1% -> **13.1%** | 67.0% | 16.9M / 51.2M / 44.8M |
| PHerc. Paris 4 | 8 | 82.0 cm² | 38.5% -> **15.7%** | 71.7% | 52.7M / 153.5M / 148.5M |
| **All** | **27** | **123.6 cm²** | **38.6% -> 15.4%** | 71.7% | 80.9M / 231.5M / 223.7M |

*Labels in the gap*: share of label points where the CT at the surface (team mesh or PhaseSnap) lies in the inter-sheet gap (below gap + 0.4 x (peak - gap) of the team mesh's own CT profile), a model-free test of whether a label sits on papyrus. Both values use the same points, the kept labels. *Labels kept*: share of labelled pixels confirmed by the phase field; the rest is ignore.

<details><summary>Every segment</summary>

| Scroll | Segment | Labelled | In the gap (team -> PhaseSnap) | Bright scan at the surface | CT-only ink AUC at the label (team mesh -> PhaseSnap) | Label depth | Kept | Nodes switched |
|---|---|---|---|---|---|---|---|---|
| PHerc. 0814 | 20260226000000-46527_2um_try2 | 0.54 cm² | 28.5% -> 24.9% | 105.2 -> 109.5 | 0.451 -> 0.527 | 2 | 90.7% | 3.2% |
| PHerc. 500P2 | 20250825181859--1 | 2.22 cm² | 41.9% -> 30.4% | 87.3 -> 94.2 | 0.517 -> 0.534 | 1 | 80.6% | 9.2% |
| PHerc. Paris 4 | 20231031143852 | 4.27 cm² | 47.1% -> 12.6% | 80.1 -> 106.2 | 0.513 -> 0.544 | 2 | 77.4% | 8.7% |
| PHerc. 1667 | 20251208130119-w028_20251208130119156_flatboi | 1.15 cm² | 40.8% -> 15.9% | 85.9 -> 108.2 | 0.556 -> 0.566 | 1 | 73.4% | 2.0% |
| PHerc. 0841 | 20260220214732-auto_grown_20260220144552896 | 0.86 cm² | 40.2% -> 27.7% | 94.1 -> 104.9 | 0.521 -> 0.550 | 2 | 76.1% | 17.8% |
| PHerc. 0139 | 20260112000000-w043_2026011217 | 0.4 cm² | 29.5% -> 5.2% | 91.1 -> 113.4 | 0.539 -> 0.552 | 1 | 68.2% | 0.6% |
| PHerc. 0139 | 20260108000000-w041_2026010816 | 0.48 cm² | 26.9% -> 8.4% | 88.8 -> 105.3 | 0.542 -> 0.550 | 1 | 91.6% | 3.7% |
| PHerc. 0139 | 20260126000000-w045_2026012619 | 0.5 cm² | 24.7% -> 7.7% | 95.5 -> 113.2 | 0.548 -> 0.612 | 1 | 84.7% | 6.2% |
| PHerc. 0139 | 20260302000000-w039_2026030210 | 0.5 cm² | 27.9% -> 10.7% | 91.7 -> 105.7 | 0.519 -> 0.512 | 1 | 93.4% | 0.9% |
| PHerc. 0139 | 20250108000005-w030_2025010818 | 0.7 cm² | 32.4% -> 9.1% | 85.0 -> 107.0 | 0.535 -> 0.552 | 1 | 96.5% | 0.3% |
| PHerc. 0139 | 20260317000000-w035_2026031718 | 0.93 cm² | 41.6% -> 14.0% | 79.0 -> 103.3 | 0.548 -> 0.595 | 1 | 96.1% | 1.2% |
| PHerc. 0841 | 20260221022814-auto_grown_20260220174252405 | 1.12 cm² | 41.5% -> 24.8% | 88.6 -> 102.3 | 0.492 -> 0.495 | 2 | 56.7% | 16.0% |
| PHerc. 0841 | 20260220213127-w00 | 1.41 cm² | 38.5% -> 20.5% | 93.0 -> 108.7 | 0.509 -> 0.527 | 2 | 66.2% | 23.7% |
| PHerc. 0139 | 20250831000000-w040_2025083102 | 1.42 cm² | 31.0% -> 12.4% | 88.0 -> 104.9 | 0.483 -> 0.532 | 1 | 89.4% | 6.0% |
| PHerc. 1667 | 20251212185248-w029_20251212185248662_flatboi | 1.46 cm² | 36.7% -> 15.0% | 91.9 -> 111.6 | 0.545 -> 0.567 | 1 | 77.8% | 1.8% |
| PHerc. 0139 | 20260115000000-w044_2026011522 | 1.82 cm² | 25.0% -> 10.1% | 96.0 -> 109.4 | 0.508 -> 0.517 | 1 | 90.1% | 0.8% |
| PHerc. 1667 | 20251223230000-w031_2025122323_flatboi | 2.96 cm² | 35.1% -> 17.1% | 90.6 -> 107.5 | 0.534 -> 0.583 | 1 | 84.8% | 3.0% |
| PHerc. 1667 | 20240304141531-w013_20240304141531_flatboi | 3.08 cm² | 39.9% -> 14.4% | 83.9 -> 106.7 | 0.554 -> 0.573 | 1 | 70.9% | 1.0% |
| PHerc. Paris 4 | 20230929220926 | 4.82 cm² | 45.4% -> 17.4% | 78.1 -> 97.0 | 0.533 -> 0.550 | 2 | 76.5% | 8.8% |
| PHerc. Paris 4 | 20231016151002 | 5.33 cm² | 47.3% -> 13.7% | 77.4 -> 101.0 | 0.553 -> 0.536 | 2 | 53.5% | 18.7% |
| PHerc. 1667 | 20240304161941-w023_20240304161941_flatboi | 5.5 cm² | 40.0% -> 12.9% | 86.3 -> 110.3 | 0.545 -> 0.563 | 1 | 64.3% | 10.1% |
| PHerc. Paris 4 | 20231106155351 | 5.67 cm² | 47.1% -> 19.0% | 83.4 -> 104.9 | 0.535 -> 0.565 | 2 | 80.8% | 12.5% |
| PHerc. Paris 4 | 20230702185753 | 7.6 cm² | 34.7% -> 16.1% | 88.7 -> 102.4 | 0.520 -> 0.544 | 2 | 65.2% | 10.0% |
| PHerc. Paris 4 | 20231210121321 | 10.18 cm² | 32.9% -> 15.2% | 89.8 -> 103.2 | 0.508 -> 0.534 | 2 | 83.6% | 6.0% |
| PHerc. 1667 | 20240304144031-w018_20240304144031_flatboi | 14.55 cm² | 44.0% -> 11.4% | 83.1 -> 112.6 | 0.519 -> 0.552 | 1 | 61.9% | 15.1% |
| PHerc. Paris 4 | 20231007101619 | 14.71 cm² | 46.4% -> 16.4% | 78.0 -> 97.8 | 0.524 -> 0.541 | 2 | 69.7% | 17.1% |
| PHerc. Paris 4 | 20231012184424 | 29.4 cm² | 31.9% -> 15.2% | 90.9 -> 103.6 | 0.511 -> 0.529 | 2 | 70.2% | 20.1% |

</details>

![The scan under the same human ink labels on PHerc. 0139 and PHerc. Paris 4: dark air gap on the team mesh, continuous papyrus fibres on PhaseSnap.](figures/letters.png)

*The scan under the same human ink labels (magenta), PHerc. 0139 and PHerc. Paris 4. On the team mesh the letters sit in dark air gap; on PhaseSnap they sit on continuous papyrus fibres.*

## The dataset

| Per segment (`<scroll>/<segment>/`) | |
|---|---|
| `labels3d.zarr` | 3D labels, OME-Zarr v2, uint8, 128³ chunks, in the label scan's ~9 µm pyramid level (frame URL in `.zattrs`): 0 ignore, 1 ink, 2 sure background (sheet), 3 sure background (air gap) |
| `<mesh>_phasesnap.tifxyz` | the PhaseSnap surface on the team mesh's grid (the team's 2D label canvases apply 1:1) |
| `qc_ok / qc_switched / qc_move / qc_aniso .tif` | per node: confirmed by the phase field, sheet switch, move (voxels), Q anisotropy |
| `report.json` | every number for the segment |

Plus `<scroll>_labels3d_merged.zarr`: one ready-to-train volume per scroll.

```python
from load_labels3d import PhaseSnapCrops
ds = PhaseSnapCrops("PHerc0139_labels3d_merged.zarr", crop=128)
ct, lab = ds[0]      # CT crop (1,128,128,128) in [0,1] from the label volume's own frame, labels in {0,1,2,3}
```

## How it works

For each segment, the scan around the labelled surface is read at ~9 µm in 192³ tiles and WSM v3 predicts its phase field and Q tensor. In each tile the target winding is the integer phase level carried by most of the mesh, weighted by Q anisotropy (the model's own confidence). Every mesh node then moves along the phase gradient onto that level set, and is kept only when phase, anisotropy and gradient all confirm it; nodes on another winding are never moved and their labels become ignore. That level is the middle of the sheet. Ink sits on the face towards the scroll centre, so `phasesnap_place.py` writes ink and same-sheet background there, 3 voxels thick: the inner side comes from the mesh's centre of curvature, and the depth is one value per scroll (1 or 2 voxels from the middle), set by the raw scan's own ink contrast. Air-gap voxels are points the phase field puts half-way between windings that are also dark in the scan.

## Reproduce

```bash
git clone https://github.com/ScrollPrize/villa                          # WSM v3 model code
hf download scrollprize/winding_surface_model_v3 --local-dir wsm_v3      # weights (not redistributed here)
python phasesnap_dryrun.py --inventory inventory_27.json --out OUT       # CPU check of every segment
python phasesnap_run.py all --inventory inventory_27.json --out OUT --villa villa --wsm-ckpt wsm_v3/winding_surface_model_v3.pt
python phasesnap_place.py --run OUT                                      # labels on the inked face (CPU)
python merge_volume_labels.py --run OUT --scroll PHerc0139 --out OUT/PHerc0139_labels3d_merged.zarr
```

`phasesnap_run.py segment --scroll ... --segment ...` runs any single segment with ink labels. One NVIDIA GPU; `vc_reader_stub` is a pure-PyTorch port of the CT normalisation WSM v3 uses, so it also runs on Windows.

## Credits and license

Author: Domenico Russo.

Phase field and Q tensor: Winding Surface Model v3 by sean and the Vesuvius Challenge team. Ink labels and scans: Vesuvius Challenge open data. Code: MIT. 3D labels and meshes: CC BY-NC 4.0, like the labels they are built from.
