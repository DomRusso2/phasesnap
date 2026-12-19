"""Minimal pure-PyTorch stand-in for the compiled `vc_reader` package (no Windows wheel exists; it needs a C++/CMake build).
WSM v3 (atlas_surface/model.py) uses vc_reader ONLY for CT normalisation. This stub reproduces exactly the semantics of
vc_reader/src/cpp/transforms/cpu/normalization.hpp::normalize_crop for the modes the model can request:
  - zscore, nonzero=True  : mean + POPULATION std (ddof=0) over the NON-ZERO voxels of each crop, in float64;
                            out = (v - mean) / max(std, eps) for non-zero voxels; zero voxels stay 0.
  - zscore, nonzero=False : the same over all voxels.
WSM v3's checkpoint cfg says ct_norm = 'zscore_nonzero' (checked 12-18). Robust / masked modes raise (not needed).
"""
