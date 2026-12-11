"""
Single mode (no Reference) in radial profiles and radial plots.
"""
import sys
sys.path.insert(0, '.')
import numpy as np
from PIL import Image
from dualcellquant.radial import (
    radial_profile_analysis, radial_profile_analysis_px,
    radial_profile_single, radial_profile_all_cells,
)
from dualcellquant.visualization import plot_radial_profile_with_peaks

rng = np.random.default_rng(0)
H, W = 20, 20
masks = np.zeros((H, W), np.int32)
masks[2:8, 2:8] = 1
masks[11:17, 11:17] = 2
tgt_img = Image.fromarray(rng.integers(1, 250, (H, W, 3), dtype=np.uint8))
ref_img = Image.fromarray(rng.integers(1, 250, (H, W, 3), dtype=np.uint8))

NOREF = lambda df: not [c for c in df.columns if "reference" in c or "ratio" in c]
common = dict(pp_bg_enable=False, pp_bg_radius=50, pp_norm_enable=False, pp_norm_method="min-max")

print("Test 1: radial_profile_analysis Single")
df, csv, plot = radial_profile_analysis(tgt_img, None, masks, "gray", "gray", 0, 150, 10, 5, **common)
assert NOREF(df) and "mean_target" in df.columns and isinstance(plot, Image.Image)
dual = radial_profile_analysis(tgt_img, tgt_img, masks, "gray", "gray", 0, 150, 10, 5, **common)[0]
np.testing.assert_allclose(df["mean_target"], dual["mean_target"])
for c in df.columns:
    np.testing.assert_allclose(df[c].to_numpy(float), dual[c].to_numpy(float))
print("  OK")

print("Test 2: radial_profile_analysis_px Single")
dfp, _, pp = radial_profile_analysis_px(tgt_img, None, masks, "gray", "gray", 0, 10, 2, 1, **common)
assert NOREF(dfp) and isinstance(pp, Image.Image)
print("  OK")

print("Test 3: radial_profile_single Single")
df1, _, p1 = radial_profile_single(tgt_img, None, masks, 1, "gray", "gray", 0, 150, 10, 5, **common)
assert NOREF(df1) and isinstance(p1, Image.Image)
d1 = radial_profile_single(tgt_img, tgt_img, masks, 1, "gray", "gray", 0, 150, 10, 5, **common)[0]
for c in df1.columns:
    np.testing.assert_allclose(df1[c].to_numpy(float), d1[c].to_numpy(float))
print("  OK")

print("Test 4: radial_profile_all_cells Single")
dfa, _ = radial_profile_all_cells(tgt_img, None, masks, "gray", "gray", 0, 150, 10, 5, **common)
assert NOREF(dfa) and set(dfa["label"]) == {1, 2}
da = radial_profile_all_cells(tgt_img, tgt_img, masks, "gray", "gray", 0, 150, 10, 5, **common)[0]
for c in dfa.columns:
    np.testing.assert_allclose(dfa[c].to_numpy(float), da[c].to_numpy(float))
print("  OK")

print("Test 5: Dual output keeps its columns (preprocessing on)")
pre = dict(pp_bg_enable=True, pp_bg_radius=5, pp_norm_enable=True, pp_norm_method="min-max")
dd = radial_profile_all_cells(tgt_img, ref_img, masks, "gray", "gray", 0, 150, 10, 5, **pre)[0]
assert {"mean_reference", "mean_ratio_T_over_R", "count_ratio_px"} <= set(dd.columns)
print("  OK")

print("Test 6: plot_radial_profile_with_peaks on Single df")
for flt in ("All", 1):
    for ratio in (True, False):
        for eb in (True, False):
            img = plot_radial_profile_with_peaks(dfa, None, flt, show_ratio=ratio, show_errorbars=eb)
            assert isinstance(img, Image.Image)
assert isinstance(plot_radial_profile_with_peaks(da, None, "All", show_ratio=True), Image.Image)
print("  OK")
