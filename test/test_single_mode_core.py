"""
Single mode (no Reference) in core: run_segmentation, build_selection_mask and
integrate_and_quantify accept reference_img / ref_mask = None.
"""
import sys
sys.path.insert(0, '.')
import numpy as np
import pandas as pd
from PIL import Image
import dualcellquant.core as core
from dualcellquant.core import build_selection_mask, integrate_and_quantify

rng = np.random.default_rng(0)
H, W = 20, 20
masks = np.zeros((H, W), np.int32)
masks[2:8, 2:8] = 1
masks[11:17, 11:17] = 2
t = masks > 0
t[2, 2] = False
tgt_img = Image.fromarray(rng.integers(1, 250, (H, W, 3), dtype=np.uint8))
roi_labels = np.zeros((H, W), np.int32)
roi_labels[1:9, 1:9] = 1
roi_labels[10:18, 10:18] = 2
roi_mask = roi_labels > 0

print("Test 1: build_selection_mask with ref_mask=None")
assert np.array_equal(build_selection_mask(masks, t, None), t)
assert np.array_equal(build_selection_mask(masks, t, None, roi_mask, roi_labels),
                      build_selection_mask(masks, t, np.ones_like(t), roi_mask, roi_labels))
print("  OK")

print("Test 2: integrate_and_quantify Single")
args = ("gray", "gray", 1.0, 1.0, False, 50, False, "min-max")
out = integrate_and_quantify(tgt_img, None, masks, t, None, *args)
assert len(out) == 8
ov_t, ov_r, tiff, df, csv, t_on, r_on, ratio = out
assert ov_r is None and r_on is None and ratio is None
assert not [c for c in df.columns if "reference" in c or "ratio" in c]
assert {"label", "area_and_px", "mean_target_on_mask", "mean_target_whole"} <= set(df.columns)
assert list(pd.read_csv(csv).columns) == list(df.columns)
print("  OK")

print("Test 3: Single target values equal Dual baseline with all-true ref_mask")
dual_df = integrate_and_quantify(tgt_img, tgt_img, masks, t, np.ones_like(t), *args)[3]
for c in df.columns:
    np.testing.assert_allclose(df[c].to_numpy(float), dual_df[c].to_numpy(float))
print("  OK")

print("Test 4: mismatched None raises ValueError")
for a in [(tgt_img, None, masks, t, np.ones_like(t)), (tgt_img, tgt_img, masks, t, None)]:
    try:
        integrate_and_quantify(*a, *args)
        assert False, "expected ValueError"
    except ValueError:
        pass
print("  OK")

print("Test 5: run_segmentation with reference_img=None segments on Target")
class _M:
    def eval(self, img, **kw):
        m = np.zeros(img.shape[:2], np.int32); m[5:10, 5:10] = 1
        return m, None, None
core.get_model = lambda use_gpu=False: _M()
_, _, _, m = core.run_segmentation(tgt_img, None, "reference", "gray", 0, 0.4, 0.0, False, drop_edge_cells=False)
assert m.max() == 1
print("  OK")
