"""
Test the pure ROI callback logic functions (no Gradio runtime needed).
"""
import sys
sys.path.insert(0, '.')
import numpy as np
import pandas as pd
from PIL import Image
from dualcellquant.ui_callbacks_roi import roi_labels_text, recompute_roi_preview, build_roi_and_quantify

print("Test 1: roi_labels_text formatting")
assert roi_labels_text([]) == "Selected cells: (none)"
assert roi_labels_text([1, 3]) == "Selected cells: 1, 3"
print("  OK")

H, W = 20, 20
masks = np.zeros((H, W), dtype=np.int32)
masks[2:6, 2:6] = 1
masks[10:14, 10:14] = 2
tgt_img = Image.fromarray((np.random.rand(H, W, 3) * 255).astype(np.uint8))
ref_img = Image.fromarray((np.random.rand(H, W, 3) * 255).astype(np.uint8))
tgt_mask = np.ones((H, W), dtype=bool)
ref_mask = np.ones((H, W), dtype=bool)

print("Test 2: recompute_roi_preview with a rectangle covering cell 1 only")
nx0, ny0, nx1, ny1, preview, text = recompute_roi_preview(tgt_img, masks, 1, 1, 7, 7)
assert (nx0, ny0, nx1, ny1) == (1, 1, 7, 7)
assert isinstance(preview, Image.Image)
assert text == "Selected cells: 1"
print("  OK")

print("Test 3: recompute_roi_preview with missing image/masks returns safe defaults")
nx0, ny0, nx1, ny1, preview, text = recompute_roi_preview(None, masks, 1, 1, 7, 7)
assert (nx0, ny0, nx1, ny1) == (0, 0, 0, 0)
assert preview is None
assert text == "Selected cells: (none)"
print("  OK")

print("Test 4: build_roi_and_quantify end-to-end on synthetic data")
result = build_roi_and_quantify(
    tgt_img, ref_img, masks, 1, 1, 7, 7,
    0.0, 100.0, 0,
    tgt_mask, ref_mask,
    "gray", "gray", 1.0, 1.0,
    False, "rolling", 50, 5.0, False, "min-max",
    None, None, 1e-6,
)
assert len(result) == 8
tar_ov, ref_ov, tiff_path, quant_df, quant_csv, tgt_on, ref_on, ratio_img = result
assert list(quant_df["label"]) == [1]
assert tiff_path is not None
print("  OK")

print("Test 5: build_roi_and_quantify with a rectangle overlapping no cells")
result2 = build_roi_and_quantify(
    tgt_img, ref_img, masks, 16, 0, 20, 3,
    0.0, 100.0, 0,
    tgt_mask, ref_mask,
    "gray", "gray", 1.0, 1.0,
    False, "rolling", 50, 5.0, False, "min-max",
    None, None, 1e-6,
)
tar_ov2, ref_ov2, tiff_path2, quant_df2, quant_csv2, tgt_on2, ref_on2, ratio_img2 = result2
assert quant_df2.empty
print("  OK")

print("Test 6: build_roi_and_quantify with masks=None returns safe defaults")
result3 = build_roi_and_quantify(
    tgt_img, ref_img, None, 1, 1, 7, 7,
    0.0, 100.0, 0,
    tgt_mask, ref_mask,
    "gray", "gray", 1.0, 1.0,
    False, "rolling", 50, 5.0, False, "min-max",
    None, None, 1e-6,
)
assert result3[3].empty
print("  OK")

print("\nAll ROI callback logic tests passed")
