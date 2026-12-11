"""Test mode helpers and ROI helpers without a Reference (Single mode)."""
import sys
sys.path.insert(0, '.')
import numpy as np
from PIL import Image
from dualcellquant.mode import SINGLE, DUAL, MODE_CHOICES, DEFAULT_MODE, is_single, effective_reference
from dualcellquant.ui_callbacks_roi import recompute_roi_preview, build_roi_and_quantify

H, W = 20, 20
masks = np.zeros((H, W), dtype=np.int32)
masks[2:6, 2:6] = 1
masks[10:14, 10:14] = 2
tgt_img = Image.fromarray((np.random.rand(H, W, 3) * 255).astype(np.uint8))
ref_img = Image.fromarray((np.random.rand(H, W, 3) * 255).astype(np.uint8))
tgt_mask = np.ones((H, W), dtype=bool)

print("Test 1: mode helpers")
assert MODE_CHOICES == ["Single", "Dual"] and DEFAULT_MODE == "Dual"
assert SINGLE == "Single" and DUAL == "Dual"
assert is_single("Single") and not is_single("Dual") and not is_single(None)
assert effective_reference("Single", ref_img) is None
assert effective_reference("Dual", ref_img) is ref_img
print("  OK")

print("Test 2: recompute_roi_preview without Reference")
nx0, ny0, nx1, ny1, tp, rp, text = recompute_roi_preview(tgt_img, None, masks, 1, 1, 7, 7)
assert isinstance(tp, Image.Image) and rp is None and text == "Selected cells: 1"
print("  OK")

print("Test 3: build_roi_and_quantify without Reference")
res = build_roi_and_quantify(
    tgt_img, None, masks, 1, 1, 7, 7,
    0.0, 100.0, 0,
    tgt_mask, None,
    "gray", "gray", 1.0, 1.0,
    False, "rolling", 50, 5.0, False, "min-max",
    None, None, 1e-6,
)
tar_ov, ref_ov, tiff, df, csv, tgt_on, ref_on, ratio = res
assert list(df["label"]) == [1]
assert not any("reference" in c.lower() or "ratio" in c.lower() for c in df.columns), list(df.columns)
assert ref_ov is None and ref_on is None and ratio is None
assert tiff is not None
print("  OK")

print("Test 4: Dual with missing ref_mask still returns empty")
res = build_roi_and_quantify(
    tgt_img, ref_img, masks, 1, 1, 7, 7, 0.0, 100.0, 0, tgt_mask, None,
    "gray", "gray", 1.0, 1.0, False, "rolling", 50, 5.0, False, "min-max", None, None, 1e-6,
)
assert res[3].empty
print("  OK")
