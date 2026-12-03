"""
Test region-aware dark background: dark_region_mask, compute_dark_background,
background_correction and preprocess_for_processing with bg_region_mask.
"""
import sys
sys.path.insert(0, '.')
import numpy as np
from PIL import Image
from dualcellquant.core import (
    DARK_REGION_CHOICES, dark_region_mask, compute_dark_background,
    background_correction, preprocess_for_processing,
)

gray = np.full((4, 4), 20, np.uint8)
gray[:, :2] = 100
img = Image.fromarray(gray)
masks = np.zeros((4, 4), np.int32)
masks[:, :2] = 1

print("Test 1: dark_region_mask")
assert DARK_REGION_CHOICES == ["Whole image", "Outside Cellpose cells", "Inside Cellpose cells"]
assert dark_region_mask(masks, "Whole image") is None
assert dark_region_mask(None, "Inside Cellpose cells") is None
assert np.array_equal(dark_region_mask(masks, "Inside Cellpose cells"), masks > 0)
assert np.array_equal(dark_region_mask(masks, "Outside Cellpose cells"), masks == 0)
print("  OK")

inside = masks > 0
outside = masks == 0

print("Test 2: compute_dark_background")
assert compute_dark_background(img, "gray", 50, bg_region_mask=None) == 20.0
assert compute_dark_background(img, "gray", 50, bg_region_mask=inside) == 100.0
assert compute_dark_background(img, "gray", 50, bg_region_mask=outside) == 20.0
assert compute_dark_background(img, "gray", 50, bg_region_mask=np.zeros((4, 4), bool)) == 20.0
assert compute_dark_background(img, "gray", 50, bg_region_mask=np.ones((3, 3), bool)) == 20.0
print("  OK")

print("Test 3: background_correction gray")
arr = gray.astype(np.float32)
out = background_correction(arr, 50, True, mode="dark_subtract", dark_pct=50, bg_region_mask=inside)
assert np.all(out[:, :2] == 0) and np.all(out[:, 2:] == 0)
out = background_correction(arr, 50, True, mode="dark_subtract", dark_pct=50, bg_region_mask=None)
assert np.all(out[:, :2] == 80) and np.all(out[:, 2:] == 0)
print("  OK")

print("Test 4: background_correction RGB")
rgb = np.zeros((4, 4, 3), np.float32)
rgb[:, :, 0] = 100
rgb[:, :, 1] = arr
out = background_correction(rgb, 50, True, mode="dark_subtract", dark_pct=50, bg_region_mask=inside)
assert np.all(out[:, :, 0] == 0) and np.all(out[:, :, 1] == 0)
out = background_correction(rgb, 50, True, mode="dark_subtract", dark_pct=50, bg_region_mask=outside)
assert np.all(out[:, :, 0] == 0) and np.all(out[:, :2, 1] == 80) and np.all(out[:, 2:, 1] == 0)
print("  OK")

print("Test 5: preprocess_for_processing regression")
kw = dict(use_native_scale=True, bg_enable=True, bg_radius=50, bg_mode="dark_subtract", bg_dark_pct=50)
a = preprocess_for_processing(img, bg_region_mask=None, **kw)
b = preprocess_for_processing(img, **kw)
assert np.array_equal(a, b)
print("  OK")

print("Test 6: radial_profile_all_cells forwards bg_region_mask")
from dualcellquant.radial import radial_profile_all_cells
yy, xx = np.mgrid[:40, :40]
disc = (yy - 20) ** 2 + (xx - 20) ** 2 <= 8 ** 2
big = np.full((40, 40), 20, np.uint8)
big[disc] = 100
big_img = Image.fromarray(big)
big_masks = disc.astype(np.int32)
rp_args = (big_img, big_img, big_masks, 0, 0, 0, 100, 50, 50, True, 50, False, "none")
rp_kw = dict(bg_mode="dark_subtract", bg_dark_pct=50)
df_whole, _ = radial_profile_all_cells(*rp_args, bg_region_mask=None, **rp_kw)
df_inside, _ = radial_profile_all_cells(*rp_args, bg_region_mask=(big_masks > 0), **rp_kw)
diff = df_whole["mean_target"].iloc[0] - df_inside["mean_target"].iloc[0]
assert diff > 50, diff
df_default, _ = radial_profile_all_cells(*rp_args, **rp_kw)
assert df_default["mean_target"].equals(df_whole["mean_target"])
print("  OK")
