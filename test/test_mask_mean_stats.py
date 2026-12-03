"""
Test mask_mean_stats / format_mask_mean_stats: raw mean intensity inside and
outside a mask, shown under the Step-by-step overlays.
"""
import sys
sys.path.insert(0, '.')
import numpy as np
from PIL import Image
from dualcellquant.core import (
    mask_mean_stats, format_mask_mean_stats,
    array_mask_mean_stats, format_mean_text, format_array_mask_mean_stats,
)

g = np.zeros((4, 4), dtype=np.uint16)
g[:2, :] = 1000
g[2:, :] = 10
img16 = Image.fromarray(g)
m = np.zeros((4, 4), bool)
m[:2, :] = True

print("Test 1: native 16-bit in/out means")
assert mask_mean_stats(img16, "gray", m) == (1000.0, 10.0)
print("  OK")

print("Test 2: empty / full mask -> None side, n/a text")
assert mask_mean_stats(img16, "gray", np.zeros((4, 4), bool)) == (None, 505.0)
assert mask_mean_stats(img16, "gray", np.ones((4, 4), bool)) == (505.0, None)
assert format_mask_mean_stats(img16, "gray", np.ones((4, 4), bool)) == "Mean — in mask: 505 / outside: n/a"
print("  OK")

print("Test 3: RGB channel selection")
rgb = np.zeros((4, 4, 3), np.uint8)
rgb[..., 0] = 200
rgb[..., 1] = 50
img_rgb = Image.fromarray(rgb)
assert mask_mean_stats(img_rgb, "R", m) == (200.0, 200.0)
assert mask_mean_stats(img_rgb, "G", m) == (50.0, 50.0)
print("  OK")

print("Test 4: int label mask coerced; shape mismatch; None inputs")
lab = np.zeros((4, 4), np.int32)
lab[:2, :] = 7
assert mask_mean_stats(img16, "gray", lab) == (1000.0, 10.0)
assert mask_mean_stats(img16, "gray", np.ones((3, 3), bool)) == (None, None)
assert format_mask_mean_stats(None, "gray", m) == ""
assert format_mask_mean_stats(img16, "gray", None) == ""
assert format_mask_mean_stats(img16, "gray", m) == "Mean — in mask: 1000 / outside: 10"
print("  OK")

print("Test 5: processed (float, negative) arrays")
z = np.array([[-1.5, 2.0]], np.float32)
zm = np.array([[True, False]])
assert array_mask_mean_stats(z, "gray", zm) == (-1.5, 2.0)
assert format_array_mask_mean_stats(z, "gray", zm) == "Mean — in mask: -1.5 / outside: 2"
assert format_array_mask_mean_stats(None, "gray", m) == ""
assert format_array_mask_mean_stats(z, "gray", None) == ""
assert array_mask_mean_stats(z, "gray", np.ones((3, 3), bool)) == (None, None)
assert format_mean_text(None, None) == "Mean — in mask: n/a / outside: n/a"
zrgb = np.zeros((1, 2, 3), np.float32)
zrgb[..., 1] = [[3.0, 5.0]]
assert array_mask_mean_stats(zrgb, "G", zm) == (3.0, 5.0)
print("  OK")
