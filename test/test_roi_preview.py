"""
Test build_roi_preview: rectangle + selected-cell highlight overlay.
"""
import sys
sys.path.insert(0, '.')
import numpy as np
from PIL import Image
from dualcellquant.visualization import build_roi_preview

H, W = 20, 20
masks = np.zeros((H, W), dtype=np.int32)
masks[2:6, 2:6] = 1
masks[10:14, 10:14] = 2
tgt_img = Image.fromarray((np.random.rand(H, W, 3) * 255).astype(np.uint8))

print("Test 1: normal case with one selected cell and a rectangle")
rect_bool = np.zeros((H, W), dtype=bool)
rect_bool[1:7, 1:7] = True
preview = build_roi_preview(tgt_img, masks, [1], rect_bool)
assert isinstance(preview, Image.Image)
assert preview.size == (W, H)
assert preview.mode == "RGB"
print("  OK")

print("Test 2: no selection, no rectangle (empty rect_bool) does not crash")
empty_rect = np.zeros((H, W), dtype=bool)
preview2 = build_roi_preview(tgt_img, masks, [], empty_rect)
assert isinstance(preview2, Image.Image)
print("  OK")

print("\nAll build_roi_preview tests passed")
