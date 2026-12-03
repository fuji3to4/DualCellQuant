"""
Test build_selection_mask: the AND / radial-AND selection mask that
integrate_and_quantify measures on (and Step 3/4 mean display uses).
"""
import sys
sys.path.insert(0, '.')
import numpy as np
from dualcellquant.core import build_selection_mask

H, W = 10, 10
masks = np.zeros((H, W), np.int32)
masks[3:7, 3:7] = 1
cell = masks == 1
t = cell.copy(); t[3, 3] = False
r = cell.copy(); r[6, 6] = False
roi_labels = np.zeros((H, W), np.int32)
roi_labels[2:8, 2:8] = 1
roi_mask = roi_labels > 0

print("Test 1: no ROI -> AND mask")
assert np.array_equal(build_selection_mask(masks, t, r), t & r)
print("  OK")

print("Test 2: ROI without labels -> AND & ROI")
assert np.array_equal(build_selection_mask(masks, t, r, roi_mask), t & r & roi_mask)
print("  OK")

print("Test 3: ROI with labels -> inside AND within cell, plus outside-cell ring")
sel = build_selection_mask(masks, t, r, roi_mask, roi_labels)
expected = (t & r & cell & roi_mask) | (roi_mask & ~cell)
assert np.array_equal(sel, expected)
assert sel[2, 2] and not sel[3, 3] and not sel[6, 6] and sel[4, 4]
assert sel.dtype == bool
print("  OK")

print("Test 4: exclude_mask removes saturated pixels from the outside-cell ring (and nothing else)")
ex = np.zeros((H, W), bool); ex[2, 2] = True; ex[2, 3] = True; ex[0, 0] = True
sel_ex = build_selection_mask(masks, t, r, roi_mask, roi_labels, exclude_mask=ex)
assert np.array_equal(sel_ex, expected & ~ex), "ring pixels must be gated by exclude_mask"
assert not sel_ex[2, 2] and not sel_ex[2, 3] and sel_ex[2, 4]
# wrong-shape exclude is ignored
assert np.array_equal(build_selection_mask(masks, t, r, roi_mask, roi_labels, exclude_mask=np.ones((3, 3), bool)), expected)
# None is the old behaviour
assert np.array_equal(build_selection_mask(masks, t, r, roi_mask, roi_labels, exclude_mask=None), expected)
print("  OK")

print("Test 5: saturation_union")
from dualcellquant.core import saturation_union
a = np.zeros((4, 4), bool); a[0, 0] = True
b = np.zeros((4, 4), bool); b[1, 1] = True
assert saturation_union(None, None) is None
assert np.array_equal(saturation_union(a, None), a)
assert np.array_equal(saturation_union(None, b), b)
assert np.array_equal(saturation_union(a, b), a | b)
assert saturation_union(a, np.zeros((3, 3), bool)) is None
print("  OK")

print("Test 6: integrate_and_quantify ring excludes saturated pixels (radial table)")
from PIL import Image
from dualcellquant.core import integrate_and_quantify
img_t = Image.fromarray(np.full((H, W, 3), 30, np.uint8))
img_r = Image.fromarray(np.full((H, W, 3), 60, np.uint8))
tm = cell.copy(); rm = cell.copy()
def _q(**kw):
    df = integrate_and_quantify(img_t, img_r, masks, tm, rm, "gray", "gray", 1.0, 1.0,
                                False, 50, False, "min-max", bg_mode="dark_subtract",
                                roi_mask=roi_mask, roi_labels=roi_labels, **kw)[3]
    return int(df.loc[df["label"] == 1, "area_and_px"].iloc[0])
base_area = _q()
assert base_area == int((cell | (roi_mask & ~cell)).sum()), base_area
assert _q(exclude_mask=ex) == base_area - 2, (_q(exclude_mask=ex), base_area)
assert _q(exclude_mask=None) == base_area
print("  OK")
