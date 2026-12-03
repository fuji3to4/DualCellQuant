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
