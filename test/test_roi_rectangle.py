"""
Test select_masks_in_rect: filtering cell masks by rectangle overlap.
"""
import sys
sys.path.insert(0, '.')
import numpy as np
from dualcellquant.radial import select_masks_in_rect

H, W = 20, 20
masks = np.zeros((H, W), dtype=np.int32)
masks[2:6, 2:6] = 1     # cell 1: fully inside a rect covering (1,1)-(7,7)
masks[10:14, 10:14] = 2  # cell 2: far away, no overlap
masks[5:9, 5:9] = 3      # cell 3: only its corner overlaps (1,1)-(7,7)

print("Test 1: rectangle overlapping cells 1 and 3, not cell 2")
filtered, rect_bool, labels, norm = select_masks_in_rect(masks, 1, 1, 7, 7)
print("  selected_labels:", labels)
assert labels == [1, 3], f"expected [1, 3], got {labels}"
assert filtered.max() == 3
assert not np.any(filtered == 2), "cell 2 should be zeroed out"
assert np.array_equal(filtered == 1, masks == 1)
assert np.array_equal(filtered == 3, masks == 3)
assert norm == (1, 1, 7, 7)
assert rect_bool.shape == masks.shape
assert rect_bool.sum() == (7 - 1) * (7 - 1)
print("  OK")

print("Test 2: rectangle overlapping no cells")
filtered2, rect_bool2, labels2, norm2 = select_masks_in_rect(masks, 15, 0, 20, 3)
print("  selected_labels:", labels2)
assert labels2 == []
assert filtered2.max() == 0
print("  OK")

print("Test 3: reversed corners are normalized")
filtered3, rect_bool3, labels3, norm3 = select_masks_in_rect(masks, 7, 7, 1, 1)
assert norm3 == (1, 1, 7, 7)
assert labels3 == [1, 3]
print("  OK")

print("Test 4: out-of-bounds coordinates are clamped, not an error")
filtered4, rect_bool4, labels4, norm4 = select_masks_in_rect(masks, -5, -5, 1000, 1000)
assert norm4 == (0, 0, W, H)
assert labels4 == [1, 2, 3]
print("  OK")

print("Test 5: None masks raises ValueError")
try:
    select_masks_in_rect(None, 0, 0, 1, 1)
    raise AssertionError("expected ValueError")
except ValueError as e:
    print("  raised as expected:", e)

print("\nAll select_masks_in_rect tests passed")
