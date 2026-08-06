"""
Regression coverage for dualcellquant/tracking.py, which had no test
coverage anywhere in test/ before this file. Characterizes existing,
already-correct behavior of relabel_to_previous/track_sequence.
"""
import sys
sys.path.insert(0, '.')
import numpy as np
from dualcellquant.tracking import relabel_to_previous, track_sequence

print("Test 1: exact-match cell keeps its previous ID, unmatched cell is below threshold")
prev = np.zeros((10, 10), dtype=np.int32)
prev[0:3, 0:3] = 1
curr_below = np.zeros((10, 10), dtype=np.int32)
curr_below[2:5, 2:5] = 1  # overlaps prev's cell by 1/17 area -> IoU ~0.059, below 0.2 threshold
rel, df, tiff_path = relabel_to_previous(prev, curr_below, iou_threshold=0.2)
assert int(rel[3, 3]) == 2, f"expected new id 2 (below-threshold birth), got {rel[3, 3]}"
row = df[df["curr_id"] == 1].iloc[0]
assert int(row["assigned_prev_id"]) == 2
assert float(row["IoU"]) == 0.0
assert tiff_path is not None
print("  OK")

print("Test 2: match + birth + death in a single call")
prev2 = np.zeros((10, 10), dtype=np.int32)
prev2[0:3, 0:3] = 1   # will be matched by curr's raw id 2
prev2[5:8, 0:3] = 2   # death: no curr counterpart at all
curr2 = np.zeros((10, 10), dtype=np.int32)
curr2[5:8, 5:8] = 1   # birth: no overlap with any prev cell (raw id 1)
curr2[0:3, 0:3] = 2   # matches prev's label 1 exactly (raw id 2 -> relabeled to 1)
rel2, df2, _ = relabel_to_previous(prev2, curr2, iou_threshold=0.2)
assert int(rel2[1, 1]) == 1, "matched cell should carry prev's id 1"
assert int(rel2[6, 6]) == 3, "birth cell should get a fresh id (pmax=2 -> next_id=3)"
assert 2 not in np.unique(rel2), "dead prev id 2 must not be reused or reappear"
print("  OK")

print("Test 3: track_sequence propagates identity across 3 frames, including a death")
frame0 = np.zeros((10, 10), dtype=np.int32)
frame0[0:3, 0:3] = 1
frame1 = np.zeros((10, 10), dtype=np.int32)
frame1[0:3, 0:3] = 1   # same cell, same raw id -> stays tracked id 1
frame1[5:8, 5:8] = 2   # birth -> tracked id 2
frame2 = np.zeros((10, 10), dtype=np.int32)
frame2[5:8, 5:8] = 1   # only the (tracked-id-2) cell survives, raw id renumbered; frame1's id-1 cell dies
out_labels, mappings = track_sequence([frame0, frame1, frame2], iou_threshold=0.2)
assert len(out_labels) == 3 and len(mappings) == 3
assert list(mappings[0].columns) == ["curr_id", "assigned_prev_id", "IoU"]
assert mappings[0].empty
assert int(out_labels[2][6, 6]) == 2, "surviving cell should keep tracked id 2 from frame1"
assert 1 not in np.unique(out_labels[2]), "frame1's tracked id 1 died and must not reappear in frame2"
print("  OK")

print("\nAll tracking.py regression tests passed")
