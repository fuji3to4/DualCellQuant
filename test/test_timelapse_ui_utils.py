"""
Tests for dualcellquant/tracking_ui_utils.py and the ID-stable colorizer
dualcellquant.visualization.label_image_by_id.
"""
import sys
sys.path.insert(0, '.')
import numpy as np
import pandas as pd
from PIL import Image
from dualcellquant.tracking_ui_utils import natural_sort_key, build_mapping_csv, save_label_stack_tiff
from dualcellquant.visualization import label_image_by_id

print("Test 1: natural_sort_key orders numeric suffixes correctly, not lexically")
names = ["frame10.png", "frame2.png", "frame1.png"]
assert sorted(names, key=natural_sort_key) == ["frame1.png", "frame2.png", "frame10.png"]
print("  OK")

print("Test 2: natural_sort_key is case-insensitive for the non-numeric parts")
assert sorted(["B.tif", "a.tif"], key=natural_sort_key) == ["a.tif", "B.tif"]
print("  OK")

print("Test 3: build_mapping_csv concatenates with a leading 'frame' column, empty frames contribute 0 rows")
df0 = pd.DataFrame(columns=["curr_id", "assigned_prev_id", "IoU"])  # first frame, always empty
df1 = pd.DataFrame([{"curr_id": 1, "assigned_prev_id": 1, "IoU": 1.0}, {"curr_id": 2, "assigned_prev_id": 3, "IoU": 0.0}])
out = build_mapping_csv([df0, df1])
assert list(out.columns) == ["frame", "curr_id", "assigned_prev_id", "IoU"]
assert out["frame"].tolist() == [1, 1]
assert len(out) == 2
print("  OK")

print("Test 4: build_mapping_csv on an empty list returns an empty frame with the right columns")
empty_out = build_mapping_csv([])
assert list(empty_out.columns) == ["frame", "curr_id", "assigned_prev_id", "IoU"]
assert empty_out.empty
print("  OK")

print("Test 5: save_label_stack_tiff round-trips a multi-page label stack, uint16 case")
stack = [np.zeros((5, 5), dtype=np.int32) for _ in range(3)]
stack[0][0, 0] = 2
stack[1][0, 0] = 300
stack[2][0, 0] = 5000
path = save_label_stack_tiff(stack)
img = Image.open(path)
n_frames = getattr(img, "n_frames", 1)
assert n_frames == 3
for i in range(n_frames):
    img.seek(i)
    arr = np.array(img)
    assert arr.dtype == np.uint16
    assert int(arr[0, 0]) == int(stack[i][0, 0])
img.close()
print("  OK")

print("Test 6: save_label_stack_tiff falls back to float32 when any label exceeds uint16 range")
stack_big = [np.zeros((4, 4), dtype=np.int64) for _ in range(2)]
stack_big[0][0, 0] = 10
stack_big[1][0, 0] = 70000
path2 = save_label_stack_tiff(stack_big)
img2 = Image.open(path2)
for i in range(getattr(img2, "n_frames", 1)):
    img2.seek(i)
    arr2 = np.array(img2)
    assert arr2.dtype == np.float32
    assert float(arr2[0, 0]) == float(stack_big[i][0, 0])
img2.close()
print("  OK")

print("Test 7: label_image_by_id renders the same absolute ID as the same color across two different masks")
mask_a = np.zeros((10, 10), dtype=np.int32)
mask_a[0:3, 0:3] = 5
mask_a[5:8, 5:8] = 7
mask_b = np.zeros((10, 10), dtype=np.int32)
mask_b[0:3, 0:3] = 5   # same absolute id 5, but a completely different set of other labels present
mask_b[5:8, 5:8] = 42
img_a = label_image_by_id(mask_a)
img_b = label_image_by_id(mask_b)
arr_a = np.array(img_a)
arr_b = np.array(img_b)
assert tuple(arr_a[1, 1]) == tuple(arr_b[1, 1]), "label id 5 must render as the same color in both masks"
assert tuple(arr_a[9, 9]) == (0, 0, 0), "background (label 0) must stay black"
print("  OK")

print("\nAll timelapse utility tests passed")
