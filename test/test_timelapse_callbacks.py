"""
Tests for the pure Timelapse callback logic (no Gradio runtime needed).
Extended by later tasks as more of ui_callbacks_timelapse.py is filled in.
"""
import sys
sys.path.insert(0, '.')
from dualcellquant.ui_callbacks_timelapse import frames_from_upload, apply_manual_order

print("Test 1: frames_from_upload natural-sorts by filename")
ordered, rows = frames_from_upload(["/tmp/frame10.png", "/tmp/frame2.png", "/tmp/frame1.png"])
assert [f for f, _ in ordered] == ["frame1.png", "frame2.png", "frame10.png"]
assert rows == [[1, "frame1.png"], [2, "frame2.png"], [3, "frame10.png"]]
print("  OK")

print("Test 2: frames_from_upload with no files returns empty")
ordered2, rows2 = frames_from_upload([])
assert ordered2 == [] and rows2 == []
print("  OK")

print("Test 3: apply_manual_order re-sorts by Order column, ignoring Filename text")
current = [("a.png", "/p/a.png"), ("b.png", "/p/b.png"), ("c.png", "/p/c.png")]
new_order, rows3 = apply_manual_order([3, 1, 2], current)
assert [f for f, _ in new_order] == ["b.png", "c.png", "a.png"]
assert rows3 == [[1, "b.png"], [2, "c.png"], [3, "a.png"]]
print("  OK")

print("Test 4: apply_manual_order raises ValueError on row-count mismatch")
try:
    apply_manual_order([1, 2], current)
    raise AssertionError("expected ValueError")
except ValueError:
    pass
print("  OK")

print("\nAll Upload & Order callback tests passed")

print("Test 5: segment_all_frames calls run_segmentation per ordered frame and collects masks")
import os
import tempfile
import numpy as np
from PIL import Image
import dualcellquant.ui_callbacks_timelapse as cb

def _fake_run_segmentation(tgt_img, ref_img, seg_source, seg_channel, diameter, flow_th, cellprob_th, use_gpu, drop_edge_cells=True, inside_fraction_min=0.9, edge_margin_pct=0.0):
    assert seg_source == "target"
    assert tgt_img is ref_img  # same PIL image passed for both, single-channel mode
    masks = np.zeros((4, 4), dtype=np.int32)
    masks[0, 0] = 1
    return None, None, None, masks

seg_paths = []
for i in range(2):
    p = os.path.join(tempfile.gettempdir(), f"dcq_seg_test_{i}.png")
    Image.fromarray((np.random.rand(4, 4, 3) * 255).astype(np.uint8)).save(p)
    seg_paths.append(p)
ordered = [(os.path.basename(p), p) for p in seg_paths]

orig_run_segmentation = cb.run_segmentation
cb.run_segmentation = _fake_run_segmentation
try:
    result = cb.segment_all_frames(ordered, "gray", 0, 0.4, 0.0, True, True)
    assert len(result) == 2
    assert all(isinstance(m, np.ndarray) for m in result)
finally:
    cb.run_segmentation = orig_run_segmentation
print("  OK")

print("Test 6: segment_all_frames raises RuntimeError naming the failing filename")
def _failing_run_segmentation(*args, **kwargs):
    raise ValueError("boom")

cb.run_segmentation = _failing_run_segmentation
try:
    try:
        cb.segment_all_frames(ordered, "gray", 0, 0.4, 0.0, True, True)
        raise AssertionError("expected RuntimeError")
    except RuntimeError as e:
        assert ordered[0][0] in str(e), f"expected failing filename in error, got: {e}"
finally:
    cb.run_segmentation = orig_run_segmentation
    for p in seg_paths:
        os.remove(p)
print("  OK")

print("\nAll Segment All callback tests passed")
