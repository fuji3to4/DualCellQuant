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
