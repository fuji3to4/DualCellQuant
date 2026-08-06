"""
Smoke test: the Timelapse Tracking page builds without error and exposes
the expected top-level controls.
"""
import sys
sys.path.insert(0, '.')

from dualcellquant.ui_timelapse import build_timelapse_ui

demo = build_timelapse_ui()
cfg = demo.get_config_file()
comps = cfg['components']

print(f"Built timelapse app: {len(comps)} components")

print("Test 1: expected buttons are present")
labels = {c.get('props', {}).get('value') for c in comps if c.get('type') == 'button'}
for expected in ["Apply Order", "Segment All", "Track"]:
    assert expected in labels, f"missing button: {expected}"
print("  OK")

print("Test 2: expected file inputs/outputs are present")
file_labels = {c.get('props', {}).get('label') for c in comps if c.get('type') == 'file'}
assert "Timelapse frames" in file_labels
assert "Download tracked label stack (TIFF)" in file_labels
assert "Download ID mapping CSV" in file_labels
print("  OK")

print("\nAll timelapse UI build smoke tests passed")
