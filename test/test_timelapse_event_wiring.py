"""
Regression guard mirroring test/test_ui_event_wiring.py, applied to the
Timelapse Tracking page: ensures the compiled Gradio dependency graph has no
backend dep chained after a JS-only dep, and no JS-only dep declaring a
gr.State output (both are Gradio 5/6 frontend quirks that silently no-op).
"""
import sys
sys.path.insert(0, '.')

from dualcellquant.ui_timelapse import build_timelapse_ui

demo = build_timelapse_ui()
cfg = demo.get_config_file()
deps = cfg['dependencies']
comps = {c['id']: c for c in cfg['components']}

print(f"Built timelapse app config: {len(deps)} dependencies, {len(comps)} components")

print("Test 1: no backend_fn=True dep has trigger_after pointing at a backend_fn=False dep")
violations = []
for i, d in enumerate(deps):
    ta = d.get('trigger_after')
    if not d.get('backend_fn') or ta is None:
        continue
    if ta >= len(deps):
        continue
    predecessor = deps[ta]
    if not predecessor.get('backend_fn'):
        violations.append((d.get('id', i), ta))
assert not violations, f"Found dependency chains that never fire: {violations}"
print("  OK")

print("Test 2: no backend_fn=False (JS-only) dep has a gr.State component in its outputs")
violations = []
for i, d in enumerate(deps):
    if d.get('backend_fn'):
        continue
    for oid in d.get('outputs', []):
        comp = comps.get(oid, {})
        if comp.get('type') == 'state':
            violations.append((d.get('id', i), oid))
assert not violations, f"Found JS-only dependencies claiming to update a gr.State output: {violations}"
print("  OK")

print("Test 3: expected buttons are wired (present in the built config)")
labels = {c.get('props', {}).get('value') for c in comps.values() if c.get('type') == 'button'}
for expected in ["Apply Order", "Segment All", "Track"]:
    assert expected in labels, f"missing button: {expected}"
print("  OK")

print("\nAll timelapse UI event wiring regression tests passed")
