"""
Regression guard for a Gradio 5.50 frontend quirk discovered while fixing the
"Load Saved ROI" button (see ui_callbacks_roi.py):

  - A chained `.then()` step (backend_fn=True, trigger_after=N) whose
    preceding dependency N is JS-only (backend_fn=False, fn=None) never
    actually fires. Gradio's frontend only processes `trigger_after`
    chaining out of a *backend* response handler; a JS-only dep never
    produces one.

  - A `gr.State` output on a JS-only (backend_fn=False) dependency is a
    no-op: State is server-side only, synced via backend request/response,
    so a JS-only dep returning a value for a State output never reaches the
    server's state_holder.

Both patterns are easy to reintroduce (e.g. by adding a new `.then(fn=None,
js=...)` chained off a JS-only step, or a JS-only `fn=None` event that lists
a `gr.State` component in its `outputs=`). This test builds the whole app and
asserts neither pattern exists anywhere in the compiled dependency graph.
"""
import sys
sys.path.insert(0, '.')

from dualcellquant.ui import build_ui

demo = build_ui()
cfg = demo.get_config_file()
deps = cfg['dependencies']
comps = {c['id']: c for c in cfg['components']}

print(f"Built app config: {len(deps)} dependencies, {len(comps)} components")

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
assert not violations, (
    f"Found dependency chains that never fire (backend dep chained after a "
    f"JS-only dep): {violations}"
)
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
assert not violations, (
    f"Found JS-only dependencies claiming to update a gr.State output, which "
    f"is a no-op (State is server-side only): {violations}"
)
print("  OK")

print("\nAll UI event wiring regression tests passed")
