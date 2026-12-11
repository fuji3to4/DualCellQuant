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

print("Test 3: each step 1-4 mean-intensity Markdown is an output of exactly one backend dep")
MEAN_KEYS = [
    'seg_mean_md', 'tgt_mask_mean_md', 'ref_mask_mean_md',
    'int_tgt_mean_md', 'int_ref_mean_md', 'rad_tgt_mean_md', 'rad_ref_mean_md',
]
by_elem = {c.get('props', {}).get('elem_id'): cid for cid, c in comps.items()}
for key in MEAN_KEYS:
    cid = by_elem.get(key)
    assert cid is not None, f"Markdown with elem_id={key!r} not found"
    assert comps[cid].get('type') == 'markdown', f"{key} is not a Markdown component"
    writers = [d for d in deps if d.get('backend_fn') and cid in d.get('outputs', [])]
    assert len(writers) == 1, f"{key} is an output of {len(writers)} backend deps, expected 1"
print("  OK")

print("Test 4: pp_dark_region radio exists, is an input of step 3/4, profile and ROI deps")
from dualcellquant import DARK_REGION_CHOICES
rid = by_elem.get('pp_dark_region')
assert rid is not None, "pp_dark_region not found"
rprops = comps[rid]['props']
assert comps[rid].get('type') == 'radio'
assert [c[0] if isinstance(c, (list, tuple)) else c for c in rprops['choices']] == DARK_REGION_CHOICES
assert rprops['value'] == "Whole image"
for elem in ('int_tgt_mean_md', 'rad_tgt_mean_md', 'profile_plot', 'roi_table'):
    cid = by_elem[elem]
    ds = [d for d in deps if d.get('backend_fn') and cid in d.get('outputs', [])]
    if elem == 'profile_plot':
        dark_pct_id = next(i for i, c in comps.items() if c.get('props', {}).get('label') == 'Dark percentile (%)')
        # Only the two compute deps (those taking the step-3 BG controls); e.g. the peak-diff dep also redraws the grid.
        ds = [d for d in ds if dark_pct_id in d.get('inputs', [])]
        assert len(ds) == 2, f"expected 2 profile compute deps, got {len(ds)}"
    assert ds, f"no dep writes {elem}"
    for d in ds:
        assert rid in d.get('inputs', []), f"pp_dark_region not an input of dep writing {elem}"
print("  OK")

print("Test 5: step-by-step settings load/reset JS return arrays match their outputs count")
import re
rid_ = by_elem['pp_dark_region']
def _top_level_items(js, start):
    depth = 0; items = 0; has = False; i = start
    while i < len(js):
        ch = js[i]
        if js.startswith('//', i):
            i = js.index(chr(10), i); continue
        if ch in "'\"":
            j = js.index(ch, i + 1); i = j + 1; has = True; continue
        if ch in '[({':
            depth += 1
            if depth > 1: has = True
        elif ch in '])}':
            depth -= 1
            if depth == 0:
                return items + (1 if has else 0)
        elif ch == ',' and depth == 1:
            items += 1; has = False
        elif not ch.isspace() and depth >= 1:
            has = True
        i += 1
    raise AssertionError("unterminated array")
checked = 0
for d in deps:
    if d.get('backend_fn') or rid_ not in d.get('outputs', []) or len(d['outputs']) < 20:
        continue
    js = d['js']
    n_out = len(d['outputs'])
    arrays = [m.end() - 1 for m in re.finditer(r'return\s*\[', js)]
    assert arrays, "no return array found"
    for a in arrays:
        n = _top_level_items(js, a)
        assert n == n_out, f"dep {d.get('id')}: JS array has {n} items but {n_out} outputs"
        checked += 1
assert checked >= 2, f"expected load(1, shared by try/catch via build())+reset(1) arrays, checked {checked}"
print("  OK (%d arrays)" % checked)

print("Test 6: mode-dependent controls' initial visibility matches their driver's initial value")
# Gradio fires .change only when a value actually changes, so when the
# localStorage restore (or Reset) writes the value a control already has,
# the visibility toggle never runs. The static visible= props must therefore
# already agree with the toggle rules for each driver's initial value.
TOGGLES = {'_toggle_pct_vis', '_pp_bg_mode_changed_int', '_pp_bg_mode_changed_q'}
seen = set()
for bf in demo.fns.values():
    name = getattr(bf.fn, '__name__', '')
    if name not in TOGGLES:
        continue
    seen.add(name)
    # driver first; any extra inputs (the Single/Dual mode) at their initial values
    drv = bf.inputs[0]
    res = bf.fn(*[i.value for i in bf.inputs])
    res = res if isinstance(res, tuple) else (res,)
    assert len(res) == len(bf.outputs), name
    for out, upd in zip(bf.outputs, res):
        want = upd['visible']
        got = comps[out._id]['props'].get('visible', True)
        assert got == want, (
            f"{name}: {out.label!r} initial visible={got} but driver "
            f"{drv.label!r}={drv.value!r} implies visible={want}")
assert seen == TOGGLES, f"toggle handlers not found: {TOGGLES - seen}"
print("  OK")

print("Test 7: settings restore/reset JS defaults and fallbacks match each control's own default")
# Every JS-only settings dep (load, tab-switch reload, reset) either returns
# s.<key> (filled from its `const d = {...}` defaults) or a literal. Both must
# equal the control's initial value, and fallbacks must not be Array(n).fill.
def _items(js, start):
    depth = 0; cur = ''; out = []; i = start
    while i < len(js):
        ch = js[i]
        if js.startswith('//', i):
            i = js.index(chr(10), i); continue
        if ch in "'\"":
            j = js.index(ch, i + 1); cur += js[i:j + 1]; i = j + 1; continue
        if ch in '[({':
            depth += 1
            if depth == 1:
                i += 1; continue
        elif ch in '])}':
            depth -= 1
            if depth == 0:
                if cur.strip():
                    out.append(cur.strip())
                return out
        elif ch == ',' and depth == 1:
            out.append(cur.strip()); cur = ''; i += 1; continue
        cur += ch; i += 1
    raise AssertionError("unterminated array")

def _js_value(tok):
    tok = tok.strip()
    if tok in ('true', 'false'):
        return tok == 'true'
    if tok[:1] in "'\"":
        return tok[1:-1]
    return float(tok)

def _same(comp_val, js_val):
    if isinstance(comp_val, bool) or isinstance(js_val, bool):
        return comp_val is js_val or comp_val == js_val
    if isinstance(comp_val, str) or isinstance(js_val, str):
        return comp_val == js_val
    return float(comp_val) == float(js_val)

mismatches = []
settings_deps = 0
for d in deps:
    js = d.get('js') or ''
    if d.get('backend_fn') or len(d.get('outputs', [])) < 20:
        continue
    settings_deps += 1
    assert not re.search(r'Array\(\d+\)', js), f"dep {d.get('id')}: fallback uses Array(n).fill"
    m = re.search(r'const d = \{(.*?)\};', js, re.S)
    dflt = {k: v for k, v in re.findall(r'(\w+)\s*:\s*([^,\n]+)', m.group(1))} if m else {}
    for a in [mm.end() - 1 for mm in re.finditer(r'return\s*\[', js)]:
        for oid, tok in zip(d['outputs'], _items(js, a)):
            c = comps[oid]['props']
            if tok.startswith('s.'):
                key = tok[2:]
                if key not in dflt:
                    mismatches.append(f"dep {d.get('id')}: {c.get('label')!r} default key {key!r} missing")
                    continue
                tok = dflt[key]
            if tok.startswith('{') or tok.startswith('Number'):
                continue  # Python-templated value (e.g. LABEL_SCALE), checked by value elsewhere
            try:
                v = _js_value(tok)
            except ValueError:
                continue
            if not _same(c.get('value'), v):
                mismatches.append(f"dep {d.get('id')}: {c.get('label')!r} control={c.get('value')!r} js={v!r}")
assert settings_deps >= 5, f"expected >=5 settings deps, found {settings_deps}"
assert not mismatches, "settings default mismatches:\n  " + "\n  ".join(mismatches)
print("  OK (%d deps)" % settings_deps)

print("Test 8: step 2 stores saturation masks; steps 2-4 exclude saturated pixels from both means")
import numpy as np
from PIL import Image
def _fn_writing(elem):
    cid = by_elem[elem]
    hits = [bf for bf in demo.fns.values() if any(o._id == cid for o in bf.outputs) and bf.fn is not None]
    assert len(hits) == 1, (elem, len(hits))
    return hits[0]
_t = np.full((8, 8, 3), 20, np.uint8); _t[3, 3] = 255
_r = np.full((8, 8, 3), 40, np.uint8); _r[0, 0] = 255
_tim, _rim = Image.fromarray(_t), Image.fromarray(_r)
_cells = np.zeros((8, 8), np.int32); _cells[2:6, 2:6] = 1
bf2 = _fn_writing('tgt_mask_mean_md')
out_ids = [o._id for o in bf2.outputs]
res2 = bf2.fn(_tim, _rim, _cells, "gray", 254, "none", 75.0, 0, "gray", 254, "none", 75.0, 0)
assert len(res2) == len(bf2.outputs) == 10, (len(res2), len(bf2.outputs))
t_md2, r_md2, t_sat, r_sat = res2[6], res2[7], res2[8], res2[9]
assert t_md2.endswith("(saturated excluded: 1 px)"), t_md2
assert r_md2.endswith("(saturated excluded: 1 px)"), r_md2
assert t_sat.dtype == bool and int(t_sat.sum()) == 1 and t_sat[3, 3]
assert r_sat.dtype == bool and int(r_sat.sum()) == 1 and r_sat[0, 0]
assert all(comps[i].get('type') == 'state' for i in out_ids[8:10])
t_mask2, r_mask2 = res2[2], res2[5]
bf3 = _fn_writing('int_tgt_mean_md')
assert len(bf3.inputs) == 22, len(bf3.inputs)  # ..., t_sat, r_sat, mode
assert [i._id for i in bf3.inputs[19:21]] == out_ids[8:10], "step 3 must read the states step 2 writes"
_common = (_tim, _rim, _cells, t_mask2, r_mask2, "gray", "gray", 1.0, 1.0,
           False, "dark_subtract", 50, 5.0, False, "min-max", 0.0, 0.0, 1e-6, "Whole image")
res3 = bf3.fn(*_common, t_sat, r_sat)
assert res3[-2].endswith("(saturated excluded: 2 px)"), res3[-2]
assert res3[-1].endswith("(saturated excluded: 2 px)"), res3[-1]
res3n = bf3.fn(*_common, None, None)
assert "saturated" not in res3n[-2] and "saturated" not in res3n[-1], res3n[-2]
# exclusion follows the stored states, not the current slider values
_other = np.zeros((8, 8), bool); _other[7, 5:8] = True
res3o = bf3.fn(*_common, _other, None)
assert res3o[-2].endswith("(saturated excluded: 3 px)"), res3o[-2]
bf4 = _fn_writing('rad_tgt_mean_md')
assert [i._id for i in bf4.inputs[-3:-1]] == out_ids[8:10], "step 4 must read the states step 2 writes"
print("  OK")

print("Test 9: ROI reads step-2 mask/saturation states; step-4 and ROI tables drop saturated ring pixels")
bf_roi = _fn_writing('roi_table')
roi_ids = [i._id for i in bf_roi.inputs]
assert out_ids[2] in roi_ids and out_ids[5] in roi_ids, "ROI must read the mask states step 2 writes"
assert roi_ids[-3:-1] == out_ids[8:10], "ROI must read the saturation states step 2 writes"
# ring pixel saturated in the reference only (outside the cell, inside the radial band)
_r9 = np.full((8, 8, 3), 40, np.uint8); _r9[1, 1] = 255
_rim9 = Image.fromarray(_r9)
_rsat9 = np.zeros((8, 8), bool); _rsat9[1, 1] = True
_tsat9 = np.zeros((8, 8), bool)
_cm = _cells > 0
def _area(df):
    return int(df.loc[df["label"] == 1, "area_and_px"].iloc[0])
_a4 = (_tim, _rim9, _cells, 0.0, 200.0, 0, _cm, _cm, 'gray', 'gray', 1.0, 1.0,
       False, 'dark_subtract', 50, 5.0, False, 'min-max', 0.0, 0.0, 1e-6, 'Whole image')
a_none = _area(bf4.fn(*_a4, None, None)[5])
a_sat = _area(bf4.fn(*_a4, _tsat9, _rsat9)[5])
assert a_sat == a_none - 1, (a_none, a_sat)
_aroi = (_tim, _rim9, _cells, 0, 0, 8, 8, 0.0, 200.0, 0, _cm, _cm, 'gray', 'gray', 1.0, 1.0,
         False, 'dark_subtract', 50, 5.0, False, 'min-max', 0.0, 0.0, 1e-6, 'Whole image')
r_none = _area(bf_roi.fn(*_aroi, None, None)[3])
r_sat = _area(bf_roi.fn(*_aroi, _tsat9, _rsat9)[3])
assert r_sat == r_none - 1, (r_none, r_sat)
print("  OK")

print("\nAll UI event wiring regression tests passed")
