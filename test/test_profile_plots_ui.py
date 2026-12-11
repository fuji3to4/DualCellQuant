"""
Radial profile panels (cell dropdown + 3 LinePlots) in Step-by-Step and Radial Profile tabs.
"""
import sys
sys.path.insert(0, '.')
import asyncio
import numpy as np
import pandas as pd
from PIL import Image
from dualcellquant.ui import build_ui
from dualcellquant.radial import radial_profile_all_cells

demo = build_ui()
cfg = demo.get_config_file()
comps = {c['id']: c for c in cfg['components']}
by_elem = {c.get('props', {}).get('elem_id'): cid for cid, c in comps.items()}
deps = cfg['dependencies']
fns = list(demo.fns.values()) if isinstance(demo.fns, dict) else list(demo.fns)
PROF_MOD = "dualcellquant.profile_plots"
PREFIXES = ("prof", "prof_q")
ACC_LABEL = "Figure (PNG, with error bars & peaks)"


def ids_by_label(label, ctype):
    return [cid for cid, c in comps.items()
            if c.get('type') == ctype and c.get('props', {}).get('label') == label]


def panel_ids(p):
    cell = by_elem.get(f"{p}_cell")
    charts = [by_elem.get(f"{p}_chart{i}") for i in (1, 2, 3)]
    return cell, charts


def prof_fn(name, p):
    cell, charts = panel_ids(p)
    hits = [f for f in fns if getattr(f.fn, "__name__", "") == name
            and getattr(f.fn, "__module__", "") == PROF_MOD
            and any(o._id == charts[0] for o in f.outputs)]
    assert hits, (name, p)
    return hits


print("Test 1: both panels exist; dropdown default All, allow_custom_value")
for p in PREFIXES:
    cell, charts = panel_ids(p)
    assert cell is not None, f"{p}_cell missing"
    c = comps[cell]
    assert c['type'] == 'dropdown'
    assert c['props'].get('value') == "All", c['props'].get('value')
    assert c['props'].get('allow_custom_value') is True
    for ch in charts:
        assert ch is not None, p
        assert comps[ch]['type'] == 'nativeplot', comps[ch]['type']
        # hidden until the first refresh, so no empty frames show before a run
        assert comps[ch]['props'].get('visible') is False, (p, comps[ch]['props'].get('visible'))
print("  OK")


def refresh_for(p):
    (bf,) = prof_fn("_prof_refresh", p)
    return bf


def redraw_for(p):
    (bf,) = prof_fn("_prof_redraw", p)
    return bf


TABLES = {
    "prof": ("Radial profile (RAW)", "Radial profile (SG-applied)", 0),
    "prof_q": ("Radial profile (RAW)", "Radial profile (SG-applied)", 1),
}
RATIO_LABEL = "Show T/R ratio curve"

print("Test 2: table changes -> refresh (dropdown + 3 charts); cell/ratio changes -> redraw (3 charts)")
for p in PREFIXES:
    cell, charts = panel_ids(p)
    bf = refresh_for(p)
    assert [o._id for o in bf.outputs] == [cell, *charts], [o._id for o in bf.outputs]
    targets = [list(t) for t in bf.targets]
    assert len(targets) == 2 and all(t[1] == "change" for t in targets), targets
    tbl_types = {comps[t[0]]['type'] for t in targets}
    assert tbl_types == {'dataframe'}, tbl_types
    tbl_labels = sorted(comps[t[0]]['props']['label'] for t in targets)
    assert tbl_labels == ["Radial profile (RAW)", "Radial profile (SG-applied)"], tbl_labels
    rd = redraw_for(p)
    assert [o._id for o in rd.outputs] == charts
    rtargets = [list(t) for t in rd.targets]
    assert [cell, "change"] in rtargets, rtargets
    ratio_ids = [t[0] for t in rtargets if t[0] != cell]
    assert len(ratio_ids) == 1 and comps[ratio_ids[0]]['props']['label'] == RATIO_LABEL
    # the refresh reads the same ratio checkbox
    assert ratio_ids[0] in [i._id for i in bf.inputs]
    for d in (bf, rd):
        dep = [x for x in deps if x.get('backend_fn')
               and set(o._id for o in d.outputs) == set(x['outputs'])
               and [list(t) for t in d.targets] == [list(t) for t in x['targets']]]
        assert dep, p
# the two panels use different tables
t_prof = {list(t)[0] for t in refresh_for("prof").targets}
t_q = {list(t)[0] for t in refresh_for("prof_q").targets}
assert not (t_prof & t_q)
print("  OK")


def make(n_labels, n_bands=4, labels=None):
    rows = []
    for lab in (labels or range(1, n_labels + 1)):
        for b in range(n_bands):
            rows.append({"label": lab, "center_pct": b * 10 + 5, "count_px": 10,
                         "mean_target": float(lab + b), "mean_reference": float(2 * lab + b),
                         "mean_ratio_T_over_R": 0.5 + 0.01 * b})
    return pd.DataFrame(rows)


dual = make(3)
single = dual.drop(columns=["mean_reference", "mean_ratio_T_over_R"])

print("Test 3: refresh with SG empty + Dual RAW -> choices All,1,2,3; three charts with frames")
for p in PREFIXES:
    bf = refresh_for(p)
    dd, c1, c2, c3 = bf.fn(dual, None, "All", True)
    choices = [c[0] if isinstance(c, (list, tuple)) else c for c in dd['choices']]
    assert choices == ["All", "1", "2", "3"], choices
    assert dd['value'] == "All"
    for c in (c1, c2, c3):
        assert c['visible'] is True and c['value'] is not None and not c['value'].empty
    assert c1['title'] == "Target (all cells)"
    assert c2['title'] == "Reference (all cells)"
    assert c3['title'] == "T/R (all cells)"
    # gradio dict payload, empty SG dict
    dd, c1, _, _ = bf.fn({"headers": list(dual.columns), "data": dual.values.tolist()},
                         {"headers": [], "data": []}, "All", True)
    assert c1['visible'] is True and not c1['value'].empty
print("  OK")

print("Test 4: refresh with a Single table -> chart2/chart3 hidden")
for p in PREFIXES:
    bf = refresh_for(p)
    dd, c1, c2, c3 = bf.fn(single, None, "All", True)
    assert c1['visible'] is True and not c1['value'].empty
    assert c2['visible'] is False and c3['visible'] is False
    dd, c1, c2, c3 = bf.fn(single, None, "2", True)
    assert dd['value'] == "2" and c1['title'] == "Cell 2: intensity"
    assert set(c1['value']['series']) == {"Target"}
    assert c2['visible'] is False and c3['visible'] is False
print("  OK")

print("Test 5: redraw with show_ratio off hides the ratio chart; one cell layout")
for p in PREFIXES:
    rd = redraw_for(p)
    c1, c2, c3 = rd.fn(dual, None, "All", False)
    assert c1['visible'] is True and c2['visible'] is True and c3['visible'] is False
    c1, c2, c3 = rd.fn(dual, None, "2", True)
    assert c1['title'] == "Cell 2: intensity" and set(c1['value']['series']) == {"Target", "Reference"}
    assert c2['visible'] is True and c2['title'] == "Cell 2: T/R"
    assert c3['visible'] is False
    c1, c2, c3 = rd.fn(dual, None, "2", False)
    assert c1['visible'] is True and c2['visible'] is False and c3['visible'] is False
    # SG preferred when it has rows
    sg = dual.assign(mean_target=dual["mean_target"] + 100)
    c1, _, _ = rd.fn(dual, sg, "1", True)
    assert c1['value'].loc[c1['value']['series'] == "Target", "value"].min() >= 100
    # empty -> all hidden, no exception
    c1, c2, c3 = rd.fn(None, None, "All", True)
    assert all(c['visible'] is False for c in (c1, c2, c3))
    # unknown value treated as missing (All)
    c1, _, _ = rd.fn(dual, None, "zzz", True)
    assert c1['title'] == "Target (all cells)"
print("  OK")

print("Test 6: selected 3 then a table without label 3 -> dropdown falls back to All")
for p in PREFIXES:
    bf = refresh_for(p)
    dd, *_ = bf.fn(dual, None, "3", True)
    assert dd['value'] == "3"
    dd, c1, *_ = bf.fn(make(2), None, "3", True)
    assert dd['value'] == "All" and c1['title'] == "Target (all cells)"
    choices = [c[0] if isinstance(c, (list, tuple)) else c for c in dd['choices']]
    assert choices == ["All", "1", "2"]
print("  OK")

# NOTE: relies on Gradio 5.50 internals (gradio.state_holder.SessionState, process_api signature);
# re-check if Gradio is upgraded.
print("Test 6b: color_map tracks the series so legends never go stale; y titles per chart")
for p in PREFIXES:
    bf = refresh_for(p)
    _, d1, d2, _ = bf.fn(dual, None, "2", True)
    _, s1, s2, _ = bf.fn(single, None, "2", True)
    assert set(d1['color_map']) == {"Target", "Reference"}, d1['color_map']
    assert set(s1['color_map']) == {"Target"}, s1['color_map']
    assert d1['color_map'] != s1['color_map']
    assert d1['color_map']["Target"] == s1['color_map']["Target"]  # stable colour
    assert set(d2['color_map']) == {"T/R"}
    assert d1['y_title'] == "Intensity" and d2['y_title'] == "T/R" and s1['y_title'] == "Intensity"
    _, a1, a2, a3 = bf.fn(make(3), None, "All", True)
    _, b1, _, _ = bf.fn(make(2), None, "All", True)
    assert set(a1['color_map']) == {"Cell 1", "Cell 2", "Cell 3"}, a1['color_map']
    assert set(b1['color_map']) == {"Cell 1", "Cell 2"}, b1['color_map']
    assert a1['color_map'] != b1['color_map']
    assert a1['color_map'] == a2['color_map'] == a3['color_map']  # Cell k same colour in all 3
    assert a1['color_map']["Cell 2"] == b1['color_map']["Cell 2"]
    assert len(set(a1['color_map'].values())) == 3
    assert a1['y_title'] == "Intensity" and a2['y_title'] == "Intensity" and a3['y_title'] == "T/R"
    # every series in each frame has a colour (the frontend maps unknown series to undefined)
    for c in (d1, d2, s1, a1, a2, a3, b1):
        assert set(c['value']['series']) <= set(c['color_map']), c['color_map']
    c1, c2, c3 = redraw_for(p).fn(dual, None, "1", True)
    assert set(c1['color_map']) == {"Target", "Reference"} and c3['y_title'] is not None
print("  OK")

print("Test 7: stale cell value after narrowed choices never errors in real preprocessing")
from gradio.state_holder import SessionState


def _payload(df):
    if df is None:
        return {"headers": [], "data": [], "metadata": None}
    return {"headers": list(df.columns), "data": df.values.tolist(), "metadata": None}


async def _flow(p):
    ss = SessionState(demo)
    bf, rd = refresh_for(p), redraw_for(p)
    await demo.process_api(block_fn=bf, inputs=[_payload(dual), _payload(None), "All", True],
                           state=ss, request=None)
    r = await demo.process_api(block_fn=rd, inputs=[_payload(dual), _payload(None), "3", True],
                               state=ss, request=None)
    assert r["data"][0]["visible"] is True
    r = await demo.process_api(block_fn=bf, inputs=[_payload(make(2)), _payload(None), "3", True],
                               state=ss, request=None)
    assert r["data"][0]["value"] == "All", r["data"][0]
    # the frontend still sends the old value
    r = await demo.process_api(block_fn=rd, inputs=[_payload(make(2)), _payload(None), "3", True],
                               state=ss, request=None)
    assert r["data"][0]["visible"] is True
    r = await demo.process_api(block_fn=bf, inputs=[_payload(make(2)), _payload(None), "3", True],
                               state=ss, request=None)
    assert r["data"][0]["value"] == "All"


for p in PREFIXES:
    asyncio.run(_flow(p))
print("  OK")

print("Test 8: PNG grids are inside a collapsed accordion")


def parents_of(target):
    chain = []

    def walk(node, path):
        if node.get('id') == target:
            chain.extend(path)
            return True
        return any(walk(ch, path + [node.get('id')]) for ch in node.get('children', []))

    walk(cfg['layout'], [])
    return chain


png_ids = [by_elem["profile_plot"]] + ids_by_label("Radial intensity profile (3-col grid)", "image")
assert len(png_ids) == 2, png_ids
for pid in png_ids:
    accs = [comps[a] for a in parents_of(pid) if a in comps and comps[a]['type'] == 'accordion']
    assert accs, pid
    acc = accs[-1]
    assert acc['props'].get('label') == ACC_LABEL, acc['props'].get('label')
    assert acc['props'].get('open') is False
print("  OK")

print("Test 9: exactly one mode.change handler")
mode_ids = [by_elem["mode_radio"]]
mode_deps = [d for d in deps if any(list(t)[1] == "change" and list(t)[0] in mode_ids for t in d['targets'])
             and d.get('backend_fn')]
assert len(mode_deps) == 1, len(mode_deps)
print("  OK")

print("Test 10: real radial_profile_all_cells tables feed the refresh (Dual and Single)")
rng = np.random.default_rng(0)
H, W = 20, 20
masks = np.zeros((H, W), np.int32)
masks[2:8, 2:8] = 1
masks[11:17, 11:17] = 2
tgt_img = Image.fromarray(rng.integers(1, 250, (H, W, 3), dtype=np.uint8))
ref_img = Image.fromarray(rng.integers(1, 250, (H, W, 3), dtype=np.uint8))
common = dict(pp_bg_enable=False, pp_bg_radius=50, pp_norm_enable=False, pp_norm_method="min-max")
real_dual, _ = radial_profile_all_cells(tgt_img, ref_img, masks, "gray", "gray", 0, 150, 10, 5, **common)
real_single, _ = radial_profile_all_cells(tgt_img, None, masks, "gray", "gray", 0, 150, 10, 5, **common)
bf = refresh_for("prof")
dd, c1, c2, c3 = bf.fn(real_dual, None, "All", True)
assert [c[0] if isinstance(c, (list, tuple)) else c for c in dd['choices']] == ["All", "1", "2"]
assert c1['visible'] is True and not c1['value'].empty
assert c2['visible'] is True and c3['visible'] is True
dd, c1, c2, c3 = bf.fn(real_single, None, "1", True)
assert c1['visible'] is True and not c1['value'].empty
assert c2['visible'] is False and c3['visible'] is False
dd, c1, c2, c3 = bf.fn(real_single, None, "All", True)
assert c1['visible'] is True and c2['visible'] is False and c3['visible'] is False
print("  OK")

print("\nAll profile plot UI tests passed")
