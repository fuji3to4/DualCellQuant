"""
Histogram panels (dropdown + plot slots, "+" / "✕") under the per-cell tables.
"""
import sys
sys.path.insert(0, '.')
import numpy as np
import pandas as pd
from dualcellquant.ui import build_ui
from dualcellquant.histograms import MAX_SLOTS

demo = build_ui()
cfg = demo.get_config_file()
comps = {c['id']: c for c in cfg['components']}
by_elem = {c.get('props', {}).get('elem_id'): cid for cid, c in comps.items()}
deps = cfg['dependencies']
fns = list(demo.fns.values()) if isinstance(demo.fns, dict) else list(demo.fns)
HIST_MOD = "dualcellquant.histograms"
PREFIXES = ("hist_int", "hist_rad", "hist_roi")
TABLE_LABELS = {
    "hist_int": "Per-cell quantification",
    "hist_rad": "Radial per-cell quantification",
    "hist_roi": "ROI per-cell quantification",
}


def table_id(label):
    ids = [cid for cid, c in comps.items()
           if c.get('type') == 'dataframe' and c.get('props', {}).get('label') == label]
    assert len(ids) == 1, (label, ids)
    return ids[0]


def hist_fn(name, output_id):
    hits = [f for f in fns if getattr(f.fn, "__name__", "") == name
            and getattr(f.fn, "__module__", "") == HIST_MOD
            and any(o._id == output_id for o in f.outputs)]
    assert len(hits) == 1, (name, output_id, len(hits))
    return hits[0]


print("Test 1: panels exist; slot0 visible, slots 1-3 hidden; + button present")
for p in PREFIXES:
    for i in range(MAX_SLOTS):
        cid = by_elem.get(f"{p}_slot{i}")
        assert cid is not None, f"{p}_slot{i} missing"
        assert comps[cid]['type'] == 'column', comps[cid]['type']
        vis = comps[cid]['props'].get('visible', True)
        assert vis is (i == 0), (p, i, vis)
    add = by_elem.get(f"{p}_add")
    assert add is not None, f"{p}_add missing"
    assert comps[add]['type'] == 'button'
    assert comps[add]['props'].get('value') == "+ Add histogram"
print("  OK")


def refresh_for(p):
    tid = table_id(TABLE_LABELS[p])
    hits = [f for f in fns if getattr(f.fn, "__name__", "") == "_hist_refresh"
            and [tid, "change"] in [list(t) for t in f.targets]]
    assert len(hits) == 1, (p, len(hits))
    return tid, hits[0]


print("Test 2: table change drives a backend refresh of the 4 dropdowns and 4 plots")
for p in PREFIXES:
    tid, bf = refresh_for(p)
    outs = bf.outputs
    dd = [o for o in outs if o.get_block_name() == 'dropdown']
    pl = [o for o in outs if o.get_block_name() == 'nativeplot']
    assert len(dd) == MAX_SLOTS and len(pl) == MAX_SLOTS, (p, len(dd), len(pl))
    dep = [d for d in deps if [tid, "change"] in [list(t) for t in d['targets']]
           and d.get('backend_fn') and set(o._id for o in outs) <= set(d['outputs'])]
    assert dep, p
print("  OK")

single_df = pd.DataFrame({
    "label": [1, 2, 3],
    "area_px": [10, 20, 30],
    "mean_target_whole": [1.0, 2.0, np.nan],
    "mean_target_on_mask": [3.0, 4.0, 5.0],
    "note": ["a", "b", "c"],
})


def call_refresh(bf, table, values, shown):
    res = bf.fn(table, *values, shown)
    assert len(res) == len(bf.outputs) == 2 * MAX_SLOTS, (len(res), len(bf.outputs))
    return res[:MAX_SLOTS], res[MAX_SLOTS:]


print("Test 3: refresh follows a Single-mode table, drops label, falls back from a missing column")
for p in PREFIXES:
    _, bf = refresh_for(p)
    dds, plots = call_refresh(bf, single_df, [None] * MAX_SLOTS, [True, False, False, False])
    choices = [c[0] if isinstance(c, (list, tuple)) else c for c in dds[0]['choices']]
    assert choices == ["area_px", "mean_target_whole", "mean_target_on_mask"], choices
    assert dds[0]['value'] == "mean_target_whole", dds[0]['value']
    assert plots[0]["value"] is not None
    assert "(n=2)" in plots[0]["title"]
    assert plots[0]["x_bin"] > 0, plots[0]
    # a slot keeps its column if still present
    dds, plots = call_refresh(bf, single_df, ["mean_target_on_mask", None, None, None],
                              [True, False, False, False])
    assert dds[0]['value'] == "mean_target_on_mask", dds[0]['value']
    # a Dual-only column falls back to a default
    dds, plots = call_refresh(bf, single_df, ["mean_reference_on_mask", None, None, None],
                              [True, False, False, False])
    assert dds[0]['value'] == "mean_target_whole", dds[0]['value']
    # two shown slots do not both default to the same column
    dds, _ = call_refresh(bf, single_df, ["mean_reference_on_mask", "mean_target_whole", None, None],
                          [True, True, False, False])
    assert dds[1]['value'] == "mean_target_whole"
    assert dds[0]['value'] == "mean_target_on_mask", dds[0]['value']
    # gradio dict payload works too
    dds, plots = call_refresh(bf, {"headers": list(single_df.columns), "data": single_df.values.tolist()},
                              [None] * MAX_SLOTS, [True, False, False, False])
    assert dds[0]['value'] == "mean_target_whole" and plots[0]["value"] is not None
print("  OK")

print("Test 3b: the brief's case - Single table with mean_target_on_mask first")
_, bf = refresh_for("hist_int")
df_b = single_df[["label", "area_px", "mean_target_on_mask", "mean_target_whole"]]
dds, _ = call_refresh(bf, df_b, [None] * MAX_SLOTS, [True, False, False, False])
assert dds[0]['value'] == "mean_target_on_mask", dds[0]['value']
dds, _ = call_refresh(bf, df_b, ["mean_reference_on_mask", None, None, None], [True, False, False, False])
assert dds[0]['value'] == "mean_target_on_mask", dds[0]['value']
print("  OK")

print("Test 4: + / ✕ cycle")
for p in PREFIXES:
    slots = [by_elem[f"{p}_slot{i}"] for i in range(MAX_SLOTS)]
    add_id = by_elem[f"{p}_add"]
    add = hist_fn("_hist_add", add_id)
    out_ids = [o._id for o in add.outputs]
    assert out_ids[-1] == next(o._id for o in add.outputs if o.get_block_name() == 'state')
    add_idx = out_ids.index(add_id)
    slot_idx = [out_ids.index(s) for s in slots]
    dd_ids = [o._id for o in add.outputs if o.get_block_name() == 'dropdown']

    shown = [True, False, False, False]
    values = ["mean_target_on_mask", None, None, None]
    for k in range(3):
        res = add.fn(single_df, *values, shown)
        assert len(res) == len(add.outputs)
        shown = res[-1]
        assert res[slot_idx[k + 1]]['visible'] is True
        new_val = res[out_ids.index(dd_ids[k + 1])]['value']
        if k < 2:  # only 3 numeric columns: the 4th slot has to repeat one
            assert new_val not in values, (new_val, values)
        assert new_val is not None
        values[k + 1] = new_val
        assert res[add_idx]['visible'] is (k < 2)
    assert shown == [True, True, True, True], shown
    assert values[:3] == ["mean_target_on_mask", "mean_target_whole", "area_px"], values

    close2 = hist_fn("_hist_close", slots[1])  # "slot 2" in 1-based UI terms
    res = close2.fn(shown)
    shown = res[-1]
    assert shown == [True, False, True, True], shown
    c_ids = [o._id for o in close2.outputs]
    assert res[c_ids.index(slots[1])]["visible"] is False
    assert res[c_ids.index(add_id)]['visible'] is True
    # input state is not mutated
    res = add.fn(single_df, *values, shown)
    assert res[-1] == [True, True, True, True], res[-1]
    assert res[slot_idx[1]]['visible'] is True
    assert res[add_idx]['visible'] is False
    # no ✕ on slot 0
    assert not [f for f in fns if getattr(f.fn, "__name__", "") == "_hist_close"
                and any(o._id == slots[0] for o in f.outputs)]
print("  OK")

print("Test 5: empty table -> no choices, all plots None, no exception")
for p in PREFIXES:
    _, bf = refresh_for(p)
    dds, plots = call_refresh(bf, None, [None] * MAX_SLOTS, [True, True, False, False])
    assert all(pl["value"] is None for pl in plots), plots
    assert all(list(d['choices']) == [] for d in dds)
    dds, plots = call_refresh(bf, pd.DataFrame(), ["x"] * MAX_SLOTS, [True, True, True, True])
    assert all(pl["value"] is None for pl in plots)
    slots = [by_elem[f"{p}_slot{i}"] for i in range(MAX_SLOTS)]
    add = hist_fn("_hist_add", by_elem[f"{p}_add"])
    res = add.fn(None, *([None] * MAX_SLOTS), [True, False, False, False])
    assert res[-1] == [True, True, False, False]
print("  OK")

print("Test 5b: BarPlot slots bin raw values with y from 0")
for p in PREFIXES:
    _, bf = refresh_for(p)
    for pl in [o for o in bf.outputs if o.get_block_name() == 'nativeplot']:
        props = comps[pl._id]['props']
        assert props['x'] == "value" and props['y'] == "count", (props['x'], props['y'])
        assert props['y_title'] == "Cells" and list(props['y_lim']) == [0, None], props['y_lim']
    add = hist_fn("_hist_add", by_elem[f"{p}_add"])
    res = add.fn(single_df, "mean_target_on_mask", None, None, None, [True, False, False, False])
    plot_ids = [o._id for o in add.outputs if o.get_block_name() == 'nativeplot']
    out_ids = [o._id for o in add.outputs]
    assert res[out_ids.index(plot_ids[1])]["x_bin"] > 0
print("  OK")

print("Test 6: each dropdown .change redraws its own plot")
for p in PREFIXES:
    _, bf = refresh_for(p)
    dd_objs = [o for o in bf.outputs if o.get_block_name() == 'dropdown']
    pl_objs = [o for o in bf.outputs if o.get_block_name() == 'nativeplot']
    for d, pl in zip(dd_objs, pl_objs):
        draw = hist_fn("_hist_draw", pl._id)
        assert [d._id, "change"] in [list(t) for t in draw.targets]
        upd = draw.fn(single_df, "mean_target_on_mask")
        assert "(n=3)" in upd["title"] and upd["value"] is not None
        assert upd["x_bin"] > 0 and list(upd["value"].columns) == ["value", "count"]
        assert draw.fn(None, "mean_target_on_mask")["value"] is None
print("  OK")

# NOTE: relies on Gradio 5.50 internals (gradio.state_holder.SessionState, process_api signature);
# re-check if Gradio is upgraded.
print("Test 7: a value outside narrowed choices never errors in Gradio's real preprocessing")
import asyncio
from gradio.state_holder import SessionState


def _payload(df):
    return {"headers": list(df.columns), "data": df.values.tolist(), "metadata": None}


dual_df = single_df.assign(mean_ratio_T_over_R=[0.5, 0.6, 0.7])


async def _narrowing_flow(p):
    ss = SessionState(demo)
    _, bf = refresh_for(p)
    shown = [True, True, False, False]
    # Dual table arrives, then the user puts slot 2 on the ratio column
    await demo.process_api(block_fn=bf, inputs=[_payload(dual_df), None, None, None, None, shown],
                           state=ss, request=None)
    # gr.State inputs come from the session, so reveal slot 2 with "+" in this session
    add = hist_fn("_hist_add", by_elem[f"{p}_add"])
    r = await demo.process_api(block_fn=add, inputs=[_payload(dual_df), "mean_target_whole", None, None, None, shown],
                               state=ss, request=None)
    assert r["data"][1] == {"visible": True, "__type__": "update"}, r["data"][1]
    await demo.process_api(block_fn=bf, inputs=[_payload(dual_df), "mean_target_whole", "mean_ratio_T_over_R",
                                                None, None, shown], state=ss, request=None)
    # Single table narrows the choices (no ratio column)
    r = await demo.process_api(block_fn=bf, inputs=[_payload(single_df), "mean_target_whole", "mean_ratio_T_over_R",
                                                    None, None, shown], state=ss, request=None)
    # the frontend still sends the old value (dd.change / a later table change)
    r = await demo.process_api(block_fn=bf, inputs=[_payload(single_df), "mean_target_whole", "mean_ratio_T_over_R",
                                                    None, None, shown], state=ss, request=None)
    assert r["data"][1]["value"] != "mean_ratio_T_over_R", r["data"][1]
    dd1 = [o for o in bf.outputs if o.get_block_name() == 'dropdown'][1]
    pl1 = [o for o in bf.outputs if o.get_block_name() == 'nativeplot'][1]
    draw = hist_fn("_hist_draw", pl1._id)
    r = await demo.process_api(block_fn=draw, inputs=[_payload(single_df), "mean_ratio_T_over_R"], state=ss, request=None)
    assert r["data"][0]["value"] is None, r["data"][0]
    r = await demo.process_api(block_fn=add, inputs=[_payload(single_df), "mean_target_whole", "mean_ratio_T_over_R",
                                                     None, None, shown], state=ss, request=None)
    assert r["data"][2] == {"visible": True, "__type__": "update"}, r["data"][2]  # slot 3 revealed


for p in PREFIXES:
    asyncio.run(_narrowing_flow(p))
# _hist_draw with a non-numeric column (custom value) -> None, no exception
_, bf = refresh_for("hist_int")
pl0 = [o for o in bf.outputs if o.get_block_name() == 'nativeplot'][0]
assert hist_fn("_hist_draw", pl0._id).fn(single_df, "note")["value"] is None
print("  OK")

print("\nAll histogram UI tests passed")
