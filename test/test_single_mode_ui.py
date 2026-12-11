"""
Single/Dual mode radio and the Step-by-Step callbacks that honor it.
"""
import sys
sys.path.insert(0, '.')
import numpy as np
import pandas as pd
from PIL import Image
import dualcellquant.core as core
from dualcellquant.core import extract_single_channel, pil_to_numpy, integrate_and_quantify
from dualcellquant.ui import build_ui

demo = build_ui()
cfg = demo.get_config_file()
fns = demo.fns.values() if isinstance(demo.fns, dict) else demo.fns
STEP_MOD = "dualcellquant.ui_callbacks_stepbystep"


def get_fn(name, module=STEP_MOD):
    return next(f.fn for f in fns
                if getattr(f.fn, "__name__", "") == name and getattr(f.fn, "__module__", "") == module)


rng = np.random.default_rng(0)
H, W = 20, 20
tgt_img = Image.fromarray(rng.integers(1, 250, (H, W, 3), dtype=np.uint8))
ref_img = Image.fromarray(rng.integers(1, 250, (H, W, 3), dtype=np.uint8))
masks = np.zeros((H, W), np.int32)
masks[2:8, 2:8] = 1
masks[11:17, 11:17] = 2
tmask = masks > 0
rmask = np.ones_like(tmask)

print("Test 1: mode radio exists with Single/Dual, default Dual, elem_id mode_radio")
radios = [c for c in cfg['components']
          if c.get('type') == 'radio' and c.get('props', {}).get('elem_id') == 'mode_radio']
assert len(radios) == 1, len(radios)
props = radios[0]['props']
assert [c[0] if isinstance(c, (list, tuple)) else c for c in props['choices']] == ["Single", "Dual"]
assert props['value'] == "Dual"
print("  OK")

print("Test 2: Single segments on Target even with seg_source='reference'")
seen = []
class _M:
    def eval(self, img, **kw):
        seen.append(np.array(img))
        m = np.zeros(img.shape[:2], np.int32); m[5:10, 5:10] = 1
        return m, None, None
core.get_model = lambda use_gpu=False: _M()
_run_seg = get_fn("_run_seg")
out = _run_seg(tgt_img, ref_img, "reference", "gray", 0, 0.4, 0.0, False, False, "Single")
assert len(seen) == 1
np.testing.assert_array_equal(seen[0], extract_single_channel(pil_to_numpy(tgt_img), "gray"))
assert out[3].max() == 1
assert out[-1] != ""  # seg mean text computed on Target
seen.clear()
_run_seg(tgt_img, ref_img, "reference", "gray", 0, 0.4, 0.0, False, False, "Dual")
np.testing.assert_array_equal(seen[0], extract_single_channel(pil_to_numpy(ref_img), "gray"))
print("  OK")

print("Test 3: Single ignores the uploaded Reference in apply-masks and integrate")
_apply = get_fn("_apply_masks_both")
res = _apply(tgt_img, ref_img, masks, "gray", 254, "none", 75.0, 0, "gray", 254, "none", 75.0, 0, "Single")
assert len(res) == 10
assert res[0] is not None and res[2] is not None
assert res[3] is None and res[4] is None and res[5] is None, "ref overlay/TIFF/mask must be None"
assert res[7] == "" and res[9] is None
_integ = get_fn("_integrate_callback")
common = ("gray", "gray", 1.0, 1.0, True, "dark_subtract", 50, 5.0, False, "min-max", 0.0, 7.0, 1e-6, "Whole image")
r_single = _integ(tgt_img, ref_img, masks, res[2], None, *common, res[8], None, "Single")
r_none = _integ(tgt_img, None, masks, res[2], None, *common, res[8], None, "Single")
assert r_single[3].equals(r_none[3])
assert not [c for c in r_single[3].columns if "reference" in c or "ratio" in c]
assert r_single[1] is None and r_single[6] is None and r_single[7] is None
assert r_single[9] == 7.0, "bak_ref left unchanged in Single"
assert r_single[-1] == ""
# a stale ref_mask from a previous Dual run is ignored in Single
r_stale = _integ(tgt_img, ref_img, masks, res[2], rmask, *common, res[8], None, "Single")
assert r_stale[3].equals(r_none[3])
print("  OK")

print("Test 4: Dual regression - integrate returns the full Dual columns")
args = ("gray", "gray", 1.0, 1.0, False, 50, False, "min-max")
dual_cols = list(integrate_and_quantify(tgt_img, ref_img, masks, tmask, rmask, *args,
                                        bg_mode="dark_subtract", bg_dark_pct=5.0, ratio_ref_epsilon=1e-6)[3].columns)
common_off = ("gray", "gray", 1.0, 1.0, False, "dark_subtract", 50, 5.0, False, "min-max", 0.0, 0.0, 1e-6, "Whole image")
r_dual = _integ(tgt_img, ref_img, masks, tmask, rmask, *common_off, None, None, "Dual")
assert list(r_dual[3].columns) == dual_cols
assert any("reference" in c for c in dual_cols)
assert r_dual[-1] != ""
# Dual with a missing ref mask keeps the "Run previous steps first" error
try:
    _integ(tgt_img, ref_img, masks, tmask, None, *common_off, None, None, "Dual")
    assert False, "expected ValueError"
except ValueError as e:
    assert "previous steps" in str(e), e
print("  OK")

print("Test 5: radial profile cache is keyed by mode")
_prof = get_fn("_radial_profile_single_or_all_cb")
pargs = ("gray", "gray", 0, 150, 10, 5, 1, False, True, False, "rolling", 50, 5.0, False, "min-max", 0.0, 0.0, 1e-6, 5, 2)
d = _prof(tgt_img, ref_img, masks, *pargs, None, None, None, None, None, "Whole image", "Dual")
assert "mean_reference" in d[0].columns
assert d[8].get("mode") == "Dual"
s = _prof(tgt_img, ref_img, masks, *pargs, d[5], d[6], d[7], d[8], None, "Whole image", "Single")
assert "mean_reference" not in s[0].columns, "Dual cache must not be reused in Single"
assert s[8].get("mode") == "Single"
# SG smoothing still applied to the Target curve in Single
assert not np.allclose(s[2]["mean_target"].to_numpy(float), s[0]["mean_target"].to_numpy(float), equal_nan=True)
print("  OK")

print("Test 6: Single radial step skips the Reference")
_rad = get_fn("_radial_and_quantify")
ra = _rad(tgt_img, ref_img, masks, 0.0, 150.0, 0, tmask, rmask, "gray", "gray", 1.0, 1.0,
          False, "dark_subtract", 50, 5.0, False, "min-max", 0.0, 0.0, 1e-6, "Whole image", None, None, "Single")
assert not [c for c in ra[5].columns if "reference" in c or "ratio" in c]
assert ra[8] is None and ra[-1] == ""
print("  OK")

print("Test 7: mode is the last input of every Step-by-Step/ROI dep that reads tgt")
mode_id = radios[0]['id']
tgt_ids = {c['id'] for c in cfg['components'] if c.get('props', {}).get('label') == 'Target image'}
step_deps = [f for f in fns if getattr(f.fn, "__module__", "") in (STEP_MOD, "dualcellquant.ui_callbacks_roi")
             and any(i._id in tgt_ids for i in f.inputs)]
assert len(step_deps) >= 10, len(step_deps)
for f in step_deps:
    assert f.inputs[-1]._id == mode_id, f.fn.__name__
print("  OK (%d deps)" % len(step_deps))

print("Test 8: Radial Profile tab honors the mode")
RAD_MOD = "dualcellquant.ui_callbacks_radialprofile"
_quick = get_fn("_run_full_pipeline", RAD_MOD)
qargs = ("target", "gray", 0, 0.4, 0.0, False, False,
         "gray", "none", 75.0, 254, 0,
         "gray", "none", 75.0, 254, 0,
         False, "rolling", 50, 5.0, 0.0, 0.0, False, "min-max",
         0, 150, 10, 5, 1, False, True,
         1e-6, 1.0, 1.0, 5, 2)
o = list(_quick(None, None, *qargs, "Single"))
assert len(o) == 1 and "Please upload a target image." in o[0][0], o
o = list(_quick(tgt_img, None, *qargs, "Dual"))
assert len(o) == 1 and "Please upload both target and reference images." in o[0][0], o
core.get_model = lambda use_gpu=False: _M()
o = list(_quick(tgt_img, ref_img, *qargs, "Single"))[-1]
assert "Error" not in o[0], o[0]
assert o[1] is not None and "mean_target" in o[1].columns
assert not [c for c in o[1].columns if "reference" in c or "ratio" in c]
assert o[6] is not None and not [c for c in o[6].columns if "reference" in c or "ratio" in c]
assert o[9] is None and o[17].get("mode") == "Single"
o = list(_quick(tgt_img, ref_img, *qargs, "Dual"))[-1]
assert "mean_reference" in o[1].columns and o[17].get("mode") == "Dual"
print("  OK")

print("Test 9: Radial Profile cache keyed by normalized mode; peaks skipped in Single")
_upd = get_fn("_update_single_profile", RAD_MOD)
uargs = ("gray", "gray", 0, 150, 10, 5, 1, False, True, False, "rolling", 50, 5.0, False, "min-max", 7.0, 7.0, 1e-6, 5, 2)
dd = _upd(tgt_img, ref_img, masks, *uargs, None, None, None, None, None, "Dual")
assert "mean_reference" in dd[0].columns and dd[8]["mode"] == "Dual"
dn = _upd(tgt_img, ref_img, masks, *uargs, dd[5], dd[6], dd[7], dd[8], None, None)
assert dn[5] is dd[5], "mode=None shares the Dual cache"
ds = _upd(tgt_img, ref_img, masks, *uargs, dd[5], dd[6], dd[7], dd[8], None, "Single")
assert "mean_reference" not in ds[0].columns and ds[8]["mode"] == "Single"
_peaks = get_fn("_compute_peaks", RAD_MOD)
pk = _peaks(dd[0], None, 0.0, 100.0, 1, False, True, "global_max", 5, 2, 0.001, "Single")
assert pk[1] is None and pk[3] is None and pk[0]["value"].empty
print("  OK")

print("Test 10: Step-by-Step Dual without a Reference raises a readable error")
for fn_, a_ in ((_run_seg, (tgt_img, None, "target", "gray", 0, 0.4, 0.0, False, False, "Dual")),
                (_apply, (tgt_img, None, masks, "gray", 254, "none", 75.0, 0, "gray", 254, "none", 75.0, 0, "Dual"))):
    try:
        fn_(*a_)
        assert False, "expected ValueError"
    except ValueError as e:
        assert "upload a reference image" in str(e), e
print("  OK")

print("Test 11: mode.change toggles Reference/ratio/peak UI in both tabs")
UI_MOD = "dualcellquant.ui"
by_label = {}
for c in cfg['components']:
    by_label.setdefault(c.get('props', {}).get('label'), []).append(c['id'])
by_elem = {c.get('props', {}).get('elem_id'): c['id'] for c in cfg['components']}
vis_deps = [d for d in cfg['dependencies']
            if [mode_id, "change"] in [list(t) for t in d['targets']] and d.get('backend_fn')]
assert len(vis_deps) == 1, len(vis_deps)
vouts = set(vis_deps[0]['outputs'])
must = (by_label["Reference image"] + by_label["Segment on"]
        + by_label["Ratio (Target/Reference) on AND mask"]
        + [by_elem["peak_section"], by_elem["peak_section_q"]])
assert len(must) == 7, must
missing = [i for i in must if i not in vouts]
assert not missing, missing
print("  OK")

print("Test 12: _apply_mode_visibility hides in Single, shows in Dual, relabels")
_vis = get_fn("_apply_mode_visibility", UI_MOD)
vis_bf = next(f for f in fns if f.fn is _vis)
BG0 = ("dark_subtract", "dark_subtract")  # default BG methods of both tabs
single_u, dual_u = _vis("Single", *BG0), _vis("Dual", *BG0)
assert len(single_u) == len(dual_u) == len(vis_bf.outputs)
# Single-only components (shown in Single, hidden in Dual) are checked in Test 20
SINGLE_ONLY = {"examples_single", "examples_single_q"}
_keep = [getattr(o, 'elem_id', None) not in SINGLE_ONLY for o in vis_bf.outputs]
single_u = [u for u, k in zip(single_u, _keep) if k]
dual_u_all, dual_u = dual_u, [u for u, k in zip(dual_u, _keep) if k]
_outs = [o for o, k in zip(vis_bf.outputs, _keep) if k]
s_vis = [u['visible'] for u in single_u if 'visible' in u]
d_vis = [u['visible'] for u in dual_u if 'visible' in u]
assert len(s_vis) >= 20 and not any(s_vis), s_vis
assert len(d_vis) == len(s_vis) and all(d_vis)
assert all(u['visible'] for u, k in zip(_vis(None, *BG0), _keep) if k and 'visible' in u), "None means Dual"
apply_btn = next(o for o in vis_bf.outputs if getattr(o, 'value', None) == "2. Apply Target & Reference masks")
i_btn = _outs.index(apply_btn)
assert single_u[i_btn]['value'] == "2. Apply Target mask"
assert dual_u[i_btn]['value'] == "2. Apply Target & Reference masks"
# every hidden component starts visible (the Dual default), so no-change restores stay correct
comps_ = {c['id']: c for c in cfg['components']}
for o, u in zip(_outs, dual_u):
    if 'visible' in u:
        assert comps_[o._id]['props'].get('visible', True) is True, o
print("  OK (%d hidden)" % len(s_vis))

print("Test 13: Step-by-Step peak difference is skipped in Single")
_pd = get_fn("_peak_diff_cb")
pd_bf = next(f for f in fns if f.fn is _pd)
assert pd_bf.inputs[-1]._id == mode_id
pdr = _pd(dd[0], None, 0.0, 100.0, 1, False, True, 5, 2, "global_max", 0.001, "Single")
assert pdr[0]["value"].empty and pdr[1] is None and pdr[3] is None
print("  OK")

print("Test 14: mode is persisted (load, tab switch, save, reset)")
deps_ = cfg['dependencies']
loads = [d for d in deps_ if not d.get('backend_fn') and mode_id in d['outputs'] and 's.mode' in (d.get('js') or '')]
assert len(loads) >= 4, len(loads)  # two page loads + two tab switches
saves = [d for d in deps_ if not d.get('backend_fn') and d['inputs'] == [mode_id] and "s['mode']" in (d.get('js') or '')]
assert len(saves) == 1, len(saves)
resets = [d for d in deps_ if not d.get('backend_fn') and mode_id in d['outputs'] and 'removeItem' in (d.get('js') or '')]
assert len(resets) == 1
print("  OK")

print("Test 15: Radial Profile tab SG table is smoothed in Single (shared SG helper)")
assert not np.allclose(ds[2]["mean_target"].to_numpy(float), ds[0]["mean_target"].to_numpy(float), equal_nan=True), \
    "Single SG table must differ from RAW"
assert np.allclose(ds[2]["std_target"].to_numpy(float), ds[0]["std_target"].to_numpy(float), equal_nan=True) \
    if "std_target" in ds[0].columns else True
# Dual SG table unchanged: target/reference both smoothed
assert not np.allclose(dd[2]["mean_reference"].to_numpy(float), dd[0]["mean_reference"].to_numpy(float), equal_nan=True)
from dualcellquant.visualization import apply_sg_to_profile_df
assert apply_sg_to_profile_df(ds[0], 5, 2).equals(ds[2])
assert apply_sg_to_profile_df(dd[0], 5, 2).equals(dd[2])
print("  OK")

print("Test 16: Reference BG box visibility = BG-method rule AND not Single")
_bgi = get_fn("_pp_bg_mode_changed_int")
_bgq = get_fn("_pp_bg_mode_changed_q", RAD_MOD)
for bf_name, fn_, n_ref in (("_pp_bg_mode_changed_int", _bgi, 3), ("_pp_bg_mode_changed_q", _bgq, 3)):
    bf_ = next(f for f in fns if f.fn is fn_)
    assert bf_.inputs[-1]._id == mode_id, bf_name
    for bgm in ("rolling", "dark_subtract", "manual"):
        old_rule = bgm in ("manual", "dark_subtract")
        d_u = fn_(bgm, "Dual")
        assert d_u[n_ref]["visible"] is old_rule, (bf_name, bgm)
        assert d_u[2]["visible"] is old_rule, (bf_name, bgm)  # Target BG box unchanged
        assert fn_(bgm, None)[n_ref]["visible"] is old_rule
        s_u = fn_(bgm, "Single")
        assert s_u[n_ref]["visible"] is False, (bf_name, bgm)
        assert s_u[2]["visible"] is old_rule, "Target BG box ignores the mode"
        # everything except the Reference box matches Dual
        assert [u for i, u in enumerate(s_u) if i != n_ref] == [u for i, u in enumerate(d_u) if i != n_ref]
# mode.change reads both BG methods and sets bak_ref/bak_ref_q accordingly
bak_ref_c = next(o for o in vis_bf.outputs if getattr(o, 'label', None) == "Reference background")
bak_ref_q_c = next(o for o in vis_bf.outputs if getattr(o, 'label', None) == "Ref BG")
bg_ids = {c['id'] for c in cfg['components'] if c.get('props', {}).get('label') == 'BG method'}
assert len(bg_ids) == 2 and set(i._id for i in vis_bf.inputs[1:]) == bg_ids and vis_bf.inputs[0]._id == mode_id
i_r, i_q = vis_bf.outputs.index(bak_ref_c), vis_bf.outputs.index(bak_ref_q_c)
for bgm in ("manual", "dark_subtract", "rolling"):
    u = _vis("Single", bgm, bgm)
    assert u[i_r]["visible"] is False and u[i_q]["visible"] is False, bgm
# Single -> Dual with rolling keeps the Reference box hidden (pre-change rule for rolling)
u = _vis("Dual", "rolling", "rolling")
assert u[i_r]["visible"] is False and u[i_q]["visible"] is False
u = _vis("Dual", "manual", "rolling")
assert u[i_r]["visible"] is True and u[i_q]["visible"] is False
u = _vis("Dual", "rolling", "dark_subtract")
assert u[i_r]["visible"] is False and u[i_q]["visible"] is True
print("  OK")

print("Test 17: Dual without a Reference raises the readable error in every callback family")
ROI_MOD = "dualcellquant.ui_callbacks_roi"
_rprof = get_fn("_radial_profile_cb")
_build = get_fn("_on_build", ROI_MOD)
cases = {
    "integrate": (_integ, (tgt_img, None, masks, tmask, None, *common_off, None, None, "Dual")),
    "radial": (_rad, (tgt_img, None, masks, 0.0, 150.0, 0, tmask, None, "gray", "gray", 1.0, 1.0,
                      False, "dark_subtract", 50, 5.0, False, "min-max", 0.0, 0.0, 1e-6, "Whole image", None, None, "Dual")),
    "profile": (_rprof, (tgt_img, None, masks, *pargs, "Whole image", "Dual")),
    "profile_single_or_all": (_prof, (tgt_img, None, masks, *pargs, None, None, None, None, None, "Whole image", "Dual")),
    "roi_build": (_build, (tgt_img, None, masks, 0, 0, 19, 19, 0.0, 150.0, 0, tmask, None, "gray", "gray", 1.0, 1.0,
                           False, "dark_subtract", 50, 5.0, False, "min-max", 0.0, 0.0, 1e-6, "Whole image", None, None, "Dual")),
    "radial_tab_profile": (_upd, (tgt_img, None, masks, *uargs, None, None, None, None, None, "Dual")),
}
for name_, (fn_, a_) in cases.items():
    try:
        fn_(*a_)
        assert False, "expected ValueError: " + name_
    except ValueError as e:
        assert "Please upload a reference image (or switch to Single mode)." in str(e), (name_, e)
# Single with no Reference still runs
assert _rprof(tgt_img, None, masks, *pargs, "Whole image", "Single")[0] is not None
assert _build(tgt_img, None, masks, 0, 0, 19, 19, 0.0, 150.0, 0, tmask, None, "gray", "gray", 1.0, 1.0,
              False, "dark_subtract", 50, 5.0, False, "min-max", 0.0, 0.0, 1e-6, "Whole image", None, None, "Single")[3] is not None
print("  OK")

print("Test 18: Radial tab profile with no masks returns one value per output")
upd_bf = next(f for f in fns if f.fn is _upd)
r0 = _upd(tgt_img, ref_img, None, *uargs, "c_df", "c_csv", "c_plot", "c_params", None, "Dual")
assert len(r0) == len(upd_bf.outputs) == 9, len(r0)
assert r0[:5] == (None,) * 5 and r0[5:] == ("c_df", "c_csv", "c_plot", "c_params")
print("  OK")

print("Test 19: Radial tab Peak Analysis tip only in Dual")
core.get_model = lambda use_gpu=False: _M()
o_s = list(_quick(tgt_img, ref_img, *qargs, "Single"))[-1]
assert "Peak Analysis" not in o_s[0], o_s[0]
o_d = list(_quick(tgt_img, ref_img, *qargs, "Dual"))[-1]
assert "Peak Analysis" in o_d[0], o_d[0]
print("  OK")

print("Test 20: sample images follow the mode (Single loads only the Target sample)")
ex_s, ex_sq = by_elem.get("examples_single"), by_elem.get("examples_single_q")
assert ex_s and ex_sq, "Single-mode Examples datasets missing"
for eid in (ex_s, ex_sq):
    props = comps_[eid]['props']
    assert props.get('visible', True) is False, "Single examples must start hidden (Dual default)"
    assert len(props['components']) == 1, props['components']   # Target only
ex_dual = [c['id'] for c in cfg['components'] if c.get('type') == 'dataset'
           and c['id'] not in (ex_s, ex_sq)]
assert len(ex_dual) == 2, ex_dual
s_all, d_all = _vis("Single", *BG0), dual_u_all
pos = {o._id: i for i, o in enumerate(vis_bf.outputs)}
for eid in (ex_s, ex_sq):
    assert s_all[pos[eid]]['visible'] is True and d_all[pos[eid]]['visible'] is False
for eid in ex_dual:
    assert s_all[pos[eid]]['visible'] is False and d_all[pos[eid]]['visible'] is True
print("  OK")

print("\nAll Single mode UI tests passed")
