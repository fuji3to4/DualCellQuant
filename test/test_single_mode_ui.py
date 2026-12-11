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
assert not np.allclose(s[2]["mean_target"].to_numpy(float), s[0]["mean_target"].to_numpy(float))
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

print("\nAll Single mode UI tests passed")
