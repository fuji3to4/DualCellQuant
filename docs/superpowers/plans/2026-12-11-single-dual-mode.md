# Single / Dual Mode Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a `Single / Dual` mode radio above the tabs so the whole pipeline runs on the Target image alone, with library functions accepting `reference_img=None`.

**Architecture:** One UI, one set of functions. Library functions in `core.py`, `radial.py`, `visualization.py` and the ROI helpers grow a `reference_img=None` path that skips Reference and ratio work. A tiny `dualcellquant/mode.py` holds the mode constants and the "ignore the Reference in Single" rule. Every pipeline callback takes the mode radio as an extra input; a `mode.change` handler toggles visibility of Reference/ratio/peak-difference components.

**Tech Stack:** Python 3.11, Gradio 5.x, NumPy, pandas, matplotlib, Cellpose. Tests are plain scripts with `assert` + `print("  OK")`, run as `uv run python test/<file>.py` from the repo root (see `test/test_selection_mask.py`).

**Spec:** `docs/superpowers/specs/2026-12-11-single-dual-mode-design.md`

## Global Constraints

- Mode radio: `gr.Radio(["Single", "Dual"], value="Dual", label="Mode")`, placed above `gr.Tabs()`; default `Dual`; persisted in localStorage under the existing `SETTINGS_KEY` with key `mode`; "Reset All Parameters" resets it to `Dual`.
- In Single mode a callback treats the Reference as `None` even if an image is uploaded; segmentation is always on Target (a stored `seg_source="reference"` is ignored).
- Dual mode outputs, return shapes and CSV column names must not change at all.
- Single-mode tables keep Dual column names for the columns that remain and omit every column whose name contains `reference` or `ratio`.
- `integrate_and_quantify` keeps returning 8 values; in Single, `overlay_ref`, `ref_on_and`, `ratio_overlay` are `None`.
- `reference_img` and `ref_mask` are `None` only together; passing one without the other raises `ValueError`.
- Peak Difference code stays; it is only hidden/not called in Single.

## Review Focus

1. **Page reload with `mode="Single"` saved** → after load, Reference components are hidden (the JS restore must trigger `mode.change`). Test: Task 6 wiring test asserts a dependency triggered by the mode radio's `change` outputs the `ref` image component; manual check in Task 7.
2. **Stale Reference image uploaded, then switch to Single** → results equal a run with no Reference uploaded. Test: Task 4 `test_single_ignores_uploaded_reference`.
3. **Run profile in Dual, switch to Single, run profile again** → cached Dual profile is not reused. Test: Task 4 `test_profile_cache_keyed_by_mode`.
4. **Saved `seg_source="reference"` in Single** → segments on Target, no error. Test: Task 4 `test_single_segments_on_target`.
5. **Single mode, Target missing** → readable error ("Please upload a target image."), not a `NoneType` crash. Test: Task 5 `test_quick_pipeline_single_requires_target`.

---

### Task 1: Core functions accept no Reference

**Files:**
- Modify: `dualcellquant/core.py` (`run_segmentation` ~340, `build_selection_mask` ~488, `integrate_and_quantify` ~522)
- Test: `test/test_single_mode_core.py`

**Interfaces:**
- Produces:
  - `run_segmentation(target_img, reference_img: Image | None, seg_source, ...)` — `reference_img=None` → segment on Target, no size check, `seg_source` ignored.
  - `build_selection_mask(masks, tgt_mask, ref_mask: np.ndarray | None, ...)` — `ref_mask=None` → base mask is `tgt_mask`.
  - `integrate_and_quantify(target_img, reference_img: Image | None, masks, tgt_mask, ref_mask: np.ndarray | None, ...)` → same 8-tuple; Single: positions 1, 6, 7 are `None`, df has no `reference`/`ratio` columns.

- [ ] **Step 1: Write the failing tests** in `test/test_single_mode_core.py` (fixture: 20×20, two square cells, random RGB `tgt_img`, `tgt_mask` = cells minus one pixel):

```python
# build_selection_mask
assert np.array_equal(build_selection_mask(masks, t, None), t)
assert np.array_equal(build_selection_mask(masks, t, None, roi_mask, roi_labels),
                      build_selection_mask(masks, t, np.ones_like(t), roi_mask, roi_labels))

# integrate_and_quantify, Single
out = integrate_and_quantify(tgt_img, None, masks, t, None, "gray", "gray", 1.0, 1.0,
                             False, 50, False, "min-max")
assert len(out) == 8
ov_t, ov_r, tiff, df, csv, t_on, r_on, ratio = out
assert ov_r is None and r_on is None and ratio is None
assert not [c for c in df.columns if "reference" in c or "ratio" in c]
assert {"label", "area_and_px", "mean_target_on_mask", "mean_target_whole"} <= set(df.columns)
assert list(pd.read_csv(csv).columns) == list(df.columns)

# Target values equal a Dual baseline with all-true ref_mask
dual_df = integrate_and_quantify(tgt_img, tgt_img, masks, t, np.ones_like(t), "gray", "gray",
                                 1.0, 1.0, False, 50, False, "min-max")[3]
for c in df.columns:
    np.testing.assert_allclose(df[c].to_numpy(float), dual_df[c].to_numpy(float))

# Mismatched None raises
for args in [(tgt_img, None, masks, t, np.ones_like(t)), (tgt_img, tgt_img, masks, t, None)]:
    try:
        integrate_and_quantify(*args, "gray", "gray", 1.0, 1.0, False, 50, False, "min-max")
        assert False, "expected ValueError"
    except ValueError:
        pass

# run_segmentation with stubbed model (no Cellpose download)
import dualcellquant.core as core
class _M:
    def eval(self, img, **kw):
        m = np.zeros(img.shape[:2], np.int32); m[5:10, 5:10] = 1
        return m, None, None
core.get_model = lambda use_gpu=False: _M()
_, _, _, m = core.run_segmentation(tgt_img, None, "reference", "gray", 0, 0.4, 0.0, False, drop_edge_cells=False)
assert m.max() == 1
```

- [ ] **Step 2: Run it to verify it fails**

Run: `uv run python test/test_single_mode_core.py`
Expected: FAIL (e.g. `TypeError`/`AttributeError` on `None & ...` in `build_selection_mask`).

- [ ] **Step 3: Implement the `None` paths in `dualcellquant/core.py`**

`integrate_and_quantify`: replace the current `ref_mask is None` early error with the together-or-neither check, skip Reference preprocessing/extraction when `reference_img is None`, use `tgt_mask` as `and_mask`, build rows without the `*_reference_*` and `*ratio*` keys (keep key order of the remaining ones), skip the ratio image. Keep the existing `masks is None or tgt_mask is None` error.

- [ ] **Step 4: Run the new test and the existing core tests**

Run: `uv run python test/test_single_mode_core.py && uv run python test/test_selection_mask.py && uv run python test/test_mask_mean_stats.py && uv run python test/test_dark_region.py`
Expected: all print `OK`, exit 0.

- [ ] **Step 5: Commit**

```bash
git add dualcellquant/core.py test/test_single_mode_core.py
git commit -m "feat: core functions accept reference_img=None (Single mode)"
```

---

### Task 2: Radial profiles and plots accept no Reference

**Files:**
- Modify: `dualcellquant/radial.py` (`_radial_profile_analysis_impl` ~166, `radial_profile_single` ~464, `radial_profile_all_cells` ~653)
- Modify: `dualcellquant/visualization.py` (`plot_radial_profile_with_peaks` ~233)
- Test: `test/test_single_mode_radial.py`

**Interfaces:**
- Produces: `radial_profile_analysis(_px)`, `radial_profile_single`, `radial_profile_all_cells` accept `reference_img=None`; return shapes unchanged (`(df, csv_path, plot)` / `(df, csv_path)`); in Single the df has no `reference`/`ratio` columns, plots draw only the Target curve and no twin ratio axis. `plot_radial_profile_with_peaks(df, ...)` draws no Reference/ratio when `"mean_reference" not in df.columns`, regardless of `show_ratio`.

- [ ] **Step 1: Write the failing tests** in `test/test_single_mode_radial.py` (same 20×20 fixture as Task 1):

```python
NOREF = lambda df: not [c for c in df.columns if "reference" in c or "ratio" in c]
common = dict(pp_bg_enable=False, pp_bg_radius=50, pp_norm_enable=False, pp_norm_method="min-max")

df, csv, plot = radial_profile_analysis(tgt_img, None, masks, "gray", "gray", 0, 150, 10, 5, **common)
assert NOREF(df) and "mean_target" in df.columns and isinstance(plot, Image.Image)
dual = radial_profile_analysis(tgt_img, tgt_img, masks, "gray", "gray", 0, 150, 10, 5, **common)[0]
np.testing.assert_allclose(df["mean_target"], dual["mean_target"])

df1, _, p1 = radial_profile_single(tgt_img, None, masks, 1, "gray", "gray", 0, 150, 10, 5, **common)
assert NOREF(df1) and isinstance(p1, Image.Image)

dfa, _ = radial_profile_all_cells(tgt_img, None, masks, "gray", "gray", 0, 150, 10, 5, **common)
assert NOREF(dfa) and set(dfa["label"]) == {1, 2}

img = plot_radial_profile_with_peaks(dfa, None, show_ratio=True)   # must not KeyError
assert img is not None
```

(Check `plot_radial_profile_with_peaks`'s real positional/keyword parameters and adjust the last call to match; the assertion is "Single-mode df plots without error".)

- [ ] **Step 2: Run it to verify it fails**

Run: `uv run python test/test_single_mode_radial.py`
Expected: FAIL (error from `pil_to_numpy_native(None)` or `extract_single_channel`).

- [ ] **Step 3: Implement the `None` paths** in the three radial functions (skip Reference preprocessing, sums, ratio loop, Reference/ratio columns and curves) and in `plot_radial_profile_with_peaks` (gate every Reference/ratio block on `"mean_reference" in df.columns`).

- [ ] **Step 4: Run the new test and existing radial tests**

Run: `uv run python test/test_single_mode_radial.py && uv run python test/test_peak_diff.py && uv run python test/test_refactor.py`
Expected: all exit 0.

- [ ] **Step 5: Commit**

```bash
git add dualcellquant/radial.py dualcellquant/visualization.py test/test_single_mode_radial.py
git commit -m "feat: radial profiles and plots accept reference_img=None"
```

---

### Task 3: Mode helper and ROI helpers

**Files:**
- Create: `dualcellquant/mode.py`
- Modify: `dualcellquant/ui_callbacks_roi.py` (`recompute_roi_preview` ~26, `build_roi_and_quantify` ~47)
- Test: `test/test_single_mode_helpers.py`

**Interfaces:**
- Produces (in `dualcellquant/mode.py`):
  - `SINGLE = "Single"`, `DUAL = "Dual"`, `MODE_CHOICES = [SINGLE, DUAL]`, `DEFAULT_MODE = DUAL`
  - `is_single(mode) -> bool` — `True` only for `"Single"`; `None`/unknown → `False` (Dual).
  - `effective_reference(mode, ref_img) -> Image | None` — `None` in Single, else `ref_img`.
- Produces (ROI): `recompute_roi_preview(tgt_img, ref_img=None, ...)` returns `None` as `ref_preview` when `ref_img is None` (still early-returns when `tgt_img` or `masks` is None). `build_roi_and_quantify(..., ref_img=None, ref_mask=None, ...)` passes the `None`s through to `integrate_and_quantify`.

- [ ] **Step 1: Write the failing tests**

```python
from dualcellquant.mode import SINGLE, DUAL, MODE_CHOICES, DEFAULT_MODE, is_single, effective_reference
assert MODE_CHOICES == ["Single", "Dual"] and DEFAULT_MODE == "Dual"
assert is_single("Single") and not is_single("Dual") and not is_single(None)
assert effective_reference("Single", ref_img) is None
assert effective_reference("Dual", ref_img) is ref_img

nx0, ny0, nx1, ny1, tp, rp, text = recompute_roi_preview(tgt_img, None, masks, 1, 1, 7, 7)
assert isinstance(tp, Image.Image) and rp is None and text == "Selected cells: 1"
```

plus one `build_roi_and_quantify` call with `ref_img=None, ref_mask=None` (copy the argument list from the Dual call in `test/test_roi_callbacks.py`) asserting the returned df has no `reference`/`ratio` columns and the ref overlay / ref-on / ratio outputs are `None`.

- [ ] **Step 2: Run to verify it fails**

Run: `uv run python test/test_single_mode_helpers.py`
Expected: FAIL with `ModuleNotFoundError: dualcellquant.mode`.

- [ ] **Step 3: Create `mode.py` and update the two ROI helpers.**

- [ ] **Step 4: Run new and existing ROI tests**

Run: `uv run python test/test_single_mode_helpers.py && uv run python test/test_roi_callbacks.py && uv run python test/test_roi_preview.py && uv run python test/test_roi_rectangle.py`
Expected: all exit 0.

- [ ] **Step 5: Commit**

```bash
git add dualcellquant/mode.py dualcellquant/ui_callbacks_roi.py test/test_single_mode_helpers.py
git commit -m "feat: mode helper; ROI helpers accept no Reference"
```

---

### Task 4: Mode radio + Step-by-Step callbacks honor the mode

**Files:**
- Modify: `dualcellquant/ui.py` (create the radio above `gr.Tabs()`; add it as `'mode'` to `stepbystep_components`, `roi_components`, `radialprofile_components`)
- Modify: `dualcellquant/ui_callbacks_stepbystep.py`, `dualcellquant/ui_callbacks_roi.py` (`create_roi_callbacks`)
- Test: `test/test_single_mode_ui.py`

**Interfaces:**
- Consumes: `effective_reference`, `is_single` (Task 3); `None` paths (Tasks 1–3).
- Produces: component `mode` (`gr.Radio`, `elem_id="mode_radio"`) created in `build_ui`, available as `components['mode']`. Every Step-by-Step/ROI callback that today takes `ref_img` takes `mode` as an **extra last input** and does `ref_img = effective_reference(mode, ref_img)` first. In Single: `_run_seg` / `_relabel_cb` segment on Target; `_apply_masks_both` skips the Reference `apply_mask` and returns `None` for ref overlay/TIFF/mask and `""` for its mean text; integrate/radial skip `compute_dark_background` for Reference; profile cache params dict includes `mode=str(mode)`.

- [ ] **Step 1: Write the failing tests** in `test/test_single_mode_ui.py`. Build the app and pull callbacks out by function name:

```python
from dualcellquant.ui import build_ui
demo = build_ui()
fns = demo.fns.values() if isinstance(demo.fns, dict) else demo.fns
def get_fn(name):
    return next(f.fn for f in fns if getattr(f.fn, "__name__", "") == name)
```

Tests (stub `dualcellquant.core.get_model` and the `run_segmentation` name imported into `ui_callbacks_stepbystep` as in Task 1):
- `test_mode_radio_exists`: config has a radio with `choices` Single/Dual, value `"Dual"`, `elem_id == "mode_radio"`.
- `test_single_segments_on_target`: `_run_seg(tgt, ref, "reference", ..., "Single")` → masks come from the Target (stub returns a mask derived from the image it receives; assert it received the Target array).
- `test_single_ignores_uploaded_reference`: `_apply_masks_both(tgt, ref, masks, ..., "Single")` → ref overlay / ref mask are `None`; `_integrate_callback(tgt, ref, ..., ref_mask=None, ..., "Single")` df equals the one from `ref=None`.
- `test_profile_cache_keyed_by_mode`: call `_radial_profile_single_or_all_cb` in Dual, take its returned cache params, call again in Single passing that cache → returned df has no `mean_reference` column (cache not reused).
- Dual regression: `_integrate_callback(..., "Dual")` returns the same columns as before (the full Dual list from `integrate_and_quantify`).

- [ ] **Step 2: Run to verify it fails**

Run: `uv run python test/test_single_mode_ui.py`
Expected: FAIL at `test_mode_radio_exists`.

- [ ] **Step 3: Add the radio in `ui.py` and thread `mode` through the Step-by-Step and ROI callbacks** (append `mode` to each `inputs=[...]`; JS-preprocessed ROI inputs in `create_roi_callbacks` must pass the extra arg through unchanged).

- [ ] **Step 4: Run the new test plus the wiring test**

Run: `uv run python test/test_single_mode_ui.py && uv run python test/test_ui_event_wiring.py && uv run python test/test_roi_callbacks.py`
Expected: all exit 0.

- [ ] **Step 5: Commit**

```bash
git add dualcellquant/ui.py dualcellquant/ui_callbacks_stepbystep.py dualcellquant/ui_callbacks_roi.py test/test_single_mode_ui.py
git commit -m "feat: mode radio; Step-by-Step and ROI callbacks honor Single mode"
```

---

### Task 5: Radial Profile tab honors the mode

**Files:**
- Modify: `dualcellquant/ui_callbacks_radialprofile.py` (`_run_full_pipeline` ~103, `_update_single_profile` ~375)
- Test: `test/test_single_mode_ui.py` (append)

**Interfaces:**
- Consumes: `components['mode']` (Task 4), Tasks 1–3.
- Produces: `_run_full_pipeline(..., mode)` and `_update_single_profile(..., mode)` take `mode` as the extra last input. Single: input check is Target-only with message `"❌ Please upload a target image."`; Step 2 skips the reference mask; integrate/profile run with `reference_img=None`; peak computation is not run; cache params include `mode`. Dual: unchanged, including the existing "Please upload both target and reference images." message.

- [ ] **Step 1: Append failing tests**
  - `test_quick_pipeline_single_requires_target`: `_run_full_pipeline(None, None, ..., "Single")` → first output contains `"Please upload a target image."`.
  - `test_quick_pipeline_single_runs`: with stubbed segmentation, `_run_full_pipeline(tgt, None, ..., "Single")` → the profile df output has no `reference`/`ratio` columns and no exception.
  - `test_quick_pipeline_dual_requires_both`: `_run_full_pipeline(tgt, None, ..., "Dual")` → message still contains `"Please upload both target and reference images."`.

- [ ] **Step 2: Run to verify they fail**

Run: `uv run python test/test_single_mode_ui.py`
Expected: FAIL at `test_quick_pipeline_single_requires_target`.

- [ ] **Step 3: Thread `mode` through the Radial Profile tab callbacks.**

- [ ] **Step 4: Run tests**

Run: `uv run python test/test_single_mode_ui.py && uv run python test/test_ui_event_wiring.py`
Expected: exit 0.

- [ ] **Step 5: Commit**

```bash
git add dualcellquant/ui_callbacks_radialprofile.py test/test_single_mode_ui.py
git commit -m "feat: Radial Profile tab honors Single mode"
```

---

### Task 6: Visibility toggle, labels and persistence

**Files:**
- Modify: `dualcellquant/ui.py`
- Test: `test/test_single_mode_ui.py` (append)

**Interfaces:**
- Consumes: `mode` radio (Task 4), `is_single` (Task 3).
- Produces: `mode.change(fn=_apply_mode_visibility, inputs=mode, outputs=[...])` returning `gr.update(visible=not single)` for every component the spec's "Hidden in Single mode" list names (in both tabs; wrap groups such as the Reference settings column and Peak Difference sections in a `gr.Column`/`gr.Group` so one update hides each), plus `gr.update(value=...)` for labels that mention Reference/AND (e.g. button `"2. Apply Target mask"` in Single, `"2. Apply Target & Reference masks"` in Dual). Mode added to every localStorage load/save/reset JS list (ui.py ~561, ~578–608, ~627, ~657, ~913, ~931–944) under key `mode`.

- [ ] **Step 1: Append failing tests**
  - `test_mode_change_toggles_reference`: in `demo.get_config_file()`, find the dependency whose `targets` include `(mode_id, "change")`; assert its `outputs` include the ids of `ref`, `ref_quick`, `ratio_img`, `seg_source`, and the Peak Difference containers.
  - `test_apply_mode_visibility_values`: `get_fn("_apply_mode_visibility")("Single")` → every `visible` value is `False` (for components hidden in Single); `("Dual")` → all `True`.
  - `test_mode_persisted`: the string `"mode"` appears as a settings key in the JS of the load, save and reset dependencies (search the `js` fields of deps for `s.mode` or `'mode'`, matching however the existing keys are written).

- [ ] **Step 2: Run to verify they fail**

Run: `uv run python test/test_single_mode_ui.py`
Expected: FAIL at `test_mode_change_toggles_reference`.

- [ ] **Step 3: Implement visibility handler, labels and persistence in `ui.py`.** The JS load path sets the radio via `outputs`, which fires `mode.change`, so reload restores visibility (Review Focus 1).

- [ ] **Step 4: Run all tests**

Run: `for f in test/test_*.py; do uv run python "$f" || echo "FAILED $f"; done`
Expected: no `FAILED` lines.

- [ ] **Step 5: Commit**

```bash
git add dualcellquant/ui.py test/test_single_mode_ui.py
git commit -m "feat: Single mode hides Reference/ratio/peak UI; mode persisted"
```

---

### Task 7: README and manual check

**Files:**
- Modify: `README.md` (the "Two workflows are available via tabs" block near the top, and any later "Single image" section)

- [ ] **Step 1: Replace the stale "Single image tab" text** with a short description of the Mode radio: Dual = Target + Reference (AND mask, ratios); Single = Target only (Target mask, Target columns only; no ratio or peak difference).

- [ ] **Step 2: Manual browser check.** Run `uv run python dualCellQuant.py`, then for each of Dual and Single on the example images: run Steps 1–4, ROI quantify, radial profile; in Radial Profile tab run the full pipeline. Confirm: Single hides every Reference/ratio/peak component; Single CSVs have no reference/ratio columns; Dual looks exactly as before; switching to Single, reloading the page keeps Single and keeps Reference hidden.

- [ ] **Step 3: Commit**

```bash
git add README.md
git commit -m "docs: describe Single/Dual mode"
```
