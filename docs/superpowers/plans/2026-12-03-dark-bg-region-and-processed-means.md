# Dark-BG Region, Processed Means, Visibility Fix — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let dark_subtract compute its background from whole image / outside / inside Cellpose cells, show post-processing means under steps 3–4 (no "(raw)" anywhere), and make mode-dependent controls show correctly on page load.

**Architecture:** An optional `bg_region_mask` keyword (bool array, `None` = whole image) is threaded from `background_correction` / `compute_dark_background` / `preprocess_for_processing` through `integrate_and_quantify` and the radial-profile functions; only Step-by-step callbacks pass a non-None mask, built by `dark_region_mask(masks, region)`. Step 3/4 callbacks re-run `preprocess_for_processing` (native scale) to compute display means. The visibility bug is fixed after confirming its cause in a browser.

**Tech Stack:** Python, NumPy, Pillow, Gradio 5.x. Tests are plain scripts in `test/`, run with `PYTHONIOENCODING=utf-8 uv run python test/<file>.py` (module-level asserts + `print("  OK")`, like `test/test_mask_mean_stats.py`).

**Spec:** `docs/superpowers/specs/2026-12-03-dark-bg-region-and-processed-means-design.md`

## Global Constraints

- Region choices, exact strings: `"Whole image"` (default), `"Outside Cellpose cells"`, `"Inside Cellpose cells"`. Radio label: `"Dark BG region"`.
- Inside = `masks > 0`, outside = `masks == 0`, from the full `masks_state` (never ROI-filtered masks).
- Dark % stays clipped to 0–50.
- Empty region or `masks is None` → whole image.
- `bg_region_mask=None` must reproduce current results exactly; Radial Profile tab and Quick tabs never pass it.
- Mean text: `Mean — in mask: {in} / outside: {out}`, numbers `f"{v:.6g}"`, empty side `n/a`, missing input `""`.
- Return values of `integrate_and_quantify` and the radial functions do not change.
- New Gradio inputs/outputs are appended at the end of existing lists (keeps positions stable).

## Review Focus

- Masks shape ≠ image shape (stale masks after loading a new image) → `dark_region_mask`/background code falls back to whole image instead of raising. Test in Task 1.
- RGB image: region percentile applied per channel with the same 2-D mask. Test in Task 1.
- Profile cache in `_radial_profile_single_or_all_cb` reused after region changes → stale profile. Region must be part of `cur_params`. Checked in Task 4 Step 4.
- Settings restore with an old localStorage blob lacking `pp_dark_region` → defaults to `"Whole image"`. Checked in Task 5 browser step.
- Region = Outside with normalization on → step-3 means are post-normalization values (may be negative); text still renders. Test in Task 3.

---

### Task 1: Region-aware dark background in core

**Files:**
- Modify: `dualcellquant/core.py` — `background_correction` (~90), `preprocess_for_processing` (~146), `compute_dark_background` (~165), `integrate_and_quantify` (4 `preprocess_for_processing` calls)
- Modify: `dualcellquant/__init__.py` (export `dark_region_mask`, `DARK_REGION_CHOICES`)
- Test: `test/test_dark_region.py`

**Interfaces:**
- Produces:
  - `DARK_REGION_CHOICES: list[str] = ["Whole image", "Outside Cellpose cells", "Inside Cellpose cells"]`
  - `dark_region_mask(masks: np.ndarray | None, region: str | None) -> np.ndarray | None` — None for whole/unknown/None masks.
  - keyword `bg_region_mask: np.ndarray | None = None` on `background_correction`, `preprocess_for_processing`, `compute_dark_background`, `integrate_and_quantify`.
- Rule inside `_dark_subtract_2d` and `compute_dark_background`: `pool = ch[region]` if region is not None, has shape `ch.shape`, and `region.any()`; else `pool = ch.ravel()`. `thr = percentile(pool, p)`; background = `mean(pool[pool <= thr])`; subtraction still applies to the whole channel.

- [ ] **Step 1: Write `test/test_dark_region.py`** — image 4×4 uint8 gray: left half (cells, `masks[:, :2] = 1`) = 100, right half = 20. Asserts:
  - `dark_region_mask(masks, "Whole image") is None`; `dark_region_mask(None, "Inside Cellpose cells") is None`; `dark_region_mask(masks, "Inside Cellpose cells")` equals `masks > 0`; outside equals `masks == 0`.
  - `compute_dark_background(img, "gray", 50, bg_region_mask=None) == 20.0`; with inside mask `== 100.0`; with outside mask `== 20.0`.
  - empty region (`np.zeros((4,4), bool)`) and wrong-shape region (`np.ones((3,3), bool)`) both `== 20.0`.
  - `background_correction(arr, 50, True, mode="dark_subtract", dark_pct=50, bg_region_mask=inside)` on the float gray array gives left 0, right 0 (clipped); with `None` gives left 80, right 0.
  - RGB: R=100 everywhere, G = gray image above; with inside mask, result R channel all 0 and G channel all 0; with outside mask, R all 0, G left 80.
  - `preprocess_for_processing(img, use_native_scale=True, bg_enable=True, bg_radius=50, bg_mode="dark_subtract", bg_dark_pct=50, bg_region_mask=None)` equals the same call without the keyword (regression).

- [ ] **Step 2: Run** `PYTHONIOENCODING=utf-8 uv run python test/test_dark_region.py` — Expected: ImportError on `dark_region_mask`.

- [ ] **Step 3: Implement** the constants, helper and keyword threading in `core.py` (pass `bg_region_mask` to all four `preprocess_for_processing` calls in `integrate_and_quantify`); export in `__init__.py`.

- [ ] **Step 4: Run** the new test plus `test_selection_mask.py`, `test_roi_callbacks.py`, `test_refactor.py` — Expected: all pass.

- [ ] **Step 5: Commit** `feat: region-aware dark background (whole/outside/inside Cellpose cells)`

### Task 2: Thread the region through radial-profile functions

**Files:**
- Modify: `dualcellquant/radial.py` — `_radial_profile_analysis_impl` (~166), `radial_profile_analysis` (~391), `radial_profile_analysis_px` (~426), `radial_profile_single` (~461), `radial_profile_all_cells` (~649)
- Test: `test/test_dark_region.py` (append)

**Interfaces:**
- Consumes: `bg_region_mask` keyword from Task 1.
- Produces: keyword `bg_region_mask: np.ndarray | None = None` on the five functions, forwarded to every `preprocess_for_processing` call.

- [ ] **Step 1: Append test** — synthetic 40×40 image with one disc cell (label 1, value 100) on background 20; `radial_profile_all_cells(..., pp_bg_enable=True, bg_mode="dark_subtract", bg_dark_pct=50, bg_region_mask=None)` vs `bg_region_mask=(masks>0)`: the target-mean column of the inside-region result is lower by ≈80 than the whole-image one (assert difference > 50 on the first bin). Use the function's existing positional args as in `ui_callbacks_stepbystep.py:248`.

- [ ] **Step 2: Run** — Expected: TypeError (unexpected keyword).

- [ ] **Step 3: Add and forward the keyword** in all five functions.

- [ ] **Step 4: Run** `test_dark_region.py` and `test_peak_diff.py` — Expected: pass.

- [ ] **Step 5: Commit** `feat: pass dark BG region through radial profile functions`

### Task 3: Mean-text helpers for processed arrays

**Files:**
- Modify: `dualcellquant/core.py` (`mask_mean_stats`, `format_mask_mean_stats` ~181)
- Modify: `test/test_mask_mean_stats.py` (expected strings drop "(raw)")
- Test: `test/test_mask_mean_stats.py` (append)

**Interfaces:**
- Produces:
  - `array_mask_mean_stats(arr: np.ndarray, chan, mask) -> tuple[float | None, float | None]` (arr 2-D or H×W×3, same rules as `mask_mean_stats`, which now delegates to it).
  - `format_mean_text(mean_in: float | None, mean_out: float | None) -> str` → Global Constraints text.
  - `format_array_mask_mean_stats(arr: np.ndarray | None, chan, mask) -> str` (`""` if arr or mask None).
  - `format_mask_mean_stats` keeps its signature, new text.

- [ ] **Step 1: Update existing expected strings** to `"Mean — in mask: 505 / outside: n/a"` and `"Mean — in mask: 1000 / outside: 10"`, and append: float array with negative values (z-score-like) `[[-1.5, 2.0]]`, mask `[[True, False]]` → `"Mean — in mask: -1.5 / outside: 2"`; `format_array_mask_mean_stats(None, "gray", m) == ""`.

- [ ] **Step 2: Run** — Expected: FAIL (old "(raw)" text / ImportError).

- [ ] **Step 3: Implement** the helpers; export the two new format functions.

- [ ] **Step 4: Run** `test_mask_mean_stats.py` — Expected: pass.

- [ ] **Step 5: Commit** `feat: mean text without (raw); helpers for processed arrays`

### Task 4: Dark BG region radio and Step-by-step wiring

**Files:**
- Modify: `dualcellquant/ui.py` — add `pp_dark_region` after `pp_dark_pct` (~236), register in `stepbystep_components` and `roi_components`; persistence (load outputs + defaults dict + returned array, `_persist_change` list, reset outputs + returned array) — append at the end of each list/array.
- Modify: `dualcellquant/ui_callbacks_stepbystep.py` — `_pp_bg_mode_changed_int` (also toggles `pp_dark_region`), `_integrate_callback`, `_radial_and_quantify`, `_radial_profile_cb`, `_radial_profile_single_or_all_cb`
- Modify: `dualcellquant/ui_callbacks_roi.py` — `build_roi_and_quantify` gains trailing `dark_region="Whole image"`; `_on_build` + `run_roi_btn` inputs
- Test: `test/test_ui_event_wiring.py` (append), `test/test_roi_callbacks.py` (append)

**Interfaces:**
- Consumes: `DARK_REGION_CHOICES`, `dark_region_mask` (Task 1); radial keyword (Task 2); `format_array_mask_mean_stats` (Task 3); `build_selection_mask` (existing).

- [ ] **Step 1: Write tests**
  - wiring: component with `elem_id="pp_dark_region"` is a radio with choices == `DARK_REGION_CHOICES`, value `"Whole image"`, and is an input of the deps that output `int_tgt_mean_md`, `rad_tgt_mean_md`, `profile_plot` (both profile deps) and `roi_table`.
  - ROI: `build_roi_and_quantify(..., dark_region="Inside Cellpose cells")` with BG enabled differs from `"Whole image"` on the existing fixture's table, and the default equals the old call.

- [ ] **Step 2: Run** both tests — Expected: FAIL.

- [ ] **Step 3: Add the radio + persistence in `ui.py`** (`gr.Radio(DARK_REGION_CHOICES, value="Whole image", label="Dark BG region", elem_id="pp_dark_region")`; JS default `pp_dark_region: 'Whole image'`).

- [ ] **Step 4: Wire callbacks** — append `pp_dark_region` to inputs, build `reg = dark_region_mask(masks, dark_region)` (full `masks_state`; in ROI use the unfiltered `masks`), pass `bg_region_mask=reg` to `compute_dark_background`, `integrate_and_quantify`, radial functions; add `dark_region` to both profile `params`/`cur_params` dicts. Step 3 and 4 means: `format_array_mask_mean_stats(preprocess_for_processing(img, use_native_scale=True, <same bg/norm/manual/region args as the quant call>), chan, sel)`.

- [ ] **Step 5: Run** all `test/*.py` scripts — Expected: all pass.

- [ ] **Step 6: Real-image check** (scratch script like the previous smoke test, examples/data C001Z003 / C002Z003, BG on, dark_subtract 5%): step-3 output with `"Outside Cellpose cells"` → outside mean close to 0 (< 2); with `"Whole image"` the table equals the quantification from base commit `2cbbbb0`.

- [ ] **Step 7: Commit** `feat: Dark BG region radio wired into step 3/4, profile and ROI; processed means`

### Task 5: Mode-dependent controls visible correctly on load

**Files:**
- Modify: as the root cause dictates — likely `dualcellquant/ui.py` (component `visible=` defaults / load handlers) and the two `_pp_bg_mode_changed*` / `_toggle_pct_vis` handlers.
- Test: `test/test_ui_event_wiring.py` (append a config-level check if the fix is expressible there), browser check.

- [ ] **Step 1: Reproduce in a browser** (`uv run python dualCellQuant.py`, Chrome): with empty localStorage and with a saved blob, record which controls are visible for BG method, Masking mode → Percentile, Radial Profile tab BG method.

- [ ] **Step 2: Confirm the cause** (superpowers:systematic-debugging): does the JS-only `demo.load` value restore fire `.change`? Is it skipped when the restored value equals the initial value? Write the finding to the ledger.

- [ ] **Step 3: Write a failing check** for the cause where possible (e.g. config test asserting initial `visible` props match each control's initial value under the toggle rules), run it, see it fail.

- [ ] **Step 4: Fix** so that after first load, after reload with saved settings, and after Reset, only relevant controls show (rules: radius ⇔ rolling; dark % and Dark BG region ⇔ dark_subtract; BG number boxes ⇔ manual or dark_subtract; Percentile ⇔ global_percentile/per_cell_percentile). Respect the Gradio quirk documented in `test/test_ui_event_wiring.py`.

- [ ] **Step 5: Verify** — all `test/*.py` pass; browser: the three scenarios show the right controls in both tabs, including an old saved blob without `pp_dark_region`.

- [ ] **Step 6: Commit** `fix: show only mode-relevant controls on page load and settings restore`
