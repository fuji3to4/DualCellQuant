# Saturated-Pixel Exclusion in Mean Display — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Saturated pixels count neither as in-mask nor outside in the step 2–4 mean text, with the excluded pixel count shown; Saturation limit is presented as outlier exclusion in the UI.

**Architecture:** A `saturation_mask` helper in `core.py` (the exact rule `apply_mask` already uses; `apply_mask` is refactored to call it) plus an optional `exclude` mask on the mean helpers. Step 2 stores each channel's saturation mask in a `gr.State`; steps 3–4 exclude the union of both.

**Tech Stack:** Python, NumPy, Pillow, Gradio 5.x. Tests are plain scripts in `test/` run from the repo root with `PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe test/<file>.py` (module-level asserts + `print("  OK")`).

**Spec:** `docs/superpowers/specs/2026-12-03-saturated-exclusion-in-means-design.md`

## Global Constraints

- Text: `Mean — in mask: {in} / outside: {out} (saturated excluded: N px)`; omit ` (saturated excluded: N px)` when N = 0. Numbers stay `f"{v:.6g}"`, empty side `n/a`.
- Saturated rule = current `apply_mask` rule: `extract_single_channel(pil_to_numpy(img), chan) >= _to_float_saturation_limit(img, sat_limit)`.
- Step 2: each channel excludes its own saturation. Steps 3–4: exclude `tgt_sat | ref_sat` from both channels. Step 1 unchanged.
- `apply_mask` results, quantification tables, dark background, Radial Profile / Quick tabs unchanged.
- New Gradio inputs/outputs appended at the end of existing lists.

## Review Focus

- Saturation states are None (step 3 run before step 2 in a restored session, or after a re-segmentation) → no exclusion, no crash. Test in Task 2.
- Exclude mask shape ≠ image shape → ignore exclusion (means computed as before). Test in Task 1.
- Every pixel saturated → both sides `n/a`, count shown. Test in Task 1.
- Saturation slider moved after step 2 without re-running → steps 3–4 still use the step-2 masks (state), not the slider. Covered by design (states); checked in Task 2 test by passing state different from slider.
- RGB "gray" channel → saturation judged on luminance, same as `apply_mask`. Test in Task 1 (refactor parity).

---

### Task 1: Saturation helper and exclusion in mean helpers

**Files:**
- Modify: `dualcellquant/core.py` — new `saturation_mask` (near `_to_float_saturation_limit`, ~685), `apply_mask` (~430-434) uses it; `array_mask_mean_stats`, `mask_mean_stats`, `format_mean_text`, `format_array_mask_mean_stats`, `format_mask_mean_stats` (~206-245)
- Modify: `dualcellquant/__init__.py` (export `saturation_mask`)
- Test: `test/test_mask_mean_stats.py` (append)

**Interfaces:**
- Produces:
  - `saturation_mask(img: Image.Image, chan, sat_limit: float) -> np.ndarray` (bool, True = saturated)
  - keyword `exclude: np.ndarray | None = None` on `array_mask_mean_stats`, `mask_mean_stats`, `format_array_mask_mean_stats`, `format_mask_mean_stats` — when given with matching shape: in = `mask & ~exclude`, out = `~mask & ~exclude`; wrong shape → ignored.
  - `format_mean_text(mean_in, mean_out, n_excluded: int = 0) -> str`; format functions pass `int(exclude.sum())` (0 if None/ignored).

- [ ] **Step 1: Append tests** to `test/test_mask_mean_stats.py`:
  - 4×4 uint8 gray: row 0 = 255, rows 1–3 = 10; mask = rows 0–1. `saturation_mask(img, "gray", 254)` is True exactly on row 0.
  - `format_mask_mean_stats(img, "gray", mask, exclude=sat) == "Mean — in mask: 10 / outside: 10 (saturated excluded: 4 px)"`.
  - Same call without `exclude` keeps the old text (no parenthesis).
  - exclude all True → `"Mean — in mask: n/a / outside: n/a (saturated excluded: 16 px)"`.
  - exclude all False → no parenthesis; wrong-shape exclude → identical to no exclude.
  - Parity: for an RGB image with a saturated R channel and a Cellpose-like mask, `apply_mask(img, masks, "gray", 254, "none", 75.0, 0)[2]` equals `(masks > 0) & ~saturation_mask(img, "gray", 254)`; same for chan "R".

- [ ] **Step 2: Run** `PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe test/test_mask_mean_stats.py` — Expected: ImportError on `saturation_mask`.

- [ ] **Step 3: Implement** in `core.py`; `apply_mask` sets `nonsat = ~saturation_mask(img, measure_channel, sat_limit)`.

- [ ] **Step 4: Run** `test_mask_mean_stats.py`, `test_refactor.py`, `test_roi_callbacks.py`, `test_dark_region.py` — Expected: pass.

- [ ] **Step 5: Commit** `feat: saturation_mask helper; exclude saturated pixels from mean helpers`

### Task 2: Step 2 states, steps 3–4 exclusion, Outlier-exclusion UI

**Files:**
- Modify: `dualcellquant/ui.py` — step 2 columns (~203-215): order channel, Masking mode, Percentile, Remove small objects, then `gr.Markdown("**Outlier exclusion**")`, Saturation limit slider (label unchanged: `"Saturation limit (abs, 8-bit scale)"`, add `info="≥ this: excluded from both in-mask and outside means"`); add `tgt_sat_state = gr.State()`, `ref_sat_state = gr.State()` next to `tgt_mask_state`/`ref_mask_state`; register both in `stepbystep_components`.
- Modify: `dualcellquant/ui_callbacks_stepbystep.py` — `_apply_masks_both` (~479), `_integrate_callback`, `_radial_and_quantify` and their `.click` lists.
- Test: `test/test_ui_event_wiring.py` (append Test 8)

**Interfaces:**
- Consumes: `saturation_mask`, `exclude=` keyword (Task 1).
- Step 2: compute `t_sat = saturation_mask(tgt_img, t_ch, t_sat_limit)`, `r_sat` likewise; pass `exclude=t_sat` / `exclude=r_sat` to `format_mask_mean_stats`; append `t_sat, r_sat` to returns and `tgt_sat_state, ref_sat_state` to outputs.
- Steps 3–4: append `tgt_sat_state, ref_sat_state` to inputs (after `pp_dark_region`) and params; `ex = None` if both None, else OR of the non-None ones; pass `exclude=ex` to both `format_array_mask_mean_stats` calls.

- [ ] **Step 1: Write Test 8** in `test/test_ui_event_wiring.py`: find the fns writing `tgt_mask_mean_md` and `int_tgt_mean_md` via `demo.fns` (output `elem_id`). Synthetic 8×8 RGB target with one 255 pixel inside the cell (cell = `masks[2:6,2:6]=1`) and reference with a different 255 pixel outside the cell, rest 20/40.
  - Step-2 fn (Masking mode `none`, sat 254, min obj 0): target text ends with `(saturated excluded: 1 px)`; returned `t_sat`/`r_sat` are bool arrays with one True each.
  - Step-3 fn with those masks/states, BG off, norm off: target text ends with `(saturated excluded: 2 px)` (union); with both states `None` the text has no parenthesis and no exception.
  - Passing states that differ from the current slider value: exclusion follows the states.

- [ ] **Step 2: Run** `test_ui_event_wiring.py` — Expected: FAIL (no exclusion text / arity).

- [ ] **Step 3: Implement the UI and callback changes.**

- [ ] **Step 4: Run** all `test/test_*.py` — Expected: all pass (Test 7 settings-default check still passes: no new persisted settings).

- [ ] **Step 5: Real-image check** (scratch script outside the repo, examples/data `0.5_C001Z003.png` / `0.5_C002Z003.png`, real Cellpose via the step-1 fn): print step-2/3 texts; the step-3 table equals the one before this change (same callbacks on `main` HEAD before Task 1 via `git archive`).

- [ ] **Step 6: Commit** `feat: exclude saturated pixels from in/outside means; Outlier exclusion UI`
