# Mask In/Outside Mean Intensity Display Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Under the overlay images of Step-by-step steps 1–4, show the raw mean intensity inside and outside that step's mask.

**Architecture:** Pure helpers in `dualcellquant/core.py` compute/format the means and build the step-3/4 selection mask (extracted from `integrate_and_quantify`, behaviour unchanged). The Step-by-step callbacks in `ui_callbacks_stepbystep.py` call them and write to new `gr.Markdown` components placed under each overlay in `ui.py`. Existing core function return values are not changed.

**Tech Stack:** Python, NumPy, Pillow, Gradio 5.x. Tests are plain scripts in `test/` run with `uv run python test/<file>.py` (module-level asserts, `print("  OK")` style — follow `test/test_roi_rectangle.py`).

**Spec:** `docs/superpowers/specs/2026-12-03-mask-mean-intensity-display-design.md`

## Global Constraints

- Values are native-scale raw intensities (`pil_to_numpy_native` + `extract_single_channel`), before any background correction.
- "outside" = every pixel not in the mask (`~mask`). Empty side → `n/a`.
- Display text: `Mean (raw) — in mask: {in} / outside: {out}` with numbers formatted `f"{v:.6g}"`.
- No change to quantification results, tables, CSVs, background correction, or the return values of `run_segmentation`, `apply_mask`, `integrate_and_quantify`, `radial_mask`.
- Scope: Step-by-step tab only (ROI rectangle, Radial Profile, Quick tabs untouched).

## Review Focus

- Mask shape differs from image shape (stale state after loading a new image) → text shows `n/a` for both, no exception that breaks the step. Test in Task 1.
- RGB image with channel `"gray"` vs `"R"` → mean uses the chosen channel only. Test in Task 1.
- Integer label mask (step 1 passes `masks > 0`, but a raw int label array could slip in) → helper coerces with `mask.astype(bool)`. Test in Task 1.
- Step 4 selection includes the per-cell outside ring from radial labels (outer % > 100) → helper must reproduce `integrate_and_quantify`'s rule exactly. Test in Task 2.
- Image or mask is `None` (button pressed out of order) → helper returns `""`, callback still returns its other outputs/raises as before. Test in Task 1.

---

### Task 1: Mean stats helpers

**Files:**
- Modify: `dualcellquant/core.py` (add after `compute_dark_background`, ~line 180)
- Modify: `dualcellquant/__init__.py` (export both names, import list + `__all__`)
- Test: `test/test_mask_mean_stats.py`

**Interfaces:**
- Produces:
  - `mask_mean_stats(img: Image.Image, chan, mask: np.ndarray) -> tuple[float | None, float | None]` — (mean inside, mean outside); `None` for an empty side; `(None, None)` if shapes differ.
  - `format_mask_mean_stats(img: Image.Image | None, chan, mask: np.ndarray | None) -> str` — `""` if img or mask is None, else the Global Constraints text with `n/a` for `None`.

- [ ] **Step 1: Write the failing test** `test/test_mask_mean_stats.py`

```python
import sys; sys.path.insert(0, '.')
import numpy as np
from PIL import Image
from dualcellquant.core import mask_mean_stats, format_mask_mean_stats

g = np.zeros((4, 4), dtype=np.uint16); g[:2, :] = 1000; g[2:, :] = 10
img16 = Image.fromarray(g)
m = np.zeros((4, 4), bool); m[:2, :] = True
print("Test 1: native 16-bit in/out means")
assert mask_mean_stats(img16, "gray", m) == (1000.0, 10.0)
print("  OK")

print("Test 2: empty / full mask -> None side, n/a text")
assert mask_mean_stats(img16, "gray", np.zeros((4, 4), bool)) == (None, 505.0)
assert mask_mean_stats(img16, "gray", np.ones((4, 4), bool)) == (505.0, None)
assert format_mask_mean_stats(img16, "gray", np.ones((4, 4), bool)) == "Mean (raw) — in mask: 505 / outside: n/a"
print("  OK")

print("Test 3: RGB channel selection")
rgb = np.zeros((4, 4, 3), np.uint8); rgb[..., 0] = 200; rgb[..., 1] = 50
img_rgb = Image.fromarray(rgb)
assert mask_mean_stats(img_rgb, "R", m) == (200.0, 200.0)
assert mask_mean_stats(img_rgb, "G", m) == (50.0, 50.0)
print("  OK")

print("Test 4: int label mask coerced; shape mismatch; None inputs")
lab = np.zeros((4, 4), np.int32); lab[:2, :] = 7
assert mask_mean_stats(img16, "gray", lab) == (1000.0, 10.0)
assert mask_mean_stats(img16, "gray", np.ones((3, 3), bool)) == (None, None)
assert format_mask_mean_stats(None, "gray", m) == ""
assert format_mask_mean_stats(img16, "gray", None) == ""
assert format_mask_mean_stats(img16, "gray", m) == "Mean (raw) — in mask: 1000 / outside: 10"
print("  OK")
```

- [ ] **Step 2: Run** `uv run python test/test_mask_mean_stats.py` — Expected: `ImportError` (names not defined).

- [ ] **Step 3: Implement both helpers in `core.py`** — read with `pil_to_numpy_native`, reduce with `extract_single_channel` (2-D arrays used as-is, as `compute_dark_background` does), `mask = np.asarray(mask).astype(bool)`, shape check before indexing, means as `float(np.mean(...))`. Export from `__init__.py`.

- [ ] **Step 4: Run** `uv run python test/test_mask_mean_stats.py` — Expected: all four `OK`, exit 0.

- [ ] **Step 5: Commit**

```bash
git add dualcellquant/core.py dualcellquant/__init__.py test/test_mask_mean_stats.py
git commit -m "feat: add mask in/outside raw mean intensity helpers"
```

### Task 2: Extract the selection-mask builder

**Files:**
- Modify: `dualcellquant/core.py:451-470` (the `and_mask` / `selection_mask` block in `integrate_and_quantify`)
- Test: `test/test_selection_mask.py`

**Interfaces:**
- Produces: `build_selection_mask(masks: np.ndarray, tgt_mask: np.ndarray, ref_mask: np.ndarray, roi_mask: np.ndarray | None = None, roi_labels: np.ndarray | None = None) -> np.ndarray` (bool). Body is the existing block moved verbatim; `integrate_and_quantify` calls it and keeps using `and_mask = tgt_mask & ref_mask` wherever it already does.

- [ ] **Step 1: Write the failing test** `test/test_selection_mask.py` — 10×10 `masks` with one cell label 1 at `[3:7,3:7]`; `tgt_mask` = cell minus pixel (3,3); `ref_mask` = cell minus pixel (6,6); `roi_labels` = label 1 on `[2:8,2:8]`, `roi_mask = roi_labels > 0`. Asserts:
  - `build_selection_mask(masks, t, r)` equals `t & r`.
  - `build_selection_mask(masks, t, r, roi_mask)` (no labels) equals `t & r & roi_mask`.
  - with labels: equals `(t & r & cell & roi) | (roi & ~cell)`; in particular `[2,2]` is True and `[3,3]` is False.

- [ ] **Step 2: Run** `uv run python test/test_selection_mask.py` — Expected: `ImportError`.

- [ ] **Step 3: Move the block into `build_selection_mask` in `core.py`** and call it from `integrate_and_quantify`.

- [ ] **Step 4: Run** `uv run python test/test_selection_mask.py` and the existing `uv run python test/test_roi_callbacks.py` and `uv run python test/test_refactor.py` — Expected: all pass (refactor is behaviour-preserving).

- [ ] **Step 5: Commit**

```bash
git add dualcellquant/core.py test/test_selection_mask.py
git commit -m "refactor: extract build_selection_mask from integrate_and_quantify"
```

### Task 3: Show the means under step 1–4 overlays

**Files:**
- Modify: `dualcellquant/ui.py` — add `gr.Markdown("")` components and register them in `stepbystep_components` (~line 381)
- Modify: `dualcellquant/ui_callbacks_stepbystep.py` — `_run_seg` (~146), `_apply_masks_both` (~454), `_integrate_callback` (~496), `_radial_and_quantify` (~211) and their `.click(outputs=...)`
- Test: `test/test_ui_event_wiring.py` (extend)

**Interfaces:**
- Consumes: `format_mask_mean_stats` (Task 1), `build_selection_mask` (Task 2).
- Produces: component keys `seg_mean_md`, `tgt_mask_mean_md`, `ref_mask_mean_md`, `int_tgt_mean_md`, `int_ref_mean_md`, `rad_tgt_mean_md`, `rad_ref_mean_md`.

Placement (each directly below its image, inside the same column so it sits under it; wrap row items in `gr.Column()` where needed):

| Key | Under | Mask passed | img / chan |
|---|---|---|---|
| `seg_mean_md` | `seg_overlay` | `masks > 0` | `tgt_img` if `seg_source == "target"` else `ref_img`; `seg_chan` |
| `tgt_mask_mean_md` / `ref_mask_mean_md` | `tgt_overlay` / `ref_overlay` | `t_mask` / `r_mask` | `tgt_img, t_ch` / `ref_img, r_ch` |
| `int_tgt_mean_md` / `int_ref_mean_md` | `integrate_tar_overlay` / `integrate_ref_overlay` | `build_selection_mask(ms, tmask, rmask)` | `tgt_img, tchan` / `ref_img, rchan` |
| `rad_tgt_mean_md` / `rad_ref_mean_md` | `radial_tar_overlay` / `radial_ref_overlay` | `build_selection_mask(masks, tmask, rmask, rad_bool, rad_lbl)` | same |

Append the new outputs at the **end** of each callback's return tuple and `outputs=` list so existing positions are untouched. `_relabel_cb` is left alone (relabelling changes IDs, not the foreground, so the step-1 text stays valid).

- [ ] **Step 1: Extend `test/test_ui_event_wiring.py`** with a test that, from the built config, finds the Markdown components by the seven keys (give each `elem_id=<key>`) and asserts each appears in the `outputs` of exactly one backend dependency.

- [ ] **Step 2: Run** `uv run python test/test_ui_event_wiring.py` — Expected: FAIL (elem_ids not found).

- [ ] **Step 3: Add the components in `ui.py`** with `elem_id=<key>` and register them in `stepbystep_components`.

- [ ] **Step 4: Wire the four callbacks** per the table.

- [ ] **Step 5: Run** `uv run python test/test_ui_event_wiring.py`, `uv run python test/test_mask_mean_stats.py`, `uv run python test/test_selection_mask.py` — Expected: all pass.

- [ ] **Step 6: Manual check in the app** (`uv run python dualCellQuant.py`, Step-by-step tab, an example image from `examples/`): run steps 1–4 and confirm each overlay shows a text line; step 2 with Masking mode `none` shows an outside value close to step 1's for the segmented channel; quantification table values are identical to before the change.

- [ ] **Step 7: Commit**

```bash
git add dualcellquant/ui.py dualcellquant/ui_callbacks_stepbystep.py test/test_ui_event_wiring.py
git commit -m "feat: show raw mean intensity in/outside mask under step 1-4 overlays"
```
