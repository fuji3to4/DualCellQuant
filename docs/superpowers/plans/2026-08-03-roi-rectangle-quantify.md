# Adv. ROI Rectangle Quantify Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an "Adv. ROI Rectangle Quantify" section to the Step-by-Step tab (right after Step 4, before "Adv. Radial Intensity Profile") that lets a user click two opposite corners on the Target image to select a rectangle, filters segmented cells to those overlapping the rectangle, builds a radial band for that subset using Step 4's existing sliders, intersects the band with the rectangle, and quantifies — with the rectangle coordinates also editable as numbers and persisted to `localStorage`.

**Architecture:** A new pure function `select_masks_in_rect()` in `radial.py` filters `masks` to cell labels overlapping a rectangle and returns a boolean rectangle mask. A new pure function `build_roi_preview()` in `visualization.py` draws the rectangle + highlighted selected cells over the Target image for live feedback. A new `ui_callbacks_roi.py` module (mirroring the existing `ui_callbacks_radialprofile.py` pattern) wires two-click selection, manual number entry, and a "Build ROI Radial Mask & Quantify" button that reuses the existing `radial_mask()` and `integrate_and_quantify()` unchanged — the ROI feature only ever narrows the `roi_mask` passed into that existing function. `ui.py` gets the new UI block and extends the existing `localStorage` persistence mechanism to include the four rectangle coordinates.

**Tech Stack:** Python, Gradio 5, NumPy, PIL (existing project stack — no new dependencies)

## Global Constraints

- Step-by-Step tab only. Do not add this feature to the Radial Profile (quick) tab.
- Reuse the existing Step 4 sliders `rad_in`, `rad_out`, `rad_min_obj` — do not add independent radial controls for this feature.
- Do not modify `radial_mask()` or `integrate_and_quantify()` signatures or internal logic — call them exactly as Step 4 already does.
- `dualcellquant/ui_callbacks_stepbystep.py` is treated as stable in this codebase (see its module docstring) — do not edit it. All new callback wiring goes in a new `dualcellquant/ui_callbacks_roi.py`, following the same "modifiable" convention as `ui_callbacks_radialprofile.py`.
- All new UI label text must be in English, matching the rest of the app.
- No pytest in this repo — tests are standalone scripts under `test/` using `assert` + `print`, run directly with `python test/<name>.py` (see `test/test_peak_diff.py` for the existing style). Follow that convention for every test step below.
- New functions exported from the package must be added to both the `from .module import (...)` block and the `__all__` list in `dualcellquant/__init__.py`, matching the existing grouped-by-module layout.

---

### Task 1: `select_masks_in_rect()` — filter cell masks by rectangle overlap

**Files:**
- Modify: `dualcellquant/radial.py` (add function near `radial_mask`, after line 109)
- Modify: `dualcellquant/__init__.py` (export the new function)
- Create: `test/test_roi_rectangle.py`

**Interfaces:**
- Produces: `select_masks_in_rect(masks: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> tuple[np.ndarray, np.ndarray, list[int], tuple[int, int, int, int]]`
  - Returns `(filtered_masks, rect_bool, selected_labels, normalized_rect)`.
  - `filtered_masks`: same shape/dtype as `masks`, with every label not in `selected_labels` zeroed out.
  - `rect_bool`: 2D `bool` array, same shape as `masks`, `True` strictly inside the rectangle.
  - `selected_labels`: sorted `list[int]` of every label with at least one pixel inside the rectangle (label `0` / background excluded).
  - `normalized_rect`: `(x0, y0, x1, y1)` as `int`, after swapping so `x0<=x1`/`y0<=y1` and clamping to `[0, W]`/`[0, H]`.
  - Raises `ValueError("Segmentation masks not provided. Run segmentation first.")` if `masks is None`, matching the guard style already used in `apply_mask` and `radial_mask`.

- [ ] **Step 1: Write the failing test**

Create `test/test_roi_rectangle.py`:

```python
"""
Test select_masks_in_rect: filtering cell masks by rectangle overlap.
"""
import sys
sys.path.insert(0, '.')
import numpy as np
from dualcellquant.radial import select_masks_in_rect

H, W = 20, 20
masks = np.zeros((H, W), dtype=np.int32)
masks[2:6, 2:6] = 1     # cell 1: fully inside a rect covering (1,1)-(7,7)
masks[10:14, 10:14] = 2  # cell 2: far away, no overlap
masks[5:9, 5:9] = 3      # cell 3: only its corner overlaps (1,1)-(7,7)

print("Test 1: rectangle overlapping cells 1 and 3, not cell 2")
filtered, rect_bool, labels, norm = select_masks_in_rect(masks, 1, 1, 7, 7)
print("  selected_labels:", labels)
assert labels == [1, 3], f"expected [1, 3], got {labels}"
assert filtered.max() == 3
assert not np.any(filtered == 2), "cell 2 should be zeroed out"
assert np.array_equal(filtered == 1, masks == 1)
assert np.array_equal(filtered == 3, masks == 3)
assert norm == (1, 1, 7, 7)
assert rect_bool.shape == masks.shape
assert rect_bool.sum() == (7 - 1) * (7 - 1)
print("  OK")

print("Test 2: rectangle overlapping no cells")
filtered2, rect_bool2, labels2, norm2 = select_masks_in_rect(masks, 15, 0, 20, 3)
print("  selected_labels:", labels2)
assert labels2 == []
assert filtered2.max() == 0
print("  OK")

print("Test 3: reversed corners are normalized")
filtered3, rect_bool3, labels3, norm3 = select_masks_in_rect(masks, 7, 7, 1, 1)
assert norm3 == (1, 1, 7, 7)
assert labels3 == [1, 3]
print("  OK")

print("Test 4: out-of-bounds coordinates are clamped, not an error")
filtered4, rect_bool4, labels4, norm4 = select_masks_in_rect(masks, -5, -5, 1000, 1000)
assert norm4 == (0, 0, W, H)
assert labels4 == [1, 2, 3]
print("  OK")

print("Test 5: None masks raises ValueError")
try:
    select_masks_in_rect(None, 0, 0, 1, 1)
    raise AssertionError("expected ValueError")
except ValueError as e:
    print("  raised as expected:", e)

print("\nAll select_masks_in_rect tests passed")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python test/test_roi_rectangle.py`
Expected: `ImportError: cannot import name 'select_masks_in_rect' from 'dualcellquant.radial'`

- [ ] **Step 3: Implement `select_masks_in_rect()`**

In `dualcellquant/radial.py`, add after the `radial_mask()` function (after line 109):

```python
def select_masks_in_rect(
    masks: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
):
    """Filter a label mask to only cells overlapping a rectangle.

    Normalizes and clamps (x0,y0)-(x1,y1) to the mask bounds, builds a
    boolean rectangle mask, and finds every label in `masks` that has at
    least one pixel inside it.

    Returns (filtered_masks, rect_bool, selected_labels, normalized_rect):
      - filtered_masks: copy of masks with all non-selected labels zeroed
      - rect_bool: 2D boolean array, True inside the rectangle
      - selected_labels: sorted list of int labels that overlap the rectangle
      - normalized_rect: (x0, y0, x1, y1) as int, sorted and clamped
    """
    if masks is None:
        raise ValueError("Segmentation masks not provided. Run segmentation first.")
    H, W = masks.shape
    xi0, xi1 = sorted((int(round(float(x0))), int(round(float(x1)))))
    yi0, yi1 = sorted((int(round(float(y0))), int(round(float(y1)))))
    xi0 = max(0, min(xi0, W))
    xi1 = max(0, min(xi1, W))
    yi0 = max(0, min(yi0, H))
    yi1 = max(0, min(yi1, H))
    rect_bool = np.zeros((H, W), dtype=bool)
    rect_bool[yi0:yi1, xi0:xi1] = True
    labels_in_rect = np.unique(masks[rect_bool]) if rect_bool.any() else np.array([], dtype=masks.dtype)
    selected_labels = sorted(int(l) for l in labels_in_rect if l > 0)
    filtered_masks = np.where(np.isin(masks, selected_labels), masks, 0).astype(masks.dtype)
    return filtered_masks, rect_bool, selected_labels, (xi0, yi0, xi1, yi1)
```

- [ ] **Step 4: Export from the package**

In `dualcellquant/__init__.py`, add `select_masks_in_rect` to the radial imports block (around line 34-41):

```python
from .radial import (
    radial_mask,
    radial_profile_analysis,
    radial_profile_analysis_px,
    radial_profile_single,
    radial_profile_all_cells,
    compute_radial_peak_difference,
    select_masks_in_rect,
)
```

And to `__all__` (around line 83-89, in the "Radial" group):

```python
    "radial_mask",
    "radial_profile_analysis",
    "radial_profile_analysis_px",
    "radial_profile_single",
    "radial_profile_all_cells",
    "compute_radial_peak_difference",
    "select_masks_in_rect",
```

- [ ] **Step 5: Run test to verify it passes**

Run: `python test/test_roi_rectangle.py`
Expected: `All select_masks_in_rect tests passed`

- [ ] **Step 6: Commit**

```bash
git add dualcellquant/radial.py dualcellquant/__init__.py test/test_roi_rectangle.py
git commit -m "feat: add select_masks_in_rect for ROI rectangle cell filtering"
```

---

### Task 2: `build_roi_preview()` — draw rectangle + highlighted cells

**Files:**
- Modify: `dualcellquant/visualization.py` (add function after `annotate_ids`, after line 160; add one import)
- Create: `test/test_roi_preview.py`

**Interfaces:**
- Consumes: nothing new from Task 1 directly (takes `rect_bool`/`selected_labels` as plain arguments, produced by `select_masks_in_rect` at the call site).
- Produces: `build_roi_preview(target_img: PIL.Image.Image, masks: np.ndarray, selected_labels: list[int], rect_bool: np.ndarray) -> PIL.Image.Image`
  - Grayscale (luminance) rendering of `target_img` as the base.
  - Red cell-boundary outlines for every cell in `masks` (via existing `colorize_overlay`).
  - Green boundary highlight for cells in `selected_labels` (also via `colorize_overlay`'s `vis_mask` argument).
  - A yellow rectangle outline at the bounding box of `rect_bool` (skipped if `rect_bool` has no `True` pixels).
  - Cell ID labels annotated on top (via existing `annotate_ids`).

- [ ] **Step 1: Write the failing test**

Create `test/test_roi_preview.py`:

```python
"""
Test build_roi_preview: rectangle + selected-cell highlight overlay.
"""
import sys
sys.path.insert(0, '.')
import numpy as np
from PIL import Image
from dualcellquant.visualization import build_roi_preview

H, W = 20, 20
masks = np.zeros((H, W), dtype=np.int32)
masks[2:6, 2:6] = 1
masks[10:14, 10:14] = 2
tgt_img = Image.fromarray((np.random.rand(H, W, 3) * 255).astype(np.uint8))

print("Test 1: normal case with one selected cell and a rectangle")
rect_bool = np.zeros((H, W), dtype=bool)
rect_bool[1:7, 1:7] = True
preview = build_roi_preview(tgt_img, masks, [1], rect_bool)
assert isinstance(preview, Image.Image)
assert preview.size == (W, H)
assert preview.mode == "RGB"
print("  OK")

print("Test 2: no selection, no rectangle (empty rect_bool) does not crash")
empty_rect = np.zeros((H, W), dtype=bool)
preview2 = build_roi_preview(tgt_img, masks, [], empty_rect)
assert isinstance(preview2, Image.Image)
print("  OK")

print("\nAll build_roi_preview tests passed")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python test/test_roi_preview.py`
Expected: `ImportError: cannot import name 'build_roi_preview' from 'dualcellquant.visualization'`

- [ ] **Step 3: Implement `build_roi_preview()`**

In `dualcellquant/visualization.py`, add this import near the top (with the other relative-free imports, since `core.py` has no circular dependency on `visualization.py`):

```python
from .core import extract_single_channel, pil_to_numpy
```

Then add the function after `annotate_ids()` (after line 160):

```python
def build_roi_preview(
    target_img: Image.Image,
    masks: np.ndarray,
    selected_labels: list,
    rect_bool: np.ndarray,
) -> Image.Image:
    """Draw a rectangle outline and highlight selected cells over the target image."""
    gray = extract_single_channel(pil_to_numpy(target_img), "gray")
    sel_bool = np.isin(masks, selected_labels) if selected_labels else np.zeros_like(masks, dtype=bool)
    overlay = colorize_overlay(gray, masks, sel_bool)
    if rect_bool is not None and rect_bool.any():
        draw = ImageDraw.Draw(overlay)
        ys, xs = np.where(rect_bool)
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        draw.rectangle([x0, y0, x1, y1], outline=(255, 255, 0), width=1)
    overlay = annotate_ids(overlay, masks)
    return overlay
```

- [ ] **Step 4: Export from the package**

In `dualcellquant/__init__.py`, add `build_roi_preview` to the visualization imports block (around line 44-54):

```python
from .visualization import (
    colorize_overlay,
    vivid_label_image,
    annotate_ids,
    arr01_to_pil_for_preview,
    save_bool_mask_tiff,
    save_label_tiff,
    plot_radial_profile_with_peaks,
    save_radial_profile_grid_png,
    build_radial_profile_grid_image,
    build_roi_preview,
)
```

And to `__all__` (in the "Visualization" group, around line 90-99):

```python
    "build_radial_profile_grid_image",
    "build_roi_preview",
```

- [ ] **Step 5: Run test to verify it passes**

Run: `python test/test_roi_preview.py`
Expected: `All build_roi_preview tests passed`

- [ ] **Step 6: Commit**

```bash
git add dualcellquant/visualization.py dualcellquant/__init__.py test/test_roi_preview.py
git commit -m "feat: add build_roi_preview for ROI rectangle overlay rendering"
```

---

### Task 3: ROI callback logic — `ui_callbacks_roi.py`

**Files:**
- Create: `dualcellquant/ui_callbacks_roi.py`
- Create: `test/test_roi_callbacks.py`

**Interfaces:**
- Consumes: `select_masks_in_rect` and `build_roi_preview` from Task 1/2 (`from dualcellquant import select_masks_in_rect, build_roi_preview`), `radial_mask` and `integrate_and_quantify` (existing, unchanged), `save_bool_mask_tiff` (existing).
- Produces (module-level functions, all independently callable without a running Gradio app — the `create_roi_callbacks(components)` function wires them to events but the logic lives in plain functions so it's testable):
  - `roi_labels_text(selected_labels: list[int]) -> str` — e.g. `"Selected cells: 1, 3"` or `"Selected cells: (none)"`.
  - `recompute_roi_preview(tgt_img, masks, x0, y0, x1, y1) -> tuple[int, int, int, int, PIL.Image.Image | None, str]` — returns `(norm_x0, norm_y0, norm_x1, norm_y1, preview_image, labels_text)`. Returns `(0, 0, 0, 0, None, "Selected cells: (none)")` if `tgt_img is None or masks is None`.
  - `build_roi_and_quantify(tgt_img, ref_img, masks, x0, y0, x1, y1, rad_in, rad_out, rad_min_obj, tgt_mask, ref_mask, tgt_chan, ref_chan, pw, ph, bg_en, bg_mode, bg_r, dark_pct, nm_en, nm_m, man_t, man_r, eps) -> tuple` — returns an 8-tuple `(tar_overlay, ref_overlay, tiff_path, quant_df, quant_csv, tgt_on_img, ref_on_img, ratio_img)`, matching Step 4's `_radial_and_quantify` output shape (minus the mask/label state values, which Task 4 handles at the wiring layer). Returns `(None, None, None, pd.DataFrame(), None, None, None, None)` if `masks is None`, `tgt_mask is None`, `ref_mask is None`, or no cells overlap the rectangle.
  - `create_roi_callbacks(components: dict) -> None` — wires `.select()`, `.change()`, and `.click()` events. Covered by manual/browser verification in Task 4, not by this task's automated test.

- [ ] **Step 1: Write the failing test**

Create `test/test_roi_callbacks.py`:

```python
"""
Test the pure ROI callback logic functions (no Gradio runtime needed).
"""
import sys
sys.path.insert(0, '.')
import numpy as np
import pandas as pd
from PIL import Image
from dualcellquant.ui_callbacks_roi import roi_labels_text, recompute_roi_preview, build_roi_and_quantify

print("Test 1: roi_labels_text formatting")
assert roi_labels_text([]) == "Selected cells: (none)"
assert roi_labels_text([1, 3]) == "Selected cells: 1, 3"
print("  OK")

H, W = 20, 20
masks = np.zeros((H, W), dtype=np.int32)
masks[2:6, 2:6] = 1
masks[10:14, 10:14] = 2
tgt_img = Image.fromarray((np.random.rand(H, W, 3) * 255).astype(np.uint8))
ref_img = Image.fromarray((np.random.rand(H, W, 3) * 255).astype(np.uint8))
tgt_mask = np.ones((H, W), dtype=bool)
ref_mask = np.ones((H, W), dtype=bool)

print("Test 2: recompute_roi_preview with a rectangle covering cell 1 only")
nx0, ny0, nx1, ny1, preview, text = recompute_roi_preview(tgt_img, masks, 1, 1, 7, 7)
assert (nx0, ny0, nx1, ny1) == (1, 1, 7, 7)
assert isinstance(preview, Image.Image)
assert text == "Selected cells: 1"
print("  OK")

print("Test 3: recompute_roi_preview with missing image/masks returns safe defaults")
nx0, ny0, nx1, ny1, preview, text = recompute_roi_preview(None, masks, 1, 1, 7, 7)
assert (nx0, ny0, nx1, ny1) == (0, 0, 0, 0)
assert preview is None
assert text == "Selected cells: (none)"
print("  OK")

print("Test 4: build_roi_and_quantify end-to-end on synthetic data")
result = build_roi_and_quantify(
    tgt_img, ref_img, masks, 1, 1, 7, 7,
    0.0, 100.0, 0,
    tgt_mask, ref_mask,
    "gray", "gray", 1.0, 1.0,
    False, "rolling", 50, 5.0, False, "min-max",
    None, None, 1e-6,
)
assert len(result) == 8
tar_ov, ref_ov, tiff_path, quant_df, quant_csv, tgt_on, ref_on, ratio_img = result
assert list(quant_df["label"]) == [1]
assert tiff_path is not None
print("  OK")

print("Test 5: build_roi_and_quantify with a rectangle overlapping no cells")
result2 = build_roi_and_quantify(
    tgt_img, ref_img, masks, 16, 0, 20, 3,
    0.0, 100.0, 0,
    tgt_mask, ref_mask,
    "gray", "gray", 1.0, 1.0,
    False, "rolling", 50, 5.0, False, "min-max",
    None, None, 1e-6,
)
tar_ov2, ref_ov2, tiff_path2, quant_df2, quant_csv2, tgt_on2, ref_on2, ratio_img2 = result2
assert quant_df2.empty
print("  OK")

print("Test 6: build_roi_and_quantify with masks=None returns safe defaults")
result3 = build_roi_and_quantify(
    tgt_img, ref_img, None, 1, 1, 7, 7,
    0.0, 100.0, 0,
    tgt_mask, ref_mask,
    "gray", "gray", 1.0, 1.0,
    False, "rolling", 50, 5.0, False, "min-max",
    None, None, 1e-6,
)
assert result3[3].empty
print("  OK")

print("\nAll ROI callback logic tests passed")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python test/test_roi_callbacks.py`
Expected: `ModuleNotFoundError: No module named 'dualcellquant.ui_callbacks_roi'`

- [ ] **Step 3: Implement `dualcellquant/ui_callbacks_roi.py`**

```python
"""
Callback functions for the "Adv. ROI Rectangle Quantify" section
(Step-by-Step tab, after Step 4). This file can be MODIFIED for improvements.
"""

import gradio as gr
import pandas as pd

from dualcellquant import (
    select_masks_in_rect,
    build_roi_preview,
    radial_mask,
    integrate_and_quantify,
    save_bool_mask_tiff,
)


def roi_labels_text(selected_labels: list) -> str:
    if not selected_labels:
        return "Selected cells: (none)"
    return "Selected cells: " + ", ".join(str(int(l)) for l in selected_labels)


def recompute_roi_preview(tgt_img, masks, x0, y0, x1, y1):
    """Recompute the ROI preview image and label text for the given rectangle.

    Returns (norm_x0, norm_y0, norm_x1, norm_y1, preview_image_or_None, labels_text).
    """
    if tgt_img is None or masks is None:
        return 0, 0, 0, 0, None, "Selected cells: (none)"
    _, rect_bool, selected_labels, norm_rect = select_masks_in_rect(masks, x0, y0, x1, y1)
    preview = build_roi_preview(tgt_img, masks, selected_labels, rect_bool)
    return (*norm_rect, preview, roi_labels_text(selected_labels))


def build_roi_and_quantify(
    tgt_img, ref_img, masks, x0, y0, x1, y1,
    rad_in, rad_out, rad_min_obj,
    tgt_mask, ref_mask,
    tgt_chan, ref_chan, pw, ph,
    bg_en, bg_mode, bg_r, dark_pct, nm_en, nm_m,
    man_t, man_r, eps,
):
    """Filter cells by rectangle, build a radial band for the subset, intersect
    with the rectangle, and quantify. Mirrors Step 4's `_radial_and_quantify`
    output shape: (tar_overlay, ref_overlay, tiff_path, quant_df, quant_csv,
    tgt_on_img, ref_on_img, ratio_img).
    """
    empty = (None, None, None, pd.DataFrame(), None, None, None, None)
    if masks is None or tgt_mask is None or ref_mask is None:
        return empty

    filtered_masks, rect_bool, selected_labels, _ = select_masks_in_rect(masks, x0, y0, x1, y1)
    if not selected_labels:
        return empty

    _, rad_bool, rad_labels, _, _ = radial_mask(filtered_masks, rad_in, rad_out, rad_min_obj)
    final_roi_mask = rad_bool & rect_bool

    bgm = str(bg_mode)
    mt = float(man_t) if (bg_en and bgm == "manual") else None
    mr = float(man_r) if (bg_en and bgm == "manual") else None

    q_tar_ov, q_ref_ov, _q_and_tiff, q_df, q_csv, q_tgt_on, q_ref_on, q_ratio = integrate_and_quantify(
        tgt_img, ref_img, filtered_masks, tgt_mask, ref_mask, tgt_chan, ref_chan, pw, ph,
        bool(bg_en), int(bg_r), bool(nm_en), nm_m,
        bg_mode=bgm, bg_dark_pct=float(dark_pct),
        manual_tar_bg=mt, manual_ref_bg=mr,
        roi_mask=final_roi_mask, roi_labels=rad_labels, ratio_ref_epsilon=float(eps),
    )
    tiff_path = save_bool_mask_tiff(final_roi_mask, "roi_radial_mask")
    return q_tar_ov, q_ref_ov, tiff_path, q_df, q_csv, q_tgt_on, q_ref_on, q_ratio


def create_roi_callbacks(components: dict) -> None:
    """Wire up all events for the Adv. ROI Rectangle Quantify section."""
    tgt = components['tgt']
    masks_state = components['masks_state']
    tgt_mask_state = components['tgt_mask_state']
    ref_mask_state = components['ref_mask_state']

    roi_x0 = components['roi_x0']
    roi_y0 = components['roi_y0']
    roi_x1 = components['roi_x1']
    roi_y1 = components['roi_y1']
    roi_pending_corner_state = components['roi_pending_corner_state']
    roi_preview = components['roi_preview']
    roi_selected_labels_text = components['roi_selected_labels_text']
    roi_clear_btn = components['roi_clear_btn']

    run_roi_btn = components['run_roi_btn']
    roi_tar_overlay = components['roi_tar_overlay']
    roi_ref_overlay = components['roi_ref_overlay']
    roi_tiff = components['roi_tiff']
    roi_table = components['roi_table']
    roi_csv = components['roi_csv']
    roi_tgt_on_and_img = components['roi_tgt_on_and_img']
    roi_ref_on_and_img = components['roi_ref_on_and_img']
    roi_ratio_img = components['roi_ratio_img']
    roi_quant_df_state = components['roi_quant_df_state']

    rad_in = components['rad_in']
    rad_out = components['rad_out']
    rad_min_obj = components['rad_min_obj']
    tgt_chan = components['tgt_chan']
    ref_chan = components['ref_chan']
    px_w = components['px_w']
    px_h = components['px_h']
    pp_bg_enable = components['pp_bg_enable']
    pp_bg_mode = components['pp_bg_mode']
    pp_bg_radius = components['pp_bg_radius']
    pp_dark_pct = components['pp_dark_pct']
    pp_norm_enable = components['pp_norm_enable']
    pp_norm_method = components['pp_norm_method']
    bak_tar = components['bak_tar']
    bak_ref = components['bak_ref']
    ratio_eps = components['ratio_eps']

    def _on_tgt_click(evt: gr.SelectData, tgt_img, masks, pending_corner):
        x, y = evt.index
        if pending_corner is None:
            # First click: remember it, don't change the rectangle yet.
            return ((x, y), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update())
        x0, y0 = pending_corner
        nx0, ny0, nx1, ny1, preview, text = recompute_roi_preview(tgt_img, masks, x0, y0, x, y)
        return None, nx0, ny0, nx1, ny1, preview, text

    tgt.select(
        fn=_on_tgt_click,
        inputs=[tgt, masks_state, roi_pending_corner_state],
        outputs=[roi_pending_corner_state, roi_x0, roi_y0, roi_x1, roi_y1, roi_preview, roi_selected_labels_text],
    )

    def _on_numbers_change(tgt_img, masks, x0, y0, x1, y1):
        _, _, _, _, preview, text = recompute_roi_preview(tgt_img, masks, x0, y0, x1, y1)
        return preview, text

    for comp in (roi_x0, roi_y0, roi_x1, roi_y1):
        comp.change(
            fn=_on_numbers_change,
            inputs=[tgt, masks_state, roi_x0, roi_y0, roi_x1, roi_y1],
            outputs=[roi_preview, roi_selected_labels_text],
        )

    def _on_clear():
        return 0, 0, 0, 0, None, "Selected cells: (none)", None

    roi_clear_btn.click(
        fn=_on_clear,
        inputs=[],
        outputs=[roi_x0, roi_y0, roi_x1, roi_y1, roi_preview, roi_selected_labels_text, roi_pending_corner_state],
    )

    def _on_build(tgt_img, ref_img, masks, x0, y0, x1, y1, rin, rout, rmino,
                  tmask, rmask, tchan, rchan, pw, ph,
                  bg_en, bg_mode, bg_r, dark_pct, nm_en, nm_m, man_t, man_r, eps):
        tar_ov, ref_ov, tiff_path, q_df, q_csv, tgt_on, ref_on, ratio_img = build_roi_and_quantify(
            tgt_img, ref_img, masks, x0, y0, x1, y1, rin, rout, rmino,
            tmask, rmask, tchan, rchan, pw, ph,
            bg_en, bg_mode, bg_r, dark_pct, nm_en, nm_m, man_t, man_r, eps,
        )
        return tar_ov, ref_ov, tiff_path, q_df, q_csv, tgt_on, ref_on, ratio_img, q_df

    run_roi_btn.click(
        fn=_on_build,
        inputs=[
            tgt, components['ref'], masks_state, roi_x0, roi_y0, roi_x1, roi_y1,
            rad_in, rad_out, rad_min_obj,
            tgt_mask_state, ref_mask_state, tgt_chan, ref_chan, px_w, px_h,
            pp_bg_enable, pp_bg_mode, pp_bg_radius, pp_dark_pct, pp_norm_enable, pp_norm_method,
            bak_tar, bak_ref, ratio_eps,
        ],
        outputs=[
            roi_tar_overlay, roi_ref_overlay, roi_tiff, roi_table, roi_csv,
            roi_tgt_on_and_img, roi_ref_on_and_img, roi_ratio_img, roi_quant_df_state,
        ],
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python test/test_roi_callbacks.py`
Expected: `All ROI callback logic tests passed`

- [ ] **Step 5: Commit**

```bash
git add dualcellquant/ui_callbacks_roi.py test/test_roi_callbacks.py
git commit -m "feat: add ROI rectangle callback logic (select, preview, build & quantify)"
```

---

### Task 4: Wire the ROI UI block into `ui.py`

**Files:**
- Modify: `dualcellquant/ui.py`

**Interfaces:**
- Consumes: `create_roi_callbacks` from Task 3 (`dualcellquant.ui_callbacks_roi`); `tgt`, `ref`, `masks_state`, `tgt_mask_state`, `ref_mask_state`, `rad_in`, `rad_out`, `rad_min_obj`, `tgt_chan`, `ref_chan`, `px_w`, `px_h`, `pp_bg_enable`, `pp_bg_mode`, `pp_bg_radius`, `pp_dark_pct`, `pp_norm_enable`, `pp_norm_method`, `bak_tar`, `bak_ref`, `ratio_eps` — all already defined earlier in the Step-by-Step tab.
- Produces: nothing new for later tasks to consume except the finished, running UI (Task 5 only touches the `localStorage` persistence blocks lower in the same file).

- [ ] **Step 1: Add the import**

In `dualcellquant/ui.py`, add near the other callback imports (after line 18):

```python
from dualcellquant.ui_callbacks_roi import create_roi_callbacks
```

- [ ] **Step 2: Insert the new UI block**

In `dualcellquant/ui.py`, insert immediately after the Step 4 output block ends and before line 264 (`gr.Markdown("## (Adv. Radial Intensity Profile)")`):

```python
                gr.Markdown("## (Adv. ROI Rectangle Quantify)")
                with gr.Accordion("Adv. ROI Rectangle Quantify", open=False):
                    gr.Markdown(
                        "Click twice on the Target image above to set opposite corners of the rectangle. "
                        "Cells overlapping the rectangle are quantified using the radial band settings from Step 4, "
                        "intersected with the rectangle."
                    )
                    with gr.Row():
                        roi_x0 = gr.Number(value=0, label="X0", precision=0)
                        roi_y0 = gr.Number(value=0, label="Y0", precision=0)
                        roi_x1 = gr.Number(value=0, label="X1", precision=0)
                        roi_y1 = gr.Number(value=0, label="Y1", precision=0)
                    roi_clear_btn = gr.Button("Clear ROI")
                    roi_pending_corner_state = gr.State()
                    roi_preview = gr.Image(type="pil", label="ROI preview (rectangle + selected cells)", width=600)
                    roi_selected_labels_text = gr.Markdown("Selected cells: (none)")

                    run_roi_btn = gr.Button("Build ROI Radial Mask & Quantify")
                    with gr.Row():
                        roi_tar_overlay = gr.Image(type="pil", label="Target overlay (ROI ∩ Radial AND mask)", width=600)
                        roi_ref_overlay = gr.Image(type="pil", label="Reference overlay (ROI ∩ Radial AND mask)", width=600)
                    roi_tiff = gr.File(label="Download ROI mask (TIFF)")
                    roi_table = gr.Dataframe(label="ROI per-cell intensities & ratios", interactive=False, pinned_columns=1)
                    roi_csv = gr.File(label="Download ROI CSV")
                    with gr.Row():
                        roi_tgt_on_and_img = gr.Image(type="pil", label="Target on ROI mask", width=600)
                        roi_ref_on_and_img = gr.Image(type="pil", label="Reference on ROI mask", width=600)
                        roi_ratio_img = gr.Image(type="pil", label="Ratio on ROI mask", width=600)
                    roi_quant_df_state = gr.State()

                roi_components = {
                    'tgt': tgt, 'ref': ref, 'masks_state': masks_state,
                    'tgt_mask_state': tgt_mask_state, 'ref_mask_state': ref_mask_state,
                    'roi_x0': roi_x0, 'roi_y0': roi_y0, 'roi_x1': roi_x1, 'roi_y1': roi_y1,
                    'roi_pending_corner_state': roi_pending_corner_state,
                    'roi_preview': roi_preview, 'roi_selected_labels_text': roi_selected_labels_text,
                    'roi_clear_btn': roi_clear_btn,
                    'run_roi_btn': run_roi_btn,
                    'roi_tar_overlay': roi_tar_overlay, 'roi_ref_overlay': roi_ref_overlay,
                    'roi_tiff': roi_tiff, 'roi_table': roi_table, 'roi_csv': roi_csv,
                    'roi_tgt_on_and_img': roi_tgt_on_and_img, 'roi_ref_on_and_img': roi_ref_on_and_img,
                    'roi_ratio_img': roi_ratio_img, 'roi_quant_df_state': roi_quant_df_state,
                    'rad_in': rad_in, 'rad_out': rad_out, 'rad_min_obj': rad_min_obj,
                    'tgt_chan': tgt_chan, 'ref_chan': ref_chan, 'px_w': px_w, 'px_h': px_h,
                    'pp_bg_enable': pp_bg_enable, 'pp_bg_mode': pp_bg_mode, 'pp_bg_radius': pp_bg_radius,
                    'pp_dark_pct': pp_dark_pct, 'pp_norm_enable': pp_norm_enable, 'pp_norm_method': pp_norm_method,
                    'bak_tar': bak_tar, 'bak_ref': bak_ref, 'ratio_eps': ratio_eps,
                }
                create_roi_callbacks(roi_components)
```

Note: the `roi_table` Dataframe output in `run_roi_btn.click`'s `outputs` list (Task 3, `_on_build` returns `q_df` for both `roi_table` and `roi_quant_df_state`) expects a `pd.DataFrame` — Gradio's `Dataframe` component accepts a `pandas.DataFrame` directly, matching how `radial_table` is populated in the existing Step 4 wiring.

- [ ] **Step 3: Verify the UI builds without errors**

Run: `python -c "from dualcellquant import build_ui; demo = build_ui(); print('UI built OK')"`
Expected: `UI built OK` with no exceptions (this mirrors the existing `test_ui()` check in `test/test_refactor.py`).

- [ ] **Step 4: Manual browser verification**

Run: `python serve.py` (or `python dualCellQuant.py`, whichever the project's existing dev-server entry point is — check `pyproject.toml` / `README.md` if unsure) and in a browser:

1. Load the sample images (💡 Try sample images), run Step 1 (segmentation), Step 2 (apply masks).
2. Open the "Adv. ROI Rectangle Quantify" accordion.
3. Click once near the top-left of a cell on the Target image, then click again near the bottom-right of the same cell (or a small cluster of cells).
4. Confirm: the `X0/Y0/X1/Y1` number boxes update, the preview image shows a yellow rectangle and green-highlighted selected cell(s), and "Selected cells: ..." lists the right label(s).
5. Edit `X1` manually to widen the rectangle; confirm the preview and selected-cells text update to include more cells.
6. Click "Build ROI Radial Mask & Quantify"; confirm the table shows only the selected cell(s) and the overlay images render.
7. Click "Clear ROI"; confirm all four numbers reset to 0 and the preview/text reset.

Document any coordinate-axis mismatch found in step 4 (e.g., if the rectangle appears rotated/transposed relative to the clicks) — if found, swap `x, y = evt.index` to `y, x = evt.index` in `_on_tgt_click` in `ui_callbacks_roi.py` and re-verify.

- [ ] **Step 5: Commit**

```bash
git add dualcellquant/ui.py
git commit -m "feat: wire Adv. ROI Rectangle Quantify section into Step-by-Step tab"
```

---

### Task 5: Persist ROI rectangle coordinates to `localStorage`

**Files:**
- Modify: `dualcellquant/ui.py` (three existing JS-persistence blocks inside the Step-by-Step tab)

**Interfaces:**
- Consumes: `roi_x0`, `roi_y0`, `roi_x1`, `roi_y1` components from Task 4.
- Produces: nothing consumed by later tasks — this is the final task in the plan.

- [ ] **Step 1: Add defaults and outputs to the `demo.load` settings-restore block**

In `dualcellquant/ui.py`, in the Step-by-Step tab's `demo.load(...)` call (starting around line 369), add `roi_x0, roi_y0, roi_x1, roi_y1` to the `outputs=[...]` list (right after `label_scale,` at the end):

```python
                        ratio_eps,
                        label_scale,
                        roi_x0, roi_y0, roi_x1, roi_y1,
                    ],
```

In the same block's `js=f"""..."""` string, add the four keys to the defaults dict `d = {{ ... }}` (right after `label_scale: {float(LABEL_SCALE)},`):

```python
                                label_scale: {float(LABEL_SCALE)},
                                roi_x0: 0, roi_y0: 0, roi_x1: 0, roi_y1: 0,
                            }};
```

And add them to the `return [...]` list (right after `s.label_scale,`):

```python
                                s.label_scale,
                                s.roi_x0, s.roi_y0, s.roi_x1, s.roi_y1,
                            ];
```

- [ ] **Step 2: Add auto-save wiring**

In the `for comp, key in [...]` loop that calls `_persist_change(comp, key)` (around line 495-504), add four entries:

```python
                    (px_w, 'px_w'), (px_h, 'px_h'), (label_scale, 'label_scale'),
                    (roi_x0, 'roi_x0'), (roi_y0, 'roi_y0'), (roi_x1, 'roi_x1'), (roi_y1, 'roi_y1'),
```

- [ ] **Step 3: Add to `reset_settings`**

In the `reset_settings.click(...)` block (around line 534-569), add `roi_x0, roi_y0, roi_x1, roi_y1` to its `outputs=[...]` list (after `label_scale,`) and add four `0`s to the end of the returned defaults list in its `js=f"""..."""` string (after `{float(LABEL_SCALE)},`):

```python
                        label_scale,
                        roi_x0, roi_y0, roi_x1, roi_y1,
                    ],
                    js=f"""
                    ...
                        return [
                            ...
                            {float(LABEL_SCALE)},
                            0, 0, 0, 0,
                        ];
                    }}
                    """,
```

- [ ] **Step 4: Manual browser verification**

Run: `python serve.py` and in a browser:

1. Set a rectangle via clicking or by typing values into `X0/Y0/X1/Y1`.
2. Reload the page (F5).
3. Confirm the four number boxes still show the last-used values (the preview does not need to auto-redraw on load — only the numbers must persist, since `masks_state` is cleared on reload anyway).
4. Click "Reset All Parameters".
5. Confirm the four number boxes reset to `0` and an alert confirms settings were cleared (matching existing `reset_settings` behavior for other fields).

- [ ] **Step 5: Commit**

```bash
git add dualcellquant/ui.py
git commit -m "feat: persist ROI rectangle coordinates to localStorage"
```
