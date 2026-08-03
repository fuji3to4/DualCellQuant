# Adv. ROI Rectangle Quantify — Design

## Goal

Add a new advanced feature to the Step-by-Step tab, placed immediately after "4. Build Radial Mask & Quantify" and before "Adv. Radial Intensity Profile". It lets the user draw a rectangle over the Target image to select a subset of cells and quantify only the intersection of each selected cell's radial band with that rectangle. This targets FRAP-style assays where the bleached spot is a rectangular region overlapping one or more segmented cells.

## Scope

- Step-by-Step tab only. Not added to the Radial Profile (quick) tab.
- Reuses existing Step 4 sliders (`rad_in`, `rad_out`, `rad_min_obj`) rather than adding independent radial controls.
- Does not modify `radial_mask()` or `integrate_and_quantify()` — both are reused unchanged.

## Overall Flow

1. User clicks twice on the Target image (`tgt` component) to define opposite corners of a rectangle. The four coordinates are also editable directly via Number inputs, and both mechanisms update the same state.
2. Any segmented cell label (from `masks_state`) that overlaps the rectangle by at least one pixel is a "selected cell." Non-overlapping cells are excluded.
3. A live preview image shows the rectangle outline and highlights the selected cells over the Target image.
4. On demand ("Build ROI Radial Mask & Quantify"), the selected cells' masks are passed through the existing `radial_mask()` using Step 4's current `rad_in`/`rad_out`/`rad_min_obj` values, producing a radial band per selected cell (based on each cell's full, unclipped shape).
5. The final quantification region is the intersection of that radial band with the rectangle (`radial_band_mask & rect_mask`). This is passed as `roi_mask` (with `roi_labels` = the radial band's label map) into the existing `integrate_and_quantify()`, which further intersects with the Step 2/3 AND-mask as it already does.
   - With default `rad_in=0` / `rad_out=100`, this reduces to "whole cell ∩ rectangle."
6. Results (table, overlays, CSV, mask TIFF) are displayed in a new, independent output block — they do not overwrite Step 4's outputs.

## UI

New elements added to the Step-by-Step tab, directly after the Step 4 output block:

```python
gr.Markdown("## (Adv. ROI Rectangle Quantify)")
with gr.Accordion("Adv. ROI Rectangle Quantify", open=False):
    gr.Markdown("Click twice on the Target image above to set opposite corners of the rectangle.")
    with gr.Row():
        roi_x0 = gr.Number(label="X0", value=0)
        roi_y0 = gr.Number(label="Y0", value=0)
        roi_x1 = gr.Number(label="X1", value=0)
        roi_y1 = gr.Number(label="Y1", value=0)
    roi_clear_btn = gr.Button("Clear ROI")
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
```

### Interaction details

- `tgt.select()` fires on click over the existing Target image input. It does not overwrite `tgt`'s own value; it only feeds pixel coordinates into the ROI logic. The first click stores a pending corner; the second click completes the rectangle, normalizes it (`x0<x1`, `y0<y1`), clamps to image bounds, and updates `roi_x0..roi_y1`.
- Each click also triggers a preview redraw: the Target image with a rectangle outline drawn (PIL `ImageDraw`) and selected-cell outlines highlighted (reusing `colorize_overlay`/`annotate_ids` from `visualization.py`), plus an update to `roi_selected_labels_text` (e.g., "Selected cells: 3, 7, 9" or "Selected cells: (none)").
- `.change()` on any of `roi_x0..roi_y1` re-runs the same selection + preview logic, so manual numeric entry behaves identically to clicking.
- `roi_clear_btn` resets all four numbers to 0 and clears the preview/selection text.
- `run_roi_btn.click()` performs the actual radial-mask-build + quantify pipeline and populates the output block.

## Backend Changes

### `dualcellquant/radial.py` — new function

```python
def select_masks_in_rect(masks: np.ndarray, x0: int, y0: int, x1: int, y1: int):
    """Filter a label mask to only cells overlapping a rectangle.

    Normalizes and clamps (x0,y0)-(x1,y1) to the mask bounds, builds a
    boolean rectangle mask, and finds every label in `masks` that has at
    least one pixel inside it.

    Returns (filtered_masks, rect_bool, selected_labels):
      - filtered_masks: copy of masks with all non-selected labels zeroed
      - rect_bool: 2D boolean array, True inside the rectangle
      - selected_labels: sorted list of int labels that overlap the rectangle
    """
```

`radial_mask()` and `integrate_and_quantify()` are not modified. `select_masks_in_rect()`'s output feeds directly into the existing `radial_mask(filtered_masks, rad_in, rad_out, rad_min_obj)`, and the intersection `rad_bool & rect_bool` is passed as `roi_mask` (with `roi_labels=rad_labels`) into the existing `integrate_and_quantify(...)` call, exactly like Step 4 does today.

### `dualcellquant/__init__.py`

Export `select_masks_in_rect` alongside the existing radial exports.

### `dualcellquant/ui_callbacks_roi.py` (new file)

Mirrors the structure of `ui_callbacks_radialprofile.py` (a modifiable, feature-scoped callback module, as opposed to `ui_callbacks_stepbystep.py` which is treated as stable). Contains:

- `create_roi_callbacks(components)` — wires all events below.
- A click handler bound to `tgt.select()` that tracks click stage (first vs. second corner) via a `gr.State`, updates `roi_x0..roi_y1`, and redraws the preview.
- A shared `_recompute_roi_preview(...)` helper used both by the click handler and by the `.change()` handlers on the four Number inputs, so click-driven and manually-typed coordinates behave identically.
- `_build_roi_and_quantify(...)` — implements the flow in "Overall Flow" step 4–6 and returns the table/overlays/CSV/TIFF outputs.
- `roi_clear_btn.click()` handler resetting coordinates and preview.

### `dualcellquant/ui.py`

- Add the new UI block described above, inside the Step-by-Step `TabItem`, right after the Step 4 output block and before the existing `## (Adv. Radial Intensity Profile)` markdown.
- Add new `gr.State`: `roi_click_stage_state` (tracks pending first-corner click), `roi_quant_df_state`.
- Call `create_roi_callbacks(components)` with the new components plus references to `tgt`, `masks_state`, `tgt_mask_state`, `ref_mask_state`, `rad_in`, `rad_out`, `rad_min_obj`, `px_w`, `px_h`, and the preprocessing/background/normalization components already used by Step 4's `_radial_and_quantify`.
- Extend the existing localStorage persistence (`SETTINGS_KEY` = `dcq_settings_v1`) to include `roi_x0`, `roi_y0`, `roi_x1`, `roi_y1`:
  - Add to the `demo.load` default dict and output list (default value `0` for all four).
  - Add to the `_persist_change` wiring loop.
  - Add to `reset_settings` defaults/outputs.
  - `rad_in`/`rad_out`/`rad_min_obj` are already persisted via Step 4 and need no changes.

## Error Handling

Consistent with existing code style (no new defensive layers beyond what the codebase already does):

- If `masks_state` is `None` (Step 1 not yet run), `select_masks_in_rect` / the build callback follow the same guard pattern as `apply_mask`/`integrate_and_quantify` (raise/short-circuit with empty outputs), not a new custom error path.
- If the rectangle overlaps no cells, `selected_labels` is empty; the build callback returns an empty `roi_table` and the preview text shows "Selected cells: (none)" — no exception.
- Rectangle coordinates are always normalized (min/max swap) and clamped to `[0, W]`/`[0, H]` before use, so out-of-range or reversed manual input can't produce invalid slicing.

## Out of Scope

- No changes to the Radial Profile (quick) tab.
- No support for multiple simultaneous rectangles — one active rectangle at a time (matches "Clear ROI" + redraw model).
- No drag-to-draw canvas — two-click corner selection only, per user's explicit choice.
