# Timelapse Cell Tracking UI — Design

## Goal

Add a new standalone page that lets a user upload multiple timelapse frames (single channel), run Cellpose-SAM segmentation on each frame, then use IoU-threshold + Hungarian ID matching to keep cell IDs consistent across frames. The matching algorithm already exists in `dualcellquant/tracking.py`. `relabel_to_previous` (single pair) is already wired manually into the Step-by-Step tab's "Maintain IDs across frames" accordion (`dualcellquant/ui_callbacks_stepbystep.py:161-208`) — upload one previous-frame label TIFF, set the "IoU threshold for ID match" slider, click a button to relabel the current frame. That only handles one frame transition at a time and requires manually re-segmenting and re-uploading TIFFs for every subsequent frame. `track_sequence` (the multi-frame batch version, which repeatedly calls `relabel_to_previous` across an entire ordered list of frames) is unwired and untested anywhere. This feature automates the multi-frame case end-to-end: upload all frames once, segment all, then track all with one adjustable threshold.

## Scope

- New standalone Gradio app, launched separately from the existing `dualCellQuant.py` (which keeps its two tabs: Step-by-Step, Radial Profile). No changes to `dualCellQuant.py`, `ui.py`, or the two existing callback modules.
- Single-channel only. No Target/Reference dual-channel handling and no intensity quantification in this feature — purely segmentation + ID tracking. Quantification across tracked frames is an explicit non-goal, to be considered separately later.
- Reuses `core.run_segmentation`, `tracking.track_sequence`, and (mostly) `visualization.py` unchanged. One new visualization helper is added (see below).
- No FastAPI mounting in `serve.py` for now — a plain launchable script is sufficient.

## Overall Flow

1. **Upload**: user selects multiple frame image files via `gr.File(file_count="multiple")`.
2. **Order**: filenames are natural-sorted (numeric-aware: `frame2` before `frame10`) and shown in an editable `gr.Dataframe` with `Order` and `Filename` columns. The user may retype the `Order` values and click **"Apply Order"** to re-sort before segmentation. This ordering defines the timelapse sequence used everywhere downstream.
3. **Segment All**: using shared segmentation params (channel, diameter, flow threshold, cellprob threshold, use GPU, drop-edge-cells options — same controls as the existing Step-by-Step tab), `core.run_segmentation` is called once per frame, with a `gr.Progress()` bar since this is the slow step. Each frame's image is passed as both `target_img` and `reference_img` args (shapes must match; `seg_source="target"` is fixed) since `run_segmentation` requires both arguments even for single-channel use. Raw per-frame label masks (`list[np.ndarray]`) are stored in `gr.State`.
4. **Track**: an `IoU threshold` slider (0–1, default 0.2, matching `tracking.py`'s default) drives `tracking.track_sequence(raw_labels, iou_threshold=...)`. This is cheap and re-runs on every slider change without re-segmenting. Produces relabeled per-frame masks and a list of per-frame-transition mapping DataFrames (`curr_id`, `assigned_prev_id`, `IoU`), stored in `gr.State`.
5. **Review**: a `gr.Slider` selects a single frame index. The selected frame's ID-colored overlay (same ID = same color across all frames) is shown, along with that frame's mapping table below it.
6. **Export**: two download buttons — the full tracked label stack as a multi-page TIFF, and the concatenated ID-mapping CSV (all frame transitions, with a `frame` column added).

## UI

New elements in a single-page `gr.Blocks()` app (mirrors `ui.py`'s head/styling so it looks like part of the same product):

```python
gr.Markdown("## 1. Upload frames")
frame_files = gr.File(file_count="multiple", label="Timelapse frames")
frame_order_table = gr.Dataframe(
    headers=["Order", "Filename"], datatype=["number", "str"],
    label="Frame order (edit Order column to reorder)", interactive=True,
)
apply_order_btn = gr.Button("Apply Order")

gr.Markdown("## 2. Segmentation")
with gr.Row():
    seg_channel = gr.Radio(...)      # same choices as Step-by-Step tab
    diameter = gr.Number(...)
    flow_threshold = gr.Slider(...)
    cellprob_threshold = gr.Slider(...)
    use_gpu = gr.Checkbox(...)
segment_all_btn = gr.Button("Segment All")

gr.Markdown("## 3. Tracking")
iou_threshold = gr.Slider(minimum=0.0, maximum=1.0, value=0.2, label="IoU threshold")
track_btn = gr.Button("Track")

gr.Markdown("## 4. Review & Export")
frame_slider = gr.Slider(label="Frame", minimum=0, maximum=0, step=1)
frame_overlay = gr.Image(type="pil", label="Tracked overlay (consistent ID colors)")
frame_mapping_table = gr.Dataframe(label="This frame's ID mapping", interactive=False)
with gr.Row():
    tracked_tiff = gr.File(label="Download tracked label stack (TIFF)")
    mapping_csv = gr.File(label="Download ID mapping CSV")
```

### Interaction details

- `frame_files.upload()` natural-sorts filenames and populates `frame_order_table`.
- `apply_order_btn.click()` reads the (possibly hand-edited) `Order` column, re-sorts the frame list accordingly, and updates `frame_order_state`.
- `segment_all_btn.click()` iterates the ordered frames, calling `core.run_segmentation` per frame under `gr.Progress()`, and stores results in `raw_labels_state`. Also sets `frame_slider`'s max to `len(frames) - 1`.
- `track_btn.click()` and `iou_threshold.release()` both call the tracking step (so dragging the slider and releasing re-tracks without a separate button press, in addition to the explicit button for the first run).
- `frame_slider.change()` redraws `frame_overlay` and `frame_mapping_table` for the selected frame from `tracked_labels_state`/`mapping_dfs_state`.

## Backend Changes

### `dualcellquant/visualization.py` — new function

```python
def label_image_by_id(masks: np.ndarray, palette: Optional[list] = None) -> Image.Image:
    """Color each labeled region by its absolute label ID (id % len(palette)),
    not by rank-among-labels-present. Ensures the same cell ID renders as the
    same color across frames where the set of present IDs differs (existing
    `vivid_label_image` uses `skimage.color.label2rgb`, which assigns colors by
    rank and is NOT ID-stable across frames — unsuitable for this feature).
    """
```
Used for `frame_overlay`, composed with the existing `annotate_ids()` for ID number text (unchanged, already ID-based).

### `dualcellquant/tracking_ui_utils.py` (new file) — small helpers with no existing home

```python
def natural_sort_key(filename: str) -> list:
    """Numeric-aware sort key: 'frame2' < 'frame10'."""

def build_mapping_csv(mapping_dfs: list[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate per-frame-transition mapping DataFrames with a 'frame' column."""

def save_label_stack_tiff(labels_list: list[np.ndarray]) -> str:
    """Write a multi-page TIFF of relabeled masks; returns the temp file path."""
```

### `dualcellquant/ui_timelapse.py` (new file)

`build_timelapse_ui()` — constructs the `gr.Blocks()` app described above (head/meta copied from `ui.py` for consistent branding), declares `gr.State`s (`frame_order_state`, `raw_labels_state`, `tracked_labels_state`, `mapping_dfs_state`), and calls `create_timelapse_callbacks(components)`.

### `dualcellquant/ui_callbacks_timelapse.py` (new file)

Mirrors the structure of `ui_callbacks_roi.py`: `create_timelapse_callbacks(components)` wires all the event handlers described in "Interaction details."

### `timelapseApp.py` (new file, repo root)

Sibling to `dualCellQuant.py`; launches `ui_timelapse.build_timelapse_ui()`.

### `dualcellquant/__init__.py`

Export the new `label_image_by_id` and the `tracking_ui_utils` helpers alongside existing exports.

## Error Handling

Consistent with existing code style (no new defensive layers beyond what's needed):

- Fewer than 2 frames uploaded → `gr.Error` raised before "Segment All" proceeds.
- Frame shape mismatch → `tracking.relabel_to_previous` already raises `ValueError` on shape mismatch during `track_sequence`; the callback catches it and re-raises as `gr.Error` naming the two offending filenames (by frame order index).
- A per-frame segmentation exception during "Segment All" aborts the whole batch with a `gr.Error` identifying which frame (filename) failed; no partial results are kept, matching the simplicity of the existing single-frame error handling in `ui_callbacks_stepbystep.py`.
- A frame with zero detected cells is allowed; `track_sequence`'s existing `cmax == 0` / `pmax == 0` handling in `_compute_overlap_iou` already treats subsequent detections as new IDs (births) with no special-casing needed here.

## Testing

`dualcellquant/tracking.py` currently has no test coverage anywhere in `test/`. Add:

- `test/test_tracking.py` — unit tests for `relabel_to_previous`/`track_sequence` using small synthetic label arrays: a straightforward match, a birth (new cell appears), a death (cell disappears), and a below-threshold case that should NOT match (forcing a new ID instead of a stale low-IoU link).
- Unit tests for `natural_sort_key` (numeric-aware ordering) and `label_image_by_id` (same ID → same color across two masks with different label sets present) in `test/test_timelapse_ui_utils.py`.

## Out of Scope

- No intensity quantification (Target/Reference ratios, per-cell stats) for tracked timelapse data — segmentation + ID tracking only.
- No FastAPI mounting into `serve.py`.
- No true drag-and-drop frame reordering (Gradio has no native support for it); reordering is via an editable `Order` column in a `gr.Dataframe` instead.
- No handling of splits/merges beyond what `tracking.py` already does today (best-IoU-wins via Hungarian assignment; unmatched objects get new IDs).
