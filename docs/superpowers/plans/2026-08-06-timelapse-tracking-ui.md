# Timelapse Cell Tracking UI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a new standalone Gradio page where a user uploads multiple single-channel timelapse frames, runs Cellpose-SAM segmentation on all of them, then uses IoU-threshold + Hungarian ID matching (`dualcellquant/tracking.py`) to keep cell IDs consistent across the sequence, with a frame-by-frame review view and TIFF/CSV export.

**Architecture:** New files only — `dualcellquant/tracking_ui_utils.py` (pure helpers: natural filename sort, mapping-CSV builder, multi-page TIFF writer), one new function in `dualcellquant/visualization.py` (`label_image_by_id`, an ID-stable colorizer), `dualcellquant/ui_timelapse.py` (page skeleton), `dualcellquant/ui_callbacks_timelapse.py` (event wiring, built incrementally), and `timelapseApp.py` (launch script). No existing file's *behavior* changes — `core.run_segmentation` and `tracking.track_sequence`/`relabel_to_previous` are reused unmodified.

**Tech Stack:** Python 3.11+, Gradio 6.5.1, NumPy, pandas, Pillow (PIL), scipy (via existing `tracking.py`), Cellpose-SAM (via existing `core.run_segmentation`). No new dependencies.

## Global Constraints

- Single-channel only. No Target/Reference dual-channel handling and no intensity quantification anywhere in this feature — segmentation + ID tracking only.
- `dualcellquant/dualCellQuant.py`, `dualcellquant/ui.py`, `dualcellquant/ui_callbacks_stepbystep.py`, `dualcellquant/ui_callbacks_radialprofile.py`, and `dualcellquant/ui_callbacks_roi.py` are **not modified** by this plan.
- No FastAPI mounting in `serve.py` for this feature.
- No drag-and-drop frame reordering (Gradio has no native support for it). Reordering is via an editable `Order` column in a `gr.Dataframe`, applied with an "Apply Order" button; only the `Order` column's values are trusted — edited `Filename` text is ignored.
- Two-step flow: "Segment All" (slow, batch) is decoupled from "Track" (fast, re-runnable on every IoU threshold change without re-segmenting).
- IoU threshold slider default is `0.2`, matching `tracking.py`'s default and the existing "Maintain IDs across frames" accordion in the Step-by-Step tab (`dualcellquant/ui.py:169`).
- Same cell ID must render as the same color across every frame. `visualization.vivid_label_image` (via `skimage.color.label2rgb`) assigns colors by *rank among labels present in that call*, which is **not** ID-stable across frames with different label sets — it must not be reused for the frame review overlay. Use the new `label_image_by_id` instead.
- This repo has **no pytest** — no `pytest` dependency, no `conftest.py`, no test runner config. Every existing test in `test/` is a plain executable script: top-level `print()`/`assert` statements, run directly as `uv run python test/<file>.py` (verified against `test/test_roi_rectangle.py`, `test/test_roi_preview.py`, `test/test_ui_event_wiring.py`). All new tests in this plan follow that exact convention — no pytest imports, no test classes, no fixtures.
- No `tifffile` dependency. Multi-page TIFF export uses `PIL.Image.save(..., save_all=True, append_images=[...])`, matching the PIL-only approach already used by `visualization.save_label_tiff`. Verified working for both uint16 and float32 label arrays with round-trip value fidelity.
- `core.run_segmentation(target_img, reference_img, seg_source, seg_channel, diameter, flow_threshold, cellprob_threshold, use_gpu, drop_edge_cells=True, inside_fraction_min=0.9, edge_margin_pct=0.0)` returns `(overlay, seg_tiff_path, mask_viz, masks)`. Since this feature is single-channel, the same PIL image is passed as both `target_img` and `reference_img`, with `seg_source` fixed to `"target"` (this is safe: `run_segmentation`'s only use of the two args is `seg_arr = tgt if seg_source == "target" else ref`, so passing identical arrays makes the choice moot).
- `tracking.track_sequence(labels_list, *, iou_threshold=0.2) -> (list[np.ndarray], list[pd.DataFrame])` — first frame is returned as-is with an empty mapping DataFrame (columns `curr_id`, `assigned_prev_id`, `IoU`); each subsequent mapping DataFrame has one row per current-frame label, with `IoU=0.0` and a freshly assigned ID for unmatched ("birth") labels. `relabel_to_previous` raises `ValueError` on frame shape mismatch.

---

### Task 1: Backfill test coverage for existing `tracking.py`

`dualcellquant/tracking.py` (`relabel_to_previous`, `track_sequence`) is existing, already-implemented code with **zero** test coverage anywhere in `test/`. This task characterizes its current (correct) behavior with regression tests before the new UI starts depending on it. No production code changes in this task — `relabel_to_previous`/`track_sequence` are used exactly as they exist today (see full source already read at `dualcellquant/tracking.py:1-181`).

**Files:**
- Create: `test/test_tracking.py`

**Interfaces:**
- Consumes: `dualcellquant.tracking.relabel_to_previous(prev_labels, curr_labels, *, iou_threshold=0.2) -> (relabeled: np.ndarray, mapping_df: pd.DataFrame, tiff_path: str)`; `dualcellquant.tracking.track_sequence(labels_list, *, iou_threshold=0.2) -> (list[np.ndarray], list[pd.DataFrame])`
- Produces: nothing new (test-only task)

- [ ] **Step 1: Write the regression test file**

```python
"""
Regression coverage for dualcellquant/tracking.py, which had no test
coverage anywhere in test/ before this file. Characterizes existing,
already-correct behavior of relabel_to_previous/track_sequence.
"""
import sys
sys.path.insert(0, '.')
import numpy as np
from dualcellquant.tracking import relabel_to_previous, track_sequence

print("Test 1: exact-match cell keeps its previous ID, unmatched cell is below threshold")
prev = np.zeros((10, 10), dtype=np.int32)
prev[0:3, 0:3] = 1
curr_below = np.zeros((10, 10), dtype=np.int32)
curr_below[2:5, 2:5] = 1  # overlaps prev's cell by 1/17 area -> IoU ~0.059, below 0.2 threshold
rel, df, tiff_path = relabel_to_previous(prev, curr_below, iou_threshold=0.2)
assert int(rel[3, 3]) == 2, f"expected new id 2 (below-threshold birth), got {rel[3, 3]}"
row = df[df["curr_id"] == 1].iloc[0]
assert int(row["assigned_prev_id"]) == 2
assert float(row["IoU"]) == 0.0
assert tiff_path is not None
print("  OK")

print("Test 2: match + birth + death in a single call")
prev2 = np.zeros((10, 10), dtype=np.int32)
prev2[0:3, 0:3] = 1   # will be matched by curr's raw id 2
prev2[5:8, 0:3] = 2   # death: no curr counterpart at all
curr2 = np.zeros((10, 10), dtype=np.int32)
curr2[5:8, 5:8] = 1   # birth: no overlap with any prev cell (raw id 1)
curr2[0:3, 0:3] = 2   # matches prev's label 1 exactly (raw id 2 -> relabeled to 1)
rel2, df2, _ = relabel_to_previous(prev2, curr2, iou_threshold=0.2)
assert int(rel2[1, 1]) == 1, "matched cell should carry prev's id 1"
assert int(rel2[6, 6]) == 3, "birth cell should get a fresh id (pmax=2 -> next_id=3)"
assert 2 not in np.unique(rel2), "dead prev id 2 must not be reused or reappear"
print("  OK")

print("Test 3: track_sequence propagates identity across 3 frames, including a death")
frame0 = np.zeros((10, 10), dtype=np.int32)
frame0[0:3, 0:3] = 1
frame1 = np.zeros((10, 10), dtype=np.int32)
frame1[0:3, 0:3] = 1   # same cell, same raw id -> stays tracked id 1
frame1[5:8, 5:8] = 2   # birth -> tracked id 2
frame2 = np.zeros((10, 10), dtype=np.int32)
frame2[5:8, 5:8] = 1   # only the (tracked-id-2) cell survives, raw id renumbered; frame1's id-1 cell dies
out_labels, mappings = track_sequence([frame0, frame1, frame2], iou_threshold=0.2)
assert len(out_labels) == 3 and len(mappings) == 3
assert list(mappings[0].columns) == ["curr_id", "assigned_prev_id", "IoU"]
assert mappings[0].empty
assert int(out_labels[2][6, 6]) == 2, "surviving cell should keep tracked id 2 from frame1"
assert 1 not in np.unique(out_labels[2]), "frame1's tracked id 1 died and must not reappear in frame2"
print("  OK")

print("\nAll tracking.py regression tests passed")
```

- [ ] **Step 2: Run the test and verify it passes**

Run: `uv run python test/test_tracking.py`
Expected: all three `OK` lines print, followed by "All tracking.py regression tests passed", exit code 0. (No implementation step needed — `tracking.py` is unmodified existing code; this run should pass immediately.)

- [ ] **Step 3: Commit**

```bash
git add test/test_tracking.py
git commit -m "test: add regression coverage for tracking.py (previously untested)"
```

---

### Task 2: Timelapse utility helpers (sort, CSV, TIFF stack, ID-stable coloring)

**Files:**
- Create: `dualcellquant/tracking_ui_utils.py`
- Modify: `dualcellquant/visualization.py` (add `label_image_by_id`)
- Modify: `dualcellquant/__init__.py` (export new symbols)
- Test: `test/test_timelapse_ui_utils.py`

**Interfaces:**
- Consumes: nothing beyond `numpy`, `pandas`, `PIL.Image`, `tempfile` (all already used elsewhere in this codebase)
- Produces:
  - `dualcellquant.tracking_ui_utils.natural_sort_key(filename: str) -> list` — numeric-aware sort key
  - `dualcellquant.tracking_ui_utils.build_mapping_csv(mapping_dfs: list[pd.DataFrame]) -> pd.DataFrame` — concatenates per-frame mapping tables with a leading `frame` column (0-indexed)
  - `dualcellquant.tracking_ui_utils.save_label_stack_tiff(labels_list: list[np.ndarray]) -> str` — writes a multi-page TIFF, returns the temp file path
  - `dualcellquant.visualization.label_image_by_id(masks: np.ndarray, palette: list | None = None) -> PIL.Image.Image` — colors each label by `label_id % len(palette)`, background (label 0) is black

- [ ] **Step 1: Write the failing tests**

```python
"""
Tests for dualcellquant/tracking_ui_utils.py and the ID-stable colorizer
dualcellquant.visualization.label_image_by_id.
"""
import sys
sys.path.insert(0, '.')
import numpy as np
import pandas as pd
from PIL import Image
from dualcellquant.tracking_ui_utils import natural_sort_key, build_mapping_csv, save_label_stack_tiff
from dualcellquant.visualization import label_image_by_id

print("Test 1: natural_sort_key orders numeric suffixes correctly, not lexically")
names = ["frame10.png", "frame2.png", "frame1.png"]
assert sorted(names, key=natural_sort_key) == ["frame1.png", "frame2.png", "frame10.png"]
print("  OK")

print("Test 2: natural_sort_key is case-insensitive for the non-numeric parts")
assert sorted(["B.tif", "a.tif"], key=natural_sort_key) == ["a.tif", "B.tif"]
print("  OK")

print("Test 3: build_mapping_csv concatenates with a leading 'frame' column, empty frames contribute 0 rows")
df0 = pd.DataFrame(columns=["curr_id", "assigned_prev_id", "IoU"])  # first frame, always empty
df1 = pd.DataFrame([{"curr_id": 1, "assigned_prev_id": 1, "IoU": 1.0}, {"curr_id": 2, "assigned_prev_id": 3, "IoU": 0.0}])
out = build_mapping_csv([df0, df1])
assert list(out.columns) == ["frame", "curr_id", "assigned_prev_id", "IoU"]
assert out["frame"].tolist() == [1, 1]
assert len(out) == 2
print("  OK")

print("Test 4: build_mapping_csv on an empty list returns an empty frame with the right columns")
empty_out = build_mapping_csv([])
assert list(empty_out.columns) == ["frame", "curr_id", "assigned_prev_id", "IoU"]
assert empty_out.empty
print("  OK")

print("Test 5: save_label_stack_tiff round-trips a multi-page label stack, uint16 case")
stack = [np.zeros((5, 5), dtype=np.int32) for _ in range(3)]
stack[0][0, 0] = 2
stack[1][0, 0] = 300
stack[2][0, 0] = 5000
path = save_label_stack_tiff(stack)
img = Image.open(path)
n_frames = getattr(img, "n_frames", 1)
assert n_frames == 3
for i in range(n_frames):
    img.seek(i)
    arr = np.array(img)
    assert arr.dtype == np.uint16
    assert int(arr[0, 0]) == int(stack[i][0, 0])
img.close()
print("  OK")

print("Test 6: save_label_stack_tiff falls back to float32 when any label exceeds uint16 range")
stack_big = [np.zeros((4, 4), dtype=np.int64) for _ in range(2)]
stack_big[0][0, 0] = 10
stack_big[1][0, 0] = 70000
path2 = save_label_stack_tiff(stack_big)
img2 = Image.open(path2)
for i in range(getattr(img2, "n_frames", 1)):
    img2.seek(i)
    arr2 = np.array(img2)
    assert arr2.dtype == np.float32
    assert float(arr2[0, 0]) == float(stack_big[i][0, 0])
img2.close()
print("  OK")

print("Test 7: label_image_by_id renders the same absolute ID as the same color across two different masks")
mask_a = np.zeros((10, 10), dtype=np.int32)
mask_a[0:3, 0:3] = 5
mask_a[5:8, 5:8] = 7
mask_b = np.zeros((10, 10), dtype=np.int32)
mask_b[0:3, 0:3] = 5   # same absolute id 5, but a completely different set of other labels present
mask_b[5:8, 5:8] = 42
img_a = label_image_by_id(mask_a)
img_b = label_image_by_id(mask_b)
arr_a = np.array(img_a)
arr_b = np.array(img_b)
assert tuple(arr_a[1, 1]) == tuple(arr_b[1, 1]), "label id 5 must render as the same color in both masks"
assert tuple(arr_a[0, 0]) == (0, 0, 0), "background (label 0) must stay black"
print("  OK")

print("\nAll timelapse utility tests passed")
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run python test/test_timelapse_ui_utils.py`
Expected: `ModuleNotFoundError: No module named 'dualcellquant.tracking_ui_utils'` (and/or `ImportError: cannot import name 'label_image_by_id'`)

- [ ] **Step 3: Implement `tracking_ui_utils.py`**

```python
"""
Pure-logic helpers for the Timelapse Tracking page (dualcellquant/ui_timelapse.py).
No Gradio imports here — these are unit-testable independent of any UI runtime.
"""
from __future__ import annotations

import re
import tempfile
from typing import List, Optional

import numpy as np
import pandas as pd
from PIL import Image

_MAPPING_COLUMNS = ["curr_id", "assigned_prev_id", "IoU"]


def natural_sort_key(filename: str) -> list:
    """Numeric-aware, case-insensitive sort key: 'frame2' sorts before 'frame10'."""
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", filename)]


def build_mapping_csv(mapping_dfs: List[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate per-frame ID-mapping DataFrames (as returned by
    tracking.track_sequence) into one table with a leading 'frame' column
    (0-indexed: the position of that mapping in the input list).
    """
    if not mapping_dfs:
        return pd.DataFrame(columns=["frame"] + _MAPPING_COLUMNS)
    parts = []
    for i, df in enumerate(mapping_dfs):
        part = df.copy()
        part.insert(0, "frame", i)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def save_label_stack_tiff(labels_list: List[np.ndarray]) -> str:
    """Write a list of 2D integer label arrays as one multi-page TIFF.

    Uses uint16 if every label fits (matches visualization.save_label_tiff's
    dtype rule), otherwise float32 for the whole stack so every page shares
    one dtype.
    """
    if not labels_list:
        raise ValueError("labels_list must not be empty")
    global_max = max((int(a.max()) if a.size > 0 else 0) for a in labels_list)
    dtype = np.uint16 if global_max <= 65535 else np.float32
    frames = [Image.fromarray(a.astype(dtype, copy=False)) for a in labels_list]
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix="_tracked_labels.tif")
    tmp.close()
    frames[0].save(tmp.name, save_all=True, append_images=frames[1:])
    return tmp.name
```

- [ ] **Step 4: Add `label_image_by_id` to `visualization.py`**

Add near `vivid_label_image` (`dualcellquant/visualization.py:128-131`):

```python
_ID_STABLE_PALETTE = [
    (228, 26, 28), (55, 126, 184), (77, 175, 74), (152, 78, 163),
    (255, 127, 0), (255, 255, 51), (166, 86, 40), (247, 129, 191),
    (153, 153, 153), (23, 190, 207),
]


def label_image_by_id(masks: np.ndarray, palette: Optional[list] = None) -> Image.Image:
    """Color each labeled region by its absolute label ID (id % len(palette)).

    Unlike vivid_label_image (which uses skimage.color.label2rgb and assigns
    colors by rank among labels present in a single call), this makes the
    same ID render as the same color across separate calls even when the set
    of present IDs differs between calls — required for the Timelapse
    Tracking page, where the same call is applied to each frame's tracked
    labels independently.
    """
    pal = palette if palette is not None else _ID_STABLE_PALETTE
    out = np.zeros((*masks.shape, 3), dtype=np.uint8)
    for lab in np.unique(masks):
        if lab == 0:
            continue
        out[masks == lab] = pal[int(lab) % len(pal)]
    return Image.fromarray(out)
```

(`Optional` is already imported at the top of `visualization.py`; no new import needed there.)

- [ ] **Step 5: Export the new symbols from `dualcellquant/__init__.py`**

Add to the visualization import block (`dualcellquant/__init__.py:45-56`) and its `__all__` entry, and add a new tracking_ui_utils import block plus `__all__` entries:

```python
# Visualization functions
from .visualization import (
    colorize_overlay,
    vivid_label_image,
    label_image_by_id,
    annotate_ids,
    arr01_to_pil_for_preview,
    save_bool_mask_tiff,
    save_label_tiff,
    plot_radial_profile_with_peaks,
    save_radial_profile_grid_png,
    build_radial_profile_grid_image,
    build_roi_preview,
)

# Timelapse UI utility functions
from .tracking_ui_utils import (
    natural_sort_key,
    build_mapping_csv,
    save_label_stack_tiff,
)
```

And in `__all__`:

```python
    # Visualization
    "colorize_overlay",
    "vivid_label_image",
    "label_image_by_id",
    "annotate_ids",
    "arr01_to_pil_for_preview",
    "save_bool_mask_tiff",
    "save_label_tiff",
    "plot_radial_profile_with_peaks",
    "save_radial_profile_grid_png",
    "build_radial_profile_grid_image",
    "build_roi_preview",
    # Timelapse UI utils
    "natural_sort_key",
    "build_mapping_csv",
    "save_label_stack_tiff",
```

- [ ] **Step 6: Run the tests to verify they pass**

Run: `uv run python test/test_timelapse_ui_utils.py`
Expected: all 7 `OK` lines print, followed by "All timelapse utility tests passed", exit code 0.

- [ ] **Step 7: Commit**

```bash
git add dualcellquant/tracking_ui_utils.py dualcellquant/visualization.py dualcellquant/__init__.py test/test_timelapse_ui_utils.py
git commit -m "feat: add timelapse UI helpers (natural sort, mapping CSV, TIFF stack, ID-stable coloring)"
```

---

### Task 3: Timelapse page skeleton, callback stub, and launch script

**Files:**
- Create: `dualcellquant/ui_timelapse.py`
- Create: `dualcellquant/ui_callbacks_timelapse.py` (stub only — filled in by Tasks 4–6)
- Create: `timelapseApp.py`
- Test: `test/test_timelapse_ui_build.py`

**Interfaces:**
- Consumes: `gradio` only (no `dualcellquant` core/tracking imports in this task — those arrive in Task 4+ via the callbacks module)
- Produces:
  - `dualcellquant.ui_timelapse.build_timelapse_ui() -> gr.Blocks`
  - `dualcellquant.ui_callbacks_timelapse.create_timelapse_callbacks(components: dict) -> None` (stub body `pass` in this task)
  - Component dict keys used by every later task: `frame_files`, `frame_order_table`, `apply_order_btn`, `frame_order_state`, `seg_chan`, `diameter`, `flow_th`, `cellprob_th`, `use_gpu`, `seg_drop_edge`, `segment_all_btn`, `raw_labels_state`, `iou_threshold`, `track_btn`, `tracked_labels_state`, `mapping_dfs_state`, `frame_slider`, `frame_overlay`, `frame_mapping_table`, `tracked_tiff`, `mapping_csv`

- [ ] **Step 1: Write the callback stub**

```python
"""
Callback functions for the Timelapse Tracking page.
Filled in incrementally: Upload & Order, then Segment All, then Track/Review/Export.
"""


def create_timelapse_callbacks(components: dict) -> None:
    """Wire up all callbacks for the Timelapse Tracking page.

    Args:
        components: dict of Gradio components from ui_timelapse.build_timelapse_ui()
    """
    pass
```

Save as `dualcellquant/ui_callbacks_timelapse.py`.

- [ ] **Step 2: Write the page skeleton**

```python
"""
Gradio UI for the Timelapse Tracking page.

Standalone page: upload multiple single-channel timelapse frames, segment
each with Cellpose-SAM, then track cell IDs across frames via IoU-threshold
+ Hungarian matching (dualcellquant.tracking.track_sequence).
"""

import gradio as gr

from dualcellquant.ui_callbacks_timelapse import create_timelapse_callbacks


def build_timelapse_ui():
    with gr.Blocks(
        title="DualCellQuant - Timelapse Tracking",
        head="""
                <meta charset="utf-8">
                <meta name="viewport" content="width=device-width, initial-scale=1.0">
                <meta name="description" content="DualCellQuant Timelapse Tracking: multi-frame Cellpose-SAM segmentation with IoU-threshold cell ID matching across time.">
        """,
    ) as demo:
        gr.HTML(
            '''
            <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
                <h1 style="margin:0;font-size:2em;line-height:1.2;">Timelapse Tracking</h1>
            </div>
            <div style="margin:6px 0 10px 0;line-height:1.6;">
                <p style="margin:0;"><em>Upload timelapse frames, segment all with Cellpose-SAM, then track cell IDs across frames by IoU threshold.</em></p>
            </div>
            '''
        )

        gr.Markdown("## 1. Upload frames")
        frame_files = gr.File(file_count="multiple", label="Timelapse frames")
        frame_order_table = gr.Dataframe(
            headers=["Order", "Filename"],
            datatype=["number", "str"],
            label="Frame order (edit Order column, then Apply Order)",
            interactive=True,
        )
        apply_order_btn = gr.Button("Apply Order")
        frame_order_state = gr.State([])

        gr.Markdown("## 2. Segmentation")
        with gr.Accordion("Segmentation params", open=True):
            seg_chan = gr.Radio(["gray", "R", "G", "B"], value="gray", label="Segmentation channel")
            diameter = gr.Slider(0, 200, value=0, step=1, label="Diameter (px, 0=auto)")
            flow_th = gr.Slider(0.0, 1.5, value=0.4, step=0.05, label="Flow threshold")
            cellprob_th = gr.Slider(-6.0, 6.0, value=0.0, step=0.1, label="Cellprob threshold")
            use_gpu = gr.Checkbox(value=True, label="Use GPU if available")
            seg_drop_edge = gr.Checkbox(value=True, label="Exclude edge-touching labels")
        segment_all_btn = gr.Button("Segment All")
        raw_labels_state = gr.State([])

        gr.Markdown("## 3. Tracking")
        iou_threshold = gr.Slider(0.0, 1.0, value=0.2, step=0.05, label="IoU threshold for ID match")
        track_btn = gr.Button("Track")
        tracked_labels_state = gr.State([])
        mapping_dfs_state = gr.State([])

        gr.Markdown("## 4. Review & Export")
        frame_slider = gr.Slider(label="Frame", minimum=0, maximum=0, step=1, value=0)
        frame_overlay = gr.Image(type="pil", label="Tracked overlay (consistent ID colors)")
        frame_mapping_table = gr.Dataframe(label="This frame's ID mapping", interactive=False)
        with gr.Row():
            tracked_tiff = gr.File(label="Download tracked label stack (TIFF)")
            mapping_csv = gr.File(label="Download ID mapping CSV")

        components = {
            'frame_files': frame_files,
            'frame_order_table': frame_order_table,
            'apply_order_btn': apply_order_btn,
            'frame_order_state': frame_order_state,
            'seg_chan': seg_chan,
            'diameter': diameter,
            'flow_th': flow_th,
            'cellprob_th': cellprob_th,
            'use_gpu': use_gpu,
            'seg_drop_edge': seg_drop_edge,
            'segment_all_btn': segment_all_btn,
            'raw_labels_state': raw_labels_state,
            'iou_threshold': iou_threshold,
            'track_btn': track_btn,
            'tracked_labels_state': tracked_labels_state,
            'mapping_dfs_state': mapping_dfs_state,
            'frame_slider': frame_slider,
            'frame_overlay': frame_overlay,
            'frame_mapping_table': frame_mapping_table,
            'tracked_tiff': tracked_tiff,
            'mapping_csv': mapping_csv,
        }
        create_timelapse_callbacks(components)

    return demo
```

Save as `dualcellquant/ui_timelapse.py`.

- [ ] **Step 3: Write the launch script**

```python
#!/usr/bin/env python3
"""
DualCellQuant - Timelapse Tracking page.

To use:
    uv run python timelapseApp.py  # Launches Gradio UI
"""

from dualcellquant.ui_timelapse import build_timelapse_ui

if __name__ == "__main__":
    demo = build_timelapse_ui()
    demo.queue().launch()
```

Save as `timelapseApp.py` at the repo root (sibling to `dualCellQuant.py`).

- [ ] **Step 4: Write the smoke test**

```python
"""
Smoke test: the Timelapse Tracking page builds without error and exposes
the expected top-level controls.
"""
import sys
sys.path.insert(0, '.')

from dualcellquant.ui_timelapse import build_timelapse_ui

demo = build_timelapse_ui()
cfg = demo.get_config_file()
comps = cfg['components']

print(f"Built timelapse app: {len(comps)} components")

print("Test 1: expected buttons are present")
labels = {c.get('props', {}).get('value') for c in comps if c.get('type') == 'button'}
for expected in ["Apply Order", "Segment All", "Track"]:
    assert expected in labels, f"missing button: {expected}"
print("  OK")

print("Test 2: expected file inputs/outputs are present")
file_labels = {c.get('props', {}).get('label') for c in comps if c.get('type') == 'file'}
assert "Timelapse frames" in file_labels
assert "Download tracked label stack (TIFF)" in file_labels
assert "Download ID mapping CSV" in file_labels
print("  OK")

print("\nAll timelapse UI build smoke tests passed")
```

Save as `test/test_timelapse_ui_build.py`.

- [ ] **Step 5: Run the smoke test**

Run: `uv run python test/test_timelapse_ui_build.py`
Expected: both `OK` lines print, followed by "All timelapse UI build smoke tests passed", exit code 0.

- [ ] **Step 6: Commit**

```bash
git add dualcellquant/ui_timelapse.py dualcellquant/ui_callbacks_timelapse.py timelapseApp.py test/test_timelapse_ui_build.py
git commit -m "feat: add Timelapse Tracking page skeleton and launch script"
```

---

### Task 4: Upload & Order callbacks

**Files:**
- Modify: `dualcellquant/ui_callbacks_timelapse.py`
- Test: `test/test_timelapse_callbacks.py` (new — extended by Tasks 5 and 6)

**Interfaces:**
- Consumes: component dict keys from Task 3 (`frame_files`, `frame_order_table`, `apply_order_btn`, `frame_order_state`)
- Produces:
  - `dualcellquant.ui_callbacks_timelapse.frames_from_upload(file_paths: list[str]) -> tuple[list[tuple[str, str]], list[list]]` — returns `(ordered_pairs, table_rows)` where `ordered_pairs` is `[(filename, filepath), ...]` natural-sorted, and `table_rows` is `[[1, filename], [2, filename], ...]`
  - `dualcellquant.ui_callbacks_timelapse.apply_manual_order(order_column, current_order: list[tuple[str, str]]) -> tuple[list[tuple[str, str]], list[list]]` — re-sorts `current_order` by `order_column`'s values (position-paired, `Filename` text ignored), stable on ties; raises `ValueError` if lengths mismatch

- [ ] **Step 1: Write the failing tests**

```python
"""
Tests for the pure Timelapse callback logic (no Gradio runtime needed).
Extended by later tasks as more of ui_callbacks_timelapse.py is filled in.
"""
import sys
sys.path.insert(0, '.')
from dualcellquant.ui_callbacks_timelapse import frames_from_upload, apply_manual_order

print("Test 1: frames_from_upload natural-sorts by filename")
ordered, rows = frames_from_upload(["/tmp/frame10.png", "/tmp/frame2.png", "/tmp/frame1.png"])
assert [f for f, _ in ordered] == ["frame1.png", "frame2.png", "frame10.png"]
assert rows == [[1, "frame1.png"], [2, "frame2.png"], [3, "frame10.png"]]
print("  OK")

print("Test 2: frames_from_upload with no files returns empty")
ordered2, rows2 = frames_from_upload([])
assert ordered2 == [] and rows2 == []
print("  OK")

print("Test 3: apply_manual_order re-sorts by Order column, ignoring Filename text")
current = [("a.png", "/p/a.png"), ("b.png", "/p/b.png"), ("c.png", "/p/c.png")]
new_order, rows3 = apply_manual_order([3, 1, 2], current)
assert [f for f, _ in new_order] == ["b.png", "c.png", "a.png"]
assert rows3 == [[1, "b.png"], [2, "c.png"], [3, "a.png"]]
print("  OK")

print("Test 4: apply_manual_order raises ValueError on row-count mismatch")
try:
    apply_manual_order([1, 2], current)
    raise AssertionError("expected ValueError")
except ValueError:
    pass
print("  OK")

print("\nAll Upload & Order callback tests passed")
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run python test/test_timelapse_callbacks.py`
Expected: `ImportError: cannot import name 'frames_from_upload' from 'dualcellquant.ui_callbacks_timelapse'`

- [ ] **Step 3: Implement `frames_from_upload`, `apply_manual_order`, and wire them up**

Replace the stub body of `dualcellquant/ui_callbacks_timelapse.py` with:

```python
"""
Callback functions for the Timelapse Tracking page.
"""

import os

import gradio as gr

from dualcellquant.tracking_ui_utils import natural_sort_key


def frames_from_upload(file_paths):
    """Natural-sort uploaded file paths by filename.

    Returns (ordered_pairs, table_rows):
      ordered_pairs: [(filename, filepath), ...] in natural-sort order
      table_rows: [[1, filename], [2, filename], ...] for a gr.Dataframe
        with headers=["Order", "Filename"]
    """
    if not file_paths:
        return [], []
    ordered = sorted(
        ((os.path.basename(p), p) for p in file_paths),
        key=lambda pair: natural_sort_key(pair[0]),
    )
    rows = [[i + 1, filename] for i, (filename, _path) in enumerate(ordered)]
    return ordered, rows


def apply_manual_order(order_column, current_order):
    """Re-sort current_order by the (possibly hand-edited) Order column.

    order_column: an iterable of order values (numbers), one per row, in the
      same row-position as current_order. Filename edits are ignored — only
      position + Order value matter. Ties keep original relative order.
    Returns (new_order, table_rows) in the same shapes as frames_from_upload.
    Raises ValueError if order_column and current_order have different lengths.
    """
    if not current_order:
        return [], []
    order_values = list(order_column)
    if len(order_values) != len(current_order):
        raise ValueError(
            f"Order column has {len(order_values)} rows but {len(current_order)} frames are loaded"
        )
    paired = sorted(zip(order_values, current_order), key=lambda p: float(p[0]))
    new_order = [item for _, item in paired]
    rows = [[i + 1, filename] for i, (filename, _path) in enumerate(new_order)]
    return new_order, rows


def create_timelapse_callbacks(components: dict) -> None:
    """Wire up all callbacks for the Timelapse Tracking page.

    Args:
        components: dict of Gradio components from ui_timelapse.build_timelapse_ui()
    """
    frame_files = components['frame_files']
    frame_order_table = components['frame_order_table']
    apply_order_btn = components['apply_order_btn']
    frame_order_state = components['frame_order_state']

    def _on_upload(file_paths):
        return frames_from_upload(file_paths or [])

    frame_files.upload(
        fn=_on_upload,
        inputs=[frame_files],
        outputs=[frame_order_state, frame_order_table],
    )

    def _on_apply_order(order_df, current_order):
        if order_df is None or len(order_df) == 0:
            return current_order or [], []
        order_column = order_df.iloc[:, 0].tolist()
        return apply_manual_order(order_column, current_order or [])

    apply_order_btn.click(
        fn=_on_apply_order,
        inputs=[frame_order_table, frame_order_state],
        outputs=[frame_order_state, frame_order_table],
    )
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run python test/test_timelapse_callbacks.py`
Expected: all 4 `OK` lines print, followed by "All Upload & Order callback tests passed", exit code 0.

- [ ] **Step 5: Run the Task 3 smoke test again to confirm no regression**

Run: `uv run python test/test_timelapse_ui_build.py`
Expected: passes as before (the real `create_timelapse_callbacks` now wires real events instead of `pass`, but component structure is unchanged).

- [ ] **Step 6: Commit**

```bash
git add dualcellquant/ui_callbacks_timelapse.py test/test_timelapse_callbacks.py
git commit -m "feat: wire Upload & Order callbacks for Timelapse Tracking page"
```

---

### Task 5: Segment All callbacks

**Files:**
- Modify: `dualcellquant/ui_callbacks_timelapse.py`
- Modify: `test/test_timelapse_callbacks.py`

**Interfaces:**
- Consumes: `dualcellquant.core.run_segmentation(target_img, reference_img, seg_source, seg_channel, diameter, flow_threshold, cellprob_threshold, use_gpu, drop_edge_cells=True, inside_fraction_min=0.9, edge_margin_pct=0.0) -> (overlay, seg_tiff_path, mask_viz, masks: np.ndarray)`; component dict keys `seg_chan`, `diameter`, `flow_th`, `cellprob_th`, `use_gpu`, `seg_drop_edge`, `segment_all_btn`, `raw_labels_state`, `frame_slider`, plus `frame_order_state` from Task 4
- Produces: `dualcellquant.ui_callbacks_timelapse.segment_all_frames(ordered_frames: list[tuple[str, str]], seg_channel, diameter, flow_threshold, cellprob_threshold, use_gpu, drop_edge_cells, progress=None) -> list[np.ndarray]` — raises `RuntimeError` naming the failing filename if any frame's segmentation raises

- [ ] **Step 1: Write the failing tests**

Append to `test/test_timelapse_callbacks.py`:

```python
print("Test 5: segment_all_frames calls run_segmentation per ordered frame and collects masks")
import os
import tempfile
import numpy as np
from PIL import Image
import dualcellquant.ui_callbacks_timelapse as cb

def _fake_run_segmentation(tgt_img, ref_img, seg_source, seg_channel, diameter, flow_th, cellprob_th, use_gpu, drop_edge_cells=True, inside_fraction_min=0.9, edge_margin_pct=0.0):
    assert seg_source == "target"
    assert tgt_img is ref_img  # same PIL image passed for both, single-channel mode
    masks = np.zeros((4, 4), dtype=np.int32)
    masks[0, 0] = 1
    return None, None, None, masks

seg_paths = []
for i in range(2):
    p = os.path.join(tempfile.gettempdir(), f"dcq_seg_test_{i}.png")
    Image.fromarray((np.random.rand(4, 4, 3) * 255).astype(np.uint8)).save(p)
    seg_paths.append(p)
ordered = [(os.path.basename(p), p) for p in seg_paths]

orig_run_segmentation = cb.run_segmentation
cb.run_segmentation = _fake_run_segmentation
try:
    result = cb.segment_all_frames(ordered, "gray", 0, 0.4, 0.0, True, True)
    assert len(result) == 2
    assert all(isinstance(m, np.ndarray) for m in result)
finally:
    cb.run_segmentation = orig_run_segmentation
print("  OK")

print("Test 6: segment_all_frames raises RuntimeError naming the failing filename")
def _failing_run_segmentation(*args, **kwargs):
    raise ValueError("boom")

cb.run_segmentation = _failing_run_segmentation
try:
    try:
        cb.segment_all_frames(ordered, "gray", 0, 0.4, 0.0, True, True)
        raise AssertionError("expected RuntimeError")
    except RuntimeError as e:
        assert ordered[0][0] in str(e), f"expected failing filename in error, got: {e}"
finally:
    cb.run_segmentation = orig_run_segmentation
    for p in seg_paths:
        os.remove(p)
print("  OK")

print("\nAll Segment All callback tests passed")
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run python test/test_timelapse_callbacks.py`
Expected: prior 4 tests pass, then `AttributeError: module 'dualcellquant.ui_callbacks_timelapse' has no attribute 'run_segmentation'` (or `segment_all_frames`)

- [ ] **Step 3: Implement `segment_all_frames` and wire the "Segment All" button**

In `dualcellquant/ui_callbacks_timelapse.py`, add the import and function, and extend `create_timelapse_callbacks`:

Add to the top-level imports:

```python
from PIL import Image

from dualcellquant.core import run_segmentation
```

Add the module-level function (below `apply_manual_order`):

```python
def segment_all_frames(ordered_frames, seg_channel, diameter, flow_threshold, cellprob_threshold, use_gpu, drop_edge_cells, progress=None):
    """Run core.run_segmentation on each ordered frame's image.

    Single-channel mode: the same PIL image is passed as both target_img and
    reference_img, with seg_source fixed to "target". Returns a list of raw
    label masks, one per frame, in ordered_frames order. Raises RuntimeError
    naming the failing frame's filename if any frame's segmentation raises.
    """
    masks_list = []
    n = len(ordered_frames)
    for i, (filename, path) in enumerate(ordered_frames):
        if progress is not None:
            progress((i / n) if n else 0.0, desc=f"Segmenting frame {i + 1}/{n}: {filename}")
        try:
            img = Image.open(path).convert("RGB")
            _, _, _, masks = run_segmentation(
                img, img, "target", seg_channel, diameter, flow_threshold, cellprob_threshold,
                use_gpu, drop_edge_cells=bool(drop_edge_cells), inside_fraction_min=0.98, edge_margin_pct=1.0,
            )
        except Exception as e:
            raise RuntimeError(f"Segmentation failed on frame {i} ({filename}): {e}") from e
        masks_list.append(masks)
    if progress is not None:
        progress(1.0, desc="Segmentation complete")
    return masks_list
```

Inside `create_timelapse_callbacks`, after the existing `apply_order_btn.click(...)` block, add:

```python
    seg_chan = components['seg_chan']
    diameter = components['diameter']
    flow_th = components['flow_th']
    cellprob_th = components['cellprob_th']
    use_gpu = components['use_gpu']
    seg_drop_edge = components['seg_drop_edge']
    segment_all_btn = components['segment_all_btn']
    raw_labels_state = components['raw_labels_state']
    frame_slider = components['frame_slider']

    def _on_segment_all(ordered_frames, seg_channel, diam, flow_t, cellprob_t, gpu, drop_edge, progress=gr.Progress()):
        if not ordered_frames or len(ordered_frames) < 2:
            raise gr.Error("Upload and order at least 2 frames before segmenting.")
        try:
            masks_list = segment_all_frames(
                ordered_frames, seg_channel, diam, flow_t, cellprob_t, gpu, drop_edge,
                progress=progress,
            )
        except RuntimeError as e:
            raise gr.Error(str(e))
        n = len(masks_list)
        return masks_list, gr.update(minimum=0, maximum=n - 1, value=0)

    segment_all_btn.click(
        fn=_on_segment_all,
        inputs=[frame_order_state, seg_chan, diameter, flow_th, cellprob_th, use_gpu, seg_drop_edge],
        outputs=[raw_labels_state, frame_slider],
    )
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run python test/test_timelapse_callbacks.py`
Expected: all 6 `OK` lines print, followed by "All Segment All callback tests passed", exit code 0.

- [ ] **Step 5: Run the Task 3 smoke test again to confirm no regression**

Run: `uv run python test/test_timelapse_ui_build.py`
Expected: passes as before.

- [ ] **Step 6: Commit**

```bash
git add dualcellquant/ui_callbacks_timelapse.py test/test_timelapse_callbacks.py
git commit -m "feat: wire Segment All callback for Timelapse Tracking page"
```

---

### Task 6: Track, Review, and Export callbacks

**Files:**
- Modify: `dualcellquant/ui_callbacks_timelapse.py`
- Modify: `test/test_timelapse_callbacks.py`

**Interfaces:**
- Consumes: `dualcellquant.tracking.track_sequence(labels_list, *, iou_threshold=0.2) -> (list[np.ndarray], list[pd.DataFrame])`; `dualcellquant.visualization.label_image_by_id(masks) -> PIL.Image.Image` and `annotate_ids(img, masks) -> PIL.Image.Image` (Task 2); `dualcellquant.tracking_ui_utils.save_label_stack_tiff(labels_list) -> str` and `build_mapping_csv(mapping_dfs) -> pd.DataFrame` (Task 2); component dict keys `iou_threshold`, `track_btn`, `tracked_labels_state`, `mapping_dfs_state`, `frame_slider`, `frame_overlay`, `frame_mapping_table`, `tracked_tiff`, `mapping_csv`, plus `raw_labels_state` from Task 5
- Produces:
  - `dualcellquant.ui_callbacks_timelapse.track_all_frames(raw_labels: list[np.ndarray], iou_threshold: float) -> tuple[list[np.ndarray], list[pd.DataFrame]]` — raises `RuntimeError` on shape mismatch
  - `dualcellquant.ui_callbacks_timelapse.render_frame(frame_idx, tracked_labels, mapping_dfs) -> tuple[PIL.Image.Image | None, pd.DataFrame]`
  - `dualcellquant.ui_callbacks_timelapse.export_tracked_tiff(tracked_labels) -> str | None`
  - `dualcellquant.ui_callbacks_timelapse.export_mapping_csv(mapping_dfs) -> str | None`

- [ ] **Step 1: Write the failing tests**

Append to `test/test_timelapse_callbacks.py`:

```python
print("Test 7: track_all_frames wraps track_sequence and preserves matching IDs")
import numpy as np
import pandas as pd

prev_t = np.zeros((10, 10), dtype=np.int32)
prev_t[1:4, 1:4] = 1
curr_t = np.zeros((10, 10), dtype=np.int32)
curr_t[1:4, 1:4] = 5  # same location, different raw id
tracked, mappings = cb.track_all_frames([prev_t, curr_t], 0.2)
assert len(tracked) == 2 and len(mappings) == 2
assert int(tracked[1][2, 2]) == 1, "curr's cell should be relabeled to prev's id 1"
print("  OK")

print("Test 8: track_all_frames raises RuntimeError on frame shape mismatch")
mismatched = np.zeros((5, 5), dtype=np.int32)
try:
    cb.track_all_frames([prev_t, mismatched], 0.2)
    raise AssertionError("expected RuntimeError")
except RuntimeError:
    pass
print("  OK")

print("Test 9: render_frame returns an ID-colored overlay and that frame's mapping table")
overlay, table = cb.render_frame(1, tracked, mappings)
assert overlay is not None
assert list(table.columns) == ["curr_id", "assigned_prev_id", "IoU"]
print("  OK")

print("Test 10: render_frame with empty tracked_labels returns safe defaults")
overlay2, table2 = cb.render_frame(0, [], [])
assert overlay2 is None
assert table2.empty
print("  OK")

print("Test 11: export_tracked_tiff writes a multi-page TIFF matching frame count")
from PIL import Image as PILImage
tiff_path = cb.export_tracked_tiff(tracked)
img3 = PILImage.open(tiff_path)
assert getattr(img3, "n_frames", 1) == 2
img3.close()
print("  OK")

print("Test 12: export_mapping_csv writes a CSV with a frame column")
csv_path = cb.export_mapping_csv(mappings)
df_out = pd.read_csv(csv_path)
assert "frame" in df_out.columns
print("  OK")

print("Test 13: export_tracked_tiff/export_mapping_csv on empty input return None")
assert cb.export_tracked_tiff([]) is None
assert cb.export_mapping_csv([]) is None
print("  OK")

print("\nAll Track/Review/Export callback tests passed")
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run python test/test_timelapse_callbacks.py`
Expected: prior 6 tests pass, then `AttributeError: module 'dualcellquant.ui_callbacks_timelapse' has no attribute 'track_all_frames'`

- [ ] **Step 3: Implement the Track/Review/Export functions and wire the remaining buttons/slider**

Add to the top-level imports in `dualcellquant/ui_callbacks_timelapse.py`:

```python
import tempfile

import pandas as pd

from dualcellquant.tracking import track_sequence
from dualcellquant.visualization import label_image_by_id, annotate_ids
from dualcellquant.tracking_ui_utils import build_mapping_csv, save_label_stack_tiff

_EMPTY_MAPPING = pd.DataFrame(columns=["curr_id", "assigned_prev_id", "IoU"])
```

Add the module-level functions (below `segment_all_frames`):

```python
def track_all_frames(raw_labels, iou_threshold):
    """Thin wrapper around tracking.track_sequence with RuntimeError translation
    of shape-mismatch errors."""
    if not raw_labels:
        return [], []
    try:
        return track_sequence(raw_labels, iou_threshold=float(iou_threshold))
    except ValueError as e:
        raise RuntimeError(f"Tracking failed: {e}") from e


def render_frame(frame_idx, tracked_labels, mapping_dfs):
    """Return (ID-colored overlay with annotated IDs, mapping table) for frame_idx."""
    if not tracked_labels or frame_idx is None or int(frame_idx) >= len(tracked_labels):
        return None, _EMPTY_MAPPING.copy()
    idx = int(frame_idx)
    masks = tracked_labels[idx]
    overlay = label_image_by_id(masks)
    overlay = annotate_ids(overlay, masks)
    table = mapping_dfs[idx] if idx < len(mapping_dfs) else _EMPTY_MAPPING.copy()
    return overlay, table


def export_tracked_tiff(tracked_labels):
    if not tracked_labels:
        return None
    return save_label_stack_tiff(tracked_labels)


def export_mapping_csv(mapping_dfs):
    if not mapping_dfs:
        return None
    df = build_mapping_csv(mapping_dfs)
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix="_tracking_mapping.csv")
    tmp.close()
    df.to_csv(tmp.name, index=False)
    return tmp.name
```

Inside `create_timelapse_callbacks`, after the "Segment All" wiring block, add:

```python
    iou_threshold = components['iou_threshold']
    track_btn = components['track_btn']
    tracked_labels_state = components['tracked_labels_state']
    mapping_dfs_state = components['mapping_dfs_state']
    frame_overlay = components['frame_overlay']
    frame_mapping_table = components['frame_mapping_table']
    tracked_tiff = components['tracked_tiff']
    mapping_csv = components['mapping_csv']

    def _on_track(raw_labels, iou_th):
        if not raw_labels:
            raise gr.Error("Run Segment All first.")
        try:
            tracked, mappings = track_all_frames(raw_labels, iou_th)
        except RuntimeError as e:
            raise gr.Error(str(e))
        overlay, table = render_frame(0, tracked, mappings)
        tiff_path = export_tracked_tiff(tracked)
        csv_path = export_mapping_csv(mappings)
        return tracked, mappings, overlay, table, tiff_path, csv_path

    track_outputs = [tracked_labels_state, mapping_dfs_state, frame_overlay, frame_mapping_table, tracked_tiff, mapping_csv]

    track_btn.click(
        fn=_on_track,
        inputs=[raw_labels_state, iou_threshold],
        outputs=track_outputs,
    )
    iou_threshold.release(
        fn=_on_track,
        inputs=[raw_labels_state, iou_threshold],
        outputs=track_outputs,
    )

    def _on_frame_change(frame_idx, tracked_labels, mapping_dfs):
        return render_frame(frame_idx, tracked_labels, mapping_dfs)

    frame_slider.change(
        fn=_on_frame_change,
        inputs=[frame_slider, tracked_labels_state, mapping_dfs_state],
        outputs=[frame_overlay, frame_mapping_table],
    )
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run python test/test_timelapse_callbacks.py`
Expected: all 13 `OK` lines print, followed by "All Track/Review/Export callback tests passed", exit code 0.

- [ ] **Step 5: Run the Task 3 smoke test again to confirm no regression**

Run: `uv run python test/test_timelapse_ui_build.py`
Expected: passes as before.

- [ ] **Step 6: Commit**

```bash
git add dualcellquant/ui_callbacks_timelapse.py test/test_timelapse_callbacks.py
git commit -m "feat: wire Track, Review, and Export callbacks for Timelapse Tracking page"
```

---

### Task 7: Final integration test and README

**Files:**
- Create: `test/test_timelapse_event_wiring.py`
- Modify: `README.md`

**Interfaces:**
- Consumes: `dualcellquant.ui_timelapse.build_timelapse_ui()` (all prior tasks)
- Produces: nothing new (regression test + docs only)

- [ ] **Step 1: Write the event-wiring regression test**

Mirrors the existing `test/test_ui_event_wiring.py` pattern (verified against a real built app's `get_config_file()` output in this repo: buttons expose their label at `props.value`, JS-only deps have `backend_fn: False`) applied to the new page:

```python
"""
Regression guard mirroring test/test_ui_event_wiring.py, applied to the
Timelapse Tracking page: ensures the compiled Gradio dependency graph has no
backend dep chained after a JS-only dep, and no JS-only dep declaring a
gr.State output (both are Gradio 5/6 frontend quirks that silently no-op).
"""
import sys
sys.path.insert(0, '.')

from dualcellquant.ui_timelapse import build_timelapse_ui

demo = build_timelapse_ui()
cfg = demo.get_config_file()
deps = cfg['dependencies']
comps = {c['id']: c for c in cfg['components']}

print(f"Built timelapse app config: {len(deps)} dependencies, {len(comps)} components")

print("Test 1: no backend_fn=True dep has trigger_after pointing at a backend_fn=False dep")
violations = []
for i, d in enumerate(deps):
    ta = d.get('trigger_after')
    if not d.get('backend_fn') or ta is None:
        continue
    if ta >= len(deps):
        continue
    predecessor = deps[ta]
    if not predecessor.get('backend_fn'):
        violations.append((d.get('id', i), ta))
assert not violations, f"Found dependency chains that never fire: {violations}"
print("  OK")

print("Test 2: no backend_fn=False (JS-only) dep has a gr.State component in its outputs")
violations = []
for i, d in enumerate(deps):
    if d.get('backend_fn'):
        continue
    for oid in d.get('outputs', []):
        comp = comps.get(oid, {})
        if comp.get('type') == 'state':
            violations.append((d.get('id', i), oid))
assert not violations, f"Found JS-only dependencies claiming to update a gr.State output: {violations}"
print("  OK")

print("Test 3: expected buttons are wired (present in the built config)")
labels = {c.get('props', {}).get('value') for c in comps.values() if c.get('type') == 'button'}
for expected in ["Apply Order", "Segment All", "Track"]:
    assert expected in labels, f"missing button: {expected}"
print("  OK")

print("\nAll timelapse UI event wiring regression tests passed")
```

Save as `test/test_timelapse_event_wiring.py`.

- [ ] **Step 2: Run the full timelapse test suite**

Run each of:
```bash
uv run python test/test_tracking.py
uv run python test/test_timelapse_ui_utils.py
uv run python test/test_timelapse_ui_build.py
uv run python test/test_timelapse_callbacks.py
uv run python test/test_timelapse_event_wiring.py
```
Expected: every script prints its final "All ... passed" line and exits 0.

- [ ] **Step 3: Add a README section for the new page**

In `README.md`, after the existing "Installation" section's `uv`/`pip` launch commands (`README.md:26-53`), add a short subsection:

```markdown
### Timelapse Tracking (new)

A separate standalone page for tracking cell IDs across a timelapse sequence: upload multiple single-channel frames, segment all of them with Cellpose-SAM, then match cell IDs across frames using IoU-threshold + Hungarian assignment.

```pwsh
uv run python timelapseApp.py
```

Workflow: upload frames → confirm/edit frame order → Segment All → set IoU threshold and Track → review per-frame in the frame slider → download the tracked label stack (TIFF) and ID mapping (CSV).
```

- [ ] **Step 4: Commit**

```bash
git add test/test_timelapse_event_wiring.py README.md
git commit -m "test: add Timelapse Tracking event-wiring regression test; docs: document the new page"
```

---

## Self-Review Notes

- **Spec coverage:** Upload+natural-sort+editable-order (Task 4), shared segmentation params + Segment All with progress (Task 5), IoU slider + Track re-runnable without re-segmenting (Task 6), frame-slider review with ID-stable coloring + mapping table (Task 6), TIFF stack + mapping CSV export (Task 6), error handling for <2 frames / shape mismatch / per-frame segmentation failure (Tasks 5–6), test backfill for previously-untested `tracking.py` (Task 1) and all new helpers (Tasks 2, 4–7) — every design-doc section maps to a task.
- **Placeholder scan:** no TBD/TODO; every step has runnable code and exact commands.
- **Type consistency:** `ordered_frames`/`current_order` is `list[tuple[str, str]]` (`(filename, filepath)`) everywhere it's threaded between Tasks 4–6; `mapping_dfs` is `list[pd.DataFrame]` with columns `["curr_id", "assigned_prev_id", "IoU"]` everywhere; `render_frame`/`export_*` signatures in Task 6 match exactly what `_on_track`/`_on_frame_change` call.
