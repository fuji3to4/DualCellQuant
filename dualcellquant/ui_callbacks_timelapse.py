"""
Callback functions for the Timelapse Tracking page.
"""

import os
import tempfile

import gradio as gr
import pandas as pd
from PIL import Image

from dualcellquant.tracking_ui_utils import natural_sort_key, build_mapping_csv, save_label_stack_tiff
from dualcellquant.core import run_segmentation
from dualcellquant.tracking import track_sequence
from dualcellquant.visualization import label_image_by_id, annotate_ids

_EMPTY_MAPPING = pd.DataFrame(columns=["curr_id", "assigned_prev_id", "IoU"])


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
