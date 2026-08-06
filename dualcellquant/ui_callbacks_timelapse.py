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
