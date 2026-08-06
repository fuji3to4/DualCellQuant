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
        frame_slider = gr.Slider(label="Frame", minimum=0, maximum=1, step=1, value=0)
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
