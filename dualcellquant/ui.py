"""
Gradio UI for DualCellQuant.

Two tabs:
1. 📋 Step-by-Step: Individual control over steps 1-4
2. ⚡ Radial Profile: One-click pipeline for steps 1→2→3→5→6

Settings are shared via localStorage.
"""

import gradio as gr
import tempfile
import pandas as pd
import numpy as np

from dualcellquant import *
from dualcellquant.ui_callbacks_stepbystep import create_stepbystep_callbacks
from dualcellquant.ui_callbacks_radialprofile import create_radialprofile_callbacks
from dualcellquant.ui_callbacks_roi import create_roi_callbacks
from dualcellquant.histograms import build_histogram_panel
from dualcellquant.profile_plots import build_profile_panel
from dualcellquant.mode import MODE_CHOICES, DEFAULT_MODE, is_single, reference_bg_visible
import dualcellquant as dcq
import hashlib
from dualcellquant.core import to_8bit_rgb, conversion_notice


def _image_signature(img) -> str:
    """Content signature used to recognise our own write-back of a converted image."""
    a = np.asarray(img)
    return hashlib.sha1(a.tobytes() + str(a.shape).encode()).hexdigest()


def _to_8bit_input(img, last_sig):
    """Write an input back as 8-bit RGB and show/hide its conversion notice.

    Returns (image update, notice update, signature of the converted image).
    The write-back of the converted image re-fires .change; recognising it by
    signature keeps the notice instead of clearing it.
    """
    if img is None:
        return gr.update(), gr.update(value="", visible=False), None
    converted = to_8bit_rgb(img)
    if converted is not None:
        note = conversion_notice(img)
        if note:
            return converted, gr.update(value=note, visible=True), _image_signature(converted)
        return converted, gr.update(value="", visible=False), None
    if last_sig is not None and _image_signature(img) == last_sig:
        return gr.update(), gr.update(), last_sig
    return gr.update(), gr.update(value="", visible=False), None

# localStorage key for settings persistence
SETTINGS_KEY = "dcq_settings_v1"

def build_ui():
    with gr.Blocks(
        title="DualCellQuant",
        head="""
                <meta charset="utf-8">
                <meta name="viewport" content="width=device-width, initial-scale=1.0">
                <meta name="description" content="DualCellQuant: objective and reproducible quantification of dual-channel fluorescence with Cellpose-SAM segmentation and radial profile analysis.">
                <meta name="keywords" content="DualCellQuant, fluorescence quantification, Cellpose-SAM, radial profile, microscopy">
                <meta name="author" content="DualCellQuant">
                <meta name="robots" content="index,follow,max-image-preview:large">
                <link rel="canonical" href="https://dna00.bio.kyutech.ac.jp/dualcellquant/">

                <meta property="og:type" content="website">
                <meta property="og:site_name" content="DualCellQuant">
                <meta property="og:title" content="DualCellQuant">
                <meta property="og:description" content="Dual-channel fluorescence quantification with Cellpose-SAM and radial profile analysis.">
                <meta property="og:url" content="https://dna00.bio.kyutech.ac.jp/dualcellquant/">

                <meta name="twitter:card" content="summary">
                <meta name="twitter:title" content="DualCellQuant">
                <meta name="twitter:description" content="Dual-channel fluorescence quantification with Cellpose-SAM and radial profile analysis.">

                <script type="application/ld+json">
                {
                    "@context": "https://schema.org",
                    "@type": "SoftwareApplication",
                    "name": "DualCellQuant",
                    "applicationCategory": "ScientificApplication",
                    "url": "https://dna00.bio.kyutech.ac.jp/dualcellquant/",
                    "codeRepository": "https://github.com/fuji3to4/DualCellQuant",
                    "description": "Dual-channel fluorescence quantification with Cellpose-SAM segmentation and radial profile analysis."
                }
                </script>

        <!-- Google tag (gtag.js) -->
        <script async src="https://www.googletagmanager.com/gtag/js?id=G-6BEL97H6FZ"></script>
        <script>
          window.dataLayer = window.dataLayer || [];
          function gtag(){dataLayer.push(arguments);}
          gtag('js', new Date());
          gtag('config', 'G-6BEL97H6FZ');
        </script>
        """
    ) as demo:
        gr.HTML(
            '''
            <style>
                .dcq-link-btn {
                    display:inline-flex;align-items:center;gap:5px;
                    padding:3px 10px;border-radius:999px;
                    border:1px solid var(--border-color-primary, #d0d7de);
                    background:var(--background-fill-secondary, #f6f8fa);
                    color:var(--body-text-color, #1f2328) !important;
                    font-size:0.85rem;font-weight:600;line-height:1;
                    text-decoration:none !important;
                    transition:background .15s, border-color .15s, transform .15s;
                }
                .dcq-link-btn:hover {
                    border-color:var(--color-accent, #f97316);
                    transform:translateY(-1px);
                }
                .dcq-link-btn img, .dcq-link-btn svg { width:16px;height:16px;flex:none; }
                .dark .dcq-link-btn img { filter:invert(1); }
            </style>
            <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap;">
                <h1 style="margin:0;font-size:2em;line-height:1.2;">🔬 <strong>DualCellQuant</strong></h1>
                <a class="dcq-link-btn" href="https://github.com/fuji3to4/DualCellQuant" target="_blank" rel="noopener noreferrer" aria-label="GitHub repository">
                    <img src="https://cdn.jsdelivr.net/npm/simple-icons@v11/icons/github.svg" alt="" aria-hidden="true">
                    GitHub
                </a>
                <a class="dcq-link-btn" href="https://doi.org/10.1007/s44211-026-00908-y" target="_blank" rel="noopener noreferrer" aria-label="Paper (DOI)">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                        <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
                        <path d="M14 2v6h6"/>
                        <path d="M8 13h8M8 17h8M8 9h2"/>
                    </svg>
                    Paper (DOI)
                </a>
            </div>

            <div style="margin:6px 0 10px 0;line-height:1.6;">
                <p style="margin:0 0 10px 0;"><em>Segment, filter, and compare cells across two fluorescence channels</em></p>
                <ol style="margin:0 0 10px 20px;padding:0;">
                    <li>Run Cellpose-SAM to obtain segmentation masks.</li>
                    <li>Apply Target/Reference masks.</li>
                    <li>Integrate (Preprocess applied only here) and view results.</li>
                    <li>Build Radial mask &amp; Quantify</li>
                </ol>
                <p style="margin:0;"><strong>📋 Step-by-Step</strong>: Detailed control (Steps 1→2→3→4)</p>
                <p style="margin:0;"><strong>⚡ Radial Profile</strong>: One-click pipeline (Steps 1→2→3) with advanced radial profile and peak difference analysis.</p>
            </div>
            '''
        )
        
        # Shared state variables
        masks_state = gr.State()
        radial_mask_state = gr.State()
        radial_label_state = gr.State()
        tgt_mask_state = gr.State()
        ref_mask_state = gr.State()
        quant_df_state = gr.State()
        radial_quant_df_state = gr.State()
        prof_cache_df_state = gr.State()
        prof_cache_csv_state = gr.State()
        prof_cache_plot_state = gr.State()
        prof_cache_params_state = gr.State()
        peak_diff_state = gr.State()

        mode = gr.Radio(MODE_CHOICES, value=DEFAULT_MODE, label="Mode", elem_id="mode_radio")
        
        with gr.Tabs() as tabs:
            # ==================== Tab 1: Step-by-Step (Steps 1-4) ====================
            with gr.TabItem("📋 Step-by-Step", id=0) as tab_stepbystep:
                masks_state = gr.State()
                radial_mask_state = gr.State()
                radial_label_state = gr.State()
                tgt_mask_state = gr.State()
                ref_mask_state = gr.State()
                tgt_sat_state = gr.State()  # step-2 saturated-pixel mask (target), excluded from means
                ref_sat_state = gr.State()  # step-2 saturated-pixel mask (reference)
                quant_df_state = gr.State()  # Store Step 3 quantification DataFrame (for peak analysis)
                radial_quant_df_state = gr.State()  # Store radial quantification DataFrame
                with gr.Row():
                    with gr.Column():
                        with gr.Row():
                            with gr.Column(scale=1):
                                with gr.Accordion("Settings", open=False):
                                    reset_settings = gr.Button("Reset All Parameters",scale=1)
                                    label_scale = gr.Slider(0.0, 5.0, value=float(LABEL_SCALE), step=0.1, label="Label size scale (0=hidden)")
                                    # hidden state used to pass JS-initialized value into Python on load
                                    label_scale_init_state = gr.State()
                            with gr.Column(scale=1):
                                gr.Markdown("")
                                
                        gr.Markdown("## Input Images")
                        with gr.Row():
                            with gr.Column():
                                tgt = gr.Image(type="pil", label="Target image", image_mode=None, format="png", width=600)
                                tgt_8bit_note = gr.Markdown(visible=False, elem_id="tgt_8bit_note")
                                tgt_8bit_sig = gr.State(None)
                            with gr.Column():
                                ref = gr.Image(type="pil", label="Reference image", image_mode=None, format="png", width=600)
                                ref_8bit_note = gr.Markdown(visible=False, elem_id="ref_8bit_note")
                                ref_8bit_sig = gr.State(None)
                        

                        with gr.Row():
                            with gr.Column(scale=1):
                                examples_dual = gr.Examples(
                                    examples=[
                                        [
                                            "https://github.com/fuji3to4/DualCellQuant/raw/main/examples/data/0.5_C001Z002.png",
                                            "https://github.com/fuji3to4/DualCellQuant/raw/main/examples/data/0.5_C002Z002.png"
                                        ],
                                    ],
                                    inputs=[tgt, ref],
                                    label="💡 Try sample images",
                                )
                                # Single mode: Target sample only (shown instead of the pair above)
                                examples_single = gr.Examples(
                                    examples=[["https://github.com/fuji3to4/DualCellQuant/raw/main/examples/data/0.5_C001Z002.png"]],
                                    inputs=[tgt],
                                    label="💡 Try sample image",
                                    elem_id="examples_single",
                                    visible=False,
                                )
                            with gr.Column(scale=1):
                                gr.Markdown("")
                        

                        gr.Markdown("## 1. Run Cellpose-SAM Segmentation")
                        with gr.Accordion("Segmentation params", open=True):
                            seg_source = gr.Radio(["target","reference"], value="target", label="Segment on")
                            seg_chan = gr.Radio(["gray","R","G","B"], value="gray", label="Segmentation channel")
                            diameter = gr.Slider(0, 1000, value=0, step=1, label="Diameter (px, 0=no rescale)")
                            flow_th = gr.Slider(0.0, 1.5, value=0.4, step=0.05, label="Flow threshold")
                            cellprob_th = gr.Slider(-6.0, 6.0, value=0.0, step=0.1, label="Cellprob threshold")
                            use_gpu = gr.Checkbox(value=True, label="Use GPU if available")
                            seg_drop_edge = gr.Checkbox(value=True, label="Exclude edge-touching labels")           
                                
                        run_seg_btn = gr.Button("1. Run Cellpose")
                        
                        with gr.Row():
                            with gr.Column():
                                seg_overlay = gr.Image(type="pil", label="Segmentation overlay")
                                seg_mean_md = gr.Markdown("", elem_id="seg_mean_md")
                            mask_img = gr.Image(type="pil", label="Segmentation label image", width=600)
                        seg_tiff_file = gr.File(label="Download masks (label TIFF)")
                        with gr.Accordion("Maintain IDs across frames", open=False):
                            prev_label_tiff = gr.File(label="Previous labels (label TIFF)")
                            iou_match_th = gr.Slider(0.0, 1.0, value=0.2, step=0.05, label="IoU threshold for ID match")
                            relabel_btn = gr.Button("Relabel current masks to previous IDs")
                        # Radial mask controls are moved to the bottom (after Integrate)
                        gr.Markdown("## 2. Apply Masks")
                        with gr.Accordion("Apply mask", open=True):
                            with gr.Row():
                                with gr.Column():
                                    gr.Markdown("**Target mask settings**")
                                    tgt_chan = gr.Radio(["gray","R","G","B"], value="gray", label="Target channel")
                                    tgt_mask_mode = gr.Dropdown(["none","global_percentile","global_otsu","per_cell_percentile","per_cell_otsu"], value="none", label="Masking mode")
                                    tgt_pct = gr.Slider(0.0, 100.0, value=75.0, step=1.0, label="Percentile (Top p%)", visible=False)
                                    tgt_min_obj = gr.Slider(0, 2000, value=50, step=10, label="Remove small objects (px)")
                                    gr.Markdown("**Outlier exclusion**")
                                    tgt_sat_limit = gr.Slider(0, 255, value=254, step=1, label="Saturation limit (abs, 8-bit scale)", info="≥ this: excluded from both in-mask and outside means")
                                with gr.Column() as ref_mask_col:
                                    gr.Markdown("**Reference mask settings**")
                                    ref_chan = gr.Radio(["gray","R","G","B"], value="gray", label="Reference channel")
                                    ref_mask_mode = gr.Dropdown(["none","global_percentile","global_otsu","per_cell_percentile","per_cell_otsu"], value="none", label="Masking mode")
                                    ref_pct = gr.Slider(0.0, 100.0, value=75.0, step=1.0, label="Percentile (Top p%)", visible=False)
                                    ref_min_obj = gr.Slider(0, 2000, value=50, step=10, label="Remove small objects (px)")
                                    gr.Markdown("**Outlier exclusion**")
                                    ref_sat_limit = gr.Slider(0, 255, value=254, step=1, label="Saturation limit (abs, 8-bit scale)", info="≥ this: excluded from both in-mask and outside means")
                        
                        run_tgt_btn = gr.Button("2. Apply Target & Reference masks")
                        
                        with gr.Row():
                            with gr.Column():
                                tgt_overlay = gr.Image(type="pil", label="Target mask overlay")
                                tgt_mask_mean_md = gr.Markdown("", elem_id="tgt_mask_mean_md")
                                tgt_tiff = gr.File(label="Download target mask (TIFF)")

                            with gr.Column() as ref_mask_out_col:
                                ref_overlay = gr.Image(type="pil", label="Reference mask overlay")
                                ref_mask_mean_md = gr.Markdown("", elem_id="ref_mask_mean_md")
                                ref_tiff = gr.File(label="Download reference mask (TIFF)")
                        gr.Markdown("## 3. Integrate & Quantify")
                        with gr.Accordion("Integrate & Quantify", open=True):
                            with gr.Column():
                                pp_bg_enable = gr.Checkbox(value=False, label="Background correction")
                                pp_bg_mode = gr.Dropdown(["rolling","dark_subtract","manual"], value="dark_subtract", label="BG method")
                                pp_bg_radius = gr.Slider(1, 300, value=50, step=1, label="Rolling ball radius (px)", visible=False)
                                pp_dark_pct = gr.Slider(0.0, 50.0, value=5.0, step=0.5, label="Dark percentile (%)")
                                pp_dark_region = gr.Radio(DARK_REGION_CHOICES, value="Whole image", label="Dark BG region", elem_id="pp_dark_region")
                                
                                with gr.Row():
                                    bak_tar = gr.Number(value=1.0, label="Target background", scale=1)
                                    bak_ref = gr.Number(value=1.0, label="Reference background", scale=1)
                            with gr.Column():
                                pp_norm_enable = gr.Checkbox(value=False, label="Normalization")
                                pp_norm_method = gr.Dropdown([
                                    "z-score",
                                    "robust z-score",
                                    "min-max",
                                    "percentile [1,99]",
                                ], value="min-max", label="Normalization method")
                            with gr.Column():
                                ratio_eps = gr.Number(value=1e-6, label="Ratio epsilon ε (use (T+ε)/(R+ε))", scale=1)
                            with gr.Column():
                                with gr.Row():
                                    px_w = gr.Number(value=1.0, label="Pixel width (µm)", scale=1)
                                    px_h = gr.Number(value=1.0, label="Pixel height (µm)", scale=1)
                        
                        integrate_btn = gr.Button("3. Integrate & Quantify")
                        
                        with gr.Row():
                            with gr.Column():
                                integrate_tar_overlay = gr.Image(type="pil", label="Integrate Target overlay (AND mask)")
                                int_tgt_mean_md = gr.Markdown("", elem_id="int_tgt_mean_md")
                            with gr.Column() as int_ref_col:
                                integrate_ref_overlay = gr.Image(type="pil", label="Integrate Reference overlay (AND mask)")
                                int_ref_mean_md = gr.Markdown("", elem_id="int_ref_mean_md")

                        mask_tiff = gr.File(label="Download AND mask (TIFF)")
                        table = gr.Dataframe(label="Per-cell quantification", interactive=False, pinned_columns=1)
                        build_histogram_panel(table, "hist_int")
                        csv_file = gr.File(label="Download CSV")
                        with gr.Row():
                            tgt_on_and_img = gr.Image(type="pil", label="Target on AND mask", width=600)
                            ref_on_and_img = gr.Image(type="pil", label="Reference on AND mask", width=600)
                            ratio_img = gr.Image(type="pil", label="Ratio (Target/Reference) on AND mask", width=600)
                            
                        gr.Markdown("## 4. Build Radial Mask & Quantify")
                        # Radial mask section moved here (after integration)
                        with gr.Accordion("Radial mask (optional, after integration)", open=True):
                            rad_in = gr.Slider(0.0, 150.0, value=0.0, step=1.0, label="Radial inner % (0=中心)")
                            rad_out = gr.Slider(0.0, 150.0, value=100.0, step=1.0, label="Radial outer % (100=境界)")
                            rad_min_obj = gr.Slider(0, 2000, value=50, step=10, label="Remove small objects (px)")

                        run_rad_btn = gr.Button("4. Build Radial mask & Quantify")
                        # rad_overlay = gr.Image(type="pil", label="Radial mask overlay", width=600)
                        rad_overlay=gr.State()
                        
                        with gr.Row():
                            with gr.Column():
                                radial_tar_overlay = gr.Image(type="pil", label="Integrate Target overlay (Radial AND mask)")
                                rad_tgt_mean_md = gr.Markdown("", elem_id="rad_tgt_mean_md")
                            with gr.Column() as rad_ref_col:
                                radial_ref_overlay = gr.Image(type="pil", label="Integrate Reference overlay (Radial AND mask)")
                                rad_ref_mean_md = gr.Markdown("", elem_id="rad_ref_mean_md")
                        rad_tiff = gr.File(label="Download radial mask (TIFF)")
                        # rad_lbl_tiff = gr.File(label="Download radial labels (label TIFF)")
                        rad_lbl_tiff=gr.State()
                        radial_table = gr.Dataframe(label="Radial per-cell quantification", interactive=False, pinned_columns=1)
                        build_histogram_panel(radial_table, "hist_rad")
                        radial_csv = gr.File(label="Download radial CSV")

                        with gr.Row():
                            radial_tgt_on_and_img = gr.Image(type="pil", label="Target on Radial AND mask", width=600)
                            radial_ref_on_and_img = gr.Image(type="pil", label="Reference on Radial AND mask", width=600)
                            radial_ratio_img = gr.Image(type="pil", label="Ratio (Target/Reference) on Radial AND mask", width=600)
                          
                        gr.Markdown("## (Adv. ROI Rectangle Quantify)")
                        with gr.Accordion("Adv. ROI Rectangle Quantify", open=False):
                            roi_help_md = gr.Markdown(
                                "Click twice on either image below (Target or Reference) to set opposite corners of the rectangle. "
                                "The same rectangle applies to both. "
                                "Cells overlapping the rectangle are quantified using the radial band settings from Step 4, "
                                "intersected with the rectangle."
                            )
                            with gr.Row():
                                roi_tgt_select_img = gr.Image(type="pil", label="Target (click to set ROI)", width=600)
                                roi_ref_select_img = gr.Image(type="pil", label="Reference (click to set ROI)", width=600)
                            with gr.Row():
                                roi_x0 = gr.Number(value=0, label="X0", precision=0)
                                roi_y0 = gr.Number(value=0, label="Y0", precision=0)
                                roi_x1 = gr.Number(value=0, label="X1", precision=0)
                                roi_y1 = gr.Number(value=0, label="Y1", precision=0)
                            with gr.Row():
                                roi_clear_btn = gr.Button("Clear ROI")
                                roi_load_btn = gr.Button("Load Saved ROI")
                            roi_pending_corner_state = gr.State()
                            roi_save_flag = gr.Number(value=0, visible=False, precision=0)
                            roi_selected_labels_text = gr.Markdown("Selected cells: (none)")

                            run_roi_btn = gr.Button("Build ROI Radial Mask & Quantify")
                            with gr.Row():
                                roi_tar_overlay = gr.Image(type="pil", label="Target overlay (ROI ∩ Radial AND mask)", width=600)
                                roi_ref_overlay = gr.Image(type="pil", label="Reference overlay (ROI ∩ Radial AND mask)", width=600)
                            roi_tiff = gr.File(label="Download ROI mask (TIFF)")
                            roi_table = gr.Dataframe(label="ROI per-cell quantification", interactive=False, pinned_columns=1, elem_id="roi_table")
                            build_histogram_panel(roi_table, "hist_roi")
                            roi_csv = gr.File(label="Download ROI CSV")
                            with gr.Row():
                                roi_tgt_on_and_img = gr.Image(type="pil", label="Target on ROI mask", width=600)
                                roi_ref_on_and_img = gr.Image(type="pil", label="Reference on ROI mask", width=600)
                                roi_ratio_img = gr.Image(type="pil", label="Ratio on ROI mask", width=600)
                            roi_quant_df_state = gr.State()

                        roi_components = {
                            'tgt': tgt, 'ref': ref, 'mode': mode, 'masks_state': masks_state,
                            'tgt_mask_state': tgt_mask_state, 'ref_mask_state': ref_mask_state,
                            'tgt_sat_state': tgt_sat_state, 'ref_sat_state': ref_sat_state,
                            'roi_x0': roi_x0, 'roi_y0': roi_y0, 'roi_x1': roi_x1, 'roi_y1': roi_y1,
                            'roi_tgt_select_img': roi_tgt_select_img, 'roi_ref_select_img': roi_ref_select_img,
                            'roi_pending_corner_state': roi_pending_corner_state,
                            'roi_save_flag': roi_save_flag,
                            'roi_selected_labels_text': roi_selected_labels_text,
                            'roi_clear_btn': roi_clear_btn, 'roi_load_btn': roi_load_btn,
                            'settings_key': SETTINGS_KEY,
                            'run_roi_btn': run_roi_btn,
                            'roi_tar_overlay': roi_tar_overlay, 'roi_ref_overlay': roi_ref_overlay,
                            'roi_tiff': roi_tiff, 'roi_table': roi_table, 'roi_csv': roi_csv,
                            'roi_tgt_on_and_img': roi_tgt_on_and_img, 'roi_ref_on_and_img': roi_ref_on_and_img,
                            'roi_ratio_img': roi_ratio_img, 'roi_quant_df_state': roi_quant_df_state,
                            'rad_in': rad_in, 'rad_out': rad_out, 'rad_min_obj': rad_min_obj,
                            'tgt_chan': tgt_chan, 'ref_chan': ref_chan, 'px_w': px_w, 'px_h': px_h,
                            'pp_bg_enable': pp_bg_enable, 'pp_bg_mode': pp_bg_mode, 'pp_bg_radius': pp_bg_radius,
                            'pp_dark_pct': pp_dark_pct, 'pp_dark_region': pp_dark_region, 'pp_norm_enable': pp_norm_enable, 'pp_norm_method': pp_norm_method,
                            'bak_tar': bak_tar, 'bak_ref': bak_ref, 'ratio_eps': ratio_eps,
                        }
                        create_roi_callbacks(roi_components)

                        gr.Markdown("## (Adv. Radial Intensity Profile)")
                        with gr.Accordion("Adv. Radial Intensity Profile", open=False):

                            # Radial profile (banded) section
                            with gr.Accordion("5. Radial intensity profile", open=True):
                                prof_start = gr.Number(value=0.0, label="Start %", scale=1)
                                prof_end = gr.Number(value=150.0, label="End %", scale=1)
                                prof_window_size = gr.Number(value=10.0, label="Window size (%)", scale=1)
                                prof_window_step = gr.Number(value=5.0, label="Window moving step (%)", scale=1)
                                # Deprecated (moving average). Hidden to reduce clutter; SG is used for plotting/detection.
                                prof_smoothing = gr.Number(value=1, label="[deprecated] Plot smoothing (moving avg bins)", scale=1, visible=False)

                                
                            # Cache states for radial profile results (computed by 6.)
                            prof_cache_df_state = gr.State()
                            prof_cache_csv_state = gr.State()
                            prof_cache_plot_state = gr.State()
                            prof_cache_params_state = gr.State()
                            peak_diff_state = gr.State()  # Store peak difference DataFrame for plot overlay
                            
                            run_prof_btn = gr.Button("5. Compute Radial profile")
                            
                            with gr.Tabs():
                                with gr.TabItem("RAW"):
                                    profile_table_raw = gr.Dataframe(label="Radial profile (RAW)", interactive=False, pinned_columns=1)
                                    profile_csv = gr.File(label="Download RAW profile CSV")
                                with gr.TabItem("SG (smoothed)"):
                                    profile_table_sg = gr.Dataframe(label="Radial profile (SG-applied)", interactive=False, pinned_columns=1)
                                    profile_csv_sg = gr.File(label="Download SG profile CSV")
                            # SG controls (applied on update)
                            with gr.Row():
                                sg_window = gr.Number(value=5, label="SG window (odd)", precision=0)
                                sg_poly = gr.Number(value=2, label="SG poly", precision=0)
                            # prof_label = "All"
                            prof_show_err = gr.Checkbox(value=True, label="Show error bars (SEM)")
                            profile_show_ratio = gr.Checkbox(value=True, label="Show T/R ratio curve")
                            run_prof_single_btn = gr.Button("Changed label, update profile",)
                            
                            build_profile_panel(profile_table_raw, profile_table_sg, profile_show_ratio, "prof")
                            with gr.Accordion("Figure (PNG, with error bars & peaks)", open=False):
                                profile_plot = gr.Image(type="pil", label="Radial profile (3-col grid)", width=900, elem_id="profile_plot")
                            
                            with gr.Column(elem_id="peak_section") as peak_section:
                                gr.Markdown("## 6. Radial Peak Difference Analysis")
                                # Peak difference section
                                with gr.Accordion("6. Peak difference analysis", open=True):
                                    peak_min_pct = gr.Number(value=60.0, label="Min center_pct (%)", scale=1)
                                    peak_max_pct = gr.Number(value=120.0, label="Max center_pct (%)", scale=1)
                                    peak_algo = gr.Dropdown([
                                        "first_local_top",
                                        "global_max",
                                    ], value="global_max", label="Peak algorithm")
                                    peak_slope_eps_rel = gr.Number(value=0.001, label="Slope eps (relative)")
                            
                                run_peak_diff_btn = gr.Button("6. Compute Peak Differences")
                            
                                peak_diff_table = gr.Dataframe(label="Peak difference per label", interactive=False, pinned_columns=1)
                                peak_diff_csv = gr.File(label="Download peak difference CSV")

                # ==================== Wire up Step-by-Step callbacks ====================
                stepbystep_components = {
                    'tgt': tgt, 'ref': ref, 'mode': mode,
                    'seg_source': seg_source, 'seg_chan': seg_chan, 'diameter': diameter,
                    'flow_th': flow_th, 'cellprob_th': cellprob_th, 'use_gpu': use_gpu, 'seg_drop_edge': seg_drop_edge,
                    'run_seg_btn': run_seg_btn, 'seg_overlay': seg_overlay, 'seg_tiff_file': seg_tiff_file,
                    'seg_mean_md': seg_mean_md, 'tgt_mask_mean_md': tgt_mask_mean_md, 'ref_mask_mean_md': ref_mask_mean_md,
                    'int_tgt_mean_md': int_tgt_mean_md, 'int_ref_mean_md': int_ref_mean_md,
                    'rad_tgt_mean_md': rad_tgt_mean_md, 'rad_ref_mean_md': rad_ref_mean_md,
                    'mask_img': mask_img, 'masks_state': masks_state,
                    'prev_label_tiff': prev_label_tiff, 'iou_match_th': iou_match_th, 'relabel_btn': relabel_btn,
                    'prof_cache_df_state': prof_cache_df_state, 'prof_cache_csv_state': prof_cache_csv_state,
                    'prof_cache_plot_state': prof_cache_plot_state, 'prof_cache_params_state': prof_cache_params_state,
                    'tgt_chan': tgt_chan, 'tgt_mask_mode': tgt_mask_mode, 'tgt_pct': tgt_pct,
                    'tgt_sat_limit': tgt_sat_limit, 'tgt_min_obj': tgt_min_obj,
                    'ref_chan': ref_chan, 'ref_mask_mode': ref_mask_mode, 'ref_pct': ref_pct,
                    'ref_sat_limit': ref_sat_limit, 'ref_min_obj': ref_min_obj,
                    'run_tgt_btn': run_tgt_btn, 'tgt_overlay': tgt_overlay, 'tgt_tiff': tgt_tiff,
                    'tgt_mask_state': tgt_mask_state, 'ref_overlay': ref_overlay, 'ref_tiff': ref_tiff,
                    'ref_mask_state': ref_mask_state,
                    'tgt_sat_state': tgt_sat_state, 'ref_sat_state': ref_sat_state,
                    'pp_bg_enable': pp_bg_enable, 'pp_bg_mode': pp_bg_mode, 'pp_bg_radius': pp_bg_radius,
                    'pp_dark_pct': pp_dark_pct, 'pp_dark_region': pp_dark_region, 'pp_norm_enable': pp_norm_enable, 'pp_norm_method': pp_norm_method,
                    'bak_tar': bak_tar, 'bak_ref': bak_ref, 'ratio_eps': ratio_eps,
                    'px_w': px_w, 'px_h': px_h,
                    'integrate_btn': integrate_btn, 'integrate_tar_overlay': integrate_tar_overlay,
                    'integrate_ref_overlay': integrate_ref_overlay, 'mask_tiff': mask_tiff,
                    'table': table, 'csv_file': csv_file, 'tgt_on_and_img': tgt_on_and_img,
                    'ref_on_and_img': ref_on_and_img, 'ratio_img': ratio_img, 'quant_df_state': quant_df_state,
                    'rad_in': rad_in, 'rad_out': rad_out, 'rad_min_obj': rad_min_obj,
                    'run_rad_btn': run_rad_btn, 'rad_overlay': rad_overlay,
                    'radial_mask_state': radial_mask_state, 'radial_label_state': radial_label_state,
                    'rad_tiff': rad_tiff, 'rad_lbl_tiff': rad_lbl_tiff,
                    'radial_table': radial_table, 'radial_csv': radial_csv,
                    'radial_tar_overlay': radial_tar_overlay, 'radial_ref_overlay': radial_ref_overlay,
                    'radial_tgt_on_and_img': radial_tgt_on_and_img, 'radial_ref_on_and_img': radial_ref_on_and_img,
                    'radial_ratio_img': radial_ratio_img, 'radial_quant_df_state': radial_quant_df_state,
                    'prof_start': prof_start, 'prof_end': prof_end, 'prof_window_size': prof_window_size,
                    'prof_window_step': prof_window_step, 'prof_smoothing': prof_smoothing, 'prof_show_err': prof_show_err,
                    'profile_show_ratio': profile_show_ratio,
                    'run_prof_btn': run_prof_btn, 'profile_table_raw': profile_table_raw, 'profile_csv': profile_csv, 'profile_table_sg': profile_table_sg, 'profile_csv_sg': profile_csv_sg,
                    'run_prof_single_btn': run_prof_single_btn, 'profile_plot': profile_plot,
                    'peak_min_pct': peak_min_pct, 'peak_max_pct': peak_max_pct,
                    'peak_algo': peak_algo,
                    'sg_window': sg_window, 'sg_poly': sg_poly,
                    'peak_slope_eps_rel': peak_slope_eps_rel,
                    'run_peak_diff_btn': run_peak_diff_btn, 'peak_diff_table': peak_diff_table,
                    'peak_diff_csv': peak_diff_csv, 'peak_diff_state': peak_diff_state,
                    'label_scale': label_scale,
                }
                create_stepbystep_callbacks(stepbystep_components)
                # The Radial Profile tab reuses these names; keep the Step-by-Step ones.
                integrate_tar_overlay_s = integrate_tar_overlay

                # ---------------- Persist settings (Step-by-Step tab) ----------------
                demo.load(
                    fn=None,
                    inputs=[],
                    outputs=[
                        seg_source, seg_chan, diameter, flow_th, cellprob_th, use_gpu, seg_drop_edge,
                        pp_bg_enable, pp_bg_mode, pp_bg_radius, pp_dark_pct, pp_norm_enable, pp_norm_method,
                        rad_in, rad_out, rad_min_obj,
                        # Target mask: channel, mode, pct, sat_limit, min_obj (standardized order)
                        tgt_chan, tgt_mask_mode, tgt_pct, tgt_sat_limit, tgt_min_obj,
                        # Reference mask: channel, mode, pct, sat_limit, min_obj
                        ref_chan, ref_mask_mode, ref_pct, ref_sat_limit, ref_min_obj,
                        px_w, px_h,
                        prof_start, prof_end, prof_window_size, prof_window_step, prof_smoothing, prof_show_err, profile_show_ratio,
                        peak_min_pct, peak_max_pct, peak_algo, sg_window, sg_poly, peak_slope_eps_rel,
                        ratio_eps,
                        label_scale,
                        pp_dark_region,
                        mode,
                    ],
                    js=f"""
                    () => {{
                        const d = {{
                            seg_source: 'target', seg_chan: 'gray', diameter: 0, flow_th: 0.4, cellprob_th: 0.0, use_gpu: true, seg_drop_edge: true,
                            pp_bg_enable: false, pp_bg_mode: 'dark_subtract', pp_bg_radius: 50, pp_dark_pct: 5.0, pp_norm_enable: false, pp_norm_method: 'min-max',
                            rad_in: 0.0, rad_out: 100.0, rad_min_obj: 50,
                            tgt_chan: 'gray', tgt_mask_mode: 'none', tgt_sat_limit: 254, tgt_pct: 75.0, tgt_min_obj: 50,
                            ref_chan: 'gray', ref_mask_mode: 'none', ref_sat_limit: 254, ref_pct: 75.0, ref_min_obj: 50,
                            px_w: 1.0, px_h: 1.0,
                            prof_start: 0.0, prof_end: 150.0, prof_window_size: 10.0, prof_window_step: 5.0, prof_smoothing: 1, prof_show_err: true, profile_show_ratio: true,
                            peak_min_pct: 60.0, peak_max_pct: 120.0, peak_algo: 'global_max', sg_window: 5, sg_poly: 2, peak_slope_eps_rel: 0.001,
                            ratio_eps: 1e-6,
                            label_scale: {float(LABEL_SCALE)},
                            pp_dark_region: 'Whole image',
                            mode: 'Dual',
                        }};
                        const build = (s) => {{
                            return [
                                s.seg_source,
                                s.seg_chan,
                                s.diameter,
                                s.flow_th,
                                s.cellprob_th,
                                s.use_gpu,
                                s.seg_drop_edge,
                                s.pp_bg_enable,
                                s.pp_bg_mode,
                                s.pp_bg_radius,
                                s.pp_dark_pct,
                                s.pp_norm_enable,
                                s.pp_norm_method,
                                s.rad_in,
                                s.rad_out,
                                s.rad_min_obj,
                                // Target mask standardized ordering
                                s.tgt_chan,
                                s.tgt_mask_mode,
                                s.tgt_pct,
                                s.tgt_sat_limit,
                                s.tgt_min_obj,
                                // Reference mask standardized ordering
                                s.ref_chan,
                                s.ref_mask_mode,
                                s.ref_pct,
                                s.ref_sat_limit,
                                s.ref_min_obj,
                                s.px_w,
                                s.px_h,
                                s.prof_start,
                                s.prof_end,
                                s.prof_window_size,
                                s.prof_window_step,
                                s.prof_smoothing,
                                s.prof_show_err,
                                s.profile_show_ratio,
                                s.peak_min_pct,
                                s.peak_max_pct,
                                s.peak_algo,
                                s.sg_window,
                                s.sg_poly,
                                s.peak_slope_eps_rel,
                                s.ratio_eps,
                                s.label_scale,
                                s.pp_dark_region,
                                s.mode,
                            ];
                        }};
                        try {{
                            const raw = localStorage.getItem('{SETTINGS_KEY}');
                            let s = raw ? {{...d, ...JSON.parse(raw)}} : {{...d}};
                            const mapChan = (v) => ({{0:'gray',1:'R',2:'G',3:'B'}})[v] ?? v;
                            s.seg_chan = mapChan(s.seg_chan);
                            s.tgt_chan = mapChan(s.tgt_chan);
                            s.ref_chan = mapChan(s.ref_chan);
                            // sanitize deprecated algo
                            if (s.peak_algo === 'first_shoulder') s.peak_algo = 'first_local_top';
                            if (s.mode !== 'Single' && s.mode !== 'Dual') s.mode = 'Dual';
                            return build(s);
                        }} catch (e) {{
                            console.warn('Failed to load saved settings:', e);
                            return build(d);
                        }}
                    }}
                    """,
                )

                def _persist_change(comp, key: str):
                    comp.change(
                        fn=None,
                        inputs=[comp],
                        outputs=[],
                        js=f"""
                        (v) => {{
                            try {{
                                const k = '{SETTINGS_KEY}';
                                const raw = localStorage.getItem(k);
                                const s = raw ? JSON.parse(raw) : {{}};
                                s['{key}'] = v;
                                localStorage.setItem(k, JSON.stringify(s));
                            }} catch (e) {{
                                console.warn('Failed to save setting {key}:', e);
                            }}
                        }}
                        """,
                    )

                for comp, key in [
                    (seg_source, 'seg_source'), (seg_chan, 'seg_chan'), (diameter, 'diameter'), (flow_th, 'flow_th'), (cellprob_th, 'cellprob_th'), (use_gpu, 'use_gpu'), (seg_drop_edge, 'seg_drop_edge'),
                    (pp_bg_enable, 'pp_bg_enable'), (pp_bg_mode, 'pp_bg_mode'), (pp_bg_radius, 'pp_bg_radius'), (pp_dark_pct, 'pp_dark_pct'), (pp_norm_enable, 'pp_norm_enable'), (pp_norm_method, 'pp_norm_method'),
                    (rad_in, 'rad_in'), (rad_out, 'rad_out'), (rad_min_obj, 'rad_min_obj'),
                    (tgt_chan, 'tgt_chan'), (tgt_mask_mode, 'tgt_mask_mode'), (tgt_sat_limit, 'tgt_sat_limit'), (tgt_pct, 'tgt_pct'), (tgt_min_obj, 'tgt_min_obj'),
                    (ref_chan, 'ref_chan'), (ref_mask_mode, 'ref_mask_mode'), (ref_sat_limit, 'ref_sat_limit'), (ref_pct, 'ref_pct'), (ref_min_obj, 'ref_min_obj'),
                    (px_w, 'px_w'), (px_h, 'px_h'), (label_scale, 'label_scale'),
                    (prof_start, 'prof_start'), (prof_end, 'prof_end'), (prof_window_size, 'prof_window_size'), (prof_window_step, 'prof_window_step'), (prof_smoothing, 'prof_smoothing'), (prof_show_err, 'prof_show_err'), (profile_show_ratio, 'profile_show_ratio'), (peak_min_pct, 'peak_min_pct'), (peak_max_pct, 'peak_max_pct'), (peak_algo, 'peak_algo'), (sg_window, 'sg_window'), (sg_poly, 'sg_poly'), (peak_slope_eps_rel, 'peak_slope_eps_rel'), (ratio_eps, 'ratio_eps'),
                    (pp_dark_region, 'pp_dark_region'),
                    (mode, 'mode'),  # shared by both tabs, so saved once here
                ]:
                    _persist_change(comp, key)

                def _set_label_scale(v: float):
                    # Update package-level LABEL_SCALE so visualization uses the latest value
                    try:
                        dcq.LABEL_SCALE = float(v)
                    except Exception:
                        pass
                    return None
                label_scale.change(fn=_set_label_scale, inputs=[label_scale], outputs=[])

                # Initialize package-level value from saved settings on page load
                demo.load(
                    fn=_set_label_scale,
                    inputs=[label_scale_init_state],
                    outputs=[],
                    js=f"""
                    () => {{
                        try {{
                            const raw = localStorage.getItem('{SETTINGS_KEY}');
                            if (raw) {{
                                const s = JSON.parse(raw);
                                if (s && typeof s.label_scale !== 'undefined') return s.label_scale;
                            }}
                        }} catch (e) {{}}
                        return {float(LABEL_SCALE)};
                    }}
                    """,
                )

                reset_settings.click(
                    fn=None,
                    inputs=[],
                    outputs=[
                        seg_source, seg_chan, diameter, flow_th, cellprob_th, use_gpu, seg_drop_edge,
                        pp_bg_enable, pp_bg_mode, pp_bg_radius, pp_dark_pct, pp_norm_enable, pp_norm_method,
                        rad_in, rad_out, rad_min_obj,
                        tgt_chan, tgt_mask_mode, tgt_pct, tgt_sat_limit, tgt_min_obj,
                        ref_chan, ref_mask_mode, ref_pct, ref_sat_limit, ref_min_obj,
                        px_w, px_h,
                        prof_start, prof_end, prof_window_size, prof_window_step, prof_smoothing, prof_show_err, profile_show_ratio,
                        peak_min_pct, peak_max_pct, peak_algo, sg_window, sg_poly, peak_slope_eps_rel, ratio_eps,
                        label_scale,
                        roi_x0, roi_y0, roi_x1, roi_y1,
                        pp_dark_region,
                        mode,
                    ],
                    js=f"""
                    () => {{
                        try {{
                            localStorage.removeItem('{SETTINGS_KEY}');
                        }} catch (e) {{
                            console.warn('Failed to clear settings:', e);
                        }}
                        alert('Saved settings cleared. Restoring defaults.');
                        return [
                            'target', 'gray', 0, 0.4, 0.0, true, true,
                            false, 'dark_subtract', 50, 5.0, false, 'min-max',
                            0.0, 100.0, 50,
                            'gray', 'none', 75.0, 254, 50,
                            'gray', 'none', 75.0, 254, 50,
                            1.0, 1.0,
                            0.0, 150.0, 10.0, 5.0, 1, true, true,
                            60.0, 120.0, 'global_max', 5, 2, 0.001, {float(1e-6)},
                            {float(LABEL_SCALE)},
                            0, 0, 0, 0,
                            'Whole image',
                            'Dual',
                        ];
                    }}
                    """,
                )
            
            # ==================== Tab 2: Radial Profile (Steps 1→2→3→5→6) ====================
            with gr.TabItem("⚡ Radial Profile", id=1) as tab_radialprofile:
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("## Input Images")
                        with gr.Row():
                            with gr.Column():
                                tgt_quick = gr.Image(type="pil", label="Target image", image_mode=None, format="png", width=600)
                                tgt_quick_8bit_note = gr.Markdown(visible=False, elem_id="tgt_quick_8bit_note")
                                tgt_quick_8bit_sig = gr.State(None)
                            with gr.Column():
                                ref_quick = gr.Image(type="pil", label="Reference image", image_mode=None, format="png", width=600)
                                ref_quick_8bit_note = gr.Markdown(visible=False, elem_id="ref_quick_8bit_note")
                                ref_quick_8bit_sig = gr.State(None)
                        # Force inputs to 8-bit RGB by fixed bit-depth scaling (16-bit TIFs etc.)
                        for _img_in, _note, _sig in (
                            (tgt, tgt_8bit_note, tgt_8bit_sig), (ref, ref_8bit_note, ref_8bit_sig),
                            (tgt_quick, tgt_quick_8bit_note, tgt_quick_8bit_sig),
                            (ref_quick, ref_quick_8bit_note, ref_quick_8bit_sig),
                        ):
                            _img_in.change(_to_8bit_input, [_img_in, _sig], [_img_in, _note, _sig])
                        with gr.Row():
                            with gr.Column(scale=1):
                                examples_dual_q = gr.Examples(
                                    examples=[
                                        [
                                            "https://github.com/fuji3to4/DualCellQuant/raw/main/examples/data/0.5_C001Z002.png",
                                            "https://github.com/fuji3to4/DualCellQuant/raw/main/examples/data/0.5_C002Z002.png"
                                        ],
                                    ],
                                    inputs=[tgt_quick, ref_quick],
                                    label="💡 Try sample images",
                                    elem_id="examples_radial"
                                )
                                # Single mode: Target sample only (shown instead of the pair above)
                                examples_single_q = gr.Examples(
                                    examples=[["https://github.com/fuji3to4/DualCellQuant/raw/main/examples/data/0.5_C001Z002.png"]],
                                    inputs=[tgt_quick],
                                    label="💡 Try sample image",
                                    elem_id="examples_single_q",
                                    visible=False,
                                )
                            with gr.Column(scale=1):
                                gr.Markdown("")
                        
                        gr.Markdown("## Settings")
                        gr.Markdown("*⚙️ Settings are shared with Step-by-Step tab via browser storage*")
                        
                        with gr.Accordion("1. Segmentation settings", open=False):
                            seg_source_q = gr.Radio(["target", "reference"], value="target", label="Segment on")
                            seg_chan_q = gr.Radio(["gray", "R", "G", "B"], value="gray", label="Channel")
                            diameter_q = gr.Slider(0, 1000, value=0, step=1, label="Diameter (px, 0=no rescale)")
                            flow_th_q = gr.Slider(0.0, 1.5, value=0.4, step=0.05, label="Flow threshold")
                            cellprob_th_q = gr.Slider(-6.0, 6.0, value=0.0, step=0.1, label="Cellprob threshold")
                            use_gpu_q = gr.Checkbox(value=True, label="Use GPU")
                            seg_drop_edge_q = gr.Checkbox(value=True, label="Exclude edge-touching labels")
                        
                        with gr.Accordion("2. Mask settings", open=False):
                            with gr.Row():
                                with gr.Column():
                                    gr.Markdown("**Target**")
                                    tgt_chan_q = gr.Radio(["gray", "R", "G", "B"], value="gray", label="Ch")
                                    tgt_mask_mode_q = gr.Dropdown(
                                        ["none", "global_percentile", "global_otsu", "per_cell_percentile", "per_cell_otsu"],
                                        value="none", label="Mode")
                                    tgt_pct_q = gr.Slider(0.0, 100.0, value=75.0, step=1.0, label="Pct")
                                    tgt_sat_limit_q = gr.Slider(0, 255, value=254, step=1, label="Sat")
                                    tgt_min_obj_q = gr.Slider(0, 2000, value=50, step=10, label="Min")
                                with gr.Column() as ref_mask_col_q:
                                    gr.Markdown("**Reference**")
                                    ref_chan_q = gr.Radio(["gray", "R", "G", "B"], value="gray", label="Ch")
                                    ref_mask_mode_q = gr.Dropdown(
                                        ["none", "global_percentile", "global_otsu", "per_cell_percentile", "per_cell_otsu"],
                                        value="none", label="Mode")
                                    ref_pct_q = gr.Slider(0.0, 100.0, value=75.0, step=1.0, label="Pct")
                                    ref_sat_limit_q = gr.Slider(0, 255, value=254, step=1, label="Sat")
                                    ref_min_obj_q = gr.Slider(0, 2000, value=50, step=10, label="Min")

                        with gr.Accordion("3. Preprocessing settings", open=False):
                            with gr.Column():
                                pp_bg_enable_q = gr.Checkbox(value=False, label="Background correction")
                                pp_bg_mode_q = gr.Dropdown(["rolling", "dark_subtract", "manual"], 
                                                        value="dark_subtract", label="BG method")
                                pp_bg_radius_q = gr.Slider(1, 300, value=50, step=1, label="Rolling radius", visible=False)
                                pp_dark_pct_q = gr.Slider(0.0, 50.0, value=5.0, step=0.5, label="Dark pct")
                                with gr.Row():
                                    bak_tar_q = gr.Number(value=1.0, label="Target BG")
                                    bak_ref_q = gr.Number(value=1.0, label="Ref BG")
                            with gr.Column():
                                pp_norm_enable_q = gr.Checkbox(value=False, label="Normalization")
                                pp_norm_method_q = gr.Dropdown(
                                    ["z-score", "robust z-score", "min-max", "percentile [1,99]"],
                                    value="min-max", label="Method")
                            with gr.Column():
                                ratio_eps_q = gr.Number(value=1e-6, label="Ratio epsilon")
                                with gr.Row():
                                    px_w_q = gr.Number(value=1.0, label="Pixel width (µm)")
                                    px_h_q = gr.Number(value=1.0, label="Pixel height (µm)")
                        
                        with gr.Accordion("5. Radial profile settings", open=True):
                            prof_start_q = gr.Number(value=0.0, label="Start %")
                            prof_end_q = gr.Number(value=150.0, label="End %")
                            prof_window_size_q = gr.Number(value=10.0, label="Window size %")
                            prof_window_step_q = gr.Number(value=5.0, label="Window step %")
                            # Deprecated (moving average). Hidden; SG is now used for plotting/detection.
                            prof_smoothing_q = gr.Number(value=1, label="[deprecated] Smoothing (moving avg)", visible=False)

                        

                        
                        
                        gr.Markdown("---")
                        gr.Markdown("## 🚀 Run Analysis")
                        run_full_btn = gr.Button(
                            "Run Full Pipeline (Steps 1→2→3→5)", 
                            variant="primary", 
                            size="lg"
                        )
                        progress_text = gr.Textbox(label="Progress", interactive=False, lines=6)
                    
                        gr.Markdown("## 📊 Results")
                        with gr.Row():
                            with gr.Column():
                                with gr.Row():
                                    integrate_tar_overlay = gr.Image(type="pil", label="Target overlay (AND mask)", width=600)
                                    integrate_ref_overlay = gr.Image(type="pil", label="Reference overlay (AND mask)", width=600)
                                # quant_table_q = gr.Dataframe(label="Per-cell quantification", 
                                #                             interactive=False, pinned_columns=1)
                                # quant_csv_q = gr.File(label="Download quantification CSV")
                                quant_table_q=gr.State()
                                quant_csv_q=gr.State()
                        
                        # Created here (rendered in "Profile Data" below) so the chart panel can listen to them.
                        profile_table_q_raw = gr.Dataframe(label="Radial profile (RAW)", interactive=False, pinned_columns=1, render=False)
                        profile_table_q_sg = gr.Dataframe(label="Radial profile (SG-applied)", interactive=False, pinned_columns=1, render=False)
                        with gr.Tabs():

                            with gr.TabItem("📈 Profile Plot"):
                                
                                with gr.Row():
                                    sg_window_q = gr.Number(value=5, label="SG window (odd)", precision=0)
                                    sg_poly_q = gr.Number(value=2, label="SG poly", precision=0)
                                prof_show_err_q = gr.Checkbox(value=True, label="Show error bars")
                                profile_show_ratio_q = gr.Checkbox(value=True, label="Show T/R ratio curve")
                                run_prof_single_btn_q = gr.Button("Redraw (no peaks)")
                                build_profile_panel(profile_table_q_raw, profile_table_q_sg, profile_show_ratio_q, "prof_q")
                                with gr.Accordion("Figure (PNG, with error bars & peaks)", open=False):
                                    profile_plot_q = gr.Image(type="pil", label="Radial intensity profile (3-col grid)", width=900)
                            
                            with gr.TabItem("📋 Profile Data"):
                                with gr.Tabs():
                                    with gr.TabItem("RAW"):
                                        profile_table_q_raw.render()
                                        profile_csv_q = gr.File(label="Download RAW profile CSV")
                                    with gr.TabItem("SG (smoothed)"):
                                        profile_table_q_sg.render()
                                        profile_csv_q_sg = gr.File(label="Download SG profile CSV")
                        
                        peak_heading_q = gr.Markdown("## ⚡ Peak Difference Analysis")
                        with gr.Accordion("6. Peak analysis settings", open=True) as peak_acc_q:
                            with gr.Row():    
                                sg_window_q = gr.Number(value=5, label="SG window (odd)", precision=0)
                                sg_poly_q = gr.Number(value=2, label="SG poly", precision=0)
                            with gr.Column(elem_id="peak_section_q") as peak_section_q:
                                with gr.Row():
                                    peak_min_pct_q = gr.Number(value=60.0, label="Min %")
                                    peak_max_pct_q = gr.Number(value=120.0, label="Max %")
                                    peak_algo_q = gr.Dropdown([
                                        "global_max",
                                        "first_local_top",
                                    ], value="global_max", label="Peak algorithm")
                                    peak_slope_eps_rel_q = gr.Number(value=0.001, label="Slope eps (relative)")
                            


                                run_peak_diff_btn_q = gr.Button("Compute Peak Differences")
                                peak_diff_table_q = gr.Dataframe(label="Peak differences", 
                                                                interactive=False, pinned_columns=1)
                                peak_diff_csv_q = gr.File(label="Download peak CSV")
                
                # State variables for caching (Radial Profile tab)
                prof_cache_df_state_q = gr.State()
                prof_cache_csv_state_q = gr.State()
                prof_cache_plot_state_q = gr.State()
                prof_cache_params_state_q = gr.State()
                peak_diff_state_q = gr.State()
                
                # ==================== Wire up Radial Profile callbacks ====================
                radialprofile_components = {
                    'tgt_quick': tgt_quick, 'ref_quick': ref_quick, 'mode': mode,
                    'seg_source_q': seg_source_q, 'seg_chan_q': seg_chan_q, 'diameter_q': diameter_q,
                    'flow_th_q': flow_th_q, 'cellprob_th_q': cellprob_th_q, 'use_gpu_q': use_gpu_q, 'seg_drop_edge_q': seg_drop_edge_q,
                    'tgt_chan_q': tgt_chan_q, 'tgt_mask_mode_q': tgt_mask_mode_q, 'tgt_pct_q': tgt_pct_q,
                    'tgt_sat_limit_q': tgt_sat_limit_q, 'tgt_min_obj_q': tgt_min_obj_q,
                    'ref_chan_q': ref_chan_q, 'ref_mask_mode_q': ref_mask_mode_q, 'ref_pct_q': ref_pct_q,
                    'ref_sat_limit_q': ref_sat_limit_q, 'ref_min_obj_q': ref_min_obj_q,
                    'pp_bg_enable_q': pp_bg_enable_q, 'pp_bg_mode_q': pp_bg_mode_q, 'pp_bg_radius_q': pp_bg_radius_q,
                    'pp_dark_pct_q': pp_dark_pct_q, 'bak_tar_q': bak_tar_q, 'bak_ref_q': bak_ref_q,
                    'pp_norm_enable_q': pp_norm_enable_q, 'pp_norm_method_q': pp_norm_method_q,
                    'prof_start_q': prof_start_q, 'prof_end_q': prof_end_q, 'prof_window_size_q': prof_window_size_q,
                    'prof_window_step_q': prof_window_step_q, 'prof_smoothing_q': prof_smoothing_q, 'prof_show_err_q': prof_show_err_q,
                    'peak_min_pct_q': peak_min_pct_q, 'peak_max_pct_q': peak_max_pct_q, 'peak_algo_q': peak_algo_q,
                    'sg_window_q': sg_window_q, 'sg_poly_q': sg_poly_q,
                    'peak_slope_eps_rel_q': peak_slope_eps_rel_q,
                    'ratio_eps_q': ratio_eps_q, 'px_w_q': px_w_q, 'px_h_q': px_h_q,
                    'run_full_btn': run_full_btn, 'progress_text': progress_text,
                    'integrate_tar_overlay': integrate_tar_overlay, 'integrate_ref_overlay': integrate_ref_overlay,
                    'quant_table_q': quant_table_q, 'quant_csv_q': quant_csv_q,
                    'run_prof_single_btn_q': run_prof_single_btn_q,
                    'profile_show_ratio_q': profile_show_ratio_q, 'profile_plot_q': profile_plot_q, 'profile_table_q_raw': profile_table_q_raw, 'profile_csv_q': profile_csv_q, 'profile_table_q_sg': profile_table_q_sg, 'profile_csv_q_sg': profile_csv_q_sg,
                    'run_peak_diff_btn_q': run_peak_diff_btn_q, 'peak_diff_table_q': peak_diff_table_q, 'peak_diff_csv_q': peak_diff_csv_q,
                    'masks_state': masks_state, 'quant_df_state': quant_df_state,
                    'prof_cache_df_state_q': prof_cache_df_state_q, 'prof_cache_csv_state_q': prof_cache_csv_state_q,
                    'prof_cache_plot_state_q': prof_cache_plot_state_q, 'prof_cache_params_state_q': prof_cache_params_state_q,
                    'peak_diff_state_q': peak_diff_state_q,
                }
                create_radialprofile_callbacks(radialprofile_components)
                integrate_tar_overlay_q, integrate_ref_overlay_q = integrate_tar_overlay, integrate_ref_overlay
                
                # Load settings from localStorage on tab load (Radial Profile)
                demo.load(
                    fn=None,
                    inputs=[],
                    outputs=[
                        seg_source_q, seg_chan_q, diameter_q, flow_th_q, cellprob_th_q, use_gpu_q, seg_drop_edge_q,
                        tgt_chan_q, tgt_mask_mode_q, tgt_pct_q, tgt_sat_limit_q, tgt_min_obj_q,
                        ref_chan_q, ref_mask_mode_q, ref_pct_q, ref_sat_limit_q, ref_min_obj_q,
                        pp_bg_enable_q, pp_bg_mode_q, pp_bg_radius_q, pp_dark_pct_q,
                        pp_norm_enable_q, pp_norm_method_q,
                        prof_start_q, prof_end_q, prof_window_size_q, prof_window_step_q,
                        prof_smoothing_q, prof_show_err_q, profile_show_ratio_q,
                        peak_min_pct_q, peak_max_pct_q, peak_algo_q, sg_window_q, sg_poly_q, peak_slope_eps_rel_q,
                        ratio_eps_q, px_w_q, px_h_q,
                        mode,
                    ],
                    js=f"""
                    () => {{
                        const d = {{
                            seg_source: 'target', seg_chan: 'gray', diameter: 0, flow_th: 0.4, cellprob_th: 0.0, use_gpu: true, seg_drop_edge: true,
                            tgt_chan: 'gray', tgt_mask_mode: 'none', tgt_pct: 75.0, tgt_sat_limit: 254, tgt_min_obj: 50,
                            ref_chan: 'gray', ref_mask_mode: 'none', ref_pct: 75.0, ref_sat_limit: 254, ref_min_obj: 50,
                            pp_bg_enable: false, pp_bg_mode: 'dark_subtract', pp_bg_radius: 50, pp_dark_pct: 5.0,
                            pp_norm_enable: false, pp_norm_method: 'min-max',
                            prof_start: 0.0, prof_end: 150.0, prof_window_size: 10.0, prof_window_step: 5.0,
                            prof_smoothing: 1, prof_show_err: true, profile_show_ratio: true,
                            peak_min_pct: 60.0, peak_max_pct: 120.0, peak_algo: 'global_max', sg_window: 5, sg_poly: 2, peak_slope_eps_rel: 0.001,
                            ratio_eps: 1e-6, px_w: 1.0, px_h: 1.0,
                            mode: 'Dual',
                        }};
                        const build = (s) => {{
                            return [
                                s.seg_source, s.seg_chan, s.diameter, s.flow_th, s.cellprob_th, s.use_gpu, s.seg_drop_edge,
                                s.tgt_chan, s.tgt_mask_mode, s.tgt_pct, s.tgt_sat_limit, s.tgt_min_obj,
                                s.ref_chan, s.ref_mask_mode, s.ref_pct, s.ref_sat_limit, s.ref_min_obj,
                                s.pp_bg_enable, s.pp_bg_mode, s.pp_bg_radius, s.pp_dark_pct,
                                s.pp_norm_enable, s.pp_norm_method,
                                s.prof_start, s.prof_end, s.prof_window_size, s.prof_window_step,
                                s.prof_smoothing, s.prof_show_err, s.profile_show_ratio,
                                s.peak_min_pct, s.peak_max_pct, s.peak_algo,
                                s.sg_window, s.sg_poly, s.peak_slope_eps_rel,
                                s.ratio_eps, s.px_w, s.px_h,
                                s.mode,
                            ];
                        }};
                        try {{
                            const raw = localStorage.getItem('{SETTINGS_KEY}');
                            let s = raw ? {{...d, ...JSON.parse(raw)}} : {{...d}};
                            const mapChan = (v) => ({{0:'gray',1:'R',2:'G',3:'B'}})[v] ?? v;
                            s.seg_chan = mapChan(s.seg_chan);
                            s.tgt_chan = mapChan(s.tgt_chan);
                            s.ref_chan = mapChan(s.ref_chan);
                            // sanitize deprecated algo
                            if (s.peak_algo === 'first_shoulder') s.peak_algo = 'first_local_top';
                            if (s.mode !== 'Single' && s.mode !== 'Dual') s.mode = 'Dual';
                            return build(s);
                        }} catch (e) {{
                            console.warn('Failed to load saved settings:', e);
                            return build(d);
                        }}
                    }}
                    """,
                )
                
                # Save settings to localStorage on change (Radial Profile tab)
                def _persist_change_q(comp, key):
                    """Auto-save setting to localStorage when changed."""
                    comp.change(
                        fn=None,
                        inputs=[comp],
                        outputs=[],
                        js=f"""
                        (v) => {{
                            try {{
                                const k = '{SETTINGS_KEY}';
                                const raw = localStorage.getItem(k);
                                const s = raw ? JSON.parse(raw) : {{}};
                                s['{key}'] = v;
                                localStorage.setItem(k, JSON.stringify(s));
                            }} catch (e) {{
                                console.warn('Failed to save setting {key}:', e);
                            }}
                        }}
                        """,
                    )
                
                for comp, key in [
                    (seg_source_q, 'seg_source'), (seg_chan_q, 'seg_chan'), (diameter_q, 'diameter'), 
                    (flow_th_q, 'flow_th'), (cellprob_th_q, 'cellprob_th'), (use_gpu_q, 'use_gpu'), (seg_drop_edge_q, 'seg_drop_edge'),
                    (tgt_chan_q, 'tgt_chan'), (tgt_mask_mode_q, 'tgt_mask_mode'), (tgt_pct_q, 'tgt_pct'),
                    (tgt_sat_limit_q, 'tgt_sat_limit'), (tgt_min_obj_q, 'tgt_min_obj'),
                    (ref_chan_q, 'ref_chan'), (ref_mask_mode_q, 'ref_mask_mode'), (ref_pct_q, 'ref_pct'),
                    (ref_sat_limit_q, 'ref_sat_limit'), (ref_min_obj_q, 'ref_min_obj'),
                    (pp_bg_enable_q, 'pp_bg_enable'), (pp_bg_mode_q, 'pp_bg_mode'), 
                    (pp_bg_radius_q, 'pp_bg_radius'), (pp_dark_pct_q, 'pp_dark_pct'),
                    (pp_norm_enable_q, 'pp_norm_enable'), (pp_norm_method_q, 'pp_norm_method'),
                    (prof_start_q, 'prof_start'), (prof_end_q, 'prof_end'), 
                    (prof_window_size_q, 'prof_window_size'), (prof_window_step_q, 'prof_window_step'),
                    (prof_smoothing_q, 'prof_smoothing'), (prof_show_err_q, 'prof_show_err'), (profile_show_ratio_q, 'profile_show_ratio'),
                    (peak_min_pct_q, 'peak_min_pct'), (peak_max_pct_q, 'peak_max_pct'), (peak_algo_q, 'peak_algo'), (sg_window_q, 'sg_window'), (sg_poly_q, 'sg_poly'), (peak_slope_eps_rel_q, 'peak_slope_eps_rel'),
                    (ratio_eps_q, 'ratio_eps'), (px_w_q, 'px_w'), (px_h_q, 'px_h'),
                ]:
                    _persist_change_q(comp, key)
        
        # ==================== Tab Switch Events: Reload Settings ====================
        # When switching to Step-by-Step tab, reload settings from localStorage
        tab_stepbystep.select(
            fn=None,
            inputs=[],
            outputs=[
                seg_source, seg_chan, diameter, flow_th, cellprob_th, use_gpu, seg_drop_edge,
                tgt_chan, tgt_mask_mode, tgt_pct, tgt_sat_limit, tgt_min_obj,
                ref_chan, ref_mask_mode, ref_pct, ref_sat_limit, ref_min_obj,
                pp_bg_enable, pp_bg_mode, pp_bg_radius, pp_dark_pct,
                pp_norm_enable, pp_norm_method,
                prof_start, prof_end, prof_window_size, prof_window_step,
                prof_smoothing, prof_show_err, profile_show_ratio,
                peak_min_pct, peak_max_pct, peak_algo, sg_window, sg_poly,
                ratio_eps, px_w, px_h,
                mode,
            ],
            js=f"""
            () => {{
                const d = {{
                    seg_source: 'target', seg_chan: 'gray', diameter: 0, flow_th: 0.4, cellprob_th: 0.0, use_gpu: true, seg_drop_edge: true,
                    tgt_chan: 'gray', tgt_mask_mode: 'none', tgt_pct: 75.0, tgt_sat_limit: 254, tgt_min_obj: 50,
                    ref_chan: 'gray', ref_mask_mode: 'none', ref_pct: 75.0, ref_sat_limit: 254, ref_min_obj: 50,
                    pp_bg_enable: false, pp_bg_mode: 'dark_subtract', pp_bg_radius: 50, pp_dark_pct: 5.0,
                    pp_norm_enable: false, pp_norm_method: 'min-max',
                    prof_start: 0.0, prof_end: 150.0, prof_window_size: 10.0, prof_window_step: 5.0,
                            prof_smoothing: 1, prof_show_err: true, profile_show_ratio: true,
                    peak_min_pct: 60.0, peak_max_pct: 120.0, peak_algo: 'global_max', sg_window: 5, sg_poly: 2,
                    ratio_eps: 1e-6, px_w: 1.0, px_h: 1.0,
                    mode: 'Dual',
                }};
                const build = (s) => {{
                    return [
                        s.seg_source, s.seg_chan, s.diameter, s.flow_th, s.cellprob_th, s.use_gpu, s.seg_drop_edge,
                        s.tgt_chan, s.tgt_mask_mode, s.tgt_pct, s.tgt_sat_limit, s.tgt_min_obj,
                        s.ref_chan, s.ref_mask_mode, s.ref_pct, s.ref_sat_limit, s.ref_min_obj,
                        s.pp_bg_enable, s.pp_bg_mode, s.pp_bg_radius, s.pp_dark_pct,
                        s.pp_norm_enable, s.pp_norm_method,
                        s.prof_start, s.prof_end, s.prof_window_size, s.prof_window_step,
                        s.prof_smoothing, s.prof_show_err, s.profile_show_ratio,
                        s.peak_min_pct, s.peak_max_pct, s.peak_algo, s.sg_window, s.sg_poly,
                        s.ratio_eps, s.px_w, s.px_h,
                        s.mode,
                    ];
                }};
                try {{
                    const raw = localStorage.getItem('{SETTINGS_KEY}');
                    let s = raw ? {{...d, ...JSON.parse(raw)}} : {{...d}};
                    const mapChan = (v) => ({{0:'gray',1:'R',2:'G',3:'B'}})[v] ?? v;
                    s.seg_chan = mapChan(s.seg_chan);
                    s.tgt_chan = mapChan(s.tgt_chan);
                    s.ref_chan = mapChan(s.ref_chan);
                    // sanitize deprecated algo
                    if (s.peak_algo === 'first_shoulder') s.peak_algo = 'first_local_top';
                    if (s.mode !== 'Single' && s.mode !== 'Dual') s.mode = 'Dual';
                    return build(s);
                }} catch (e) {{
                    console.warn('Failed to reload settings on tab switch:', e);
                    return build(d);
                }}
            }}
            """,
        )
        
        # When switching to Radial Profile tab, reload settings from localStorage
        tab_radialprofile.select(
            fn=None,
            inputs=[],
            outputs=[
                seg_source_q, seg_chan_q, diameter_q, flow_th_q, cellprob_th_q, use_gpu_q, seg_drop_edge_q,
                tgt_chan_q, tgt_mask_mode_q, tgt_pct_q, tgt_sat_limit_q, tgt_min_obj_q,
                ref_chan_q, ref_mask_mode_q, ref_pct_q, ref_sat_limit_q, ref_min_obj_q,
                pp_bg_enable_q, pp_bg_mode_q, pp_bg_radius_q, pp_dark_pct_q,
                pp_norm_enable_q, pp_norm_method_q,
                prof_start_q, prof_end_q, prof_window_size_q, prof_window_step_q,
                prof_smoothing_q, prof_show_err_q, profile_show_ratio_q,
                peak_min_pct_q, peak_max_pct_q, peak_algo_q, sg_window_q, sg_poly_q,
                ratio_eps_q, px_w_q, px_h_q,
                mode,
            ],
            js=f"""
            () => {{
                const d = {{
                    seg_source: 'target', seg_chan: 'gray', diameter: 0, flow_th: 0.4, cellprob_th: 0.0, use_gpu: true, seg_drop_edge: true,
                    tgt_chan: 'gray', tgt_mask_mode: 'none', tgt_pct: 75.0, tgt_sat_limit: 254, tgt_min_obj: 50,
                    ref_chan: 'gray', ref_mask_mode: 'none', ref_pct: 75.0, ref_sat_limit: 254, ref_min_obj: 50,
                    pp_bg_enable: false, pp_bg_mode: 'dark_subtract', pp_bg_radius: 50, pp_dark_pct: 5.0,
                    pp_norm_enable: false, pp_norm_method: 'min-max',
                    prof_start: 0.0, prof_end: 150.0, prof_window_size: 10.0, prof_window_step: 5.0,
                    prof_smoothing: 1, prof_show_err: true, profile_show_ratio: true,
                    peak_min_pct: 60.0, peak_max_pct: 120.0, peak_algo: 'global_max', sg_window: 5, sg_poly: 2,
                    ratio_eps: 1e-6, px_w: 1.0, px_h: 1.0,
                    mode: 'Dual',
                }};
                const build = (s) => {{
                    return [
                        s.seg_source, s.seg_chan, s.diameter, s.flow_th, s.cellprob_th, s.use_gpu, s.seg_drop_edge,
                        s.tgt_chan, s.tgt_mask_mode, s.tgt_pct, s.tgt_sat_limit, s.tgt_min_obj,
                        s.ref_chan, s.ref_mask_mode, s.ref_pct, s.ref_sat_limit, s.ref_min_obj,
                        s.pp_bg_enable, s.pp_bg_mode, s.pp_bg_radius, s.pp_dark_pct,
                        s.pp_norm_enable, s.pp_norm_method,
                        s.prof_start, s.prof_end, s.prof_window_size, s.prof_window_step,
                        s.prof_smoothing, s.prof_show_err, s.profile_show_ratio,
                        s.peak_min_pct, s.peak_max_pct, s.peak_algo, s.sg_window, s.sg_poly,
                        s.ratio_eps, s.px_w, s.px_h,
                        s.mode,
                    ];
                }};
                try {{
                    const raw = localStorage.getItem('{SETTINGS_KEY}');
                    let s = raw ? {{...d, ...JSON.parse(raw)}} : {{...d}};
                    const mapChan = (v) => ({{0:'gray',1:'R',2:'G',3:'B'}})[v] ?? v;
                    s.seg_chan = mapChan(s.seg_chan);
                    s.tgt_chan = mapChan(s.tgt_chan);
                    s.ref_chan = mapChan(s.ref_chan);
                    if (s.mode !== 'Single' && s.mode !== 'Dual') s.mode = 'Dual';
                    return build(s);
                }} catch (e) {{
                    console.warn('Failed to reload settings on tab switch:', e);
                    return build(d);
                }}
            }}
            """,
        )

        # ==================== Single/Dual mode: visibility and labels ====================
        # Restoring the radio from localStorage (JS-only load above) changes its value,
        # which fires mode.change, so the layout follows the saved mode on reload.
        hidden_in_single = [
            # Step-by-Step
            ref, seg_source, ref_mask_col, ref_mask_out_col,
            ratio_eps, int_ref_col, ref_on_and_img, ratio_img,
            rad_ref_col, radial_ref_on_and_img, radial_ratio_img,
            roi_ref_select_img, roi_ref_overlay, roi_ref_on_and_img, roi_ratio_img,
            profile_show_ratio, peak_section,
            # Radial Profile
            ref_quick, seg_source_q, ref_mask_col_q, ratio_eps_q,
            integrate_ref_overlay_q, profile_show_ratio_q, peak_heading_q, peak_section_q,
            # Sample image pairs (Target + Reference)
            examples_dual.dataset, examples_dual_q.dataset,
        ]
        # Shown only in Single (start hidden, the Dual default)
        shown_in_single = [examples_single.dataset, examples_single_q.dataset]
        # (component, attribute, Single text); the Dual text is the component's own.
        single_labels = [
            (run_tgt_btn, 'value', "2. Apply Target mask"),
            (integrate_tar_overlay_s, 'label', "Integrate Target overlay (mask)"),
            (mask_tiff, 'label', "Download mask (TIFF)"),
            (tgt_on_and_img, 'label', "Target on mask"),
            (radial_tar_overlay, 'label', "Integrate Target overlay (Radial mask)"),
            (radial_tgt_on_and_img, 'label', "Target on Radial mask"),
            (roi_help_md, 'value', "Click twice on the image below to set opposite corners of the rectangle. "
                                   "Cells overlapping the rectangle are quantified using the radial band settings from Step 4, "
                                   "intersected with the rectangle."),
            (roi_tar_overlay, 'label', "Target overlay (ROI ∩ Radial mask)"),
            (integrate_tar_overlay_q, 'label', "Target overlay (mask)"),
            (peak_acc_q, 'label', "6. SG smoothing settings"),
        ]
        single_labels = [(c, attr, s_txt, getattr(c, attr)) for c, attr, s_txt in single_labels]

        # The Reference BG boxes also depend on each tab's BG method (same rule as the
        # pp_bg_mode(_q).change handlers), so both controllers always agree.
        def _apply_mode_visibility(mode_value, bg_mode_value, bg_mode_q_value):
            single = is_single(mode_value)
            vis = [gr.update(visible=not single) for _ in hidden_in_single]
            bak_vis = [gr.update(visible=reference_bg_visible(bg_mode_value, mode_value)),
                       gr.update(visible=reference_bg_visible(bg_mode_q_value, mode_value))]
            labels = [gr.update(**{attr: s_txt if single else d_txt}) for _, attr, s_txt, d_txt in single_labels]
            single_vis = [gr.update(visible=single) for _ in shown_in_single]
            return vis + single_vis + bak_vis + labels

        mode.change(
            fn=_apply_mode_visibility,
            inputs=[mode, pp_bg_mode, pp_bg_mode_q],
            outputs=hidden_in_single + shown_in_single + [bak_ref, bak_ref_q] + [c for c, *_ in single_labels],
        )
    
    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.queue().launch()
