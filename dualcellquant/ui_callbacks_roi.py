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
    dark_region_mask,
    saturation_union,
)
from dualcellquant.mode import effective_reference, require_reference


def roi_labels_text(selected_labels: list) -> str:
    if not selected_labels:
        return "Selected cells: (none)"
    return "Selected cells: " + ", ".join(str(int(l)) for l in selected_labels)


def recompute_roi_preview(tgt_img, ref_img, masks, x0, y0, x1, y1):
    """Recompute the ROI-highlighted Target/Reference images and label text.

    The rectangle and highlighted cells are drawn directly onto both the
    Target and the Reference image (same rectangle on both, since ROI
    selection is shared regardless of which image was clicked).

    ref_img may be None (Single mode); ref_preview is then None.

    Returns (norm_x0, norm_y0, norm_x1, norm_y1, tgt_preview, ref_preview, labels_text).
    """
    if tgt_img is None or masks is None:
        return 0, 0, 0, 0, tgt_img, ref_img, "Selected cells: (none)"
    x0 = 0 if x0 is None else x0
    y0 = 0 if y0 is None else y0
    x1 = 0 if x1 is None else x1
    y1 = 0 if y1 is None else y1
    _, rect_bool, selected_labels, norm_rect = select_masks_in_rect(masks, x0, y0, x1, y1)
    tgt_preview = build_roi_preview(tgt_img, masks, selected_labels, rect_bool)
    ref_preview = (
        None if ref_img is None
        else build_roi_preview(ref_img, masks, selected_labels, rect_bool)
    )
    return (*norm_rect, tgt_preview, ref_preview, roi_labels_text(selected_labels))


def build_roi_and_quantify(
    tgt_img, ref_img, masks, x0, y0, x1, y1,
    rad_in, rad_out, rad_min_obj,
    tgt_mask, ref_mask,
    tgt_chan, ref_chan, pw, ph,
    bg_en, bg_mode, bg_r, dark_pct, nm_en, nm_m,
    man_t, man_r, eps,
    dark_region="Whole image",
    t_sat=None, r_sat=None,
):
    """Filter cells by rectangle, build a radial band for the subset, intersect
    with the rectangle, and quantify. Mirrors Step 4's `_radial_and_quantify`
    output shape: (tar_overlay, ref_overlay, tiff_path, quant_df, quant_csv,
    tgt_on_img, ref_on_img, ratio_img).
    """
    empty = (None, None, None, pd.DataFrame(), None, None, None, None)
    x0 = 0 if x0 is None else x0
    y0 = 0 if y0 is None else y0
    x1 = 0 if x1 is None else x1
    y1 = 0 if y1 is None else y1
    # Single mode: ref_img and ref_mask are both None. Dual needs both.
    if masks is None or tgt_mask is None or (ref_img is None) != (ref_mask is None):
        return empty

    filtered_masks, rect_bool, selected_labels, _ = select_masks_in_rect(masks, x0, y0, x1, y1)
    if not selected_labels:
        return empty

    _, rad_bool, rad_labels, _, _ = radial_mask(filtered_masks, rad_in, rad_out, rad_min_obj)
    final_roi_mask = rad_bool & rect_bool

    bgm = str(bg_mode)
    mt = float(man_t) if (bg_en and bgm == "manual") else None
    mr = float(man_r) if (bg_en and bgm == "manual") else None
    # Region comes from the full (unfiltered) masks, not the rectangle subset.
    reg = dark_region_mask(masks, dark_region)

    q_tar_ov, q_ref_ov, _q_and_tiff, q_df, q_csv, q_tgt_on, q_ref_on, q_ratio = integrate_and_quantify(
        tgt_img, ref_img, filtered_masks, tgt_mask, ref_mask, tgt_chan, ref_chan, pw, ph,
        bool(bg_en), int(bg_r), bool(nm_en), nm_m,
        bg_mode=bgm, bg_dark_pct=float(dark_pct),
        manual_tar_bg=mt, manual_ref_bg=mr,
        roi_mask=final_roi_mask, roi_labels=rad_labels, ratio_ref_epsilon=float(eps),
        bg_region_mask=reg, exclude_mask=saturation_union(t_sat, r_sat),
    )
    tiff_path = save_bool_mask_tiff(final_roi_mask, "roi_radial_mask")
    return q_tar_ov, q_ref_ov, tiff_path, q_df, q_csv, q_tgt_on, q_ref_on, q_ratio


def create_roi_callbacks(components: dict) -> None:
    """Wire up all events for the Adv. ROI Rectangle Quantify section."""
    tgt = components['tgt']
    ref = components['ref']
    mode = components['mode']
    masks_state = components['masks_state']
    tgt_mask_state = components['tgt_mask_state']
    ref_mask_state = components['ref_mask_state']

    roi_x0 = components['roi_x0']
    roi_y0 = components['roi_y0']
    roi_x1 = components['roi_x1']
    roi_y1 = components['roi_y1']
    roi_tgt_select_img = components['roi_tgt_select_img']
    roi_ref_select_img = components['roi_ref_select_img']
    roi_pending_corner_state = components['roi_pending_corner_state']
    roi_save_flag = components['roi_save_flag']
    roi_selected_labels_text = components['roi_selected_labels_text']
    roi_clear_btn = components['roi_clear_btn']
    roi_load_btn = components['roi_load_btn']
    settings_key = components['settings_key']

    # Explicit localStorage read/write for the ROI rectangle. Deliberately
    # NOT wired to a generic .change() auto-persist loop: _on_image_swap
    # resets roi_x0..y1 to 0 on every image upload, and if that reset were
    # auto-saved it would destroy the previously saved rectangle. Saving
    # only happens at the points below, which represent a real, user-chosen
    # rectangle rather than an incidental reset.
    _save_roi_js = f"""
    (x0, y0, x1, y1) => {{
        try {{
            const k = '{settings_key}';
            const raw = localStorage.getItem(k);
            const s = raw ? JSON.parse(raw) : {{}};
            s.roi_x0 = x0; s.roi_y0 = y0; s.roi_x1 = x1; s.roi_y1 = y1;
            localStorage.setItem(k, JSON.stringify(s));
        }} catch (e) {{
            console.warn('Failed to save ROI rectangle:', e);
        }}
    }}
    """

    # Same as _save_roi_js but gated by a leading flag argument: the click-surface
    # .select() handler fires this .then() after EVERY click on either image,
    # including the first click of a two-click rectangle (where _on_select_click
    # only records a pending corner and leaves roi_x0..y1 untouched). Without the
    # gate, that first click would immediately re-save whatever roi_x0..y1
    # currently hold (e.g. 0,0,0,0 right after an image upload), silently
    # clobbering a previously saved rectangle. The flag is truthy only when
    # _on_select_click actually completed a rectangle (the second click).
    _save_roi_js_gated = f"""
    (flag, x0, y0, x1, y1) => {{
        if (!flag) return;
        try {{
            const k = '{settings_key}';
            const raw = localStorage.getItem(k);
            const s = raw ? JSON.parse(raw) : {{}};
            s.roi_x0 = x0; s.roi_y0 = y0; s.roi_x1 = x1; s.roi_y1 = y1;
            localStorage.setItem(k, JSON.stringify(s));
        }} catch (e) {{
            console.warn('Failed to save ROI rectangle:', e);
        }}
    }}
    """

    # Used together with fn=_on_load_saved on a SINGLE event (not via .then()).
    # Gradio calls this client-side first with the current frontend values of
    # `inputs` (tgt, ref, masks_state, roi_x0, roi_y0, roi_x1, roi_y1, mode) followed
    # by the current values of `outputs` (ignored here); its return value
    # (matching `inputs` length/order) becomes the actual argument list sent to
    # the backend fn in the SAME round-trip. tgt/ref/masks_state/mode are echoed back
    # unchanged (masks_state is a server-side gr.State with no meaningful
    # client-side interpretation); roi_x0..y1 are overridden from localStorage.
    # This single fn+js event is required (rather than a JS-only dep chained
    # into a .then()) because Gradio's frontend only processes trigger_after
    # chaining out of a *backend* response handler: a JS-only (fn=None) dep
    # never produces one, so a .then() chained after it never fires, and a
    # gr.State "reset" returned from a JS-only dep never reaches the server.
    _load_roi_js = f"""
    (tgt, ref, masks, x0, y0, x1, y1, mode) => {{
        try {{
            const raw = localStorage.getItem('{settings_key}');
            if (raw) {{
                const s = JSON.parse(raw);
                return [tgt, ref, masks, s.roi_x0 ?? 0, s.roi_y0 ?? 0, s.roi_x1 ?? 0, s.roi_y1 ?? 0, mode];
            }}
        }} catch (e) {{
            console.warn('Failed to load saved ROI rectangle:', e);
        }}
        return [tgt, ref, masks, 0, 0, 0, 0, mode];
    }}
    """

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
    pp_dark_region = components['pp_dark_region']
    pp_norm_enable = components['pp_norm_enable']
    pp_norm_method = components['pp_norm_method']
    bak_tar = components['bak_tar']
    bak_ref = components['bak_ref']
    ratio_eps = components['ratio_eps']

    def _on_select_click(evt: gr.SelectData, tgt_img, ref_img, masks, pending_corner, mode=None):
        ref_img = effective_reference(mode, ref_img)
        x, y = evt.index
        if pending_corner is None:
            # First click: remember it, don't change the rectangle yet. Save
            # flag is falsy (0): nothing about the saved rectangle changed.
            return ((x, y), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), 0)
        x0, y0 = pending_corner
        nx0, ny0, nx1, ny1, tgt_preview, ref_preview, text = recompute_roi_preview(tgt_img, ref_img, masks, x0, y0, x, y)
        # Second click completes the rectangle: save flag is truthy (1).
        return None, nx0, ny0, nx1, ny1, tgt_preview, ref_preview, text, 1

    # Both images share one click state machine: clicking either one contributes
    # a corner to the same rectangle, since ROI selection is common to both.
    for select_img in (roi_tgt_select_img, roi_ref_select_img):
        select_img.select(
            fn=_on_select_click,
            inputs=[tgt, ref, masks_state, roi_pending_corner_state, mode],
            outputs=[
                roi_pending_corner_state, roi_x0, roi_y0, roi_x1, roi_y1,
                roi_tgt_select_img, roi_ref_select_img, roi_selected_labels_text, roi_save_flag,
            ],
        ).then(
            fn=None,
            inputs=[roi_save_flag, roi_x0, roi_y0, roi_x1, roi_y1],
            outputs=[],
            js=_save_roi_js_gated,
        )

    def _on_numbers_change(tgt_img, ref_img, masks, x0, y0, x1, y1, mode=None):
        ref_img = effective_reference(mode, ref_img)
        _, _, _, _, tgt_preview, ref_preview, text = recompute_roi_preview(tgt_img, ref_img, masks, x0, y0, x1, y1)
        return tgt_preview, ref_preview, text

    # Use .input() (fires only on direct user interaction) rather than .change()
    # (which also fires when these Numbers are set programmatically, e.g. by
    # _on_select_click's or _on_clear's own outputs=[...]). Otherwise a single
    # two-click rectangle or a "Clear ROI" click triggers 4 redundant/incorrect
    # re-renders of the preview images via this handler on top of the caller's own.
    for comp in (roi_x0, roi_y0, roi_x1, roi_y1):
        comp.input(
            fn=_on_numbers_change,
            inputs=[tgt, ref, masks_state, roi_x0, roi_y0, roi_x1, roi_y1, mode],
            outputs=[roi_tgt_select_img, roi_ref_select_img, roi_selected_labels_text],
        ).then(
            fn=None,
            inputs=[roi_x0, roi_y0, roi_x1, roi_y1],
            outputs=[],
            js=_save_roi_js,
        )

    def _on_clear(tgt_img, ref_img, mode=None):
        ref_img = effective_reference(mode, ref_img)
        # Restore the plain (un-highlighted) images rather than blanking them,
        # so the user can immediately click again to start a new rectangle.
        return 0, 0, 0, 0, tgt_img, ref_img, "Selected cells: (none)", None

    roi_clear_btn.click(
        fn=_on_clear,
        inputs=[tgt, ref, mode],
        outputs=[
            roi_x0, roi_y0, roi_x1, roi_y1,
            roi_tgt_select_img, roi_ref_select_img, roi_selected_labels_text, roi_pending_corner_state,
        ],
    ).then(
        fn=None,
        inputs=[roi_x0, roi_y0, roi_x1, roi_y1],
        outputs=[],
        js=_save_roi_js,
    )

    def _on_load_saved(tgt_img, ref_img, masks, x0, y0, x1, y1, mode=None):
        # By the time this backend fn runs, _load_roi_js has already replaced
        # x0..y1 (its return value becomes this call's actual arguments) with
        # whatever was in localStorage, so this simply recomputes the preview
        # against the loaded rectangle and clears any pending corner click.
        tgt_preview, ref_preview, text = _on_numbers_change(tgt_img, ref_img, masks, x0, y0, x1, y1, mode)
        return x0, y0, x1, y1, None, tgt_preview, ref_preview, text

    # "Load Saved ROI": pull roi_x0..y1 back out of localStorage on demand
    # (rather than automatically on page load / image upload) so the user
    # decides when a saved rectangle should apply to the currently loaded
    # image. Discards any in-progress pending corner click.
    #
    # This is a single event combining both `js=` and `fn=` (NOT a `.then()`
    # chain): Gradio runs `_load_roi_js` client-side first, and its return
    # value becomes the argument list for `fn=_on_load_saved` in the same
    # round-trip. That's required here because a chained `.then()` off a
    # JS-only (fn=None) dep never fires (Gradio's frontend only chains
    # trigger_after out of a backend response handler), and a gr.State
    # "reset" returned from a JS-only dep never reaches the server anyway.
    roi_load_btn.click(
        fn=_on_load_saved,
        inputs=[tgt, ref, masks_state, roi_x0, roi_y0, roi_x1, roi_y1, mode],
        outputs=[
            roi_x0, roi_y0, roi_x1, roi_y1, roi_pending_corner_state,
            roi_tgt_select_img, roi_ref_select_img, roi_selected_labels_text,
        ],
        js=_load_roi_js,
    )

    def _on_image_swap(tgt_img, ref_img, mode=None):
        ref_img = effective_reference(mode, ref_img)
        # A new Target/Reference image invalidates any in-progress rectangle:
        # a pending first corner (or already-set coordinates) refers to pixels
        # in the old image and, if left in place, would silently combine with
        # a click on the new image to produce a meaningless rectangle. Reset
        # both click-surface images to the fresh raw images (clearing any
        # leftover overlay on either) and clear the rectangle state entirely.
        return tgt_img, ref_img, 0, 0, 0, 0, None

    # Keep the click-surface images in sync with the actual Target/Reference
    # inputs (new upload, or the "Try sample images" Examples).
    for comp in (tgt, ref):
        comp.change(
            fn=_on_image_swap,
            inputs=[tgt, ref, mode],
            outputs=[
                roi_tgt_select_img, roi_ref_select_img,
                roi_x0, roi_y0, roi_x1, roi_y1, roi_pending_corner_state,
            ],
        )

    def _on_build(tgt_img, ref_img, masks, x0, y0, x1, y1, rin, rout, rmino,
                  tmask, rmask, tchan, rchan, pw, ph,
                  bg_en, bg_mode, bg_r, dark_pct, nm_en, nm_m, man_t, man_r, eps, dark_region, t_sat=None, r_sat=None, mode=None):
        require_reference(mode, ref_img)
        ref_img = effective_reference(mode, ref_img)
        if ref_img is None:
            rmask = r_sat = None  # ignore Step-2 Reference state left from a Dual run
        tar_ov, ref_ov, tiff_path, q_df, q_csv, tgt_on, ref_on, ratio_img = build_roi_and_quantify(
            tgt_img, ref_img, masks, x0, y0, x1, y1, rin, rout, rmino,
            tmask, rmask, tchan, rchan, pw, ph,
            bg_en, bg_mode, bg_r, dark_pct, nm_en, nm_m, man_t, man_r, eps,
            dark_region=dark_region, t_sat=t_sat, r_sat=r_sat,
        )
        return tar_ov, ref_ov, tiff_path, q_df, q_csv, tgt_on, ref_on, ratio_img, q_df

    run_roi_btn.click(
        fn=_on_build,
        inputs=[
            tgt, components['ref'], masks_state, roi_x0, roi_y0, roi_x1, roi_y1,
            rad_in, rad_out, rad_min_obj,
            tgt_mask_state, ref_mask_state, tgt_chan, ref_chan, px_w, px_h,
            pp_bg_enable, pp_bg_mode, pp_bg_radius, pp_dark_pct, pp_norm_enable, pp_norm_method,
            bak_tar, bak_ref, ratio_eps, pp_dark_region,
            components['tgt_sat_state'], components['ref_sat_state'], mode,
        ],
        outputs=[
            roi_tar_overlay, roi_ref_overlay, roi_tiff, roi_table, roi_csv,
            roi_tgt_on_and_img, roi_ref_on_and_img, roi_ratio_img, roi_quant_df_state,
        ],
    )
