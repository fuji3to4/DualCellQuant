# ROI Rectangle localStorage: explicit "Load Saved ROI" button

## Problem

`roi_x0..roi_y1` (Adv. ROI Rectangle Quantify section) are meant to survive
across browser sessions via localStorage, same as every other Step-by-Step
setting. In practice the saved rectangle is never usable on a later visit:

1. `demo.load` restores `roi_x0..roi_y1` from localStorage on page load
   (`ui.py:424-532`).
2. Target/Reference images are never persisted, so the user re-uploads them
   every session. That upload fires `tgt.change`/`ref.change`, which runs
   `_on_image_swap` (`ui_callbacks_roi.py:185-204`) and resets
   `roi_x0..roi_y1` to `0` — this was added in `bae3d36` specifically to stop
   a stale pending-corner-click from combining with a click on the new image.
3. Because `roi_x0..roi_y1` are also wired into the generic auto-persist loop
   (`ui.py:562`, bound to `.change()`), that reset-to-0 is itself immediately
   written back to localStorage. The previously saved rectangle is destroyed,
   not just hidden — every subsequent session sees `0` too.

Separately, even if step 3 didn't happen, silently reapplying an old
rectangle to a newly uploaded image of a completely different size would be
confusing, since the coordinates have no relationship to the new image's
content.

## Approach

Replace automatic restore with an explicit **"Load Saved ROI"** button. The
user decides when a saved rectangle should apply to the currently loaded
image, instead of it being silently reapplied (or silently destroyed).

Rejected alternative: just stop `_on_image_swap` from zeroing the
coordinates. Smaller diff, but reintroduces the "totally different image
silently keeps the old rectangle" problem this change is meant to avoid.

## Design

### Stop auto-persisting incidental resets

`roi_x0..roi_y1` are removed from the generic `_persist_change` loop
(`ui.py:562`) so that `.change()` alone no longer writes to localStorage.
Saving becomes explicit, triggered only at points that represent a real,
user-intended rectangle:

- Completion of a two-click rectangle on either image (end of
  `_on_select_click` in `ui_callbacks_roi.py`)
- Manual edit of any of the four Number boxes (the existing `.input()`
  binding used today for `_on_numbers_change`)
- `roi_clear_btn` click (persists `0,0,0,0` — an explicit clear should stick
  next session too)

Each of these gets a chained `.then(fn=None, inputs=[roi_x0, roi_y0, roi_x1,
roi_y1], outputs=[], js=...)` step that writes all four keys into the
existing `SETTINGS_KEY` object in one shot (read-modify-write, same pattern
`_persist_change` already uses). One shared JS snippet, reused at all three
binding points.

`_on_image_swap` is unchanged: it still resets the visible `roi_x0..roi_y1`
to `0` on every Target/Reference change. It just no longer has a path to
localStorage, so the previously saved rectangle survives underneath.

### "Load Saved ROI" button

New `gr.Button("Load Saved ROI")` placed next to the existing `roi_clear_btn`
(`ui.py:281`). Click handler, two chained steps:

1. `fn=None, outputs=[roi_x0, roi_y0, roi_x1, roi_y1, roi_pending_corner_state], js=...`
   — reads `SETTINGS_KEY` from localStorage, returns `roi_x0..roi_y1` (default
   `0` if missing/unparseable) and `None` for the pending-corner state, so any
   in-progress click is discarded when a saved rectangle is loaded.
2. `.then(fn=_on_numbers_change, inputs=[tgt, ref, masks_state, roi_x0, roi_y0, roi_x1, roi_y1], outputs=[roi_tgt_select_img, roi_ref_select_img, roi_selected_labels_text])`
   — reuses the existing handler to redraw the rectangle/highlighted cells
   preview against whatever image is currently loaded and recompute the
   selected-cells text. If masks aren't computed yet (segmentation not run
   for this image), this safely no-ops to "Selected cells: (none)", same as
   it does today for manual number entry before segmentation.

### Remove `roi_x0..roi_y1` from `demo.load` auto-restore

The "Persist settings (Step-by-Step tab)" `demo.load` block (`ui.py:424-532`)
drops `roi_x0, roi_y0, roi_x1, roi_y1` from both its `outputs` list and its
JS default dict / return arrays. Restoring them at page load is pointless
now (no image is loaded yet, and any later image upload resets the display
regardless) and would be a second, redundant restore path alongside the new
button.

### Unchanged

- `reset_settings` keeps `roi_x0..roi_y1` in its outputs and continues to
  clear them (both UI and localStorage) — it's an explicit "wipe everything"
  action, consistent with clearing the ROI rectangle too.
- `_on_image_swap`'s reset-to-0 behavior (the `bae3d36` fix it exists for).
- `build_roi_and_quantify`, `select_masks_in_rect`, `recompute_roi_preview` —
  no backend logic changes.

## Testing

`test/test_roi_callbacks.py` covers the pure Python functions
(`recompute_roi_preview`, `build_roi_and_quantify`) already and needs no
changes — this feature is UI wiring plus JS, which that file doesn't
exercise.

Manual verification in the browser after implementation:

1. Select a rectangle (click twice); confirm `dcq_settings_v1.roi_x0` etc.
   in browser localStorage now hold the selected coordinates. Reload the
   page (no image re-upload yet) and confirm the Number boxes read `0` —
   auto-restore on page load is gone, so this is expected.
2. Re-upload the same/any image; confirm `roi_x0..roi_y1` reset to 0 in the
   UI.
3. Click "Load Saved ROI"; confirm the previously saved rectangle reappears
   in the Number boxes and the preview redraws with the rectangle/highlighted
   cells (once masks exist).
4. Click "Clear ROI", reload the page, click "Load Saved ROI" again; confirm
   it now loads `0,0,0,0` (the clear was persisted).
