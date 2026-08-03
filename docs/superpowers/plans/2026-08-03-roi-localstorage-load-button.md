# ROI Rectangle localStorage Load-Button Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Stop the "Adv. ROI Rectangle Quantify" section's saved rectangle (`roi_x0..roi_y1`) from being silently destroyed in localStorage on every image upload, and replace automatic restore with an explicit "Load Saved ROI" button so the user controls when a saved rectangle is reapplied.

**Architecture:** Two independent code changes in the existing localStorage-persistence machinery: (1) remove `roi_x0..roi_y1` from the generic page-load auto-restore and generic auto-save-on-`.change()` wiring in `dualcellquant/ui.py`, since that auto-save path is what currently overwrites the saved rectangle with `0` whenever `_on_image_swap` resets the visible boxes; (2) add explicit save points (rectangle click, manual number entry, Clear ROI) and a new "Load Saved ROI" button in `dualcellquant/ui_callbacks_roi.py`, using the same read-modify-write localStorage pattern already used elsewhere in the codebase.

**Tech Stack:** Python, Gradio (`gr.Blocks`, `.click()`/`.select()`/`.input()`/`.then()`, `js=` client-side callbacks), no pytest — standalone `assert`+`print` scripts under `test/`.

## Global Constraints

- No pytest in this repo — tests are standalone scripts under `test/`, run directly with `python test/<name>.py` (see `test/test_roi_callbacks.py` for the existing style used by this feature).
- `dualcellquant/ui_callbacks_roi.py` is documented as a modifiable, feature-scoped module (see its module docstring) — safe to extend freely.
- `dualcellquant/ui_callbacks_stepbystep.py` is treated as stable — do not touch it for this change.
- localStorage key is `SETTINGS_KEY = "dcq_settings_v1"`, defined once in `dualcellquant/ui.py:23`.
- Full context: `docs/superpowers/specs/2026-08-03-roi-localstorage-load-button-design.md`.

---

## Task 1: Stop auto-restore and auto-persist for `roi_x0..roi_y1`

**Files:**
- Modify: `dualcellquant/ui.py:424-532` (the "Persist settings (Step-by-Step tab)" `demo.load` block)
- Modify: `dualcellquant/ui.py:554-564` (the `_persist_change` wiring loop)
- Test: `test/test_roi_callbacks.py` (regression check only, no new cases needed)

**Interfaces:**
- Consumes: nothing new — this task only removes four `roi_x0/roi_y0/roi_x1/roi_y1` references from two existing blocks.
- Produces: `roi_x0..roi_y1` are no longer touched by `demo.load` (page load) or by the generic `.change()`-triggered `_persist_change` loop. `reset_settings.click(...)` (`ui.py:594-631`) is untouched and keeps resetting/clearing them — do not modify it.

- [ ] **Step 1: Remove `roi_x0..roi_y1` from the `demo.load` outputs list**

In `dualcellquant/ui.py`, find the `demo.load(...)` call whose `outputs=[...]` ends with `label_scale, roi_x0, roi_y0, roi_x1, roi_y1,` (around line 439-440). Remove the `roi_x0, roi_y0, roi_x1, roi_y1,` line so it ends with `label_scale,`:

```python
                        ratio_eps,
                        label_scale,
                    ],
```

- [ ] **Step 2: Remove `roi_x0..roi_y1` from the JS default dict in that same `demo.load`**

In the same `js=f"""..."""` block, find `label_scale: {float(LABEL_SCALE)}, roi_x0: 0, roi_y0: 0, roi_x1: 0, roi_y1: 0,` (around line 456-457) and drop the `roi_x0: 0, roi_y0: 0, roi_x1: 0, roi_y1: 0,` part:

```python
                                label_scale: {float(LABEL_SCALE)},
                            }};
```

- [ ] **Step 3: Remove `roi_x0..roi_y1` from the JS success-path return array in that `demo.load`**

Find `s.label_scale, s.roi_x0, s.roi_y0, s.roi_x1, s.roi_y1,` (around line 511-512) and drop the `s.roi_x0, s.roi_y0, s.roi_x1, s.roi_y1,` part:

```python
                                s.label_scale,
                            ];
```

- [ ] **Step 4: Remove the trailing `0, 0, 0, 0,` from the JS catch-path return array in that `demo.load`**

Find the `catch (e) { ... return [...] }` fallback array (around line 516-528), which currently ends:

```python
                                {float(LABEL_SCALE)},
                                0, 0, 0, 0,
                            ];
```

Change it to end with just `{float(LABEL_SCALE)},`:

```python
                                {float(LABEL_SCALE)},
                            ];
```

- [ ] **Step 5: Remove `roi_x0..roi_y1` from the `_persist_change` auto-save loop**

Find the `for comp, key in [...]: _persist_change(comp, key)` loop (around line 554-564). Delete this line from the list:

```python
                    (roi_x0, 'roi_x0'), (roi_y0, 'roi_y0'), (roi_x1, 'roi_x1'), (roi_y1, 'roi_y1'),
```

- [ ] **Step 6: Verify with a grep that only the intended references remain**

Run: `grep -n "roi_x0\|roi_y0\|roi_x1\|roi_y1" dualcellquant/ui.py`

Expected: matches only at the `gr.Number(...)` definitions, the `roi_components` dict entry, and the two `reset_settings.click(...)` spots (outputs list and JS return array). No matches inside the `demo.load(...)` block or the `_persist_change` loop.

- [ ] **Step 7: Run the existing ROI callback test suite to confirm no regression**

Run: `python test/test_roi_callbacks.py`
Expected: `All ROI callback logic tests passed` (this file doesn't touch `ui.py`, so it should be unaffected — this step just confirms Task 1 didn't break imports/logic elsewhere).

- [ ] **Step 8: Commit**

```bash
git add dualcellquant/ui.py
git commit -m "fix: stop auto-restore/auto-persist from clobbering saved ROI rectangle

demo.load restored roi_x0..roi_y1 at page load, but the generic
_persist_change .change() listener re-saved every subsequent reset
(including the 0,0,0,0 that _on_image_swap sets on every image
upload) straight back into localStorage, destroying the saved
rectangle. Both paths are removed; Task 2 replaces them with
explicit, user-triggered save/load points."
```

---

## Task 2: Add explicit save points and a "Load Saved ROI" button

**Files:**
- Modify: `dualcellquant/ui.py:281` (button layout) and `dualcellquant/ui.py:298-317` (`roi_components` dict)
- Modify: `dualcellquant/ui_callbacks_roi.py:88-204` (`create_roi_callbacks`)

**Interfaces:**
- Consumes: `components['roi_load_btn']` (new `gr.Button`), `components['settings_key']` (new plain `str`, the existing `SETTINGS_KEY` constant) — both added to the `roi_components` dict passed into `create_roi_callbacks(components)`.
- Produces: no new functions exposed to other files. `_on_numbers_change(tgt_img, ref_img, masks, x0, y0, x1, y1) -> (tgt_preview, ref_preview, text)` (already defined in this file) is reused as-is for the new button's second chained step — do not change its signature.

- [ ] **Step 1: Add the "Load Saved ROI" button next to "Clear ROI" in `ui.py`**

In `dualcellquant/ui.py`, replace this line (around line 281):

```python
                            roi_clear_btn = gr.Button("Clear ROI")
```

with:

```python
                            with gr.Row():
                                roi_clear_btn = gr.Button("Clear ROI")
                                roi_load_btn = gr.Button("Load Saved ROI")
```

- [ ] **Step 2: Thread the new button and the settings key through `roi_components`**

In `dualcellquant/ui.py`, in the `roi_components = {...}` dict (around line 298-316), change:

```python
                            'roi_clear_btn': roi_clear_btn,
```

to:

```python
                            'roi_clear_btn': roi_clear_btn, 'roi_load_btn': roi_load_btn,
                            'settings_key': SETTINGS_KEY,
```

- [ ] **Step 3: Fetch the two new components at the top of `create_roi_callbacks`**

In `dualcellquant/ui_callbacks_roi.py`, change:

```python
    roi_clear_btn = components['roi_clear_btn']
```

to:

```python
    roi_clear_btn = components['roi_clear_btn']
    roi_load_btn = components['roi_load_btn']
    settings_key = components['settings_key']
```

- [ ] **Step 4: Define the shared save/load JS snippets**

In `dualcellquant/ui_callbacks_roi.py`, right after the block of `components[...]` lookups added in Step 3 (i.e. right before the `run_roi_btn = components['run_roi_btn']` section that already exists), insert:

```python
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

    _load_roi_js = f"""
    () => {{
        try {{
            const raw = localStorage.getItem('{settings_key}');
            if (raw) {{
                const s = JSON.parse(raw);
                return [s.roi_x0 ?? 0, s.roi_y0 ?? 0, s.roi_x1 ?? 0, s.roi_y1 ?? 0, null];
            }}
        }} catch (e) {{
            console.warn('Failed to load saved ROI rectangle:', e);
        }}
        return [0, 0, 0, 0, null];
    }}
    """
```

- [ ] **Step 5: Chain the save step onto the image-click rectangle handler**

In `dualcellquant/ui_callbacks_roi.py`, find:

```python
    for select_img in (roi_tgt_select_img, roi_ref_select_img):
        select_img.select(
            fn=_on_select_click,
            inputs=[tgt, ref, masks_state, roi_pending_corner_state],
            outputs=[
                roi_pending_corner_state, roi_x0, roi_y0, roi_x1, roi_y1,
                roi_tgt_select_img, roi_ref_select_img, roi_selected_labels_text,
            ],
        )
```

Change the trailing `)` to chain a save step:

```python
    for select_img in (roi_tgt_select_img, roi_ref_select_img):
        select_img.select(
            fn=_on_select_click,
            inputs=[tgt, ref, masks_state, roi_pending_corner_state],
            outputs=[
                roi_pending_corner_state, roi_x0, roi_y0, roi_x1, roi_y1,
                roi_tgt_select_img, roi_ref_select_img, roi_selected_labels_text,
            ],
        ).then(
            fn=None,
            inputs=[roi_x0, roi_y0, roi_x1, roi_y1],
            outputs=[],
            js=_save_roi_js,
        )
```

- [ ] **Step 6: Chain the save step onto manual Number-box edits**

In the same file, find:

```python
    for comp in (roi_x0, roi_y0, roi_x1, roi_y1):
        comp.input(
            fn=_on_numbers_change,
            inputs=[tgt, ref, masks_state, roi_x0, roi_y0, roi_x1, roi_y1],
            outputs=[roi_tgt_select_img, roi_ref_select_img, roi_selected_labels_text],
        )
```

Change it to:

```python
    for comp in (roi_x0, roi_y0, roi_x1, roi_y1):
        comp.input(
            fn=_on_numbers_change,
            inputs=[tgt, ref, masks_state, roi_x0, roi_y0, roi_x1, roi_y1],
            outputs=[roi_tgt_select_img, roi_ref_select_img, roi_selected_labels_text],
        ).then(
            fn=None,
            inputs=[roi_x0, roi_y0, roi_x1, roi_y1],
            outputs=[],
            js=_save_roi_js,
        )
```

- [ ] **Step 7: Chain the save step onto "Clear ROI" and add the "Load Saved ROI" wiring**

In the same file, find:

```python
    roi_clear_btn.click(
        fn=_on_clear,
        inputs=[tgt, ref],
        outputs=[
            roi_x0, roi_y0, roi_x1, roi_y1,
            roi_tgt_select_img, roi_ref_select_img, roi_selected_labels_text, roi_pending_corner_state,
        ],
    )
```

Change it to:

```python
    roi_clear_btn.click(
        fn=_on_clear,
        inputs=[tgt, ref],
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

    # "Load Saved ROI": pull roi_x0..y1 back out of localStorage on demand
    # (rather than automatically on page load / image upload) so the user
    # decides when a saved rectangle should apply to the currently loaded
    # image. Discards any in-progress pending corner click.
    roi_load_btn.click(
        fn=None,
        inputs=[],
        outputs=[roi_x0, roi_y0, roi_x1, roi_y1, roi_pending_corner_state],
        js=_load_roi_js,
    ).then(
        fn=_on_numbers_change,
        inputs=[tgt, ref, masks_state, roi_x0, roi_y0, roi_x1, roi_y1],
        outputs=[roi_tgt_select_img, roi_ref_select_img, roi_selected_labels_text],
    )
```

- [ ] **Step 8: Smoke-test that the UI still builds without wiring errors**

Run: `python -c "from dualcellquant.ui import build_ui; build_ui()"`
Expected: exits with no traceback (no `KeyError` on `components['roi_load_btn']`/`components['settings_key']`, no Gradio errors about mismatched inputs/outputs).

- [ ] **Step 9: Run the existing ROI callback test suite to confirm no regression**

Run: `python test/test_roi_callbacks.py`
Expected: `All ROI callback logic tests passed`.

- [ ] **Step 10: Commit**

```bash
git add dualcellquant/ui.py dualcellquant/ui_callbacks_roi.py
git commit -m "feat: add explicit Load Saved ROI button for the ROI rectangle

Saving roi_x0..y1 now happens only at points that represent a real,
user-chosen rectangle (click, manual entry, Clear), not as a generic
side effect of every value change. A new 'Load Saved ROI' button
pulls the last-saved rectangle back from localStorage on demand,
replacing the automatic (and previously broken) restore-on-page-load
behavior."
```

---

## Task 3: Manual browser verification

**Files:** none (verification only; fix-forward into Task 1/2 files if something fails, then re-run this task)

**Interfaces:**
- Consumes: the running app (`python -c "from dualcellquant.ui import build_ui; build_ui().queue().launch()"` or the project's normal launch command).
- Produces: confirmation that the four-step scenario from the design spec's Testing section works end-to-end.

- [ ] **Step 1: Launch the app**

Run the project's normal launch entry point (`python app.py`, or `python -c "from dualcellquant.ui import build_ui; build_ui().queue().launch()"` if there's no separate entry script — check `dualcellquant/ui.py:1035-1037` for the exact invocation used by `if __name__ == "__main__":`). Open it in a browser.

- [ ] **Step 2: Select a rectangle and confirm it's saved**

Upload a Target and Reference image, run segmentation (Step 3) so masks exist, then click twice on either image in the "Adv. ROI Rectangle Quantify" section to draw a rectangle. Confirm the X0/Y0/X1/Y1 boxes update and the preview shows the rectangle. Open browser dev tools → Application → Local Storage, and confirm `dcq_settings_v1` contains non-zero `roi_x0`/`roi_y0`/`roi_x1`/`roi_y1`.

- [ ] **Step 3: Confirm page reload does NOT auto-restore, and image re-upload resets to 0**

Reload the page. Confirm the X0/Y0/X1/Y1 boxes read `0` (no auto-restore — this is the intended new behavior). Re-upload a Target image. Confirm the boxes still read `0` (unchanged from `_on_image_swap`'s existing reset behavior) and, in dev tools, that `dcq_settings_v1.roi_x0` etc. in localStorage are **still the non-zero values from Step 2** (i.e. the upload did not clobber storage — this is the bug fix).

- [ ] **Step 4: Confirm "Load Saved ROI" restores the rectangle**

Click "Load Saved ROI". Confirm the X0/Y0/X1/Y1 boxes now show the values saved in Step 2, and (once masks exist for the currently loaded image) the preview redraws with the rectangle and highlighted cells.

- [ ] **Step 5: Confirm "Clear ROI" persists the clear**

Click "Clear ROI" (boxes go to 0). Reload the page, then click "Load Saved ROI" again. Confirm it now loads `0, 0, 0, 0` — the clear was itself saved to localStorage in Task 2 Step 7.

- [ ] **Step 6: Report result**

If all five checks pass, mark this task complete. If any check fails, note which step failed and what was observed, then treat it as a bug in Task 1 or Task 2 — fix the relevant file, re-run `python test/test_roi_callbacks.py`, and repeat this task from Step 1.
