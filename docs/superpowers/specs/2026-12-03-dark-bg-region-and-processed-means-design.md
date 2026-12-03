# Dark-BG region, processed mean display, visibility-toggle fix — design

Date: 2026-12-03. Builds on `2026-12-03-mask-mean-intensity-display-design.md` (merged).

## Intent / why
- The mean in/outside display should show what the user's processing does: from step 3
  on, show means *after* background correction and normalization, not raw values.
- The user wants the dark_subtract background to be computed from a chosen region
  (whole image / outside Cellpose cells / inside Cellpose cells).
- Bug: on first page load all BG-method-dependent controls are shown; they only narrow
  once the user changes the dropdown.

## Change 1 — mean display
- All steps: drop "(raw)". Text: `Mean — in mask: {in} / outside: {out}` (`.6g`, `n/a` for empty).
- Steps 1–2: unchanged values (no processing at that stage).
- Steps 3–4: means from the native-scale array after background correction + normalization,
  with exactly the quantification settings (BG method, radius, dark %, BG region, manual
  values, normalization). Masks unchanged (step 3 AND, step 4 radial AND selection).
- Computed in the callback by re-running the same preprocessing (accepted duplicate cost);
  `integrate_and_quantify` return values must not change.

## Change 2 — dark BG region (Step-by-step tab)
- New radio under "Dark percentile (%)": `Whole image` (default) / `Outside Cellpose cells`
  / `Inside Cellpose cells`. Shown only when BG method is `dark_subtract`.
- Background = mean of pixels ≤ p-th percentile *within the region* (p stays 0–50%).
- Region mask = Cellpose labels > 0 from `masks_state` (inside) or its complement (outside).
  ROI uses the full `masks_state`, not the rectangle-filtered masks.
- Same region for both the shown value (`compute_dark_background` → Target/Reference
  background boxes) and the actual subtraction (`background_correction`).
- Empty region or no masks yet → whole image.
- Applies to Step-by-step steps 3, 4, Profile, ROI. Radial Profile tab and Quick tabs keep
  whole-image behaviour.
- Persisted in localStorage with the other settings (load, save, reset).

## Change 3 — visibility toggle bug
- On page load, after settings restore, and after Reset, only controls relevant to the
  current mode are visible, for: BG method (rolling radius / dark % / BG region / BG number
  boxes), Masking mode → Percentile slider (target & reference), Radial Profile tab BG method.
- Root cause to be confirmed in the browser before fixing (hypothesis: components are created
  visible and toggles only run on `.change`, which does not run for the initial/restored value).

## Approaches considered (Change 2)
1. **(Chosen)** Add an optional region-mask keyword to `background_correction`,
   `preprocess_for_processing`, `compute_dark_background`, threaded through
   `integrate_and_quantify` and the radial/profile functions; default None = whole image,
   so other callers are unchanged.
2. Precompute the value in callbacks and pass it as `manual` — rejected: manual subtracts one
   value from all RGB channels and from the 0–1 visualization array, changing overlays.

## Non-goals
- No change to the dark % range; no region option in Radial Profile / Quick tabs.
- No change to quantification when region = Whole image.

## Left to the builder
- Exact keyword name; how ROI callbacks obtain `masks_state`.
- The visibility fix mechanism, once the root cause is confirmed (note the Gradio quirk in
  `test/test_ui_event_wiring.py`: backend `.then()` after a JS-only dep never fires).

## Tests
- Region background value per region; None == current behaviour; empty region → whole.
- Wiring: new radio is an input of the step 3/4/profile/ROI callbacks; mean Markdown labels.
- Browser: correct controls visible on first load and after reload with saved settings.
- Real image: outside region makes step 3 "outside" mean near 0.
