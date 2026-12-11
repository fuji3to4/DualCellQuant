# Single / Dual mode switch — design

Date: 2026-12-11

## Intent

DualCellQuant assumes two images (Target + Reference). The same pipeline —
Cellpose segmentation → mask → integrate & quantify → radial mask → radial
profile — is equally meaningful for a single fluorescence image. The user wants
to pick **Single** or **Dual** with a radio button at the top of the page and
analyze one image without supplying a Reference.

A "Single image" tab existed once (81a4e6b, Sep 2025) and was removed
(055ea46, Oct 2025); the reason is not remembered, likely the duplicated UI got
out of hand. This design avoids duplication: one UI, one set of functions, with
the Reference made optional.

## Goals

- A mode radio (`Single` / `Dual`) at the top of the page, above the tabs,
  applying to both the Step-by-Step and Radial Profile tabs.
- In Single mode, everything Reference-related is hidden and the pipeline runs
  on the Target image alone.
- Library functions accept `reference_img=None` (and `ref_mask=None`) and then
  skip Reference and ratio computations entirely — no duplicated Target passed
  as Reference.
- Dual mode behaves exactly as today (same outputs, same CSV columns).

## Non-goals

- A separate Single tab or duplicated callbacks.
- Removing Peak Difference code (it stays for Dual; just hidden in Single).
- More than two channels.

## Anti-goals

- Faking Single by passing Target as Reference (approach B, rejected).
- Changing Dual-mode results or column names in any way.

## Approaches considered

- **A. Optional Reference (chosen).** Functions accept `ref=None`; when None
  they skip Reference/ratio work, the Target mask is the final mask, and tables
  contain Target columns only. Wider change but clean outputs and honest APIs.
- **B. Pass Target as Reference internally**, force ref mask mode `none`, strip
  ratio/reference columns afterwards. Small change, but doubles computation,
  keeps `ref` mandatory, and scatters column-stripping logic. Rejected.
- **C. Separate Single tab.** The approach tried and abandoned in 2025;
  duplicates UI and callbacks. Rejected.

## Behaviour

### Mode radio

- `gr.Radio(["Single", "Dual"], value="Dual", label="Mode")` placed above
  `gr.Tabs()` in `ui.py`.
- Persisted in localStorage under the existing `SETTINGS_KEY` mechanism
  (key `mode`), restored on load like other settings. Default `Dual`.
  "Reset All Parameters" resets it to `Dual`. Settings are loaded/saved by JS
  lists repeated per tab (page load, tab switch, reset); the radio must be
  added to every one of them.
- The mode is passed as an input to every pipeline callback. **In Single mode a
  callback treats the Reference as `None` even if an image was uploaded
  earlier** — the backend never reads a hidden Reference.
- Switching mode toggles component visibility only; it does not clear inputs.
  Outputs from a run in the other mode stay until the next run (builder's call
  whether to clear them; clearing is fine).

### Hidden in Single mode (both tabs)

- Reference image input (`ref`, `ref_quick`).
- "Segment on" radio (segmentation always on Target); a stored
  `seg_source="reference"` is ignored in Single.
- Reference mask settings column (channel, masking mode, percentile, min obj,
  saturation limit).
- Reference outputs: reference mask overlay/TIFF/mean text, Integrate Reference
  overlay + mean text, "Reference on AND mask" image, Radial Reference overlay +
  mean text, ROI reference select/overlay/on-mask images.
- Ratio: ratio image, `ratio_eps` / `ratio_eps_q`, `profile_show_ratio(_q)`.
- `bak_ref` / `bak_ref_q`.
- Peak Difference sections (Step-by-Step section 6 and the Radial Profile tab's
  Peak Difference panel).
- Button/heading labels that say "Target & Reference" / "AND mask" should read
  sensibly in Single (e.g. "2. Apply Target mask", "Target on mask"). Exact
  wording is the builder's call.

### Library changes (`reference_img=None` path)

- `core.run_segmentation`: `reference_img=None` → segment on Target, skip the
  size-match check. The relabel callback (`_relabel_cb`) likewise uses Target
  in Single.
- `core.apply_mask`: unchanged (already per-image). Callbacks simply skip the
  Reference call in Single.
- `core.build_selection_mask`: `ref_mask=None` → base mask is `tgt_mask`.
- `core.integrate_and_quantify`: `reference_img=None`, `ref_mask=None` allowed
  (only together). Then: no Reference preprocessing, base mask = `tgt_mask`,
  rows omit every `*_reference_*` and `*ratio*` column; `overlay_ref`,
  `ref_on_and`, `ratio_overlay` are returned as `None` (return tuple shape
  unchanged so callers keep unpacking 8 values).
- Column names in Single keep the Dual names for the columns that remain
  (`area_and_px`, `mean_target_on_mask`, …) so downstream scripts work on both.
- `radial.py` — `_radial_profile_analysis_impl`, `radial_profile_analysis(_px)`,
  `radial_profile_single`, `radial_profile_all_cells`: `reference_img=None`
  → Target-only profile; Reference/ratio columns omitted from DataFrames/CSV;
  plots draw the Target curve only.
- `visualization.plot_radial_profile_with_peaks` (multi-cell grid): drop the
  Reference and ratio curves when there is no Reference data.
- Radial profile cache (`params_equal` / `prof_cache_params_state`): include
  the mode in the cache key (or clear on mode change) so a cached profile from
  the other mode is never served.
- `compute_radial_peak_difference`: not called in Single; no change needed.
- Saturation exclusion: `saturation_union(t_sat, None)` already returns the
  Target mask — reuse.
- Dark-background estimation (`compute_dark_background`) is skipped for the
  Reference in Single.
- ROI rectangle quantify (`ui_callbacks_roi.py`): `recompute_roi_preview` and
  the quantify path must accept `ref_img=None` (today they early-return when
  `ref_img is None`) and return `None` for the reference preview.
- Radial Profile tab full pipeline: the "upload both images" check becomes
  "upload target image" in Single; Step 2 skips the reference mask.

### Docs

- README: replace the stale "Single image tab" description with the mode radio.

## Testing

- Unit tests for each library function with `reference_img=None`: no reference
  or ratio columns, Target values identical to a Dual run on the same Target
  whose baseline uses an all-true `ref_mask` and no Reference saturation
  (otherwise the AND mask legitimately differs).
- Regression: Dual-mode outputs and column lists unchanged (existing tests).
- UI wiring test (`test/test_ui_event_wiring.py` style): mode radio exists,
  callbacks receive it, visibility toggles the listed components.
- Manual check in the browser for both modes on the example images.

## Left to the builder

- How the mode value threads into callbacks (extra input vs. wrapper).
- Exact visibility-toggle wiring and label wording.
- Whether switching mode clears stale outputs.
- Test file layout.
