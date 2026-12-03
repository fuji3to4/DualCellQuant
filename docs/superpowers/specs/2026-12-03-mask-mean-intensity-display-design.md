# Mask in/outside mean intensity display — design (small change)

Date: 2026-12-03

## Intent / why
Users want to read the mean fluorescence outside the mask (e.g. outside cells) as a
reference value. Building it as an explicit quantification step would disturb the
processing flow, so instead each Step-by-step stage shows the raw mean intensity inside
and outside that stage's mask under its overlay image. Watching how the means change as
the mask narrows (cells → channel mask → AND → radial AND) also serves as a sanity
indicator for the masks.

## Goals
- Show `Mean (raw) — in mask: X / outside: Y` under the overlays of steps 1–4.
- Values are native-scale raw intensities, before any background correction.

## Non-goals
- No region selection (whole / in mask / outside mask) for dark_subtract background.
- No change to the dark percentile range (stays 0–50%).
- No change to background correction, quantification tables or CSVs.
- ROI rectangle, Radial Profile and Quick tabs are out of scope.

## Anti-goals
- Must not change any existing quantification result or the return values of existing
  core functions (other tabs depend on them).

## Approaches considered
1. **(Chosen)** Small helper in `core.py` computing in/out means; each step's UI callback
   calls it and writes a `gr.Markdown` under the overlay(s). Localized, no ripple.
2. Add columns to the per-cell table/CSV — rejected: per-image values don't fit a
   per-cell table.
3. Extend `integrate_and_quantify` (etc.) return values — rejected: many callers
   (Radial, ROI, profile tabs) would have to change.
4. (Earlier idea, dropped by user) Region + 0–100% option for dark_subtract, reading the
   value from the background number box — rejected: it also subtracts that value, altering
   quantification.

## Design
| Step | Where | Mask | Image / channel |
|---|---|---|---|
| 1 | under Segmentation overlay | Cellpose labels > 0 | image chosen by "Segment on", Segmentation channel |
| 2 | under Target / Reference mask overlay | tgt_mask / ref_mask | Target channel / Reference channel |
| 3 | under Integrate Target / Reference overlay | AND mask (tgt_mask & ref_mask) | same |
| 4 | under Radial Target / Reference overlay | Radial AND mask | same |

- Image is read with `pil_to_numpy_native` and reduced with `extract_single_channel`.
- "outside" = all pixels not in the mask (`~mask`). Empty set → `n/a`.
- Updated when the step's button is run.
- Note for users: step 2 with Masking mode `none` gives cell-interior minus saturated
  pixels, so it yields an (approximate) outside-cells mean for both channels.

## Left to the builder
- Exact number formatting (suggest `:.4g`-ish readable format) and Markdown placement.
- How to obtain the step-4 radial AND mask inside its callback (reuse what the callback
  already has).
- Whether to clear the text on errors/reset.

## Tests
- Synthetic image + mask: in/out means correct.
- Empty mask / full mask → `n/a` on the empty side.
- RGB image: channel selection respected.
