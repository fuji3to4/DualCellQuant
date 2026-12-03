# Saturated pixels excluded from both in-mask and outside means — design (small change)

Date: 2026-12-03. Builds on the mask in/outside mean display (steps 1–4).

## Intent / why
Saturation limit is outlier handling: saturated pixels should count neither as "in mask" nor
as "outside". Today step 2 drops them from the mask (`apply_mask`: `mask_cell = region & nonsat`),
so they land in "outside" and pollute the outside mean (which users read as a background
reference). In-mask is already correct (and step 3/4 AND already drops a pixel saturated in
either channel from both channels' in-mask side).

## Behaviour
- Step 2: per channel, pixels ≥ that channel's Saturation limit are excluded from both sides.
- Steps 3–4: pixels saturated in either channel (target OR reference, as computed at step 2)
  are excluded from both sides of both channels' means.
- Step 1: unchanged (no saturation concept yet).
- Text: `Mean — in mask: {in} / outside: {out} (saturated excluded: N px)`; the parenthesis is
  omitted when N = 0.
- Unchanged: quantification tables, dark background computation, Radial Profile / Quick tabs.

## Approaches
1. **(Chosen)** One saturation helper (same rule `apply_mask` uses, which is refactored to call
   it, results identical); step 2 stores each channel's saturated-pixel mask in a `gr.State`;
   steps 3–4 read those states. Guarantees the same limit that built the masks.
2. Recompute from the current slider values in steps 3–4 — rejected: if the slider moved after
   step 2 without re-running, the masks and the exclusion would disagree.

## UI
Step 2 column order per channel: channel, Masking mode / Percentile, Remove small objects,
then a sub-heading "Outlier exclusion" with the Saturation limit slider and a short note
"≥ this: excluded from both in-mask and outside means". Title "2. Apply Masks" unchanged.
Remove small objects stays in mask settings (removed fragments are "outside").
Persistence is keyed by name, so reordering does not affect saved settings.

## Left to the builder
State names; helper signatures; exact markdown for the sub-heading/note.

## Tests
- Saturated pixels count neither in nor out; excluded count correct; "(…)" omitted at 0.
- Steps 3–4: union of both channels' saturation excluded.
- `apply_mask` output unchanged by the refactor.
- Wiring: step 2 outputs the two saturation states; steps 3/4 take them as inputs.
