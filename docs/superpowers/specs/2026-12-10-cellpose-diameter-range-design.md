# Cellpose diameter slider: raise the cap, fix the "auto" label

## Why

Zoomed-in images, where one cell fills most of the field, are not segmented.
Test image `test/FKBP12/first11 row_C001Z001.tif` (512×512, membrane stain, two
elongated cells of roughly 250–300 px equivalent diameter):

| diameter | result |
|---|---|
| 0 | 2 tiny fragments (204 / 103 px) |
| 100, 200 | ≤1 fragment |
| 250 | over-split into 4 |
| **300** | **both cells correct** |
| 400 | both cells, upper outline slightly rough |
| 600 | merged into 1 |

The needed value is just past the UI's 200 cap. Cellpose itself has no cap:
in v4 (`cpdino`) `diameter` only sets `rescale = 30 / diameter`.

The label "0=auto" is also wrong. Cellpose v4 has no size model, so
`diameter=None` means "no rescaling", not auto-estimation.

## Goals

- Let users enter diameters up to 1000 px in both the Step-by-step and the
  Radial-profile (quick) segmentation panels.
- Make the label say what 0 actually does.

## Non-goals

- Real automatic diameter estimation. This was considered as option C and deferred.
- Changing how `core.run_segmentation` maps diameter to Cellpose. The mapping
  `0 → None` stays.
- The default value stays 0, so existing saved settings and presets behave the same.

## Approaches

- **A (chosen):** raise the slider max from 200 to 1000 (step 1) and relabel.
  This is the smallest change, and the slider's number box still allows typing exact values.
- B: replace the slider with a number input. This removes the cap but loses the drag-to-explore feel.
- C: A plus auto-estimation by trying several diameters. The 250 vs 300 results
  show that choosing the "best" one is not trivial, so it is deferred.

## Design

- `dualcellquant/ui.py:183`: `gr.Slider(0, 1000, value=0, step=1, label="Diameter (px, 0=no rescale)")`
- `dualcellquant/ui.py:709`: same, for `diameter_q`.
- `test/cellpose_app.py:107`: same, for consistency.
- `README.md:133`: update the label text, and add one line explaining that
  diameter rescales the image so cells appear about 30 px wide, and that large or
  zoomed-in cells need their approximate pixel diameter entered.
- `bkp/` is a backup and is left untouched.

Left to the builder: exact README wording.
