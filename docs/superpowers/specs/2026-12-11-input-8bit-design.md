# Force image inputs to 8-bit RGB

## Why
A 16-bit grayscale TIF (I;16, 0–65535) shows black and analyses as nearly all 255:
`gr.Image(image_mode="RGB")` converts with PIL `convert("RGB")`, which clips (not scales)
values above 255, and browsers cannot preview TIFF. The user assumed inputs were forced to
8-bit (their saturation limit is 255) and wants exactly that.

## Decision (user)
Approach A: scale by bit depth, the same for every image — 0–65535 → 0–255 (value × 255 / 65535,
rounded). 65535 → 255, so "255 = saturated" keeps its meaning. Rejected: per-image min–max
stretch (B) — breaks comparability and the saturation check.

## Design (Claude's calls)
- The four image inputs (`tgt`, `ref`, `tgt_quick`, `ref_quick`) stop converting on their own
  (`image_mode=None`) and save as lossless PNG (`format="png"`; Gradio's default WebP is lossy).
- A backend `.change` handler on each input converts the value to 8-bit RGB and writes it back,
  so the analysis and the on-screen preview both see the 8-bit image (fixes the black TIFF
  preview). If the value is already 8-bit RGB it returns a no-op update (no change loop).
- Conversion `to_8bit_rgb(img) -> PIL.Image | None` (None = already 8-bit RGB, nothing to do):
  - 16-bit / 32-bit integer modes (`I;16*`, `I`): × 255 / 65535, clip 0–255, round → gray → RGB.
  - Float (`F`): if max ≤ 1 → × 255, else × 255 / 65535; clip, round → RGB.
  - Other 8-bit modes (`L`, `P`, `LA`, `RGBA`, `CMYK`…): `convert("RGB")` (alpha dropped).
- 8-bit images analyse exactly as before. No change to quantification code or tables.

## Non-goals
Multi-page TIF stacks, 48-bit RGB TIFs, a user-selectable scaling.
