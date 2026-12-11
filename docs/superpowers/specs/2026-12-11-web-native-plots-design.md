# Web-native plots (histograms + radial profiles)

## Why
DualCellQuant runs in the browser, but its charts are matplotlib PNGs. They look out of
place and can't be hovered. The user wants browser-rendered charts. Offline use is not a
concern: the tool already needs a network backend.

## Goals
1. The per-table column histograms (just built, branch `feature/table-histograms`) render
   with Gradio's native `gr.BarPlot` instead of matplotlib.
2. The radial profile result is shown on screen as native `gr.LinePlot` charts with a
   cell selector, in both the Step-by-Step tab and the Radial Profile tab:
   - pick one cell → that cell's curves;
   - pick **All** → every cell overlaid (the user asked for this explicitly).

## Non-goals / anti-goals
- No Chart.js / Recharts / custom Gradio components; no hand-written chart JS.
- Do not change any computed numbers, tables or CSVs.
- Do not remove the matplotlib figure: it stays available as an image for papers
  (it has SEM error bars and peak markers that `gr.LinePlot` cannot draw).
- No new `mode.change` handler (test_single_mode_ui Test 11 expects exactly one).
- Gradio 5.50 rules: no backend `.then()` after a JS-only dep; no `gr.State` in outputs of
  a JS-only dep. All new handlers are backend functions.

## Approaches considered
- **Chart.js via injected JS** — flexible, but hand-written JS wiring has been this app's
  most fragile area. Rejected.
- **Recharts** — React; Gradio's frontend is Svelte, so it needs a custom component build.
  Rejected.
- **Gradio native `gr.BarPlot` / `gr.LinePlot`** (picked by the user) — rendered in the
  browser, hover tooltips, no extra library. Limits: no error bars, no second y-axis,
  no vertical guide lines, one chart per component.

For the radial profile the user picked: cell dropdown, one chart per view, plus an
**All** overlay; the PNG grid is kept as a figure.

## Design

### Part 1 — histograms → `gr.BarPlot`
- Each histogram slot's `gr.Plot` becomes a `gr.BarPlot`. Slots, "+", ✕, dropdowns and the
  stale-value handling stay exactly as they are.
- Bins are computed in Python with the existing rule (NumPy `"auto"` edges, capped at
  200 bins, NaN/inf dropped). The chart gets the raw finite values and bins them with
  that bin width (`x_bin`); the y axis starts at 0.
- x title = column name, y title = `Cells`, chart title = `<column> (n=<count>)`.
- Empty/missing column → an empty chart (no error).

### Part 2 — radial profile → `gr.LinePlot`
- Data source: the **SG-applied profile table** (`profile_table_sg` / `profile_table_q_sg`),
  so the curves follow the SG window/poly settings. The first Step-by-Step run fills only
  the RAW table (SG stays empty until "Changed label, update profile"), so the panel
  listens to `.change` of **both** the RAW and SG tables and uses SG when it has rows,
  otherwise RAW. Existing callbacks stay untouched. The hidden, deprecated
  `prof_smoothing` moving average is ignored.
  Columns used: `label`, `center_pct`, `mean_target`, `mean_reference` (Dual) and the
  ratio column (Dual).
- Controls: a **Cell** dropdown with `All` first, then each label. Default `All`. When the
  table changes, choices refresh; a selected cell that no longer exists falls back to `All`.
- Charts (x = `center_pct` (%), hover shows values):
  | View | Chart 1 | Chart 2 | Chart 3 |
  |---|---|---|---|
  | one cell, Dual | Intensity: Target + Reference lines | T/R ratio | — |
  | one cell, Single | Intensity: Target line | hidden | — |
  | All, Dual | Target, one line per cell | Reference, one line per cell | T/R ratio, one line per cell |
  | All, Single | Target, one line per cell | hidden | hidden |
  Single vs Dual is read from the table's columns (Reference column missing or all-NaN →
  Single), not from the mode radio.
- No cap on the number of cells in All; the plan includes a quick check with ~100 cells.
- The ratio chart also respects the existing "Show T/R ratio curve" checkbox, live: a new
  backend `.change` handler on the checkbox shows/hides the ratio chart without re-running.
- The existing matplotlib grid image (`profile_plot`, `profile_plot_q`) is kept but moved
  into a collapsed accordion labelled like "Figure (PNG, with error bars & peaks)". The
  callbacks that fill it are unchanged. "Show error bars" applies only to that figure.

## Calls made by Claude (check these)
- All view splits Target / Reference / ratio into separate charts (2N lines in one chart
  would be unreadable).
- Curves come from the SG table, not RAW.
- PNG figure kept in a collapsed accordion rather than as a file download (no callback
  changes; `gr.Image` already has a download button).
- Curves fall back to the RAW table when the SG table is empty (first run).
- The ratio checkbox toggles the ratio chart live.
- Histogram binning: Python computes the bin width (NumPy `"auto"` + 200-bin cap) and
  passes it as `gr.BarPlot`'s `x_bin` over the raw values (bars from precomputed counts
  at bin centres rendered as hairlines on the numeric axis).

## Left to the builder
- Exact component layout/heights, line colours. Histogram x axis: numeric values binned
  by the chart (not strings, so bars keep numeric order).
- Whether the radial panel is a reusable builder (recommended: one builder for both tabs,
  like `build_histogram_panel`).
- Order of work: Part 1 first on `feature/table-histograms`; Part 2 may follow on the
  same branch.
