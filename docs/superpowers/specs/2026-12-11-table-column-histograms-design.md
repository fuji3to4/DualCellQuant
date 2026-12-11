# Per-table column histograms — short design

Date: 2026-12-11

## Intent

Under each per-cell result table, show a histogram of one column chosen from a
dropdown, so the distribution of a measurement can be seen at a glance. A "+"
button adds another histogram so two or more columns of the **same table** can be
compared side by side (e.g. `mean_target_on_mask` vs `mean_target_whole`).

## Scope

- Tables: the three per-cell tables in the Step-by-Step tab —
  `table` (3. Integrate & Quantify), `radial_table` (4. Radial), `roi_table` (ROI).
- Non-goals: radial profile tables (rows are distance bands, not cells), peak
  difference tables, comparing columns across different tables, overlaying
  several columns in one plot.

## Approaches

- **A. Fixed slots revealed by "+" (chosen).** Up to 4 (dropdown + histogram)
  slots per table; slot 1 always shown, "+" reveals the next, ✕ hides slots 2–4.
  Static components: simple wiring, testable, no conflict with the existing
  localStorage/wiring tests. Cap of 4 — the user said 2 would already be enough.
- B. `gr.render` dynamic slots: unlimited, but re-renders everything on each
  change and keeping selections is fiddly; fragile in this app. Rejected.
- C. One plot, multi-select overlay: simplest, but columns with different units
  (px area vs intensity) become unreadable, and the user asked for added graphs.
  Rejected.

## Behaviour

- Dropdown choices: the table's numeric columns except `label`. They follow the
  table: when a run updates the table (Single or Dual, so columns differ), the
  choices refresh; a slot keeps its column if it still exists, otherwise falls
  back to a default.
- Defaults (builder's call on exact rule): slot 1 = first column whose name
  starts with `mean_target` (else first numeric column); each newly revealed slot
  = first numeric column not already shown.
- Histogram: matplotlib, NaN dropped, automatic bins (`numpy` "auto"), x label =
  column name, y = cell count, title with column name and n. Empty / missing
  table → empty plot, no error.
- Slots are laid out side by side (2 per row is fine); the "+" button disappears
  at 4 slots.
- Not persisted to localStorage (selections are per-run exploration).
- Dual/Single: no special handling beyond the choices following the columns.

## How (calls left to the builder, marked as mine)

- Pure plotting function in `dualcellquant/visualization.py`, e.g.
  `plot_column_histogram(df, column) -> matplotlib Figure | None` (my call).
- One reusable builder function that creates the slots/buttons for a given table
  component and wires them, so the three tables share one implementation (my call).
- Gradio 5.50 quirks from `test/test_ui_event_wiring.py` still apply.

## Testing

- Unit tests for the plotting function (NaN handling, empty df, non-numeric column).
- UI tests: each of the three tables has 4 slots, slot 1 visible, slots 2–4
  hidden; "+" reveals the next slot; choices exclude `label` and non-numeric
  columns and follow a Single-mode table; existing wiring test still passes.
