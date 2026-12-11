# Web-native Plots Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace on-screen matplotlib charts with Gradio-native browser charts: column histograms become `gr.BarPlot`; radial profiles get a Cell dropdown (`All` + each label) driving `gr.LinePlot` charts in both tabs.

**Architecture:** Pure data-shaping helpers (DataFrame in → long-format DataFrame out) are unit-tested without Gradio. Thin panel builders create components and wire backend handlers off existing tables' `.change`, so no existing callback changes. The matplotlib radial grid image stays, moved into a collapsed accordion.

**Tech Stack:** Python, Gradio 5.50 (`gr.BarPlot`, `gr.LinePlot`), pandas, numpy. Tests are plain scripts: `PYTHONIOENCODING=utf-8 uv run python test/<file>.py`.

**Spec:** `docs/superpowers/specs/2026-12-11-web-native-plots-design.md`

## Global Constraints

- No Chart.js / Recharts / custom components / hand-written chart JS.
- Do not change any computed numbers, tables or CSVs; existing callbacks untouched.
- No new `mode.change` handler (test_single_mode_ui Test 11 expects exactly one).
- Gradio 5.50: no backend `.then()` after a JS-only dep; no `gr.State` in outputs of a JS-only dep. All new handlers are backend functions.
- Dropdowns whose choices are refreshed use `allow_custom_value=True`, and handlers treat an unknown value as missing (lesson from histogram fix 69dfcbd).
- Histogram panels keep their slot behaviour: only slot 1 shown by default; "+" reveals more (max 4); ✕ hides slots 2–4. (User reconfirmed: one chart by default.)
- Histogram: NumPy `"auto"` edges, capped at `MAX_BINS = 200`, NaN/inf dropped; x = numeric bin centre; x title = column name; y title = `Cells`; title = `<column> (n=<count>)`; empty → empty chart, no error.
- Radial data source: SG table when it has rows, else RAW table. Columns: `label`, `center_pct`, `mean_target`, `mean_reference` (Dual), `mean_ratio_T_over_R` (Dual).
- Single vs Dual is read from the table: `mean_reference` missing or all-NaN → Single.
- Cell dropdown: `All` first, then labels as strings; default `All`; a vanished selection falls back to `All`.
- Chart layout: one cell Dual → chart1 Target+Reference, chart2 T/R ratio; one cell Single → chart1 Target only, chart2 hidden; All Dual → chart1 Target per cell, chart2 Reference per cell, chart3 ratio per cell; All Single → chart1 only. Ratio charts also hidden when "Show T/R ratio curve" is off (live toggle).
- PNG grid (`profile_plot`, `profile_plot_q`) kept, inside a collapsed accordion labelled `Figure (PNG, with error bars & peaks)`.

## Review Focus

- First Step-by-Step run fills only RAW → charts must draw from RAW (Task 2 test `frames from RAW when SG empty` + Task 3 refresh test).
- Single-mode profile table (no `mean_reference`) → only chart1 visible, no KeyError (Task 2, Task 3 tests).
- Re-run removes the selected cell → dropdown falls back to `All`, no Gradio "not in choices" error (Task 3 real-preprocess test).
- Bands with `count_px == 0` give NaN means → rows dropped from chart frames, no exception (Task 2 test).
- ~100 cells in All → frames built quickly (Task 2 timing test < 1 s).

---

### Task 1: Histograms render with `gr.BarPlot`

**Files:**
- Modify: `dualcellquant/histograms.py` (replace `column_histogram` and the slot `gr.Plot`)
- Test: `test/test_histograms.py`, `test/test_histograms_ui.py`

**Interfaces:**
- Produces: `histogram_frame(df, column) -> pd.DataFrame | None` — columns `bin_center` (float), `count` (int), one row per bin; `None` if df is None/empty, column missing/non-numeric, or no finite values. `histogram_update(df, column) -> dict` — a `gr.update(value=histogram_frame(...), title=f"{column} (n={n})", x_title=column)` (value None when no data). `_hist_bins` and `MAX_BINS` stay.
- Removes: `column_histogram` and the matplotlib import from this module.

- [ ] **Step 1: Rewrite the helper tests in `test/test_histograms.py`**

Replace the `column_histogram` asserts with:
```python
fr = histogram_frame(df, "mean_target_on_mask")
assert list(fr.columns) == ["bin_center", "count"]
assert int(fr["count"].sum()) == int(np.isfinite(df["mean_target_on_mask"]).sum())
assert fr["bin_center"].is_monotonic_increasing
assert histogram_frame(df, "allnan") is None
assert histogram_frame(None, "x") is None and histogram_frame(df, "missing") is None
# bin cap: forced path (monkeypatched np.histogram_bin_edges → 10001 edges) gives len(fr) <= MAX_BINS
u = histogram_update(df, "mean_target_on_mask")
assert u["title"] == f"mean_target_on_mask (n={n_finite})" and u["x_title"] == "mean_target_on_mask"
```
Keep the existing `_hist_bins` and bool-exclusion tests.

- [ ] **Step 2: Run, expect FAIL** — `PYTHONIOENCODING=utf-8 uv run python test/test_histograms.py` → ImportError `histogram_frame`.

- [ ] **Step 3: Implement** `histogram_frame` / `histogram_update` with `np.histogram(values, bins=_hist_bins(values))`; centres = midpoints of edges.

- [ ] **Step 4: Swap the slot component** in `build_histogram_panel`: `gr.Plot()` → `gr.BarPlot(x="bin_center", y="count", y_title="Cells", height=260)`; every handler that returned a figure now returns `histogram_update(df, column)` (hidden/empty slot → `gr.update(value=None)`). In `test/test_histograms_ui.py`, change assertions on figures to assertions on the returned update's `value` (DataFrame or None) and `title`; Test 7 (real preprocessing) must still pass.

- [ ] **Step 5: Run** `test_histograms.py`, `test_histograms_ui.py`, `test_ui_event_wiring.py`, `test_single_mode_ui.py` → all print OK, no FAILED.

- [ ] **Step 6: Commit** — `feat: histograms render with gr.BarPlot`

---

### Task 2: Radial profile chart frames (pure helpers)

**Files:**
- Create: `dualcellquant/profile_plots.py`
- Test: `test/test_profile_plots.py`

**Interfaces:**
- Produces (all pure, no Gradio import at module level):
  - `pick_profile_table(raw, sg) -> pd.DataFrame | None` — accepts DataFrame / Gradio dict payload / None (reuse `histograms.to_dataframe`); returns SG if it has rows, else RAW, else None.
  - `is_dual_profile(df) -> bool` — `mean_reference` present and not all-NaN.
  - `cell_choices(df) -> list[str]` — `["All", "1", "2", ...]` sorted numerically; `["All"]` for None/empty.
  - `profile_frames(df, cell: str) -> dict[str, pd.DataFrame | None]` — keys `"chart1"`, `"chart2"`, `"chart3"`; each frame long-format with columns `center_pct`, `value`, `series`; rows with NaN `value` dropped; `None` for a chart the layout hides. Series names: one cell → `"Target"`, `"Reference"` (chart1), `"T/R"` (chart2); All → `"Cell <label>"`. Layout exactly as in Global Constraints (ignoring the ratio checkbox — that is applied in Task 3). An unknown `cell` is treated as `All`.

- [ ] **Step 1: Write failing tests** with a synthetic Dual table (3 labels × 5 bands, one band NaN) and its Single copy (drop `mean_reference`, `mean_ratio_T_over_R`):
```python
assert cell_choices(dual) == ["All", "1", "2", "3"] and cell_choices(None) == ["All"]
assert is_dual_profile(dual) and not is_dual_profile(single)
assert not is_dual_profile(dual.assign(mean_reference=np.nan))
f = profile_frames(dual, "2"); assert set(f["chart1"]["series"]) == {"Target", "Reference"}
assert set(f["chart2"]["series"]) == {"T/R"} and f["chart3"] is None
f = profile_frames(dual, "All"); assert set(f["chart1"]["series"]) == {"Cell 1", "Cell 2", "Cell 3"}
assert f["chart2"] is not None and f["chart3"] is not None
f = profile_frames(single, "All"); assert f["chart2"] is None and f["chart3"] is None
assert profile_frames(single, "1")["chart2"] is None
assert not profile_frames(dual, "All")["chart1"]["value"].isna().any()      # NaN band dropped
assert set(profile_frames(dual, "99")["chart1"]["series"]) == {"Cell 1", "Cell 2", "Cell 3"}  # unknown → All
# frames from RAW when SG empty
assert pick_profile_table(dual, None).equals(dual) and pick_profile_table(dual, pd.DataFrame()).equals(dual)
sg = dual.assign(mean_target=dual["mean_target"] + 1)
assert pick_profile_table(dual, sg).equals(sg)
assert pick_profile_table(None, None) is None
# timing: 100 labels × 30 bands, profile_frames(big, "All") < 1.0 s
```
- [ ] **Step 2: Run, expect FAIL** — `PYTHONIOENCODING=utf-8 uv run python test/test_profile_plots.py` → ModuleNotFoundError.
- [ ] **Step 3: Implement** the four functions (pandas `melt`/concat; labels as `int`).
- [ ] **Step 4: Run, expect PASS.**
- [ ] **Step 5: Commit** — `feat: radial profile chart frames`

---

### Task 3: Radial profile panel in both tabs

**Files:**
- Modify: `dualcellquant/profile_plots.py` (add the builder)
- Modify: `dualcellquant/ui.py` — Step-by-Step: around `profile_plot` (~line 421); Radial Profile tab: around `profile_plot_q` (~line 833)
- Test: `test/test_profile_plots_ui.py`

**Interfaces:**
- Consumes: Task 2 helpers.
- Produces: `build_profile_panel(raw_table, sg_table, show_ratio, elem_prefix: str) -> dict` with keys `cell` (Dropdown), `charts` (list of 3 LinePlots). elem_ids: `{p}_cell`, `{p}_chart1`, `{p}_chart2`, `{p}_chart3`. Prefixes: `prof` (Step-by-Step), `prof_q` (Radial Profile tab).

- [ ] **Step 1: Write failing tests** against the real `build_ui()` config (find components by elem_id, handlers by function name, as `test_histograms_ui.py` does):
  - both panels exist; dropdown default `All`, `allow_custom_value` true;
  - `raw_table.change` and `sg_table.change` each trigger the backend refresh with outputs = dropdown + 3 charts; `cell.change` and `show_ratio.change` trigger the backend redraw with outputs = 3 charts;
  - refresh with SG empty and a Dual RAW table → dropdown choices `["All","1","2","3"]`, chart1/2/3 visible with frames;
  - refresh with a Single table → chart2 and chart3 `visible=False`;
  - redraw with `show_ratio=False`, Dual, `All` → chart3 hidden; one cell → chart2 hidden;
  - selected `"3"` then a table without label 3 → dropdown value `All`;
  - real preprocessing (`demo.process_api` with a session, as Test 7 in `test_histograms_ui.py`): stale cell value `"3"` sent after choices narrowed → no exception;
  - `profile_plot` and `profile_plot_q` are inside an accordion labelled `Figure (PNG, with error bars & peaks)` with `open=False`;
  - exactly one `mode.change` handler still exists.
- [ ] **Step 2: Run, expect FAIL** — `PYTHONIOENCODING=utf-8 uv run python test/test_profile_plots_ui.py`.
- [ ] **Step 3: Implement `build_profile_panel`**: `gr.Dropdown(["All"], value="All", label="Cell", allow_custom_value=True)` and three `gr.LinePlot(x="center_pct", y="value", color="series", x_title="Radius (%)", height=300)` (titles: one cell → `Cell <n>: intensity` / `Cell <n>: T/R`; All → `Target (all cells)`, `Reference (all cells)`, `T/R (all cells)`). Refresh: `pick_profile_table` → choices, fallback value, frames; chart update = `gr.update(value=frame, visible=frame is not None and (not ratio chart or show_ratio))`.
- [ ] **Step 4: Wire into `ui.py`**: call the builder right before each PNG image; wrap `profile_plot` / `profile_plot_q` in `gr.Accordion("Figure (PNG, with error bars & peaks)", open=False)`. Do not change any callback or its outputs.
- [ ] **Step 5: Run** `test_profile_plots_ui.py`, `test_profile_plots.py`, `test_ui_event_wiring.py`, `test_single_mode_ui.py`, `test_histograms_ui.py`, then the full suite (`for f in test/test_*.py`) → no FAILED.
- [ ] **Step 6: Browser check** (`GRADIO_SERVER_PORT=7861 uv run python dualCellQuant.py`): Dual sample → Steps 1–4 → radial profile: charts appear after the first run (RAW), `All` overlays cells, picking a cell shows Target+Reference and T/R, ratio checkbox hides ratio chart live, PNG accordion opens; Radial Profile tab one-click run shows the same; Single re-run hides Reference/ratio charts; histograms show as bar charts with hover.
- [ ] **Step 7: Commit** — `feat: radial profile LinePlots with cell selector`
