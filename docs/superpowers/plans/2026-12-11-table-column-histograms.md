# Per-table Column Histograms Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Under each of the three per-cell tables in the Step-by-Step tab, add up to 4 (dropdown + histogram) slots: slot 1 always shown, "+" reveals the next, ✕ hides slots 2–4.

**Architecture:** Pure helpers (column choice, default picking, histogram figure) live in a new focused module `dualcellquant/histograms.py`. A single builder `build_histogram_panel(table)` in the same module creates and wires the static Gradio components for one table; `ui.py` calls it right after each `gr.Dataframe`. Refresh is driven by `table.change`, so no existing callback changes.

**Tech Stack:** Python 3.11, Gradio 5.50, pandas, NumPy, matplotlib (`gr.Plot`). Tests are plain scripts run as `PYTHONIOENCODING=utf-8 uv run python test/<file>.py` (see `test/test_single_mode_ui.py`).

**Spec:** `docs/superpowers/specs/2026-12-11-table-column-histograms-design.md`

## Global Constraints

- Tables: `table` (3. Integrate & Quantify), `radial_table` (4. Radial), `roi_table` (ROI) in the Step-by-Step tab only.
- Max 4 slots per table; slot 1 always visible; "+" reveals the next hidden slot and is hidden once 4 are shown; ✕ on slots 2–4 hides that slot (and makes "+" visible again).
- Choices = numeric columns except `label`; refresh when the table changes; a slot keeps its column if still present.
- Default for slot 1: first column whose name starts with `mean_target`, else first numeric column. A newly revealed slot: first choice not currently shown in a visible slot.
- Histogram: NaN dropped, `bins="auto"`, x label = column name, y label "Cells", title `"<column> (n=<count>)"`. Empty/missing table or column → `None` plot, no error.
- Selections are not persisted to localStorage.
- Gradio 5.50 quirks (test/test_ui_event_wiring.py): no backend `.then()` after a JS-only step; no `gr.State` in outputs of a JS-only dep. The wiring test must keep passing.

## Review Focus

1. **Single-mode table after a Dual table** (columns shrink) → a slot showing a now-missing column (e.g. `mean_reference_on_mask`) switches to a default instead of erroring. Test: Task 1 `refresh keeps or falls back`.
2. **Column that is all NaN** (e.g. cells with zero mask area) → empty-but-valid figure or `None`, no exception. Test: Task 1 `all-NaN column`.
3. **Table value as Gradio delivers it** (dict with `headers`/`data`, or DataFrame, or None) → handled. Test: Task 1 `accepts gradio dataframe payloads`.
4. **Pressing "+" four times then ✕ on slot 2, then "+"** → slot 2 reappears (first hidden slot), "+" visible again. Test: Task 2 `plus/close cycle`.
5. **Table cleared by a new segmentation run** (value None/empty) → all plots become None, dropdown choices empty, no error. Test: Task 1 `empty table`.

---

### Task 1: Histogram helpers

**Files:**
- Create: `dualcellquant/histograms.py`
- Test: `test/test_histograms.py`

**Interfaces:**
- Produces (in `dualcellquant/histograms.py`):
  - `MAX_SLOTS = 4`
  - `to_dataframe(value) -> pd.DataFrame | None` — accepts a DataFrame, a Gradio dataframe dict (`{"headers": [...], "data": [...]}`), or None/empty → None.
  - `numeric_columns(df) -> list[str]` — numeric dtype columns except `label`, in table order; `[]` for None.
  - `default_column(choices, taken=()) -> str | None` — first of `choices` not in `taken` starting with `mean_target`, else first not in `taken`, else first choice, else None.
  - `refresh_choice(current, choices, taken=()) -> str | None` — `current` if in `choices`, else `default_column(choices, taken)`.
  - `column_histogram(df, column) -> matplotlib.figure.Figure | None` — None if df None/empty or column missing; otherwise figure per Global Constraints (NaN dropped; if no finite values, a figure with title `"<column> (n=0)"` and no bars).

- [ ] **Step 1: Write the failing tests** in `test/test_histograms.py`:

```python
df = pd.DataFrame({"label": [1, 2, 3, 4], "area_cell_px": [10, 20, 30, 40],
                   "mean_target_on_mask": [1.0, 2.0, np.nan, 4.0],
                   "mean_target_whole": [1.5, 2.5, 3.5, 4.5], "note": list("abcd"),
                   "allnan": [np.nan] * 4})
cols = numeric_columns(df)
assert "label" not in cols and "note" not in cols and cols[0] == "area_cell_px"
assert default_column(cols) == "mean_target_on_mask"
assert default_column(cols, taken={"mean_target_on_mask"}) == "mean_target_whole"
assert default_column([]) is None
# refresh keeps or falls back
assert refresh_choice("mean_target_whole", cols) == "mean_target_whole"
assert refresh_choice("mean_reference_on_mask", cols) == "mean_target_on_mask"
# accepts gradio dataframe payloads
d = to_dataframe({"headers": list(df.columns), "data": df.values.tolist()})
assert list(d.columns) == list(df.columns)
assert to_dataframe(None) is None and to_dataframe(pd.DataFrame()) is None
assert numeric_columns(to_dataframe({"headers": ["label", "x"], "data": [[1, 2.0]]})) == ["x"]
# histogram
fig = column_histogram(df, "mean_target_on_mask")
assert fig.axes[0].get_title() == "mean_target_on_mask (n=3)"
assert fig.axes[0].get_xlabel() == "mean_target_on_mask" and fig.axes[0].get_ylabel() == "Cells"
# all-NaN column
assert column_histogram(df, "allnan").axes[0].get_title() == "allnan (n=0)"
# empty table / missing column
assert column_histogram(None, "x") is None and column_histogram(df, "missing") is None
```

(`to_dataframe` on the dict payload must yield numeric dtypes for numeric columns — use `pd.to_numeric(errors="ignore")`-style coercion per column, or equivalent, so `numeric_columns` works on Gradio payloads.)

- [ ] **Step 2: Run to verify it fails**

Run: `PYTHONIOENCODING=utf-8 uv run python test/test_histograms.py`
Expected: FAIL with `ModuleNotFoundError: dualcellquant.histograms`.

- [ ] **Step 3: Implement the helpers in `dualcellquant/histograms.py`** (use the non-interactive matplotlib backend as `visualization.py` does; close nothing — Gradio's `gr.Plot` takes the Figure).

- [ ] **Step 4: Run tests**

Run: `PYTHONIOENCODING=utf-8 uv run python test/test_histograms.py`
Expected: exit 0.

- [ ] **Step 5: Commit**

```bash
git add dualcellquant/histograms.py test/test_histograms.py
git commit -m "feat: histogram helpers for per-cell tables"
```

---

### Task 2: Histogram panels under the three tables

**Files:**
- Modify: `dualcellquant/histograms.py` (add the builder)
- Modify: `dualcellquant/ui.py` (call the builder after `table`, `radial_table`, `roi_table` at ~283, ~311, ~347)
- Test: `test/test_histograms_ui.py`

**Interfaces:**
- Consumes: Task 1 helpers.
- Produces: `build_histogram_panel(table: gr.Dataframe, elem_prefix: str) -> dict` — must be called inside the Blocks context where the panel should appear. Creates `MAX_SLOTS` slots; slot i (0-based) = a `gr.Column` with `elem_id=f"{elem_prefix}_slot{i}"` (visible only for i == 0) containing a `gr.Dropdown(label="Column")`, a `gr.Plot`, and for i ≥ 1 a "✕" button; plus a "+" `gr.Button(value="+ Add histogram", elem_id=f"{elem_prefix}_add")`. Slots are laid out 2 per `gr.Row`. Wiring (all backend fns, so no JS-only quirks):
  - `table.change` → refresh every dropdown's choices/value (`refresh_choice`, with `taken` = values of the other slots) and every plot.
  - each dropdown `.change` → its plot.
  - "+" `.click` → reveal the first hidden slot (set its dropdown to `default_column(choices, taken=shown columns)`, draw it), hide "+" when all 4 are visible. Track which slots are shown in a `gr.State` (list of bools) updated only by these backend handlers.
  - "✕" `.click` → hide that slot, show "+".
  - Returns `{"slots": [...columns], "dropdowns": [...], "plots": [...], "add": add_btn, "shown": state}` for tests.
  - Prefixes used by `ui.py`: `"hist_int"` (table), `"hist_rad"` (radial_table), `"hist_roi"` (roi_table).

- [ ] **Step 1: Write the failing tests** in `test/test_histograms_ui.py` (build the app with `dualcellquant.ui.build_ui()`; pull handlers out of `demo.fns` by function, as `test/test_single_mode_ui.py`'s `get_fn` does):
  - `panels exist`: for each prefix, config has components with `elem_id` `{p}_slot0..3` and `{p}_add`; slot0 visible, slots 1–3 `visible: False`.
  - `table change drives refresh`: there is a backend dependency triggered by `[table_id, "change"]` whose outputs include the 4 dropdowns and 4 plots of that panel (for all three tables).
  - `refresh`: calling the table-change handler with a Single-mode-style DataFrame (no `reference`/`ratio` columns) returns dropdown choices without `label` and slot-1 value `mean_target_on_mask`; with a dropdown previously on `mean_reference_on_mask`, it falls back to a default.
  - `plus/close cycle`: calling the "+" handler three times from `[True, False, False, False]` yields all-True and "+" hidden; then the ✕ handler of slot 2 gives `[True, False, True, True]` with "+" visible; then "+" gives `[True, True, True, True]`.
  - `empty table`: table-change handler with `None` → all plots None, choices `[]`, no exception.

- [ ] **Step 2: Run to verify it fails**

Run: `PYTHONIOENCODING=utf-8 uv run python test/test_histograms_ui.py`
Expected: FAIL at `panels exist`.

- [ ] **Step 3: Implement `build_histogram_panel` and call it three times in `ui.py`** right after each table's `gr.Dataframe(...)` line (before its CSV `gr.File`).

- [ ] **Step 4: Run the new tests and the full suite**

Run: `PYTHONIOENCODING=utf-8 uv run python test/test_histograms_ui.py && for f in test/test_*.py; do PYTHONIOENCODING=utf-8 uv run python "$f" >/dev/null 2>&1 || echo "FAILED $f"; done`
Expected: exit 0 and no `FAILED` lines.

- [ ] **Step 5: Commit**

```bash
git add dualcellquant/histograms.py dualcellquant/ui.py test/test_histograms_ui.py
git commit -m "feat: column histograms with + / ✕ slots under per-cell tables"
```

- [ ] **Step 6: Manual check** — run `PYTHONIOENCODING=utf-8 GRADIO_SERVER_PORT=7861 uv run python dualCellQuant.py`, run Steps 1–3 on the sample images, confirm the histogram appears under the table, "+" adds up to 4, ✕ closes, switching to Single and re-running Step 3 keeps working.
