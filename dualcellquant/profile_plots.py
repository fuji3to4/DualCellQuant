"""Pure helpers that turn a radial profile table into long-format frames
for gr.LinePlot. Gradio is imported only inside the UI builder functions."""
from __future__ import annotations

import pandas as pd

from .histograms import to_dataframe

ALL = "All"
_COLS = ["center_pct", "value", "series"]
# Stable series colours (Tableau 10). Named series keep fixed slots; "Cell k" follows label order.
PALETTE = ["#4e79a7", "#e15759", "#59a14f", "#f28e2b", "#76b7b2",
           "#edc948", "#b07aa1", "#ff9da7", "#9c755f", "#bab0ac"]
_NAMED_SERIES = ["Target", "Reference", "T/R"]


def pick_profile_table(raw, sg) -> pd.DataFrame | None:
    """SG table when it has rows, else RAW, else None."""
    sg_df = to_dataframe(sg)
    if sg_df is not None:
        return sg_df
    return to_dataframe(raw)


def is_dual_profile(df) -> bool:
    if df is None or "mean_reference" not in df.columns:
        return False
    return bool(pd.to_numeric(df["mean_reference"], errors="coerce").notna().any())


def _labels(df) -> list[int]:
    if df is None or "label" not in df.columns:
        return []
    lab = pd.to_numeric(df["label"], errors="coerce").dropna().astype(int)
    return sorted(lab.unique().tolist())


def cell_choices(df) -> list[str]:
    return [ALL] + [str(v) for v in _labels(df)]


def _frame(df, column: str, series) -> pd.DataFrame | None:
    """Long frame from `column`; `series` is a name or a per-row Series."""
    if column not in df.columns:
        return None
    out = pd.DataFrame({
        "center_pct": pd.to_numeric(df["center_pct"], errors="coerce"),
        "value": pd.to_numeric(df[column], errors="coerce"),
        "series": series,
    })
    out = out.dropna(subset=["center_pct", "value"]).reset_index(drop=True)
    return out[_COLS]


def profile_frames(df, cell: str) -> dict:
    res = {"chart1": None, "chart2": None, "chart3": None}
    if df is None or df.empty or "center_pct" not in df.columns:
        return res
    dual = is_dual_profile(df)
    labels = _labels(df)
    one = None
    try:
        one = int(str(cell).strip())
    except (ValueError, TypeError):
        pass
    if one is not None and one in labels:
        sub = df[pd.to_numeric(df["label"], errors="coerce") == one]
        t = _frame(sub, "mean_target", "Target")
        if dual:
            r = _frame(sub, "mean_reference", "Reference")
            res["chart1"] = pd.concat([t, r], ignore_index=True)
            res["chart2"] = _frame(sub, "mean_ratio_T_over_R", "T/R")
        else:
            res["chart1"] = t
        return res

    lab = pd.to_numeric(df["label"], errors="coerce").astype("Int64")
    names = "Cell " + lab.astype(str)
    names = names.where(lab.notna())
    keys = [("chart1", "mean_target")]
    if dual:
        keys += [("chart2", "mean_reference"), ("chart3", "mean_ratio_T_over_R")]
    for chart, col in keys:
        res[chart] = _frame(df, col, names)
    return res


def _selected_cell(df, cell) -> str:
    """`cell` when it is one of the table's choices, else All."""
    cell = str(cell).strip() if cell is not None else ALL
    return cell if cell in cell_choices(df) else ALL


def _chart_titles(cell: str) -> tuple:
    if cell == ALL:
        return "Target (all cells)", "Reference (all cells)", "T/R (all cells)"
    return f"Cell {cell}: intensity", f"Cell {cell}: T/R", None


def _color_map(df, cell: str, frame) -> dict:
    """Series -> colour for one chart. Sent with every update: the LinePlot only
    rebuilds its legend/colour domain when a prop such as color_map changes."""
    if frame is None:
        return {}
    if cell == ALL:
        order = [f"Cell {v}" for v in _labels(df)]
    else:
        order = _NAMED_SERIES
    present = set(frame["series"])
    return {name: PALETTE[i % len(PALETTE)] for i, name in enumerate(order) if name in present}


def profile_chart_updates(raw, sg, cell, show_ratio) -> list:
    """gr.update for the 3 LinePlots; the ratio chart also follows `show_ratio`."""
    import gradio as gr

    df = pick_profile_table(raw, sg)
    cell = _selected_cell(df, cell)
    frames = profile_frames(df, cell)
    ratio_chart = "chart3" if cell == ALL else "chart2"
    out = []
    for key, title in zip(("chart1", "chart2", "chart3"), _chart_titles(cell)):
        frame = frames[key]
        visible = frame is not None and (key != ratio_chart or bool(show_ratio))
        y_title = "T/R" if key == ratio_chart else "Intensity"
        out.append(gr.update(value=frame, visible=visible, title=title, y_title=y_title,
                             color_map=_color_map(df, cell, frame)))
    return out


def build_profile_panel(raw_table, sg_table, show_ratio, elem_prefix: str) -> dict:
    """Cell dropdown + 3 LinePlots drawn from the SG table (else RAW) and wired.

    Call inside the Blocks context where the panel should appear. All handlers
    are backend functions (see test/test_ui_event_wiring.py).
    """
    import gradio as gr

    # allow_custom_value: after a refresh narrows the choices, the frontend may
    # still send the old value; Gradio would reject it before our handler runs.
    cell_dd = gr.Dropdown([ALL], value=ALL, label="Cell", allow_custom_value=True,
                          interactive=True, elem_id=f"{elem_prefix}_cell")
    charts = [
        gr.LinePlot(x="center_pct", y="value", color="series", x_title="Radius (%)",
                    height=300, visible=False, elem_id=f"{elem_prefix}_chart{i}")
        for i in (1, 2, 3)
    ]

    def _prof_refresh(raw_value, sg_value, cell, ratio):
        df = pick_profile_table(raw_value, sg_value)
        cell = _selected_cell(df, cell)
        dd = gr.update(choices=cell_choices(df), value=cell)
        return (dd, *profile_chart_updates(raw_value, sg_value, cell, ratio))

    def _prof_redraw(raw_value, sg_value, cell, ratio):
        return tuple(profile_chart_updates(raw_value, sg_value, cell, ratio))

    inputs = [raw_table, sg_table, cell_dd, show_ratio]
    gr.on([raw_table.change, sg_table.change], _prof_refresh, inputs=inputs,
          outputs=[cell_dd, *charts])
    gr.on([cell_dd.change, show_ratio.change], _prof_redraw, inputs=inputs, outputs=charts)

    return {"cell": cell_dd, "charts": charts}
