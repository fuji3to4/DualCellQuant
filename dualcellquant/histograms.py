"""Helpers for per-table column histograms (column choices and plot data)."""
from __future__ import annotations

import numpy as np
import pandas as pd

MAX_SLOTS = 4


def to_dataframe(value) -> pd.DataFrame | None:
    """Accept a DataFrame or a Gradio dataframe dict; empty/None -> None."""
    if value is None:
        return None
    if isinstance(value, pd.DataFrame):
        df = value
    elif isinstance(value, dict):
        df = pd.DataFrame(value.get("data") or [], columns=value.get("headers") or None)
        for name in df.columns:
            try:
                df[name] = pd.to_numeric(df[name])
            except (ValueError, TypeError):
                pass
    else:
        return None
    return None if df.empty else df


def numeric_columns(df) -> list[str]:
    """Numeric columns except 'label', in table order."""
    if df is None:
        return []
    return [
        c for c in df.columns
        if c != "label" and pd.api.types.is_numeric_dtype(df[c])
        and not pd.api.types.is_bool_dtype(df[c])
    ]


def default_column(choices, taken=()) -> str | None:
    free = [c for c in choices if c not in taken]
    for c in free:
        if str(c).startswith("mean_target"):
            return c
    if free:
        return free[0]
    return choices[0] if choices else None


def refresh_choice(current, choices, taken=()) -> str | None:
    if current in choices:
        return current
    return default_column(choices, taken)


MAX_BINS = 200


def _hist_bins(values):
    """'auto' bin edges, or MAX_BINS if auto would exceed it (outliers can yield millions)."""
    edges = np.histogram_bin_edges(values, "auto")
    return MAX_BINS if len(edges) - 1 > MAX_BINS else edges


def _finite_values(df, column):
    if df is None or df.empty or column not in df.columns:
        return None
    values = pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=float)
    return values[np.isfinite(values)]


def histogram_frame(df, column) -> pd.DataFrame | None:
    """Raw finite values (count 1 each) for Vega-Lite to bin; None when there is nothing to plot.

    Precomputed bin-centre bars render as hairlines on a quantitative axis, so the
    BarPlot bins these values itself with x_bin = histogram_bin_width(...).
    """
    values = _finite_values(df, column)
    if values is None or values.size == 0:
        return None
    return pd.DataFrame({"value": values, "count": np.ones(values.size, dtype=int)})


def histogram_bin_width(df, column) -> float | None:
    """Width of NumPy's "auto" bins (capped at MAX_BINS); None when there is no data."""
    values = _finite_values(df, column)
    if values is None or values.size == 0:
        return None
    edges = np.histogram_bin_edges(values, _hist_bins(values))
    width = float(edges[1] - edges[0])
    assert width > 0, width  # NumPy widens a constant column's range to +-0.5
    return width


def histogram_update(df, column) -> dict:
    """gr.update for a gr.BarPlot slot (value None when there is no data)."""
    values = _finite_values(df, column)
    n = 0 if values is None else int(values.size)
    import gradio as gr
    return gr.update(value=histogram_frame(df, column), x_bin=histogram_bin_width(df, column),
                     title=f"{column} (n={n})", x_title=str(column))


def build_histogram_panel(table, elem_prefix: str) -> dict:
    """Create MAX_SLOTS (Column dropdown + histogram) slots under `table` and wire them.

    Call inside the Blocks context where the panel should appear. Slot 0 is
    always shown; "+" reveals the next hidden slot, "✕" hides slots 1..3.
    All handlers are backend functions (see test/test_ui_event_wiring.py).
    """
    import gradio as gr

    initial_shown = [i == 0 for i in range(MAX_SLOTS)]
    slots, dropdowns, plots, close_btns = [], [], [], []
    for row_start in range(0, MAX_SLOTS, 2):
        with gr.Row():
            for i in range(row_start, min(row_start + 2, MAX_SLOTS)):
                with gr.Column(visible=(i == 0), elem_id=f"{elem_prefix}_slot{i}") as col:
                    with gr.Row():
                        # allow_custom_value: after a refresh narrows the choices, the frontend may
                        # still send the old value; Gradio would reject it before our handler runs.
                        dd = gr.Dropdown(label="Column", choices=[], value=None, interactive=True,
                                         allow_custom_value=True)
                        if i >= 1:
                            close_btns.append((i, gr.Button("✕", size="sm", scale=0, min_width=40)))
                    plot = gr.BarPlot(x="value", y="count", y_title="Cells", y_lim=[0, None],
                                         height=260)
                slots.append(col)
                dropdowns.append(dd)
                plots.append(plot)
    add_btn = gr.Button(value="+ Add histogram", elem_id=f"{elem_prefix}_add", size="sm")
    shown_state = gr.State(list(initial_shown))

    def _hist_refresh(table_value, *args):
        *values, shown = args
        shown = list(shown or initial_shown)
        df = to_dataframe(table_value)
        choices = numeric_columns(df)
        new = [v if (shown[i] and v in choices) else None for i, v in enumerate(values)]
        for i in range(MAX_SLOTS):
            if shown[i] and new[i] is None:
                taken = [new[j] for j in range(MAX_SLOTS) if j != i and new[j] is not None]
                new[i] = refresh_choice(values[i], choices, taken)
        dd_updates = [gr.update(choices=choices, value=v) for v in new]
        figs = [histogram_update(df, v) if (shown[i] and v is not None) else gr.update(value=None)
                for i, v in enumerate(new)]
        return (*dd_updates, *figs)

    def _hist_draw(table_value, column):
        df = to_dataframe(table_value)
        if column not in numeric_columns(df):
            return gr.update(value=None)
        return histogram_update(df, column)

    def _hist_add(table_value, *args):
        *values, shown = args
        shown = list(shown or initial_shown)
        slot_upd = [gr.update() for _ in range(MAX_SLOTS)]
        dd_upd = [gr.update() for _ in range(MAX_SLOTS)]
        plot_upd = [gr.update() for _ in range(MAX_SLOTS)]
        hidden = [i for i, s in enumerate(shown) if not s]
        if hidden:
            k = hidden[0]
            df = to_dataframe(table_value)
            choices = numeric_columns(df)
            taken = [values[j] for j in range(MAX_SLOTS) if shown[j] and values[j] in choices]
            col = default_column(choices, taken)
            shown[k] = True
            slot_upd[k] = gr.update(visible=True)
            dd_upd[k] = gr.update(choices=choices, value=col)
            plot_upd[k] = histogram_update(df, col)
        return (*slot_upd, *dd_upd, *plot_upd, gr.update(visible=not all(shown)), shown)

    def _make_close(i):
        def _hist_close(shown):
            shown = list(shown or initial_shown)
            shown[i] = False
            return gr.update(visible=False), gr.update(visible=True), shown
        return _hist_close

    table.change(_hist_refresh, inputs=[table, *dropdowns, shown_state],
                 outputs=[*dropdowns, *plots])
    for dd, plot in zip(dropdowns, plots):
        dd.change(_hist_draw, inputs=[table, dd], outputs=plot)
    add_btn.click(_hist_add, inputs=[table, *dropdowns, shown_state],
                  outputs=[*slots, *dropdowns, *plots, add_btn, shown_state])
    for i, btn in close_btns:
        btn.click(_make_close(i), inputs=[shown_state],
                  outputs=[slots[i], add_btn, shown_state])

    return {"slots": slots, "dropdowns": dropdowns, "plots": plots,
            "add": add_btn, "shown": shown_state}
