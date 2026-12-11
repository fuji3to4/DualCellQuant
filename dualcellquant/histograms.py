"""Helpers for per-table column histograms (column choices and plotting)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg", force=True)
from matplotlib.figure import Figure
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


def column_histogram(df, column) -> Figure | None:
    if df is None or df.empty or column not in df.columns:
        return None
    values = pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    fig = Figure(figsize=(5, 3.2))
    ax = fig.add_subplot(1, 1, 1)
    if values.size:
        ax.hist(values, bins="auto", color="#4C78A8", edgecolor="white")
    ax.set_title(f"{column} (n={values.size})")
    ax.set_xlabel(str(column))
    ax.set_ylabel("Cells")
    fig.tight_layout()
    return fig
