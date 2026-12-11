"""Pure helpers that turn a radial profile table into long-format frames
for gr.LinePlot. No Gradio import here."""
from __future__ import annotations

import pandas as pd

from .histograms import to_dataframe

ALL = "All"
_COLS = ["center_pct", "value", "series"]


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
