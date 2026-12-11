import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
import pandas as pd

from dualcellquant.histograms import (
    MAX_SLOTS,
    MAX_BINS,
    _hist_bins,
    histogram_frame,
    histogram_update,
    default_column,
    numeric_columns,
    refresh_choice,
    to_dataframe,
)

assert MAX_SLOTS == 4

df = pd.DataFrame({"label": [1, 2, 3, 4], "area_cell_px": [10, 20, 30, 40],
                   "mean_target_on_mask": [1.0, 2.0, np.nan, 4.0],
                   "mean_target_whole": [1.5, 2.5, 3.5, 4.5], "note": list("abcd"),
                   "allnan": [np.nan] * 4})
cols = numeric_columns(df)
assert "label" not in cols and "note" not in cols and cols[0] == "area_cell_px"
assert numeric_columns(None) == []
assert default_column(cols) == "mean_target_on_mask"
assert default_column(cols, taken={"mean_target_on_mask"}) == "mean_target_whole"
assert default_column(["a", "b"], taken={"a"}) == "b"
assert default_column(["a"], taken={"a"}) == "a"
assert default_column([]) is None
# refresh keeps or falls back
assert refresh_choice("mean_target_whole", cols) == "mean_target_whole"
assert refresh_choice("mean_reference_on_mask", cols) == "mean_target_on_mask"
# accepts gradio dataframe payloads
d = to_dataframe({"headers": list(df.columns), "data": df.values.tolist()})
assert list(d.columns) == list(df.columns)
assert to_dataframe(None) is None and to_dataframe(pd.DataFrame()) is None
assert to_dataframe({"headers": ["a"], "data": []}) is None
assert numeric_columns(to_dataframe({"headers": ["label", "x"], "data": [[1, 2.0]]})) == ["x"]
assert numeric_columns(pd.DataFrame({"flag": [True, False], "x": [1.0, 2.0]})) == ["x"]  # bool excluded
assert "note" not in numeric_columns(d) and "area_cell_px" in numeric_columns(d)
# histogram
fr = histogram_frame(df, "mean_target_on_mask")
assert list(fr.columns) == ["bin_center", "count"]
assert int(fr["count"].sum()) == int(np.isfinite(df["mean_target_on_mask"]).sum())
assert fr["bin_center"].is_monotonic_increasing
assert histogram_frame(df, "allnan") is None
assert histogram_frame(None, "x") is None and histogram_frame(df, "missing") is None
assert histogram_frame(df, "note") is None
n_finite = int(np.isfinite(df["mean_target_on_mask"]).sum())
u = histogram_update(df, "mean_target_on_mask")
assert u["title"] == f"mean_target_on_mask (n={n_finite})" and u["x_title"] == "mean_target_on_mask"
assert u["value"] is not None and len(u["value"]) == len(fr)
u0 = histogram_update(df, "allnan")
assert u0["value"] is None and u0["title"] == "allnan (n=0)"
print("  OK")

print("Test: bin count is capped (outlier must not explode 'auto' bins)")
vals = np.concatenate([1 + 0.01 * np.arange(100), [1e6]])
assert len(histogram_frame(pd.DataFrame({"r": vals}), "r")) <= MAX_BINS
# force the over-cap path regardless of NumPy version (NumPy 1.26 gives ~millions here)
_orig = np.histogram_bin_edges
np.histogram_bin_edges = lambda a, bins=10, **kw: np.linspace(0, 1, 10001)
try:
    assert _hist_bins(vals) == MAX_BINS
    assert len(histogram_frame(pd.DataFrame({"r": vals}), "r")) <= MAX_BINS
finally:
    np.histogram_bin_edges = _orig
small = _hist_bins(np.array([1.0, 2.0, 3.0, 4.0]))
assert not isinstance(small, int) and len(small) - 1 <= MAX_BINS
print("  OK")
