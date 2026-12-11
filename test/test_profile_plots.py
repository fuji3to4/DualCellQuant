import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
import pandas as pd

from dualcellquant.profile_plots import (
    cell_choices,
    is_dual_profile,
    pick_profile_table,
    profile_frames,
)


def make(n_labels, n_bands, nan_one=True):
    rows = []
    for lab in range(1, n_labels + 1):
        for b in range(n_bands):
            rows.append({
                "label": lab,
                "band_start_pct": b * 10, "band_end_pct": (b + 1) * 10,
                "center_pct": b * 10 + 5, "count_px": 10,
                "mean_target": float(lab + b),
                "mean_reference": float(2 * lab + b),
                "mean_ratio_T_over_R": 0.5 + 0.01 * b,
            })
    d = pd.DataFrame(rows)
    if nan_one:
        d.loc[1, ["mean_target", "mean_reference", "mean_ratio_T_over_R"]] = np.nan
    return d


dual = make(3, 5)
single = dual.drop(columns=["mean_reference", "mean_ratio_T_over_R"])

assert cell_choices(dual) == ["All", "1", "2", "3"] and cell_choices(None) == ["All"]
assert cell_choices(pd.DataFrame()) == ["All"]
big_labels = make(12, 2, nan_one=False)
assert cell_choices(big_labels)[:4] == ["All", "1", "2", "3"] and cell_choices(big_labels)[-1] == "12"
assert is_dual_profile(dual) and not is_dual_profile(single)
assert not is_dual_profile(dual.assign(mean_reference=np.nan))
assert not is_dual_profile(None)

f = profile_frames(dual, "2")
assert set(f["chart1"]["series"]) == {"Target", "Reference"}
assert set(f["chart2"]["series"]) == {"T/R"} and f["chart3"] is None
assert list(f["chart1"].columns) == ["center_pct", "value", "series"]

f = profile_frames(dual, "All")
assert set(f["chart1"]["series"]) == {"Cell 1", "Cell 2", "Cell 3"}
assert f["chart2"] is not None and f["chart3"] is not None
f = profile_frames(single, "All")
assert f["chart2"] is None and f["chart3"] is None and f["chart1"] is not None
assert profile_frames(single, "1")["chart2"] is None
assert set(profile_frames(single, "1")["chart1"]["series"]) == {"Target"}
assert not profile_frames(dual, "All")["chart1"]["value"].isna().any()
assert set(profile_frames(dual, "99")["chart1"]["series"]) == {"Cell 1", "Cell 2", "Cell 3"}
assert profile_frames(None, "All") == {"chart1": None, "chart2": None, "chart3": None}

assert pick_profile_table(dual, None).equals(dual)
assert pick_profile_table(dual, pd.DataFrame()).equals(dual)
sg = dual.assign(mean_target=dual["mean_target"] + 1)
assert pick_profile_table(dual, sg).equals(sg)
assert pick_profile_table(None, None) is None
payload = {"headers": list(dual.columns), "data": dual.values.tolist()}
assert pick_profile_table(payload, None) is not None

big = make(100, 30)
t = time.time()
profile_frames(big, "All")
assert time.time() - t < 3.0

print("OK test_profile_plots")
