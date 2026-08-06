"""
Pure-logic helpers for the Timelapse Tracking page (dualcellquant/ui_timelapse.py).
No Gradio imports here — these are unit-testable independent of any UI runtime.
"""
from __future__ import annotations

import re
import tempfile
from typing import List, Optional

import numpy as np
import pandas as pd
from PIL import Image

_MAPPING_COLUMNS = ["curr_id", "assigned_prev_id", "IoU"]


def natural_sort_key(filename: str) -> list:
    """Numeric-aware, case-insensitive sort key: 'frame2' sorts before 'frame10'."""
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", filename)]


def build_mapping_csv(mapping_dfs: List[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate per-frame ID-mapping DataFrames (as returned by
    tracking.track_sequence) into one table with a leading 'frame' column
    (0-indexed: the position of that mapping in the input list).
    """
    if not mapping_dfs:
        return pd.DataFrame(columns=["frame"] + _MAPPING_COLUMNS)
    parts = []
    for i, df in enumerate(mapping_dfs):
        part = df.copy()
        part.insert(0, "frame", i)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def save_label_stack_tiff(labels_list: List[np.ndarray]) -> str:
    """Write a list of 2D integer label arrays as one multi-page TIFF.

    Uses uint16 if every label fits (matches visualization.save_label_tiff's
    dtype rule), otherwise float32 for the whole stack so every page shares
    one dtype.
    """
    if not labels_list:
        raise ValueError("labels_list must not be empty")
    global_max = max((int(a.max()) if a.size > 0 else 0) for a in labels_list)
    dtype = np.uint16 if global_max <= 65535 else np.float32
    frames = [Image.fromarray(a.astype(dtype, copy=False)) for a in labels_list]
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix="_tracked_labels.tif")
    tmp.close()
    frames[0].save(tmp.name, save_all=True, append_images=frames[1:])
    return tmp.name
