# Timelapse Tracker: Project Split Design

## Overview

The Timelapse Tracking Gradio page (built on the `feature/timelapse-tracking-ui`
branch of dualCellQuant) is split out into its own standalone repository. The
new project depends on dualCellQuant's core library (segmentation, tracking)
via a `pip install git+https://github.com/fuji3to4/dualCellQuant.git`
dependency, and owns only the UI page, callback wiring, and page-specific
helpers.

Working name for the new repo/package: **timelapse-tracker** (placeholder —
final name not yet decided; safe to rename before first push).

## Goals

- A standalone project that can be `git clone`d and run independently of
  dualCellQuant's own UI (`ui.py`, `dualCellQuant.py`).
- Reuse dualCellQuant's already-stable core functions
  (`core.run_segmentation`, `tracking.track_sequence`) via a normal pip
  dependency, not a copy.
- Preserve the commit history of the files being moved.
- Leave dualCellQuant's `main` branch completely untouched.

## Non-goals

- No changes to dualCellQuant's `main` branch or its public API.
- No lightweight/slimmed-down extraction of dualCellQuant's dependencies
  (torch, cellpose, dinov3 are pulled in transitively as-is).
- No merge of `feature/timelapse-tracking-ui` into dualCellQuant's `main`.

## Architecture

**Boundary:** dualCellQuant `main` already contains `core.py` (segmentation)
and `tracking.py` (IoU + Hungarian matching) — both pre-existing, generic,
and reusable. These are consumed as an external dependency.

Everything that is specific to the Timelapse Tracking *page* — the Gradio
Blocks layout, event wiring, and small UI-side helpers — moves to the new
repo:

| File (current, on `feature/timelapse-tracking-ui`) | New location |
|---|---|
| `dualcellquant/ui_timelapse.py` | `timelapse_tracker/ui.py` |
| `dualcellquant/ui_callbacks_timelapse.py` | `timelapse_tracker/callbacks.py` |
| `dualcellquant/tracking_ui_utils.py` | `timelapse_tracker/utils.py` |
| `timelapseApp.py` | `app.py` |
| `test/test_timelapse_ui_build.py` | `test/test_ui_build.py` |
| `test/test_timelapse_callbacks.py` | `test/test_callbacks.py` |
| `test/test_timelapse_ui_utils.py` | `test/test_utils.py` (see note below) |
| `test/test_timelapse_event_wiring.py` | `test/test_event_wiring.py` |

**Special case — `label_image_by_id`:** this ID-stable colorizer was added to
`dualcellquant/visualization.py` on the feature branch but does **not** exist
on dualCellQuant's `main`. Since the new project only has access to `main`
via the pip git dependency, this function (≈15 lines) is copied into
`timelapse_tracker/visualization.py` as the new project's own code, rather
than merged back into dualCellQuant. `annotate_ids` (used for ID-number
overlay text) *does* exist on `main` and continues to be imported from the
installed `dualcellquant` package.

`test/test_timelapse_ui_utils.py`'s Test 7 (which exercises
`label_image_by_id`) moves along with the function and is re-pointed at
`timelapse_tracker.visualization.label_image_by_id` instead of
`dualcellquant.visualization.label_image_by_id`.

`test/test_tracking.py` (regression coverage for `tracking.py`) stays in
dualCellQuant — it tests core library code that remains there.

## Repository layout

```
timelapse-tracker/
  timelapse_tracker/
    __init__.py
    ui.py              # build_timelapse_ui()
    callbacks.py        # create_timelapse_callbacks() and pure callback fns
    utils.py             # natural_sort_key, build_mapping_csv, save_label_stack_tiff
    visualization.py    # label_image_by_id (copied, ID-stable palette)
  app.py                 # launch script: build_timelapse_ui().queue().launch()
  test/
    test_ui_build.py
    test_callbacks.py
    test_utils.py
    test_event_wiring.py
  pyproject.toml
  README.md
```

## Import changes

- `from dualcellquant.core import run_segmentation` — unchanged, now resolves
  to the pip-installed dualCellQuant package.
- `from dualcellquant.tracking import track_sequence` — unchanged, same
  reason.
- `from dualcellquant.visualization import annotate_ids` — unchanged.
- `from dualcellquant.tracking_ui_utils import natural_sort_key, ...` →
  `from timelapse_tracker.utils import natural_sort_key, ...`
- `from dualcellquant.visualization import label_image_by_id` →
  `from timelapse_tracker.visualization import label_image_by_id`
- `from dualcellquant.ui_callbacks_timelapse import create_timelapse_callbacks`
  (in `ui.py`) → `from timelapse_tracker.callbacks import create_timelapse_callbacks`

## Dependencies (`pyproject.toml`)

```toml
[project]
name = "timelapse-tracker"
dependencies = [
    "dualcellquant @ git+https://github.com/fuji3to4/dualCellQuant.git",
]
```

No other dependencies need to be listed explicitly — `gradio`, `pandas`,
`numpy`, `pillow`, `scipy` all come in transitively through the
`dualcellquant` dependency, along with `torch`, `cellpose`, and `dinov3`.

## Migration steps

1. `pip install git-filter-repo` (not currently installed locally).
2. Clone dualCellQuant into the new location
   (`C:\Users\fujii\Documents\App\timelapse-tracker`), check out
   `feature/timelapse-tracking-ui` as the sole branch.
3. Run `git filter-repo` restricted to the path list in the table above, so
   only the history of the moved files is retained.
4. Move/rename files per the Repository layout section; update imports per
   the Import changes section.
5. Write `pyproject.toml` with `dualcellquant` as a git dependency, plus a
   short `README.md`.
6. `uv sync` (or `pip install -e .`) in the new repo and run the moved test
   suite to confirm everything passes against the pip-installed
   `dualcellquant` package (not the local dualCellQuant checkout).
7. Create a new GitHub repository and push — **only after explicit
   confirmation at execution time**, per normal git safety practice.

## dualCellQuant repo — no action

- `main`: untouched.
- `feature/timelapse-tracking-ui`: left unmerged (already pushed to
  `origin`), kept as historical reference/backup. No deletion, no PR.

## Testing

The moved test files are plain executable scripts (no pytest), consistent
with dualCellQuant's existing convention (`uv run python test/<file>.py`).
After the migration, each moved test file must pass when run against the
pip-installed `dualcellquant` dependency (not a local path override), to
confirm the dependency boundary is real and not accidentally relying on a
local checkout.

## Decisions log (from brainstorming)

- Project name: undecided, `timelapse-tracker` used as placeholder.
- Dependency weight: pull in dualCellQuant's full dependency set as-is (no
  slimming).
- `label_image_by_id`: copied into the new project rather than merged back
  into dualCellQuant `main`.
- dualCellQuant's `feature/timelapse-tracking-ui` branch: left unmerged,
  untouched.
- History: preserved via `git filter-repo` path filtering rather than a
  clean/fresh git history.
- Local path: `C:\Users\fujii\Documents\App\timelapse-tracker`.
