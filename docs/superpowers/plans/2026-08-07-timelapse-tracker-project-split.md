# Timelapse Tracker: Project Split Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extract the Timelapse Tracking Gradio page out of dualCellQuant into a standalone repo (`timelapse-tracker`, placeholder name) at `C:\Users\fujii\Documents\App\timelapse-tracker`, which consumes dualCellQuant's core library via `pip install git+https://github.com/fuji3to4/dualCellQuant.git` instead of owning a copy of it.

**Architecture:** History-preserving extraction with `git filter-repo`, restricted to the files that are genuinely UI-page-specific. `core.py` and `tracking.py` stay in dualCellQuant and are consumed as an external dependency; `label_image_by_id` (added on the feature branch, not on dualCellQuant's `main`) is copied into the new repo's own small `visualization.py` rather than merged back.

**Tech Stack:** Python 3.11+, Gradio, uv (package manager), git-filter-repo (one-time history-extraction tool), same plain-script test convention as dualCellQuant (no pytest).

## Global Constraints

- Do not modify dualCellQuant's `main` branch or its public API. (spec)
- `feature/timelapse-tracking-ui` on dualCellQuant stays unmerged and untouched — it's already pushed to `origin` and serves only as historical reference. (spec)
- Pull in dualCellQuant's full dependency set as-is; no slimming/splitting of torch/cellpose/dinov3. (spec)
- `label_image_by_id` is copied into the new repo, not merged back into dualCellQuant. (spec)
- History for the moved files is preserved via `git filter-repo` path filtering, not a fresh/clean history. (spec)
- New repo local path: `C:\Users\fujii\Documents\App\timelapse-tracker`. (spec)
- Project/package name `timelapse-tracker` / `timelapse_tracker` is a placeholder — safe to rename before first GitHub push, but do not block on renaming now. (spec)
- Tests are plain executable scripts run via `uv run python test/<file>.py` — no pytest. (dualCellQuant project convention, carried over)
- Creating the GitHub repo and pushing requires explicit user confirmation at execution time — never run automatically. (git safety protocol)
- torch/torchvision resolve to **CPU wheels** (`https://download.pytorch.org/whl/cpu`), not dualCellQuant's CUDA index — this dev machine has no CUDA-capable GPU (confirmed: dualCellQuant's own installed `torch==2.13.0+cu130` reports `torch.cuda.is_available() == False`). Discovered mid-execution (user correction during Task 2), not part of the original spec. `[tool.uv.sources]`/`[tool.uv.index]` are per-project in uv and do not propagate from a git dependency to its consumer, so overriding this only in the new project's own `pyproject.toml` is sufficient — dualCellQuant's own config is untouched.

---

## File Structure

New repo (`timelapse-tracker/`), final state:

```
timelapse-tracker/
  .gitignore
  pyproject.toml
  README.md
  app.py                        # was timelapseApp.py
  timelapse_tracker/
    __init__.py                 # new
    ui.py                       # was dualcellquant/ui_timelapse.py
    callbacks.py                # was dualcellquant/ui_callbacks_timelapse.py
    utils.py                    # was dualcellquant/tracking_ui_utils.py
    visualization.py            # new — label_image_by_id copied from dualCellQuant
  test/
    test_ui_build.py            # was test/test_timelapse_ui_build.py
    test_callbacks.py           # was test/test_timelapse_callbacks.py
    test_utils.py                # was test/test_timelapse_ui_utils.py
    test_event_wiring.py         # was test/test_timelapse_event_wiring.py
```

Each file's job:
- `timelapse_tracker/utils.py` — pure-logic helpers (`natural_sort_key`, `build_mapping_csv`, `save_label_stack_tiff`), no dualcellquant or Gradio imports.
- `timelapse_tracker/visualization.py` — `label_image_by_id`, the ID-stable colorizer used to render tracked frames.
- `timelapse_tracker/callbacks.py` — all Gradio callback logic, imports `run_segmentation`/`track_sequence`/`annotate_ids` from the installed `dualcellquant` package, and `natural_sort_key`/etc. from `timelapse_tracker.utils`.
- `timelapse_tracker/ui.py` — `build_timelapse_ui()`, the Gradio Blocks layout; wires `timelapse_tracker.callbacks.create_timelapse_callbacks`.
- `app.py` — launch script (`build_timelapse_ui().queue().launch()`).

---

### Task 1: History-preserving extraction into the new repo

**Files:**
- Create (via git, not Edit/Write): new git repository at `C:\Users\fujii\Documents\App\timelapse-tracker`

**Interfaces:**
- Produces: a git repo at the new path, single branch `main`, containing only the history of these 8 paths (as they existed on `feature/timelapse-tracking-ui`):
  - `dualcellquant/ui_timelapse.py`
  - `dualcellquant/ui_callbacks_timelapse.py`
  - `dualcellquant/tracking_ui_utils.py`
  - `timelapseApp.py`
  - `test/test_timelapse_ui_build.py`
  - `test/test_timelapse_callbacks.py`
  - `test/test_timelapse_ui_utils.py`
  - `test/test_timelapse_event_wiring.py`

- [ ] **Step 1: Install git-filter-repo**

```bash
pip install git-filter-repo
git filter-repo --version
```

Expected: prints a version number (e.g. `git-filter-repo 2.x.x`). If it still says "'filter-repo' is not a git command", the pip Scripts directory isn't on PATH — locate it with `python -m site --user-site` (or check your venv's Scripts dir) and add it to PATH before continuing.

- [ ] **Step 2: Fresh single-branch clone of dualCellQuant**

```bash
git clone --single-branch --branch feature/timelapse-tracking-ui "C:\Users\fujii\Documents\App\dualCellQuant" "C:\Users\fujii\Documents\App\timelapse-tracker"
cd "C:\Users\fujii\Documents\App\timelapse-tracker"
git branch -vv
```

Expected: one local branch, `feature/timelapse-tracking-ui`, at commit `add21e3` (or later if more work has landed there since).

- [ ] **Step 3: Filter history down to the 8 relevant paths**

```bash
git filter-repo --path dualcellquant/ui_timelapse.py --path dualcellquant/ui_callbacks_timelapse.py --path dualcellquant/tracking_ui_utils.py --path timelapseApp.py --path test/test_timelapse_ui_build.py --path test/test_timelapse_callbacks.py --path test/test_timelapse_ui_utils.py --path test/test_timelapse_event_wiring.py
```

Expected: filter-repo reports how many commits it rewrote and finishes without error. If it refuses citing "not a fresh clone", delete the `timelapse-tracker` directory and redo Step 2 exactly — do not pass `--force` to paper over it, since that check exists to prevent accidentally filtering a repo with uncommitted work.

- [ ] **Step 4: Rename branch to `main`, verify final state**

```bash
git branch -m feature/timelapse-tracking-ui main
git log --oneline
git remote -v
ls
```

Expected:
- `git log --oneline` shows only commits that touched the 8 filtered paths (a subset of the original branch's commits).
- `git remote -v` prints nothing — filter-repo removes the `origin` remote by design, so there's no risk of accidentally pushing filtered history back to dualCellQuant.
- `ls` shows exactly `dualcellquant/` (containing only `ui_timelapse.py`, `ui_callbacks_timelapse.py`, `tracking_ui_utils.py`), `test/` (containing only the 4 filtered test files), and `timelapseApp.py`. No `docs/`, no `README.md`, no other dualCellQuant source files.

No commit needed for this task — `git filter-repo` already rewrote and left the repo in a committed state matching history.

---

### Task 2: Project scaffolding — pyproject.toml, README, .gitignore, first install

**Files:**
- Create: `C:\Users\fujii\Documents\App\timelapse-tracker\pyproject.toml`
- Create: `C:\Users\fujii\Documents\App\timelapse-tracker\.gitignore`
- Create: `C:\Users\fujii\Documents\App\timelapse-tracker\README.md`

**Interfaces:**
- Produces: a working `uv` environment in the new repo with `dualcellquant` (and its transitive deps: torch, cellpose, dinov3, gradio, pandas, scipy, etc.) installed and importable.

- [ ] **Step 1: Write pyproject.toml**

This dev machine has no CUDA-capable GPU (dualCellQuant's own installed `torch==2.13.0+cu130` reports `torch.cuda.is_available() == False`), so unlike dualCellQuant's own `pyproject.toml`, this points `torch`/`torchvision` at PyTorch's CPU wheel index instead of the `cu130` CUDA index — smaller download, and there's no GPU on this machine to benefit from CUDA wheels anyway. `[tool.uv.sources]`/`[tool.uv.index]` are per-project in uv and do not propagate from a git dependency to its consumer, so this override only needs to live here, not in dualCellQuant.

```toml
[project]
name = "timelapse-tracker"
version = "0.1.0"
description = "Standalone timelapse cell tracking UI: Cellpose-SAM segmentation + IoU/Hungarian cell-ID tracking across frames, built on dualCellQuant's core library."
authors = [{ name = "fuji3to4", email = "sfujii@bio.kyutech.ac.jp" }]
requires-python = ">=3.11,<4"
readme = "README.md"
dependencies = [
    "dualcellquant @ git+https://github.com/fuji3to4/dualCellQuant.git",
]

[tool.uv]
package = false
override-dependencies = [
    "torch>=2.8,<3.0",
    "torchvision>=0.23,<1.0",
]
index = [
    { name = "torch_cpu", url = "https://download.pytorch.org/whl/cpu", explicit = true },
]

[tool.uv.sources]
torch = { index = "torch_cpu" }
torchvision = { index = "torch_cpu" }
```

`override-dependencies` is required here, not optional: `torch`/`torchvision` are *transitive* deps (pulled in via `dualcellquant`, not listed directly in this project's `dependencies`), and uv's `[tool.uv.sources]`/`[tool.uv.index]` overrides only apply to the root project's own *direct* dependencies (a documented uv limitation — astral-sh/uv#11388, #13774). Without `override-dependencies`, `dualcellquant`'s own `torch_cu130` pin silently wins and the CPU-index swap has no effect. Discovered and fixed during Task 2's execution.

- [ ] **Step 2: Write .gitignore**

The filtered repo carries no `.gitignore` (it lived at dualCellQuant's root, outside the filtered path list).

```gitignore
__pycache__/
*.pyc
.venv/
.python-version
```

- [ ] **Step 3: Write README.md**

```markdown
# timelapse-tracker

Standalone Gradio app for timelapse cell tracking: upload a stack of
single-channel timelapse frames, segment each with Cellpose-SAM, then track
cell IDs across frames using IoU-threshold + Hungarian matching.

Core segmentation (`dualcellquant.core.run_segmentation`) and tracking
(`dualcellquant.tracking.track_sequence`) come from
[dualCellQuant](https://github.com/fuji3to4/dualCellQuant), installed here
as a regular git dependency. This repo owns only the timelapse-specific
Gradio page, callback wiring, and export helpers.

## Setup

```bash
uv sync
```

This installs `dualcellquant` (and its dependencies: torch, cellpose,
dinov3) from git, plus this project's own light dependencies. First run
downloads several GB and can take 10+ minutes.

## Run

```bash
uv run python app.py
```

Opens a local Gradio server. Workflow: upload frames -> order them ->
segment all -> track -> review frame-by-frame -> export tracked label
stack (TIFF) and ID mapping (CSV).

## Tests

Plain executable scripts, no pytest:

```bash
uv run python test/test_utils.py
uv run python test/test_callbacks.py
uv run python test/test_ui_build.py
uv run python test/test_event_wiring.py
```
```

- [ ] **Step 4: Install (first sync — heavy, one-time)**

```bash
uv sync
```

Expected: completes successfully. This is a large download (torch CUDA wheels, cellpose, dinov3 build) — allow a long timeout (run in background if your tooling supports it) rather than assuming failure from slowness alone.

- [ ] **Step 5: Verify the core dependency boundary works**

```bash
uv run python -c "from dualcellquant.core import run_segmentation; from dualcellquant.tracking import track_sequence; from dualcellquant.visualization import annotate_ids; print('core imports OK')"
```

Expected: prints `core imports OK` with no `ImportError`/`ModuleNotFoundError`.

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml uv.lock .gitignore README.md
git commit -m "chore: scaffold project, add dualcellquant as a git dependency"
```

---

### Task 3: Move `utils.py` and add `visualization.py` (ID-stable colorizer)

**Files:**
- Create: `timelapse_tracker/__init__.py`
- Move: `dualcellquant/tracking_ui_utils.py` -> `timelapse_tracker/utils.py`
- Create: `timelapse_tracker/visualization.py`
- Move: `test/test_timelapse_ui_utils.py` -> `test/test_utils.py`

**Interfaces:**
- Consumes: nothing from other tasks.
- Produces: `timelapse_tracker.utils.natural_sort_key(filename: str) -> list`, `timelapse_tracker.utils.build_mapping_csv(mapping_dfs: List[pd.DataFrame]) -> pd.DataFrame`, `timelapse_tracker.utils.save_label_stack_tiff(labels_list: List[np.ndarray]) -> str`, `timelapse_tracker.visualization.label_image_by_id(masks: np.ndarray, palette: Optional[list] = None) -> Image.Image` — Task 4 imports all four of these.

- [ ] **Step 1: Create the package directory**

```bash
mkdir timelapse_tracker
```

- [ ] **Step 2: Create `timelapse_tracker/__init__.py`**

```python
"""timelapse_tracker: standalone Timelapse Tracking Gradio page."""
```

- [ ] **Step 3: Move tracking_ui_utils.py into the package**

```bash
git mv dualcellquant/tracking_ui_utils.py timelapse_tracker/utils.py
```

No import edits needed — `tracking_ui_utils.py` has no `dualcellquant`-internal imports (only `re`, `tempfile`, `numpy`, `pandas`, `PIL`).

- [ ] **Step 4: Create `timelapse_tracker/visualization.py`**

Copied from `dualcellquant/visualization.py`'s `label_image_by_id` (which exists only on dualCellQuant's `feature/timelapse-tracking-ui` branch, not on `main`, so it isn't available via the pip dependency):

```python
"""ID-stable colorizer for the Timelapse Tracking page.

Unlike skimage-based rank colorizers (which assign colors by rank among the
labels present in a single call), this makes the same absolute label ID
render as the same color across separate calls — required here because
label_image_by_id is applied independently to each frame's tracked labels.
"""
from typing import Optional

import numpy as np
from PIL import Image

_ID_STABLE_PALETTE = [
    (228, 26, 28), (55, 126, 184), (77, 175, 74), (152, 78, 163),
    (255, 127, 0), (255, 255, 51), (166, 86, 40), (247, 129, 191),
    (153, 153, 153), (23, 190, 207),
]


def label_image_by_id(masks: np.ndarray, palette: Optional[list] = None) -> Image.Image:
    pal = palette if palette is not None else _ID_STABLE_PALETTE
    out = np.zeros((*masks.shape, 3), dtype=np.uint8)
    for lab in np.unique(masks):
        if lab == 0:
            continue
        out[masks == lab] = pal[int(lab) % len(pal)]
    return Image.fromarray(out)
```

- [ ] **Step 5: Move the test file and confirm it fails on the old import paths**

```bash
git mv test/test_timelapse_ui_utils.py test/test_utils.py
uv run python test/test_utils.py
```

Expected: FAIL with `ModuleNotFoundError: No module named 'dualcellquant.tracking_ui_utils'` (the test file still has its old import lines at this point).

- [ ] **Step 6: Fix the test's imports**

In `test/test_utils.py`, change:

```python
from dualcellquant.tracking_ui_utils import natural_sort_key, build_mapping_csv, save_label_stack_tiff
from dualcellquant.visualization import label_image_by_id
```

to:

```python
from timelapse_tracker.utils import natural_sort_key, build_mapping_csv, save_label_stack_tiff
from timelapse_tracker.visualization import label_image_by_id
```

- [ ] **Step 7: Run the test again, verify it passes**

```bash
uv run python test/test_utils.py
```

Expected: ends with `All timelapse utility tests passed`.

- [ ] **Step 8: Commit**

```bash
git add timelapse_tracker/__init__.py timelapse_tracker/utils.py timelapse_tracker/visualization.py test/test_utils.py
git commit -m "refactor: move tracking_ui_utils into timelapse_tracker package, add ID-stable colorizer"
```

---

### Task 4: Move `callbacks.py`

**Files:**
- Move: `dualcellquant/ui_callbacks_timelapse.py` -> `timelapse_tracker/callbacks.py`
- Move: `test/test_timelapse_callbacks.py` -> `test/test_callbacks.py`

**Interfaces:**
- Consumes: `timelapse_tracker.utils.{natural_sort_key, build_mapping_csv, save_label_stack_tiff}`, `timelapse_tracker.visualization.label_image_by_id` (Task 3); `dualcellquant.core.run_segmentation`, `dualcellquant.tracking.track_sequence`, `dualcellquant.visualization.annotate_ids` (external pip dependency).
- Produces: `timelapse_tracker.callbacks.create_timelapse_callbacks(components: dict) -> None` and the pure functions `frames_from_upload`, `apply_manual_order`, `segment_all_frames`, `track_all_frames`, `render_frame`, `export_tracked_tiff`, `export_mapping_csv` — Task 5 imports `create_timelapse_callbacks`.

- [ ] **Step 1: Move the file, confirm it fails on the old import paths**

```bash
git mv dualcellquant/ui_callbacks_timelapse.py timelapse_tracker/callbacks.py
uv run python -c "import timelapse_tracker.callbacks"
```

Expected: FAIL with `ModuleNotFoundError: No module named 'dualcellquant.tracking_ui_utils'`.

- [ ] **Step 2: Fix imports in `timelapse_tracker/callbacks.py`**

Change:

```python
from dualcellquant.tracking_ui_utils import natural_sort_key, build_mapping_csv, save_label_stack_tiff
from dualcellquant.core import run_segmentation
from dualcellquant.tracking import track_sequence
from dualcellquant.visualization import label_image_by_id, annotate_ids
```

to:

```python
from timelapse_tracker.utils import natural_sort_key, build_mapping_csv, save_label_stack_tiff
from dualcellquant.core import run_segmentation
from dualcellquant.tracking import track_sequence
from dualcellquant.visualization import annotate_ids
from timelapse_tracker.visualization import label_image_by_id
```

- [ ] **Step 3: Verify the import now succeeds**

```bash
uv run python -c "import timelapse_tracker.callbacks; print('callbacks import OK')"
```

Expected: prints `callbacks import OK`.

- [ ] **Step 4: Move the test file and fix its imports**

```bash
git mv test/test_timelapse_callbacks.py test/test_callbacks.py
```

In `test/test_callbacks.py`, change:

```python
from dualcellquant.ui_callbacks_timelapse import frames_from_upload, apply_manual_order
```

to:

```python
from timelapse_tracker.callbacks import frames_from_upload, apply_manual_order
```

and change:

```python
import dualcellquant.ui_callbacks_timelapse as cb
```

to:

```python
import timelapse_tracker.callbacks as cb
```

- [ ] **Step 5: Run the test, verify it passes**

```bash
uv run python test/test_callbacks.py
```

Expected: ends with `All Track/Review/Export callback tests passed` (13 sub-tests total, no errors). This test monkeypatches `cb.run_segmentation` for the segmentation tests, so it does not require GPU or an actual Cellpose model download.

- [ ] **Step 6: Commit**

```bash
git add timelapse_tracker/callbacks.py test/test_callbacks.py
git commit -m "refactor: move ui_callbacks_timelapse into timelapse_tracker package"
```

---

### Task 5: Move `ui.py`, clean up the now-empty `dualcellquant/` directory

**Files:**
- Move: `dualcellquant/ui_timelapse.py` -> `timelapse_tracker/ui.py`
- Move: `test/test_timelapse_ui_build.py` -> `test/test_ui_build.py`
- Remove: `dualcellquant/` (now empty)

**Interfaces:**
- Consumes: `timelapse_tracker.callbacks.create_timelapse_callbacks` (Task 4).
- Produces: `timelapse_tracker.ui.build_timelapse_ui() -> gr.Blocks` — Task 6 imports this.

- [ ] **Step 1: Move the file, confirm it fails on the old import path**

```bash
git mv dualcellquant/ui_timelapse.py timelapse_tracker/ui.py
uv run python -c "import timelapse_tracker.ui"
```

Expected: FAIL with `ModuleNotFoundError: No module named 'dualcellquant.ui_callbacks_timelapse'`.

- [ ] **Step 2: Fix the import in `timelapse_tracker/ui.py`**

Change:

```python
from dualcellquant.ui_callbacks_timelapse import create_timelapse_callbacks
```

to:

```python
from timelapse_tracker.callbacks import create_timelapse_callbacks
```

- [ ] **Step 3: Remove the now-empty dualcellquant/ directory**

```bash
ls dualcellquant
```

Expected: empty. Then:

```bash
rmdir dualcellquant
```

- [ ] **Step 4: Move the test file and fix its import**

```bash
git mv test/test_timelapse_ui_build.py test/test_ui_build.py
```

In `test/test_ui_build.py`, change:

```python
from dualcellquant.ui_timelapse import build_timelapse_ui
```

to:

```python
from timelapse_tracker.ui import build_timelapse_ui
```

- [ ] **Step 5: Run the test, verify it passes**

```bash
uv run python test/test_ui_build.py
```

Expected: ends with `All timelapse UI build smoke tests passed`.

- [ ] **Step 6: Commit**

```bash
git add timelapse_tracker/ui.py test/test_ui_build.py
git commit -m "refactor: move ui_timelapse into timelapse_tracker package, drop empty dualcellquant/ dir"
```

---

### Task 6: Move `app.py`, wire up the event-wiring regression test

**Files:**
- Move: `timelapseApp.py` -> `app.py`
- Move: `test/test_timelapse_event_wiring.py` -> `test/test_event_wiring.py`

**Interfaces:**
- Consumes: `timelapse_tracker.ui.build_timelapse_ui` (Task 5).
- Produces: a runnable entry point (`uv run python app.py`).

- [ ] **Step 1: Move the launch script, confirm it fails on the old import path**

```bash
git mv timelapseApp.py app.py
uv run python -c "import app"
```

Expected: FAIL with `ModuleNotFoundError: No module named 'dualcellquant.ui_timelapse'`.

- [ ] **Step 2: Fix the import in `app.py`**

Change:

```python
from dualcellquant.ui_timelapse import build_timelapse_ui
```

to:

```python
from timelapse_tracker.ui import build_timelapse_ui
```

(The rest of `app.py` — the `if __name__ == "__main__":` launch block — is unchanged.)

- [ ] **Step 3: Verify the import now succeeds**

```bash
uv run python -c "import app; print('app import OK')"
```

Expected: prints `app import OK` (the `if __name__ == "__main__":` guard means this does not start the Gradio server).

- [ ] **Step 4: Move the test file and fix its import**

```bash
git mv test/test_timelapse_event_wiring.py test/test_event_wiring.py
```

In `test/test_event_wiring.py`, change:

```python
from dualcellquant.ui_timelapse import build_timelapse_ui
```

to:

```python
from timelapse_tracker.ui import build_timelapse_ui
```

- [ ] **Step 5: Run the test, verify it passes**

```bash
uv run python test/test_event_wiring.py
```

Expected: ends with `All timelapse UI event wiring regression tests passed`.

- [ ] **Step 6: Commit**

```bash
git add app.py test/test_event_wiring.py
git commit -m "refactor: move timelapseApp into app.py entry point"
```

---

### Task 7: Full regression, smoke-launch, final structure check

**Files:** none created/modified unless a check below turns up a problem.

**Interfaces:** none new — this task only verifies Tasks 1-6 integrate correctly.

- [ ] **Step 1: Run the full test suite in one pass**

```bash
uv run python test/test_utils.py
uv run python test/test_callbacks.py
uv run python test/test_ui_build.py
uv run python test/test_event_wiring.py
```

Expected: all four print their final "All ... passed" line, no tracebacks.

- [ ] **Step 2: Confirm the repo layout matches the design**

```bash
git status
ls
ls timelapse_tracker
ls test
```

Expected: `git status` is clean (nothing uncommitted); top-level has `app.py`, `pyproject.toml`, `uv.lock`, `.gitignore`, `README.md`, `timelapse_tracker/`, `test/` — no leftover `dualcellquant/`; `timelapse_tracker/` has `__init__.py`, `ui.py`, `callbacks.py`, `utils.py`, `visualization.py`; `test/` has exactly `test_ui_build.py`, `test_callbacks.py`, `test_utils.py`, `test_event_wiring.py`.

- [ ] **Step 3: Smoke-launch the real app**

```bash
uv run python app.py
```

Expected: Gradio prints `Running on local URL: http://127.0.0.1:7860` (or similar) with no startup traceback. Stop it (Ctrl+C) once confirmed — this step only checks that the server boots against the pip-installed `dualcellquant` package, not a full UI walkthrough (no behavior changed from the original page, which was already exercised).

- [ ] **Step 4: No commit expected**

This task is verification-only. If Step 1-3 reveal a problem, fix it as part of whichever earlier task it belongs to and re-commit there, rather than adding a new fixup commit here.

---

### Task 8: Create the GitHub repository and push

**Files:** none.

**Interfaces:** none.

🛑 **Do not run the commands in this task automatically.** Creating a new GitHub repository and pushing to it is a "visible to others" action under this project's git safety protocol. Present the plan below to the user and wait for their explicit go-ahead before running anything.

- [ ] **Step 1: Confirm the final project name with the user**

`timelapse-tracker` has been a placeholder throughout this plan (see Global Constraints). Confirm the final repo/package name before creating anything public. If it changes, rename the local directory and update `pyproject.toml`'s `name` field and `README.md`'s title before proceeding.

- [ ] **Step 2: Create the GitHub repository (after user confirmation)**

```bash
gh repo create <owner>/<repo-name> --private --source=. --remote=origin
```

(Use `--public` instead of `--private` if the user wants it public — ask, don't assume.)

- [ ] **Step 3: Push (after user confirmation)**

```bash
git push -u origin main
```

- [ ] **Step 4: Report the new repo URL back to the user**

```bash
gh repo view --web=false --json url -q .url
```
