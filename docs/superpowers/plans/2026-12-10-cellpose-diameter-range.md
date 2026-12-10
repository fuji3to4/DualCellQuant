# Cellpose Diameter Range Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Raise the Cellpose diameter slider cap from 200 to 1000 and relabel "0=auto" to "0=no rescale".

**Architecture:** This is a UI-only change to two `gr.Slider` definitions in `dualcellquant/ui.py`, plus the standalone test app and the README. `core.run_segmentation` is untouched.

**Tech Stack:** Python, Gradio 5, Cellpose 4.2 (`cpdino`)

**Spec:** `docs/superpowers/specs/2026-12-10-cellpose-diameter-range-design.md`

## Global Constraints

- Slider definition: `gr.Slider(0, 1000, value=0, step=1, label="Diameter (px, 0=no rescale)")`.
- Default stays 0. The `0 → None` mapping in `core.py` stays unchanged.
- Do not touch `bkp/`.

## Review Focus

- A saved settings or preset with diameter > 200 (e.g. 300) must load into both sliders without being clamped. This is covered because the test asserts `maximum == 1000` on both sliders.
- The quick-tab slider (`diameter_q`) previously had a different label ("Diameter (0=auto)"). It must now match exactly. The test asserts that exactly two components carry the new label.

---

### Task 1: Raise diameter cap and fix label

**Files:**
- Create: `test/test_diameter_slider.py`
- Modify: `dualcellquant/ui.py:183`, `dualcellquant/ui.py:709`
- Modify: `test/cellpose_app.py:107`
- Modify: `README.md:133`

**Interfaces:** none (leaf change).

- [ ] **Step 1: Write the failing test** `test/test_diameter_slider.py`, a script in the same style as `test/test_ui_event_wiring.py`:

```python
import sys
sys.path.insert(0, '.')
from dualcellquant.ui import build_ui

cfg = build_ui().get_config_file()
sliders = [c for c in cfg['components']
           if c.get('type') == 'slider'
           and str(c.get('props', {}).get('label', '')).startswith('Diameter')]
labels = [s['props']['label'] for s in sliders]
assert labels == ["Diameter (px, 0=no rescale)"] * 2, labels
for s in sliders:
    assert s['props']['maximum'] == 1000, s['props']
    assert s['props']['minimum'] == 0
    assert s['props']['value'] == 0
print("OK")
```

- [ ] **Step 2: Run and confirm it fails**

Run: `python test/test_diameter_slider.py`
Expected: AssertionError listing the old labels `['Diameter (px, 0=auto)', 'Diameter (0=auto)']`.

- [ ] **Step 3: Apply the Global Constraints slider definition** at `ui.py:183` (`diameter`) and `ui.py:709` (`diameter_q`), and also at `test/cellpose_app.py:107`.

- [ ] **Step 4: Update README.md:133.** Replace `Diameter (px, 0=auto)` with `Diameter (px, 0=no rescale, max 1000)`. Add a sub-bullet saying that Cellpose rescales the image so cells appear ~30 px wide, that 0 means no rescaling (Cellpose v4 has no automatic size estimation), and that for zoomed-in images the approximate cell diameter in px should be entered (e.g. ~300 for cells filling a 512 px field).

- [ ] **Step 5: Run the new test and the existing UI wiring test**

Run: `python test/test_diameter_slider.py && python test/test_ui_event_wiring.py`
Expected: both print OK and exit 0.

- [ ] **Step 6: Commit**

```bash
git add test/test_diameter_slider.py dualcellquant/ui.py test/cellpose_app.py README.md
git commit -m "feat: raise Cellpose diameter cap to 1000; relabel 0 as no rescale"
```
