#!/usr/bin/env python3
"""
DualCellQuant - Timelapse Tracking page.

To use:
    uv run python timelapseApp.py  # Launches Gradio UI
"""

from dualcellquant.ui_timelapse import build_timelapse_ui

if __name__ == "__main__":
    demo = build_timelapse_ui()
    demo.queue().launch()
