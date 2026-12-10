"""
Guard for the Cellpose diameter sliders (Step-by-step and Radial quick tabs).

Cellpose v4 has no size model: diameter=0 (-> None) means "no rescaling",
not auto-estimation, and zoomed-in images can need diameters well above 200
(e.g. ~300 for test/FKBP12/first11 row_C001Z001.tif).
"""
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
