"""
Image inputs are forced to 8-bit RGB by fixed bit-depth scaling (x255/65535).
"""
import os
import sys
sys.path.insert(0, '.')
import numpy as np
from PIL import Image

print("Test 1: to_8bit_rgb converts by fixed bit-depth scaling")
from dualcellquant.core import to_8bit_rgb

u16 = Image.fromarray(np.array([[0, 257, 32768, 65535]], dtype=np.uint16))
out = to_8bit_rgb(u16)
a = np.asarray(out)
assert out.mode == "RGB" and a.dtype == np.uint8
assert a[0, :, 0].tolist() == [0, 1, 128, 255], a[0, :, 0].tolist()
assert (a[..., 0] == a[..., 1]).all() and (a[..., 1] == a[..., 2]).all()
i32 = Image.fromarray(np.array([[0, 65535, 70000]], dtype=np.int32))
assert np.asarray(to_8bit_rgb(i32))[0, :, 0].tolist() == [0, 255, 255]
assert to_8bit_rgb(Image.new("RGB", (2, 2))) is None
assert to_8bit_rgb(None) is None
assert to_8bit_rgb(Image.new("RGBA", (2, 2), (10, 20, 30, 40))).getpixel((0, 0)) == (10, 20, 30)
assert to_8bit_rgb(Image.new("L", (2, 2), 7)).getpixel((0, 0)) == (7, 7, 7)
f = Image.fromarray(np.array([[0.0, 0.5, 1.0]], dtype=np.float32))
assert np.asarray(to_8bit_rgb(f))[0, :, 0].tolist() == [0, 128, 255]
f16 = Image.fromarray(np.array([[0.0, 32768.0, 65535.0]], dtype=np.float32))
assert np.asarray(to_8bit_rgb(f16))[0, :, 0].tolist() == [0, 128, 255]
print("  OK")

print("Test 2: the real 16-bit TIF converts to a usable 8-bit image")
real = "test/FKBP12/20261211083315/50nt ssDNA+[KG]5K.TIF"
if os.path.exists(real):
    r = to_8bit_rgb(Image.open(real))
    ra = np.asarray(r)
    assert r.mode == "RGB" and ra.dtype == np.uint8
    assert ra.mean() < 200, ra.mean()
    print("  OK")
else:
    print("  skipped (file absent)")

print("Test 3: the 4 image inputs keep native mode, save PNG, and convert on change")
import gradio as gr
from dualcellquant.ui import build_ui

demo = build_ui()
cfg = demo.get_config_file()
comps = {c['id']: c for c in cfg['components']}
deps = cfg['dependencies']
fns = list(demo.fns.values()) if isinstance(demo.fns, dict) else list(demo.fns)
inputs = [cid for cid, c in comps.items()
          if c.get('type') == 'image'
          and c.get('props', {}).get('label') in ("Target image", "Reference image")
          and c.get('props', {}).get('interactive') is not False]
assert len(inputs) == 4, [(cid, comps[cid]['props'].get('label')) for cid in inputs]
for cid in inputs:
    p = comps[cid]['props']
    assert p.get('image_mode') is None, (cid, p.get('image_mode'))
    assert p.get('format') == 'png', (cid, p.get('format'))
    hits = [i for i, d in enumerate(deps)
            if any(t[0] == cid and t[1] == 'change' for t in d['targets'])
            and d['inputs'] == [cid] and d['outputs'] == [cid] and d.get('backend_fn')]
    assert len(hits) == 1, (cid, hits)
    fn = fns[hits[0]].fn
    conv = fn(u16)
    assert isinstance(conv, Image.Image) and conv.mode == "RGB"
    noop = fn(Image.new("RGB", (2, 2)))
    assert isinstance(noop, dict) and 'value' not in noop, noop
    assert fn(None) == gr.update() or (isinstance(fn(None), dict) and 'value' not in fn(None))
print("  OK")
print("OK test_input_8bit")
