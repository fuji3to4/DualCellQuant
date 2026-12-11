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

print("Test 3: the 4 image inputs keep native mode, save PNG, convert on change, show a notice")
import gradio as gr
from dualcellquant.core import conversion_notice
from dualcellquant.ui import build_ui

msg = conversion_notice(u16)
assert msg and "16-bit" in msg and "8-bit" in msg and "65535" in msg, msg
assert conversion_notice(Image.new("RGB", (2, 2))) is None
assert conversion_notice(Image.new("RGBA", (2, 2))) is None   # still 8-bit: no notice
assert conversion_notice(Image.new("L", (2, 2))) is None
assert conversion_notice(None) is None
assert "32-bit" in conversion_notice(i32) and "float" in conversion_notice(f).lower()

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
notices = set()
for cid in inputs:
    p = comps[cid]['props']
    assert p.get('image_mode') is None, (cid, p.get('image_mode'))
    assert p.get('format') == 'png', (cid, p.get('format'))
    hits = [i for i, d in enumerate(deps)
            if any(t[0] == cid and t[1] == 'change' for t in d['targets'])
            and d['inputs'][0] == cid and d['outputs'][0] == cid and d.get('backend_fn')]
    assert len(hits) == 1, (cid, hits)
    d = deps[hits[0]]
    notice_id, state_id = d['outputs'][1], d['outputs'][2]
    assert d['inputs'] == [cid, state_id], d['inputs']
    assert comps[notice_id]['type'] == 'markdown' and comps[notice_id]['props'].get('visible') is False
    notices.add(notice_id)
    fn = fns[hits[0]].fn
    # 16-bit upload -> converted image, notice shown, signature stored
    img_out, note, sig = fn(u16, None)
    assert isinstance(img_out, Image.Image) and img_out.mode == "RGB"
    assert note['visible'] is True and "16-bit" in note['value'] and sig
    # write-back of that same converted image -> image no-op, notice kept, sig kept
    img2, note2, sig2 = fn(img_out, sig)
    assert isinstance(img2, dict) and 'value' not in img2
    assert 'visible' not in note2 and 'value' not in note2 and sig2 == sig
    # a different 8-bit image -> notice hidden, sig cleared
    img3, note3, sig3 = fn(Image.new("RGB", (3, 3), (9, 9, 9)), sig)
    assert isinstance(img3, dict) and 'value' not in img3
    assert note3['visible'] is False and sig3 is None
    # cleared image -> notice hidden
    _, note4, sig4 = fn(None, sig)
    assert note4['visible'] is False and sig4 is None
assert len(notices) == 4
print("  OK")
print("OK test_input_8bit")
