"""Export paper figures from Matplotlib SVG with outlined fonts to Windows EMF.

Only embedded opaque images are rasterized. Paths, markers and glyphs use
the project's native GDI painter on a 64-units-per-point reference device.
"""
from pathlib import Path
from collections import Counter
from xml.etree import ElementTree
import base64
import ctypes
import io
import struct
import tempfile

from PIL import Image

from . import svg_paths as vector

gdi = vector.g
svg_tag = "{http://www.w3.org/2000/svg}"
stretch_dib = gdi.bind("StretchDIBits", gdi.INT, gdi.HANDLE, *([gdi.INT] * 8),
                       gdi.PTR, ctypes.POINTER(gdi.BitmapInfo), gdi.UINT, gdi.DWORD)
set_stretch_mode = gdi.bind("SetStretchBltMode", gdi.INT, gdi.HANDLE, gdi.INT)


def image_markers(root):
    """Use paths as placeholders so the path reader applies all ancestor transforms."""
    bitmaps = {}
    for index, node in enumerate(root.iter(svg_tag + "image"), 1):
        href = node.get("{http://www.w3.org/1999/xlink}href") or node.attrib["href"]
        with Image.open(io.BytesIO(base64.b64decode(href.split(",", 1)[1]))) as image:
            rgba = image.convert("RGBA")
            if rgba.getchannel("A").getextrema() != (255, 255):
                raise ValueError("Use an opaque image for the optical and SAR examples.")
            marker = f"#{index:02x}02f7"
            bitmaps[marker] = rgba.convert("RGB")
        x, y, width, height = (float(node.get(k, 0)) for k in ("x","y","width","height"))
        node.tag = svg_tag + "path"
        node.set("d", f"M {x} {y} L {x+width} {y} L {x} {y+height} Z")
        node.set("style", "fill: " + marker)
    return bitmaps


def paint_bitmap(dc, item, image):
    origin, right, bottom = (op[1][0] for op in item["commands"][:3])
    if abs(origin[0] - bottom[0]) > 1e-5 or abs(origin[1] - right[1]) > 1e-5:
        raise ValueError("Expected an axis-aligned optical or SAR thumbnail.")
    if right[0] < origin[0]:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if bottom[1] < origin[1]:
        image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    x0, x1 = sorted(map(gdi.unit, (origin[0], right[0])))
    y0, y1 = sorted(map(gdi.unit, (origin[1], bottom[1])))
    payload = image.tobytes("raw", "BGRX")
    buffer = ctypes.create_string_buffer(payload)
    info = gdi.BitmapInfo(ctypes.sizeof(gdi.BitmapInfo), image.width, -image.height,
                          1, 32, 0, len(payload), 0, 0, 0, 0)
    state = vector.save_dc(dc)
    try:
        for bounds in item["clips"]:
            vector.clip_rect(dc, *map(gdi.unit, bounds))
        set_stretch_mode(dc, 4)
        result = stretch_dib(dc, x0, y0, x1-x0, y1-y0, 0, 0, image.width, image.height,
                             buffer, ctypes.byref(info), 0, 0xCC0020)
        if result in (0, -1):
            raise OSError("StretchDIBits failed to record an image.")
    finally:
        vector.restore_dc(dc, state)


def export_svg(svg_path, emf_path):
    svg_path, emf_path = Path(svg_path), Path(emf_path)
    root = ElementTree.parse(svg_path).getroot()
    x, y, width, height = map(float, root.get("viewBox").split())
    if x or y or root.find(".//" + svg_tag + "text") is not None:
        raise ValueError("Export with svg.fonttype='path' and a zero-origin viewBox.")
    # Matplotlib defines the space glyph as a path without an outline.
    for path in root.iter(svg_tag + "path"):
        if not path.get("d"):
            path.set("d", "M 0 0")
            path.set("style", "fill: none; stroke: none")
    bitmaps = image_markers(root)
    drawing = list(vector.primitives(root))
    original_scale = gdi.SCALE
    gdi.SCALE = 64
    try:
        with tempfile.TemporaryDirectory() as tmp:
            recording = Path(tmp) / "native.emf"
            dc = gdi.require(gdi.create_meta(None, str(recording), None, None), "CreateEnhMetaFile")
            try:
                start = 0
                for index, item in enumerate(drawing):
                    marker = item["style"].get("fill")
                    if marker in bitmaps:
                        vector.paint_native(dc, drawing[start:index])
                        paint_bitmap(dc, item, bitmaps[marker])
                        start = index + 1
                vector.paint_native(dc, drawing[start:])
            finally:
                gdi.delete_meta(gdi.require(gdi.close_meta(dc), "CloseEnhMetaFile"))
            data = bytearray(recording.read_bytes())
        struct.pack_into("<4i", data, 8, 0, 0, gdi.unit(width)-1, gdi.unit(height)-1)
        struct.pack_into("<4i", data, 24, 0, 0, round(width*2540/72), round(height*2540/72))
        struct.pack_into("<4i", data, 72, gdi.SCALE*720, gdi.SCALE*720, 254, 254)
        if struct.unpack_from("<I", data, 4)[0] >= 108:
            struct.pack_into("<2i", data, 100, 254000, 254000)
    finally:
        gdi.SCALE = original_scale
    counts = Counter()
    offset = 0
    while offset < len(data):
        kind, size = struct.unpack_from("<II", data, offset)
        if size < 8 or size % 4:
            raise ValueError("Malformed EMF record.")
        counts[kind] += 1
        offset += size
    assert offset == len(data) and counts[14] == 1 and counts[81] == len(bitmaps)
    assert counts[83] + counts[84] == 0 and counts[5] + counts[88] > 0
    emf_path.parent.mkdir(parents=True, exist_ok=True)
    emf_path.write_bytes(data)
    return counts
