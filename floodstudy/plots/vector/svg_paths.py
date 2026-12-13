"""Draw outlined SVG paths using Windows GDI."""
import ctypes as C
from ctypes import wintypes as W
import math
import re

from fontTools.misc.transform import Identity, Transform
from fontTools.pens.recordingPen import RecordingPen
from fontTools.svgLib.path import parse_path

from . import windows_gdi as g

save_dc = g.bind("SaveDC", g.INT, g.HANDLE)
restore_dc = g.bind("RestoreDC", W.BOOL, g.HANDLE, g.INT)
clip_rect = g.bind("IntersectClipRect", g.INT, g.HANDLE, g.INT, g.INT, g.INT, g.INT)
move = g.bind("MoveToEx", W.BOOL, g.HANDLE, g.INT, g.INT, g.PTR)
line = g.bind("LineTo", W.BOOL, g.HANDLE, g.INT, g.INT)
bezier = g.bind("PolyBezierTo", W.BOOL, g.HANDLE, C.POINTER(W.POINT), g.DWORD)
begin = g.bind("BeginPath", W.BOOL, g.HANDLE)
end = g.bind("EndPath", W.BOOL, g.HANDLE)
close = g.bind("CloseFigure", W.BOOL, g.HANDLE)
fillpath = g.bind("FillPath", W.BOOL, g.HANDLE)
strokepath = g.bind("StrokePath", W.BOOL, g.HANDLE)
bothpath = g.bind("StrokeAndFillPath", W.BOOL, g.HANDLE)
fillrule = g.bind("SetPolyFillMode", g.INT, g.HANDLE, g.INT)


def tag(node):
    return node.tag.rsplit("}", 1)[-1]


def transform(spec):
    mat = Identity
    for op, args in re.findall(r"([a-zA-Z]+)\s*\(([^)]*)\)", spec):
        values = tuple(map(float, re.split(r"[,\s]+", args.strip())))
        if op == "translate":
            mat = mat.translate(*values)
        elif op == "scale":
            mat = mat.scale(*values)
        elif op == "rotate":
            pivot = values[1:] or (0, 0)
            mat = mat.translate(*pivot).rotate(math.radians(values[0])).translate(*[-v for v in pivot])
        elif op == "matrix":
            mat = mat.transform(Transform(*values))
        else:
            raise ValueError(f"Unsupported transform: {op}")
    return mat


def primitives(svg):
    ids = {e.get("id"): e for e in svg.iter() if e.get("id")}

    def visit(node, parent_matrix, inherited, clips):
        kind = tag(node)
        if kind in {"defs", "metadata", "title", "desc", "style"}:
            return
        mat = parent_matrix.transform(transform(node.get("transform", "")))
        style = inherited.copy()
        for clause in node.get("style", "").split(";"):
            if clause.strip():
                k, v = clause.split(":", 1)
                style[k.strip()] = v.strip()
        for k in ("opacity", "stroke-opacity", "fill-opacity"):
            if float(style.get(k, 1)) != 1:
                raise ValueError(f"Use an opaque color in the chart for editable EMF: {k}={style[k]}")
        clip_id = node.get("clip-path")
        if clip_id:
            rect, = ids[clip_id[5:-1]]
            if tag(rect) != "rect":
                raise ValueError("Only rectangular plot-area clipping is supported.")
            x,y,w,h = (float(rect.get(k)) for k in ("x","y","width","height"))
            start, stop = mat.transformPoint((x,y)), mat.transformPoint((x+w,y+h))
            clips = clips + [(*start, *stop)]
        if kind in {"svg", "g"}:
            for sub in node:
                yield from visit(sub, mat, style, clips)
        elif kind == "use":
            href = node.get("{http://www.w3.org/1999/xlink}href") or node.attrib["href"]
            offset = mat.translate(float(node.get("x", 0)), float(node.get("y", 0)))
            yield from visit(ids[href[1:]], offset, style, clips)
        elif kind == "path":
            pen = RecordingPen()
            parse_path(node.attrib["d"], pen)
            commands = [(op, [mat.transformPoint(p) for p in pts]) for op, pts in pen.value]
            yield dict(type="path", commands=commands, style=style, clips=clips)
        elif kind == "text":
            if len(node):
                raise ValueError("Expected one Unicode text run per SVG text object.")
            if node.text:
                yield dict(type="text", text=node.text, style=style, clips=clips,
                           position=mat.transformPoint((float(node.get("x", 0)), float(node.get("y", 0)))),
                           angle=round(-10 * math.degrees(math.atan2(mat.xy, mat.xx))))
        else:
            raise ValueError(f"Unexpected SVG drawing element: {kind}")

    yield from visit(svg, Identity, {}, [])


def paint_native(dc, items):
    cache = {}

    def cached(key, create):
        if key not in cache:
            cache[key] = g.require(create(), key[0])
        return cache[key]

    origin = save_dc(dc)
    try:
        g.require(g.set_mode(dc, 2), "SetGraphicsMode")
        g.require(g.set_bk(dc, 1), "SetBkMode")
        for item in items:
            state = save_dc(dc)
            try:
                for bounds in item["clips"]:
                    clip_rect(dc, *map(g.unit, bounds))
                s = item["style"]
                if item["type"] == "text":
                    name = s.get("font-family", "Arial").split(",")[0].strip("' \"")
                    size = g.unit(float(s["font-size"].removesuffix("px")))
                    weight = s.get("font-weight", "400")
                    weight = 700 if weight == "bold" else 400 if weight == "normal" else int(weight)
                    angle = item["angle"]
                    key = ("font", name, size, weight, angle)
                    f = cached(key, lambda: g.create_font(-size, 0, angle, angle, weight,
                               0, 0, 0, 1, 4, 0, 4, 0, name))
                    g.select(dc, f)
                    anchor = {"start": 0, "middle": 6, "end": 2}[s.get("text-anchor", "start")]
                    g.set_align(dc, 24 | anchor)
                    g.set_text_color(dc, g.color(s.get("fill", "#000000")))
                    txt = item["text"]
                    g.require(g.text_out(dc, *map(g.unit,item["position"]), 0, None, txt,
                                         len(txt.encode("utf-16-le"))//2, None), "ExtTextOutW")
                    continue
                stroke = s.get("stroke", "none")
                fill = s.get("fill", "#000000")
                if fill == stroke == "none":
                    continue
                sw = max(1, g.unit(float(s.get("stroke-width", 1))))
                if stroke != "none":
                    dash = s.get("stroke-dasharray", "none")
                    offset = float(s.get("stroke-dashoffset", 0))
                    if offset != 0:
                        raise ValueError("Nonzero dash offset requires phase handling.")
                    cap = {"butt": 0x200, "round": 0, "square": 0x100}[s.get("stroke-linecap", "butt")]
                    join = {"round": 0, "bevel": 0x1000, "miter": 0x2000}[s.get("stroke-linejoin", "round")]
                    def make_pen():
                        nums = [] if dash == "none" else [max(1,g.unit(float(v))) for v in re.split(r"[,\s]+",dash)]
                        seq = (g.DWORD * len(nums))(*nums) if nums else None
                        brush = g.LogBrush(0, g.color(stroke), 0)
                        return g.create_pen(0x10000 | cap | join | (7 if nums else 0),
                                            sw, C.byref(brush), len(nums), seq)
                    pen = cached(("pen", stroke, sw, cap, join, dash), make_pen)
                else:
                    pen = g.stock(8)
                brush = g.stock(5) if fill == "none" else cached(("brush", fill), lambda: g.create_brush(g.color(fill)))
                g.select(dc, pen)
                g.select(dc, brush)
                fillrule(dc, 1 if s.get("fill-rule") == "evenodd" else 2)
                g.require(begin(dc), "BeginPath")
                current = None
                for op, pts in item["commands"]:
                    if op == "moveTo":
                        g.require(move(dc,*map(g.unit,pts[0]),None), op)
                    elif op == "lineTo":
                        g.require(line(dc,*map(g.unit,pts[0])), op)
                    elif op in {"curveTo", "qCurveTo"}:
                        if op == "qCurveTo":
                            control, dest = pts
                            pts = [tuple(a+(b-a)*2/3 for a,b in zip(src, control))
                                   for src in (current, dest)] + [dest]
                        coords = (W.POINT*3)(*(W.POINT(*map(g.unit,p)) for p in pts))
                        g.require(bezier(dc, coords, 3), op)
                    elif op == "closePath":
                        g.require(close(dc), op)
                    elif op != "endPath":
                        raise ValueError(op)
                    if pts:
                        current = pts[-1]
                g.require(end(dc), "EndPath")
                draw = fillpath if stroke == "none" else strokepath if fill == "none" else bothpath
                g.require(draw(dc), "Drawing path")
            finally:
                restore_dc(dc, state)
    finally:
        restore_dc(dc, origin)
        for handle in cache.values():
            g.delete(handle)
