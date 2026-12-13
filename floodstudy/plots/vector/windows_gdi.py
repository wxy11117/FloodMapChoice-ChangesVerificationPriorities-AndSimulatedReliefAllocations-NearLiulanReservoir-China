"""Windows GDI types and drawing bindings."""
import ctypes as C
from ctypes import wintypes as W

from PIL import ImageColor

GDI = C.WinDLL("gdi32", use_last_error=True)
HANDLE, INT, UINT, DWORD, PTR = W.HANDLE, C.c_int, C.c_uint, W.DWORD, C.c_void_p
SCALE = 16  # virtual device pixels per typographic point (1152 dpi)

def bind(name, result, *args):
    fn = getattr(GDI, name)
    fn.restype = result
    fn.argtypes = args
    return fn

class LogBrush(C.Structure):
    _fields_ = [("style", UINT), ("color", DWORD), ("hatch", C.c_size_t)]

class BitmapInfo(C.Structure):
    _fields_ = [("size", DWORD), ("width", W.LONG), ("height", W.LONG),
                ("planes", W.WORD), ("bit_count", W.WORD), ("compression", DWORD),
                ("image_size", DWORD), ("xppm", W.LONG), ("yppm", W.LONG),
                ("used", DWORD), ("important", DWORD)]

create_meta = bind("CreateEnhMetaFileW", HANDLE, HANDLE, W.LPCWSTR, C.POINTER(W.RECT), W.LPCWSTR)
close_meta = bind("CloseEnhMetaFile", HANDLE, HANDLE)
delete_meta = bind("DeleteEnhMetaFile", W.BOOL, HANDLE)
create_pen = bind("ExtCreatePen", HANDLE, DWORD, DWORD, C.POINTER(LogBrush), DWORD, C.POINTER(DWORD))
create_brush = bind("CreateSolidBrush", HANDLE, DWORD)
stock = bind("GetStockObject", HANDLE, INT)
select = bind("SelectObject", HANDLE, HANDLE, HANDLE)
delete = bind("DeleteObject", W.BOOL, HANDLE)
rectangle = bind("Rectangle", W.BOOL, HANDLE, INT, INT, INT, INT)
polyline = bind("Polyline", W.BOOL, HANDLE, C.POINTER(W.POINT), INT)
polygon = bind("Polygon", W.BOOL, HANDLE, C.POINTER(W.POINT), INT)
create_font = bind("CreateFontW", HANDLE, INT, INT, INT, INT, INT, DWORD, DWORD, DWORD,
                   DWORD, DWORD, DWORD, DWORD, DWORD, W.LPCWSTR)
set_mode = bind("SetGraphicsMode", INT, HANDLE, INT)
set_bk = bind("SetBkMode", INT, HANDLE, INT)
set_text_color = bind("SetTextColor", DWORD, HANDLE, DWORD)
set_align = bind("SetTextAlign", UINT, HANDLE, UINT)
text_out = bind("ExtTextOutW", W.BOOL, HANDLE, INT, INT, UINT, C.POINTER(W.RECT),
                W.LPCWSTR, UINT, C.POINTER(INT))
get_meta = bind("GetEnhMetaFileW", HANDLE, W.LPCWSTR)
play_meta = bind("PlayEnhMetaFile", W.BOOL, HANDLE, HANDLE, C.POINTER(W.RECT))
create_dc = bind("CreateCompatibleDC", HANDLE, HANDLE)
delete_dc = bind("DeleteDC", W.BOOL, HANDLE)
create_dib = bind("CreateDIBSection", HANDLE, HANDLE, C.POINTER(BitmapInfo), UINT,
                  C.POINTER(PTR), HANDLE, DWORD)
gdi_flush = bind("GdiFlush", W.BOOL)

def require(value, operation):
    if not value:
        raise OSError(C.get_last_error(), operation)
    return value

def unit(value):
    return round(float(value) * SCALE)

def color(spec):
    r, g, b = ImageColor.getrgb(spec)[:3]
    return r | (g << 8) | (b << 16)

def present(spec):
    return bool(spec) and spec.lower() != "none"
