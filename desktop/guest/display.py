"""Read and operate only the private display created by run.py.

No environment-selected address, hardware input device, host clipboard or
shell. Input operations are deliberately limited to a single document editor.
"""
import ctypes as c
import hashlib
import os
from pathlib import Path
import struct
import sys
import time
import zlib

U = c.c_ulong
I = c.c_int
P = c.c_void_p


def encode(rgb, width, height):
    def chunk(name, content):
        return struct.pack(">I", len(content)) + name + content + struct.pack(">I", zlib.crc32(name + content))
    stride = width * 3
    if len(rgb) != height * stride:
        raise ValueError("bad frame")
    raw = b"".join(b"\0" + rgb[row:row+stride] for row in range(0, len(rgb), stride))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">2I5B", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 2)) + chunk(b"IEND", b""))


class Image(c.Structure):
    _fields_ = [("w", I), ("h", I), ("offset", I), ("format", I), ("data", P),
                ("byte_order", I), ("bitmap_unit", I), ("bit_order", I), ("pad", I),
                ("depth", I), ("stride", I), ("bits", I), ("red", U), ("green", U), ("blue", U)]


class WindowInfo(c.Structure):
    _fields_ = [("x", I), ("y", I), ("width", I), ("height", I), ("border", I),
                ("depth", I), ("visual", P), ("root", U), ("cls", I),
                ("gravity", I), ("win_gravity", I), ("backing", I),
                ("planes", U), ("pixel", U), ("save_under", I), ("colormap", U),
                ("map_installed", I), ("map_state", I), ("events", c.c_long),
                ("my_events", c.c_long), ("propagate", c.c_long), ("override", I), ("screen", P)]


def bind(lib, name, result, *arguments):
    f = getattr(lib,name)
    f.restype = result
    f.argtypes = arguments
    return f


class Display:
    def __init__(self,width,height):
        if (os.environ.get("DISPLAY") != ":71" or not Path("/driver/display.py").samefile(__file__)
                or os.getcwd() != "/home/guest" or Path("/bin/sh").exists()):
            raise RuntimeError("Outside the isolated display")
        x = c.CDLL("libX11.so.6")
        self.lib = x
        self.display = bind(x, "XOpenDisplay", P, c.c_char_p)(b":71")
        if not self.display:
            raise RuntimeError("No private display")
        self.root = bind(x,"XDefaultRootWindow",U,P)(self.display)
        self.width, self.height = width,height
        self.attrs = bind(x,"XGetWindowAttributes",I,P,U,c.POINTER(WindowInfo))
        self.windows = bind(x,"XQueryTree",I,P,U,c.POINTER(U),c.POINTER(U),
                            c.POINTER(c.POINTER(U)),c.POINTER(c.c_uint))
        self.free = bind(x,"XFree",I,P)
        self.get_image = bind(x,"XGetImage",c.POINTER(Image),P,U,I,I,c.c_uint,c.c_uint,U,I)
        self.destroy = bind(x,"XDestroyImage",I,c.POINTER(Image))
        self.get_focus = bind(x,"XGetInputFocus",I,P,c.POINTER(U),c.POINTER(I))
        self.sync = bind(x,"XSync",I,P,I)
        self.primary = None
        self.driver = None

    def top_level(self):
        root, parent, items, size = U(),U(),c.POINTER(U)(),c.c_uint()
        if not self.windows(self.display,self.root,c.byref(root),c.byref(parent),c.byref(items),c.byref(size)):
            raise RuntimeError("Missing window tree")
        result=[]
        try:
            if size.value>128:
                raise RuntimeError("Unexpected number of windows")
            for i in range(size.value):
                info=WindowInfo()
                if self.attrs(self.display,items[i],c.byref(info)) and info.map_state==2 and info.cls==1:
                    if info.width>2 and info.height>2:
                        result.append((int(items[i]),info))
            return result
        finally:
            if items:self.free(items)

    def arrange(self):
        if self.primary is not None:
            return True
        for window,info in self.top_level():
            if info.override or info.width<360 or info.height<235:
                continue
            self.primary = window
            bind(self.lib,"XMoveResizeWindow",I,P,U,I,I,c.c_uint,c.c_uint)(
                self.display,window,0,0,self.width,self.height)
            bind(self.lib,"XSetInputFocus",I,P,U,I,U)(self.display,window,2,0)
            self.sync(self.display,0)
            return True
        return False

    def capture(self):
        # Xvfb is always started as 24-bit true color. Validate the layout
        # before reading any of the server-owned memory.
        p = self.get_image(self.display,self.root,0,0,self.width,self.height,0xffffffff,2)
        if not p:
            raise RuntimeError("Display unavailable")
        try:
            info=p.contents
            if ((info.w,info.h,info.bits,info.stride,info.red,info.green,info.blue,info.byte_order)
                    != (self.width,self.height,32,self.width*4,0xff0000,0xff00,0xff,0) or not info.data):
                raise RuntimeError("Unsupported display format")
            pixels=c.string_at(info.data,info.stride*self.height)
        finally:
            self.destroy(p)
        rgb=bytearray(self.width*self.height*3)
        rgb[::3]=pixels[2::4]
        rgb[1::3]=pixels[1::4]
        rgb[2::3]=pixels[::4]
        return rgb

    def observe(self, *, image=True):
        if not self.arrange():
            return {"waiting":True}
        focus, revert = U(),I()
        self.get_focus(self.display,c.byref(focus),c.byref(revert))
        windows=[wid for wid,_ in self.top_level()]
        frame=self.capture()
        digest=hashlib.sha256(frame)
        digest.update(str((focus.value,windows)).encode())
        result={"frame":digest.hexdigest(),"main":windows==[self.primary] and focus.value==self.primary,
                "visible":self.primary in windows}
        if image:
            import base64
            result["png"]=base64.b64encode(encode(frame,self.width,self.height)).decode("ascii")
        return result


class Controls:
    """An XTest driver confined to the lifetime of the private X server."""
    def __init__(self,display):
        self.screen=display
        self.display=display.display
        xt = c.CDLL("libXtst.so.6")
        self._key=bind(xt,"XTestFakeKeyEvent",I,P,c.c_uint,I,U)
        self._button=bind(xt,"XTestFakeButtonEvent",I,P,c.c_uint,I,U)
        self._motion=bind(xt,"XTestFakeMotionEvent",I,P,I,I,I,U)
        self._code=bind(display.lib,"XKeysymToKeycode",c.c_ubyte,P,U)
        self._symbol=bind(display.lib,"XStringToKeysym",U,c.c_char_p)
        self._lookup=bind(display.lib,"XkbKeycodeToKeysym",U,P,c.c_ubyte,c.c_uint,c.c_uint)

    def motion(self,x,y):
        if not (0<=x<self.screen.width and 0<=y<self.screen.height):
            raise ValueError("outside")
        self._motion(self.display,0,x,y,0)

    def click(self,x,y,count=1,button=1):
        self.motion(x,y)
        for _ in range(count):
            self._button(self.display,button,1,0)
            self._button(self.display,button,0,0)

    def drag(self,x,y,x1,y1):
        self.motion(x,y)
        self._button(self.display,1,1,0)
        try:
            for i in range(1,13):
                self.motion(x+(x1-x)*i//12,y+(y1-y)*i//12)
                self.screen.sync(self.display,0)
                time.sleep(.009)
        finally:
            self._button(self.display,1,0,0)

    def code(self,sym):
        if len(sym)==1:
            keysym=ord(sym)
        else:
            keysym=self._symbol(sym.encode("ascii"))
        code=self._code(self.display,keysym)
        if not code:
            raise ValueError("unsupported key")
        return code

    def keys(self,names):
        codes=[self.code(x) for x in names]
        try:
            for code in codes:
                self._key(self.display,code,1,0)
        finally:
            for code in reversed(codes):
                self._key(self.display,code,0,0)
        self.screen.sync(self.display,0)

    def type(self,text):
        codes=[]
        for ch in text:
            if ch=='\n':
                codes.append(["Return"])
            elif ch=='\t':
                codes.append(["Tab"])
            else:
                code=self.code(ch)
                if self._lookup(self.display,code,0,0)==ord(ch):
                    codes.append([ch])
                elif self._lookup(self.display,code,0,1)==ord(ch):
                    codes.append(["Shift_L",ch])
                else:
                    raise ValueError("unsupported character")
        for row in codes:self.keys(row)
