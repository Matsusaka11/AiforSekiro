"""Transparent Win32 popup. All drawing and message handling run in the HUD process."""
import ctypes as ct
from ctypes import wintypes as w
from functools import lru_cache
import os
from pathlib import Path
import struct

# The renderer doubles as a headless preview. Nothing is drawn onto the game HWND.
BASE = (360,166)
GOLD = "#ffc080"
MINT = "#82e6d2"
INK = "#f5f3ea"
MUTED = "#bdc8cd"


@lru_cache(maxsize=32)
def font(size,bold=False):
    from PIL import ImageFont
    folder = Path(os.environ.get("WINDIR",r"C:\Windows"))/"Fonts"
    for path in (folder/("msyhbd.ttc" if bold else "msyh.ttc"),folder/"simhei.ttf",folder/"simsun.ttc"):
        if path.is_file():
            return ImageFont.truetype(str(path),size,layout_engine=ImageFont.Layout.BASIC)
    raise OSError("显示框需要微软雅黑、黑体或宋体。")


def placement(client,side):
    x,y,width,height = client
    size = min(round(width*.34),max(274,round(min(width/1920,height/1080)*360)))
    inset = max(8,round(size*.065))
    if side=="left":
        return x+inset,y+max(round(height*.16),inset),size
    return x+width-size-inset,y+inset,size


def render(view,width=BASE[0],*,opponent=None):
    from PIL import Image, ImageDraw
    def px(value):
        return round(value*width/BASE[0])
    image = Image.new("RGBA",(width,px(BASE[1])))
    draw = ImageDraw.Draw(image)
    def rect(x0,y0,x1,y1,r,fill,edge=None):
        draw.rounded_rectangle((px(x0),px(y0),px(x1),px(y1)),px(r),fill,outline=edge)
    def text(x,y,s,size,color,bold=False,align="lm",limit=None):
        points = px(size)
        face = font(points,bold)
        while limit and points>px(11) and draw.textlength(s,font=face)>px(limit):
            points -= 1
            face = font(points,bold)
        draw.text((px(x),px(y)),s,font=face,fill=color,anchor=align)
    rect(0,0,359,165,13,(13,20,26,236),(133,154,158,220))
    dim = view.mode in ("已暂停","输入失败","等待采集")
    accent = MUTED if dim else GOLD if view.mode=="模拟" else MINT
    draw.ellipse((px(17),px(14),px(24),px(21)),fill=accent)
    text(32,17,view.heading,15,accent,True,limit=178 if opponent else 226)
    if opponent:
        name = opponent.removesuffix("（独立再战）")
        stamp = f"{name} · {view.episode:02d} 轮" if view.episode else name
        text(341,17,stamp,14,MUTED,align="rm",limit=122)
    elif view.episode:
        text(341,17,f"第 {view.episode:02d} 轮",14,MUTED,align="rm")
    for y in (34,131):
        draw.line((px(16),px(y),px(342),px(y)),fill=(100,119,127,205),width=max(1,px(1)))
    for y,who,value,tag,color in ((59,"敌方",view.enemy,view.tag,GOLD),(105,"狼",view.wolf,view.key,accent)):
        rect(16,y-14,63,y+14,5,"#4a3123" if who=="敌方" else "#163936" if not dim else "#253039")
        text(40,y,who,15,color,True,"mm")
        if tag:
            text(342,y,tag,15,color,True,"rm",92)
        title = GOLD if view.alert and who=="敌方" else INK
        text(77,y,value,23,title,True,limit=168 if tag else 266)
    text(17,148,view.recent,14,MUTED,limit=326)
    return image


def _function(dll,name,result,*args):
    function = getattr(dll,name)
    function.restype,function.argtypes = result,args
    return function


def _ok(value):
    if not value:
        raise ct.WinError(ct.get_last_error())
    return value


class Popup:
    # WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE | WS_EX_TOPMOST
    STYLE = 0x00080000 | 0x20 | 0x80 | 0x08000000 | 8
    def __init__(self,*,opponent=None):
        self.opponent = opponent
        user = ct.WinDLL("user32",use_last_error=True)
        gdi = ct.WinDLL("gdi32",use_last_error=True)
        ptr = ct.c_void_p
        def u(name,result,*args):
            return _function(user,name,result,*args)
        def g(name,result,*args):
            return _function(gdi,name,result,*args)
        if hasattr(user,"SetThreadDpiAwarenessContext"):
            u("SetThreadDpiAwarenessContext",ptr,ptr)(-4)
        self.foreground = u("GetForegroundWindow",w.HWND)
        self.alive = u("IsWindow",w.BOOL,w.HWND)
        self.iconic = u("IsIconic",w.BOOL,w.HWND)
        self.visible = u("IsWindowVisible",w.BOOL,w.HWND)
        self.client_rect = u("GetClientRect",w.BOOL,w.HWND,ptr)
        self.screen = u("ClientToScreen",w.BOOL,w.HWND,ptr)
        self.move = u("SetWindowPos",w.BOOL,w.HWND,w.HWND,ct.c_int,ct.c_int,ct.c_int,ct.c_int,w.UINT)
        self.show_window = u("ShowWindow",w.BOOL,w.HWND,ct.c_int)
        self.destroy = u("DestroyWindow",w.BOOL,w.HWND)
        self.peek = u("PeekMessageW",w.BOOL,ptr,w.HWND,w.UINT,w.UINT,w.UINT)
        self.dispatch = u("DispatchMessageW",w.LPARAM,ptr)
        self.update = u("UpdateLayeredWindow",w.BOOL,w.HWND,w.HDC,ptr,ptr,w.HDC,ptr,w.DWORD,ptr,w.DWORD)
        self.create_dc = g("CreateCompatibleDC",w.HDC,w.HDC)
        self.delete_dc = g("DeleteDC",w.BOOL,w.HDC)
        self.create_bitmap = g("CreateDIBSection",w.HBITMAP,w.HDC,ptr,w.UINT,ptr,w.HANDLE,w.DWORD)
        self.select = g("SelectObject",w.HGDIOBJ,w.HDC,w.HGDIOBJ)
        self.delete = g("DeleteObject",w.BOOL,w.HGDIOBJ)
        create = u("CreateWindowExW",w.HWND,w.DWORD,w.LPCWSTR,w.LPCWSTR,w.DWORD,
                   ct.c_int,ct.c_int,ct.c_int,ct.c_int,w.HWND,w.HMENU,w.HINSTANCE,ptr)
        # No owner, no focus, no captured mouse and no game-window drawing.
        self.handle = _ok(create(self.STYLE,"STATIC","只狼 · 战斗观察",0x80000000,
                                 0,0,1,1,None,None,None,None))
        self.last = None

    def pump(self):
        msg = w.MSG()
        while self.peek(ct.byref(msg),None,0,0,1):
            if msg.message==0x12:
                return False
            self.dispatch(ct.byref(msg))
        return bool(self.alive(self.handle))

    def client(self,target):
        if not target or self.foreground()!=target or self.iconic(target) or not self.visible(target):
            return None
        rect,pt = w.RECT(),w.POINT()
        if (not self.client_rect(target,ct.byref(rect)) or not self.screen(target,ct.byref(pt))
                or rect.right<640 or rect.bottom<360):
            return None
        return pt.x,pt.y,rect.right,rect.bottom

    def paint(self,image,x,y):
        """Upload premultiplied BGRA once per change. The window can stay hidden."""
        width,height = image.size
        info = struct.pack("<IiiHHIIiiII",40,width,-height,1,32,0,0,0,0,0,0)
        pixels = image.convert("RGBa").tobytes("raw","BGRa")
        addr = ct.c_void_p()
        dc = _ok(self.create_dc(None))
        bitmap = old = None
        try:
            bitmap = _ok(self.create_bitmap(dc,info,0,ct.byref(addr),None,0))
            old = _ok(self.select(dc,bitmap))
            ct.memmove(addr,pixels,len(pixels))
            dst,src,size = w.POINT(x,y),w.POINT(0,0),w.SIZE(width,height)
            blend = (ct.c_ubyte*4)(0,0,255,1)
            _ok(self.update(self.handle,None,ct.byref(dst),ct.byref(size),dc,
                            ct.byref(src),0,ct.byref(blend),2))
        finally:
            if old:
                self.select(dc,old)
            if bitmap:
                self.delete(bitmap)
            self.delete_dc(dc)

    def hide(self):
        if self.last is not None:
            self.show_window(self.handle,0)
            self.last = None

    def display(self,target,side,view):
        box = self.client(target) if view is not None else None
        if not box:
            self.hide()
            return False
        x,y,width = placement(box,side)
        if self.last==(x,y,width,view):
            return False
        if not self.last or self.last[2:]!=(width,view):
            self.paint(render(view,width,opponent=self.opponent),x,y)
        if self.foreground()!=target:
            self.hide()
            return False
        if not self.last or self.last[:2]!=(x,y):
            # HWND_TOPMOST, SWP_SHOWWINDOW | SWP_NOACTIVATE | SWP_NOSIZE
            _ok(self.move(self.handle,-1,x,y,0,0,0x51))
        self.last = x,y,width,view
        return True

    def close(self):
        if self.handle and self.alive(self.handle):
            self.destroy(self.handle)
        self.handle = self.last = None

