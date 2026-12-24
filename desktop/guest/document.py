"""A small input policy for a throwaway Mousepad document.

The editor sees real pointer and keyboard events. Never send a keystroke when
a second window, menu, dialog or another client took focus. No shortcuts to
open paths or run commands. The guest clipboard disappears with its X server.
"""
from pathlib import Path
import hashlib
import time

from display import Controls

PATH=Path("/work/Notes.txt")
KEYS = {"right":"Right", "left":"Left", "up":"Up", "down":"Down", "home":"Home", "end":"End",
        "pageup":"Prior", "pagedown":"Next", "enter":"Return", "return":"Return", "backspace":"BackSpace",
        "delete":"Delete", "escape":"Escape", "esc":"Escape", "space":"space", "tab":"Tab"}
MOVE={"left","right","up","down","home","end","pageup","pagedown"}
COMMANDS={"a","c","v","x","z","y","s"}
MODIFIERS={"ctrl":"Control_L","control":"Control_L","shift":"Shift_L"}


def chord(names):
    if type(names)!=list or not 1<=len(names)<=3 or any(type(k)!=str for k in names):
        raise ValueError()
    keys=[name.lower().replace("_l","") for name in names]
    key=keys.pop()
    modifiers=[MODIFIERS[k] for k in keys]
    if len(set(modifiers))!=len(modifiers):
        raise ValueError()
    if not modifiers and key in KEYS:
        return [KEYS[key]]
    if key in MOVE:
        return modifiers+[KEYS[key]]
    if (modifiers==["Control_L"] and key in COMMANDS) or (set(modifiers)=={"Control_L","Shift_L"} and key=="z"):
        return modifiers+[key]
    raise ValueError()


def text_file():
    # The working file is a disposable copy. Don't follow a symlink, even
    # in this filesystem, and never send its contents in an observation.
    if PATH.is_symlink() or not PATH.is_file() or PATH.stat().st_size>2**20:
        raise ValueError("Document unavailable")
    data=PATH.read_bytes()
    text=data.decode("utf-8")
    if "\0" in text:raise ValueError()
    return data


class Document:
    def __init__(self,screen):
        self.screen=screen
        self.control=Controls(screen)
        self.initial=hashlib.sha256(text_file()).digest()
        self.dirty=False
        self.saved=False

    def info(self):
        data=text_file()
        return {"changed":self.initial!=hashlib.sha256(data).digest(),
                "dirty":self.dirty,"saved":self.saved,
                "lines":len(data.splitlines()),"bytes":len(data),
                "terminal_newline":data.endswith(b"\n")}

    def point(self,args,prefix=""):
        x,y=args[prefix+"x"],args[prefix+"y"]
        if type(x)!=int or type(y)!=int or not (0<=x<1000 and 0<=y<1000):
            raise ValueError()
        x=x*self.screen.width//1000
        y=y*self.screen.height//1000
        # Stay away from the application menu and the status bar.
        if y<32 or y>=self.screen.height-14:raise ValueError()
        return x,y

    def execute(self,name,args):
        control=self.control
        if name in ("click","double_click","triple_click"):
            control.click(*self.point(args),count={"click":1,"double_click":2,"triple_click":3}[name])
        elif name=="move":
            control.motion(*self.point(args))
        elif name=="drag_and_drop":
            control.drag(*self.point(args,"start_"),*self.point(args,"end_"))
        elif name=="scroll":
            button={"up":4,"down":5,"left":6,"right":7}[args["direction"]]
            amount=args.get("magnitude_in_pixels",300)
            if type(amount)!=int or not 1<=amount<1000:raise ValueError()
            control.click(*self.point(args),count=max(1,round(amount/80)),button=button)
        elif name in ("press_key","hotkey"):
            keys=chord(args["keys"] if name=="hotkey" else [args["key"]])
            if keys[-1] in ("Return","BackSpace","Delete","space","Tab","x","v","z","y"):
                self.dirty=True
            control.keys(keys)
            if keys==["Control_L","s"]:
                time.sleep(.23)
                if not self.screen.observe(image=False)["main"]:return "focus_changed"
                self.dirty=False
                self.saved=True
        elif name=="type":
            text=args["text"]
            enter=args.get("press_enter",False)
            if (type(text)!=str or not 1<=len(text)<=1200 or type(enter)!=bool
                    or any(ch not in ('\n','\t') and not 32<=ord(ch)<=126 for ch in text)):
                raise ValueError()
            self.dirty=True
            control.type(text+("\n" if enter else ""))
        else:
            return "unsupported"
        self.screen.sync(self.screen.display,0)
        return "dispatched"

    def apply(self,name,args):
        if type(args)!=dict or "safety_decision" in args or type(name)!=str:return "blocked"
        try:return self.execute(name,args)
        except (ValueError,KeyError,TypeError):
            return "blocked"
