"""Private display and editor. This process runs only in the workspace sandbox."""
import base64
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time

if (not Path("/driver/run.py").samefile(__file__) or os.environ["DISPLAY"] != ":71"
        or os.getcwd() != "/home/guest" or os.environ["HOME"] != "/home/guest"):
    raise SystemExit("Launch this component with Orca.")
sys.path.insert(0, "/driver")

def reply(**values):
    print(json.dumps(values, separators=(",", ":"), allow_nan=False),flush=True)

def start(argv):
    return subprocess.Popen(argv, stdin=subprocess.DEVNULL,stdout=sys.stderr)

def main():
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    resource.setrlimit(resource.RLIMIT_FSIZE,(256<<20,256<<20))
    app,width,height=sys.argv[1:]
    Path("/tmp/.X11-unix").mkdir(mode=0o700)
    x=subprocess.Popen(["Xvfb",":71","-displayfd","1","-nolisten","tcp","-noreset","-screen","0",f"{width}x{height}x24","-dpi","96"],stdin=subprocess.DEVNULL,stdout=subprocess.PIPE)
    try:
        if x.stdout.readline().strip()!=b"71" or x.poll() is not None:
            raise RuntimeError("display failed")
        Path("/usr/bin/sh").unlink()
        from display import Display
        screen=Display(int(width),int(height))
        video=document=None
        if app=="text":
            profile=Path(".config/gtk-3.0")
            profile.mkdir(parents=True)
            (profile/"settings.ini").write_text("[Settings]\ngtk-cursor-blink=false\ngtk-enable-animations=false\n")
            shutil.copyfile("/asset/source.txt","/work/Notes.txt")
            from document import Document
            document=Document(screen)
            editor=start(["mousepad","--disable-server","/work/Notes.txt"])
        else:
            from video import Video
            video=Video()
            editor=video.app
        try:
            for line in sys.stdin:
                req=json.loads(line)
                if req['op']=='ping':
                    reply(app=app,pid=editor.pid,alive=editor.poll() is None,display=x.poll() is None,uid=os.getuid())
                elif req['op']=='observe':
                    if editor.poll() is not None:
                        reply(error="closed")
                    else:
                        reply(**screen.observe(),video=video.info() if video else None,document=document.info() if document else None)
                elif document and req['op']=='perform':
                    now=screen.observe(image=False)
                    if not now.get("main") or now["frame"]!=req.get("expected"):
                        reply(status="stale")
                    else:
                        status=document.apply(req["name"],req["args"])
                        reply(status=status,document=document.info())
                elif document and req["op"]=="export":
                    from document import text_file
                    if not document.info()["saved"] or document.dirty:
                        reply(error="unsaved")
                    else:reply(text=text_file().decode("utf-8"))
                elif video and req["op"]=="scan":
                    from video import storyboard,SOURCE
                    try:
                        frames,image,candidates=storyboard(SOURCE,video.meta,req.get("start",0),req.get("end",video.meta["frames"]))
                    except (ValueError,subprocess.SubprocessError):
                        reply(error="scan")
                    else:reply(frames=frames,possible_scene_starts=candidates,png=base64.b64encode(image).decode("ascii"))
                elif video and req['op'] in ('edit','view','undo','render','stop'):
                    action=req['op']
                    if action!="stop":
                        now=screen.observe(image=False)
                        if not now.get("main") or now["frame"]!=req.get("expected") or req.get("revision")!=video.revision:
                            reply(status="stale")
                            continue
                    if action=='edit':status=video.edit(req['cut'])
                    if action=='undo':status=video.edit(None,undo=True)
                    if action=='view':status=video.view(req['frame'])
                    if action=='render':status=video.render()
                    if action=='stop':
                        video.cancel_render()
                        status='stopped'
                    reply(status=status,video=video.info())
                elif video and req['op']=='export' and video.info()['preview']:
                    from video import MOVIE
                    reply(movie=base64.b64encode(Path(MOVIE).read_bytes()).decode('ascii'))
                else: reply(error="unsupported")
        finally:
            if editor.poll() is None:editor.terminate()
    finally:
        if x.poll() is None:x.terminate()

if __name__=="__main__":
    main()
