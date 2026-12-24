"""Video editor process and independent input, timeline and render checks."""
from collections import deque
from fractions import Fraction
import json
import os
import re
from pathlib import Path
import select
import signal
import subprocess
import sys
import time

SOURCE = "/asset/source.mp4"
MOVIE = "/work/preview.mp4"
PROJECT = "/work/edit.blend"
BLENDER = "/opt/blender/blender" if Path("/opt/blender").is_dir() else "/usr/bin/blender"


def probe(file):
    raw=subprocess.check_output(["ffprobe","-v","error","-protocol_whitelist","file,pipe","-f","mov",
        "-show_entries","stream=codec_type,codec_name,start_time,width,height,avg_frame_rate,r_frame_rate,nb_frames,duration:stream_side_data=rotation",
        "-of","json",file],stdin=subprocess.DEVNULL,timeout=8)
    streams=json.loads(raw)["streams"]
    video=[s for s in streams if s["codec_type"]=="video"]
    audio=[s for s in streams if s["codec_type"]=="audio"]
    if len(video)!=1 or len(audio)>1:
        raise ValueError("tracks")
    v=video[0]
    rate=Fraction(v["avg_frame_rate"])
    count=int(v["nb_frames"])
    width,height=v["width"],v["height"]
    if (not 1<=rate<=60 or count<2 or count/rate>180 or not 16<=width<=3840
            or not 16<=height<=2160 or width%2 or height%2 or v.get("codec_name") not in ("h264","hevc","mpeg4")
            or any(s.get("rotation",0) for s in v.get("side_data_list",[]))
            or abs(Fraction(v["r_frame_rate"])-rate)>.002
            or abs(float(v["duration"])-count/rate)>.04
            or abs(float(v["start_time"]))>.04
            or (audio and (abs(float(audio[0]["duration"])-count/rate)>.15
                           or abs(float(audio[0]["start_time"]))>.04))):
        raise ValueError("Unsupported clip")
    return dict(frames=count,fps_num=rate.numerator,fps_den=rate.denominator,
                width=width,height=height,audio=bool(audio))


def valid_cut(cut,frames):
    if type(cut)!=dict or set(cut)!={"ranges","mute","title"} or type(cut["mute"])!=bool:
        return False
    portions=cut["ranges"]
    if type(portions)!=list or not 1<=len(portions)<=8:
        return False
    count=0
    for row in portions:
        if (type(row)!=list or len(row)!=2 or not all(type(n)==int for n in row)
                or not 0<=row[0]<row[1]<=frames):
            return False
        count+=row[1]-row[0]
    if not 2<=count<=frames:
        return False
    title=cut["title"]
    if title is None:
        return True
    return (type(title)==dict and set(title)=={"text","start","end","position"}
            and title["position"] in ("top","center","bottom")
            and type(title["text"])==str and 1<=len(title["text"].strip())<=48
            and title["text"].isprintable()
            and type(title["start"])==int and type(title["end"])==int
            and 0<=title["start"]<title["end"]<=count)


def verify(state,meta,cut):
    picture,sound=[],[]
    cursor=0
    for start,end in cut["ranges"]:
        row=[cursor,cursor+end-start,start]
        picture.append(row+[False])
        if meta["audio"]:
            sound.append(row+[cut["mute"]])
        cursor+=end-start
    title=cut["title"]
    titles=[[title["text"],title["start"],title["end"]]] if title else []
    if (state["movies"]!=picture or state["sound"]!=sound or state["duration"]!=cursor
            or state["titles"]!=titles):
        raise RuntimeError("Timeline readback mismatch")


class Video:
    def __init__(self):
        self.meta=probe(SOURCE)
        self.cut={"ranges":[[0,self.meta["frames"]]],"mute":False,"title":None}
        self.history=deque(maxlen=12)
        self.revision=0
        self.rendered=None
        self.frame=0
        read_in,write_in=os.pipe()
        read_out,write_out=os.pipe()
        try:
            self.app=subprocess.Popen([BLENDER,"--factory-startup","--app-template","Video_Editing",
                "--disable-autoexec","--offline-mode","-t","3","-noaudio","--python",
                "/driver/blender_app.py","--",str(read_in),str(write_out)],
                close_fds=True,pass_fds=(read_in,write_out),stdin=subprocess.DEVNULL,stdout=sys.stderr)
        finally:
            os.close(read_in)
            os.close(write_out)
        self.receiver=read_out
        self.sender=write_in
        self.job=None
        self.failed=False
        self._call("edit",meta=self.meta,cut=self.cut)

    def _call(self,op,**data):
        request=json.dumps({"op":op,**data}).encode()+b"\n"
        if len(request)>3500 or os.write(self.sender,request)!=len(request):
            raise RuntimeError("Bad editor request")
        if not select.select([self.receiver],[],[],35)[0]:
            raise TimeoutError("Editor did not respond")
        raw=os.read(self.receiver,4096)
        if not raw:
            raise RuntimeError("The editor closed")
        result=json.loads(raw)
        if "state" not in result:
            raise RuntimeError("Editor could not verify state")
        state=result["state"]
        verify(state,self.meta,data.get("cut",self.cut))
        self.frame=state["frame"]

    def info(self):
        if self.job:
            self.poll_render()
        return {"source":self.meta,"cut":self.cut,"frame":self.frame,"revision":self.revision,
                "undo":bool(self.history),"preview":self.rendered==self.revision,
                "rendering":self.job is not None,"render_failed":self.failed}

    def edit(self,cut,undo=False):
        if self.job:
            return "busy"
        if undo:
            if not self.history:return "no_undo"
            cut=self.history[-1]
        if not valid_cut(cut,self.meta["frames"]):
            return "invalid_cut"
        if cut==self.cut:return "unchanged"
        self._call("edit",cut=cut)
        if undo:self.history.pop()
        else:self.history.append(self.cut)
        self.cut=cut
        self.revision+=1
        self.rendered=None
        self.failed=False
        return "applied"

    def view(self,frame):
        if type(frame)!=int or not 0<=frame<sum(b-a for a,b in self.cut["ranges"]):
            return "invalid_frame"
        self._call("view",frame=frame)
        return "viewed" if self.frame==frame else "not_verified"

    def render(self):
        if self.job:return "busy"
        if self.rendered==self.revision:return "ready"
        Path(MOVIE).unlink(missing_ok=True)
        self._call("save")
        self.failed=False
        self.job=subprocess.Popen([BLENDER,"-b","--factory-startup","--disable-autoexec","--offline-mode",
            "-t","3",PROJECT,"-a"],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL)
        self.began=time.monotonic()
        return "rendering"

    def cancel_render(self):
        if self.job:
            self.job.kill()
            self.job.wait()
            self.job=None
            Path(MOVIE).unlink(missing_ok=True)

    def poll_render(self):
        if time.monotonic()-self.began>240:
            self.cancel_render()
            self.failed=True
        elif self.job.poll() is not None:
            ok=self.job.returncode==0
            self.job=None
            if ok:
                try:
                    meta=probe(MOVIE)
                    count=sum(b-a for a,b in self.cut["ranges"])
                    ok=meta==dict(self.meta,frames=count)
                except (ValueError,KeyError,OSError,subprocess.SubprocessError):
                    ok=False
            if ok:self.rendered=self.revision
            self.failed=not ok


def storyboard(file,meta,start,end):
    """Small bounded contact sheet with an explicit source-frame index."""
    if (type(start)!=int or type(end)!=int or not 0<=start<end<=meta["frames"]):
        raise ValueError("bad frame range")
    n=min(12,end-start)
    frames=[start+((2*i+1)*(end-start))//(2*n) for i in range(n)]
    selected="+".join(f"eq(n\\,{f})" for f in frames)
    # Cut points are hints, never automatic trims. Measure against the source
    # at full frame rate. Re-use the same decode for the image grid.
    log=Path("/work/candidates.txt")
    log.unlink(missing_ok=True)
    vf=(f"scale=256:144:force_original_aspect_ratio=decrease,scdet=t=4,"
        f"metadata=mode=print:key=lavfi.scd.time:file=/work/candidates.txt,select={selected},"
        f"pad=256:144:(ow-iw)/2:(oh-ih)/2,tile=4x{(n+3)//4}:nb_frames={n}")
    result=subprocess.check_output(["ffmpeg","-nostdin","-loglevel","error","-threads","2",
            "-protocol_whitelist","file,pipe","-f","mov","-i",file,"-an","-sn","-dn",
            "-filter_threads","1","-vf",vf,"-fps_mode","vfr","-frames:v","1",
            "-vcodec","png","-f","image2pipe","pipe:1"],
            stdin=subprocess.DEVNULL,timeout=25)
    if not result.startswith(b"\x89PNG\r\n\x1a\n") or len(result)>3<<20:
        raise ValueError("Missing filmstrip")
    candidates=[]
    if log.exists() and log.stat().st_size<1<<20:
        candidates=[int(f) for f in re.findall(rb"^frame:(\d+)",log.read_bytes(),re.M)
                    if 0<int(f)<meta["frames"]][:64]
    return frames,result,candidates
