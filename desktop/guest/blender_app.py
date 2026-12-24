"""Trusted Blender bridge. Runs in the isolated Video Editing template only.

All paths are constants. The controller can describe a sequence of source
frame intervals. It cannot supply code, operators, file names or arguments
for Blender's command line.
"""
import json
import os
import sys
from pathlib import Path

import bpy

if (os.environ.get("DISPLAY") != ":71" or not Path("/driver/blender_app.py").samefile(__file__)
        or not Path("/asset/source.mp4").is_file() or Path("/bin/sh").exists()):
    raise RuntimeError("Not in a private edit")

INCOMING, OUTGOING = map(int, sys.argv[sys.argv.index("--")+1:])
os.set_blocking(INCOMING, False)
SOURCE = "/asset/source.mp4"
preferences = bpy.context.preferences
preferences.view.show_splash = False
preferences.view.show_tooltips = False
preferences.filepaths.save_version = 0
scene = bpy.context.scene
editor = scene.sequence_editor_create()
# Avoid overlapping strip replacement with asynchronous timeline thumbnails
# and waveform work. Rapid corrections otherwise crashed Blender 5.2.
editor.use_prefetch = False
for area in bpy.context.screen.areas:
    if area.type=="SEQUENCE_EDITOR":
        overlay=area.spaces.active.timeline_overlay
        overlay.waveform_display_type="NO_WAVEFORMS"
        overlay.thumbnail_display_style="NO_THUMBNAILS"
render = scene.render
render.resolution_percentage = 100
render.use_sequencer = True
render.use_stamp = False
render.use_file_extension = True
render.image_settings.file_format = "FFMPEG"
render.ffmpeg.format = "MPEG4"
render.ffmpeg.codec = "H264"
render.ffmpeg.constant_rate_factor = "HIGH"
render.filepath = "/work/preview.mp4"
scene.frame_start = 1
scene.view_settings.view_transform = "Standard"
scene.view_settings.look = "None"
incoming = bytearray()
meta = {}


def report(**values):
    data = json.dumps(values, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    if len(data)>4096 or os.write(OUTGOING,data)!=len(data):
        raise RuntimeError("Editor response exceeds the protocol limit")


def frame_screen():
    for area in bpy.context.screen.areas:
        if area.type!="SEQUENCE_EDITOR":
            continue
        region=next(r for r in area.regions if r.type=="WINDOW")
        with bpy.context.temp_override(area=area,region=region):
            if area.spaces.active.view_type=="PREVIEW":
                bpy.ops.sequencer.view_all_preview()
            else:
                bpy.ops.sequencer.view_all()
        area.tag_redraw()


def configure(info):
    meta.update(info)
    render.resolution_x = info["width"]
    render.resolution_y = info["height"]
    rate = info["fps_num"]/info["fps_den"]
    render.fps = round(rate)
    render.fps_base = round(rate)/rate
    render.ffmpeg.audio_codec = "AAC" if info["audio"] else "NONE"


def set_cut(cut):
    # The public protocol is zero-based and end-exclusive. Blender renders
    # from frame 1 through frame N inclusive. Rebuild instead of accumulating
    # offsets so changing one's mind cannot compound rounding errors.
    for strip in list(editor.strips):
        editor.strips.remove(strip)
    start=1
    for index,(lo,hi) in enumerate(cut["ranges"]):
        duration=hi-lo
        # Put each new strip on its own channel until it has been trimmed.
        # Blender may otherwise move an overlapping strip to another channel.
        label=f"Clip {index+1}  /  {lo} to {hi-1}"
        movie=editor.strips.new_movie(label,SOURCE,5,start-lo)
        if movie.content_duration < hi:
            raise ValueError("Source timing does not match the editor")
        strips=[(movie,2)]
        if meta["audio"]:
            audio=editor.strips.new_sound("Sound "+str(index+1),SOURCE,4,start-lo)
            audio.mute=cut["mute"]
            strips.append((audio,1))
        for strip,channel in strips:
            strip.left_handle=start
            strip.right_handle=start+duration
            strip.channel=channel
            strip.select=False
            if (strip.left_handle!=start or strip.right_handle!=start+duration
                    or strip.channel!=channel or strip.content_start!=start-lo):
                raise ValueError("Strip placement failed")
        start+=duration
    scene.frame_end=start-1
    overlay=cut.get("title")
    if overlay:
        title=editor.strips.new_effect("Title","TEXT",3,overlay["start"]+1,length=overlay["end"]-overlay["start"])
        title.text=overlay["text"]
        title.font_size=max(12,round(render.resolution_y*.072))
        title.location=(.5,{"top":.84,"center":.5,"bottom":.16}[overlay["position"]])
        title.color=(1,1,1,1)
        title.use_shadow=True
        title.use_box=True
        title.box_color=(.02,.03,.04,.85)
        title.select=False
    scene.frame_set(1)
    frame_screen()


def readback():
    def values(kind):
        return sorted([[int(s.left_handle)-1, int(s.right_handle)-1, int(s.left_handle-s.content_start),
                        bool(s.mute)] for s in editor.strips if s.type==kind])
    return dict(frame=scene.frame_current-1, duration=scene.frame_end, movies=values("MOVIE"),
                sound=values("SOUND"),titles=[[s.text,int(s.left_handle)-1,int(s.right_handle)-1]
                                              for s in editor.strips if s.type=="TEXT"])


def dispatch(command):
    task=command["op"]
    if task=="edit":
        if not meta: configure(command["meta"])
        set_cut(command["cut"])
    elif task=="view":
        scene.frame_set(command["frame"]+1)
    elif task=="save":
        if "FINISHED" not in bpy.ops.wm.save_as_mainfile(
                filepath="/work/edit.blend",copy=True,relative_remap=False,compress=False):
            raise RuntimeError("save failed")
    elif task!="state":
        raise ValueError("Unknown editing operation")
    return readback()


def tick():
    try:
        block=os.read(INCOMING,8192)
    except BlockingIOError:
        return .04
    if not block:
        return None
    incoming.extend(block)
    if len(incoming)>32768:
        return None
    if b"\n" not in incoming:
        return .02
    try:
        command=json.loads(incoming)
        result=dispatch(command)
        report(state=result)
    except Exception as err:
        print("Blender could not verify the requested edit:",type(err).__name__,str(err)[:160],file=sys.stderr,flush=True)
        report(error="editor_failed")
    finally:
        incoming.clear()
    return .04


bpy.app.timers.register(tick,first_interval=.2)
