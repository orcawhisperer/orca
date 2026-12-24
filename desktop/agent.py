"""Observe one application, ask for one action, check it, then observe again.

The model has no access to the session object. Only this controller maps an
action to an input gesture or a validated timeline operation. A model saying
"finish" stops the loop. It is never evidence that the request succeeded.
"""
import threading
import time
import unicodedata

from planner import MAX_STEPS, TEXT_INPUTS, payload
from sandbox import WorkspaceError


class Interrupted(WorkspaceError):
    def __init__(self):
        super().__init__("Stopped. Check the copy for changes already made.")


class Grant:
    """Permission for one request. It can only transition to revoked."""
    def __init__(self,seconds=360):
        self.cancelled=threading.Event()
        self.deadline=time.monotonic()+seconds

    def revoke(self):
        self.cancelled.set()

    def check(self):
        if self.cancelled.is_set():
            raise Interrupted()
        if time.monotonic()>=self.deadline:
            raise WorkspaceError("The time limit was reached. Check the copy before continuing.")

    def wait(self,seconds):
        self.cancelled.wait(seconds)
        self.check()


def safe_text(value,limit):
    return (type(value)==str and 0<len(value.strip()) and len(value)<=limit
            and all(c in ("\n","\t") or not unicodedata.category(c).startswith("C") for c in value))


def command(name,args,video):
    """Map the subset of editor functions to immutable, absolute source ranges."""
    version=video["cut"]
    cut=dict(version)
    if name=="replace_ranges" and set(args)=={"ranges"}:
        ranges=args["ranges"]
        if type(ranges)!=list or not 1<=len(ranges)<=8:
            raise ValueError()
        # The sequencer uses [start, end] pairs. Accept either pairs or the
        # equivalent named fields from the function declaration.
        if all(type(r)==dict and set(r)=={"start","end"} for r in ranges):
            ranges=[[row["start"],row["end"]] for row in ranges]
        if not all(type(r)==list and len(r)==2 and all(type(i)==int for i in r) for r in ranges):
            raise ValueError()
        cut["ranges"]=ranges
    elif name=="set_title" and set(args)=={"text","start","end","position"}:
        if not safe_text(args["text"],48):raise ValueError()
        cut["title"]=args
    elif name=="remove_title" and not args:
        cut["title"]=None
    elif name=="mute_audio" and set(args)=={"muted"} and video["source"]["audio"]:
        cut["mute"]=args["muted"]
    elif name=="show_frame" and set(args)=={"frame"}:
        return "view",args
    elif name=="undo_edit" and not args:
        return "undo",{}
    elif name=="render_preview" and not args:
        return "render",{}
    else:
        raise ValueError()
    return "edit",{"cut":cut}


def summary(screen):
    """Only describe verifiable properties of the copy, never model claims."""
    if not screen.get("main"):
        return "The editor needs attention."
    if video:=screen.get("video"):
        meta=video["source"]
        cut=video["cut"]
        length=sum(b-a for a,b in cut["ranges"])
        seconds=length*meta["fps_den"]/meta["fps_num"]
        if video["rendering"]:which="Rendering the preview."
        elif video["preview"]:which="Preview ready to review."
        elif video["render_failed"]:which="Render failed."
        else:which="No current preview."
        return f"{which} The timeline is {seconds:.2f} seconds."
    doc=screen["document"]
    if doc["dirty"]:return "The copy has unsaved input."
    if not doc["changed"]:return "No change to the saved copy."
    if doc["saved"]:return f"Saved a working copy with {doc['lines']} lines. Review the text."
    return "Check the document before continuing."


def supported_input(name,args):
    keys={"click":{"x","y"},"double_click":{"x","y"},"triple_click":{"x","y"},
          "drag_and_drop":{"start_x","start_y","end_x","end_y"},"type":{"text","press_enter"},
          "move":{"x","y"},"hotkey":{"keys"},"press_key":{"key"},
          "scroll":{"x","y","direction","magnitude_in_pixels"}}
    return name in TEXT_INPUTS and not (args.keys()-keys[name])


VIDEO_CHANGES={"replace_ranges","mute_audio","set_title","remove_title","undo_edit"}


def consumed(name,status):
    # Hide spent actions from the next request, and enforce this locally too.
    # A relative change is never an instruction to keep applying the delta.
    if status not in ("applied","unchanged","preview_ready","ready"):
        return set()
    if name=="undo_edit":return VIDEO_CHANGES.copy()
    if name=="render_preview":return VIDEO_CHANGES|{"render_preview"}
    if name in ("set_title","remove_title"):
        return {"set_title","remove_title","undo_edit"}
    return {name,"undo_edit"}


class Agent:
    def __init__(self,session,model,emit=lambda kind,value: None):
        self.session=session
        self.model=model
        self.emit=emit
        self.previous=[]
        self.general=None

    def observe(self,grant,start=False):
        attempts=30 if start else 5
        for _ in range(attempts):
            result=self.session.request("observe",timeout=45 if start else 8,check=grant.check)
            grant.check()
            if result.get("main"):
                self.emit("screen",result)
                return result
            if result.get("error"):break
            grant.wait(.12)
        raise WorkspaceError("The editor lost focus or needs attention. I paused.")

    def scan(self,grant,**args):
        result=self.session.request("scan",timeout=35,check=grant.check,**args)
        grant.check()
        if "png" not in result:
            raise WorkspaceError("I couldn't inspect those frames. Review the edit before continuing.")
        return result

    def act(self,name,args,screen,grant):
        app=self.session.app
        options=dict(expected=screen["frame"],check=grant.check)
        if app=="text" and supported_input(name,args):
            return self.session.request("perform",name=name,args=args,**options).get("status")
        if app=="video":
            state=screen["video"]
            try:
                action,details=command(name,args,state)
                return self.session.request(action,**details,**options,revision=state["revision"],
                                            timeout=40).get("status")
            except ValueError:pass
        return "blocked"

    def run(self,goal,grant):
        if not safe_text(goal,1200):
            raise WorkspaceError("Enter a task in 1 to 1,200 characters.")
        self.emit("status","Checking the editor…")
        video=self.session.app=="video"
        screen=self.observe(grant,start=True)
        if video and self.general is None:
            self.emit("status","Reading source frames…")
            self.general=self.scan(grant)
        sheet=self.general
        history=[]
        used=set()
        initial=screen
        previous=self.previous
        self.previous=(previous+[goal])[-4:]
        began=time.monotonic()
        stale=0
        inspected=set()
        selected_all=False
        for i in range(MAX_STEPS):
            grant.check()
            if screen.get("video") and screen["video"]["rendering"]:
                raise WorkspaceError("A render is still running. Wait or stop it first.")
            self.emit("status",f"Planning step {i+1} of {MAX_STEPS}…")
            proposal=payload(self.session.app,goal,previous,history,screen,sheet,initial,used,self.general)
            name,args=self.model.next(proposal,check=grant.check)
            grant.check()
            if name in used:
                raise WorkspaceError("That change was already made. I paused before repeating it.")
            if name=="finish" and not args:
                return self.observe(grant)
            if name=="ask_user" and set(args)=={"question"} and safe_text(args["question"],360):
                self.emit("question",args["question"])
                return self.observe(grant)
            if name=="inspect_frames" and video and set(args)=={"start","end"}:
                if args in [r.get("bounds") for r in history]:
                    used.add(name)
                    record=dict(action=name,result="already_sampled")
                else:
                    sheet=self.scan(grant,**args)
                    inspected.add(tuple(sheet["frames"]))
                    if len(inspected)>=3:used.add(name)
                    record=dict(action=name,result="sampled",frames=sheet["frames"],bounds=args)
            elif name=="take_screenshot" and not args:
                record=dict(action=name,result="observed")
            elif name=="wait" and args.keys() <= {"seconds"}:
                seconds=args.get("seconds",1)
                if type(seconds) not in (int,float) or not 0<seconds<=3:
                    raise WorkspaceError("The requested wait is outside the step limit.")
                grant.wait(seconds)
                record=dict(action=name,result="waited")
            else:
                replacement=None
                if (not video and name=="type" and selected_all
                        and type(args.get("text"))==str and type(args.get("press_enter",False))==bool):
                    replacement=args["text"]+("\n" if args.get("press_enter",False) else "")
                    if not replacement.strip():
                        raise WorkspaceError("I paused before clearing the whole document.")
                    if screen["document"]["terminal_newline"] and not replacement.endswith("\n"):
                        replacement+="\n"
                    args=dict(args,text=replacement,press_enter=False)
                status=self.act(name,args,screen,grant)
                grant.check()
                if status=="rendering":
                    self.emit("status","Rendering a new preview…")
                    while True:
                        grant.wait(.35)
                        screen=self.observe(grant)
                        info=screen["video"]
                        if not info["rendering"]:break
                    if not info["preview"]:
                        raise WorkspaceError("The preview failed its render or stream check. Check the timeline.")
                    status="preview_ready"
                elif status=="stale":
                    stale+=1
                    if stale>2:raise WorkspaceError("The screen kept changing. I paused before the next step.")
                elif status not in ("applied","dispatched","ready","viewed","unchanged","no_undo",
                                    "invalid_frame","invalid_cut"):
                    raise WorkspaceError("That input is outside the editor controls. I paused without continuing.")
                record=dict(action=name,result=status)
                if name=="type":record["characters"]=len(args["text"])
                if name in ("hotkey","press_key"):
                    record["keys"]=args.get("keys",[args.get("key")])
                if video:
                    used.update(consumed(name,status))
                    if status=="applied":
                        record["previous_cut"]=screen["video"]["cut"]
                    sheet=self.general
            self.emit("step",dict(record,elapsed_ms=round((time.monotonic()-began)*1000)))
            history.append(record)
            grant.wait(.25 if video else .14)
            before=screen
            screen=self.observe(grant)
            # Ctrl+S and render are explicit local commit points. Stop at the
            # first usable saved result. A later step must be a new request.
            if not video:
                selected_all=bool(name=="hotkey" and record["result"]=="dispatched"
                    and [key.lower() for key in args["keys"]] in (["ctrl","a"],["control","a"]))
                if name=="type" and record["result"]=="dispatched" and replacement is not None:
                    # A full replacement is one edit. Keep the result on the
                    # private disk for review and read back every character.
                    # A second "move the last item first" would rotate twice.
                    result=self.act("hotkey",{"keys":["ctrl","s"]},screen,grant)
                    if result!="dispatched":
                        raise WorkspaceError("The screen changed before saving the copy. Check the text.")
                    self.emit("step",dict(action="hotkey",keys=["Ctrl","S"],result=result,
                                          elapsed_ms=round((time.monotonic()-began)*1000)))
                    screen=self.observe(grant)
                    saved=self.session.request("export",check=grant.check).get("text")
                    if type(saved)!=str or saved.replace("\r\n","\n")!=replacement:
                        raise WorkspaceError("The saved copy differs from the proposed text. Check the working copy.")
                    return screen
            if name=="render_preview" and screen["video"]["preview"]:return screen
            if (not video and name=="hotkey" and record["result"]=="dispatched"
                    and len(args["keys"])==2 and args["keys"][1].lower()=="s"
                    and screen["document"]["saved"] and not screen["document"]["dirty"]):
                return screen
            record["screen_changed"]=screen["frame"]!=before["frame"]
            if (len(history)>=3 and all(r==record for r in history[-3:])
                    and not record["screen_changed"] and name!="press_key"):
                raise WorkspaceError("The last few steps made no visible progress. I paused.")
        raise WorkspaceError("Reached the step limit. Check the copy before continuing.")
