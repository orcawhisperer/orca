"""Start one editor in a disposable Linux user, mount, PID and network namespace.

The display server and its input driver run inside the same private namespace.
The parent has no desktop capture or input facility. It receives screenshots of
this display over a private pipe. All application writes stay in memory.
"""
import base64
import json
import os
from pathlib import Path
import resource
import select
import stat
import subprocess
import threading
import time

HERE = Path(__file__).resolve().parent
WIDTH, HEIGHT = 1152, 720
MAX_FILE = 128 * 1024 * 1024
APPS = {"text": "mousepad", "video": "blender"}


class WorkspaceError(Exception):
    """A local error that is safe to show in the work window."""


def _system(program):
    for root in ("/usr/bin", "/bin"):
        path = Path(root, program)
        if path.is_file() and os.access(path, os.X_OK):
            return path
    raise WorkspaceError(f"Install {program} before starting this workspace.")


def blender_install():
    # Only a standard system package or Blender's extracted distribution.
    # Never resolve a program named by a model or by document text.
    link = Path.home() / ".local/bin/blender"
    if link.is_symlink() and link.is_file():
        binary = link.resolve(strict=True)
        if (binary.name == "blender" and binary.parent.name.startswith("blender-")
                and (binary.parent / "lib").is_dir()
                and any(binary.parent.glob("[0-9]*.*/scripts/startup"))):
            return binary.parent
    return _system("blender")


def _snapshot(source, app):
    if source is None:
        if app == "video":
            raise WorkspaceError("Select a local MP4 for video editing.")
        return b""
    # Work from a snapshot. A later save, rename or symlink in the source
    # directory cannot redirect an operation or change the file in the app.
    try:
        fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
        with os.fdopen(fd, "rb") as stream:
            before = os.fstat(fd)
            limit = MAX_FILE if app == "video" else 1024 * 1024
            if not stat.S_ISREG(before.st_mode) or before.st_size > limit:
                raise WorkspaceError("Use a regular file within the workspace size limit.")
            data = stream.read(limit + 1)
            after = os.fstat(fd)
            if (before.st_mtime_ns != after.st_mtime_ns or before.st_size != len(data)
                    or after.st_size != len(data) or len(data) > limit):
                raise WorkspaceError("The source changed. Open a new copy.")
    except OSError:
        raise WorkspaceError("I couldn't open that file. Choose a readable local file.") from None
    if app == "text":
        try:
            data.decode("utf-8")
        except UnicodeError:
            raise WorkspaceError("Choose a UTF-8 text file.") from None
        if b"\0" in data:
            raise WorkspaceError("Choose a plain text file.")
    elif data[4:8] != b"ftyp":
        raise WorkspaceError("Choose an MP4 file.")
    return data


def _launch(app, data, errors):
    if app not in APPS:
        raise WorkspaceError("Choose a video or text workspace.")
    fds = []
    args = [str(_system("bwrap")), "--unshare-all", "--die-with-parent", "--new-session",
            "--cap-drop", "ALL", "--clearenv", "--hostname", "orca",
            "--proc", "/proc", "--dev", "/dev", "--dir", "/etc", "--size", str(8 << 20), "--tmpfs", "/usr/bin",
            "--size", str(8 << 20), "--tmpfs", "/run",
            "--size", str(320 << 20), "--tmpfs", "/tmp",
            "--size", str(512 << 20), "--tmpfs", "/work",
            "--size", str(64 << 20), "--tmpfs", "/home",
            "--perms", "0700", "--dir", "/home/guest",
            "--perms", "0700", "--dir", "/run/guest", "--chdir", "/home/guest"]

    def mount(path, dest=None):
        args.extend(("--ro-bind", str(path), str(dest or path)))

    def literal(path, contents):
        fd = os.memfd_create("orca-input", os.MFD_CLOEXEC)
        fds.append(fd)
        with os.fdopen(fd, "wb", closefd=False) as f:
            f.write(contents)
            f.flush()
            f.seek(0)
        args.extend(("--ro-bind-data", str(fd), path))

    # No host /home, /tmp, /run, /etc or executable search path. In
    # particular there is no broker socket, launcher, shell or user profile.
    for name in ("lib", "lib64"):
        if Path("/usr", name).is_dir():
            mount(Path("/usr", name))
        path = Path("/", name)
        if path.is_symlink():
            args.extend(("--symlink", os.readlink(path), str(path)))
        elif path.is_dir():
            mount(path)
    args.extend(("--symlink", "usr/bin", "/bin"))
    for folder in ("X11", "xkeyboard-config-2", "fonts", "fontconfig", "glib-2.0", "icons", "mime", "themes",
                   "gtk-3.0", "gtksourceview-4", "gtksourceview-5", "glvnd", "drirc.d",
                   "vulkan", "locale", "icu", "libdrm", "proj", "color", "zoneinfo"):
        path = Path("/usr/share") / folder
        if path.is_dir():
            mount(path)
    for path in ("/etc/fonts", "/etc/ld.so.cache", "/var/cache/fontconfig"):
        if Path(path).exists():
            mount(path)
    for program in ("Xvfb", "xkbcomp", "python3"):
        mount(_system(program), "/usr/bin/" + program)
    if app == "video":
        blender = blender_install()
        if blender.is_dir():
            mount(blender, "/opt/blender")
        else:
            mount(blender, "/usr/bin/blender")
            mount("/usr/share/blender")
        for program in ("ffmpeg", "ffprobe"):
            mount(_system(program))
    else:
        mount(_system("mousepad"))
    for name, value in {
        "HOME": "/home/guest", "USER": "guest", "LOGNAME": "guest",
        "PATH": "/usr/bin", "LANG": "C.UTF-8", "TZ": "UTC",
        "XDG_RUNTIME_DIR": "/run/guest", "DISPLAY": ":71",
        "GSETTINGS_BACKEND": "memory", "GDK_BACKEND": "x11",
        "GTK_THEME": "Adwaita", "NO_AT_BRIDGE": "1", "GIO_USE_VFS": "local",
        "LIBGL_ALWAYS_SOFTWARE": "1", "LP_NUM_THREADS": "3",
        "BLENDER_USER_CONFIG": "/home/guest/blender-config",
        "XDG_CURRENT_DESKTOP": "Orca", "OMP_NUM_THREADS": "2",
    }.items():
        args.extend(("--setenv", name, value))
    mount(HERE / "guest", "/driver")
    try:
        # Xvfb uses /bin/sh to launch xkbcomp during keyboard setup. Make
        # a disposable copy and remove it before the editor starts.
        fd = os.open("/bin/sh", os.O_RDONLY | os.O_CLOEXEC)
        fds.append(fd)
        args.extend(("--perms", "0500", "--file", str(fd), "/usr/bin/sh"))
        uid, gid = os.getuid(), os.getgid()
        literal("/etc/passwd", f"guest:x:{uid}:{gid}:Guest:/home/guest:/bin/false\n".encode())
        literal("/etc/group", f"guest:x:{gid}:\n".encode())
        literal("/asset/source." + ("mp4" if app == "video" else "txt"), data)
        args.extend(("--remount-ro", "/", "/usr/bin/python3", "-I", "-B", "-S",
                     "/driver/run.py", app, str(WIDTH), str(HEIGHT)))
        return subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=errors, env={"PATH": "/usr/bin"}, close_fds=True,
                                bufsize=0, pass_fds=fds)
    finally:
        for fd in fds:
            os.close(fd)


class Session:
    def __init__(self, app, source, *, errors=subprocess.DEVNULL):
        self.app = app
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self.process = _launch(app, _snapshot(source, app), errors)

    def close(self):
        if self._closed.is_set():
            return
        self._closed.set()
        self.process.stdin.close()
        try:
            self.process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=3)
        self.process.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def request(self, op, *, timeout=15, limit=8 << 20, check=None, **data):
        body = json.dumps(dict(op=op, **data), ensure_ascii=True).encode() + b"\n"
        if len(body) > 65536:
            raise WorkspaceError("The request is too large.")
        with self._lock:
            if self._closed.is_set():
                raise WorkspaceError("The workspace is closed.")
            deadline = time.monotonic() + timeout
            try:
                raw = bytearray()
                if check:
                    check()
                if self.process.stdin.write(body) != len(body):
                    raise OSError()
                while not raw.endswith(b"\n"):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not select.select([self.process.stdout], [], [], remaining)[0]:
                        raise TimeoutError()
                    block = os.read(self.process.stdout.fileno(), 131072)
                    if not block or len(raw) + len(block) > limit:
                        raise ValueError()
                    raw += block
                result = json.loads(raw)
                if not isinstance(result, dict):
                    raise ValueError()
                return result
            except (ValueError, OSError, RecursionError):
                # The stream cannot be reused after a partial operation.
                self.close()
                raise WorkspaceError("The isolated editor stopped responding. Check its dependencies and start a new copy.") from None
