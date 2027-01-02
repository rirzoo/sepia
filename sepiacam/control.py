"""Settings and the Unix socket that control a running sepiad. sepiactl and the tray app both use it.

One JSON object per line in, one per line back:
  {"get": true}                 -> the state: blur, edges, model, camera, app, loading, error
  {"set": {"blur": "portrait"}} -> the new state, or {"error": "..."} with nothing changed
  {"preview": true}             -> raw PREVIEW-sized RGB frames, mirrored, until the client hangs up
"""
import json
import os
import socket
import socketserver
import threading
import time
from pathlib import Path

SOCK = Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")) / "sepia.sock"  # a directory only the user can open
SETTINGS = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "sepia/settings.json"
CHOICES = {"blur": ["off", "standard", "portrait"], "edges": ["low", "medium", "crisp", "high"],
           "model": ["multiclass", "humanseg"]}
PREVIEW = (480, 270)


def load_settings(path=SETTINGS):
    """The saved settings that are still valid; a missing or damaged file gives none, so the defaults apply."""
    try:
        saved = json.loads(path.read_text())
        return {k: v for k, v in saved.items() if v in CHOICES.get(k, [])}
    except (OSError, ValueError, AttributeError):
        return {}


class Control:
    """What the frame loop and the socket threads share. The loop reads `settings` and `engine`, which are replaced
    whole and never changed in place, and writes `camera`, `app` and `error`."""

    def __init__(self, settings, load_model, path=SETTINGS):
        self.settings, self.load_model, self.path = settings, load_model, path
        self.engine = (settings["model"], load_model(settings["model"]))
        self.camera, self.app, self.error, self.loading = False, False, "", ""
        self.previews = 0
        self._frame, self._new, self._setting = None, threading.Condition(), threading.Lock()

    def state(self):
        return {**self.settings, "camera": self.camera, "app": self.app, "loading": self.loading, "error": self.error}

    def set(self, changes):
        if not isinstance(changes, dict) or not changes:
            raise ValueError("nothing to set")
        for k, v in changes.items():
            if k not in CHOICES:
                raise ValueError(f"unknown setting {k!r}")
            if v not in CHOICES[k]:
                raise ValueError(f"{k} must be one of {', '.join(CHOICES[k])}")
        with self._setting:
            new, engine = {**self.settings, **changes}, self.engine
            if new["model"] != engine[0]:  # the loop keeps using the old model until the new one is ready
                self.loading = new["model"]
                try:
                    engine = (new["model"], self.load_model(new["model"]))
                finally:
                    self.loading = ""
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(new))
            tmp.replace(self.path)
            self.settings, self.engine = new, engine
        return self.state()

    def publish(self, frame, mirror=True):
        if self.previews:
            with self._new:
                self._frame = (frame, mirror)
                self._new.notify_all()

    def stream_preview(self, conn):
        import cv2  # here, so that sepiactl starts without loading OpenCV
        conn.settimeout(3)  # a client that stops reading must not keep the camera on
        with self._new:
            self.previews += 1
            self._frame = None  # never an old picture from the last time the camera was on
        last = None
        try:
            while True:
                with self._new:
                    self._new.wait_for(lambda: self._frame is not None and self._frame is not last)
                    last = self._frame
                small = cv2.cvtColor(cv2.resize(last[0], PREVIEW, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                conn.sendall((cv2.flip(small, 1) if last[1] else small).tobytes())
                time.sleep(0.05)  # then wait for the next frame: about 15 a second from a 30 fps camera
        except OSError:
            pass  # the client hung up
        finally:
            with self._new:
                self.previews -= 1


class _Handler(socketserver.StreamRequestHandler):
    def handle(self):
        ctl = self.server.ctl
        try:
            while line := self.rfile.readline(4096):
                try:
                    req = json.loads(line)
                    if not isinstance(req, dict):
                        raise ValueError("expected a JSON object")
                    if req.get("preview"):
                        return ctl.stream_preview(self.connection)
                    if "set" not in req and "get" not in req:
                        raise ValueError("expected get, set or preview")
                    reply = ctl.set(req["set"]) if "set" in req else ctl.state()
                except Exception as e:  # a bad request or a model that won't load must not take sepiad down
                    reply = {"error": str(e).strip().split("\n")[0] or type(e).__name__}
                self.wfile.write(json.dumps(reply).encode() + b"\n")
        except OSError:
            pass


class _Server(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True


def serve(ctl, path=SOCK):
    """Answer requests in the background. Raises RuntimeError if another sepiad already does."""
    try:
        request({"get": True}, path, timeout=2)
    except OSError:
        Path(path).unlink(missing_ok=True)  # left over from a sepiad that was killed
    else:
        raise RuntimeError("sepiad is already running")
    server = _Server(str(path), _Handler)
    server.ctl = ctl
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def request(req, path=SOCK, timeout=60):  # the first NPU compile of a model takes several seconds
    with socket.socket(socket.AF_UNIX) as s:
        s.settimeout(timeout)
        s.connect(str(path))
        s.sendall(json.dumps(req).encode() + b"\n")
        line = s.makefile().readline()
    if not line:
        raise ConnectionError("sepiad closed the connection")
    return json.loads(line)
