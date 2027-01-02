"""Checks for sepiad's settings and control socket, without the camera.
Run: ~/.local/share/sepia/venv/bin/python tests/test_control.py"""
import json
import socket
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from sepiacam.control import CHOICES, PREVIEW, Control, load_settings, request, serve
from sepiacam.sepiad import BLURS, MODEL

assert CHOICES["blur"] == ["off", *BLURS] and CHOICES["model"] == list(MODEL), "the socket offers what sepiad has"

tmp = Path(tempfile.mkdtemp())
path, sock = tmp / "sepia/settings.json", tmp / "s.sock"
assert load_settings(path) == {}, "no file"
loaded = []


def load_model(name):
    if loaded and name == "humanseg" and broken:
        raise RuntimeError("no such model\nlong trace")
    loaded.append(name)
    return object()


broken = True
ctl = Control({"blur": "standard", "edges": "crisp", "model": "multiclass"}, load_model, path)
sock.touch()  # a stale socket file is replaced
server = serve(ctl, sock)
ask = lambda req: request(req, sock, timeout=5)
assert ask({"get": True})["blur"] == "standard"
assert ask({"set": {"blur": "portrait", "edges": "low"}})["edges"] == "low"
assert load_settings(path) == {"blur": "portrait", "edges": "low", "model": "multiclass"}, "saved"
for bad in ({"set": {"blur": "x"}}, {"set": {"edges": "low", "power": 1}}, {"set": {"blur": []}}, {"set": 3}, {"set": {}}, {}, [1]):
    assert set(ask(bad)) == {"error"}, bad
before = ctl.engine
assert ask({"set": {"model": "humanseg"}}) == {"error": "no such model"}
assert ctl.engine is before and ctl.settings["model"] == "multiclass" and not ctl.loading, "old model kept"
broken = False
assert ask({"set": {"model": "humanseg"}})["model"] == "humanseg" and ctl.engine[0] == "humanseg"
try:
    serve(ctl, sock)
    raise AssertionError("a second sepiad must not take over the socket")
except RuntimeError:
    pass

path.write_text('{"blur": "portrait", "edges": "gone", "other": 1}')
assert load_settings(path) == {"blur": "portrait"}, "invalid values dropped"
for text in ("{", "[]", '"x"'):
    path.write_text(text)
    assert load_settings(path) == {}, text

# Preview: whole frames, mirrored, in RGB; hanging up, or not reading, lets go of the camera.
frame = np.zeros((720, 1280, 3), np.uint8)
frame[:, :640] = (255, 0, 0)  # blue on the left, in BGR
stop = threading.Event()
threading.Thread(target=lambda: [ctl.publish(frame.copy()) or time.sleep(0.02) for _ in iter(stop.is_set, True)], daemon=True).start()


def until(check, seconds):
    end = time.monotonic() + seconds
    while not check() and time.monotonic() < end:
        time.sleep(0.02)
    return check()


with socket.socket(socket.AF_UNIX) as c:
    c.connect(str(sock))
    c.sendall(json.dumps({"preview": True}).encode() + b"\n")
    size = PREVIEW[0] * PREVIEW[1] * 3
    data = c.makefile("rb").read(size * 2)
    img = np.frombuffer(data[size:], np.uint8).reshape(PREVIEW[1], PREVIEW[0], 3)
    assert img[0, 0].tolist() == [0, 0, 0] and img[0, -1].tolist() == [0, 0, 255], "mirrored RGB"
    assert ctl.previews == 1
assert until(lambda: ctl.previews == 0, 2), "hung up"
with socket.socket(socket.AF_UNIX) as c:
    c.connect(str(sock))
    c.sendall(b'{"preview": true}\n')
    assert until(lambda: ctl.previews == 1, 2) and until(lambda: ctl.previews == 0, 6), "a stuck client is dropped"
stop.set()
server.shutdown()
print("ok")
