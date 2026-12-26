"""Build-time check: run every handler action on CPU with CUDA calls stubbed out.

Covers handler and Ditto API mismatches. It does not cover GPU-only behaviour
such as CUDA drivers, FP16 kernels, memory use or speed.
"""
import base64
import os
import pickle
import tempfile

os.environ["DITTO_STEPS"] = "2"
os.environ["WHISPER_DEVICE"] = "-1"

import torch

torch.cuda.is_available = lambda: True
torch.cuda.get_device_name = lambda *_: "cpu-smoke-test"
for cls in (torch.Tensor, torch.nn.Module):
    cls.cuda = lambda self, *a, **k: self
    cls.half = lambda self, *a, **k: self

import handler

# Ditto's motion model defaults to "cuda" and its config does not override it.
from core.models.modules.LMDM import LMDM

_lmdm_init = LMDM.__init__
LMDM.__init__ = lambda self, *a, **k: _lmdm_init(self, *a, **{**k, "device": "cpu"})

# FP16 autocast is extremely slow on CPU; run Ditto's wrappers in FP32 here.
_autocast = torch.autocast
torch.autocast = lambda *a, **k: _autocast("cpu", enabled=False)

# Two video frames per second of audio keeps CPU time and memory small.
handler.FPS = 2


def _cpu(value):
    if isinstance(value, dict):
        return {k: _cpu(v) for k, v in value.items()}
    return "cpu" if isinstance(value, str) and value == "cuda" else value


_resolve = handler._resolve_checkpoint_paths


def _cpu_paths():
    data_root, cfg_pkl = _resolve()
    with open(cfg_pkl, "rb") as f:
        cfg = _cpu(pickle.load(f))
    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as out:
        pickle.dump(cfg, out)
    return data_root, out.name


handler._resolve_checkpoint_paths = _cpu_paths


def run(**payload):
    return handler.handler({"input": payload})


with open(handler.DITTO_REPO / "example/image.png", "rb") as f:
    image = base64.b64encode(f.read()).decode("ascii")

health = run(action="health", sourceImageBase64=image)
assert health["status"] == "ready" and health["idleVideoBase64"] and health["posterBase64"]
print("SMOKE health ok", flush=True)

state = None
for sequence, seconds in enumerate((1, 2)):
    out = run(
        action="render", sessionId="smoke", sequence=sequence, epoch=0,
        portraitId=health["portraitId"],
        pcm16Base64=base64.b64encode(bytes(32000 * seconds)).decode("ascii"),
        **({"motionStateBase64": state} if state else {}),
    )
    assert out["frameCount"] == 2 * seconds and out["videoBase64"]
    state = out["motionStateBase64"]
    print(f"SMOKE render {seconds}s ok", flush=True)

# A second worker has no cached portrait and must register it from the request.
handler._PORTRAIT_CACHE.clear()
handler._SESSION_STATE.clear()
out = run(
    action="render", sessionId="smoke", sequence=2, epoch=0, sourceImageBase64=image,
    motionStateBase64=state, pcm16Base64=base64.b64encode(bytes(32000)).decode("ascii"),
)
assert out["frameCount"] == 2
print("SMOKE cross-worker render ok", flush=True)

assert "transcript" in run(action="transcribe", pcm16Base64=base64.b64encode(bytes(32000)).decode("ascii"))
print("SMOKE_OK", flush=True)
