"""Runpod Serverless handler for Ditto TalkingHead + Whisper-tiny ASR.

Supports three actions over standard Runpod /runsync:
  - health:     warm GPU models, optionally register a base64 portrait, return idle MP4 + poster.
  - transcribe: transcribe 16 kHz mono PCM16 audio via openai/whisper-tiny on GPU.
  - render:     render a 1s or 2s 16 kHz mono PCM16 chunk into a fragmented H.264 MP4 at 15 fps,
                preserving motion continuity in worker memory per sessionId AND via optional
                serialized motionState for cross-worker continuity.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import io
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import imageio_ffmpeg
import numpy as np
import runpod
import torch

os.environ.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")

FPS = 15
RATE = 16000
OVERLAP_FRAMES = 10  # Ditto native overlap_v2 = 10 frames at 25 fps (0.4s)
CONTEXT_SAMPLES = OVERLAP_FRAMES * RATE // 25  # 6400 samples = 0.4s
SUPPORTED_SAMPLES = (16000, 32000)

DITTO_REPO = Path(os.environ.get("DITTO_REPO", "/app/ditto-talkinghead"))
if str(DITTO_REPO) not in sys.path:
    sys.path.insert(0, str(DITTO_REPO))

VOLUME_ROOT = Path(os.environ.get("RUNPOD_VOLUME_PATH", "/runpod-volume/klonelab-ditto"))
LOCAL_ROOT = Path(os.environ.get("DITTO_LOCAL_ROOT", "/app/checkpoints"))
DEFAULT_STEPS = int(os.environ.get("DITTO_STEPS", "20"))
WHISPER_MODEL_ID = os.environ.get("WHISPER_MODEL_ID", "openai/whisper-tiny")
WHISPER_DEVICE = int(os.environ.get("WHISPER_DEVICE", "0"))  # -1 is CPU, for the build check

_LOCK = threading.Lock()
_DITTO_SDK = None
_WARP_M = None
_DEC_M = None
_SILENCE_COND_FRAME = None
_WHISPER_PIPELINE = None
_PORTRAIT_CACHE: dict[str, dict[str, Any]] = {}
_SESSION_STATE: dict[str, dict[str, Any]] = {}


def _resolve_checkpoint_paths() -> tuple[str, str]:
    """Prefer PyTorch checkpoints by default for cross-GPU compatibility (RTX 4090 / A5000); opt into TRT via DITTO_USE_TRT=1."""
    use_trt = os.environ.get("DITTO_USE_TRT", "0") == "1"
    trt_candidates = [
        (VOLUME_ROOT / "ditto_trt_Ampere_Plus", VOLUME_ROOT / "ditto_cfg/v0.4_hubert_cfg_trt.pkl"),
        (LOCAL_ROOT / "ditto_trt_Ampere_Plus", LOCAL_ROOT / "ditto_cfg/v0.4_hubert_cfg_trt.pkl"),
    ]
    pytorch_candidates = [
        (VOLUME_ROOT / "ditto_pytorch", VOLUME_ROOT / "ditto_cfg/v0.4_hubert_cfg_pytorch.pkl"),
        (LOCAL_ROOT / "ditto_pytorch", LOCAL_ROOT / "ditto_cfg/v0.4_hubert_cfg_pytorch.pkl"),
    ]
    candidates = (trt_candidates + pytorch_candidates) if use_trt else (pytorch_candidates + trt_candidates)
    for data_root, cfg_pkl in candidates:
        if data_root.is_dir() and cfg_pkl.is_file():
            return str(data_root), str(cfg_pkl)
    raise RuntimeError(
        f"Ditto checkpoints not found under {VOLUME_ROOT} or {LOCAL_ROOT}. "
        "Mount a populated Runpod Network Volume or bake checkpoints into the image."
    )


def _model_audio_indices(frame_count: int, fps: int = FPS, context_samples: int = CONTEXT_SAMPLES) -> list[int]:
    if frame_count < 1 or fps < 1 or context_samples < 0 or context_samples * 25 % 16000:
        raise ValueError("Invalid model frame timing")
    start = context_samples * 25 // 16000
    return [start + i * 25 // fps for i in range(frame_count)]


def _encode_jpeg(frame_bgr: np.ndarray) -> str:
    ok, encoded = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 75])
    if not ok:
        raise RuntimeError("Poster JPEG encoding failed")
    return base64.b64encode(encoded).decode("ascii")


def _encode_mp4(frames_bgr: list[np.ndarray]) -> str:
    height, width = frames_bgr[0].shape[:2]
    result = subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-v", "error", "-threads", "2",
            "-f", "rawvideo", "-pixel_format", "bgr24",
            "-video_size", f"{width}x{height}", "-framerate", str(FPS), "-i", "pipe:0",
            "-an", "-vf", "scale=out_color_matrix=bt709,format=yuv420p",
            "-c:v", "libx264", "-threads", "2", "-preset", "veryfast",
            "-tune", "zerolatency", "-profile:v", "baseline", "-level:v", "3.1",
            "-crf", "23", "-g", str(len(frames_bgr)), "-keyint_min", str(len(frames_bgr)),
            "-sc_threshold", "0", "-bf", "0", "-colorspace", "bt709",
            "-color_primaries", "bt709", "-color_trc", "bt709",
            "-movflags", "frag_keyframe+empty_moov+default_base_moof",
            "-f", "mp4", "pipe:1",
        ],
        input=b"".join(frame.tobytes() for frame in frames_bgr),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=20,
    )
    if result.returncode:
        raise RuntimeError(f"Video fragment encoding failed: {result.stderr.decode(errors='ignore')[:200]}")
    return base64.b64encode(result.stdout).decode("ascii")


def _ensure_models_loaded() -> None:
    global _DITTO_SDK, _WARP_M, _DEC_M, _WHISPER_PIPELINE
    if _DITTO_SDK is not None and _WHISPER_PIPELINE is not None:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is unavailable on this worker")
    torch.set_num_threads(4)

    from stream_pipeline_offline import StreamSDK
    from transformers import pipeline as hf_pipeline

    data_root, cfg_pkl = _resolve_checkpoint_paths()
    sdk = StreamSDK(cfg_pkl, data_root)

    # Use native PyTorch batched warp+decoder when using PyTorch checkpoints;
    # if TensorRT checkpoints are loaded, StreamSDK's built-in TRT engines are used directly.
    warp_m = None
    dec_m = None
    if hasattr(sdk.warp_f3d, "warp_net") and hasattr(sdk.warp_f3d.warp_net, "model"):
        warp_m = sdk.warp_f3d.warp_net.model.cuda().eval()
    if hasattr(sdk.decode_f3d, "decoder") and hasattr(sdk.decode_f3d.decoder, "model"):
        dec_m = sdk.decode_f3d.decoder.model.cuda().half().eval()

    whisper_pipe = hf_pipeline(
        "automatic-speech-recognition",
        model=WHISPER_MODEL_ID,
        device=WHISPER_DEVICE,
        torch_dtype=torch.float16 if WHISPER_DEVICE >= 0 else torch.float32,
    )

    _DITTO_SDK = sdk
    _WARP_M = warp_m
    _DEC_M = dec_m
    _WHISPER_PIPELINE = whisper_pipe


def _register_portrait(source_image_b64: str) -> tuple[str, dict[str, Any]]:
    raw = base64.b64decode(source_image_b64, validate=True)
    digest = hashlib.sha256(raw).hexdigest()[:16]
    if digest in _PORTRAIT_CACHE:
        return digest, _PORTRAIT_CACHE[digest]

    sdk = _DITTO_SDK
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp.write(raw)
        tmp_path = tmp.name
    try:
        crop_kwargs = {
            "crop_scale": sdk.default_kwargs.get("crop_scale", 2.3),
            "crop_vx_ratio": sdk.default_kwargs.get("crop_vx_ratio", 0),
            "crop_vy_ratio": sdk.default_kwargs.get("crop_vy_ratio", -0.125),
            "crop_flag_do_rot": sdk.default_kwargs.get("crop_flag_do_rot", True),
        }
        source_info = sdk.avatar_registrar(
            tmp_path,
            max_dim=sdk.default_kwargs.get("max_size", 1920),
            n_frames=-1,
            **crop_kwargs,
        )
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    f_s_0 = source_info["f_s_lst"][0]
    x_s_info_0 = source_info["x_s_info_lst"][0]
    frame_rgb_0 = source_info["img_rgb_lst"][0]
    m_c2o_0 = source_info["M_c2o_lst"][0]
    poster_bgr = cv2.cvtColor(frame_rgb_0, cv2.COLOR_RGB2BGR)
    idle_frames = [poster_bgr] * (FPS * 2)

    entry = {
        "source_info": source_info,
        "f_s_0": f_s_0,
        "f_s_gpu": torch.from_numpy(f_s_0).cuda().float().contiguous(),
        "x_s_info_0": x_s_info_0,
        "frame_rgb_0": frame_rgb_0,
        "M_c2o_0": m_c2o_0,
        "posterBase64": _encode_jpeg(poster_bgr),
        "idleVideoBase64": _encode_mp4(idle_frames),
        "aspectRatio": f"{frame_rgb_0.shape[1]} / {frame_rgb_0.shape[0]}",
    }
    # Keep cache bounded to 4 portraits per worker.
    if len(_PORTRAIT_CACHE) >= 4:
        oldest = next(iter(_PORTRAIT_CACHE))
        _PORTRAIT_CACHE.pop(oldest, None)
    _PORTRAIT_CACHE[digest] = entry
    return digest, entry


def _setup_sdk_for_portrait(entry: dict[str, Any]) -> None:
    sdk = _DITTO_SDK
    source_info = entry["source_info"]
    sdk.source_info = source_info
    sdk.source_info_frames = len(source_info["x_s_info_lst"])
    emo = sdk.default_kwargs.get("emo", 4)
    ch_info = sdk.default_kwargs.get("ch_info", {})
    sdk.condition_handler.setup(
        source_info,
        emo,
        eye_f0_mode=sdk.default_kwargs.get("eye_f0_mode", False),
        ch_info=ch_info,
    )
    # The silence condition needs the portrait set up first, and depends on it.
    global _SILENCE_COND_FRAME
    if "silenceCondFrame" not in entry:
        silence_feat = sdk.wav2feat.wav2feat(np.zeros(RATE // 2, dtype=np.float32))
        entry["silenceCondFrame"] = sdk.condition_handler(silence_feat, 0)[-1:]
    _SILENCE_COND_FRAME = entry["silenceCondFrame"]
    sdk.audio2motion.setup(
        sdk.condition_handler.x_s_info_0,
        overlap_v2=OVERLAP_FRAMES,
        fix_kp_cond=sdk.default_kwargs.get("fix_kp_cond", 1),
        fix_kp_cond_dim=sdk.default_kwargs.get("fix_kp_cond_dim", [0, 202]),
        sampling_timesteps=DEFAULT_STEPS,
        online_mode=True,
        v_min_max_for_clip=sdk.default_kwargs.get("v_min_max_for_clip", None),
        smo_k_d=1,
    )
    # Mouth shapes are applied relative to a rest pose (d0). Left unset, Ditto takes
    # the first frame of every chunk, so a chunk that starts mid-word treats an open
    # mouth as closed. Use one rest pose per portrait: what Ditto predicts for silence.
    if "restPose" not in entry:
        frames = sdk.audio2motion.seq_frames
        torch.manual_seed(0)
        silent = sdk.audio2motion.lmdm(
            sdk.audio2motion.s_kp_cond.copy(),
            np.repeat(_SILENCE_COND_FRAME[None], frames, axis=1),
            sdk.audio2motion.sampling_timesteps,
        )
        entry["restPose"] = sdk.audio2motion.cvt_fmt(silent[:, frames // 2 : frames // 2 + 1])[0]
        torch.seed()
    sdk.motion_stitch.setup(
        N_d=-1,
        use_d_keys=sdk.default_kwargs.get("use_d_keys", None),
        relative_d=sdk.default_kwargs.get("relative_d", True),
        drive_eye=sdk.default_kwargs.get("drive_eye", None),
        delta_eye_arr=sdk.default_kwargs.get("delta_eye_arr", None),
        delta_eye_open_n=sdk.default_kwargs.get("delta_eye_open_n", 0),
        fade_out_keys=sdk.default_kwargs.get("fade_out_keys", ("exp",)),
        fade_type=sdk.default_kwargs.get("fade_type", "d0"),
        flag_stitching=sdk.default_kwargs.get("flag_stitching", True),
        is_image_flag=source_info["is_image_flag"],
        x_s_info=source_info["x_s_info_lst"][0],
        d0=copy.deepcopy(entry["restPose"]),
        ch_info=ch_info,
        overall_ctrl_info=sdk.default_kwargs.get("overall_ctrl_info", {"delta_pitch": 2}),
    )


def _pack_motion_state(kp_cond: np.ndarray, prev_end_kp: np.ndarray | None, tail: np.ndarray) -> str:
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        kp_cond=kp_cond.astype(np.float32),
        prev_end_kp=prev_end_kp.astype(np.float32) if prev_end_kp is not None else np.array([], dtype=np.float32),
        tail=tail.astype(np.float32),
    )
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _unpack_motion_state(encoded: str) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    data = np.load(io.BytesIO(base64.b64decode(encoded, validate=True)))
    prev = data["prev_end_kp"]
    return data["kp_cond"], (prev if prev.size > 0 else None), data["tail"]


def _handle_health(payload: dict[str, Any]) -> dict[str, Any]:
    started = time.monotonic()
    _ensure_models_loaded()
    result: dict[str, Any] = {
        "status": "ready",
        "gpu": torch.cuda.get_device_name(0),
        "fps": FPS,
        "supportedSamples": list(SUPPORTED_SAMPLES),
        "asrModel": WHISPER_MODEL_ID,
        "videoEngine": "ditto",
    }
    source_b64 = payload.get("sourceImageBase64")
    if isinstance(source_b64, str) and source_b64:
        digest, entry = _register_portrait(source_b64)
        _setup_sdk_for_portrait(entry)
        result["portraitId"] = digest
        result["posterBase64"] = entry["posterBase64"]
        result["idleVideoBase64"] = entry["idleVideoBase64"]
        result["aspectRatio"] = entry["aspectRatio"]
    result["readyMilliseconds"] = round((time.monotonic() - started) * 1000)
    return result


def _handle_transcribe(payload: dict[str, Any]) -> dict[str, Any]:
    started = time.monotonic()
    _ensure_models_loaded()
    pcm_b64 = payload.get("pcm16Base64")
    if not isinstance(pcm_b64, str) or not pcm_b64:
        raise ValueError("Missing pcm16Base64 for transcription")
    raw = base64.b64decode(pcm_b64, validate=True)
    if len(raw) < 320 or len(raw) > RATE * 2 * 35:
        raise ValueError("Audio outside supported transcription duration")
    audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    out = _WHISPER_PIPELINE({"array": audio, "sampling_rate": RATE}, generate_kwargs={"language": "english"})
    transcript = str(out.get("text", "")).strip()
    return {
        "transcript": transcript,
        "asrMilliseconds": round((time.monotonic() - started) * 1000),
    }


def _handle_render(payload: dict[str, Any]) -> dict[str, Any]:
    started = time.monotonic()
    _ensure_models_loaded()
    sdk = _DITTO_SDK

    sequence = payload.get("sequence")
    epoch = payload.get("epoch")
    session_id = str(payload.get("sessionId") or "default")
    if type(sequence) is not int or not 0 <= sequence <= 10000:
        raise ValueError("Invalid sequence")
    if type(epoch) is not int or not 0 <= epoch <= 10000:
        raise ValueError("Invalid epoch")

    raw = base64.b64decode(payload["pcm16Base64"], validate=True)
    if len(raw) not in tuple(samples * 2 for samples in SUPPORTED_SAMPLES):
        raise ValueError("Expected one or two seconds of 16 kHz mono PCM16")
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    frame_count = len(pcm) * FPS // RATE
    new_frames_25 = len(pcm) * 25 // RATE

    portrait_id = payload.get("portraitId")
    source_b64 = payload.get("sourceImageBase64")
    if isinstance(portrait_id, str) and portrait_id in _PORTRAIT_CACHE:
        entry = _PORTRAIT_CACHE[portrait_id]
    elif isinstance(source_b64, str) and source_b64:
        portrait_id, entry = _register_portrait(source_b64)
    elif _PORTRAIT_CACHE:
        portrait_id, entry = next(iter(_PORTRAIT_CACHE.items()))
    else:
        raise ValueError("No portrait registered; supply sourceImageBase64")

    _setup_sdk_for_portrait(entry)

    # Restore motion continuity from either request motionStateBase64 or in-memory session cache.
    state = _SESSION_STATE.get(session_id)
    prev_end_kp = None
    tail = np.zeros(CONTEXT_SAMPLES, dtype=np.float32)

    if isinstance(payload.get("motionStateBase64"), str) and payload["motionStateBase64"]:
        kp_cond, prev_end_kp, tail = _unpack_motion_state(payload["motionStateBase64"])
        sdk.audio2motion.kp_cond = kp_cond
        sdk.audio2motion.clip_idx = max(1, sequence)
    elif state and state["epoch"] == epoch and state["sequence"] + 1 == sequence:
        sdk.audio2motion.kp_cond = state["kp_cond"].copy()
        sdk.audio2motion.clip_idx = state["clip_idx"]
        prev_end_kp = state["prev_end_kp"]
        tail = state["tail"].copy()
    else:
        sdk.audio2motion.kp_cond = sdk.audio2motion.s_kp_cond.copy()
        sdk.audio2motion.clip_idx = 0

    contextual = np.concatenate([tail, pcm])
    next_tail = pcm[-CONTEXT_SAMPLES:].copy()

    seq_frames = sdk.audio2motion.seq_frames
    aud_feat = sdk.wav2feat.wav2feat(contextual)
    aud_cond_all = sdk.condition_handler(aud_feat, 0)
    valid_len = min(len(aud_cond_all), OVERLAP_FRAMES + new_frames_25)
    aud_cond = aud_cond_all[:valid_len][None]
    if aud_cond.shape[1] < seq_frames:
        pad_n = seq_frames - aud_cond.shape[1]
        pad = np.repeat(_SILENCE_COND_FRAME[None], pad_n, axis=1)
        aud_cond = np.concatenate([aud_cond, pad], axis=1)
    elif aud_cond.shape[1] > seq_frames:
        aud_cond = aud_cond[:, :seq_frames]

    pred_kp_seq = sdk.audio2motion.lmdm(
        sdk.audio2motion.kp_cond,
        aud_cond,
        sdk.audio2motion.sampling_timesteps,
    )

    if prev_end_kp is not None and OVERLAP_FRAMES > 0:
        delta = prev_end_kp - pred_kp_seq[:, OVERLAP_FRAMES - 1 : OVERLAP_FRAMES]
        for offset, weight in enumerate((0.75, 0.5, 0.25)):
            idx = OVERLAP_FRAMES + offset
            if idx < valid_len:
                pred_kp_seq[:, idx : idx + 1] += delta * weight

    next_cond_idx = max(0, min(valid_len - OVERLAP_FRAMES, pred_kp_seq.shape[1] - 1))
    sdk.audio2motion.clip_idx += 1
    sdk.audio2motion._update_kp_cond(pred_kp_seq, next_cond_idx + 1)
    last_real_idx = max(0, min(valid_len - 1, pred_kp_seq.shape[1] - 1))
    next_prev_end_kp = pred_kp_seq[:, last_real_idx : last_real_idx + 1].copy()

    x_d_info_list = sdk.audio2motion.cvt_fmt(pred_kp_seq[:, :valid_len])
    indices = _model_audio_indices(frame_count, FPS, CONTEXT_SAMPLES)

    xs_list, xd_list = [], []
    for idx in indices:
        clamped = min(idx, len(x_d_info_list) - 1)
        xs, xd = sdk.motion_stitch(entry["x_s_info_0"], x_d_info_list[clamped])
        xs_list.append(xs)
        xd_list.append(xd)

    batch = len(indices)
    if _WARP_M is not None and _DEC_M is not None:
        f_s_b = entry["f_s_gpu"].expand(batch, -1, -1, -1, -1).contiguous()
        xs_t = torch.from_numpy(np.concatenate(xs_list, axis=0)).cuda().float()
        xd_t = torch.from_numpy(np.concatenate(xd_list, axis=0)).cuda().float()
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
            out_w = _WARP_M(f_s_b, kp_driving=xd_t, kp_source=xs_t)
            f3d_b = out_w["out"] if isinstance(out_w, dict) else out_w
            out_d = _DEC_M(f3d_b.half())
            img_t = out_d["out"] if isinstance(out_d, dict) else out_d
            render_imgs = (img_t.float().clamp_(0.0, 1.0).mul_(255.0).permute(0, 2, 3, 1)).contiguous().cpu().numpy()
    else:
        render_imgs = []
        for i in range(batch):
            f3d = sdk.warp_f3d(entry["f_s_0"], xs_list[i], xd_list[i])
            render_imgs.append(sdk.decode_f3d(f3d))

    frames_bgr = []
    for i in range(batch):
        res_rgb = sdk.putback(entry["frame_rgb_0"], render_imgs[i], entry["M_c2o_0"])
        frames_bgr.append(cv2.cvtColor(res_rgb, cv2.COLOR_RGB2BGR))

    _SESSION_STATE[session_id] = {
        "epoch": epoch,
        "sequence": sequence,
        "kp_cond": sdk.audio2motion.kp_cond.copy(),
        "clip_idx": sdk.audio2motion.clip_idx,
        "prev_end_kp": next_prev_end_kp,
        "tail": next_tail,
    }
    if len(_SESSION_STATE) > 16:
        oldest = next(iter(_SESSION_STATE))
        if oldest != session_id:
            _SESSION_STATE.pop(oldest, None)

    encoded = _encode_mp4(frames_bgr)
    return {
        "sequence": sequence,
        "epoch": epoch,
        "fps": FPS,
        "frameCount": len(frames_bgr),
        "videoBase64": encoded,
        "renderMilliseconds": round((time.monotonic() - started) * 1000),
        "portraitId": portrait_id,
        "motionStateBase64": _pack_motion_state(sdk.audio2motion.kp_cond, next_prev_end_kp, next_tail),
    }


def handler(job: dict[str, Any]) -> dict[str, Any]:
    payload = job.get("input") or {}
    action = payload.get("action")
    with _LOCK:
        if action == "health":
            return _handle_health(payload)
        if action == "transcribe":
            return _handle_transcribe(payload)
        if action == "render":
            return _handle_render(payload)
        raise ValueError(f"Unsupported action: {action!r}")


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
