FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    DITTO_REPO=/app/ditto-talkinghead \
    DITTO_LOCAL_ROOT=/app/checkpoints

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 python3-pip python3-dev git ffmpeg libgl1 libglib2.0-0 ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.10 /usr/bin/python3 \
    && ln -sf /usr/bin/python3.10 /usr/bin/python

WORKDIR /app

# Clone Ditto TalkingHead (pinned commit can be overridden via build arg)
ARG DITTO_REF=main
RUN git clone --depth 1 --branch "${DITTO_REF}" https://github.com/antgroup/ditto-talkinghead.git "${DITTO_REPO}"

COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
    && pip install -r /app/requirements.txt

# Pre-download Ditto checkpoints + Whisper-tiny so workers cold-start without HuggingFace downloads.
# If a Runpod Network Volume is mounted at /runpod-volume/klonelab-ditto, handler.py prefers it automatically.
ARG BAKE_CHECKPOINTS=1
RUN if [ "${BAKE_CHECKPOINTS}" = "1" ]; then \
      python3 -c "from huggingface_hub import snapshot_download; \
        snapshot_download('digital-avatar/ditto-talkinghead', local_dir='/app/checkpoints', \
          allow_patterns=['ditto_cfg/*', 'ditto_pytorch/*', 'ditto_trt_Ampere_Plus/*']); \
        snapshot_download('openai/whisper-tiny')"; \
    fi

# Additional Ditto runtime dependencies placed after checkpoint download so GHA cache reuses heavy layers.
RUN pip install --no-cache-dir \
    "filetype>=1.2.0" \
    "imageio>=2.36.0" \
    "einops>=0.8.0" \
    "soundfile>=0.13.0" \
    "cuda-python>=12.4.0" \
    polygraphy \
    colored \
    "mediapipe==0.10.18"

# Native graphics libraries MediaPipe loads at runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libegl1 libgles2 \
    && rm -rf /var/lib/apt/lists/*

COPY handler.py /app/handler.py

# Ditto builds its blend extension with -march=native, which ties it to the build
# machine's CPU and can crash on a different GPU host. Build it for generic x86-64.
RUN sed -i 's/"-march=native", //' "${DITTO_REPO}/core/utils/blend/blend.pyxbld" \
    && ! grep -q "march=native" "${DITTO_REPO}/core/utils/blend/blend.pyxbld"
# Print a Python traceback to the worker log if native code crashes.
ENV PYTHONFAULTHANDLER=1

# Ditto compiles its Cython image-blending extension on import.
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

# Verify imports before publishing, including the model modules Ditto loads lazily,
# and open the MediaPipe face landmarker from the baked checkpoints.
RUN python3 -c "import sys, glob, pkgutil, importlib; sys.path.insert(0, '/app/ditto-talkinghead'); \
from stream_pipeline_offline import StreamSDK; import handler; \
import core.aux_models, core.models, core.aux_models.modules, core.models.modules; \
[importlib.import_module(m.name) for p in (core.aux_models, core.models) for m in pkgutil.walk_packages(p.__path__, p.__name__ + '.')]; \
from mediapipe.tasks.python import vision, BaseOptions; \
tasks = glob.glob('/app/checkpoints/**/*.task', recursive=True); \
[vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=t))).close() for t in tasks]; \
print('IMPORT_OK', len(tasks))"

# Run the handler end to end on CPU so code errors fail the build, not a paid GPU worker.
COPY smoke_test.py /app/smoke_test.py
RUN if [ "${BAKE_CHECKPOINTS}" = "1" ]; then timeout 3000 python3 -u /app/smoke_test.py; fi

CMD ["python3", "-u", "/app/handler.py"]
