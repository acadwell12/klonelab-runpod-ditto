# Runpod Serverless Ditto + Whisper Worker

Containerized x86 CUDA worker for Klonelab live calls on Runpod Serverless (`ADA_24` RTX 4090 primary, `AMPERE_24` RTX A5000 / L4 fallback).

## What runs inside
- **Ditto TalkingHead** (full x86 TensorRT when `ditto_trt_Ampere_Plus` is present, or batched PyTorch FP16 fallback).
- **Whisper-tiny** (`openai/whisper-tiny` on GPU) for English speech-to-text.

## Build & Publish
Push to GitHub and trigger `.github/workflows/build-runpod-ditto.yml`, or build locally:

```bash
docker build -t ghcr.io/<your-org>/klonelab-runpod-ditto:latest services/runpod-ditto
docker push ghcr.io/<your-org>/klonelab-runpod-ditto:latest
```

## Recommended Runpod Serverless Endpoint Settings
- **Name**: `klonelab-ditto` (auto-discovered by Klonelab if `RUNPOD_DITTO_ENDPOINT_ID` is not set)
- **GPU Pools**: `ADA_24` (RTX 4090, ~$1.34/hr active), fallback `AMPERE_24` (RTX A5000 / L4, ~$0.75/hr active)
- **Active / Min Workers**: `0` ($0/hr when idle)
- **Max Workers**: `2`
- **Idle Timeout**: `30` seconds
- **Execution Timeout**: `60` seconds

Set `RUNPOD_DITTO_ENDPOINT_ID` in Replit Environment Variables (optional if endpoint is named `klonelab-ditto`).
