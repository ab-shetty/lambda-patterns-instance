# Runpod Serverless worker for the pattern-segmentation product (deploy/handler.py). Build context = the repository root:
# in the Runpod console, New Endpoint -> Import Git Repository, this branch, Dockerfile path deploy/Dockerfile.
# The model comes from Runpod's model cache (endpoint Model field = the Hub repo, pre-downloaded on the host), else it is
# downloaded from the private Hub repo at start-up: set HF_TOKEN in the endpoint's environment (a Runpod secret).
# CUDA 12.8 build: torch 2.5/cu124 has no kernels for Blackwell GPUs (sm_120), which Runpod's 24 GB pool can hand out.
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_ENABLE_HF_TRANSFER=1
# The handler runs its own GPU self-test at start-up, so the SDK's slower fitness checks (GPU test binary, network probe,
# benchmark) are skipped. Expandable segments: fewer allocator retries when a large new sheet's 5120/4096 features are
# computed on the 24 GB slice next to the cached ones.
# WORKER_CPUS: thread pools for torch / OpenCV / post-processing. The MIG workers see 128-256 host CPUs and no quota (cpu.max
# "max"); the console lists 4 vCPUs, but 4 threads made post-processing 3-6x slower than 16 (measured 2026-12-06), and the
# defaults (64 torch / 128 OpenCV threads) made it erratic (5 s spikes).
ENV RUNPOD_SKIP_FITNESS_CHECKS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WORKER_CPUS=16
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
COPY deploy/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

WORKDIR /app
COPY refmask2former/ refmask2former/
COPY scripts/ scripts/
COPY deploy/ deploy/
# torchvision's swin_t is built with weights=None (pretrained=False in load_refunet), so nothing else is downloaded.
# Precompiled bytecode: the first start does not spend time compiling our modules.
RUN python -m compileall -q /app/refmask2former /app/scripts /app/deploy
WORKDIR /app/deploy
CMD ["python", "-u", "handler.py"]
