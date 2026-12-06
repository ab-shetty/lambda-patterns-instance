"""Runpod Serverless worker for the pattern-segmentation product (2026-11-23).

Request  (`/runsync` or `/run`):  {"input": {"image_b64": "<base64 PNG/JPEG bytes>", "box": [x, y, w, h]}}
                                   box in native px of that image; optional "scales": [5120, 4096, 3072]
Response: {"polygons": [{"outer": [[x, y], ...], "holes": [...]}, ...], "vertices": n, "size": [w, h], "box": [...],
           "timing_s": {...}, "device": "...", "gpu_mem": {...}}   or {"error": "..."}

The checkpoint comes from Runpod's model cache when the endpoint's Model field is set to the Hub repo (pre-downloaded on the
host, not billed), else from the private Hub repo at start-up (HF_TOKEN in the endpoint's environment), or from CHECKPOINT=/path.
A warm worker keeps the model and the last image's backbone features. The first job's output carries "startup_s", the worker's
own start-up breakdown (imports, CUDA init and GPU self-test, weights, model load, SDK start to first job) and the wall-clock
time the Python process started (`process_start_epoch`), so a client can tell how long the container took to come up.

The Runpod SDK's own fitness checks are off (RUNPOD_SKIP_FITNESS_CHECKS=1 in the Dockerfile): the GPU self-test below covers
what matters here (a CUDA context, kernels for this GPU's architecture, a bf16 matmul that returns finite numbers), and a
failure exits the process so Runpod replaces the worker."""
import time
T0 = time.time()                                             # before the heavy imports
import base64
import os
import sys
import traceback

import runpod
import torch

from segment import Segmenter, product

# Threads sized to the worker's vCPUs, not to the host's 128 visible CPUs: torch defaulted to 64 threads and OpenCV to 128 on
# a 4-vCPU worker (the per-sheet colour step took 5 s there vs 0.5 s on 4 local CPUs). The container exposes no quota, so the
# count comes from WORKER_CPUS (Dockerfile: 4, the console's figure for the 24 GB MIG worker), else the affinity / cgroup.
import cv2
NCPU = min(16, product.usable_cpus())          # more threads never helped these ops; a shared host only adds contention
torch.set_num_threads(NCPU)
cv2.setNumThreads(NCPU)

STARTUP = {"process_start_epoch": round(T0, 3), "imports_s": round(time.time() - T0, 2)}
_t = time.time()
if torch.cuda.is_available():                                # CUDA context + kernel launch, timed on their own
    try:
        a = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
        ok = bool(torch.isfinite((a @ a).float()).all().item())
    except Exception as e:                                   # e.g. "no kernel image is available" on a new architecture
        print(f"GPU self-test failed: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        sys.exit(1)
    if not ok:
        print("GPU self-test failed: non-finite matmul result", file=sys.stderr, flush=True)
        sys.exit(1)
STARTUP["cuda_init_s"] = round(time.time() - _t, 2)
CK = os.environ.get("CHECKPOINT")
SEG = Segmenter(CK) if CK else Segmenter.from_hub(timings=STARTUP)
try:
    _cpus = len(os.sched_getaffinity(0))
except AttributeError:
    _cpus = os.cpu_count()
def _cg():
    out = {}
    for f in ("/sys/fs/cgroup/cpu.max", "/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_quota_us"):
        try:
            out[f] = open(f).read().strip()
        except OSError:
            pass
    return out


STARTUP["system"] = {"cgroup_cpu": _cg(), "cpus_visible": _cpus, "cpus_usable": NCPU, "torch_threads": torch.get_num_threads(),
                     "cv2_threads": cv2.getNumThreads(), "product_threads": product.THREADS}
STARTUP["total_s"] = round(time.time() - T0, 2)
print("startup", STARTUP, flush=True)
_FIRST = [True]
_SDK_START = [None]


def handler(job):
    t_in = time.time()
    try:
        inp = job["input"]
        data = base64.b64decode(inp["image_b64"])
        box = inp["box"]
        if len(box) != 4:
            return {"error": "box must be [x, y, w, h]"}
        kw = {"scales": tuple(int(s) for s in inp["scales"])} if inp.get("scales") else {}
        out = SEG.run(data, box, **kw)
        if _FIRST[0]:                                        # the worker's own start-up breakdown, once, on its first job
            out["startup_s"] = dict(STARTUP, sdk_start_to_first_job_s=round(t_in - (_SDK_START[0] or t_in), 2),
                                    first_job_received_epoch=round(t_in, 3))
            _FIRST[0] = False
        return out
    except Exception as e:                                   # report, do not crash the worker
        return {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2000:]}


if __name__ == "__main__":
    _SDK_START[0] = time.time()
    runpod.serverless.start({"handler": handler})
