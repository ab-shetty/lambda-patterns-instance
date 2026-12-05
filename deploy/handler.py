"""Runpod Serverless worker for the pattern-segmentation product (2026-11-23).

Request  (`/runsync` or `/run`):  {"input": {"image_b64": "<base64 PNG/JPEG bytes>", "box": [x, y, w, h]}}
                                   box in native px of that image; optional "scales": [5120, 4096, 3072]
Response: {"polygons": [{"outer": [[x, y], ...], "holes": [...]}, ...], "vertices": n, "size": [w, h], "box": [...],
           "timing_s": {...}, "device": "..."}   or {"error": "..."}

The checkpoint comes from Runpod's model cache when the endpoint's Model field is set to the Hub repo (pre-downloaded on the
host, not billed), else from the private Hub repo at start-up (HF_TOKEN in the endpoint's environment), or from CHECKPOINT=/path.
A warm worker keeps the model and the last image's backbone features. The first job's output carries "startup_s", the worker's
own start-up breakdown (imports, CUDA init, weights, model load)."""
import time
T0 = time.time()                                             # before the heavy imports
import base64
import os
import traceback

import runpod
import torch

from segment import Segmenter

STARTUP = {"imports_s": round(time.time() - T0, 2)}
_t = time.time()
if torch.cuda.is_available():                                # CUDA context up front, so it is timed on its own
    torch.zeros(1, device="cuda").sum().item()
STARTUP["cuda_init_s"] = round(time.time() - _t, 2)
CK = os.environ.get("CHECKPOINT")
SEG = Segmenter(CK) if CK else Segmenter.from_hub(timings=STARTUP)
STARTUP["total_s"] = round(time.time() - T0, 2)
print("startup", STARTUP, flush=True)
_FIRST = [True]


def handler(job):
    try:
        inp = job["input"]
        data = base64.b64decode(inp["image_b64"])
        box = inp["box"]
        if len(box) != 4:
            return {"error": "box must be [x, y, w, h]"}
        kw = {"scales": tuple(int(s) for s in inp["scales"])} if inp.get("scales") else {}
        out = SEG.run(data, box, **kw)
        if _FIRST[0]:                                        # the worker's own start-up breakdown, once, on its first job
            out["startup_s"] = dict(STARTUP, first_job_after_ready_s=round(time.time() - T0 - STARTUP["total_s"], 2))
            _FIRST[0] = False
        return out
    except Exception as e:                                   # report, do not crash the worker
        return {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2000:]}


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
