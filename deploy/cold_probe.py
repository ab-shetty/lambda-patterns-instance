#!/usr/bin/env python3
"""Cold-start probe for the Runpod endpoint: optionally wait until no worker is up (idle timeout passed), then send one
box from a real-world test sheet and print the round trip, Runpod's delay (queue + cold start), the GPU-side timing and,
for a new worker's first job, the worker's start-up breakdown (`startup_s`).
    python3 deploy/cold_probe.py --endpoint 5crvpzv67a8ed1 [--cold] [--sheet 12] [--n 1]"""
import argparse
import json
import os
import sys
import time
import urllib.request

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from app import RunpodBackend, Sheets, render_instance_mask  # noqa: E402


def health(be):
    return be._call(be.base + "/health")


def first_box(sheets, i):
    """Bounding box (x, y, w, h) of the first labelled instance's first ring, padded a little."""
    img = sheets.image(i); h, w = img.shape[:2]
    seg = next(iter(sheets.families(i).values()))[0]
    m = render_instance_mask(seg, h, w).astype(np.uint8)
    x, y, bw, bh = cv2.boundingRect(m)
    p = max(4, int(0.05 * max(bw, bh)))
    return [max(0, x - p), max(0, y - p), min(w, x + bw + p) - max(0, x - p), min(h, y + bh + p) - max(0, y - p)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="5crvpzv67a8ed1")
    ap.add_argument("--cold", action="store_true", help="wait until the endpoint has no worker up before sending")
    ap.add_argument("--sheet", type=int, default=12)
    ap.add_argument("--n", type=int, default=1, help="boxes to send back to back (the first one is the cold one)")
    a = ap.parse_args()
    be = RunpodBackend(a.endpoint)
    sheets = Sheets()
    data, box = sheets.raw(a.sheet), first_box(sheets, a.sheet)
    if a.cold:
        t0 = time.time()
        while True:
            w = health(be)["workers"]
            if w.get("idle", 0) + w.get("running", 0) + w.get("initializing", 0) == 0:
                break
            if time.time() - t0 > 600:                 # a FlashBoot-parked worker can stay listed as idle
                break
            time.sleep(10)
        print(f"waited {time.time() - t0:.0f} s; health {json.dumps(health(be)['workers'])}", flush=True)
    for k in range(a.n):
        t_sent = time.time()
        out = be.run(data, box)
        row = {"box": k, "round_trip_s": out["round_trip_s"], "runpod_delay_s": out["runpod_delay_s"],
               "device": out.get("device"), "timing_s": out.get("timing_s"), "gpu_mem": out.get("gpu_mem"), "vertices": out.get("vertices")}
        if "startup_s" in out:
            st = row["startup_s"] = out["startup_s"]
            if "process_start_epoch" in st:          # needs the two clocks to agree to ~0.1 s (both NTP-synced)
                row["request_to_python_start_s"] = round(st["process_start_epoch"] - t_sent, 2)
                row["request_to_handler_s"] = round(st["first_job_received_epoch"] - t_sent, 2)
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
