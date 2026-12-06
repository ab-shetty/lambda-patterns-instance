# Box-and-see app on Runpod Serverless

`deploy/handler.py` is a Runpod Serverless worker running the shipped product (fgavg78 + `scripts/product.py`) for one box;
`deploy/app.py` + `app.html` is the front end (pick one of the 28 real sheets, drag a box, see the polygons with the human
label for comparison, download JSON). `deploy/segment.py` is the shared inference code (checked against the evaluator: HF14
sheet 12 q0 / q1 0.9311 / 0.9490 vs 0.9323 / 0.9472 GPU-scored, CPU float32 vs GPU bf16).

## Create the endpoint (Runpod console, once)

1. Settings -> connect GitHub; give Runpod access to `ab-shetty/lambda-patterns-instance`.
2. Serverless -> New Endpoint -> Import Git Repository: branch `reference-conditioned-mixed-real-2026-07-16`,
   Dockerfile path `deploy/Dockerfile` (build context: repository root).
3. Settings (recommended; measured 2026-12-06, see "Cold starts" below):

   | Setting | Value | Why |
   |---|---|---|
   | GPU configuration | Latest generation: tick **48 GB** and **24 GB** | 48 GB started containers in 4-12 s and FlashBoot resumed 2 of 4 times; 24 GB took 14-39 s and never resumed (busier pool). 24 GB stays as the fallback. |
   | Worker priority | **Most VRAM** | Uses 48 GB whenever it can, 24 GB only when 48 GB is unavailable. "Availability" would switch to 24 GB whenever 48 GB is busier. |
   | Active workers | 0 | No always-on worker (the only setting that removes cold starts entirely, billed around the clock). |
   | Max workers | 1 today; **2-3 before real users** | With 1, two users at once queue behind each other. Unused headroom costs nothing. |
   | Idle timeout | **45 s** | Boxes in one session reuse the running worker; the worker is billed for this long after its last box. Runpod's cost model: 5 -> 60 s cuts cold-start hits sharply for ~1% more cost; much longer only adds cost. |
   | FlashBoot | **On**, Standard | Pauses an idle worker instead of removing it; a resume answered in 0.8 s (2.3-3.2 s round trip). "Priority" (held workers, higher hit rate) needs Runpod sales. |
   | Initialization timeout | 420 s (default) | Start-up takes ~3 s; the default only matters if a worker hangs. |
   | Execution timeout | 600 s | A box takes 1-5 s; this only catches hung jobs. |
   | Container disk | 20 GB | |
   | Allowed CUDA versions (Advanced) | 12.8 and newer | The image is built on CUDA 12.8 (Blackwell GPUs need it); older host drivers can't run it. |
   | Model (cached models) | `abshetty/floz-refunet-swint-fgavg78` + a Hugging Face read token | Runpod pre-downloads the weights onto the host (`/runpod-volume/huggingface-cache`, not billed); the worker reads them in 0 s instead of downloading at every start. Best effort: if no host with the cache is free, Runpod downloads before start. |
   | Environment: `HF_TOKEN` | The same read token, as a Runpod secret | Fallback download if the cache is not there. |
   | Environment: `WORKER_CPUS` | 16 (also the image default) | Thread pools for torch / OpenCV / post-processing. The MIG workers see 128-256 host CPUs and expose no CPU quota; the console lists 4 vCPUs, but 4 threads made post-processing 3-6x slower, and the library defaults (64 / 128 threads) gave erratic 5 s spikes. |

4. Copy the endpoint ID.

Later code changes reach the endpoint through a new GitHub release (Runpod rebuilds on releases). Changing an environment
variable in the console restarts the workers without a rebuild.

**Unused endpoints are scaled down by Runpod:** after 3 days with no requests, max workers drops to 2; after 7 days, to 0,
and requests then fail with `ENDPOINT_PAUSED` until max workers is raised again. Any request resets the timer.

## Cold starts (measured 2026-12-06, `deploy/cold_probe.py`)

The worker's own start-up, reported in the first job's `startup_s`: imports 1.7-2.7 s, GPU self-test 0.3 s, weights from the
model cache 0 s, model load 0.3-0.4 s (total 2.2-3.5 s), then ~1 s for the Runpod SDK to fetch the job. The SDK's own
fitness checks are skipped (`RUNPOD_SKIP_FITNESS_CHECKS=1`); the handler's GPU self-test exits the process on a broken GPU.

| Round trip of the first box after the worker went idle | 24 GB slice | 48 GB slice |
|---|---|---|
| FlashBoot resume | never (0 of 6) | 2.3-3.2 s (2 of 4) |
| New container | 22-44 s (container start 14-39 s) | 12-18 s (container start 4-12 s) |

Warm, 48 GB, 16 threads: first box on a new sheet 2.4-3.2 s, later boxes on the same sheet 0.9-1.3 s.

The time before the handler starts is Runpod's: picking a host and starting the container. It varies from host to host
(Runpod's own benchmarks show the same), was never accompanied by throttled workers, and does not depend on the image. Only
active workers remove it. FlashBoot resumes more often with steadier traffic (Runpod: "most effective on endpoints with
consistent traffic"), so real use should resume more often than this one-request-every-8-minutes test.

    python3 deploy/cold_probe.py --endpoint 5crvpzv67a8ed1 --n 2 --sheet 12    # one box now; its first job reports startup_s
    python3 deploy/cold_probe.py --cold ...                                     # wait for the workers to go down first

## Run the front end (your machine; no GPU or torch needed)

    pip install -r deploy/requirements-app.txt
    export HF_TOKEN=...          # read access to the private dataset abshetty/floz-synth-v5 (the 28 sheets)
    export RUNPOD_API_KEY=...    # Runpod key with access to the endpoint
    python3 deploy/app.py --endpoint 5crvpzv67a8ed1
    open http://127.0.0.1:7860

Checked 2026-11-24 on the endpoint (RTX PRO 6000 Blackwell MIG 24 GB slice): HF14 sheet 12 q0/q1/q2 IoU 0.9316/0.9475/0.9121
(eval 0.9323/0.9472). Current speeds are under "Cold starts" above. `python3 deploy/app.py --local data/runs/ck_best/fgavg78.pth` runs the model in-process instead (needs torch; GPU
machine; 20-80 s per box on CPU).
