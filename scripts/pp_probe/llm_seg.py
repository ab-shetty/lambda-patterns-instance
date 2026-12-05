"""Can a frontier multimodal LLM do the product's job directly? (2026-12-04; the user: "have recent LLMs gotten good enough
to handle this instead of an ML solution?"). Per question: the full sheet with the reference box drawn on it (red) and its
coordinates, plus the labelling rules (the contractor's-takeoff rule from synth_progress.md); the model returns polygons in
0-1000 normalized coordinates, scored exactly like the product (common.masked_iou on the split's labels / ignore regions).
The Gemini key is a network secret injected by the session proxy (placeholder header value below).
Usage: python3 scripts/pp_probe/llm_seg.py SPLIT MODEL [--limit N] [--workers 4]   -> rows_llm_<split>_<model>.json"""
import argparse, base64, json, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path[:0] = ["scripts/pp_probe", "scripts", "."]
import numpy as np, cv2
import common
from polygonize import rasterize

PROMPT = """This is an architectural drawing (an elevation, floor plan, roof plan or similar). The RED rectangle marks a sample
of one surface pattern / material (e.g. a siding, brick, shingle, tile, stucco hatch, flooring or roofing pattern). Its
coordinates, normalized to 0-1000, are [ymin, xmin, ymax, xmax] = {box}. The red rectangle itself is not part of the drawing.

Task: outline EVERY region of the drawing covered by that same surface pattern / material -- the area under the red
rectangle and every other place in the drawing where the same pattern is installed, connected or not.

Rules (a contractor's quantity takeoff -- label where this material is actually installed):
- Leave OUT (as holes or notches): windows, doors, garage doors and their casings/trim/heads/sills, openings, trim bands,
  belts, fascias, rakes, beams, other materials and patterns, skylights, chimneys, vents, fixed cabinets / counters / tubs /
  built-ins in floor plans, and anything outside the drawing (title blocks, notes, legends, other views' blank paper).
- Keep IN (the material runs on behind them): text, dimension lines, leaders, grid lines, symbols, slope arrows, thin drawn
  lines, posts, railings, pickets, downspouts, gutters drawn over the surface, wall lights, shadows, and loose / freestanding
  furniture or rugs standing on a floor.
- Follow the drawn edges of the material closely and precisely; straight drawn edges should be straight polygon edges.

Return ONLY JSON: {{"regions": [{{"outer": [[y, x], ...], "holes": [[[y, x], ...], ...]}}, ...]}} with every point as
[y, x] normalized to 0-1000 over the whole image (y down, x right). Use as many vertices as the shapes need."""

MASK_PROMPT = """This is an architectural drawing. The RED rectangle marks a sample of one surface pattern / material; its
coordinates, normalized to 0-1000, are [ymin, xmin, ymax, xmax] = {box}. The red rectangle itself is not part of the drawing.

Give the segmentation masks for EVERY region covered by that same surface pattern / material (the one under the red rectangle
and every other place it is installed). One entry per separate region.

Rules (a contractor's quantity takeoff): leave out windows, doors, garage doors and their casings/trim, openings, trim bands,
fascias, other materials, skylights, chimneys, fixed cabinets / counters / tubs, and anything outside the drawing; keep in
(the material runs on behind them) text, dimension lines, leaders, symbols, thin lines, posts, railings, downspouts, shadows
and loose furniture or rugs.

Output a JSON list of segmentation masks where each entry contains the 2D bounding box in the key "box_2d", the segmentation
mask in key "mask", and the text label in the key "label"."""

SCHEMA = {"type": "OBJECT", "properties": {"regions": {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
    "outer": {"type": "ARRAY", "items": {"type": "ARRAY", "items": {"type": "INTEGER"}}},
    "holes": {"type": "ARRAY", "items": {"type": "ARRAY", "items": {"type": "ARRAY", "items": {"type": "INTEGER"}}}}},
    "required": ["outer"]}}}, "required": ["regions"]}

URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


STREAM_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent?alt=sse"


def call(model, jpg, prompt, idle=90, schema=None, tries=4):
    """Streaming call (server-sent events) with thought summaries on, so bytes keep flowing while the model thinks: a long
    silent request was being dropped by the session proxy, and a dropped tunnel only shows up as silence. `idle` is the
    longest silence tolerated (socket read timeout) before the attempt is abandoned and retried."""
    gc = {"responseMimeType": "application/json", "temperature": 1.0, "mediaResolution": "MEDIA_RESOLUTION_HIGH",
          "thinkingConfig": {"includeThoughts": True}}
    if schema:
        gc["responseSchema"] = schema
    body = json.dumps({"contents": [{"parts": [{"text": prompt},  # docs: text before the image for a single image
                                               {"inline_data": {"mime_type": "image/jpeg",
                                                                "data": base64.b64encode(jpg).decode()}}]}],
                       "generationConfig": gc}).encode()
    err = None
    for attempt in range(tries):
        req = urllib.request.Request(STREAM_URL.format(model=model), data=body, method="POST",
                                     headers={"Content-Type": "application/json", "x-goog-api-key": "proxy-injected"})
        t0 = time.time(); first = None; text = []; usage = {}
        try:
            with urllib.request.urlopen(req, timeout=idle) as r:
                for line in r:
                    line = line.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    first = first or time.time() - t0
                    d = json.loads(line[5:])
                    for c in d.get("candidates", []):
                        for p in c.get("content", {}).get("parts", []):
                            if not p.get("thought") and "text" in p:
                                text.append(p["text"])
                    usage = d.get("usageMetadata", usage)
            if not text:
                raise RuntimeError("empty response")
            usage = dict(usage); usage.update(latency=round(time.time() - t0, 2), first_byte=round(first or 0, 2),
                                              attempts=attempt + 1)
            return "".join(text), usage
        except Exception as e:
            err = f"{type(e).__name__}: {e} (after {time.time() - t0:.0f}s)"
            time.sleep(5)
    raise RuntimeError(f"gemini call failed after {tries} attempts: {err}")


IX = "https://generativelanguage.googleapis.com/v1beta/interactions"
IX_HEAD = {"Content-Type": "application/json", "x-goog-api-key": "proxy-injected", "Api-Revision": "2026-05-20"}
THINKING = ["high"]


def _jsonschema(sch):
    return {k: (v.lower() if k == "type" else _jsonschema(v)) for k, v in sch.items()} if isinstance(sch, dict) else sch


def call_bg(model, jpg, prompt, schema=None, poll=2.0, max_wait=1800, tries=3):
    """Interactions API in background mode (2026-12-04): the create call returns at once and the result is polled, so no
    connection stays open while the model thinks (the session proxy closes connections silent for ~100 s, and Carbon thinks
    longer than that before its first byte). latency = from create to the poll that sees it completed (poll granularity 2 s)."""
    body = {"model": model, "background": True, "store": True,
            "input": [{"type": "text", "text": prompt},
                      {"type": "image", "data": base64.b64encode(jpg).decode(), "mime_type": "image/jpeg"}],
            **({"generation_config": {"thinking_level": THINKING[0]}} if THINKING[0] != "default" else {})}
    if schema:
        body["response_format"] = {"type": "text", "mime_type": "application/json", "schema": _jsonschema(schema)}
    err = None
    for attempt in range(tries):
        try:
            t0 = time.time()
            r = urllib.request.urlopen(urllib.request.Request(IX, data=json.dumps(body).encode(), method="POST", headers=IX_HEAD),
                                       timeout=90)
            iid = json.loads(r.read())["id"]
            while time.time() - t0 < max_wait:
                time.sleep(poll)
                try:
                    g = json.loads(urllib.request.urlopen(urllib.request.Request(f"{IX}/{iid}", headers=IX_HEAD), timeout=60).read())
                except Exception:
                    continue                                   # a dropped poll is harmless: poll again
                if g.get("status") != "in_progress":
                    break
            lat = round(time.time() - t0, 1)
            if g.get("status") != "completed":
                raise RuntimeError(f"status {g.get('status')} errors {g.get('errors')}")
            text = "".join(c.get("text", "") for st in g.get("steps", []) if st.get("type") == "model_output"
                           for c in st.get("content", []) if c.get("type") == "text")
            u = g.get("usage", {})
            usage = {"promptTokenCount": u.get("total_input_tokens"),
                     "candidatesTokenCount": u.get("total_output_tokens"), "thoughtsTokenCount": u.get("total_thought_tokens"),
                     "totalTokenCount": u.get("total_tokens"), "latency": lat, "attempts": attempt + 1, "first_byte": None}
            try:                                               # free the stored interaction
                urllib.request.urlopen(urllib.request.Request(f"{IX}/{iid}", method="DELETE", headers=IX_HEAD), timeout=30)
            except Exception:
                pass
            return text, usage
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            time.sleep(5)
    raise RuntimeError(f"interaction failed after {tries} attempts: {err}")


def parse_masks(text, w, h):
    """Native segmentation output: [{box_2d: [y0, x0, y1, x1] (0-1000), mask: base64 PNG inside the box (0-255), label}]."""
    t = re.sub(r"^```(json)?|```$", "", text.strip(), flags=re.M).strip()
    d = json.loads(t)
    d = d.get("masks", d.get("regions", [])) if isinstance(d, dict) else d
    m = np.zeros((h, w), bool)
    for g in d:
        y0, x0, y1, x1 = g["box_2d"]
        y0, y1 = int(y0 / 1000 * h), int(np.ceil(y1 / 1000 * h)); x0, x1 = int(x0 / 1000 * w), int(np.ceil(x1 / 1000 * w))
        if y1 <= y0 or x1 <= x0:
            continue
        s = g["mask"]
        if isinstance(s, str):
            s = s.split(",", 1)[1] if s.startswith("data:") else s
            pm = cv2.imdecode(np.frombuffer(base64.b64decode(s), np.uint8), cv2.IMREAD_GRAYSCALE)
            if pm is None:
                continue
            pm = cv2.resize(pm, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR) > 127
            m[y0:y1, x0:x1] |= pm
        else:                                               # a polygon of [x, y] 0-1000 (the schema in the docs' code)
            pts = np.array([[x / 1000 * w, y / 1000 * h] for x, y in s], np.int32)
            if len(pts) >= 3:
                pm = np.zeros((h, w), np.uint8); cv2.fillPoly(pm, [pts], 1); m |= pm.astype(bool)
    return m


def parse(text, w, h):
    t = text.strip()
    t = re.sub(r"^```(json)?|```$", "", t, flags=re.M).strip()
    d = json.loads(t)
    if isinstance(d, list) and d and isinstance(d[0], dict) and "regions" in d[0]:
        d = {"regions": [g for x in d for g in x["regions"]]}
    regs = d["regions"] if isinstance(d, dict) else d
    conv = lambda ring: [[float(x) / 1000 * w, float(y) / 1000 * h] for y, x in ring]
    out = []
    for g in regs:
        o = conv(g["outer"])
        if len(o) >= 3:
            out.append({"outer": o, "holes": [conv(hh) for hh in g.get("holes", []) if len(hh) >= 3]})
    return out


PLAIN_TIMEOUT = [300]


def call_plain(model, jpg, prompt, schema=None, timeout=None, tries=2):
    """One plain generateContent request (no streaming / background), thinking at THINKING[0]."""
    gc = {"responseMimeType": "application/json", "mediaResolution": "MEDIA_RESOLUTION_HIGH"}
    if THINKING[0] != "default":
        gc["thinkingConfig"] = {"thinkingLevel": THINKING[0]}
    if schema:
        gc["responseSchema"] = schema
    body = json.dumps({"contents": [{"parts": [{"text": prompt}, {"inline_data": {"mime_type": "image/jpeg",
                       "data": base64.b64encode(jpg).decode()}}]}], "generationConfig": gc}).encode()
    err = None
    for attempt in range(tries):
        t0 = time.time()
        try:
            req = urllib.request.Request(URL.format(model=model), data=body, method="POST",
                                         headers={"Content-Type": "application/json", "x-goog-api-key": "proxy-injected"})
            d = json.loads(urllib.request.urlopen(req, timeout=timeout or PLAIN_TIMEOUT[0]).read())
            text = "".join(p.get("text", "") for p in d["candidates"][0]["content"]["parts"] if not p.get("thought"))
            u = d.get("usageMetadata", {}); u.update(latency=round(time.time() - t0, 1), attempts=attempt + 1, first_byte=None)
            return text, u
        except Exception as e:
            err = f"{type(e).__name__}: {e} (after {time.time() - t0:.0f}s)"
    raise RuntimeError(err)


CALL = [None]


def one(args):
    split, model, idx, img, ref, tgt, box, mode = args
    h, w = img.shape[:2]
    x, y, bw, bh = box
    vis = img.copy()
    t = max(2, int(round(max(h, w) / 800)))
    cv2.rectangle(vis, (x, y), (x + bw, y + bh), (0, 0, 255), t)
    jpg = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
    nb = [round(y / h * 1000), round(x / w * 1000), round((y + bh) / h * 1000), round((x + bw) / w * 1000)]
    t0 = time.time()
    try:
        if mode == "mask":
            text, usage = CALL[0](model, jpg, MASK_PROMPT.format(box=nb))
            pred = parse_masks(text, w, h); polys = []
        else:
            text, usage = CALL[0](model, jpg, PROMPT.format(box=nb), schema=SCHEMA)
            polys = parse(text, w, h)
            pred = rasterize([{"outer": np.round(p["outer"]).astype(int).tolist(),
                               "holes": [np.round(hh).astype(int).tolist() for hh in p["holes"]]} for p in polys], (h, w))
        iou = common.masked_iou(pred, tgt, (idx, ref)); err = None
    except Exception as e:
        iou, polys, usage, err, text = 0.0, [], {}, f"{type(e).__name__}: {e}", locals().get("text", "")
    return dict(sheet=idx, q=ref, iou=float(iou), secs=round(time.time() - t0, 1), err=err, polys=polys,
                latency=usage.get("latency"), attempts=usage.get("attempts"), first_byte=usage.get("first_byte"),
                out_tokens=(usage.get("candidatesTokenCount") or 0) + (usage.get("thoughtsTokenCount") or 0),
                in_tokens=usage.get("promptTokenCount"),
                holes=sum(len(p["holes"]) for p in polys),
                verts=sum(len(p["outer"]) + sum(len(hh) for hh in p["holes"]) for p in polys),
                tokens=usage.get("totalTokenCount"), raw=None if err is None else str(text)[:2000])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("split"); ap.add_argument("model")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--mode", default="poly", choices=["poly", "mask"])
    ap.add_argument("--timeout", type=int, default=300, help="seconds per plain request")
    ap.add_argument("--api", default="plain", choices=["plain", "background", "stream"])
    ap.add_argument("--thinking", default="default", help="thinking_level for the background API (minimal/low/medium/high/xhigh;"
                    " 'default' sends none -- 'high' on Carbon was still running after 23 min on one question)")
    ap.add_argument("--every", type=int, default=1, help="take every Nth question (a spread-out pilot)")
    a = ap.parse_args()
    CALL[0] = {"plain": call_plain, "background": call_bg, "stream": call}[a.api]
    THINKING[0] = a.thinking
    PLAIN_TIMEOUT[0] = a.timeout
    common.WITH_BOX[0] = True
    common.MAPS = Path("data/floz-diag/fgavg78")    # common.load reads the 4096 map too (unused here)
    jobs = []
    for job in common.jobs(a.split):
        idx, img, _, qs = common.load(job)
        for ref, cat, tgt, p4, box in qs:
            jobs.append((a.split, a.model, idx, img, ref, tgt, [int(v) for v in box], a.mode))
    jobs = jobs[::a.every]
    if a.limit:
        jobs = jobs[:a.limit]
    from concurrent.futures import as_completed
    with ThreadPoolExecutor(a.workers) as ex:
        rows = []
        for fut in as_completed([ex.submit(one, j) for j in jobs]):   # print each question as soon as it finishes
            r = fut.result()
            rows.append(r)
            print(f"{r['sheet']:3d} q{r['q']}  IoU {r['iou']:.4f}  latency {r['latency']}s (attempts {r['attempts']})  verts {r['verts']}"
                  f" holes {r['holes']}  tokens in {r['in_tokens']} out {r['out_tokens']}"
                  + (f"  ERR {r['err']}" if r["err"] else ""), flush=True)
    tag = f"{a.model}_{a.mode}_{a.thinking}" + (f"_every{a.every}" if a.every > 1 else "") + (f"_lim{a.limit}" if a.limit else "")
    out = Path(f"scripts/pp_probe/rows_llm_{a.split}_{tag}.json")
    json.dump(rows, open(out, "w"))
    lat = [r["latency"] for r in rows if r["latency"]]
    print(f"{a.split} {tag}: {len(rows)} q  mIoU {np.mean([r['iou'] for r in rows]):.4f}  errors {sum(bool(r['err']) for r in rows)}"
          f"  latency median {np.median(lat) if lat else float('nan'):.1f}s p90 {np.percentile(lat, 90) if lat else float('nan'):.1f}s"
          f"  questions with holes {sum(r['holes'] > 0 for r in rows)}")


if __name__ == "__main__":
    main()
