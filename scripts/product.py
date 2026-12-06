#!/usr/bin/env python3
"""The product output, end to end (2026-11-11, PRODUCT_V3): probability maps at three scales -> polygons for the frontend.

    blend         equal mean of the maps at SCALES (long side 5120 / 4096 / 3072), each linearly upsampled to native size
    product_mask  threshold 0.35, holes <= 4096 px at 4096 scale filled, confidence gaps filled (polygonize.fill_gaps), the
                  chromaticity colour cut against the reference box, snapped to the drawing's cells (polygonize.snap_to_cells)
    polygons      traced, pieces < 0.5% dropped, Douglas-Peucker 6 native px + axis snap, every polygon grown 1 native px
                  outward (the real-sheet labels put the edge on the outer side of the stroke); rings under 5% of the mask
                  re-simplified at 0.1 x sqrt(their area) (simplify_small_rings, 2026-11-12); pieces under 5% of the mask whose
                  mean blended probability is < 0.6 dropped (drop_islands, 2026-11-14)
    v4 (2026-12-02)  the jaggedness clean-up after that (see V4 below): guarded open-close of the mask, corner-aware tracing
                  (linefit.py), polygon regularization (regularize.py)
Numbers (gem2s-x, synth_progress 2026-11-11): valfix4 0.9511 / 1.06x the labeller's vertices, hf14fix4 0.9473 / 1.24x. Tuned on
the real eval sheets; the scales and cell snap hold on gemdev, the 1 px offset is the opposite of Gemini's label convention.

Library: product_polygons(maps, img, box) with maps = {scale: prob_u8}. CLI: score saved maps (the evaluator's --save-probs
layout, MAPS/{split}_{scale}/probs/IIII_QQQ.npz) on a pp_probe split; `evaluate_refunet_selection.py --product` runs the model
at the three scales and then this.
    python3 scripts/product.py valfix4 data/floz-diag/gem2s_x [--out rows.json]"""
import argparse, json, os, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from polygonize import (T, LOW_VERTEX, PRODUCT_V2, _fill_holes, fill_gaps, snap_to_cells, mask_to_polygons, offset_polys,
                        rasterize, snap_ring, clean_ring)

SCALES = (5120, 4096, 3072)
REF_SCALE = 4096           # the hole-fill size is set at this inference scale, as in every probe
EPS_FLOOR = 4.0            # scaled eps never below 4 native px: without it a 1000-2000 px sheet simplifies at 1.5-3 px and its
                           # outlines stay jagged (valfix4 1.31x, hf14fix4 1.38x vertices / label)


def usable_cpus():
    """CPUs this process may actually use: the affinity mask, capped by a cgroup CPU quota. A container (e.g. a Runpod GPU
    slice) can see every host CPU in its affinity mask while its quota allows only a few; threads sized to the mask then
    get the container throttled. WORKER_CPUS overrides both (a Runpod MIG worker sees 128-256 host CPUs and has no quota;
    16 threads measured best there)."""
    if os.environ.get("WORKER_CPUS", "").strip().isdigit():
        return max(1, int(os.environ["WORKER_CPUS"]))
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 1
    for path in ("/sys/fs/cgroup/cpu.max", "/sys/fs/cgroup/cpu/cpu.cfs_quota_us"):
        try:
            parts = open(path).read().split()
            if path.endswith("cpu.max"):
                quota, period = parts[0], parts[1]
            else:
                quota, period = parts[0], open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read().split()[0]
            if quota not in ("max", "-1") and int(period) > 0:
                n = min(n, max(1, int(int(quota) // int(period))))
            break
        except (OSError, ValueError, IndexError):
            continue
    return max(1, n)


THREADS = min(8, usable_cpus())


def _median_blur(img, k, threads=THREADS):
    """cv2.medianBlur in horizontal strips on `threads` threads, each strip read with k // 2 rows of real context: identical
    to the one-call result (BORDER_REPLICATE only applies at the true image edges), ~threads x faster."""
    h = img.shape[0]
    if threads <= 1 or h < 64 * threads:
        return cv2.medianBlur(img, k)
    r, out = k // 2, np.empty_like(img)
    cuts = np.linspace(0, h, threads + 1).astype(int)

    def strip(i):
        a, b = cuts[i], cuts[i + 1]
        lo, hi = max(0, a - r), min(h, b + r)
        out[a:b] = cv2.medianBlur(img[lo:hi], k)[a - lo:a - lo + (b - a)]
    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(strip, range(threads)))
    return out


def _lab(px):
    """Lab (L in 0-100, a / b centred) of an (N, 3) uint8 BGR array, as colour_cut_ref computes it per pixel."""
    return cv2.cvtColor(px.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32) * [100 / 255, 1, 1] - [0, 128, 128]


def _p90_mask(g):
    """g >= np.percentile(g, 90) for a uint8 image, from the histogram (no sort). The comparison is with integers, so it only
    depends on the two order statistics np.percentile interpolates between."""
    c = np.cumsum(np.bincount(g.ravel(), minlength=256))
    idx = 0.9 * (g.size - 1)
    lo, hi = int(np.floor(idx)), int(np.ceil(idx))
    v0, v1 = int(np.searchsorted(c, lo, side="right")), int(np.searchsorted(c, hi, side="right"))
    if v0 == v1 or lo == hi:
        return g >= v0
    return g > v0          # the percentile lies strictly between v0 and v1 = the next present value


def _paper_lab(blur, pm):
    """np.median(Lab(blur[pm]), 0) exactly, from 256-bin histograms of the uint8 Lab channels: the paper mask is usually ~90%
    of the sheet, and sorting millions of floats was most of the cut's time. Lab here is affine in the uint8 value
    (L * 100 / 255, a - 128, b - 128, in float64 as colour_cut_ref), so the median is the same transform of the middle
    order statistic(s), averaged as np.median averages an even count."""
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB)
    n = int(pm.sum())
    out = np.empty(3)
    for c, (mul, off) in enumerate(((100 / 255, 0.0), (1.0, 128.0), (1.0, 128.0))):
        ch = lab[..., c]
        hist = np.bincount(ch.ravel(), minlength=256) - np.bincount(ch[~pm], minlength=256)
        cum = np.cumsum(hist)
        v = lambda r: np.float64(np.float32(np.searchsorted(cum, r, side="right"))) * mul - off
        out[c] = v(n // 2) if n % 2 else (v(n // 2 - 1) + v(n // 2)) / 2
    return out


_SHEET = {}      # per-sheet cache of the image-only half of the colour cut


def _sheet_colour(img):
    from polygonize import sheet_key
    key = sheet_key(img)
    if key not in _SHEET:
        if len(_SHEET) > 4:
            _SHEET.clear()
        k = max(5, int(max(img.shape[:2]) / 160) | 1)
        blur = _median_blur(img, k)
        _SHEET[key] = (blur, _paper_lab(blur, _p90_mask(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))))
    return _SHEET[key]


def colour_cut(img, m, box, t=6.0):
    """Chromaticity colour cut (synth_progress 2026-10-21; pp_probe/stack.py `cc`): on a colour sheet (reference fill > 12 Lab
    from the paper), selected pieces whose shadow-invariant chromaticity is > t from the reference's are removed.
    Same output as colour_cut_ref (checked on every valfix4 / hf14fix4 / Gemini30 question, 2026-11-14), ~6x faster: the
    median blur runs in strips on THREADS threads and Lab / chromaticity are computed only where they are read."""
    blur, paper = _sheet_colour(img)
    x, y, bw, bh = box
    bpx = blur[y:y + bh, x:x + bw].reshape(-1, 3)
    if np.linalg.norm(np.median(_lab(bpx), 0) - paper) <= 12:
        return m
    fb = bpx.astype(np.float32) + 1
    ref = np.median(fb / fb.sum(-1, keepdims=True) * 100, 0)
    f = blur[m].astype(np.float32) + 1
    d = np.linalg.norm(f / f.sum(-1, keepdims=True) * 100 - ref, axis=-1)
    far = np.zeros(m.shape, np.uint8)
    far[m] = d > t
    n, cc, st, _ = cv2.connectedComponentsWithStats(far, connectivity=8)
    big = np.zeros(n, bool); big[1:] = st[1:, 4] > 0.0002 * m.size
    cut = big[cc]
    keep = m & ~cv2.dilate(cut.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    return cv2.morphologyEx((m & ~cut).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool) | keep


def colour_cut_ref(img, m, box, t=6.0):
    """Chromaticity colour cut (synth_progress 2026-10-21; pp_probe/stack.py `cc`): on a colour sheet (reference fill > 12 Lab
    from the paper), selected pieces whose shadow-invariant chromaticity is > t from the reference's are removed."""
    k = max(5, int(max(img.shape[:2]) / 160) | 1)
    blur = cv2.medianBlur(img, k)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32) * [100 / 255, 1, 1] - [0, 128, 128]
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    paper = np.median(lab[g >= np.percentile(g, 90)], 0)
    x, y, bw, bh = box
    if np.linalg.norm(np.median(lab[y:y + bh, x:x + bw].reshape(-1, 3), 0) - paper) <= 12:
        return m
    f = blur.astype(np.float32) + 1
    ch = f / f.sum(-1, keepdims=True) * 100
    d = np.linalg.norm(ch - np.median(ch[y:y + bh, x:x + bw].reshape(-1, 3), 0), axis=-1)
    far = (m & (d > t)).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(far, connectivity=8)
    big = np.zeros(n, bool); big[1:] = st[1:, 4] > 0.0002 * m.size
    cut = big[cc]
    keep = m & ~cv2.dilate(cut.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    return cv2.morphologyEx((m & ~cut).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool) | keep


def blend(maps, hw):
    """Equal mean of the probability maps ({scale: uint8 map}), each linearly upsampled to native (h, w)."""
    h, w = hw
    return sum(cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255 for p in maps.values()) / len(maps)


SNAP_GUARD = 0.95
FILL_PMIN = 0.1           # fill_gaps fills a dropout only if the mean P over it is >= this (2026-11-14; 0.05 before), see product_mask


def product_mask(P, img, box, guard=SNAP_GUARD):
    """guard (2026-11-14, pp_probe/snapguard.py): the cell snap may not delete pixels whose blended probability is >= guard
    (when they are > 0.1% of the mask). A drawn cell that leaks through a gap into a large unlabelled area has low coverage
    and was dropped whole, confident pattern and all (HF14 11 q0: a hatched triangle with P ~ 1 left as hatch-line spikes).
    Chosen on valfix4 (neutral); hf14fix4 +0.0006 / +0.0004 (fg / gem2s-x), Gemini30 +0.0012 (15 up / 6 down).
    FILL_PMIN 0.1 (2026-11-14, judged on VISIBLE errors -- pp_probe/human_ab.py -- per the user's goal): fill_gaps painted
    low-confidence drawn objects over (HF14 27 q2's door, mean P 0.05). valfix4 mIoU -0.0011 but no visible error worse (1 better);
    hf14fix4 +0.0003, 4 better / 2 worse; Gemini30 +0.0038, visible error area 8.5% -> 8.0% of the label."""
    h, w = P.shape
    s = REF_SCALE / max(h, w)
    pre = colour_cut(img, fill_gaps(_fill_holes(P > T, 4096 / s / s), P, pmin=FILL_PMIN), box)
    snap = snap_to_cells(pre, img, s)
    if guard:
        g = pre & ~snap & (P >= guard)
        if g.sum() > 0.001 * max(1, snap.sum()):
            snap = snap | g
    return snap


def product_eps(hw, scaled=False):
    """Douglas-Peucker tolerance in native px: 6 (v3). scaled (tried 2026-11-11, not the default): PRODUCT_V2's 6 px is at the 4096 inference
    scale, so a 6000 px sheet simplifies at ~9 native px; never below EPS_FLOOR. Worse than 6 px everywhere (valfix4 1.18x,
    hf14fix4 1.37x, Gemini30 1.61x vertices / label vs 1.06x / 1.24x / 1.50x at the same IoU)."""
    return max(EPS_FLOOR, PRODUCT_V2["eps"] * max(hw) / REF_SCALE) if scaled else PRODUCT_V2["eps"]


SMALL_RING = dict(k=0.1, max_frac=0.05)


def simplify_small_rings(polys, total, k=SMALL_RING["k"], max_frac=SMALL_RING["max_frac"]):
    """A ring (outer or hole) under max_frac of the question's mask area is re-simplified at eps = k x sqrt(its area) (then
    axis snap): the holes cast shadows / furniture cut and small false islands are traced with tens of vertices for little
    area (2026-11-12, pp_probe/smallrings.py: total vertices / label hf14fix4 1.77x -> 1.62x, valfix4 1.15x -> 1.02x, Gemini30
    1.76x -> 1.64x for IoU -0.0002 / -0.0005 / +0.0003)."""
    out = []
    for p in polys:
        rings = []
        for r in [p["outer"]] + p["holes"]:
            a = abs(cv2.contourArea(np.asarray(r, np.float32)))
            if a < max_frac * total and len(r) > 4:
                q = cv2.approxPolyDP(np.asarray(r, np.int32).reshape(-1, 1, 2), max(PRODUCT_V2["eps"], k * np.sqrt(a)), True)[:, 0, :]
                q = np.round(clean_ring(snap_ring(q, 6.0))).astype(int)
                r = q.tolist() if len(q) >= 3 else r
            rings.append(r)
        out.append({"outer": rings[0], "holes": rings[1:]})
    return out


ISLANDS = dict(max_frac=0.05, p=0.6)


def drop_islands(polys, P, total, max_frac=ISLANDS["max_frac"], pmin=ISLANDS["p"]):
    """Drop a piece (outer ring with its holes) under max_frac of the question's mask area whose mean blended probability is
    under pmin; never the last piece. The extra HF14 vertices of the fgab model were mostly small low-confidence spill islands
    (2026-11-14, pp_probe/vertsweep.py, chosen on valfix4 + Gemini30, change vs v3 on fgab_fg / fgab_ctl: valfix4 +0.0001 /
    +0.0001 (1 up / 0 down), Gemini30 +0.0025 / +0.0025 (28 up / 7 down; 26 / 10), hf14fix4 +0.0009 / +0.0008; vertices / label
    median hf14fix4 1.46x -> 1.26x / 1.17x -> 1.12x, Gemini30 1.27x -> 1.19x / 1.32x -> 1.19x)."""
    keep = []
    for p in polys:
        if len(polys) > 1 and abs(cv2.contourArea(np.asarray(p["outer"], np.float32))) < max_frac * total:
            m = rasterize([p], P.shape)
            if m.any() and P[m].mean() < pmin:
                continue
        keep.append(p)
    return keep or polys


def clean_mask(m, P, px, k_open=4, k_close=8, pmax=0.75):
    """Guarded open-close at screen size (k in screen px at fit-to-screen 2000 px; px = native px per screen px). Removes the
    pieces of (mask - opening) whose mean P < pmax: the slivers a symbol / arc / text crossing an edge leaves, which traced into
    spikes; confident thin parts (an acute roof tip) stay. Adds the pieces of (closing - mask) that touch at most one piece:
    cracks get filled, separate pieces are never bridged."""
    sq = lambda k: np.ones((k, k), np.uint8)
    u = m.astype(np.uint8)
    rem = u & (1 - cv2.morphologyEx(u, cv2.MORPH_OPEN, sq(max(3, int(round(k_open * px)) | 1))))
    nl, lab, st, _ = cv2.connectedComponentsWithStats(rem)
    if nl > 1:
        mean = np.bincount(lab.ravel(), P.ravel(), nl) / np.maximum(1, st[:, 4])
        drop = mean < pmax; drop[0] = False
        u = u & ~drop[lab].astype(np.uint8)
    add = cv2.morphologyEx(u, cv2.MORPH_CLOSE, sq(max(3, int(round(k_close * px)) | 1))) & (1 - u)
    nl, lab, st, _ = cv2.connectedComponentsWithStats(add)
    if nl > 1:
        _, plab = cv2.connectedComponents(u)
        for i in range(1, nl):
            x, y, ww, hh = st[i, :4]
            sl = (slice(max(0, y - 1), y + hh + 1), slice(max(0, x - 1), x + ww + 1))
            near = cv2.dilate((lab[sl] == i).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            if len(set(np.unique(plab[sl][near])) - {0}) <= 1:
                u[sl][lab[sl] == i] = 1
    return u.astype(bool)


# PRODUCT_V4 (2026-12-02, the jaggedness campaign, scripts/pp_probe/jag.py; the user: no unreal jaggedness, mIoU as before).
# Islands are decided on the v3 polygons; the kept mask is cleaned (clean_mask), traced corner-aware (linefit.trace: lines
# fitted to the middle of each Douglas-Peucker run, vertices at their intersections, cut corners and leaning steps squared,
# needle rings re-traced at 3 px), grown 1 px, small rings simplified, then regularized (regularize.regularize: sliver tips,
# detours around symbols, near-level edges merged, near-straight runs straightened, sub-1.5-screen-px wobble, tiny holes).
# Fake jags (label-free cut / slant / jog / spike not in the label) val 325 -> 33, HF14 252 -> 27, Gemini30 1658 -> 384;
# mIoU 0.9503 -> 0.9511 / 0.9497 -> 0.9530 / 0.9131 -> 0.9136, accepted (human.py) 38 -> 39% / 40 -> 44% / 23 -> 23%.
V4 = dict(clean=dict(k_open=4, k_close=8, pmax=0.75), trace=dict(needle_deg=20, eps_small=3.0),
          reg=dict(sliver=8, detour=(30, 10), levels=(3, 40, 5), straight=(12, 2), wobble=1.5, minhole=4))
SCREEN = 2000


def product_polygons(maps, img, box, scaled_eps=False, small_rings=True, islands=True, v4=True, v4cfg=None):
    """maps: {scale: prob_u8 at that inference scale}; img: native BGR sheet; box: the reference (x, y, w, h), native px.
    v4=False: the v3 output (PRODUCT_V2 tracing, before the jaggedness clean-up)."""
    P = blend(maps, img.shape[:2])
    m = product_mask(P, img, box)
    total = max(1, int(m.sum()))
    eps = product_eps(img.shape[:2], scaled_eps)
    polys = offset_polys(mask_to_polygons(m, LOW_VERTEX["min_frac"], eps), PRODUCT_V2["offset"])
    polys = simplify_small_rings(polys, total) if small_rings else polys
    polys = drop_islands(polys, P, total) if islands else polys
    if not v4:
        return polys
    import linefit, regularize
    h, w = img.shape[:2]; px = max(h, w) / SCREEN
    kept = cv2.dilate(rasterize(polys, (h, w)).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    cfg = v4cfg or V4
    mc = clean_mask(m & kept, P, px, **cfg["clean"])
    polys = offset_polys(linefit.trace(mc, eps, px, LOW_VERTEX["min_frac"], **cfg["trace"]), PRODUCT_V2["offset"])
    polys = simplify_small_rings(polys, total) if small_rings else polys
    g = cfg["reg"].get("guard")
    E = None
    if g:                                            # evidence map for the straightening guard: 1 = not solid ink
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        E = (gray >= g[2]).astype(np.float32) if len(g) > 2 else P
    return regularize.regularize(polys, px, cfg["reg"], E)


def nverts(polys):
    return sum(len(p["outer"]) + sum(len(x) for x in p["holes"]) for p in polys)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("split")
    ap.add_argument("maps")
    ap.add_argument("--out", default="")
    ap.add_argument("--scaled-eps", action="store_true", help="eps scaled with the sheet's size (product_eps; not the default)")
    ap.add_argument("--v3", action="store_true", help="the v3 output (before the 2026-12-02 jaggedness clean-up)")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent / "pp_probe"))
    import common
    from vertcount import label_vertices
    common.WITH_BOX[0] = True
    common.MAPS = Path(a.maps)
    rows = []
    for job in common.jobs(a.split):
        idx, img, _, qs = common.load(job)
        for ref, cat, tgt, p4, box in qs:
            maps = {z: (p4 if z == 4096 else np.load(Path(a.maps) / f"{common.map_split(a.split)}_{z}" / "probs" /
                                                       f"{idx:03d}_{ref:03d}.npz")["prob"]) for z in SCALES}
            polys = product_polygons(maps, img, box, scaled_eps=a.scaled_eps, v4=not a.v3)
            m = rasterize(polys, img.shape[:2])
            rows.append({"sheet": idx, "q": ref, "iou": common.masked_iou(m, tgt, (idx, ref)), "vertices": nverts(polys),
                         "label_vertices": label_vertices(job[1], cat)})
    r = np.array([x["vertices"] / x["label_vertices"] for x in rows if x["label_vertices"] > 0])
    print(f"{a.split} {Path(a.maps).name}: {len(rows)} q, product mIoU {np.mean([x['iou'] for x in rows]):.4f}, "
          f"vertices / label median {np.median(r):.2f}x (p90 {np.percentile(r, 90):.1f}x)")
    if a.out:
        json.dump(rows, open(a.out, "w"))


if __name__ == "__main__":
    main()
