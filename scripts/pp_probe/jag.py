"""Jaggedness campaign harness (2026-12-02; the user: remove the unreal jaggedness until close to none, mIoU at least as before).
Runs product pipeline variants (pipeline() below: optional mask clean-up, tracing method, polygon post-steps) on a split with
one process per sheet, and scores each question:
  iou, accepted / patches   as human.py (visible-error proxy)
  fc     fake corners: outline vertices turning > FC_TURN deg, within FC_NEAR screen px of the label's edge (so not part of a
         wrong region) but further than FC_R screen px from any label corner -- corners the drawing does not have: spikes, steps,
         wiggles, corners cut diagonally. Label corners = the label mask's contour simplified at 1.5 px.
  spikes outline vertices sharper than 30 deg (label-free), bumps (ragged.py), verts
Usage: python3 scripts/pp_probe/jag.py SPLIT VARIANT [VARIANT ...]   (variants: VARIANTS below)"""
import json, sys, os
from multiprocessing import Pool
from pathlib import Path
sys.path[:0] = ["scripts/pp_probe", "scripts", "."]
import numpy as np, cv2
import common, product, human, ragged
from polygonize import rasterize, mask_to_polygons, offset_polys, LOW_VERTEX, PRODUCT_V2, clean_ring, snap_ring

common.WITH_BOX[0] = True
MAPS = common.MAPS = Path("data/floz-diag/fgavg78")
FC_TURN, FC_NEAR, FC_R = 20.0, 10.0, 4.0


# ---------------------------------------------------------------- pipeline
def pipeline(mp, img, box, cfg):
    h, w = img.shape[:2]; px = max(h, w) / human.SCREEN
    if cfg.get("product"):
        return product.product_polygons(mp, img, box, v4cfg=cfg.get("v4cfg"))
    P = product.blend(mp, (h, w))
    m = product.product_mask(P, img, box)
    total = max(1, int(m.sum()))
    eps = product.product_eps((h, w))
    tr = cfg.get("trace", "dp")
    trace = TRACE[tr] if isinstance(tr, str) else (lambda m, eps, px, img, P, tr=tr: TRACE[tr[0]](m, eps, px, img, P, **tr[1]))
    if cfg == {}:
        return product.product_polygons(mp, img, box, v4=False)
    base = product.drop_islands(product.simplify_small_rings(
        offset_polys(mask_to_polygons(m, LOW_VERTEX["min_frac"], eps), PRODUCT_V2["offset"]), total), P, total)
    if not cfg.get("clean") and cfg.get("trace", "dp") in ("dp",) and not cfg.get("post"):
        return base
    if cfg.get("clean"):
        kept = cv2.dilate(rasterize(base, (h, w)).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        ko, kc, pm = cfg["clean"][:3]
        g = ragged.guarded(ko, pmax=pm, kc=kc, needle=cfg["clean"][3] if len(cfg["clean"]) > 3 else None)
        m = g(m & kept, px, P)
        polys = offset_polys(trace(m, cfg.get("eps", eps), px, img, P), cfg.get("offset", PRODUCT_V2["offset"]))
        polys = product.simplify_small_rings(polys, total)
    else:
        polys = base if cfg.get("trace", "dp") in ("dp",) else product.drop_islands(product.simplify_small_rings(
            offset_polys(trace(m, eps, px, img, P), PRODUCT_V2["offset"]), total), P, total)
    for step in cfg.get("post", []):
        polys = POST[step[0]](polys, px, img, P, *step[1:])
    return polys


def trace_dp(m, eps, px, img, P):
    return mask_to_polygons(m, LOW_VERTEX["min_frac"], eps)


def trace_fit(m, eps, px, img, P, **kw):
    import linefit
    return linefit.trace(m, eps, px, LOW_VERTEX["min_frac"], **kw)


TRACE = {"dp": trace_dp, "fit": trace_fit}
def post_reg(polys, px, img, P, cfg):
    import regularize
    return regularize.regularize(polys, px, cfg)


POST = {"ortho": lambda polys, px, img, P, s: ragged.ortho(polys, px, s), "reg": post_reg}

VARIANTS = {
    "base": {},
    "o4c8": {"clean": (4, 8, 0.75)},
    "o4c8x4": {"clean": (4, 8, 0.75), "post": [("ortho", 4)]},
    "fit": {"trace": "fit"},
    "o4c8fit": {"clean": (4, 8, 0.75), "trace": "fit"},
    "fit2": {"clean": (4, 8, 0.75), "trace": "fit"},
    "r_det": {"clean": (4, 8, 0.75), "trace": "fit", "post": [("reg", dict(detour=(30, 10)))]},
    "r_lev": {"clean": (4, 8, 0.75), "trace": "fit", "post": [("reg", dict(levels=(3, 40)))]},
    "r_wob": {"clean": (4, 8, 0.75), "trace": "fit", "post": [("reg", dict(wobble=1.5))]},
    "r_all": {"clean": (4, 8, 0.75), "trace": "fit", "post": [("reg", dict(detour=(30, 10), levels=(3, 40, 5), wobble=1.5))]},
    **{f"r_st{d}": {"clean": (4, 8, 0.75), "trace": "fit", "post": [("reg", dict(detour=(30, 10), levels=(3, 40, 5), straight=d, wobble=1.5))]}
       for d in (4, 6, 8, 12)},
    **{f"r_sa{d}_{a}": {"clean": (4, 8, 0.75), "trace": "fit", "post": [("reg", dict(detour=(30, 10), levels=(3, 40, 5), straight=(d, a), wobble=1.5))]}
       for d in (8, 12) for a in (1, 1.5, 2)},
    "r_best": {"clean": (4, 8, 0.75), "trace": "fit", "post": [("reg", dict(detour=(30, 10), levels=(3, 40, 5), straight=(12, 2), wobble=1.5, minhole=4))]},
    **{f"r_sl{w}": {"clean": (4, 8, 0.75), "trace": "fit", "post": [("reg", dict(sliver=w, detour=(30, 10), levels=(3, 40, 5), straight=(12, 2), wobble=1.5, minhole=4))]}
       for w in (3, 5, 8)},
    **{f"r_nd{k}_{L}": {"clean": (4, 8, 0.75, (k, L)), "trace": "fit", "post": [("reg", dict(sliver=8, detour=(30, 10), levels=(3, 40, 5), straight=(12, 2), wobble=1.5, minhole=4))]}
       for k in (2, 3) for L in (10, 20)},
    **{f"r_eps{e}": {"clean": (4, 8, 0.75), "trace": "fit", "eps": e, "post": [("reg", dict(sliver=8, detour=(30, 10), levels=(3, 40, 5), straight=(12, 2), wobble=1.5, minhole=4))]}
       for e in (2, 3, 4)},
    **{f"r_ad{d}_{e}": {"clean": (4, 8, 0.75), "trace": ("fit", dict(needle_deg=d, eps_small=e)), "post": [("reg", dict(sliver=8, detour=(30, 10), levels=(3, 40, 5), straight=(12, 2), wobble=1.5, minhole=4))]}
       for d in (10, 20) for e in (2, 3)},
    "v4": {"product": True},
    **{f"v4g{a}_{r}": {"product": True, "v4cfg": {**product.V4, "reg": {**product.V4["reg"], "guard": (a, r)}}}
       for a, r in ((0.3, 0.7), (0.5, 0.5), (0.7, 0.3))},
    **{f"v4ink{a}_{t}": {"product": True, "v4cfg": {**product.V4, "reg": {**product.V4["reg"], "guard": (a, None, t)}}}
       for a, t in ((0.6, 80), (0.7, 80), (0.8, 80), (0.7, 128))},
    "v4nost": {"product": True, "v4cfg": {**product.V4, "reg": {k: v for k, v in product.V4["reg"].items() if k != "straight"}}},
    "fit2_nocut": {"clean": (4, 8, 0.75), "trace": ("fit", dict(cut_screen=0, slant_screen=0))},
    "fit2_nosp": {"clean": (4, 8, 0.75), "trace": ("fit", dict(spike_screen=0))},
    **{f"o4c8fit_off{o}": {"clean": (4, 8, 0.75), "trace": "fit", "offset": o} for o in (0, 0.5, 1.5)},
    **{f"o4c8_off{o}": {"clean": (4, 8, 0.75), "offset": o} for o in (0.5, 1.5)},
}


# ---------------------------------------------------------------- jag types (label-free)
CUT, SLANT_LEN, JOG = 12.0, 40.0, 4.0     # screen px


def _ax(a, b):
    return ragged._axis(a, b)


def jag_types(r, px):
    """Per ring vertex/edge flags: cut (short diagonal joining a horizontal and a vertical edge: a corner cut off), slant
    (non-axis edge < SLANT_LEN screen px between two axis edges of the same kind: a step drawn leaning), jog (axis edge
    < JOG screen px between two parallel axis edges going the same way: a small sideways step), spike (vertex < 30 deg).
    Returns a list of (kind, x, y)."""
    r = np.asarray(r, float); n = len(r); out = []
    if n < 3:
        return out
    ang = ragged.turn_angles(r)
    for i in range(n):
        if ang[i] < ragged.SPIKE:
            out.append(("spike", *r[i], [r[i]]))
    if n < 4:
        return out
    for i in range(n):
        a, b = r[i], r[(i + 1) % n]; pa, nb = r[i - 1], r[(i + 2) % n]
        e, ep, en = _ax(a, b), _ax(pa, a), _ax(b, nb); L = np.hypot(*(b - a))
        if e is None and ep and en:
            if ep != en and L <= CUT * px:
                out.append(("cut", *(a + b) / 2, [a, b]))
            elif ep == en and L <= SLANT_LEN * px:
                out.append(("slant", *(a + b) / 2, [a, b]))
        elif e and ep and en and ep == en and ep != e and L <= JOG * px:
            d1 = (a - pa) / max(1e-9, np.hypot(*(a - pa))); d2 = (nb - b) / max(1e-9, np.hypot(*(nb - b)))
            if (d1 * d2).sum() > 0.9:
                out.append(("jog", *(a + b) / 2, [a, b]))
    return out


def real(pts, corners, px):
    """The label has corners at all of pts: the feature is in the drawing. Within FC_R screen px for a spike's vertex, 2 for
    an edge's two ends (a step leaning 3-4 px between the label's two step corners is still a lean)."""
    rr = (FC_R if len(pts) == 1 else 2.0) * px
    return len(corners) > 0 and all(np.min(np.hypot(corners[:, 0] - x, corners[:, 1] - y)) <= rr for x, y in pts)


def count_types(polys, px, corners=None):
    c = {"cut": 0, "slant": 0, "jog": 0, "spike": 0}
    for p in polys:
        for r in [p["outer"]] + p["holes"]:
            for k, x, y, pts in jag_types(r, px):
                if corners is None or not real(pts, corners, px):
                    c[k] += 1
    return c


# ---------------------------------------------------------------- metrics
def label_corners(tgt):
    cs, _ = cv2.findContours(tgt.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    pts = [cv2.approxPolyDP(c, 1.5, True)[:, 0, :] for c in cs]
    return np.concatenate(pts).astype(float) if pts else np.zeros((0, 2))


def fake_corners(polys, tgt, ign, hw, dist, corners, log=None):
    h, w = hw; px = max(h, w) / human.SCREEN; n = 0
    for p in polys:
        for r in [p["outer"]] + p["holes"]:
            r = np.asarray(r, float)
            if len(r) < 3:
                continue
            turn = 180 - ragged.turn_angles(r)
            for (x, y), t in zip(r, turn):
                if t <= FC_TURN:
                    continue
                xi, yi = int(np.clip(round(x), 0, w - 1)), int(np.clip(round(y), 0, h - 1))
                if dist[yi, xi] > FC_NEAR * px or (ign is not None and ign[yi, xi]):
                    continue
                if len(corners) and np.min(np.hypot(corners[:, 0] - x, corners[:, 1] - y)) <= FC_R * px:
                    continue
                n += 1
                if log is not None:
                    log.append((int(x), int(y)))
    return n


def score(polys, tgt, ign, hw, dist, corners):
    r = human.judge(polys, tgt, ign, hw)
    nb, _ = ragged.bumps(polys, tgt, ign, hw)
    r.update(**count_types(polys, max(hw) / human.SCREEN, corners))
    r.update(fc=fake_corners(polys, tgt, ign, hw, dist, corners), bumps=nb, spikes=ragged.spikes(polys),
             verts=product.nverts(polys), accepted=not r["miss"] and not r["extra"] and r["jogs"] <= human.JOGS)
    return r


def run_job(args):
    split, job, names = args
    idx, img, _, qs = common.load(job); out = {v: [] for v in names}
    for ref, cat, tgt, p4, box in qs:
        mp = {z: (p4 if z == 4096 else np.load(MAPS / f"{common.map_split(split)}_{z}" / "probs" / f"{idx:03d}_{ref:03d}.npz")["prob"])
              for z in product.SCALES}
        ign = common.IGNORE.get((idx, ref))
        edge = np.zeros(tgt.shape, np.uint8)
        cs, _ = cv2.findContours(tgt.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(edge, cs, -1, 1, 1)
        dist = cv2.distanceTransform((1 - edge).astype(np.uint8), cv2.DIST_L2, 5)
        corners = label_corners(tgt)
        for v in names:
            r = score(pipeline(mp, img, box, VARIANTS[v]), tgt, ign, img.shape[:2], dist, corners)
            r.update(sheet=idx, q=ref); out[v].append(r)
    return out


def summarize(split, res, names):
    b = res[names[0]]
    for v in names:
        rows = res[v]; A = lambda k: np.mean([r[k] for r in rows])
        up = sum(r["iou"] > q["iou"] + 0.002 for r, q in zip(rows, b)); dn = sum(r["iou"] < q["iou"] - 0.002 for r, q in zip(rows, b))
        print(f"{split:9s} {v:12s} mIoU {A('iou'):.4f}  acc {100 * A('accepted'):3.0f}%  patches {sum(bool(r['miss'] or r['extra']) for r in rows):3d}"
              f"  jag {sum(r['cut'] + r['slant'] + r['jog'] + r['spike'] for r in rows):4d} [cut {sum(r['cut'] for r in rows)} slant {sum(r['slant'] for r in rows)} jog {sum(r['jog'] for r in rows)} spike {sum(r['spike'] for r in rows)}]"
              f"  fc {sum(r['fc'] for r in rows):4d}"
              f"  bumps {sum(r['bumps'] for r in rows):4d}  verts {sum(r['verts'] for r in rows):5d}  up/down {up}/{dn}", flush=True)


def main():
    split, names = sys.argv[1], sys.argv[2:]
    jobs = common.jobs(split)
    with Pool(int(os.environ.get("NPROC", 4))) as pool:
        parts = pool.map(run_job, [(split, j, names) for j in jobs], chunksize=1)
    res = {v: [r for part in parts for r in part[v]] for v in names}
    json.dump(res, open(f"scripts/pp_probe/rows_jag_{split}.json", "w"))
    summarize(split, res, names)


if __name__ == "__main__":
    main()


def tiles(split, v, out, n=24, seed=0, kind="fc"):
    """A sheet of random crops around the fake corners left by variant v (red dot; label orange, output green)."""
    rng = np.random.default_rng(seed); T = []
    for job in common.jobs(split):
        idx, img, _, qs = common.load(job); h, w = img.shape[:2]; px = max(h, w) / human.SCREEN
        for ref, cat, tgt, p4, box in qs:
            mp = {z: (p4 if z == 4096 else np.load(MAPS / f"{common.map_split(split)}_{z}" / "probs" / f"{idx:03d}_{ref:03d}.npz")["prob"])
                  for z in product.SCALES}
            polys = pipeline(mp, img, box, VARIANTS[v])
            edge = np.zeros(tgt.shape, np.uint8)
            cs, _ = cv2.findContours(tgt.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE); cv2.drawContours(edge, cs, -1, 1, 1)
            dist = cv2.distanceTransform((1 - edge).astype(np.uint8), cv2.DIST_L2, 5)
            log = []
            if kind == "bump":
                ragged.LOG = []; ragged.bumps(polys, tgt, common.IGNORE.get((idx, ref)), (h, w)); log = [(x, y) for x, y, _, _ in ragged.LOG]
                ragged.LOG = None
            elif kind == "any":
                cn = label_corners(tgt)
                log = [(int(x), int(y)) for p in polys for r in [p["outer"]] + p["holes"] for k, x, y, pts in jag_types(r, px)
                       if not real(pts, cn, px)]
            elif kind == "fc":
                fake_corners(polys, tgt, common.IGNORE.get((idx, ref)), (h, w), dist, label_corners(tgt), log)
            else:
                cn = label_corners(tgt)
                log = [(int(x), int(y)) for p in polys for r in [p["outer"]] + p["holes"] for k, x, y, pts in jag_types(r, px)
                       if k == kind and not real(pts, cn, px)]
            for x, y in log:
                R = int(25 * px); x0, y0, x1, y1 = max(0, x - R), max(0, y - R), min(w, x + R), min(h, y + R)
                s = 240 / max(1, max(x1 - x0, y1 - y0))
                t = cv2.resize(img[y0:y1, x0:x1], None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                for c in cs: cv2.polylines(t, [((c[:, 0, :] - [x0, y0]) * s).astype(np.int32)], True, (0, 120, 255), 1)
                for p in polys:
                    for r in [p["outer"]] + p["holes"]:
                        r = (np.asarray(r, float) - [x0, y0]) * s; cv2.polylines(t, [r.astype(np.int32)], True, (0, 150, 0), 2)
                cv2.circle(t, (int((x - x0) * s), int((y - y0) * s)), 6, (0, 0, 255), 2)
                t = cv2.copyMakeBorder(t, 0, 240 - t.shape[0], 0, 240 - t.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
                cv2.putText(t, f"{idx} q{ref}", (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 0, 200), 1); T.append(t)
    pick = rng.permutation(len(T))[:n]
    rows = [np.hstack([T[i] for i in pick[j:j + 4]] + [np.full((240, 240, 3), 255, np.uint8)] * (4 - len(pick[j:j + 4])))
            for j in range(0, len(pick), 4)]
    cv2.imwrite(out, np.vstack(rows)); print(len(T), "fake corners ->", out)
