"""Ragged edges (2026-12-02; the user, looking at the app: "big picture it's pretty good, but ... jagged edges"). Where a symbol,
dashed arc or text crosses a pattern's edge the outline follows it for a short stretch, 3-15 native px off the drawn line. human.py
misses these: its jogs need two edges under 4 screen px, and its patches are opened by a 3 px disc.
Per question, along the predicted outline (sampled every native px), d = distance to the label's edge:
  bumps    runs of outline with 2 < d <= D, MINRUN..MAXRUN screen px long, peaking at >= PEAK screen px: short excursions
           off a drawn edge that come back (a steady 2-4 px offset along a whole edge is the known edge error, not a bump; a
           region further than D off is one of human.py's patches)
  wob      total length of those runs / label perimeter
Variants clean the product mask before polygonizing (k in screen px at fit-to-screen 2000 px, so the same on-screen size on
every sheet). Prints mIoU, human.py's accepted %, bumps and vertices per variant.
Usage: python3 scripts/pp_probe/ragged.py SPLIT [VARIANT ...]

Gate set before the first run: bumps -25% on valfix4 and hf14fix4, mIoU >= -0.001, no more patches, no fewer accepted. The
first bump definition (any outline 2-8 screen px off the label) measured the known steady edge offset (31% of the perimeter),
not bumps; redefined as above, and spikes (outline vertices sharper than 30 deg, label-free) added after seeing the
artefact. Results (fgavg78 maps; mIoU / accepted / patches / bumps / spikes / vertices):
  valfix4   base  0.9503 38% 44 424 89 4419   g4kn 0.9505 39% 43 376 40 4268
  hf14fix4  base  0.9497 40% 30  83 78 2140   g4kn 0.9504 44% 28  54 19 1903
  gemini30  base  0.9131 23% 150 1420 900 18238  g4kn 0.9125 23% 151 1281 242 15746 (IoU up/down 35/59)
oc* (plain open-close) shaves acute roof tips and bridges onto islands; ds* (vertex de-spiking) breaks rings (-0.08 mIoU);
g*k (islands first, then clean) still lost whole facets that the cleaning cut loose (Gemini 17 q0); g4kn keeps those.
Not adopted yet: bumps -11% on val fails the gate; Gemini30 loses thin wedge tips. Renders: data/diag/despike_ab.png."""
import json, sys
from pathlib import Path
sys.path[:0] = ["scripts/pp_probe", "scripts", "."]
import numpy as np, cv2
import common, product, human
from polygonize import rasterize, clean_ring

D, MINRUN, MAXRUN, PEAK = 15, 3, 40, 2.5   # screen px: a bump rises >= PEAK off the label's edge and is back within MAXRUN
LOG = None
SPIKE = 30                                  # degrees: an outline vertex sharper than this is a spike
common.WITH_BOX[0] = True
common.MAPS = MAPS = Path("data/floz-diag/fgavg78")


def _sq(k):
    return np.ones((k, k), np.uint8)


def open_close(k):
    def f(m, px):
        n = max(3, int(round(k * px)) | 1)
        u = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, _sq(n))
        return cv2.morphologyEx(u, cv2.MORPH_CLOSE, _sq(n)).astype(bool)
    return f


def opening(k):
    def f(m, px):
        n = max(3, int(round(k * px)) | 1)
        return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, _sq(n)).astype(bool)
    return f


def turn_angles(r):
    """Interior angle (degrees, 0-180) at each vertex: near 0 = the outline turns straight back (a spike or a crack)."""
    a = np.roll(r, 1, 0) - r; b = np.roll(r, -1, 0) - r
    c = (a * b).sum(1) / np.maximum(1e-9, np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def spikes(polys, th=SPIKE):
    return int(sum((turn_angles(np.asarray(r, float)) < th).sum() for p in polys for r in [p["outer"]] + p["holes"] if len(r) >= 3))


def despike_ring(r, th):
    r = np.asarray(r, float)
    while len(r) > 3:
        ang = turn_angles(r)
        i = int(np.argmin(ang))
        if ang[i] >= th:
            break
        r = np.delete(r, i, 0)
    return r


def despike(th):
    """Polygon-level: repeatedly delete the sharpest vertex while its interior angle is under th degrees."""
    def f(polys):
        out = []
        ok = lambda x: len(x) >= 3 and abs(cv2.contourArea(x.astype(np.float32))) > 4
        for p in polys:
            o = despike_ring(p["outer"], th)
            if not ok(o):
                continue
            hs = [h for h in (despike_ring(h, th) for h in p["holes"]) if ok(h)]
            out.append({"outer": np.round(o).astype(int).tolist(), "holes": [np.round(h).astype(int).tolist() for h in hs]})
        return out or polys
    f.poly = True
    return f


def guarded(k, pmax=0.75, fill=True, kc=None, needle=None):
    """open-close, but only remove pieces of (mask - opening) with mean P < pmax (slivers along symbols, not the confident
    acute tips of a roof), and only add pieces of (closing - mask) that do not join two separate pieces (no bridging)."""
    def f(m, px, P):
        n = max(3, int(round(k * px)) | 1); K = _sq(n); u = m.astype(np.uint8)
        if needle:                                   # thin all along and long: a drawn line taken as region, whatever P
            kn = max(3, int(round(needle[0] * px)) | 1)
            thin = u & (1 - cv2.morphologyEx(u, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kn, kn))))
            nl, lab, st, _ = cv2.connectedComponentsWithStats(thin)
            if nl > 1:
                long_ = np.maximum(st[:, 2], st[:, 3]) >= needle[1] * px; long_[0] = False
                u = u & ~long_[lab].astype(np.uint8)
        rem = u & (1 - cv2.morphologyEx(u, cv2.MORPH_OPEN, K))
        nl, lab, st, _ = cv2.connectedComponentsWithStats(rem)
        if nl > 1:
            sums = np.bincount(lab.ravel(), P.ravel(), nl); mean = sums / np.maximum(1, st[:, 4])
            drop = mean < pmax; drop[0] = False
            u = u & ~drop[lab].astype(np.uint8)
        if fill:
            Kc = _sq(max(3, int(round((kc or k) * px)) | 1))
            add = cv2.morphologyEx(u, cv2.MORPH_CLOSE, Kc) & (1 - u)
            nl, lab, st, _ = cv2.connectedComponentsWithStats(add)
            if nl > 1:
                npieces, plab = cv2.connectedComponents(u)
                for i in range(1, nl):
                    x, y, ww, hh = st[i, :4]
                    sl = (slice(max(0, y - 1), y + hh + 1), slice(max(0, x - 1), x + ww + 1))
                    near = cv2.dilate((lab[sl] == i).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
                    if len(set(np.unique(plab[sl][near])) - {0}) <= 1:
                        u[sl][lab[sl] == i] = 1
        return u.astype(bool)
    f.needP = True
    return f


VARIANTS = {"base": None, **{f"oc{k}": open_close(k) for k in (2, 3, 4, 6)}, **{f"open{k}": opening(k) for k in (3, 4, 6)},
            **{f"ds{t}": despike(t) for t in (20, 30, 45)},
            **{f"g{k}": guarded(k) for k in (3, 4, 6)}, "g4o": guarded(4, fill=False), "g4p9": guarded(4, 0.9)}
for _k in (3, 4, 6):
    VARIANTS[f"g{_k}k"] = guarded(_k); VARIANTS[f"g{_k}k"].keep = True   # islands decided on the uncleaned product first
    VARIANTS[f"g{_k}kn"] = guarded(_k); VARIANTS[f"g{_k}kn"].keep = VARIANTS[f"g{_k}kn"].noisl = True   # ... and only there


def bumps(polys, tgt, ign, hw):
    h, w = hw
    px = max(h, w) / human.SCREEN
    edge = np.zeros(hw, np.uint8)
    cs, _ = cv2.findContours(tgt.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(edge, cs, -1, 1, 1)
    per = max(1.0, float(edge.sum()))
    dist = cv2.distanceTransform((1 - edge).astype(np.uint8), cv2.DIST_L2, 5)
    n, wob = 0, 0.0
    for p in polys:
        for r in [p["outer"]] + p["holes"]:
            r = np.asarray(r, float)
            seg = np.roll(r, -1, 0) - r
            L = np.linalg.norm(seg, axis=1)
            pts = np.concatenate([r[i] + seg[i] * np.arange(max(1, int(L[i])))[:, None] / max(1, int(L[i])) for i in range(len(r))])
            x = np.clip(pts[:, 0].round().astype(int), 0, w - 1); y = np.clip(pts[:, 1].round().astype(int), 0, h - 1)
            d = dist[y, x]
            on = d > human.TOL
            if ign is not None:
                on &= ~ign[y, x]
            if not on.any():
                continue
            # runs, wrapping around the ring
            if on.all():
                runs = [(0, len(on))]
            else:
                k = int(np.argmin(on)); o = np.roll(on, -k)
                ch = np.flatnonzero(np.diff(np.r_[0, o.astype(int), 0]))
                runs = [(int(a) + k, int(b - a)) for a, b in zip(ch[::2], ch[1::2])]
            for a0, ln in runs:
                seg_d = d[(a0 + np.arange(ln)) % len(d)]
                if MINRUN * px <= ln <= MAXRUN * px and PEAK * px <= seg_d.max() <= D * px:
                    n += 1; wob += ln
                    if LOG is not None:
                        c = pts[(a0 + ln // 2) % len(pts)]; LOG.append((int(c[0]), int(c[1]), int(ln), round(float(seg_d.max()), 1)))
    return n, wob / per


def main():
    split = sys.argv[1]
    names = sys.argv[2:] or list(VARIANTS)
    orig = product.product_mask
    res = {v: [] for v in names}
    for job in common.jobs(split):
        idx, img, _, qs = common.load(job)
        px = max(img.shape[:2]) / human.SCREEN
        for ref, cat, tgt, p4, box in qs:
            mp = {z: (p4 if z == 4096 else np.load(MAPS / f"{common.map_split(split)}_{z}" / "probs" / f"{idx:03d}_{ref:03d}.npz")["prob"])
                  for z in product.SCALES}
            ign = common.IGNORE.get((idx, ref))
            for v in names:
                f = VARIANTS[v]
                poly = getattr(f, "poly", False)
                if getattr(f, "keep", False):
                    product.product_mask = orig
                    kept = cv2.dilate(rasterize(product.product_polygons(mp, img, box), img.shape[:2]).astype(np.uint8),
                                      np.ones((5, 5), np.uint8)).astype(bool)
                    product.product_mask = lambda P, im, b, f=f, kept=kept: f(orig(P, im, b) & kept, px, P)
                else:
                  product.product_mask = (orig if f is None or poly else
                                          (lambda P, im, b, f=f: f(orig(P, im, b), px, P)) if getattr(f, "needP", False) else
                                          (lambda P, im, b, f=f: f(orig(P, im, b), px)))
                polys = product.product_polygons(mp, img, box, islands=not getattr(f, "noisl", False))
                polys = f(polys) if poly else polys
                polys = ortho(polys, px, f.ortho) if getattr(f, "ortho", None) else polys
                r = human.judge(polys, tgt, ign, img.shape[:2])
                nb, wob = bumps(polys, tgt, ign, img.shape[:2])
                r.update(sheet=idx, q=ref, bumps=nb, spikes=spikes(polys), wob=wob, verts=product.nverts(polys),
                         lverts=int(sum(len(c) for c in cv2.findContours(tgt.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)[0])),
                         accepted=not r["miss"] and not r["extra"] and r["jogs"] <= human.JOGS)
                res[v].append(r)
    product.product_mask = orig
    json.dump(res, open(f"scripts/pp_probe/rows_ragged_{split}.json", "w"))
    b = res[names[0]]
    for v in names:
        rows = res[v]; A = lambda k: np.mean([r[k] for r in rows])
        up = sum(r["iou"] > q["iou"] + 0.002 for r, q in zip(rows, b)); dn = sum(r["iou"] < q["iou"] - 0.002 for r, q in zip(rows, b))
        print(f"{split:9s} {v:7s} mIoU {A('iou'):.4f}  accepted {100 * A('accepted'):3.0f}%  patches "
              f"{sum(bool(r['miss'] or r['extra']) for r in rows):2d}  bumps {sum(r['bumps'] for r in rows):4d} "
              f"spikes {sum(r['spikes'] for r in rows):4d} (q with any {sum(r['spikes'] > 0 for r in rows):2d})  wob {A('wob'):.4f}  verts {sum(r['verts'] for r in rows):5d}"
              f"  IoU up/down {up}/{dn}", flush=True)


def _axis(a, b, t=np.tan(np.radians(6.0))):
    dx, dy = abs(b[0] - a[0]), abs(b[1] - a[1])
    return "h" if dy <= t * dx else "v" if dx <= t * dy else None


def ortho_ring(r, smax):
    """A tilted edge whose sideways offset is <= smax native px, between two axis edges perpendicular to its long direction
    (a corner step that Douglas-Peucker cut diagonally), is made axis-aligned at its mean x (or y)."""
    p = np.asarray(r, float).copy(); n = len(p)
    if n < 4:
        return p
    for i in range(n):
        a, b = p[i], p[(i + 1) % n]; pa, nb = p[i - 1], p[(i + 2) % n]
        dx, dy = abs(b[0] - a[0]), abs(b[1] - a[1])
        if _axis(a, b) is not None:
            continue
        if dx <= smax and dy >= 2 * dx and _axis(pa, a) == "h" and _axis(b, nb) == "h":
            x = (a[0] + b[0]) / 2; p[i, 0] = p[(i + 1) % n, 0] = x
        elif dy <= smax and dx >= 2 * dy and _axis(pa, a) == "v" and _axis(b, nb) == "v":
            y = (a[1] + b[1]) / 2; p[i, 1] = p[(i + 1) % n, 1] = y
    return clean_ring(p)


def ortho(polys, px, s=4):
    out = []
    for q in polys:
        rings = [np.round(ortho_ring(r, s * px)).astype(int) for r in [q["outer"]] + q["holes"]]
        if len(rings[0]) >= 3:
            out.append({"outer": rings[0].tolist(), "holes": [h.tolist() for h in rings[1:] if len(h) >= 3]})
    return out or polys


for _o in (4, 6):
    for _c in (6, 8, 12):
        _f = guarded(_o, kc=_c); _f.keep = _f.noisl = True; VARIANTS[f"o{_o}c{_c}"] = _f
for _s in (4, 6, 8):
    _f = guarded(4, kc=8); _f.keep = _f.noisl = True; _f.ortho = _s; VARIANTS[f"o4c8x{_s}"] = _f


if __name__ == "__main__":
    main()
