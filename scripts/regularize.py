"""Polygon regularization after tracing (2026-12-02, jaggedness campaign). All sizes in native px (callers scale by screen px).
  detours(r, lmax, dmax)    the outline leaves a straight line and comes back to the SAME line within lmax, never more than
                            dmax off it (around a symbol, a text, an arc crossing the edge) -> the straight line
  levels(r, merge, slantl)  two parallel axis edges joined by one short connector: offset <= merge -> one edge at their
                            length-weighted position; else the connector (if shorter than slantl) -> a perpendicular step
  wobble(r, dev)            vertices within dev of the line through their neighbours -> dropped (Douglas-Peucker style
                            clean-up at a visible-roughness tolerance, repeated until nothing moves)
regularize(polys, px, cfg) applies them (cfg keys: detour=(L, D), levels=(merge, slantl), wobble=dev, all in screen px)."""
import numpy as np


def _unit(v):
    n = np.hypot(*v)
    return v / n if n > 0 else v


def _line_dist(p, a, u):
    d = p - a
    return abs(d[0] * u[1] - d[1] * u[0])


def _axis(a, b, t=np.tan(np.radians(6.0))):
    dx, dy = abs(b[0] - a[0]), abs(b[1] - a[1])
    return "h" if dy <= t * dx else "v" if dx <= t * dy else None


def detours(r, lmax, dmax, kmax=10):
    r = np.asarray(r, float)
    changed = True
    while changed and len(r) > 4:
        changed = False
        n = len(r)
        best = None
        for i in range(n):
            a0, a1 = r[i - 1], r[i]                     # edge into vertex i
            u = _unit(a1 - a0)
            if np.hypot(*(a1 - a0)) < 1e-6:
                continue
            for k in range(2, min(kmax, n - 2) + 1):
                j = (i + k) % n
                b0, b1 = r[j], r[(j + 1) % n]           # edge out of vertex j
                w = _unit(b1 - b0)
                if (u * w).sum() < np.cos(np.radians(8)):       # must continue the same direction
                    continue
                if _line_dist(b0, a0, u) > max(1.5, 0.15 * dmax) or _line_dist(b1, a0, u) > max(1.5, 0.15 * dmax):
                    continue                            # not back on the same line
                if np.hypot(*(b0 - a1)) > lmax:
                    continue
                mid = [r[(i + t) % n] for t in range(1, k)]
                dev = max(_line_dist(p, a0, u) for p in mid)
                if dev > dmax or dev < 1.0:
                    continue
                # the detour's vertices must stay within the chord's span along the line
                s0, s1 = (a1 - a0) @ u, (b0 - a0) @ u
                if any(not (min(s0, s1) - 1 <= (p - a0) @ u <= max(s0, s1) + 1) for p in mid):
                    continue
                if best is None or k > best[1]:
                    best = (i, k)
            if best is not None:
                break
        if best is not None:
            i, k = best
            a0, a1 = r[i - 1], r[i]; u = _unit(a1 - a0)
            j = (i + k) % n
            b0 = r[j]
            b0p = a0 + ((b0 - a0) @ u) * u               # put vertex j back on the line
            keep = [t for t in range(n) if not any((i + s) % n == t for s in range(1, k))]
            r2 = r.copy(); r2[j] = b0p
            r = r2[keep]
            changed = True
    return r


def levels(r, merge, slantl, lat=None):
    r = np.asarray(r, float)
    changed = True
    while changed and len(r) > 4:
        changed = False
        n = len(r)
        for i in range(n):
            pa, a, b, nb = r[i - 1], r[i], r[(i + 1) % n], r[(i + 2) % n]
            ea, ec, eb = _axis(pa, a), _axis(a, b), _axis(b, nb)
            if ea is None or ea != eb or ec == ea:
                continue
            ua, ub = _unit(a - pa), _unit(nb - b)
            if (ua * ub).sum() < 0.9:                    # a U-turn (notch / tab), not a step
                continue
            L = np.hypot(*(b - a))
            if L > slantl:
                continue
            k = 1 if ea == "h" else 0                    # coordinate that differs between the two levels
            off = abs(b[k] - a[k])
            if off <= merge:
                la, lb = np.hypot(*(a - pa)), np.hypot(*(nb - b))
                y = (a[k] * la + b[k] * lb) / max(1e-9, la + lb)
                r2 = r.copy()
                for t in (i - 1, i, (i + 1) % n, (i + 2) % n):
                    r2[t, k] = y
                r = np.delete(r2, [i, (i + 1) % n], 0) if n - 2 >= 3 else r2
                changed = True
                break
            if ec is None and (lat is None or abs(b[1 - k] - a[1 - k]) <= lat):   # leaning connector -> perpendicular step
                m = (a[1 - k] + b[1 - k]) / 2
                r2 = r.copy(); r2[i, 1 - k] = m; r2[(i + 1) % n, 1 - k] = m
                r = r2
                changed = True
                break
    return r


def wobble(r, dev):
    r = np.asarray(r, float)
    changed = True
    while changed and len(r) > 3:
        changed = False
        best, bi = dev, None
        for i in range(len(r)):
            a, b, c = r[i - 1], r[i], r[(i + 1) % len(r)]
            L = np.hypot(*(c - a))
            d = _line_dist(b, a, _unit(c - a)) if L > 0 else np.hypot(*(b - a))
            if d < best:
                best, bi = d, i
        if bi is not None:
            r = np.delete(r, bi, 0); changed = True
    return r


def _swept_ok(old, new, P, padd, prem, amin=16):
    """Confidence guard for a geometric change of one ring: the pixels it adds must have mean P >= padd and the pixels it
    removes mean P <= prem (the model's own map agrees with the move). Only the changed bounding box is rasterized."""
    import cv2
    d = np.vstack([old, new]); x0, y0 = np.floor(d.min(0)).astype(int) - 2; x1, y1 = np.ceil(d.max(0)).astype(int) + 3
    h, w = P.shape; x0, y0 = max(0, x0), max(0, y0); x1, y1 = min(w, x1), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        return True
    def ras(r):
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(m, [np.round(np.asarray(r) - [x0, y0]).astype(np.int32)], 1)
        return m.astype(bool)
    mo, mn = ras(old), ras(new); Pb = P[y0:y1, x0:x1]
    for e, thr, low in ((mn & ~mo, padd, True), (mo & ~mn, prem, False)):    # each added / removed piece on its own
        if thr is None or e.sum() < 4:
            continue
        nl, lab, st, _ = cv2.connectedComponentsWithStats(e.astype(np.uint8))
        mean = np.bincount(lab.ravel(), Pb.ravel(), nl) / np.maximum(1, st[:, 4])
        for i in range(1, nl):
            if st[i, 4] >= amin and ((mean[i] < thr) if low else (mean[i] > thr)):
                return False
    return True


def straighten(r, dmax, kmin=3, ratio=4.0, avgmax=None, P=None, padd=None, prem=None):
    """A run of >= kmin edges whose vertices all lie within dmax of one horizontal (vertical) line, monotonic along it and
    at least ratio x dmax long, becomes that line (length-weighted median level); its two ends keep their other coordinate.
    With P: only if the pixels it adds / removes have mean P >= padd / <= prem (2026-12-03: a straightened edge crossed
    solid wall pillars the model had left out, sheet 12)."""
    r = np.asarray(r, float)
    for k_ax in (1, 0):                              # 1: horizontal runs (y const), 0: vertical runs (x const)
        rejected = set()
        changed = True
        while changed and len(r) > 4:
            changed = False
            n = len(r); cands = []
            for i in range(n):
                for L in range(min(n - 2, 40), kmin, -1):   # L = number of edges in the run (vertices i .. i+L)
                    ids = [(i + t) % n for t in range(L + 1)]
                    pts = r[ids]
                    along = pts[:, 1 - k_ax]
                    dif = np.diff(along)
                    if not (np.all(dif >= -1) or np.all(dif <= 1)):
                        continue
                    if abs(along[-1] - along[0]) < ratio * dmax:
                        continue
                    seg = np.hypot(*np.diff(pts, axis=0).T)
                    mids = (pts[1:, k_ax] + pts[:-1, k_ax]) / 2
                    o = np.argsort(mids); cw = np.cumsum(seg[o])
                    c = mids[o][np.searchsorted(cw, cw[-1] / 2)]      # length-weighted median level
                    if np.max(np.abs(pts[:, k_ax] - c)) > dmax:
                        continue
                    if avgmax is not None:               # mean deviation along the run (area moved / run length)
                        dev = (np.abs(mids - c) * np.abs(np.diff(along))).sum() / max(1e-9, abs(along[-1] - along[0]))
                        if dev > avgmax:
                            continue
                    if np.ptp(pts[:, k_ax]) < 1.0:     # already straight
                        break
                    key = (tuple(np.round(pts[0]).astype(int)), tuple(np.round(pts[-1]).astype(int)), L)
                    if key not in rejected:
                        cands.append((L, i, c, key))
                        break
            for L, i, c, key in sorted(cands, key=lambda t: -t[0]):
                ids = [(i + t) % n for t in range(L + 1)]
                a, b = r[ids[0]].copy(), r[ids[-1]].copy()
                a[k_ax] = c; b[k_ax] = c
                keep = [t for t in range(n) if t not in ids[1:-1]]
                r2 = r.copy(); r2[ids[0]] = a; r2[ids[-1]] = b
                r2 = r2[keep]
                if P is not None and not _swept_ok(r, r2, P, padd, prem):
                    rejected.add(key); continue
                r = r2; changed = True
                break
    return r


def slivers(r, wmax, th=30.0):
    """A vertex sharper than th deg whose two neighbours are within wmax of each other is the tip of a thin sliver (a real acute
    corner, e.g. a roof eave, has its neighbours far apart along two long edges): delete it, repeatedly."""
    r = np.asarray(r, float)
    while len(r) > 3:
        a = np.roll(r, 1, 0) - r; b = np.roll(r, -1, 0) - r
        c = (a * b).sum(1) / np.maximum(1e-9, np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        ang = np.degrees(np.arccos(np.clip(c, -1, 1)))
        base = np.hypot(*(np.roll(r, 1, 0) - np.roll(r, -1, 0)).T)
        cand = np.flatnonzero((ang < th) & (base <= wmax))
        if not len(cand):
            break
        r = np.delete(r, cand[np.argmin(ang[cand])], 0)
    return r


def regularize(polys, px, cfg, P=None):
    from shapely.geometry import Polygon
    out = []
    amin = (cfg.get("minhole", 0) * px) ** 2
    for p in polys:
        rings = []
        holes = [h for h in p["holes"] if abs(Polygon(h).area) >= amin] if amin else p["holes"]
        for r in [p["outer"]] + holes:
            q = np.asarray(r, float)
            if cfg.get("sliver"):
                q = slivers(q, cfg["sliver"] * px)
            if cfg.get("detour"):
                q = detours(q, cfg["detour"][0] * px, cfg["detour"][1] * px)
            if cfg.get("levels"):
                q = levels(q, cfg["levels"][0] * px, cfg["levels"][1] * px, cfg["levels"][2] * px if len(cfg["levels"]) > 2 else None)
            if cfg.get("straight"):
                st = cfg["straight"] if isinstance(cfg["straight"], tuple) else (cfg["straight"], None)
                g = cfg.get("guard")
                q = straighten(q, st[0] * px, avgmax=st[1] * px if st[1] else None,
                               P=P if g else None, padd=g[0] if g else None, prem=g[1] if g else None)
            if cfg.get("wobble"):
                q = wobble(q, cfg["wobble"] * px)
            q = np.round(q).astype(int)
            ok = len(q) >= 3 and Polygon(q).is_valid and Polygon(q).area > 0
            rings.append(q.tolist() if ok else r)
        out.append({"outer": rings[0], "holes": rings[1:]})
    return out
