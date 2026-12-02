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


def regularize(polys, px, cfg):
    from shapely.geometry import Polygon
    out = []
    for p in polys:
        rings = []
        for r in [p["outer"]] + p["holes"]:
            q = np.asarray(r, float)
            if cfg.get("detour"):
                q = detours(q, cfg["detour"][0] * px, cfg["detour"][1] * px)
            if cfg.get("levels"):
                q = levels(q, cfg["levels"][0] * px, cfg["levels"][1] * px, cfg["levels"][2] * px if len(cfg["levels"]) > 2 else None)
            if cfg.get("wobble"):
                q = wobble(q, cfg["wobble"] * px)
            q = np.round(q).astype(int)
            ok = len(q) >= 3 and Polygon(q).is_valid and Polygon(q).area > 0
            rings.append(q.tolist() if ok else r)
        out.append({"outer": rings[0], "holes": rings[1:]})
    return out
