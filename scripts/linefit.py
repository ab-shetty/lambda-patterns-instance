"""Corner-aware tracing (2026-12-02, jaggedness campaign): Douglas-Peucker keeps vertices ON the mask contour, and the mask is
rounded at corners (the probability map is blurry there), so a right-angle corner comes out cut diagonally and a short step
between two horizontal edges comes out leaning. Here each DP run is replaced by a line fitted to its middle pixels (the ends,
where the rounding is, are trimmed), near-axis lines are snapped exactly, and vertices are put where neighbouring lines meet:
  long - long         the intersection (if it is near the DP vertex; else the DP vertex)
  long - short - long perpendicular: the short run is a cut corner -> the two long lines' intersection
                      parallel: a step -> perpendicular to them, at the short run's mean position
fit_ring(contour, eps, lmin) -> ring; trace(m, eps, ...) -> polygons like polygonize.mask_to_polygons."""
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import numpy as np, cv2
from polygonize import clean_ring, snap_ring

SNAP = np.tan(np.radians(6.0))


def _dp_indices(c, eps):
    q = cv2.approxPolyDP(c.reshape(-1, 1, 2), eps, True)[:, 0, :]
    idx, j, n = [], 0, len(c)
    for p in q:
        for k in range(n):
            t = (j + k) % n
            if c[t, 0] == p[0] and c[t, 1] == p[1]:
                idx.append(t); j = t + 1; break
    return idx


def _fit(pts):
    """Line through pts as (point, unit direction), snapped to an axis when within 6 deg."""
    d = pts.astype(np.float64)
    vx, vy, x0, y0 = cv2.fitLine(d.reshape(-1, 1, 2).astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
    if abs(vy) <= SNAP * abs(vx):
        return np.array([x0, d[:, 1].mean()]), np.array([1.0, 0.0]), "h"
    if abs(vx) <= SNAP * abs(vy):
        return np.array([d[:, 0].mean(), y0]), np.array([0.0, 1.0]), "v"
    return np.array([x0, y0]), np.array([vx, vy]), None


def _meet(l1, l2):
    (p, u), (q, v) = l1[:2], l2[:2]
    den = u[0] * v[1] - u[1] * v[0]
    if abs(den) < 1e-6:
        return None
    t = ((q[0] - p[0]) * v[1] - (q[1] - p[1]) * v[0]) / den
    return p + t * u


def _proj(l, x):
    p, u = l[:2]
    return p + ((x - p) @ u) * u


def _turn(r):
    a = np.roll(r, 1, 0) - r; b = np.roll(r, -1, 0) - r
    c = (a * b).sum(1) / np.maximum(1e-9, np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def _despike(r, amax, th=25.0):
    """Delete vertices sharper than th deg whose triangle with their neighbours is under amax px^2 (tiny back-and-forth loops)."""
    while len(r) > 3:
        ang = _turn(r); bad = None
        for i in np.argsort(ang):
            if ang[i] >= th:
                break
            a, b, c = r[i - 1], r[i], r[(i + 1) % len(r)]
            if abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) / 2 < amax:
                bad = i; break
        if bad is None:
            break
        r = np.delete(r, bad, 0)
    return r


def fit_ring(c, eps, lmin, dmax, cutl=None, slantl=None, amax=0.0, lat=None):
    """c: closed contour (N, 2) int. lmin: shortest run (native px) that gets a fitted line; dmax: how far a new vertex may
    move; cutl / slantl: a diagonal run shorter than this between two perpendicular / parallel axis lines is a cut corner / a
    leaning step and is replaced (corner / perpendicular step); amax: tiny spikes under this area are removed."""
    c = np.asarray(c).reshape(-1, 2)
    idx = _dp_indices(c, eps)
    n = len(idx)
    if n < 3:
        return None
    runs = []
    for k in range(n):
        a, b = idx[k], idx[(k + 1) % n]
        seg = c[a:b + 1] if b > a else np.vstack([c[a:], c[:b + 1]])
        L = len(seg)
        if L >= lmin:
            t = int(min(max(1, 0.2 * L), 0.5 * L - 1))
            mid = seg[t:L - t] if L - 2 * t >= 2 else seg
            runs.append(dict(seg=seg, L=L, line=_fit(mid)))
        else:
            runs.append(dict(seg=seg, L=L, line=None))
    if cutl or slantl:                              # diagonal connectors between axis lines -> short
        demote = []
        for k, r in enumerate(runs):
            if r["line"] is None or r["line"][2] is not None:
                continue
            pa, nx = runs[k - 1]["line"], runs[(k + 1) % n]["line"]
            if pa is None or nx is None or pa[2] is None or nx[2] is None:
                continue
            if pa[2] != nx[2] and cutl and r["L"] < cutl:
                demote.append(k)
            elif pa[2] == nx[2] and slantl and r["L"] < slantl:
                ax = np.array([1.0, 0.0]) if pa[2] == "h" else np.array([0.0, 1.0])
                chord = r["seg"][-1] - r["seg"][0]
                if abs(r["line"][1] @ ax) < np.cos(np.radians(55)) and (lat is None or abs(chord @ ax) <= lat):
                    demote.append(k)                    # leans <= 35 deg and drifts <= lat sideways (a roof slope drifts far)
        for k in demote:
            runs[k]["line"] = None
    longs = [k for k in range(n) if runs[k]["line"] is not None]
    if not longs:
        return None
    dpv = c[idx].astype(float)
    out = []
    for ii, i in enumerate(longs):
        j = longs[(ii + 1) % len(longs)]
        A, B = runs[i]["line"], runs[j]["line"]
        shorts = [(i + 1 + t) % n for t in range(((j - i - 1) % n))]
        v0 = dpv[(i + 1) % n]                       # vertex where run i ends
        if not shorts:
            x = _meet(A, B)
            lim = min(dmax, 0.5 * min(runs[i]["L"], runs[j]["L"]))
            out.append(x if x is not None and abs(A[1] @ B[1]) < np.cos(np.radians(10)) and np.hypot(*(x - v0)) <= lim else v0)
            continue
        v1 = dpv[j]                                 # vertex where run j starts
        span = sum(runs[k]["L"] for k in shorts)
        dot = abs(A[1] @ B[1])
        if dot < 0.5:
            x = _meet(A, B)
            if x is not None and np.hypot(*(x - (v0 + v1) / 2)) <= max(dmax, span):
                out.append(x); continue
        elif dot > 0.87 and len(shorts) <= 2:
            mpt = np.vstack([runs[k]["seg"] for k in shorts]).mean(0)
            out.append(_proj(A, mpt)); out.append(_proj(B, mpt)); continue
        out.append(v0)
        for k in shorts[1:]:
            out.append(dpv[k])
        out.append(v1)
    r = np.array(out)
    if len(r) < 3:
        return None
    r = clean_ring(snap_ring(r, 6.0))
    if amax > 0 and len(r) > 3:
        r = clean_ring(_despike(r, amax))
    return r if len(r) >= 3 else None


def trace(m, eps=6.0, px=1.0, min_frac=0.002, lmin_screen=3.0, dmax_screen=6.0, cut_screen=12.0, slant_screen=40.0, spike_screen=3.0,
          lat_screen=5.0, needle_deg=0.0, eps_small=3.0):
    from shapely.geometry import Polygon
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n > 1:
        keep = np.zeros(n, bool); keep[1:] = st[1:, 4] >= min_frac * st[1:, 4].sum(); m = keep[lab]
    cs, hier = cv2.findContours(m.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None:
        return []
    lmin, dmax = max(2 * eps, lmin_screen * px), max(eps, dmax_screen * px)
    rings = []
    for c in cs:
        kw = (cut_screen * px if cut_screen else None, slant_screen * px if slant_screen else None,
              (spike_screen * px) ** 2 if spike_screen else 0.0, lat_screen * px if lat_screen else None)
        e = eps
        r = fit_ring(c[:, 0, :], e, lmin, dmax, *kw)
        if needle_deg and r is not None and len(r) >= 3 and _turn(np.asarray(r, float)).min() < needle_deg:
            e = eps_small                            # a thin strip collapsed into a needle at eps: trace this ring finer
            r = fit_ring(c[:, 0, :], e, max(2 * e, lmin_screen * px), dmax, *kw)
        dp = np.round(clean_ring(snap_ring(cv2.approxPolyDP(c, e, True)[:, 0, :], 6.0))).astype(int)
        if r is not None:
            r = np.round(r).astype(int)
            ok = len(r) >= 3 and Polygon(r).is_valid and abs(Polygon(r).area - Polygon(dp).area) <= 0.1 * Polygon(dp).area + 50 \
                if len(dp) >= 3 else False
            rings.append(r if ok else dp)
        else:
            rings.append(dp)
    out, index = [], {}
    for j, hh in enumerate(hier[0]):
        if hh[3] == -1 and len(rings[j]) >= 3:
            index[j] = len(out); out.append({"outer": rings[j].tolist(), "holes": []})
    for j, hh in enumerate(hier[0]):
        if hh[3] != -1 and hh[3] in index and len(rings[j]) >= 3:
            out[index[hh[3]]]["holes"].append(rings[j].tolist())
    return out
