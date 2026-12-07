"""Numba version of polyhedra.defects plus a continuous "depth" of each defect.

Same counting rules as polyhedra/defects.py (checked in tests/test_fast.py), except that
the polyhedron is first scaled to unit RMS spread around its centroid, so the eps
tolerances are relative, and that sides shorter than eps count as crossings.
The depth says how far the geometry is from removing the defects, so a search sees
progress inside a plateau of equal counts. Written allocation-free (scalars only):
small numpy temporaries made it ~20x slower.
"""
import numpy as np
from numba import njit, prange

from polyhedra.topology import Edge, Face, Triangle


def compile_topology(tris: list[Triangle], faces: list[Face], edges: list[Edge]):
    """Arrays the jitted code needs: tris (V,3), padded faces (n,m), face lengths, edges (E,2), inface (n,V)."""
    fa = np.full((len(faces), max(map(len, faces))), -1, np.int64)
    inface = np.zeros((len(faces), len(tris)), np.bool_)
    for i, f in enumerate(faces):
        fa[i, :len(f)] = f
        inface[i, f] = True
    fl = np.array([len(f) for f in faces], np.int64)
    return np.array(tris, np.int64), fa, fl, np.array(edges, np.int64), inface


@njit(cache=True, error_model="numpy")
def vertices_into(planes, tris, out):
    """Vertex k = solution of the 3x3 system of its planes (Cramer). False if degenerate."""
    for k in range(tris.shape[0]):
        a0, a1, a2 = planes[tris[k, 0], 0], planes[tris[k, 0], 1], planes[tris[k, 0], 2]
        b0, b1, b2 = planes[tris[k, 1], 0], planes[tris[k, 1], 1], planes[tris[k, 1], 2]
        c0, c1, c2 = planes[tris[k, 2], 0], planes[tris[k, 2], 1], planes[tris[k, 2], 2]
        bc0, bc1, bc2 = b1 * c2 - b2 * c1, b2 * c0 - b0 * c2, b0 * c1 - b1 * c0
        ca0, ca1, ca2 = c1 * a2 - c2 * a1, c2 * a0 - c0 * a2, c0 * a1 - c1 * a0
        ab0, ab1, ab2 = a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0
        det = a0 * bc0 + a1 * bc1 + a2 * bc2
        if abs(det) < 1e-12:
            return False
        out[k, 0] = (bc0 + ca0 + ab0) / det
        out[k, 1] = (bc1 + ca1 + ab1) / det
        out[k, 2] = (bc2 + ca2 + ab2) / det
    return True


@njit(cache=True, error_model="numpy")
def evaluate(planes, tris, fa, fl, edges, inface, eps=1e-3, tol=1e-3, corner=3e-3):
    """Return (crossings, intersections, depth) of the polyhedron with these planes."""
    V = tris.shape[0]
    verts = np.empty((V, 3))
    if not vertices_into(planes, tris, verts):
        return 10**6, 10**6, 1e9
    # spread around the centroid, not distance from the origin: a polyhedron collapsing
    # to a point must not look regular (zero-length sides make every test NaN = False)
    c0, c1, c2 = verts[:, 0].mean(), verts[:, 1].mean(), verts[:, 2].mean()
    r = np.sqrt(((verts[:, 0] - c0) ** 2 + (verts[:, 1] - c1) ** 2 + (verts[:, 2] - c2) ** 2).sum() / V)
    if not np.isfinite(r) or r > 1e8:
        return 10**6, 10**6, 1e9
    verts /= r
    n, m = fa.shape
    px = np.empty(m)
    py = np.empty(m)
    cross = 0
    inter = 0
    depth = 0.0
    for e in range(edges.shape[0]):  # degenerate sides count as crossings of their polygon
        k, l = edges[e, 0], edges[e, 1]
        el = np.sqrt((verts[k, 0] - verts[l, 0]) ** 2 + (verts[k, 1] - verts[l, 1]) ** 2 + (verts[k, 2] - verts[l, 2]) ** 2)
        if not el > eps:
            cross += 1
            depth += eps - el if el == el else eps
    for f in range(n):
        n0, n1, n2 = planes[f, 0] * r, planes[f, 1] * r, planes[f, 2] * r
        nn = np.sqrt(n0 * n0 + n1 * n1 + n2 * n2)
        # orthonormal basis (u, v) of the plane, same as polyhedra.geometry.project
        if abs(n0) < 0.9:
            u0, u1, u2 = 0.0, n2, -n1        # n x (1,0,0)
        else:
            u0, u1, u2 = -n2, 0.0, n0        # n x (0,1,0)
        ul = np.sqrt(u0 * u0 + u1 * u1 + u2 * u2)
        u0, u1, u2 = u0 / ul, u1 / ul, u2 / ul
        v0, v1, v2 = (n1 * u2 - n2 * u1) / nn, (n2 * u0 - n0 * u2) / nn, (n0 * u1 - n1 * u0) / nn
        L = fl[f]
        for i in range(L):
            q = fa[f, i]
            px[i] = verts[q, 0] * u0 + verts[q, 1] * u1 + verts[q, 2] * u2
            py[i] = verts[q, 0] * v0 + verts[q, 1] * v1 + verts[q, 2] * v2
        # crossings: non-adjacent sides of the polygon (reference rule, near-touch counts)
        for i in range(L):
            i2 = (i + 1) % L
            for j in range(i + 2, L):
                if i == 0 and j == L - 1:
                    continue
                j2 = (j + 1) % L
                dax, day = px[i2] - px[i], py[i2] - py[i]
                dbx, dby = px[j] - px[j2], py[j] - py[j2]
                bax, bay = px[j] - px[i], py[j] - py[i]
                det = dax * dby - day * dbx
                if det * det < 1e-10:
                    pr = (bax * dax + bay * day) / (dax * dax + day * day)
                    rx, ry = bax - dax * pr, bay - day * pr
                    if rx * rx + ry * ry < eps:
                        cross += 1
                        depth += eps
                    continue
                t = (dby * bax - dbx * bay) / det
                s = (dax * bay - day * bax) / det
                if -eps < t < 1 + eps and -eps < s < 1 + eps:
                    cross += 1
                    la = np.sqrt(dax * dax + day * day)
                    lb = np.sqrt(dbx * dbx + dby * dby)
                    # distance to leaving the counted region (margin eps included), so it stays > 0
                    depth += min(min(t + eps, 1 + eps - t) * la, min(s + eps, 1 + eps - s) * lb)
        # intersections: edges of other faces piercing this one
        for e in range(edges.shape[0]):
            k, l = edges[e, 0], edges[e, 1]
            if inface[f, k] or inface[f, l]:
                continue
            sk = verts[k, 0] * n0 + verts[k, 1] * n1 + verts[k, 2] * n2 - 1
            sl = verts[l, 0] * n0 + verts[l, 1] * n1 + verts[l, 2] * n2 - 1
            if sk * sl >= 0:
                continue
            w = sk / (sk - sl)
            h0 = verts[k, 0] + (verts[l, 0] - verts[k, 0]) * w
            h1 = verts[k, 1] + (verts[l, 1] - verts[k, 1]) * w
            h2 = verts[k, 2] + (verts[l, 2] - verts[k, 2]) * w
            hx = h0 * u0 + h1 * u1 + h2 * u2
            hy = h0 * v0 + h1 * v1 + h2 * v2
            hitj = -1
            near = False
            ncmin = 1e18
            bd = 1e18
            inside = False
            for j in range(L):
                j2 = (j + 1) % L
                ax, ay, bx, by = px[j], py[j], px[j2], py[j2]
                ex, ey = bx - ax, by - ay
                t = min(max(((hx - ax) * ex + (hy - ay) * ey) / (ex * ex + ey * ey), 0.0), 1.0)
                qx, qy = ax + t * ex - hx, ay + t * ey - hy
                dist = np.sqrt(qx * qx + qy * qy)
                bd = min(bd, dist)
                if hitj < 0 and dist < tol:
                    nc = min(np.sqrt((hx - ax) ** 2 + (hy - ay) ** 2), np.sqrt((hx - bx) ** 2 + (hy - by) ** 2))
                    if nc >= corner:
                        hitj = j
                    else:
                        near = True
                        ncmin = min(ncmin, nc)
                if (ay > hy) != (by > hy) and hx < ax + (hy - ay) * (bx - ax) / (by - ay):
                    inside = not inside
            if hitj >= 0:  # on a side: a crossing of another face if both edges lie in one
                a, b = fa[f, hitj], fa[f, (hitj + 1) % L]
                inquad = False
                for g in range(n):
                    if inface[g, k] and inface[g, l] and inface[g, a] and inface[g, b]:
                        inquad = True
                        break
                if not inquad:
                    inter += 1
                    depth += min(abs(sk), abs(sl)) / nn
            elif near:  # near a corner: counts, see polyhedra/defects.py
                inter += 1
                # leaving the corner zone resolves it; a crossing resolved in another face must pass here
                depth += min(min(abs(sk), abs(sl)) / nn, corner - ncmin + 1e-4)
            elif inside:
                inter += 1
                # to remove it: slide the hit out of the polygon, or pull an endpoint across the plane
                depth += min(bd, min(abs(sk), abs(sl)) / nn)
    if not np.isfinite(depth):  # zero-length sides etc.
        return 10**6, 10**6, 1e9
    return cross, inter, depth


@njit(cache=True, parallel=True, error_model="numpy")
def evaluate_many(P, tris, fa, fl, edges, inface):
    """evaluate() for each planes array P[i], in parallel. Returns (counts, depths)."""
    counts = np.empty(P.shape[0], np.int64)
    depths = np.empty(P.shape[0])
    for i in prange(P.shape[0]):
        c, x, d = evaluate(P[i], tris, fa, fl, edges, inface)
        counts[i] = c + x
        depths[i] = d
    return counts, depths
