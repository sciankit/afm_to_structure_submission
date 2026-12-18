"""P3 bond-ridge map (plan 2.3). Bonds show as bright lines in close-height Δf images (and in the fused image).

Ridge strength = scale-normalised size of the most negative Hessian eigenvalue, best over 0.5 to 0.7 Å. A hysteresis
threshold (fractions of the 99th percentile inside the mask), Zhang-Suen thinning and a staircase pruning give a
one-pixel skeleton. The skeleton becomes a graph: junction and end pixels are nodes,
paths between them are edges. Short spurs are cut, close nodes merged, long edges split at about one bond length,
and closed faces of 5 to 8 nodes are rings. A ridge is not proof of a bond (Hapala et al. 2014): this is a first guess.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage as ndi

SCALES_A = (0.5, 0.6, 0.7)     # 0.3-0.5 Å locked onto lobe edges on TOAT (check, 17 Dec about 15:00)
HI, LO = 0.15, 0.075           # hysteresis thresholds, fractions of the 99th percentile of ridge strength in the mask
BOND_A, SPLIT_A, SPUR_A, MERGE_A = 1.42, 1.9, 0.6, 0.7


def strength(img: np.ndarray, px: float):
    best = np.zeros_like(img); nr = np.zeros_like(img); nc = np.zeros_like(img)
    for s in SCALES_A:
        sp = s / px
        hrr = ndi.gaussian_filter(img, sp, order=(2, 0)); hcc = ndi.gaussian_filter(img, sp, order=(0, 2))
        hrc = ndi.gaussian_filter(img, sp, order=(1, 1))
        lmin = (hrr + hcc) / 2 - np.sqrt(((hrr - hcc) / 2) ** 2 + hrc ** 2)
        r = sp ** 2 * np.maximum(0.0, -lmin)
        vr, vc = hrc, lmin - hrr                                      # eigenvector of lmin: the normal to the ridge
        alt = np.abs(vr) + np.abs(vc) < 1e-12
        vr = np.where(alt, lmin - hcc, vr); vc = np.where(alt, hrc, vc)
        nrm = np.hypot(vr, vc) + 1e-30
        sel = r > best
        best = np.where(sel, r, best); nr = np.where(sel, vr / nrm, nr); nc = np.where(sel, vc / nrm, nc)
    return best, nr, nc


def nms(R, nr, nc):
    H, W = R.shape
    rr, cc = np.mgrid[0:H, 0:W].astype(float)
    a = ndi.map_coordinates(R, [rr + nr, cc + nc], order=1, mode="nearest")
    b = ndi.map_coordinates(R, [rr - nr, cc - nc], order=1, mode="nearest")
    return np.where((R >= a) & (R >= b), R, 0.0)


def zhang_suen(img: np.ndarray) -> np.ndarray:
    im = img.astype(np.uint8).copy()
    while True:
        changed = False
        for it in (0, 1):
            P = np.pad(im, 1)
            p2, p3, p4, p5 = P[:-2, 1:-1], P[:-2, 2:], P[1:-1, 2:], P[2:, 2:]
            p6, p7, p8, p9 = P[2:, 1:-1], P[2:, :-2], P[1:-1, :-2], P[:-2, :-2]
            seq = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
            B = sum(x.astype(int) for x in seq[:8])
            A = sum(((seq[i] == 0) & (seq[i + 1] == 1)).astype(int) for i in range(8))
            c = ((p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)) if it == 0 else ((p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0))
            m = (im == 1) & (B >= 2) & (B <= 6) & (A == 1) & c
            if m.any():
                im[m] = 0; changed = True
        if not changed:
            return im.astype(bool)


def prune_staircase(sk: np.ndarray) -> np.ndarray:
    """Zhang-Suen leaves staircase corners and 2-pixel-thick spots, which a neighbour count reads as junctions.
    Remove, one pixel at a time, every pixel whose neighbours (at least two) form one 8-connected group: the line
    stays connected without it. Line ends (one neighbour) and pixels joining separate groups stay."""
    pts = set(map(tuple, np.argwhere(sk)))
    nb8 = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)]
    changed = True
    while changed:
        changed = False
        for p in sorted(pts):
            nb = [(a, b) for a, b in nb8 if (p[0] + a, p[1] + b) in pts]
            if len(nb) < 2:
                continue
            todo, seen = [nb[0]], {nb[0]}                         # groups among the neighbours, 8-adjacency
            while todo:
                q = todo.pop()
                for r in nb:
                    if r not in seen and max(abs(r[0] - q[0]), abs(r[1] - q[1])) == 1:
                        seen.add(r); todo.append(r)
            if len(seen) == len(nb):
                pts.discard(p); changed = True
    out = np.zeros_like(sk, dtype=bool)
    for p in pts:
        out[p] = True
    return out


def skeleton(img: np.ndarray, px: float, mask: np.ndarray, hi: float = HI, lo: float = LO):
    R, nr, nc = strength(img, px)
    # no non-maximum suppression: it leaves a gap where three ridges meet, so the graph had no junctions and no rings
    # (TOAT check, 17 Dec about 15:10). The hysteresis band is thinned instead, which keeps the junctions.
    Rn = R * mask
    q = np.percentile(R[mask], 99)
    strong, weak = Rn > hi * q, Rn > lo * q
    lab, n = ndi.label(weak, structure=np.ones((3, 3)))
    keep = np.isin(lab, np.unique(lab[strong]))
    keep &= lab > 0
    return prune_staircase(zhang_suen(keep)), R


NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def graph(sk: np.ndarray, px: float) -> dict:
    """Skeleton -> nodes (Å, row/col order) and edges (node pairs with path length in Å) -> cleaned graph with rings."""
    H, W = sk.shape
    pts = set(map(tuple, np.argwhere(sk)))
    deg = {p: sum((p[0] + a, p[1] + b) in pts for a, b in NB) for p in pts}
    nodepix = {p for p in pts if deg[p] != 2}
    for comp in _components(pts):                                     # a closed loop with no junction: give it a node
        if not (comp & nodepix):
            nodepix.add(min(comp))
    cl = {}
    for i, comp in enumerate(_components(nodepix)):
        for p in comp:
            cl[p] = i
    nodes = {i: np.mean([p for p in cl if cl[p] == i], axis=0) for i in set(cl.values())}
    edges, seen = [], set()
    for p in nodepix:
        for a, b in NB:
            q = (p[0] + a, p[1] + b)
            if q not in pts:
                continue
            if q in cl:
                if cl[q] != cl[p]:
                    e = tuple(sorted((cl[p], cl[q])))
                    if ("direct",) + e not in seen:
                        seen.add(("direct",) + e); edges.append([e[0], e[1], [p, q]])
                continue
            if (p, q) in seen:
                continue
            path, prev, cur = [p, q], p, q
            while cur not in cl:
                nxt = [(cur[0] + a2, cur[1] + b2) for a2, b2 in NB if (cur[0] + a2, cur[1] + b2) in pts
                       and (cur[0] + a2, cur[1] + b2) != prev and (cur[0] + a2, cur[1] + b2) not in path[-3:]]
                if not nxt:
                    break
                nxt.sort(key=lambda r: (r not in cl, abs(r[0] - cur[0]) + abs(r[1] - cur[1])))
                prev, cur = cur, nxt[0]
                path.append(cur)
            if cur in cl:
                seen.add((p, q)); seen.add((cur, path[-2]))
                edges.append([cl[p], cl[cur], path])
    E = []
    for u, v, path in edges:
        L = sum(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(path[:-1], path[1:])) * px
        if u != v or L > 3 * BOND_A:                                  # self-loops are only kept as long closed ridges
            E.append(dict(u=u, v=v, L=L, path=[(float(a), float(b)) for a, b in path]))
    return _clean({k: v * px for k, v in nodes.items()}, E, px)


def _components(pix: set) -> list[set]:
    pix, out = set(pix), []
    while pix:
        st = [pix.pop()]; comp = set(st)
        while st:
            p = st.pop()
            for a, b in NB:
                q = (p[0] + a, p[1] + b)
                if q in pix:
                    pix.remove(q); comp.add(q); st.append(q)
        out.append(comp)
    return out


def _clean(nodes: dict, E: list, px: float) -> dict:
    nodes = {k: np.asarray(v, float) for k, v in nodes.items()}
    for _ in range(3):                                                # cut spurs
        deg = {}
        for e in E:
            deg[e["u"]] = deg.get(e["u"], 0) + 1; deg[e["v"]] = deg.get(e["v"], 0) + 1
        E2 = [e for e in E if not ((deg[e["u"]] == 1 or deg[e["v"]] == 1) and e["L"] < SPUR_A)]
        if len(E2) == len(E):
            break
        E = E2
    parent = {k: k for k in nodes}                                    # merge nodes joined by a short edge
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for e in E:
        if e["L"] < MERGE_A and e["u"] != e["v"]:
            parent[find(e["u"])] = find(e["v"])
    groups = {}
    for k in nodes:
        groups.setdefault(find(k), []).append(k)
    pos = {g: np.mean([nodes[k] for k in ks], axis=0) for g, ks in groups.items()}
    # keep a closed ridge that leaves and returns to one node (a ring hanging on one junction): it is split below
    E = [dict(e, u=find(e["u"]), v=find(e["v"])) for e in E if find(e["u"]) != find(e["v"]) or e["L"] > 3 * BOND_A]
    used = {e["u"] for e in E} | {e["v"] for e in E}
    pos = {k: v for k, v in pos.items() if k in used}
    # split long edges at about one bond length along the path
    nid = max(pos) + 1 if pos else 0
    out_e = []
    for e in E:
        path = np.array(e["path"]) * px
        if (e["L"] <= SPLIT_A or len(path) < 3) and e["u"] != e["v"]:
            out_e.append((e["u"], e["v"])); continue
        k = max(3 if e["u"] == e["v"] else 2, int(round(e["L"] / BOND_A)))
        seg = np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
        chain = [e["u"]]
        for j in range(1, k):
            t = seg[-1] * j / k
            i = int(np.searchsorted(seg, t))
            pos[nid] = path[min(i, len(path) - 1)]; chain.append(nid); nid += 1
        chain.append(e["v"])
        out_e += list(zip(chain[:-1], chain[1:]))
    out_e = sorted({tuple(sorted(e)) for e in out_e if e[0] != e[1]})
    ids = sorted(pos)
    idx = {k: i for i, k in enumerate(ids)}
    P = np.array([pos[k] for k in ids]) if ids else np.zeros((0, 2))
    edges = [(idx[a], idx[b]) for a, b in out_e]
    return dict(nodes=P.round(3).tolist(), edges=edges, rings=rings(P, edges),
                bond_lengths=[round(float(np.hypot(*(P[a] - P[b]))), 3) for a, b in edges])


def rings(P: np.ndarray, edges: list) -> list[dict]:
    """Faces of the straight-line drawing with 5 to 8 nodes and an area of 2.5 to 9 Å² (a 1.42 Å hexagon has 5.2 Å²)."""
    adj = {i: [] for i in range(len(P))}
    for a, b in edges:
        adj[a].append(b); adj[b].append(a)
    order = {v: sorted(nb, key=lambda w: math.atan2(P[w][0] - P[v][0], P[w][1] - P[v][1])) for v, nb in adj.items()}
    used, out = set(), []
    for a, b in edges:
        for u, v in ((a, b), (b, a)):
            if (u, v) in used:
                continue
            face = [u]; cu, cv = u, v
            for _ in range(20):
                used.add((cu, cv)); face.append(cv)
                nb = order[cv]
                w = nb[(nb.index(cu) - 1) % len(nb)]                  # next edge clockwise around cv
                cu, cv = cv, w
                if (cu, cv) == (u, v):
                    break
            else:
                continue
            f = face[:-1]
            if 5 <= len(f) <= 9:
                xy = P[f]
                area = 0.5 * abs(np.dot(xy[:, 0], np.roll(xy[:, 1], 1)) - np.dot(xy[:, 1], np.roll(xy[:, 0], 1)))
                if 2.5 <= area <= 9.0:
                    key = tuple(sorted(f))
                    per = float(np.hypot(*(xy - np.roll(xy, 1, axis=0)).T).sum())
                    if key not in {tuple(sorted(r["nodes"])) for r in out}:
                        # ring size from the perimeter (a 1.42 Å hexagon: 8.5 Å); split edges can add a node
                        out.append(dict(nodes=[int(x) for x in f], n_nodes=len(f), size=int(round(per / BOND_A)),
                                        perimeter_A=round(per, 2), area_A2=round(float(area), 2)))
    return out
