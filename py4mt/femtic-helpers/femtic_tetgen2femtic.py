"""
femtic_tetgen2femtic.py - convert TetGen output to FEMTIC input files.

Python translation of TetGen2Femtic (C++) by Yoshiya Usui,
MIT License, Copyright (c) 2021; see LICENSE.txt.

Provenance
----------
Author : Claude (Anthropic)
Date   : 2026-12-12
Note   : AI-generated code. Review before production use.

Calling convention
------------------
Every public function takes ONE dict and returns ONE dict.
Keys in CAPITALS are user parameters; lower-case keys are data.
Main entry point: tetgen_to_femtic(params).

    result = tetgen_to_femtic({"ROOT_NAME": "model.1"})

Data dicts
----------
mesh        nodes (nn,3) [m], elements (ne,4), attributes (ne,),
            neighbors (ne,4; -1 = none), faces (nf,3).  All 0-based.
resistivity same content and units (km) as resistivity_attr.dat, see
            read_resistivity_attr().
boundaries  list of 7 arrays (n,2) of (element, local face), ordered as
            BOUNDARY_NAMES.
blocks      elem2block (ne,), resistivity (nb,), fixed (nb,), num_blocks.

Run as a script: edit the USER SECTION at the bottom.
"""

import math
import os

import numpy as np

from femtic_mesh_common import TokenStream, out_path, write_lines

KM2M = 1.0e3
PI = 3.14159265359          # value used by the C++ code, kept on purpose
DEG2RAD = PI / 180.0

BOUNDARY_NAMES = ("YZMinus", "YZPlus", "ZXMinus", "ZXPlus",
                  "XYMinus", "XYPlus", "EARTH_SURFACE")
EARTH_SURFACE = 6

# local node IDs of the face opposite to local node k
FACE_NODES = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])


# ---------------------------------------------------------------- readers
def read_tetgen(params):
    """
    Read <ROOT_NAME>.node/.ele/.neigh/.face.

    params: ROOT_NAME (str), ROTATE (bool, rotate by 90 deg about z).
    Returns a mesh dict.
    """
    root = params["ROOT_NAME"]

    def tokens(ext):
        return TokenStream(root + ext).tokens

    tok = tokens(".node")
    nn, dim, n_attr, n_mark = (int(t) for t in tok[:4])
    if dim != 3:
        raise ValueError("Dimension must be 3 !!")
    ncol = 4 + (n_attr != 0) + (n_mark != 0)
    table = np.array(tok[4:4 + nn * ncol], dtype=float).reshape(nn, ncol)
    if not np.array_equal(table[:, 0], np.arange(1, nn + 1)):
        raise ValueError("Node ID must be sequence number from 1 !!")
    nodes = table[:, 1:4].copy()
    if params.get("ROTATE", False):
        nodes = np.column_stack((nodes[:, 1], -nodes[:, 0], nodes[:, 2]))
    nodes *= KM2M

    tok = tokens(".ele")
    ne, per_tet, has_attr = (int(t) for t in tok[:3])
    if per_tet != 4:
        raise ValueError("Nodes number of a tetrahedron must be 4 !!")
    if has_attr != 1:
        raise ValueError("You must specify region attribute to elements.")
    table = np.array(tok[3:3 + ne * 6], dtype=float).reshape(ne, 6).astype(np.int64)
    if not np.array_equal(table[:, 0], np.arange(1, ne + 1)):
        raise ValueError("Element ID must be sequence number from 1!!")
    elements = table[:, 1:5] - 1
    attributes = table[:, 5].copy()

    tok = tokens(".neigh")
    ne_n, per_tet = int(tok[0]), int(tok[1])
    if ne_n != ne:
        raise ValueError(f"Element number in .neigh ({ne_n}) differs from "
                         f".ele ({ne}) !!")
    if per_tet != 4:
        raise ValueError("Nodes number of a tetrahedron must be 4 !!")
    table = np.array(tok[2:2 + ne * 5], dtype=np.int64).reshape(ne, 5)
    if not np.array_equal(table[:, 0], np.arange(1, ne + 1)):
        raise ValueError("Element ID must be sequence number from 1!!")
    neighbors = np.where(table[:, 1:5] > 0, table[:, 1:5] - 1, -1)

    tok = tokens(".face")
    nf, n_mark = int(tok[0]), int(tok[1])
    if n_mark != 1:
        raise ValueError("Boundary marker of face must be one.")
    table = np.array(tok[2:2 + nf * 5], dtype=np.int64).reshape(nf, 5)

    return {"nodes": nodes, "elements": elements, "attributes": attributes,
            "neighbors": neighbors, "faces": table[:, 1:4] - 1,
            "face_markers": table[:, 4].copy()}


def read_resistivity_attr(params):
    """
    Read resistivity_attr.dat.

    params: FILE (str), USE_ADDITIONAL_FIXED_REGION (bool; corresponds to the
    C++ compile flag _ADDITIONAL_FIXED_AREA).

    Returns a dict (lengths in km, as in the file):
      regions          [{attr, resistivity, ndiv, fix}, ...]  (first = air)
      sphere_center_km [x, y, z]
      rotation_deg     float
      spheres          [{radius_km, max_length_km,
                         oblateness_horizontal, oblateness}, ...]
      sites            [{location_km, circles: [(radius_km, length_km)]}]
      fixed_region     None or dict
    """
    ts = TokenStream(params.get("FILE", "resistivity_attr.dat"))
    n_res = ts.integer()
    if n_res < 1:
        raise ValueError("Number of different resisitivities must be >= 1 !!")
    regions = []
    for _ in range(n_res):
        attr, rho = ts.integer(), ts.real()
        ndiv, fix = ts.integer(), ts.integer()
        regions.append({"attr": attr, "resistivity": rho,
                        "ndiv": ndiv, "fix": fix > 0})
    data = {"regions": regions,
            "sphere_center_km": [ts.real(), ts.real(), ts.real()],
            "rotation_deg": ts.real()}
    data["spheres"] = [
        {"radius_km": ts.real(), "max_length_km": ts.real(),
         "oblateness_horizontal": ts.real(), "oblateness": ts.real()}
        for _ in range(ts.integer())]
    sites = []
    for _ in range(ts.integer()):
        location = [ts.real(), ts.real(), ts.real()]
        circles = [(ts.real(), ts.real()) for _ in range(ts.integer())]
        sites.append({"location_km": location, "circles": circles})
    data["sites"] = sites
    data["fixed_region"] = None
    if params.get("USE_ADDITIONAL_FIXED_REGION", False) and ts.integer() != 0:
        keys = ("center_x_km", "center_y_km", "center_z_km", "x_length_km",
                "y_length_km", "z_length_km", "rotation_deg",
                "min_depth_surface_km", "max_depth_surface_km", "resistivity")
        data["fixed_region"] = {key: ts.real() for key in keys}
    _check_resistivity(data)
    return data


def read_sediment_layer(params):
    """Read sediment_layer.dat.  params: FILE (str)."""
    ts = TokenStream(params.get("FILE", "sediment_layer.dat"))
    data = {"center_km": [ts.real(), ts.real()], "radius_km": ts.real(),
            "depth_km": ts.real(), "oblateness": ts.real(),
            "rotation_deg": ts.real(), "attr": ts.integer(),
            "resistivity": ts.real()}
    data["attr_pairs"] = [(ts.integer(), ts.integer())
                          for _ in range(ts.integer())]
    return data


def _check_resistivity(data):
    """Consistency checks of the C++ reader."""
    if data["regions"][0]["ndiv"] >= 0:
        raise ValueError("Number of division must be negative for the first "
                         "resistivity data ( the air layer ) !!")
    sph = data["spheres"]
    for i in range(1, len(sph)):
        cur, prev = sph[i], sph[i - 1]
        if cur["radius_km"] < prev["radius_km"]:
            raise ValueError(f"Radius of region {i} is smaller than previous.")
        if cur["max_length_km"] < prev["max_length_km"]:
            raise ValueError(f"Edge length of region {i} is smaller than previous.")
        for key in ("oblateness_horizontal", "oblateness"):
            if not 0 <= cur[key] <= 1:
                raise ValueError(f"{key} must be between 0 and 1.")
            if (cur["radius_km"] * (1.0 - cur[key])
                    < prev["radius_km"] * (1.0 - prev[key])):
                raise ValueError(f"Ellipsoid {i} is inside the previous one "
                                 f"({key}).")
    for site in data["sites"]:
        for prev, cur in zip(site["circles"], site["circles"][1:]):
            if cur[0] < prev[0]:
                raise ValueError("Radius must be specified in ascending order !!")
            if cur[1] < prev[1]:
                raise ValueError("Edge length must increase with radius !!")


# ---------------------------------------------------------------- geometry
def _centroids(mesh):
    xyz = mesh["nodes"][mesh["elements"]]            # (ne,4,3)
    return (xyz[:, 0] + xyz[:, 1] + xyz[:, 2] + xyz[:, 3]) * 0.25


def _air_attributes(resistivity):
    return [r["attr"] for r in resistivity["regions"] if r["ndiv"] < 0]


def _find_face_owner(mesh):
    """First element (and local face) containing each TetGen face."""
    elements, faces = mesh["elements"], mesh["faces"]
    ne, nf = len(elements), len(faces)
    keys = np.vstack((np.sort(elements[:, FACE_NODES].reshape(4 * ne, 3), axis=1),
                      np.sort(faces, axis=1)))
    order = np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))  # stable
    srt = keys[order]
    first = np.ones(len(keys), dtype=bool)
    first[1:] = np.any(srt[1:] != srt[:-1], axis=1)
    group = np.empty(len(keys), dtype=np.int64)
    group[order] = np.cumsum(first) - 1
    owner = order[first][group[4 * ne:]]
    missing = np.flatnonzero(owner >= 4 * ne)
    if missing.size:
        nid = faces[missing[0]] + 1
        raise ValueError(f"Element face having node {nid[0]} {nid[1]} {nid[2]} "
                         "cannot be found !!")
    return owner // 4, owner % 4


def _in_ellipse(x, y, center, radius, oblateness, rotation):
    dx, dy = x - center[0], y - center[1]
    c, s = math.cos(-rotation), math.sin(-rotation)
    u = dx * c - dy * s
    v = dx * s + dy * c
    short = radius * (1.0 - oblateness)
    return (u / radius) ** 2 + (v / short) ** 2 <= 1.0


class _PointBins:
    """Points sorted in x, for fast bounding-box queries."""

    def __init__(self, x, y):
        self.order = np.argsort(x, kind="stable")
        self.x = x[self.order]
        self.y = y[self.order]

    def in_box(self, tx, ty, pad):
        dx = pad * (tx.max() - tx.min()) + 1.0e-9
        dy = pad * (ty.max() - ty.min()) + 1.0e-9
        lo = np.searchsorted(self.x, tx.min() - dx, "left")
        hi = np.searchsorted(self.x, tx.max() + dx, "right")
        keep = ((self.y[lo:hi] >= ty.min() - dy)
                & (self.y[lo:hi] <= ty.max() + dy))
        return self.order[lo:hi][keep]


# ---------------------------------------------------------------- sediment
def include_sediment(data):
    """
    Assign the sediment attribute to elements below the given interfaces.

    data: mesh, resistivity, sediment.
    Returns {mesh, resistivity, elements_changed}; the inputs are not modified.
    """
    mesh, resistivity, sed = data["mesh"], data["resistivity"], data["sediment"]
    nodes, attr, faces = mesh["nodes"], mesh["attributes"], mesh["faces"]
    center = (sed["center_km"][0] * KM2M, sed["center_km"][1] * KM2M)
    radius = sed["radius_km"] * KM2M
    depth = sed["depth_km"] * KM2M
    obl = sed["oblateness"]
    rot = sed["rotation_deg"] * DEG2RAD

    elem, local = _find_face_owner(mesh)
    nb = mesh["neighbors"][elem, local]
    pairs = set(map(tuple, sed["attr_pairs"]))
    pairs |= {(b, a) for a, b in pairs}
    on_pair = np.array([n >= 0 and (int(attr[e]), int(attr[n])) in pairs
                        for e, n in zip(elem, nb)], dtype=bool)
    tri = nodes[faces]
    gx = (tri[:, 0, 0] + tri[:, 1, 0] + tri[:, 2, 0]) / 3.0
    gy = (tri[:, 0, 1] + tri[:, 1, 1] + tri[:, 2, 1]) / 3.0
    selected = np.flatnonzero(on_pair & _in_ellipse(gx, gy, center, radius,
                                                    obl, rot))

    cen = _centroids(mesh)
    inside = np.flatnonzero(_in_ellipse(cen[:, 0], cen[:, 1], center, radius,
                                        obl, rot))
    bins = _PointBins(cen[inside, 0], cen[inside, 1])
    changed = np.zeros(len(attr), dtype=bool)

    def area(ax, ay, bx, by, cx, cy):
        return 0.5 * np.abs((bx - ax) * (cy - ay) - (by - ay) * (cx - ax))

    for iface in selected:
        (x0, y0, z0), (x1, y1, z1), (x2, y2, z2) = tri[iface]
        cand = inside[bins.in_box(tri[iface, :, 0], tri[iface, :, 1], 1.0e-3)]
        px, py, pz = cen[cand, 0], cen[cand, 1], cen[cand, 2]
        total = area(x0, y0, x1, y1, x2, y2)
        if total == 0.0 or cand.size == 0:
            continue
        a0 = area(px, py, x1, y1, x2, y2) / total
        a1 = area(x0, y0, px, py, x2, y2) / total
        a2 = area(x0, y0, x1, y1, px, py) / total
        dz = pz - (z0 * a0 + z1 * a1 + z2 * a2)
        hit = (np.abs(1.0 - a0 - a1 - a2) <= 1.0e-12) & (dz > 0.0) & (dz < depth)
        changed[cand[hit]] = True

    new_attr = attr.copy()
    new_attr[changed] = sed["attr"]
    new_res = dict(resistivity)
    new_res["regions"] = list(resistivity["regions"]) + [
        {"attr": sed["attr"], "resistivity": sed["resistivity"],
         "ndiv": 0, "fix": True}]
    new_mesh = dict(mesh)
    new_mesh["attributes"] = new_attr
    return {"mesh": new_mesh, "resistivity": new_res,
            "elements_changed": np.flatnonzero(changed)}


# ---------------------------------------------------------------- boundaries
def find_boundary_faces(data):
    """
    Sort the mesh faces into the 6 outer planes and the earth surface.

    data: mesh, resistivity.
    Returns {boundaries: [7 arrays (n,2)], surface_faces: TetGen face indices
    of the earth-surface faces}.
    """
    mesh, resistivity = data["mesh"], data["resistivity"]
    elem, local = _find_face_owner(mesh)
    neighbors = mesh["neighbors"]
    nb = neighbors[elem, local]
    air = np.isin(mesh["attributes"], _air_attributes(resistivity))
    interior = nb >= 0

    kind = np.full(len(elem), -1, dtype=np.int64)
    out_elem, out_face = elem.copy(), local.copy()

    from_land = interior & ~air[elem] & air[nb]
    from_air = interior & air[elem] & ~air[nb]
    kind[from_land | from_air] = EARTH_SURFACE
    idx = np.flatnonzero(from_air)
    match = neighbors[nb[idx]] == elem[idx, None]
    if not np.all(match.any(axis=1)):
        raise ValueError("Face ID of neighboor element cannot be found.")
    out_elem[idx] = nb[idx]
    out_face[idx] = np.argmax(match, axis=1)

    ext = np.flatnonzero(~interior)
    xyz = mesh["nodes"][mesh["faces"][ext]]          # (n,3,3)
    flat = ((np.abs(xyz[:, 0] - xyz[:, 1]) < 1.0e-9)
            & (np.abs(xyz[:, 0] - xyz[:, 2]) < 1.0e-9))
    if not np.all(flat.any(axis=1)):
        bad = ext[np.flatnonzero(~flat.any(axis=1))[0]]
        raise ValueError(f"Face {bad} is not on the boundary plane !!")
    axis = np.argmax(flat, axis=1)                   # x first, then y, z
    positive = xyz[np.arange(len(ext)), 0, axis] > 0
    kind[ext] = 2 * axis + positive

    boundaries = []
    for btype in range(7):
        sel = kind == btype
        boundaries.append(np.column_stack((out_elem[sel], out_face[sel])))
    return {"boundaries": boundaries,
            "surface_faces": np.flatnonzero(kind == EARTH_SURFACE)}


# ---------------------------------------------------- additional fixed region
def apply_fixed_region(data):
    """
    Fix the resistivity in a box below the earth surface (C++ flag
    _ADDITIONAL_FIXED_AREA).

    data: mesh, resistivity (with fixed_region), surface_faces.
    Returns {mesh, resistivity, faces_above}.
    """
    mesh, resistivity = data["mesh"], data["resistivity"]
    reg = resistivity["fixed_region"]
    nodes, faces, attr = mesh["nodes"], mesh["faces"], mesh["attributes"]
    cx, cy, cz = (reg[k] * KM2M for k in
                  ("center_x_km", "center_y_km", "center_z_km"))
    lx, ly, lz = (reg[k] * KM2M for k in
                  ("x_length_km", "y_length_km", "z_length_km"))
    zmin = reg["min_depth_surface_km"] * KM2M
    zmax = reg["max_depth_surface_km"] * KM2M
    rot = reg["rotation_deg"] * DEG2RAD

    surf = data["surface_faces"]
    tri = nodes[faces[surf]]
    g = (tri[:, 0] + tri[:, 1] + tri[:, 2]) / 3.0
    dx, dy = g[:, 0] - cx, g[:, 1] - cy
    u = dx * math.cos(-rot) - dy * math.sin(-rot)
    v = dx * math.sin(-rot) + dy * math.cos(-rot)
    above = surf[(np.abs(u) <= lx) & (np.abs(v) <= ly)
                 & (g[:, 2] >= zmin) & (g[:, 2] <= zmax)]

    cen = _centroids(mesh)
    land = np.flatnonzero(~np.isin(attr, _air_attributes(resistivity)))
    bins = _PointBins(cen[land, 0], cen[land, 1])
    under = np.zeros(len(attr), dtype=bool)

    def outer(ax, ay, bx, by, px, py):
        return (bx - ax) * (py - ay) - (by - ay) * (px - ax)

    for iface in above:
        (x0, y0), (x1, y1), (x2, y2) = nodes[faces[iface], :2]
        cand = land[bins.in_box(nodes[faces[iface], 0],
                                nodes[faces[iface], 1], 1.0e-2)]
        det = abs(outer(x0, y0, x1, y1, x2, y2))
        if det == 0.0 or cand.size == 0:
            continue
        px, py = cen[cand, 0], cen[cand, 1]
        total = (np.abs(outer(x0, y0, x1, y1, px, py))
                 + np.abs(outer(x1, y1, x2, y2, px, py))
                 + np.abs(outer(x2, y2, x0, y0, px, py)))
        under[cand[np.abs(total - det) / det < 1.0e-6]] = True

    new_attr_id = max(0, max(r["attr"] for r in resistivity["regions"])) + 1
    new_attr = attr.copy()
    new_attr[under & (np.abs(cen[:, 2] - cz) < lz)] = new_attr_id
    new_mesh = dict(mesh)
    new_mesh["attributes"] = new_attr
    new_res = dict(resistivity)
    new_res["regions"] = list(resistivity["regions"]) + [
        {"attr": new_attr_id, "resistivity": reg["resistivity"],
         "ndiv": -1, "fix": True}]
    return {"mesh": new_mesh, "resistivity": new_res, "faces_above": above}


# ---------------------------------------------------------- resistivity blocks
class _BlockLength:
    """Maximum block edge length as a function of position."""

    def __init__(self, resistivity):
        self.center = [c * KM2M for c in resistivity["sphere_center_km"]]
        self.rot = resistivity["rotation_deg"] * DEG2RAD
        sph = resistivity["spheres"]
        self.radius = [s["radius_km"] * KM2M for s in sph]
        self.length = [s["max_length_km"] * KM2M for s in sph]
        self.obl_h = [s["oblateness_horizontal"] for s in sph]
        self.obl = [s["oblateness"] for s in sph]
        self.n = len(sph)

        sites = [s for s in resistivity["sites"] if s["circles"]]
        width = max((len(s["circles"]) for s in sites), default=0)
        self.site_xyz = np.array([[c * KM2M for c in s["location_km"]]
                                  for s in sites])
        self.site_r = np.full((len(sites), width), -np.inf)
        self.site_l = np.zeros((len(sites), width))
        for i, site in enumerate(sites):
            for j, (rad, lng) in enumerate(site["circles"]):
                self.site_r[i, j] = rad * KM2M
                self.site_l[i, j] = lng * KM2M

    def near_site(self, x, y, z):
        if len(self.site_r) == 0:
            return 1.0e20
        d = np.sqrt((x - self.site_xyz[:, 0]) ** 2
                    + (y - self.site_xyz[:, 1]) ** 2
                    + (z - self.site_xyz[:, 2]) ** 2)
        inner = d <= self.site_r[:, 0]
        best = 1.0e20
        if inner.any():
            best = min(best, float(self.site_l[inner, 0].min()))
        r0, r1 = self.site_r[:, :-1], self.site_r[:, 1:]
        l0, l1 = self.site_l[:, :-1], self.site_l[:, 1:]
        use = (~inner[:, None]) & (d[:, None] <= r1)
        if use.any():
            dd = np.broadcast_to(d[:, None], use.shape)[use]
            # As in the C++ code: every segment with d <= outer radius is
            # evaluated (also extrapolated inwards) and the minimum is taken.
            with np.errstate(divide="ignore", invalid="ignore"):
                val = l0[use] + (dd - r0[use]) / (r1[use] - r0[use]) * (l1[use] - l0[use])
            val = val[~np.isnan(val)]
            if val.size:
                best = min(best, float(val.min()))
        return best

    def _rotated(self, x, y, z):
        dx, dy = x - self.center[0], y - self.center[1]
        c, s = math.cos(-self.rot), math.sin(-self.rot)
        return dx * c - dy * s, dx * s + dy * c, z - self.center[2]

    def inside(self, x, y, z, i):
        u, v, w = self._rotated(x, y, z)
        a = self.radius[i]
        b = a * (1.0 - self.obl_h[i])
        depth = a * (1.0 - self.obl[i])
        return (u / a) ** 2 + (v / b) ** 2 + (w / depth) ** 2 <= 1.0

    def on_ellipsoid(self, ang_h, ang_v, i):
        a = self.radius[i]
        b = a * (1.0 - self.obl_h[i])
        vert = a * (1.0 - self.obl[i])
        eps = 1.0e-9
        if abs(ang_h - PI * 0.5) < eps or abs(ang_h + PI * 0.5) < eps:
            len_h = b
        else:
            const = a * b / float(np.hypot(b, a * math.tan(ang_h)))
            len_h = float(np.hypot(const, const * math.tan(ang_h)))
        if abs(ang_v - PI * 0.5) < eps or abs(ang_v + PI * 0.5) < eps:
            return vert
        const = len_h * vert / float(np.hypot(vert, len_h * math.tan(ang_v)))
        return float(np.hypot(const, const * math.tan(ang_v)))

    def transition(self, x, y, z, i):
        u, v, w = self._rotated(x, y, z)
        ang_h = math.atan2(v, u)
        horiz = float(np.hypot(v, u))
        ang_v = math.atan2(w, horiz)
        dist = float(np.hypot(horiz, w))
        len0 = self.on_ellipsoid(ang_h, ang_v, i - 1)
        len1 = self.on_ellipsoid(ang_h, ang_v, i)
        if dist < len0:
            raise ValueError(f"Point ({x}, {y}, {z}) does't locate in the "
                             f"trasition region {i}")
        return ((dist - len0) / (len1 - len0)
                * (self.length[i] - self.length[i - 1]) + self.length[i - 1])

    def __call__(self, x, y, z):
        length = 1.0e20
        if self.inside(x, y, z, 0):
            length = self.length[0]
        elif not self.inside(x, y, z, self.n - 1):
            length = self.length[self.n - 1]
        else:
            for i in range(1, self.n):
                if self.inside(x, y, z, i):
                    length = self.transition(x, y, z, i)
                    break
        return min(self.near_site(x, y, z), length)


def _sorted_by_axis(elems, cen):
    """Elements sorted along the axis with the largest extent."""
    orders, extents = [], []
    for axis in range(3):
        coord = cen[elems, axis]
        order = np.lexsort((elems, coord))
        orders.append(order)
        extents.append(abs(coord[order[-1]] - coord[order[0]]))
    axis = max(range(3), key=lambda a: (extents[a], a))
    return elems[orders[axis]], extents[axis]


def _split(sorted_elems):
    mid = len(sorted_elems) // 2 + len(sorted_elems) % 2
    return sorted_elems[:mid], sorted_elems[mid:]


def make_resistivity_blocks(data):
    """
    Partition the elements into parameter blocks by recursive bisection.

    data: mesh, resistivity, DIV_ALL (bool, one block per element).
    Returns {elem2block, resistivity, fixed, num_blocks}.
    """
    mesh, resistivity = data["mesh"], data["resistivity"]
    regions = resistivity["regions"]
    attr = mesh["attributes"]
    cen = _centroids(mesh)

    index_of = {}
    for i, region in enumerate(regions):
        index_of.setdefault(region["attr"], i)
    values, inverse = np.unique(attr, return_inverse=True)
    for value in values:
        if int(value) not in index_of:
            raise ValueError(f"Region attribute {value} cannot be found !!")
    region_of = np.array([index_of[int(v)] for v in values])[inverse]

    length_of = _BlockLength(resistivity) if resistivity["spheres"] else None
    elem2block = np.full(len(attr), -1, dtype=np.int64)
    block_rho, block_fix = [], []

    for ires, region in enumerate(regions):
        groups = [np.flatnonzero(region_of == ires)]
        if ires > 0 and region["ndiv"] >= 0:
            if data.get("DIV_ALL", False):
                groups = list(groups[0].reshape(-1, 1))
            else:
                _bisect_fixed_levels(groups, region["ndiv"], cen)
                if length_of is not None:
                    _bisect_to_length(groups, cen, length_of, len(attr))
        for group in groups:
            elem2block[group] = len(block_rho)
            block_rho.append(region["resistivity"])
            block_fix.append(region["fix"])

    return {"elem2block": elem2block,
            "resistivity": np.array(block_rho, dtype=float),
            "fixed": np.array(block_fix, dtype=bool),
            "num_blocks": len(block_rho)}


def _bisect_fixed_levels(groups, ndiv, cen):
    for _ in range(ndiv):
        done = True
        for i in range(len(groups)):
            if len(groups[i]) < 2:
                continue
            groups[i], new = _split(_sorted_by_axis(groups[i], cen)[0])
            groups.append(new)
            done = False
        if done:
            return


def _bisect_to_length(groups, cen, length_of, max_passes):
    finished = [False] * len(groups)
    for _ in range(max_passes):
        all_ok = True
        for i in range(len(groups)):
            if finished[i]:
                continue
            if len(groups[i]) < 2:
                finished[i] = True
                continue
            elems, extent = _sorted_by_axis(groups[i], cen)
            limit = min(length_of(*cen[elems[0]].tolist()),
                        length_of(*cen[elems[-1]].tolist()))
            if extent < limit:
                finished[i] = True
                continue
            all_ok = False
            groups[i], new = _split(elems)
            groups.append(new)
            finished.append(False)
        if all_ok:
            return
    raise RuntimeError("Loop count reach maximum value")


# ------------------------------------------------- topography (TopographicData)
def read_topography(params):
    """
    params: FILE.  Format: n, then n lines 'x[km] y[km] z'.
    Returns {points (n,3)}: x, y converted to m, z left unchanged (as in C++).
    Not used by the converter itself (nor by the C++ program).
    """
    ts = TokenStream(params["FILE"])
    n = ts.integer()
    points = np.array([[ts.real(), ts.real(), ts.real()] for _ in range(n)])
    points = points.reshape(n, 3) * np.array([1000.0, 1000.0, 1.0])
    return {"points": points}


def interpolate_z(data):
    """
    Inverse-distance interpolation of z at one point.

    data: points (n,3), x, y, MAX_DISTANCE [m], MAX_NUM_POINTS.
    Returns {found (bool), z (float or None)}.
    """
    points = data["points"]
    dist = np.hypot(data["x"] - points[:, 0], data["y"] - points[:, 1])
    near = np.flatnonzero((dist <= data["MAX_DISTANCE"]) & (dist < 1.0e12))
    near = near[np.argsort(dist[near], kind="stable")][:data["MAX_NUM_POINTS"]]
    if near.size == 0:
        return {"found": False, "z": None}
    total, weight_sum = 0.0, 0.0
    for d, z in zip(dist[near].tolist(), points[near, 2].tolist()):
        weight = 1.0 / (1.0e-6 + d)
        total += weight * z
        weight_sum += weight
    return {"found": True, "z": total / weight_sum}


# ---------------------------------------------------------------- writers
def write_femtic_mesh(data):
    """data: mesh, boundaries, FILE.  Writes FEMTIC mesh.dat (TETRA)."""
    mesh = data["mesh"]
    nodes, elements = mesh["nodes"], mesh["elements"]

    def chunks():
        yield f"TETRA\n{len(nodes):10d}\n"
        for i, (x, y, z) in enumerate(nodes.tolist()):
            yield f"{i:10d}{x:20.9e}{y:20.9e}{z:20.9e}\n"
        yield f"{len(elements):10d}\n"
        rows = np.hstack((mesh["neighbors"], elements)).tolist()
        for i, row in enumerate(rows):
            yield f"{i:10d}" + "".join(f"{v:10d}" for v in row) + "\n"
        for faces in data["boundaries"]:
            yield f"{len(faces):10d}\n"
            for elem, face in faces.tolist():
                yield f"{elem:10d}{face:10d}\n"

    write_lines(data["FILE"], chunks())
    return {"path": data["FILE"]}


def write_resistivity_block(data):
    """data: blocks, FILE.  Writes resistivity_block_iter0.dat."""
    blocks = data["blocks"]

    def chunks():
        yield f"{len(blocks['elem2block']):10d}{blocks['num_blocks']:10d}\n"
        for i, blk in enumerate(blocks["elem2block"].tolist()):
            yield f"{i:10d}{blk:10d}\n"
        pairs = zip(blocks["resistivity"].tolist(), blocks["fixed"].tolist())
        for i, (rho, fix) in enumerate(pairs):
            yield (f"{i:10d}{rho:15.6e}{1.0e-20:15.6e}{1.0e20:15.6e}"
                   f"{1.0:15.6e}{int(fix):10d}\n")

    write_lines(data["FILE"], chunks())
    return {"path": data["FILE"]}


def write_vtk(data):
    """data: mesh, blocks, FILE.  Writes the legacy VTK check file."""
    mesh, blocks = data["mesh"], data["blocks"]
    nodes, elements = mesh["nodes"], mesh["elements"]
    e2b = blocks["elem2block"]
    ne = len(elements)
    per_block = np.bincount(e2b, minlength=blocks["num_blocks"])

    def chunks():
        yield ("# vtk DataFile Version 2.0\nMeshData\nASCII\n"
               "DATASET UNSTRUCTURED_GRID\n")
        yield f"POINTS {len(nodes)} double\n"
        for x, y, z in nodes.tolist():
            yield f"{x:20.9e}{y:20.9e}{z:20.9e}\n"
        yield f"CELLS {ne} {ne * 5}\n"
        for a, b, c, d in elements.tolist():
            yield f"{4:5d}{a:10d}{b:10d}{c:10d}{d:10d}\n"
        yield f"CELL_TYPES {ne}\n" + f"{10:5d}\n" * ne
        yield f"CELL_DATA {ne}\n"
        yield "SCALARS BlockSerial int\nLOOKUP_TABLE default\n"
        yield from (f"{b:10d}\n" for b in e2b.tolist())
        yield "SCALARS ElemPerBlock int\nLOOKUP_TABLE default\n"
        yield from (f"{n:10d}\n" for n in per_block[e2b].tolist())
        yield "SCALARS Resistivity[Ohm-m] double\nLOOKUP_TABLE default\n"
        yield from (f"{r:20.9e}\n" for r in blocks["resistivity"][e2b].tolist())
        yield "SCALARS ElemSerial int\nLOOKUP_TABLE default\n"
        yield from (f"{i}\n" for i in range(ne))
        yield "SCALARS Fixed int\nLOOKUP_TABLE default\n"
        yield from (f"{int(f):20d}\n" for f in blocks["fixed"][e2b].tolist())
        yield f"POINT_DATA {len(nodes)}\n"
        yield "SCALARS NodeSerial int\nLOOKUP_TABLE default\n"
        yield from (f"{i}\n" for i in range(len(nodes)))

    write_lines(data["FILE"], chunks())
    return {"path": data["FILE"]}


def write_faces_above_region_vtk(data):
    """data: mesh, faces_above, FILE.  Same layout as the C++ output."""
    mesh = data["mesh"]
    nodes, faces = mesh["nodes"], mesh["faces"]
    above = [int(i) for i in data["faces_above"]]
    local = {}
    for iface in above:
        for nid in faces[iface].tolist():
            local.setdefault(nid, len(local))
    ne = len(mesh["elements"])

    def chunks():
        yield ("# vtk DataFile Version 2.0\nFaceData\nASCII\n"
               "DATASET UNSTRUCTURED_GRID\n")
        yield f"POINTS {len(local)} double\n"
        for nid in local:
            x, y, z = nodes[nid].tolist()
            yield f"{x:20.9e}{y:20.9e}{z:20.9e}\n"
        yield f"CELLS {len(above)} {len(above) * 4}\n"
        for iface in above:
            yield (f"{3:5d}" + "".join(f"{local[n]:10d}"
                                       for n in faces[iface].tolist()) + "\n")
        # The C++ code writes the ELEMENT count here (see README, known issues)
        yield f"CELL_TYPES {ne}\n" + f"{5:5d}\n" * ne
        yield f"CELL_DATA {ne}\nSCALARS FaceIndex int\nLOOKUP_TABLE default\n"
        yield from (f"{i}\n" for i in above)
        yield (f"POINT_DATA {len(nodes)}\nSCALARS NodeID int\n"
               "LOOKUP_TABLE default\n")
        yield from (f"{nid + 1}\n" for nid in local)

    write_lines(data["FILE"], chunks())
    return {"path": data["FILE"]}


# ---------------------------------------------------------------- driver
def tetgen_to_femtic(params):
    """
    Complete conversion (the C++ program 'TetGen2Femtic').

    params (all optional except ROOT_NAME or MESH):
      ROOT_NAME          TetGen root name, e.g. "model.1"
      MESH               mesh dict (instead of reading ROOT_NAME)
      RESISTIVITY        file name or dict   ["resistivity_attr.dat"]
      INCLUDE_SEDIMENT   bool  (-sediment)   [False]
      SEDIMENT           file name or dict   ["sediment_layer.dat"]
      ROTATE             bool  (-rotate)     [False]
      DIV_ALL            bool  (-div_all)    [False]
      USE_ADDITIONAL_FIXED_REGION  bool      [False]
      OUT_DIR            output directory, None = write nothing   ["."]
      VERBOSE            bool                [False]

    Returns {mesh, resistivity, boundaries, blocks, files}.
    """
    verbose = params.get("VERBOSE", False)

    def log(text):
        if verbose:
            print(text)

    use_fixed = params.get("USE_ADDITIONAL_FIXED_REGION", False)
    if "MESH" in params:
        mesh = dict(params["MESH"])
        if params.get("ROTATE", False):
            n = mesh["nodes"]
            mesh["nodes"] = np.column_stack((n[:, 1], -n[:, 0], n[:, 2]))
    else:
        mesh = read_tetgen(params)
    log(f"Nodes {len(mesh['nodes'])}, elements {len(mesh['elements'])}, "
        f"faces {len(mesh['faces'])}")

    resistivity = params.get("RESISTIVITY", "resistivity_attr.dat")
    if isinstance(resistivity, str):
        resistivity = read_resistivity_attr(
            {"FILE": resistivity, "USE_ADDITIONAL_FIXED_REGION": use_fixed})
    else:
        _check_resistivity(resistivity)

    if params.get("INCLUDE_SEDIMENT", False):
        sediment = params.get("SEDIMENT", "sediment_layer.dat")
        if isinstance(sediment, str):
            sediment = read_sediment_layer({"FILE": sediment})
        out = include_sediment({"mesh": mesh, "resistivity": resistivity,
                                "sediment": sediment})
        mesh, resistivity = out["mesh"], out["resistivity"]
        log(f"Sediment elements: {len(out['elements_changed'])}")

    bnd = find_boundary_faces({"mesh": mesh, "resistivity": resistivity})

    out_dir = params.get("OUT_DIR", ".")
    stem = os.path.basename(params.get("ROOT_NAME", "mesh"))
    files = {}

    if use_fixed and resistivity.get("fixed_region"):
        fixed = apply_fixed_region({"mesh": mesh, "resistivity": resistivity,
                                    "surface_faces": bnd["surface_faces"]})
        if out_dir is not None:
            files["faces_vtk"] = write_faces_above_region_vtk(
                {"mesh": mesh, "faces_above": fixed["faces_above"],
                 "FILE": out_path(out_dir, stem + ".faceAboveFixedRegion.vtk")}
            )["path"]
        mesh, resistivity = fixed["mesh"], fixed["resistivity"]

    blocks = make_resistivity_blocks({"mesh": mesh, "resistivity": resistivity,
                                      "DIV_ALL": params.get("DIV_ALL", False)})
    log(f"Resistivity blocks: {blocks['num_blocks']}")

    if out_dir is not None:
        files["mesh"] = write_femtic_mesh(
            {"mesh": mesh, "boundaries": bnd["boundaries"],
             "FILE": out_path(out_dir, "mesh.dat")})["path"]
        files["resistivity_block"] = write_resistivity_block(
            {"blocks": blocks,
             "FILE": out_path(out_dir, "resistivity_block_iter0.dat")})["path"]
        files["vtk"] = write_vtk(
            {"mesh": mesh, "blocks": blocks,
             "FILE": out_path(out_dir, stem + ".femtic.vtk")})["path"]

    return {"mesh": mesh, "resistivity": resistivity,
            "boundaries": bnd["boundaries"], "blocks": blocks, "files": files}


if __name__ == "__main__":
    # ======================================================================
    # USER SECTION
    # ======================================================================
    ROOT_NAME = "model.1"                    # TetGen root name
    RESISTIVITY = "resistivity_attr.dat"
    INCLUDE_SEDIMENT = False
    SEDIMENT = "sediment_layer.dat"
    ROTATE = False                           # rotate model by 90 deg
    DIV_ALL = False                          # one block per element
    USE_ADDITIONAL_FIXED_REGION = False
    OUT_DIR = "."
    VERBOSE = True
    # ======================================================================
    tetgen_to_femtic({
        "ROOT_NAME": ROOT_NAME, "RESISTIVITY": RESISTIVITY,
        "INCLUDE_SEDIMENT": INCLUDE_SEDIMENT, "SEDIMENT": SEDIMENT,
        "ROTATE": ROTATE, "DIV_ALL": DIV_ALL,
        "USE_ADDITIONAL_FIXED_REGION": USE_ADDITIONAL_FIXED_REGION,
        "OUT_DIR": OUT_DIR, "VERBOSE": VERBOSE,
    })
