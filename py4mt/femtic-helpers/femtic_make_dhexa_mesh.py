"""
femtic_make_dhexa_mesh.py - deformed-hexahedral (DHEXA) meshes for FEMTIC
with local refinement and topography / bathymetry.

Python translation of makeDHexaMesh v1.4.2 (C++) by Yoshiya Usui,
MIT License, Copyright (c) 2021; see LICENSE.txt.
Translated: the build of the supplied Makefile (none of the compile flags
_MERGE, _LAYERS, _VERTICAL_LENGTH_CTRL, _TOPO_FUNC, _DEBUG_WRITE).

Provenance
----------
Author : Claude (Anthropic)
Date   : 2026-12-12
Note   : AI-generated code. Review before production use.

Calling convention
------------------
Every public function takes ONE dict and returns ONE dict.
Keys in CAPITALS are user parameters; lower-case keys are data.
Lengths in the parameters are in km (as in meshgen.inp); node coordinates
in the returned mesh are in m.  z is positive downwards.

    result = make_dhexa_mesh({"INPUT_FILE": "meshgen.inp"})

or without input files:

    result = make_dhexa_mesh({
        "X_COORDINATES": [...], "Y_COORDINATES": [...],
        "Z_COORDINATES": [...],          # must contain 0 (and SEA_DEPTH)
        "PARTITIONING_TYPE": 1,          # TYPE: 0 none, 1 horizontal, 2 full
        "CUBOIDS": {"CENTER": (0, 0, 0), "ROTATION": 0.0,
                    "REGIONS": [(15, 15, 3, 0.3)]},     # lx, ly, lz, edge
        "ELLIPSOIDS": {"CENTER": (0, 0, 0), "ROTATION": 0.0,
                       "REGIONS": [(radius, edge, obl_h, obl_earth, obl_air)]},
        "OBS_POINTS": [{"CENTER": (x, y, z),
                        "REGIONS": [(length, edge, oblateness)]}],
        "OBS_LINES": [{"START": (x, y, z), "END": (x, y, z),
                       "LAYERS": [(radius, edge)]}],
        "SEA_DEPTH": 2.0,                # giving it adds a sea layer
        "SEA_RESISTIVITY": 0.25, "THRE_SEA_DEPTH": 0.1,
        "INITIAL_RESISTIVITY": 100.0, "AIR_RESISTIVITY": 1.0e10,
        "LEVEL_LIMIT_PARAM_CELL": 100, "STRUCTURE_2D": False,
        "ANOMALIES": [(x0, x1, y0, y1, z0, z1, rho, fix)],
        "TOPO": {"FILE": "topo.xyz",     # or "POINTS": array (n, 3)
                 "MAX_NUM_POINTS": 3, "MAX_DISTANCE": 6.0, "EPS": 0.001},
    })

Explicit keys override the values read from INPUT_FILE.
Run as a script: edit the USER SECTION at the bottom.
"""

import math
import os
import re
from array import array

import numpy as np

from femtic_mesh_common import TokenStream, out_path, write_lines

KM2M = 1000.0
PI = 3.14159265359                  # constant used by the C++ code
DEG2RAD = PI / 180.0
EPS_DEPTH = 1.0e-9
BIG = 1.0e20
NO_PARTITIONING, HORIZONTAL_ONLY, FULL_PARTITIONING = 0, 1, 2
LAND, SEA, AIR = 0, 1, 2

# ---------------------------------------------------------------------------
# Splitting tables (node numbering of the 3x3x3 or 3x3x2 lattice)
# FINE[f] : neighbour on face f is already split
#           (lattice node, neighbour slot, node of that neighbour)
# SAME[f] : neighbour on face f has the same level; look at ITS finer
#           neighbours on face g
#           (g, neighbour slot, lattice node, node of that element)
# ---------------------------------------------------------------------------
FINE_FULL = (
    ((3, 0, 2), (9, 0, 5), (12, 0, 6), (15, 1, 6), (21, 2, 6)),
    ((5, 0, 3), (11, 0, 4), (14, 0, 7), (17, 1, 7), (23, 2, 7)),
    ((1, 0, 2), (9, 0, 7), (10, 0, 6), (11, 1, 6), (19, 2, 6)),
    ((7, 0, 1), (15, 0, 4), (16, 0, 5), (17, 1, 5), (25, 2, 5)),
    ((1, 0, 5), (3, 0, 7), (4, 0, 6), (5, 1, 6), (7, 2, 6)),
    ((19, 0, 1), (21, 0, 3), (22, 0, 2), (23, 1, 2), (25, 2, 2)))
SAME_FULL = (
    ((2, 1, 9, 6), (3, 1, 15, 5), (4, 1, 3, 6), (5, 1, 21, 2)),
    ((2, 0, 11, 7), (3, 0, 17, 4), (4, 0, 5, 7), (5, 0, 23, 3)),
    ((4, 2, 1, 6), (5, 2, 19, 2)),
    ((4, 0, 7, 5), (5, 0, 25, 1)),
    (), ())
FINE_HOR = (
    ((3, 0, 2), (12, 0, 6)),
    ((5, 0, 3), (14, 0, 7)),
    ((1, 0, 2), (10, 0, 6)),
    ((7, 0, 1), (16, 0, 5)),
    ((1, 0, 5), (3, 0, 7), (4, 0, 6), (5, 1, 6), (7, 2, 6)),
    ((10, 0, 1), (12, 0, 3), (13, 0, 2), (14, 1, 2), (16, 2, 2)))
SAME_HOR = (
    ((4, 3, 3, 5), (5, 3, 12, 1)),
    ((4, 0, 5, 7), (5, 0, 14, 3)),
    ((4, 3, 1, 7), (5, 3, 10, 3)),
    ((4, 0, 7, 5), (5, 0, 16, 1)),
    (), ())
CHILD_PATTERN = (0, 1, 4, 3, 9, 10, 13, 12)
# Children lying on the boundary planes x-, x+, y-, y+, z-, z+
BOUNDARY_FULL = ((0, 2, 4, 6), (1, 3, 5, 7), (0, 1, 4, 5),
                 (2, 3, 6, 7), (0, 1, 2, 3), (4, 5, 6, 7))
BOUNDARY_HOR = ((0, 2), (1, 3), (0, 1), (2, 3), (0, 1, 2, 3), (0, 1, 2, 3))


def _cdiv(a, b):
    """a / b with IEEE behaviour for b == 0 (as in C++)."""
    if b != 0.0:
        return a / b
    if a == 0.0 or a != a:
        return math.nan
    return math.copysign(math.inf, a) * math.copysign(1.0, b)


def _cmin(a, b):
    """std::min on numpy arrays or scalars (keeps a unless b < a)."""
    return np.where(b < a, b, a)


# ===========================================================================
# Input files
# ===========================================================================
def _read_region_block(text, keyword, numbers_per_region):
    """Emulates the line-wise search for ELLIPSOIDS / CUBOIDS."""
    token = re.compile(r"\S+")
    pos = 0
    found = None
    while pos < len(text):
        end = text.find("\n", pos)
        end = len(text) if end < 0 else end
        line = text[pos:end]
        pos = end + 1
        if keyword in line:
            def next_word():
                nonlocal pos
                match = token.search(text, pos)
                if match is None:
                    raise ValueError(f"Unexpected end of file after {keyword}")
                pos = match.end()
                return match.group()

            center = tuple(float(next_word()) for _ in range(3))
            rotation = float(next_word())
            number = int(next_word())
            if number < 0:
                raise ValueError(f"Number of {keyword} is less than 0")
            regions = [tuple(float(next_word())
                             for _ in range(numbers_per_region))
                       for _ in range(number)]
            found = {"CENTER": center, "ROTATION": rotation,
                     "REGIONS": regions}
            if number == 0:
                break
        elif "END" in line:
            break
    return found


def read_meshgen_inp(params):
    """
    params: {"FILE": path to meshgen.inp}
    Returns a dict with the parameter keys of make_dhexa_mesh.
    """
    path = params["FILE"]
    ts = TokenStream(path)
    with open(path, "r", encoding="utf-8-sig", errors="replace") as handle:
        text = handle.read()
    out = {}
    for keyword, size, key in (("ELLIPSOIDS", 5, "ELLIPSOIDS"),
                               ("CUBOIDS", 4, "CUBOIDS")):
        block = _read_region_block(text, keyword, size)
        if block is not None:
            out[key] = block

    def once(key):
        if key in out:
            raise ValueError(f"{key} has already been read")

    num = None
    while ts.pos < len(ts.tokens):
        word = ts.word()
        if word == "DIVISION_NUMBERS":
            if num is not None:
                raise ValueError("DIVISION_NUMBERS has already been read")
            num = [ts.integer(), ts.integer(), ts.integer()]
        elif word in ("X_COORDINATES", "Y_COORDINATES", "Z_COORDINATES"):
            once(word)
            if num is None:
                raise ValueError(f"DIVISION_NUMBERS must precede {word}")
            count = num["XYZ".index(word[0])] + 1
            out[word] = [ts.real() for _ in range(count)]
        elif word in ("INITIAL_RESISTIVITY", "AIR_RESISTIVITY",
                      "SEA_RESISTIVITY", "SEA_DEPTH"):
            once(word)
            out[word] = ts.real()
        elif word == "TOPO":
            name = ts.word()
            if not os.path.isabs(name):
                name = os.path.join(os.path.dirname(path), name)
            out["TOPO"] = {"FILE": name, "MAX_NUM_POINTS": ts.integer(),
                           "MAX_DISTANCE": ts.real(), "EPS": ts.real()}
        elif word == "ANOMALIES":
            once(word)
            out[word] = []
            for _ in range(ts.integer()):
                values = [ts.real() for _ in range(7)]
                out[word].append(tuple(values) + (ts.integer() == 1,))
        elif word == "LEVEL_LIMIT_PARAM_CELL":
            out[word] = ts.integer()
        elif word == "TYPE":
            out["PARTITIONING_TYPE"] = ts.integer()
        elif word == "THRE_SEA_DEPTH":
            out[word] = ts.real()
        elif word == "2D_STRUCTURE":
            out["STRUCTURE_2D"] = True
        elif word == "END":
            break
    return out


def read_obs_site(params):
    """
    params: {"FILE": path to obs_site.dat}
    Returns {"OBS_POINTS": [...], "OBS_LINES": [...]}.
    """
    ts = TokenStream(params["FILE"])
    points, lines = [], []
    for _ in range(ts.integer()):
        center = (ts.real(), ts.real(), ts.real())
        regions = [(ts.real(), ts.real(), ts.real())
                   for _ in range(ts.integer())]
        points.append({"CENTER": center, "REGIONS": regions})
    # The line section may be missing (as in the author's example): the C++
    # extraction then fails and the count stays 0.
    num_lines = ts.integer() if ts.pos < len(ts.tokens) else 0
    for _ in range(num_lines):
        start = (ts.real(), ts.real(), ts.real())
        end = (ts.real(), ts.real(), ts.real())
        layers = [(ts.real(), ts.real()) for _ in range(ts.integer())]
        lines.append({"START": start, "END": end, "LAYERS": layers})
    return {"OBS_POINTS": points, "OBS_LINES": lines}


def _check_increasing(rows, columns, what):
    for i in range(1, len(rows)):
        for c in columns:
            if rows[i][c] < rows[i - 1][c]:
                raise ValueError(f"{what}: region {i} is smaller than the "
                                 "previous one")


# ===========================================================================
# Upper limit of the edge length
# ===========================================================================
class _EdgeLimit:
    """Ellipsoids, cuboids, observation points and lines."""

    def __init__(self, ellipsoids, cuboids, points, lines):
        self.ell = self._prepare(ellipsoids, 5, "ELLIPSOIDS")
        self.cub = self._prepare(cuboids, 4, "CUBOIDS")
        self.points = points or []
        self.lines = lines or []
        if self.cub:
            _check_increasing(self.cub[3], (0, 1, 2, 3), "CUBOIDS")
        if self.ell:
            regions = self.ell[3]
            _check_increasing(regions, (0, 1), "ELLIPSOIDS")
            for i in range(1, len(regions)):
                r, q = regions[i], regions[i - 1]
                if not 0.0 <= r[2] <= 1.0 or r[3] >= 1.0 or r[4] >= 1.0:
                    raise ValueError("ELLIPSOIDS: oblateness out of range")
                if (r[0] * (1.0 - r[3]) < q[0] * (1.0 - q[3])
                        or r[0] * (1.0 - r[4]) < q[0] * (1.0 - q[4])):
                    raise ValueError("ELLIPSOIDS: depth decreases outwards")
        for site in self.points:
            if not site["REGIONS"]:
                raise ValueError("Observation point without regions")
            _check_increasing(site["REGIONS"], (0, 1), "Observation point")
            if any(r[2] >= 1.0 for r in site["REGIONS"]):
                raise ValueError("Oblateness must be smaller than 1")
        for line in self.lines:
            if not line["LAYERS"]:
                raise ValueError("Observation line without layers")
            _check_increasing(line["LAYERS"], (0, 1), "Observation line")

    @staticmethod
    def _prepare(block, size, what):
        if not block or not block["REGIONS"]:
            return None
        angle = block.get("ROTATION", 0.0) * DEG2RAD
        regions = [tuple(float(v) for v in r) for r in block["REGIONS"]]
        if any(len(r) != size for r in regions):
            raise ValueError(f"{what}: each region needs {size} numbers")
        return (tuple(block["CENTER"]), math.cos(-angle), math.sin(-angle),
                regions)

    @staticmethod
    def _rotate(block, x, y, z):
        center, c, s, _ = block
        dx = x - center[0]
        dy = y - center[1]
        return dx * c - dy * s, dx * s + dy * c, z - center[2]

    def __call__(self, x, y, z):
        """Upper limit at the points (arrays x, y, z)."""
        ell = self._ellipsoids(x, y, z)
        cub = self._cuboids(x, y, z)
        limit = _cmin(ell, cub)
        return _cmin(limit, self._sites(x, y, z))

    def _cuboids(self, x, y, z):
        value = np.full(x.size, BIG)
        if not self.cub:
            return value
        vx, vy, vz = self._rotate(self.cub, x, y, z)
        for lx, ly, lz, edge in reversed(self.cub[3]):
            inside = ((np.abs(vx) <= 0.5 * lx) & (np.abs(vy) <= 0.5 * ly)
                      & (np.abs(vz) <= 0.5 * lz))
            value[inside] = min(edge, BIG)
        return value

    def _ellipsoids(self, x, y, z):
        value = np.full(x.size, BIG)
        if not self.ell:
            return value
        vx, vy, vz = self._rotate(self.ell, x, y, z)
        regions = self.ell[3]
        free = np.ones(x.size, dtype=bool)
        for i, (radius, edge, obl_h, obl_e, obl_a) in enumerate(regions):
            short = radius * (1.0 - obl_h)
            depth = np.where(vz < 0, radius * (1.0 - obl_a),
                             radius * (1.0 - obl_e))
            a = vx / radius
            b = vy / short
            c = vz / depth
            inside = free & (a * a + b * b + c * c <= 1.0)
            free &= ~inside
            if i == 0:
                value[inside] = min(edge, BIG)
                continue
            for k in np.flatnonzero(inside).tolist():
                t = self._transition(float(vx[k]), float(vy[k]),
                                     float(vz[k]), i)
                value[k] = BIG if BIG < t else t
        return value

    def _transition(self, vx, vy, vz, i):
        regions = self.ell[3]
        kind = 4 if vz < 0 else 3
        angle_h = math.atan2(vy, vx)
        length_h = float(np.hypot(vy, vx))
        angle_v = math.atan2(vz, length_h)
        length = float(np.hypot(length_h, vz))
        lengths = []
        for j in (i - 1, i):
            long_axis = regions[j][0]
            short_axis = long_axis * (1.0 - regions[j][2])
            vertical = long_axis * (1.0 - regions[j][kind])
            if (abs(angle_h - PI * 0.5) < 1.0e-9
                    or abs(angle_h + PI * 0.5) < 1.0e-9):
                on_h = short_axis
            else:
                const = long_axis * short_axis / float(
                    np.hypot(short_axis, long_axis * math.tan(angle_h)))
                on_h = float(np.hypot(const, const * math.tan(angle_h)))
            if (abs(angle_v - PI * 0.5) < 1.0e-9
                    or abs(angle_v + PI * 0.5) < 1.0e-9):
                lengths.append(vertical)
            else:
                const = on_h * vertical / float(
                    np.hypot(vertical, on_h * math.tan(angle_v)))
                lengths.append(float(np.hypot(const,
                                              const * math.tan(angle_v))))
        length0, length1 = lengths
        if length < length0:
            length = length0
        if length > length1:
            length = length1
        factor = _cdiv(length - length0, length1 - length0)
        return factor * (regions[i][1] - regions[i - 1][1]) + regions[i - 1][1]

    def _sites(self, x, y, z):
        best = np.full(x.size, BIG)
        for site in self.points:
            px, py, pz = site["CENTER"]
            ax = np.abs(x - px)
            ay = np.abs(y - py)
            az = np.abs(z - pz)
            value = np.full(x.size, BIG)
            for length, edge, obl in reversed(site["REGIONS"]):
                half = 0.5 * length
                inside = ((ax <= half) & (ay <= half)
                          & (az <= half * (1.0 - obl)))
                value[inside] = min(edge, BIG)
            best = _cmin(best, value)
        for line in self.lines:
            best = _cmin(best, self._line(line, x, y, z))
        return best

    @staticmethod
    def _line(line, x, y, z):
        """ObservationLine::calcMaximumHorizontalLength, vectorised."""
        radius = [float(r) for r, _ in line["LAYERS"]]
        edges = [float(e) for _, e in line["LAYERS"]]
        ends = [line["START"], line["END"]]
        value = np.full(x.size, BIG)

        def shells(dist, alive):
            for i in range(len(radius) - 1, 0, -1):
                alive = alive & (dist <= radius[i])
                if not alive.any():
                    break
                with np.errstate(divide="ignore", invalid="ignore"):
                    interp = edges[i - 1] + (
                        (dist[alive] - radius[i - 1])
                        / np.float64(radius[i] - radius[i - 1])
                        * (edges[i] - edges[i - 1]))
                value[alive] = interp

        open_points = np.ones(x.size, dtype=bool)
        for px, py, pz in ends:
            vx, vy, vz = x - px, y - py, z - pz
            dist = np.sqrt(vx * vx + vy * vy + vz * vz)
            near = open_points & (dist <= radius[0])
            value[near] = _cmin(edges[0], value[near])
            open_points &= ~near            # C++ 'break' of the end-point loop
            shells(dist, open_points.copy())

        (x0, y0, z0), (x1, y1, z1) = ends
        ex, ey, ez = x1 - x0, y1 - y0, z1 - z0
        length = math.sqrt(ex * ex + ey * ey + ez * ez)
        with np.errstate(divide="ignore", invalid="ignore"):
            along = ((x - x0) * ex + (y - y0) * ey + (z - z0) * ez) / length
            within = (along >= 0.0) & (along <= length)
            qx = x - x0 - along / length * ex
            qy = y - y0 - along / length * ey
            qz = z - z0 - along / length * ez
        dist = np.sqrt(qx * qx + qy * qy + qz * qz)
        near = within & (dist <= radius[0])
        value[near] = _cmin(edges[0], value[near])
        shells(dist, within & ~near)
        return value


# ===========================================================================
# Topography
# ===========================================================================
_NUMBER = re.compile(r"\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)")


def _parse_xyz_line(line):
    """'iss >> x >> y >> z': a failed extraction leaves 0."""
    values = [0.0, 0.0, 0.0]
    pos = 0
    for k in range(3):
        match = _NUMBER.match(line, pos)
        if match is None:
            break
        values[k] = float(match.group(1))
        pos = match.end()
    return values


class _Topography:
    def __init__(self, spec, box):
        self.max_num = int(spec["MAX_NUM_POINTS"])
        self.max_dist = float(spec["MAX_DISTANCE"])
        self.eps = float(spec["EPS"])
        if self.max_num < 1:
            raise ValueError("MAX_NUM_POINTS must be at least 1")
        if spec.get("POINTS") is not None:
            data = np.asarray(spec["POINTS"], dtype=float).reshape(-1, 3)
        else:
            with open(spec["FILE"], "r", errors="replace") as handle:
                lines = handle.read().split("\n")
            if lines and lines[-1] == "":
                lines.pop()
            data = np.array([_parse_xyz_line(s) for s in lines],
                            dtype=float).reshape(-1, 3)
        xmin, xmax, ymin, ymax = box
        d = self.max_dist
        keep = ~((data[:, 0] < xmin - d) | (data[:, 0] > xmax + d)
                 | (data[:, 1] < ymin - d) | (data[:, 1] > ymax + d))
        data = data[keep]
        if data.shape[0] == 0:
            raise ValueError("No topography data inside the model area")
        self.x, self.y, self.z = data[:, 0], data[:, 1], data[:, 2]
        # square bins not smaller than the search radius
        self.cell = max(self.max_dist * (1.0 + 1.0e-9), 1.0e-6)
        self.bins = {}
        keys = np.floor(data[:, :2] / self.cell).astype(np.int64)
        for i, key in enumerate(map(tuple, keys.tolist())):
            self.bins.setdefault(key, []).append(i)
        self.order_x = np.argsort(self.x, kind="stable")
        self.sorted_x = self.x[self.order_x]

    def interpolate(self, x, y):
        """Inverse-distance weighting of the nearest points."""
        ix = math.floor(x / self.cell)
        iy = math.floor(y / self.cell)
        cand = []
        for i in (ix - 1, ix, ix + 1):
            for j in (iy - 1, iy, iy + 1):
                cand.extend(self.bins.get((i, j), ()))
        if cand:
            cand = np.sort(np.array(cand))
            dist = np.hypot(self.x[cand] - x, self.y[cand] - y)
            ok = (dist <= self.max_dist) & (dist < 1.0e12)
            if ok.any():
                dist, cand = dist[ok], cand[ok]
                order = np.argsort(dist, kind="stable")[:self.max_num]
                total = weights = 0.0
                for d, z in zip(dist[order].tolist(),
                                self.z[cand[order]].tolist()):
                    w = 1.0 / (self.eps + d)
                    total += w * z
                    weights += w
                return total / weights
        dist = np.hypot(self.x - x, self.y - y)
        nearest = int(np.argmin(dist))
        return float(self.z[nearest])

    def average(self, xmin, xmax, ymin, ymax):
        """Mean z of the points inside a rectangle."""
        i0 = np.searchsorted(self.sorted_x, xmin, side="left")
        i1 = np.searchsorted(self.sorted_x, xmax, side="right")
        idx = self.order_x[i0:i1]
        idx = idx[(self.y[idx] >= ymin) & (self.y[idx] <= ymax)]
        if idx.size == 0:
            return self.interpolate(0.5 * (xmin + xmax), 0.5 * (ymin + ymax))
        idx = np.sort(idx)
        return float(np.cumsum(self.z[idx])[-1]) / idx.size


# ===========================================================================
# Mesh
# ===========================================================================
class _Mesh:
    """Element and node storage (flat typed arrays, coordinates in km)."""

    def __init__(self, p):
        self.ptype = int(p["PARTITIONING_TYPE"])
        if self.ptype not in (0, 1, 2):
            raise ValueError(f"Wrong type of partitioning: {self.ptype}")
        self.nchild = 8 if self.ptype == FULL_PARTITIONING else 4
        self.include_sea = p.get("SEA_DEPTH") is not None
        self.sea_depth = float(p["SEA_DEPTH"]) if self.include_sea else None
        self.min_sea_depth = float(p["THRE_SEA_DEPTH"])
        self.rho_init = float(p["INITIAL_RESISTIVITY"])
        self.rho_air = float(p["AIR_RESISTIVITY"])
        self.rho_sea = float(p["SEA_RESISTIVITY"])
        self.is_2d = bool(p["STRUCTURE_2D"])
        self.level_limit = int(p["LEVEL_LIMIT_PARAM_CELL"])
        if self.is_2d and self.level_limit > 0:
            self.level_limit = 0
        self.xc = [float(v) for v in p["X_COORDINATES"]]
        self.yc = [float(v) for v in p["Y_COORDINATES"]]
        self.zc = [float(v) for v in p["Z_COORDINATES"]]
        self._surface_indices()
        self._initial_mesh()

    # -- initial mesh -------------------------------------------------------
    def _surface_indices(self):
        def last_index(value, what):
            found = None
            for iz, z in enumerate(self.zc):
                if abs(z - value) < 1.0e-6:
                    found = iz
            if found is None:
                raise ValueError(f"Z_COORDINATES: {what} (z = {value} km) "
                                 "is not found")
            return found

        if self.include_sea:
            self.iz_sea = last_index(0.0, "the sea surface")
            self.iz_earth = last_index(self.sea_depth, "the sea floor")
        else:
            self.iz_earth = last_index(0.0, "the earth surface")

    def _initial_mesh(self):
        nx, ny, nz = len(self.xc) - 1, len(self.yc) - 1, len(self.zc) - 1
        if min(nx, ny, nz) < 1:
            raise ValueError("At least two coordinates per direction")
        num = nx * ny * nz
        zz, yy, xx = np.meshgrid(self.zc, self.yc, self.xc, indexing="ij")
        self.X = array("d", xx.ravel().tobytes())
        self.Y = array("d", yy.ravel().tobytes())
        self.Z = array("d", zz.ravel().tobytes())
        iz, iy, ix = (a.ravel() for a in np.meshgrid(
            np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij"))
        node0 = iz * (nx + 1) * (ny + 1) + iy * (nx + 1) + ix
        top = np.stack([node0, node0 + 1, node0 + nx + 2, node0 + nx + 1],
                       axis=1)
        nodes = np.concatenate([top, top + (nx + 1) * (ny + 1)], axis=1)
        self.nodes = array("i", nodes.astype(np.int32).tobytes())
        elem = np.arange(num)
        neib = np.full((num, 6, 4), -1, dtype=np.int32)
        neib[:, 0, 0] = np.where(ix == 0, -1, elem - 1)
        neib[:, 1, 0] = np.where(ix == nx - 1, -1, elem + 1)
        neib[:, 2, 0] = np.where(iy == 0, -1, elem - nx)
        neib[:, 3, 0] = np.where(iy == ny - 1, -1, elem + nx)
        neib[:, 4, 0] = np.where(iz == 0, -1, elem - nx * ny)
        neib[:, 5, 0] = np.where(iz == nz - 1, -1, elem + nx * ny)
        self.neib = array("i", neib.tobytes())
        self.lneib = array("b", bytes(6 * num))
        self.level = array("b", bytes(num))
        self.active = bytearray(b"\x01" * num)
        self.parent = array("i", [-1]) * num
        self.child0 = array("i", [-1]) * num

        etype = np.full(num, LAND, dtype=np.int8)
        if self.include_sea:
            etype[iz < self.iz_earth] = SEA
            etype[iz < self.iz_sea] = AIR
        else:
            etype[iz < self.iz_earth] = AIR
        self.etype = array("b", etype.tobytes())

        self.rho = {0: self.rho_air}
        self.fix = {0: 1}
        first = 1
        if self.include_sea:
            self.rho[1] = self.rho_sea
            self.fix[1] = 1
            first = 2
        pcell = np.zeros(num, dtype=np.int32)
        land = etype == LAND
        if self.include_sea:
            pcell[etype == SEA] = 1
        if self.is_2d:
            pcell[land] = (ny * (iz[land] - self.iz_earth) + iy[land]
                           + (2 if self.include_sea else 1))
        else:
            pcell[land] = first + np.arange(int(land.sum()))
        for cell in pcell[land].tolist():
            if cell not in self.rho:
                self.rho[cell] = self.rho_init
                self.fix[cell] = 0
        self.pcell = array("i", pcell.tobytes())

        planes = (ix == 0, ix == nx - 1, iy == 0, iy == ny - 1,
                  iz == 0, iz == nz - 1)
        self.boundary = [set(np.flatnonzero(m).tolist()) for m in planes]
        self.earth = set(np.flatnonzero(iz == self.iz_earth).tolist())
        self.earth_all = set(self.earth)
        self.sea = set()
        if self.include_sea:
            self.sea = set(np.flatnonzero(iz == self.iz_sea).tolist())
        self.sea_all = set(self.sea)

    # -- helpers ------------------------------------------------------------
    def node_array(self):
        return np.frombuffer(self.nodes, dtype=np.int32).reshape(-1, 8)

    def children(self, e):
        c = self.child0[e]
        return range(c, c + self.nchild) if c >= 0 else ()

    def set_initial_anomalies(self, anomalies):
        if not anomalies:
            return
        nodes = self.node_array()
        lo, hi = nodes[:, 0].copy(), nodes[:, 6].copy()
        del nodes
        x = np.frombuffer(self.X, dtype=np.float64)
        y = np.frombuffer(self.Y, dtype=np.float64)
        z = np.frombuffer(self.Z, dtype=np.float64)
        last = np.full(lo.size, -1, dtype=np.int64)
        eps = 1.0e-6
        for i, a in enumerate(anomalies):
            x1, x2, y1, y2, z1, z2, rho = (float(v) for v in a[:7])
            if rho < 0:
                raise ValueError(f"Resistivity of anomaly {i} is negative")
            inside = ((x1 <= x[lo] + eps) & (x2 >= x[hi] - eps)
                      & (y1 <= y[lo] + eps) & (y2 >= y[hi] - eps)
                      & (z1 <= z[lo] + eps) & (z2 >= z[hi] - eps))
            last[inside] = i
        del x, y, z
        for e in np.flatnonzero(last >= 0).tolist():
            a = anomalies[int(last[e])]
            self.rho[self.pcell[e]] = float(a[6])
            self.fix[self.pcell[e]] = 1 if a[7] else 0

    # -- refinement ---------------------------------------------------------
    def partition(self, limit_function, verbose):
        if self.ptype == NO_PARTITIONING:
            return
        limits = np.empty(0)
        for iteration in range(102):
            if iteration > 100:
                raise RuntimeError("Reached max iteration number: 100")
            new = slice(limits.size, len(self.X))
            if new.stop > new.start:
                x, y, z = (np.frombuffer(a, dtype=np.float64)[new].copy()
                           for a in (self.X, self.Y, self.Z))
                limits = np.concatenate([limits, limit_function(x, y, z)])
            count = self._partition_once(limits)
            if verbose:
                print(f"Number of elements partitioned : {count}, Number of "
                      f"nodes : {len(self.X)}, Number of elements : "
                      f"{len(self.level)}")
            if count < 1:
                break

    def _too_long(self, limits):
        """Active elements with an edge longer than allowed at a node."""
        active = np.flatnonzero(np.frombuffer(self.active, dtype=np.uint8))
        found = set()
        for start in range(0, active.size, 200000):
            part = active[start:start + 200000]
            nod = self.node_array()[part]
            xyz = [np.frombuffer(a, dtype=np.float64)[nod]
                   for a in (self.X, self.Y, self.Z)]

            def length(i, j):
                d = [c[:, i] - c[:, j] for c in xyz]
                return np.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])

            upper = limits[nod]
            # horizontal edges at nodes 0..7
            e0, e1, e2, e3 = (length(0, 1), length(2, 3), length(4, 5),
                              length(6, 7))
            e4, e5, e6, e7 = (length(0, 3), length(4, 7), length(1, 2),
                              length(5, 6))
            pairs = ((e0, e4), (e0, e6), (e1, e6), (e1, e4),
                     (e2, e5), (e2, e7), (e3, e7), (e3, e5))
            bad = np.zeros(part.size, dtype=bool)
            for n, (a, b) in enumerate(pairs):
                bad |= np.maximum(a, b) > upper[:, n]
            if self.ptype == FULL_PARTITIONING:
                vertical = (length(0, 4), length(1, 5), length(2, 6),
                            length(3, 7))
                for n in range(8):
                    bad |= vertical[n % 4] > upper[:, n]
            found.update(part[bad].tolist())
        return found

    def _partition_once(self, limits):
        todo = self._too_long(limits)
        horizontal = self.ptype == HORIZONTAL_ONLY
        level, lneib, neib, active = (self.level, self.lneib, self.neib,
                                      self.active)
        # balance rules (least fixed point, so the visiting order is free)
        stack = list(todo)
        while stack:
            e = stack.pop()
            lv = level[e]
            for f in range(6):
                ln = lneib[6 * e + f]
                if lv < ln:
                    continue
                nb = neib[24 * e + 4 * f]
                if nb < 0:
                    continue
                if lv > ln and active[nb] and nb not in todo:
                    todo.add(nb)
                    stack.append(nb)
                if horizontal and f <= 3:
                    continue
                for g in range(6):
                    if g == f or lv <= lneib[6 * nb + g]:
                        continue
                    nn = neib[24 * nb + 4 * g]
                    if nn == e or nn < 0 or not active[nn] or nn in todo:
                        continue
                    todo.add(nn)
                    stack.append(nn)
        total = len(todo)
        counter = 0
        while todo:
            counter += 1
            if counter > 10000:
                raise RuntimeError("Reached max iteration number")
            for e in sorted(todo):
                lv = level[e]
                wait = False
                for f in range(6):
                    nb = neib[24 * e + 4 * f]
                    if nb >= 0 and active[nb] and lv > lneib[6 * e + f]:
                        wait = True
                        break
                if not wait:
                    self._split(e)
                    todo.discard(e)
        return total

    def _split(self, e):
        full = self.ptype == FULL_PARTITIONING
        nodes, neib, lneib, level = (self.nodes, self.neib, self.lneib,
                                     self.level)
        first = len(level)
        self.active[e] = 0
        self.child0[e] = first
        p_nodes = nodes[8 * e:8 * e + 8]
        p_neib = neib[24 * e:24 * e + 24]
        p_lneib = lneib[6 * e:6 * e + 6]
        lv = level[e]
        new_level = lv + 1

        lattice = [-1] * (27 if full else 18)
        layer = 18 if full else 9
        for k, j in enumerate((0, 2, 8, 6)):
            lattice[j] = p_nodes[k]
            lattice[layer + j] = p_nodes[4 + k]
        fine = FINE_FULL if full else FINE_HOR
        same = SAME_FULL if full else SAME_HOR
        for f in range(6):
            if p_lneib[f] > lv:
                for target, slot, k in fine[f]:
                    lattice[target] = nodes[8 * p_neib[4 * f + slot] + k]
            elif p_neib[4 * f] >= 0 and same[f]:
                nb = p_neib[4 * f]
                for g, slot, target, k in same[f]:
                    if lneib[6 * nb + g] > lv:
                        other = neib[24 * nb + 4 * g + slot]
                        lattice[target] = nodes[8 * other + k]
        new_nodes = [k for k, n in enumerate(lattice) if n < 0]
        if new_nodes:
            start = len(self.X)
            for store in (self.X, self.Y, self.Z):
                v = [store[n] for n in p_nodes]
                if full:
                    c = self._lattice27(v)
                else:
                    c = self._lattice18(v)
                store.extend([c[k] for k in new_nodes])
            for i, k in enumerate(new_nodes):
                lattice[k] = start + i

        new_nodes_list, new_neib, new_lneib = [], [], []
        for child in range(self.nchild):
            ix, iy, iz = child & 1, (child >> 1) & 1, child >> 2
            me = first + child
            offset = ix + 3 * iy + 9 * iz
            new_nodes_list.extend([lattice[k + offset]
                                   for k in CHILD_PATTERN])
            nb6 = [-1] * 24
            ln6 = list(p_lneib)
            # (outer face, slot among 4 (or 2), internal face, sibling)
            if full:
                links = ((ix, iy + 2 * iz, 1 - ix, me + 1 - 2 * ix),
                         (2 + iy, ix + 2 * iz, 3 - iy, me + 2 - 4 * iy),
                         (4 + iz, ix + 2 * iy, 5 - iz, me + 4 - 8 * iz))
            else:
                links = ((ix, iy, 1 - ix, me + 1 - 2 * ix),
                         (2 + iy, ix, 3 - iy, me + 2 - 4 * iy),
                         (4, ix + 2 * iy, -1, -1),
                         (5, ix + 2 * iy, -1, -1))
            for face, pick, inner, sibling in links:
                num = pick if p_lneib[face] > lv else 0
                other = p_neib[4 * face + num]
                nb6[4 * face] = other
                if other >= 0:
                    back = face ^ 1
                    num = pick if new_level > p_lneib[face] else 0
                    neib[24 * other + 4 * back + num] = me
                    lneib[6 * other + back] = new_level
                if inner >= 0:
                    nb6[4 * inner] = sibling
                    ln6[inner] = new_level
            new_neib.extend(nb6)
            new_lneib.extend(ln6)

        n = self.nchild
        nodes.extend(new_nodes_list)
        neib.extend(new_neib)
        lneib.extend(new_lneib)
        level.extend([new_level] * n)
        self.active.extend(b"\x01" * n)
        self.parent.extend([e] * n)
        self.child0.extend([-1] * n)
        self.etype.extend([self.etype[e]] * n)
        self.pcell.extend([self.pcell[e]] * n)

        table = BOUNDARY_FULL if full else BOUNDARY_HOR
        for plane, offsets in zip(self.boundary, table):
            if e in plane:
                plane.discard(e)
                plane.update([first + o for o in offsets])
        surfaces = [(self.earth, self.earth_all)]
        if self.include_sea:
            surfaces.append((self.sea, self.sea_all))
        for current, everything in surfaces:
            if e in current:
                current.discard(e)
                current.update(range(first, first + 4))
                everything.update(range(first, first + 4))

    @staticmethod
    def _lattice27(v):
        c = [0.0] * 27
        for k, j in enumerate((0, 2, 8, 6)):
            c[j] = v[k]
            c[18 + j] = v[4 + k]
        for base, o in ((0, 0), (18, 4)):
            c[base + 1] = 0.5 * (v[o] + v[o + 1])
            c[base + 3] = 0.5 * (v[o] + v[o + 3])
            c[base + 5] = 0.5 * (v[o + 1] + v[o + 2])
            c[base + 7] = 0.5 * (v[o + 3] + v[o + 2])
            c[base + 4] = 0.5 * (c[base + 1] + c[base + 7])
        for i in range(9, 18):
            c[i] = 0.5 * (c[i - 9] + c[i + 9])
        return c

    @staticmethod
    def _lattice18(v):
        c = [0.0] * 18
        for k, j in enumerate((0, 2, 8, 6)):
            c[j] = v[k]
            c[9 + j] = v[4 + k]
        for base, o in ((0, 0), (9, 4)):
            c[base + 1] = 0.5 * (v[o] + v[o + 1])
            c[base + 3] = 0.5 * (v[o] + v[o + 3])
            c[base + 5] = 0.5 * (v[o + 1] + v[o + 2])
            c[base + 7] = 0.5 * (v[o + 3] + v[o + 2])
            c[base + 4] = 0.5 * (c[base + 1] + c[base + 7])
        return c

    # -- topography ---------------------------------------------------------
    def _columns(self, elements, level, members=None):
        """
        Group the nodes of the given surface elements and of the elements
        above and below them into vertical columns.
        """
        X, Y, nodes, neib = self.X, self.Y, self.nodes, self.neib
        columns, reps, seen, memo, bins = [], [], set(), {}, {}
        cell = 1.0e-3

        def add(e):
            if members is not None:
                members.add(e)
            for n in nodes[8 * e:8 * e + 8]:
                if n in seen:
                    continue
                seen.add(n)
                x, y = X[n], Y[n]
                col = memo.get((x, y))
                if col is None:
                    i, j = math.floor(x / cell), math.floor(y / cell)
                    for a in (i - 1, i, i + 1):
                        for b in (j - 1, j, j + 1):
                            for c in bins.get((a, b), ()):
                                if ((col is None or c < col)
                                        and abs(x - reps[c][0]) < 1.0e-6
                                        and abs(y - reps[c][1]) < 1.0e-6):
                                    col = c
                    if col is None:
                        col = len(columns)
                        columns.append([])
                        reps.append((x, y))
                        bins.setdefault((i, j), []).append(col)
                    memo[(x, y)] = col
                columns[col].append(n)

        for e in elements:
            if self.level[e] != level:
                continue
            add(e)
            for face in (4, 5):
                nxt = neib[24 * e + 4 * face]
                while nxt >= 0 and self.level[nxt] >= level:
                    if self.level[nxt] > level:
                        nxt = self.parent[nxt]
                    add(nxt)
                    nxt = neib[24 * nxt + 4 * face]
        return columns

    def _level_counts(self, level):
        sel = np.frombuffer(self.level, dtype=np.int8) == level
        return np.bincount(self.node_array()[sel].ravel(),
                           minlength=len(self.X)).tolist()

    def _not_surrounded(self, ids, counts, zmin, zmax):
        zs = [self.Z[n] for n in ids if counts[n] != 8]
        if len(zs) > 2:
            return True
        if len(zs) == 2:
            zs.sort()
            return not (abs(zs[0] - zmin) < 1.0e-6
                        and abs(zs[1] - zmax) < 1.0e-6)
        return False

    def _deform_columns(self, columns, level, z_original, z_surface_old,
                        target_of, is_sea, counts):
        Z, X, Y = self.Z, self.X, self.Y
        eps = 1.0e-6
        for ids in columns:
            zs = [Z[n] for n in ids]
            zmin, zmax = min(zs), max(zs)
            if level > 0 and self._not_surrounded(ids, counts, zmin, zmax):
                continue
            for n in ids:
                if abs(z_original[n] - z_surface_old) < eps:
                    break
            else:
                raise RuntimeError("Surface node is not found")
            z_cur = Z[n]
            if level > 0 and (abs(z_cur - zmin) < eps
                              or abs(z_cur - zmax) < eps):
                continue
            target = target_of(X[n], Y[n])
            diff = target - z_cur
            for m in ids:
                z = Z[m]
                if is_sea:
                    if z >= z_cur:
                        factor = (zmax - z) / max(zmax - z_cur, 1.0e-6)
                        Z[m] = z + diff * factor
                    elif z >= 0.0:
                        low = max(zmin, 0.0)
                        factor = (z - low) / max(z_cur - low, 1.0e-6)
                        Z[m] = z + diff * factor
                elif z >= z_cur:
                    Z[m] = z + diff * _cdiv(zmax - z, zmax - z_cur)
                else:
                    Z[m] = z + diff * _cdiv(z - zmin, z_cur - zmin)

    def _interpolate_children(self, level, only=None):
        """Re-interpolate z of the children from their parents."""
        sel = ((np.frombuffer(self.level, dtype=np.int8) == level)
               & (np.frombuffer(self.child0, dtype=np.int32) >= 0))
        parents = np.flatnonzero(sel).tolist()
        del sel
        Z, nodes = self.Z, self.nodes
        full = self.ptype == FULL_PARTITIONING
        lattice = self._lattice27 if full else self._lattice18
        for e in parents:
            if only is not None and e not in only:
                continue
            c = lattice([Z[n] for n in nodes[8 * e:8 * e + 8]])
            for i, child in enumerate(self.children(e)):
                offset = (i & 1) + 3 * ((i >> 1) & 1) + 9 * (i >> 2)
                for k in range(8):
                    Z[nodes[8 * child + k]] = c[CHILD_PATTERN[k] + offset]

    def include_topography(self, topo):
        """Returns data for depth.vtk, or None without topography."""
        if topo is None:
            self._renumber_blocks(set(), {})
            return None
        z_original = self.Z[:]
        max_level = max(self.level)
        if self.include_sea:
            z_old = self.sea_depth
            low = self.min_sea_depth

            def target_of(x, y):
                return max(topo.interpolate(x, y), low)
        else:
            z_old = 0.0

            def target_of(x, y):
                value = topo.interpolate(x, y)
                return 0.0 if value > 0.0 else value

        for level in range(max_level + 1):
            columns = self._columns(sorted(self.earth_all), level)
            columns = [sorted(c) for c in columns]
            counts = self._level_counts(level) if level > 0 else None
            self._deform_columns(columns, level, z_original, z_old,
                                 target_of, self.include_sea, counts)
            for i in range(level, max_level):
                self._interpolate_children(i)

        sea_to_land, land_to_sea, depths = set(), {}, {}
        if self.include_sea:
            sea_to_land = self._select_sea_to_land(topo)
        else:
            land_to_sea, depths = self._select_land_to_sea(topo)
        self._renumber_blocks(sea_to_land, land_to_sea)

        if sea_to_land:
            self._rebuild_earth_surface()
            z_original = self.Z[:]
            for level in range(max_level + 1):
                self._raise_land(topo, level, z_original, max_level)
        return self._surface_data(depths)

    def _raise_land(self, topo, level, z_original, max_level):
        """Deform the cells which changed from sea to land."""
        land_memo = {}

        def all_land_or_air(e):
            result = land_memo.get(e)
            if result is None:
                if self.active[e]:
                    result = self.etype[e] in (LAND, AIR)
                else:
                    result = all(all_land_or_air(c) for c in self.children(e))
                land_memo[e] = result
            return result

        surface = [e for e in sorted(self.sea_all)
                   if self.level[e] == level and all_land_or_air(e)]
        members = set()
        columns = self._columns(surface, level, members)
        sel = np.flatnonzero(
            np.frombuffer(self.level, dtype=np.int8) == level).tolist()
        blocked = set()
        for e in sel:
            if not all_land_or_air(e):
                blocked.update(self.nodes[8 * e:8 * e + 8])
        columns = [sorted(c) for c in columns
                   if not any(n in blocked for n in c)]
        counts = self._level_counts(level) if level > 0 else None
        self._deform_columns(columns, level, z_original, 0.0,
                             topo.interpolate, False, counts)
        for i in range(level, max_level):
            self._interpolate_children(i, members)

    def _average_depth(self, topo, e):
        n0 = self.nodes[8 * e]
        n2 = self.nodes[8 * e + 2]
        return topo.average(self.X[n0], self.X[n2], self.Y[n0], self.Y[n2])

    def _climb(self, nxt, level):
        while nxt >= 0 and self.level[nxt] > level:
            nxt = self.parent[nxt]
        return nxt

    def _select_sea_to_land(self, topo):
        Z, nodes, neib = self.Z, self.nodes, self.neib
        chosen = set()

        def add_with_children(e):
            if self.etype[e] == SEA:
                chosen.add(e)
            for c in self.children(e):
                add_with_children(c)

        for e in sorted(self.earth):
            if any(abs(Z[nodes[8 * e + i]] - self.min_sea_depth) > 1.0e-6
                   for i in range(4)):
                continue
            level = self.level[e]
            nxt = self._climb(neib[24 * e + 16], level)
            while nxt >= 0:
                if self.etype[nxt] == AIR:
                    break
                depth = self._average_depth(topo, nxt)
                if any(Z[nodes[8 * nxt + i]] < depth for i in range(4)):
                    break
                add_with_children(nxt)
                nxt = self._climb(neib[24 * nxt + 16], level)
        # a cell may only become land if the cells below it do
        found = True
        while found:
            found = False
            for e in sorted(chosen):
                for i in range(4):
                    below = neib[24 * e + 20 + i]
                    if below < 0 or below in self.earth:
                        continue
                    if below not in chosen:
                        chosen.discard(e)
                        found = True
        return chosen

    def _flat_top(self, e):
        nodes, Z = self.nodes, self.Z
        if any(abs(Z[nodes[8 * e + i]]) > 1.0e-6 for i in range(4)):
            return False
        c = self.child0[e]
        if c >= 0:
            return all(self._flat_top(c + i) for i in range(4))
        return True

    def _select_land_to_sea(self, topo):
        land_to_sea, depths = {}, {}
        for e in sorted(self.earth_all):
            if not self._flat_top(e):
                continue
            depth = self._average_depth(topo, e)
            if depth < EPS_DEPTH:
                continue
            depths[e] = depth
            self._flood(self.level[e], depth, e, land_to_sea)
        return land_to_sea, depths

    def _flood(self, level, depth, e, land_to_sea):
        Z, nodes, neib = self.Z, self.nodes, self.neib
        while e >= 0:
            if self.etype[e] != LAND:
                break
            top = Z[nodes[8 * e]]
            bottom = Z[nodes[8 * e + 7]]
            if top > depth:
                break
            if depth > bottom:
                land_to_sea.setdefault(e, self.rho_sea)
            else:
                height = abs(bottom - top)
                d1 = _cdiv(depth - top, height)
                d2 = _cdiv(bottom - depth, height)
                if d1 < 0.01:
                    break
                cond = (_cdiv(1.0, self.rho_sea) * d1
                        + _cdiv(1.0, self.rho[self.pcell[e]]) * d2)
                land_to_sea.setdefault(e, _cdiv(1.0, cond))
                break
            nxt = neib[24 * e + 20]
            if nxt < 0 or self.level[nxt] < level:
                break
            if self.level[nxt] > level:
                finer = self.level[nxt]
                for i in range(4):
                    self._flood(finer, depth, neib[24 * e + 20 + i],
                                land_to_sea)
                nxt = self.parent[nxt]
            e = nxt

    def _converted_completely(self, e, land_to_sea):
        if e not in land_to_sea:
            return False
        return all(self._converted_completely(c, land_to_sea)
                   for c in self.children(e))

    def _same_cell_for_children(self, e, cell, land_to_sea):
        if e not in land_to_sea:
            self.pcell[e] = cell
        for c in self.children(e):
            self._same_cell_for_children(c, cell, land_to_sea)

    def _renumber_blocks(self, sea_to_land, land_to_sea):
        """reconstructResisivityDistribution."""
        old_rho, old_fix = self.rho, self.fix
        rho = {0: self.rho_air}
        fix = {0: 1}
        new = 1
        if self.include_sea:
            rho[1] = self.rho_sea
            fix[1] = 1
            new = 2
        else:
            for e in sorted(land_to_sea):
                if self.active[e]:
                    self.pcell[e] = new
                    rho[new] = land_to_sea[e]
                    fix[new] = 1
                    new += 1
        limit = 0 if self.is_2d else self.level_limit
        etype, level, active, pcell = (self.etype, self.level, self.active,
                                       self.pcell)

        def is_candidate(e):
            if etype[e] != LAND:
                return False
            if level[e] > limit:
                return False
            if not active[e] and level[e] != limit:
                return False
            return not self._converted_completely(e, land_to_sea)

        def move(e, cell):
            source = pcell[e]
            pcell[e] = cell
            self._same_cell_for_children(e, cell, land_to_sea)
            if cell not in rho:
                rho[cell] = old_rho.get(source, 0.0)
                fix[cell] = old_fix.get(source, 0)

        if self.is_2d:
            groups = {}
            for e in range(len(level)):
                if is_candidate(e):
                    groups.setdefault(pcell[e], []).append(e)
            for source in sorted(groups):
                members = sorted(groups.pop(source))
                for e in members:
                    move(e, new)
                groups[new] = groups.get(new, []) + members
                new += 1
        else:
            for e in range(len(level)):
                if is_candidate(e):
                    move(e, new)
                    new += 1

        def sea_becomes_land(e):
            if e in sea_to_land:
                pcell[e] = new
                self._same_cell_for_children(e, new, {})
                self._set_type(e, LAND)
                return True
            found = False
            for c in self.children(e):
                if sea_becomes_land(c):
                    found = True
            return found

        if sea_to_land:
            for e in range(len(level)):
                if etype[e] != SEA or level[e] > limit:
                    continue
                if not active[e] and level[e] != limit:
                    continue
                if sea_becomes_land(e):
                    rho[new] = self.rho_init
                    fix[new] = 0
                    new += 1
        self.rho, self.fix = rho, fix

    def _set_type(self, e, kind):
        self.etype[e] = kind
        for c in self.children(e):
            self._set_type(c, kind)

    def _rebuild_earth_surface(self):
        level_etype = np.frombuffer(self.etype, dtype=np.int8)
        above = np.frombuffer(self.neib, dtype=np.int32)[16::24]
        sel = ((np.frombuffer(self.active, dtype=np.uint8) == 1)
               & (level_etype == LAND) & (above >= 0))
        sel &= level_etype[np.maximum(above, 0)] != LAND
        self.earth = set(np.flatnonzero(sel).tolist())
        self.earth_all = set(self.earth)

    def _surface_data(self, depths):
        """Content of depth.vtk."""
        elements = sorted(self.earth)
        quads = np.array([self.nodes[8 * e:8 * e + 4] for e in elements],
                         dtype=np.int64).reshape(-1, 4)
        node_ids, index = np.unique(quads, return_inverse=True)
        points = np.array([[self.X[n], self.Y[n], self.Z[n]]
                           for n in node_ids.tolist()]).reshape(-1, 3)
        sea_depth = None
        if not self.include_sea:
            sea_depth = np.array([depths.get(e, 0.0) for e in elements])
        return {"points_km": points, "quads": index.reshape(-1, 4),
                "node_ids": node_ids,
                "resistivity": np.array([self.rho[self.pcell[e]]
                                         for e in elements]),
                "sea_depth": sea_depth,
                "level": np.array([self.level[e] for e in elements])}

    # -- result -------------------------------------------------------------
    def result(self):
        """Remove the split (inactive) elements and build the output."""
        total = len(self.level)
        act = np.flatnonzero(np.frombuffer(self.active, dtype=np.uint8))
        new_id = np.zeros(total, dtype=np.int64)
        new_id[act] = np.arange(act.size)
        nodes = self.node_array()[act].copy()
        neib = np.frombuffer(self.neib, dtype=np.int32).reshape(-1, 6, 4)[act]
        neib = np.where(neib >= 0, new_id[np.maximum(neib, 0)], neib)
        lneib = np.frombuffer(self.lneib, dtype=np.int8).reshape(-1, 6)[act]
        level = np.frombuffer(self.level, dtype=np.int8)[act].astype(np.int64)
        pcell = np.frombuffer(self.pcell, dtype=np.int32)[act].astype(np.int64)

        finer = lneib > level[:, None]
        count = np.ones((act.size, 6), dtype=np.int64)
        if self.ptype == FULL_PARTITIONING:
            count[finer] = 4
        elif self.ptype == HORIZONTAL_ONLY:
            count[:, :4][finer[:, :4]] = 2
            count[:, 4:][finer[:, 4:]] = 4
        count[neib[:, :, 0] < 0] = 0

        def renumber(elements):
            return np.unique(new_id[np.array(sorted(elements), dtype=np.int64)])

        coords = np.stack([np.frombuffer(a, dtype=np.float64)
                           for a in (self.X, self.Y, self.Z)], axis=1)
        mesh = {"mesh_type": "DHEXA", "nodes": coords * KM2M,
                "elements": nodes.astype(np.int64), "neighbours": neib,
                "num_neighbours": count, "level": level,
                "boundaries": [renumber(s) for s in self.boundary],
                "earth_surface": renumber(self.earth)}

        num_blocks = len(self.rho)
        if pcell.min() < 0 or pcell.max() >= num_blocks:
            raise ValueError("Parameter cell index out of range")
        empty = np.flatnonzero(np.bincount(pcell, minlength=num_blocks) == 0)
        if empty.size:
            raise ValueError(f"Parameter cell {empty[0]} has no element")
        keys = sorted(self.rho)
        model = {"block_of_element": pcell,
                 "resistivity": np.array([self.rho[k] for k in keys]),
                 "fixed": np.array([self.fix.get(i, 0)
                                    for i in range(num_blocks)]),
                 "num_blocks": num_blocks}
        return mesh, model


# ===========================================================================
# Writers
# ===========================================================================
def write_femtic_mesh(params):
    """params: {"mesh": mesh, "FILE": path}.  Returns {"path": path}."""
    mesh = params["mesh"]

    def chunks():
        yield "DHEXA\n"
        nodes = mesh["nodes"]
        yield "%10d\n" % len(nodes)
        for i, (x, y, z) in enumerate(zip(nodes[:, 0].tolist(),
                                          nodes[:, 1].tolist(),
                                          nodes[:, 2].tolist())):
            yield "%10d%20f%20f%20f\n" % (i, x, y, z)
        elements = mesh["elements"]
        yield "%10d\n" % len(elements)
        for start in range(0, len(elements), 100000):
            part = slice(start, start + 100000)
            for i, (conn, neib, count) in enumerate(
                    zip(elements[part].tolist(),
                        mesh["neighbours"][part].tolist(),
                        mesh["num_neighbours"][part].tolist()), start):
                yield "%10d%10d%10d%10d%10d%10d%10d%10d%10d\n" % (i, *conn)
                for face in range(6):
                    n = count[face]
                    if n == 0:
                        yield "                  -1\n"
                    else:
                        yield ("          %10d" % n
                               + "".join(["%10d" % v for v in neib[face][:n]])
                               + "\n")
        for face, elems in enumerate(mesh["boundaries"]):
            yield "%10d\n" % len(elems)
            for e in elems.tolist():
                yield "%10d%10d\n" % (e, face)
        yield "%10d\n" % len(mesh["earth_surface"])
        for e in mesh["earth_surface"].tolist():
            yield "%10d%10d\n" % (e, 4)

    write_lines(params["FILE"], chunks())
    return {"path": params["FILE"]}


def write_resistivity_block(params):
    """params: {"model": model, "FILE": path}.  Returns {"path": path}."""
    model = params["model"]

    def chunks():
        blocks = model["block_of_element"].tolist()
        yield "%10d%10d\n" % (len(blocks), model["num_blocks"])
        for i, b in enumerate(blocks):
            yield "%10d%10d\n" % (i, b)
        for i, (rho, fix) in enumerate(zip(model["resistivity"].tolist(),
                                           model["fixed"].tolist())):
            yield "%10d%5s%15e%15e%15e%15e%10d\n" % (
                i, "     ", rho, 1.0e-20, 1.0e+20, 1.0, fix)

    write_lines(params["FILE"], chunks())
    return {"path": params["FILE"]}


def write_vtk(params):
    """params: {"mesh", "model", "FILE"}.  Returns {"path": path}."""
    mesh, model = params["mesh"], params["model"]

    def chunks():
        yield "# vtk DataFile Version 2.0\nMeshData\nASCII\n"
        yield "DATASET UNSTRUCTURED_GRID\n"
        nodes = mesh["nodes"]
        yield f"POINTS {len(nodes)} float\n"
        for row in zip(nodes[:, 0].tolist(), nodes[:, 1].tolist(),
                       nodes[:, 2].tolist()):
            yield "%g %g %g\n" % row
        elements = mesh["elements"]
        num = len(elements)
        yield f"CELLS {num} {num * 9}\n"
        for start in range(0, num, 100000):
            for conn in elements[start:start + 100000].tolist():
                yield "8 %d %d %d %d %d %d %d %d\n" % tuple(conn)
        yield f"CELL_TYPES {num}\n"
        yield "12\n" * num
        yield f"CELL_DATA {num}\n"
        blocks = model["block_of_element"].tolist()
        rho = model["resistivity"].tolist()
        yield "SCALARS BlockID int\nLOOKUP_TABLE default\n"
        yield from ("%d\n" % b for b in blocks)
        yield "SCALARS Resistivity[Ohm-m] float\nLOOKUP_TABLE default\n"
        yield from ("%g\n" % rho[b] for b in blocks)
        yield "SCALARS ElemID int\nLOOKUP_TABLE default\n"
        yield from ("%d\n" % i for i in range(num))
        yield "SCALARS Level int\nLOOKUP_TABLE default\n"
        yield from ("%d\n" % v for v in mesh["level"].tolist())
        yield f"POINT_DATA {len(nodes)}\n"
        yield "SCALARS NodeID int\nLOOKUP_TABLE default\n"
        yield from ("%d\n" % i for i in range(len(nodes)))

    write_lines(params["FILE"], chunks())
    return {"path": params["FILE"]}


def write_depth_vtk(params):
    """params: {"surface": surface, "FILE": path}.  Returns {"path": path}."""
    s = params["surface"]

    def chunks():
        yield "# vtk DataFile Version 2.0\nSurfaceTriangles\nASCII\n"
        yield "DATASET UNSTRUCTURED_GRID\n"
        num_nodes, num = len(s["node_ids"]), len(s["quads"])
        yield f"POINTS {num_nodes} float\n"
        for row in s["points_km"].tolist():
            yield "%15.6e%15.6e%15.6e\n" % tuple(row)
        yield f"CELLS {num} {num * 5}\n"
        for quad in s["quads"].tolist():
            yield "%10d%10d%10d%10d%10d\n" % (4, *quad)
        yield f"CELL_TYPES {num}\n"
        yield "         9\n" * num
        yield f"CELL_DATA {num}\n"
        yield "SCALARS Resistivity[Ohm-m] float\nLOOKUP_TABLE default\n"
        yield from ("%.6e\n" % v for v in s["resistivity"].tolist())
        if s["sea_depth"] is not None:
            yield "SCALARS SeaDepth float\nLOOKUP_TABLE default\n"
            yield from ("%.6e\n" % v for v in s["sea_depth"].tolist())
        yield "SCALARS Level int\nLOOKUP_TABLE default\n"
        yield from ("%d\n" % v for v in s["level"].tolist())
        yield f"POINT_DATA {num_nodes}\n"
        yield "SCALARS Depth float\nLOOKUP_TABLE default\n"
        depth = s["points_km"][:, 2].astype(np.float32)
        yield from ("%15.6e\n" % v for v in depth.tolist())
        yield "SCALARS NodeID int\nLOOKUP_TABLE default\n"
        yield from ("%15d\n" % v for v in s["node_ids"].tolist())
        yield "SCALARS NodeIndex int\nLOOKUP_TABLE default\n"
        yield from ("%15d\n" % i for i in range(num_nodes))

    write_lines(params["FILE"], chunks())
    return {"path": params["FILE"]}


# ===========================================================================
# Driver
# ===========================================================================
DEFAULTS = {"PARTITIONING_TYPE": HORIZONTAL_ONLY, "SEA_DEPTH": None,
            "SEA_RESISTIVITY": 0.25, "THRE_SEA_DEPTH": 0.1,
            "INITIAL_RESISTIVITY": 100.0, "AIR_RESISTIVITY": 1.0e10,
            "LEVEL_LIMIT_PARAM_CELL": 100, "STRUCTURE_2D": False,
            "ANOMALIES": (), "TOPO": None, "ELLIPSOIDS": None,
            "CUBOIDS": None}


def make_dhexa_mesh(params):
    """
    Complete run (the C++ program 'makeDHexaMesh').

    params: as in the module docstring, plus
      INPUT_FILE     optional meshgen.inp; explicit keys override it
      OBS_SITE_FILE  [obs_site.dat next to INPUT_FILE]; ignored if
                     OBS_POINTS or OBS_LINES is given
      OUT_DIR        output directory, None = write nothing  ["."]
      VERBOSE        bool [False]

    Returns {mesh, model, surface, files}; 'surface' is None without TOPO.
    """
    p = dict(DEFAULTS)
    input_file = params.get("INPUT_FILE")
    if input_file:
        p.update(read_meshgen_inp({"FILE": input_file}))
    p.update({k: v for k, v in params.items() if k != "INPUT_FILE"})
    for key in ("X_COORDINATES", "Y_COORDINATES", "Z_COORDINATES"):
        if key not in p:
            raise ValueError(f"{key} is missing")
    for key in ("SEA_RESISTIVITY", "INITIAL_RESISTIVITY", "AIR_RESISTIVITY"):
        if p[key] < 0:
            raise ValueError(f"{key} is less than zero")
    if p["THRE_SEA_DEPTH"] <= 0:
        raise ValueError("THRE_SEA_DEPTH must be positive")
    if p["SEA_DEPTH"] is not None and p["SEA_DEPTH"] < 0:
        raise ValueError("SEA_DEPTH is less than zero")
    verbose = p.get("VERBOSE", False)

    limit = None
    if p["PARTITIONING_TYPE"] != NO_PARTITIONING:
        points, lines = p.get("OBS_POINTS"), p.get("OBS_LINES")
        if points is None and lines is None:
            path = p.get("OBS_SITE_FILE")
            if path is None and input_file:
                path = os.path.join(os.path.dirname(input_file),
                                    "obs_site.dat")
            if path is not None:
                sites = read_obs_site({"FILE": path})
                points, lines = sites["OBS_POINTS"], sites["OBS_LINES"]
        limit = _EdgeLimit(p["ELLIPSOIDS"], p["CUBOIDS"], points, lines)

    work = _Mesh(p)
    work.set_initial_anomalies(p["ANOMALIES"])
    work.partition(limit, verbose)
    topo = None
    if p["TOPO"] is not None:
        topo = _Topography(p["TOPO"], (work.xc[0], work.xc[-1],
                                       work.yc[0], work.yc[-1]))
    surface = work.include_topography(topo)
    mesh, model = work.result()
    del work
    if verbose:
        print(f"DHEXA: {len(mesh['nodes'])} nodes, {len(mesh['elements'])} "
              f"elements, {model['num_blocks']} blocks")

    files = {}
    out_dir = p.get("OUT_DIR", ".")
    if out_dir is not None:
        files["mesh"] = write_femtic_mesh(
            {"mesh": mesh, "FILE": out_path(out_dir, "mesh.dat")})["path"]
        files["resistivity_block"] = write_resistivity_block(
            {"model": model,
             "FILE": out_path(out_dir, "resistivity_block_iter0.dat")})["path"]
        files["vtk"] = write_vtk(
            {"mesh": mesh, "model": model,
             "FILE": out_path(out_dir, "MeshData.vtk")})["path"]
        if surface is not None:
            files["depth_vtk"] = write_depth_vtk(
                {"surface": surface,
                 "FILE": out_path(out_dir, "depth.vtk")})["path"]
    return {"mesh": mesh, "model": model, "surface": surface, "files": files}


if __name__ == "__main__":
    # ======================================================================
    # USER SECTION
    # ======================================================================
    INPUT_FILE = "meshgen.inp"
    OBS_SITE_FILE = "obs_site.dat"
    OUT_DIR = "."
    VERBOSE = True
    # Add further keys (see the module docstring) to the dict below to
    # override the input file.
    # ======================================================================
    make_dhexa_mesh({"INPUT_FILE": INPUT_FILE,
                     "OBS_SITE_FILE": OBS_SITE_FILE,
                     "OUT_DIR": OUT_DIR, "VERBOSE": VERBOSE})
