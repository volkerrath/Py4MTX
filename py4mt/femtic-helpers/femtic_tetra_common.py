"""
femtic_tetra_common.py - inputs and geometry shared by the makeTetraMesh port.

Python translation of parts of makeTetraMesh v1.3.2 (C++) by Yoshiya Usui,
MIT License, Copyright (c) 2021; see LICENSE.txt.

Provenance
----------
Author : Claude (Anthropic)
Date   : 2026-12-12
Note   : AI-generated code. Review before production use.

Contents: readers for control.dat, analysis_domain.dat, observing_site.dat
(all return dicts), the ellipsoid / observing-site edge-length rules, the 2-D
geometry routines and the node and boundary-curve containers.

This module has no entry point of its own; see femtic_make_tetra_mesh.py.
All lengths are in km, as in the C++ input files.
"""

import math
import os
import re

PI = 3.14159265359          # value used by the C++ code, kept on purpose
DEG2RAD = PI / 180.0
RAD2DEG = 180.0 / PI

# domain types
UNKNOWN, SEA, LAND, LAKE, AIR, OUTSIDE = -1, 0, 1, 2, 3, 4
# node locations
LOC_UNKNOWN, LOC_COAST_LINE, LOC_SEA, LOC_LAND, LOC_LAKE, LOC_LAKE_LINE = \
    -1, 0, 1, 2, 3, 4
LOC_OUT_OF_DOMAIN = 999

# edges of the analysis domain
BAD_EDGE, PLUS_X, PLUS_Y_ID, MINUS_X_ID, MINUS_Y_ID = -1, 0, 1, 2, 3
EDGE_PLUS_X, EDGE_PLUS_Y, EDGE_MINUS_X, EDGE_MINUS_Y = 0, 1, 2, 3


def hypot(dx, dy):
    """C library hypot (math.hypot rounds differently in rare cases)."""
    return abs(complex(dx, dy))


def div(a, b):
    """IEEE division (x/0 gives inf or nan instead of raising)."""
    if b != 0.0:
        return a / b
    if a != a or a == 0.0:
        return math.nan
    return math.copysign(math.inf, a) * math.copysign(1.0, b)


# --------------------------------------------------------------------------
# stream that behaves like std::ifstream with >> and getline
_FLOAT = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
_INT = re.compile(r"[+-]?\d+")
_WORD = re.compile(r"\S+")
_SPACE = re.compile(r"\s*")


class CStream:
    """Mimics the parts of std::ifstream that makeTetraMesh relies on."""

    def __init__(self, path):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Cannot open file {path}")
        with open(path, "r", encoding="utf-8-sig", errors="replace") as handle:
            self.text = handle.read()
        self.path = path
        self.pos = 0
        self.eof = False
        self.fail = False

    def _extract(self, pattern, convert, unchanged):
        if self.fail or self.eof:
            self.fail = True
            return unchanged
        self.pos = _SPACE.match(self.text, self.pos).end()
        if self.pos >= len(self.text):
            self.eof = self.fail = True
            return unchanged
        match = pattern.match(self.text, self.pos)
        if match is None:
            self.fail = True
            return convert("0")
        self.pos = match.end()
        if self.pos >= len(self.text):
            self.eof = True
        return convert(match.group(0))

    def real(self, unchanged=0.0):
        return self._extract(_FLOAT, float, unchanged)

    def integer(self, unchanged=0):
        return self._extract(_INT, int, unchanged)

    def word(self, unchanged=""):
        if self.fail or self.eof:
            self.fail = True
            return unchanged
        self.pos = _SPACE.match(self.text, self.pos).end()
        if self.pos >= len(self.text):
            self.eof = self.fail = True
            return unchanged
        match = _WORD.match(self.text, self.pos)
        self.pos = match.end()
        if self.pos >= len(self.text):
            self.eof = True
        return match.group(0)

    def getline(self):
        """Next line without the newline, or None at the end."""
        if self.fail or self.eof or self.pos >= len(self.text):
            self.eof = self.fail = True
            return None
        end = self.text.find("\n", self.pos)
        if end < 0:
            line = self.text[self.pos:]
            self.pos = len(self.text)
            self.eof = True
            return line
        line = self.text[self.pos:end]
        self.pos = end + 1
        return line


# --------------------------------------------------------------------------
# control.dat
CONTROL_DEFAULTS = {
    "CENTER": (0.0, 0.0, 0.0),      # of the ellipsoids (x, y, z)
    "ROTATION": 0.0,                # of the ellipsoids, degrees
    "ELLIPSOIDS": [],               # (a, length, f_h, f_v_lower, f_v_upper)
    "MAX_EDGE_RATIO": 3.0,
    "SUPER_TRIANGLE": 1.0,
    "ALPHA": 1.5,
    "BETA": 0.2,
    "COAST_SMOOTHING": (0, 10.0, 3.0),   # iterations, angle, distance
    "MAX_ANGLE": 150.0,
    "ITER_MAX": (30, 0),            # long edges, large angles
    "LAPLACIAN": 5,
    "INTERPOLATE": (100.0, 3, 1.0e-6),   # distance, number, eps
    "ALTITUDE": None,               # (file, min, max)
    "SEA_DEPTH": None,              # (file, min, max)
    "NUM_THREADS": 1,
    "EXTENDED_REGION": None,        # (+x, -x, +y, -y)
    "HEIGHT_DEVIATION": -1.0,
    "IDW_FACTOR": 1.0,
    "SURF_MESH": False,
    "OUTER_EDGE_LENGTH": None,
    "INVERT_YCOORD": False,
    "EXCHANGE": False,
    "SEDIMENT": None,               # thickness
    "LAYERS": None,                 # list of depths
}


def _read_ellipsoid_block(path):
    """
    Ellipsoids::readParameters. It stops at any line containing 'END', which
    includes EXTENDED_REGION (same behaviour as the C++ code).
    """
    out = {}
    stream = CStream(path)
    while True:
        line = stream.getline()
        if line is None:
            break
        if "CENTER" in line:
            out["CENTER"] = (stream.real(), stream.real(), stream.real())
        elif "ROTATION" in line:
            out["ROTATION"] = stream.real()
        elif "ELLIPSOIDS" in line:
            count = stream.integer()
            if count < 1:
                raise ValueError("Total number of ellipsoids is less than one")
            out["ELLIPSOIDS"] = [tuple(stream.real() for _ in range(5))
                                 for _ in range(count)]
        elif "END" in line:
            break
    return out


def read_control(params):
    """
    Read control.dat.

    params: FILE (str, default 'control.dat').
    Returns a dict with the keys of CONTROL_DEFAULTS (file keywords).
    """
    path = params.get("FILE", "control.dat")
    control = dict(CONTROL_DEFAULTS)
    control.update(_read_ellipsoid_block(path))
    stream = CStream(path)
    while True:
        line = stream.getline()
        if line is None:
            break
        if "MAX_EDGE_RATIO" in line:
            control["MAX_EDGE_RATIO"] = stream.real()
        elif "SUPER_TRIANGLE" in line:
            control["SUPER_TRIANGLE"] = stream.real()
        elif "ALPHA" in line:
            control["ALPHA"] = stream.real()
        elif "BETA" in line:
            control["BETA"] = stream.real()
        elif "COAST_SMOOTHING" in line:
            control["COAST_SMOOTHING"] = (stream.integer(), stream.real(),
                                          stream.real())
        elif "MAX_ANGLE" in line:
            control["MAX_ANGLE"] = stream.real()
        elif "ITER_MAX" in line:
            control["ITER_MAX"] = (stream.integer(), stream.integer())
        elif "LAPLACIAN" in line:
            control["LAPLACIAN"] = stream.integer()
        elif "INTERPOLATE" in line:
            control["INTERPOLATE"] = (stream.real(), stream.integer(),
                                      stream.real())
        elif "ALTITUDE" in line:
            control["ALTITUDE"] = (stream.word(), stream.real(),
                                   stream.real())
        elif "SEA_DEPTH" in line:
            control["SEA_DEPTH"] = (stream.word(), stream.real(),
                                    stream.real())
        elif "NUM_THREADS" in line:
            control["NUM_THREADS"] = stream.integer()
            if control["NUM_THREADS"] <= 0:
                raise ValueError("Total number of threads is less than or "
                                 "equal to zero")
        elif "EXTENDED_REGION" in line:
            control["EXTENDED_REGION"] = tuple(stream.real()
                                               for _ in range(4))
        elif "HEIGHT_DEVIATION" in line:
            control["HEIGHT_DEVIATION"] = stream.real()
            if control["HEIGHT_DEVIATION"] <= 0.0:
                raise ValueError("Threshold deviation of height is less than "
                                 "or equal to zero")
        elif "IDW_FACTOR" in line:
            control["IDW_FACTOR"] = stream.real()
            if control["IDW_FACTOR"] < 0.0:
                raise ValueError("IDW factor is less than zero")
        elif "SURF_MESH" in line:
            control["SURF_MESH"] = True
        elif "OUTER_EDGE_LENGTH" in line:
            control["OUTER_EDGE_LENGTH"] = stream.real()
        elif "INVERT_YCOORD" in line:
            control["INVERT_YCOORD"] = True
        elif "EXCHANGE" in line:
            control["EXCHANGE"] = True
        elif "SEDIMENT" in line:
            control["SEDIMENT"] = stream.real()
            if control["SEDIMENT"] < 0.0:
                raise ValueError("Thickness of the sediment is less than zero")
        elif "LAYERS" in line:
            count = stream.integer()
            if count <= 0:
                raise ValueError("Number of layers is less than or equal to "
                                 "zero")
            depths = [stream.real() for _ in range(count)]
            if min(depths) <= 0.0:
                raise ValueError("Depth of a layer is less than or equal to "
                                 "zero")
            control["LAYERS"] = depths
        elif "END" in line:
            break
    return control


# --------------------------------------------------------------------------
# analysis_domain.dat
class Domain:
    """Box of the analysis domain (AnalysisDomain in the C++ code)."""

    EPS = 1.0e-9

    def __init__(self, limits):
        (self.xmin, self.xmax), (self.ymin, self.ymax), \
            (self.zmin, self.zmax) = [tuple(map(float, p)) for p in limits]
        if (self.xmin >= self.xmax or self.ymin >= self.ymax
                or self.zmin >= self.zmax):
            raise ValueError("Minimum of the analysis domain must be smaller "
                             "than its maximum")

    def limits(self):
        return ((self.xmin, self.xmax), (self.ymin, self.ymax),
                (self.zmin, self.zmax))

    def edge_id(self, x, y):
        if abs(x - self.xmax) < self.EPS:
            return EDGE_PLUS_X
        if abs(x - self.xmin) < self.EPS:
            return EDGE_MINUS_X
        if abs(y - self.ymax) < self.EPS:
            return EDGE_PLUS_Y
        if abs(y - self.ymin) < self.EPS:
            return EDGE_MINUS_Y
        return BAD_EDGE

    def start_coord(self, edge):
        if edge == EDGE_PLUS_X:
            return self.xmax, self.ymin
        if edge == EDGE_PLUS_Y:
            return self.xmax, self.ymax
        if edge == EDGE_MINUS_X:
            return self.xmin, self.ymax
        if edge == EDGE_MINUS_Y:
            return self.xmin, self.ymin
        raise ValueError("A point expected on the outer boundary of the "
                         "analysis domain is not on it")

    def next_edge_cw(self, edge):
        return (edge + 1) % 4

    def end_coord(self, edge):
        if edge == BAD_EDGE:
            self.start_coord(edge)
        return self.start_coord(self.next_edge_cw(edge))

    def distance_from_upper_left(self, x, y):
        length_x = self.xmax - self.xmin
        length_y = self.ymax - self.ymin
        edge = self.edge_id(x, y)
        if edge == EDGE_PLUS_X:
            return y - self.ymin
        if edge == EDGE_PLUS_Y:
            return length_y + self.xmax - x
        if edge == EDGE_MINUS_X:
            return length_y + length_x + self.ymax - y
        if edge == EDGE_MINUS_Y:
            return 2.0 * length_y + length_x + x - self.xmin
        return 0.0

    def on_plus_x(self, x, y):
        return abs(x - self.xmax) < self.EPS and self.ymin <= y <= self.ymax

    def on_minus_x(self, x, y):
        return abs(x - self.xmin) < self.EPS and self.ymin <= y <= self.ymax

    def on_plus_y(self, x, y):
        return abs(y - self.ymax) < self.EPS and self.xmin <= x <= self.xmax

    def on_minus_y(self, x, y):
        return abs(y - self.ymin) < self.EPS and self.xmin <= x <= self.xmax

    def on_boundary(self, x, y):
        return (self.on_plus_x(x, y) or self.on_minus_x(x, y)
                or self.on_plus_y(x, y) or self.on_minus_y(x, y))

    def on_corner(self, x, y):
        return ((abs(x - self.xmax) < self.EPS
                 or abs(x - self.xmin) < self.EPS)
                and (abs(y - self.ymin) < self.EPS
                     or abs(y - self.ymax) < self.EPS))

    def within(self, x, y):
        return self.xmin <= x <= self.xmax and self.ymin <= y <= self.ymax


def read_analysis_domain(params):
    """
    params: FILE (str, default 'analysis_domain.dat').
    Returns {"limits": ((xmin, xmax), (ymin, ymax), (zmin, zmax))}.
    """
    stream = CStream(params.get("FILE", "analysis_domain.dat"))
    limits = tuple((stream.real(), stream.real()) for _ in range(3))
    return {"limits": limits}


# --------------------------------------------------------------------------
# observing_site.dat
def read_observing_sites(params):
    """
    params: FILE (str, default 'observing_site.dat').
    Returns {"POINTS": [{"X", "Y", "SPHERES": [(radius, length), ...]}],
             "LINES": [{"START", "END", "LAYERS": [(radius, length), ...]}]}
    with the values as written in the file.
    """
    stream = CStream(params.get("FILE", "observing_site.dat"))
    points, lines = [], []
    for _ in range(stream.integer()):
        x, y = stream.real(), stream.real()
        count = stream.integer()
        if count <= 0:
            raise ValueError("Total number of spheres of an observing site "
                             "must be larger than zero")
        points.append({"X": x, "Y": y,
                       "SPHERES": [(stream.real(), stream.real())
                                   for _ in range(count)]})
    for _ in range(stream.integer()):
        start = (stream.real(), stream.real())
        end = (stream.real(), stream.real())
        count = stream.integer()
        if count <= 0:
            raise ValueError("Total number of layers of an observing line "
                             "must be larger than zero")
        lines.append({"START": start, "END": end,
                      "LAYERS": [(stream.real(), stream.real())
                                 for _ in range(count)]})
    return {"POINTS": points, "LINES": lines}


# --------------------------------------------------------------------------
# edge-length rules
class Context:
    """
    Control parameters, analysis domain and observing sites together, with the
    edge-length functions of Control, Ellipsoids, ObservationPoint,
    ObservationLine and CoastLineList.
    """

    def __init__(self, control, domain_limits, sites):
        self.control = dict(CONTROL_DEFAULTS)
        self.control.update(control)
        control = self.control
        self.domain = Domain(domain_limits)

        ellipsoids = control["ELLIPSOIDS"]
        if not ellipsoids:
            raise ValueError("No ellipsoid is defined in the control data")
        self.center = tuple(map(float, control["CENTER"]))
        rotation = float(control["ROTATION"]) * DEG2RAD
        self.cos_r = math.cos(-rotation)
        self.sin_r = math.sin(-rotation)
        self.radius = [float(e[0]) for e in ellipsoids]
        self.length = [float(e[1]) for e in ellipsoids]
        self.obl_h = [float(e[2]) for e in ellipsoids]
        self.obl_v = ([float(e[3]) for e in ellipsoids],     # z >= centre
                      [float(e[4]) for e in ellipsoids])     # z < centre
        self.axes = tuple(
            [(a, a * (1.0 - h), a * (1.0 - v))
             for a, h, v in zip(self.radius, self.obl_h, self.obl_v[t])]
            for t in (0, 1))

        self.min_edge_length = self.length[0]
        self.max_edge_length = self.length[-1]
        outer = control["OUTER_EDGE_LENGTH"]
        if outer is None:
            outer = self.max_edge_length
        elif outer > self.max_edge_length:
            raise ValueError("Maximum length of outer-most edges must not be "
                             "larger than the maximum edge length")
        self.outer_edge_length = outer
        if control["EXTENDED_REGION"] is not None and control["SURF_MESH"]:
            raise ValueError("You cannot use both of the EXTENDED_REGION and "
                             "SURF_MESH option")

        sign = -1.0 if control["INVERT_YCOORD"] else 1.0
        self.points = [(float(p["X"]), sign * float(p["Y"]),
                        [float(s[0]) for s in p["SPHERES"]],
                        [float(s[1]) for s in p["SPHERES"]])
                       for p in sites.get("POINTS", [])]
        self.lines = [(float(q["START"][0]), sign * float(q["START"][1]),
                       float(q["END"][0]), sign * float(q["END"][1]),
                       [float(s[0]) for s in q["LAYERS"]],
                       [float(s[1]) for s in q["LAYERS"]])
                      for q in sites.get("LINES", [])]
        self._surface_cache = {}

    # -- ellipsoids ---------------------------------------------------------
    def _rotated(self, x, y, z):
        dx = x - self.center[0]
        dy = y - self.center[1]
        return (dx * self.cos_r - dy * self.sin_r,
                dx * self.sin_r + dy * self.cos_r,
                z - self.center[2])

    def _inside(self, vx, vy, vz, i):
        long_axis, short_axis, depth = self.axes[1 if vz < 0 else 0][i]
        a = div(vx, long_axis)
        b = div(vy, short_axis)
        c = div(vz, depth)
        return a * a + b * b + c * c <= 1.0

    def in_finest_zone(self, x, y):
        """Control::doesLocateInFinestZone for the earth surface."""
        return self._inside(*self._rotated(x, y, 0.0), 0)

    def _length_on(self, angle_h, angle_v, i, itype):
        long_axis, short_axis, vertical = self.axes[itype][i]
        eps = 1.0e-9
        if (abs(angle_h - PI * 0.5) < eps
                or abs(angle_h + PI * 0.5) < eps):
            length_h = short_axis
        else:
            tan_h = math.tan(angle_h)
            const_h = div(long_axis * short_axis,
                          hypot(short_axis, long_axis * tan_h))
            length_h = hypot(const_h, const_h * tan_h)
        if (abs(angle_v - PI * 0.5) < eps
                or abs(angle_v + PI * 0.5) < eps):
            return vertical
        tan_v = math.tan(angle_v)
        const_v = div(length_h * vertical, hypot(vertical, length_h * tan_v))
        return hypot(const_v, const_v * tan_v)

    def length_3d(self, x, y, z):
        """Ellipsoids::calcMaximumEdgeLength."""
        vx, vy, vz = self._rotated(x, y, z)
        last = len(self.radius) - 1
        if self._inside(vx, vy, vz, 0):
            return min(self.length[0], 1.0e20)
        if not self._inside(vx, vy, vz, last):
            return min(self.length[last], 1.0e20)
        for i in range(1, last + 1):
            if self._inside(vx, vy, vz, i):
                itype = 1 if vz < 0 else 0
                angle_h = math.atan2(vy, vx)
                length_h = hypot(vy, vx)
                angle_v = math.atan2(vz, length_h)
                length = hypot(length_h, vz)
                l0 = self._length_on(angle_h, angle_v, i - 1, itype)
                l1 = self._length_on(angle_h, angle_v, i, itype)
                value = (div(length - l0, l1 - l0)
                         * (self.length[i] - self.length[i - 1])
                         + self.length[i - 1])
                return min(value, 1.0e20)
        return -1.0

    # -- observing sites ------------------------------------------------------
    def _point_length(self, point, x, y, base):
        px, py, radius_list, length_list = point
        vx = x - px
        vy = y - py
        radius = math.sqrt(vx * vx + vy * vy)
        if radius <= radius_list[0]:
            return min(length_list[0], base)
        value = base
        for i in range(len(radius_list) - 1, 0, -1):
            if radius <= radius_list[i]:
                value = (length_list[i - 1]
                         + div(radius - radius_list[i - 1],
                               radius_list[i] - radius_list[i - 1])
                         * (length_list[i] - length_list[i - 1]))
            else:
                break
        return min(value, base)

    def _line_length(self, line, x, y, base):
        x0, y0, x1, y1, radius_list, length_list = line
        value = base

        def interpolate(distance, current):
            for i in range(len(radius_list) - 1, 0, -1):
                if distance <= radius_list[i]:
                    current = (length_list[i - 1]
                               + div(distance - radius_list[i - 1],
                                     radius_list[i] - radius_list[i - 1])
                               * (length_list[i] - length_list[i - 1]))
                else:
                    break
            return current

        for px, py in ((x0, y0), (x1, y1)):
            vx = x - px
            vy = y - py
            radius = math.sqrt(vx * vx + vy * vy)
            if radius <= radius_list[0]:
                return min(length_list[0], value)
            value = interpolate(radius, value)
        line_length = hypot(x0 - x1, y0 - y1)
        inner = (x - x0) * (x1 - x0) + (y - y0) * (y1 - y0)
        along = div(inner, line_length)
        if 0.0 <= along <= line_length:
            vax = div(along, line_length) * (x1 - x0)
            vay = div(along, line_length) * (y1 - y0)
            distance = hypot(x - x0 - vax, y - y0 - vay)
            if distance <= radius_list[0]:
                return min(length_list[0], value)
            value = interpolate(distance, value)
        return value

    def surface_length(self, x, y):
        """Control::calcMaximumEdgeLength for the earth surface."""
        key = (x, y)
        found = self._surface_cache.get(key)
        if found is not None:
            return found
        base = self.length_3d(x, y, 0.0)
        smallest = 1.0e12
        for point in self.points:
            value = self._point_length(point, x, y, base)
            if value < smallest:
                smallest = value
        for line in self.lines:
            value = self._line_length(line, x, y, base)
            if value < smallest:
                smallest = value
        result = smallest if smallest < base else base
        if len(self._surface_cache) > 2000000:
            self._surface_cache.clear()
        self._surface_cache[key] = result
        return result

    # -- planes ---------------------------------------------------------------
    def point_3d(self, u, v, plane, depth=None):
        """Util::calcCoordOf3DModel."""
        domain = self.domain
        if plane == "surface":
            return u, v, 0.0
        if plane == "top":
            return u, v, domain.zmin
        if plane == "bottom":
            return u, v, domain.zmax
        if plane == "layer":
            return u, v, depth
        if plane == "yz_minus":
            return domain.xmin, u, v
        if plane == "yz_plus":
            return domain.xmax, u, v
        if plane == "zx_minus":
            return v, domain.ymin, u
        if plane == "zx_plus":
            return v, domain.ymax, u
        raise ValueError(f"Unknown plane {plane}")

    def plane_length(self, u, v, plane, layer=-1):
        """Control::calcMaximumEdgeLength on a plane of the model."""
        if plane == "surface":
            return self.surface_length(u, v)
        depth = None
        if plane == "layer":
            depths = self.control["LAYERS"] or []
            if not 0 <= layer < len(depths):
                raise ValueError(
                    "A triangle of a lower-layer mesh has an angle above "
                    "MAX_ANGLE; the C++ code stops here too (raise MAX_ANGLE)")
            depth = depths[layer]
        return self.length_3d(*self.point_3d(u, v, plane, depth))

    def super_triangle(self, plane):
        """Size and centre used by TriangleList::addSuperTriangle."""
        domain = self.domain
        lx = abs(domain.xmax - domain.xmin)
        ly = abs(domain.ymax - domain.ymin)
        lz = abs(domain.zmax - domain.zmin)
        cx = 0.5 * (domain.xmax + domain.xmin)
        cy = 0.5 * (domain.ymax + domain.ymin)
        cz = 0.5 * (domain.zmax + domain.zmin)
        if plane in ("surface", "top", "bottom", "layer"):
            span, u, v = max(lx, ly), cx, cy
        elif plane in ("yz_minus", "yz_plus"):
            span, u, v = max(ly, lz), cy, cz
        else:
            span, u, v = max(lz, lx), cz, cx
        return self.control["SUPER_TRIANGLE"] * span, u, v

    def coast_line_length(self, x, y):
        """CoastLineList::calcMaximumEdgeLengthForCoastLine."""
        length = self.surface_length(x, y)
        if self.domain.on_boundary(x, y):
            return min(length, self.outer_edge_length)
        return length


# --------------------------------------------------------------------------
# 2-D geometry (Util)
def intersect_segments(ax, ay, bx, by, cx, cy, dx, dy):
    """Util::intersectTwoSegments for segments a-b and c-d."""
    val1 = (by - ay) * (cx - ax) + (bx - ax) * (ay - cy)
    val2 = (by - ay) * (dx - ax) + (bx - ax) * (ay - dy)
    if val1 * val2 <= 0.0:
        val3 = (dy - cy) * (ax - cx) + (dx - cx) * (cy - ay)
        val4 = (dy - cy) * (bx - cx) + (dx - cx) * (cy - by)
        if abs(val1 * val2) < 1.0e-12 and abs(val3 * val4) < 1.0e-12:
            return False
        if val3 * val4 <= 0.0:
            return True
    return False


def intersection_of_lines(ax, ay, bx, by, cx, cy, dx, dy):
    """Util::calcCoordOfIntersectionPointOfTwoLines."""
    temp1 = (by - ay) * (dx - cx) - (bx - ax) * (dy - cy)
    x = ((by - ay) * (dx - cx) * ax
         - (bx - ax) * (dy - cy) * cx
         + (bx - ax) * (dx - cx) * (cy - ay))
    x = div(x, temp1)
    temp2 = bx - ax
    temp3 = dx - cx
    if abs(temp2) > abs(temp3):
        y = (by - ay) / temp2 * (x - ax) + ay
    else:
        y = div(dy - cy, temp3) * (x - cx) + cy
    return x, y


def outer_product(sx, sy, ex, ey, x, y):
    return (ex - sx) * (y - sy) - (ey - sy) * (x - sx)


def angle_at(x0, y0, x1, y1, x2, y2):
    """Util::calcAngle: angle at point 1."""
    leng0 = hypot(x0 - x1, y0 - y1)
    leng1 = hypot(x1 - x2, y1 - y2)
    value = div((x0 - x1) * (x2 - x1) + (y0 - y1) * (y2 - y1),
                leng0 * leng1)
    if -1.0 <= value <= 1.0:
        return math.acos(value)
    return math.nan


def in_circle(ax, ay, bx, by, cx, cy, dx, dy):
    """Util::inCircle: is d inside the circle through a, b, c."""
    r00 = ax - dx
    r01 = ay - dy
    r02 = r00 * r00 + r01 * r01
    r10 = bx - dx
    r11 = by - dy
    r12 = r10 * r10 + r11 * r11
    r20 = cx - dx
    r21 = cy - dy
    r22 = r20 * r20 + r21 * r21
    return (r00 * r11 * r22 + r01 * r12 * r20 + r02 * r10 * r21
            - r02 * r11 * r20 - r01 * r10 * r22 - r00 * r12 * r21) > 0.0


# --------------------------------------------------------------------------
def load_context(params):
    """
    Build the Context from a parameter dict.

    params: IN_DIR (str, default '.') and, to override the files in it,
            CONTROL (dict) or CONTROL_FILE,
            ANALYSIS_DOMAIN (limits) or ANALYSIS_DOMAIN_FILE,
            OBSERVING_SITES (dict) or OBSERVING_SITE_FILE.
    """
    in_dir = params.get("IN_DIR", ".")

    def path(key, default):
        return params.get(key) or os.path.join(in_dir, default)

    control = params.get("CONTROL")
    if control is None:
        control = read_control({"FILE": path("CONTROL_FILE", "control.dat")})
    else:
        unknown = sorted(set(control) - set(CONTROL_DEFAULTS))
        if unknown:
            raise ValueError(f"Unknown control parameters: {unknown}")
        control = {**CONTROL_DEFAULTS, **control}
    limits = params.get("ANALYSIS_DOMAIN")
    if limits is None:
        limits = read_analysis_domain(
            {"FILE": path("ANALYSIS_DOMAIN_FILE",
                          "analysis_domain.dat")})["limits"]
    sites = params.get("OBSERVING_SITES")
    if sites is None:
        sites = read_observing_sites(
            {"FILE": path("OBSERVING_SITE_FILE", "observing_site.dat")})
    return Context(control, limits, sites)


def input_path(params, key, default):
    """Path given by params[key], else default inside IN_DIR."""
    return params.get(key) or os.path.join(params.get("IN_DIR", "."), default)
