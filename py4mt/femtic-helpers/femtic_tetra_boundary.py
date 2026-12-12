"""
femtic_tetra_boundary.py - nodes, boundary curves and step 1 of makeTetraMesh.

Python translation of parts of makeTetraMesh v1.3.2 (C++) by Yoshiya Usui,
MIT License, Copyright (c) 2021; see LICENSE.txt.

Provenance
----------
Author : Claude (Anthropic)
Date   : 2026-12-12
Note   : AI-generated code. Review before production use.

Step 1 reads the coast / lake lines, coarsens them to the requested edge
lengths and builds the outer and inner boundary curves of the earth surface.
Entry point: make_tetra_mesh_step1(params) in this module (also re-exported by
femtic_make_tetra_mesh.py).

Boundary dict (used between the steps, all IDs 0-based)
    outer, inner, sub_inner : list of {"nodes": [node IDs], "type": domain}
    outer_to_inner, inner_to_sub_inner : list of lists of curve IDs
    type: 0 sea, 1 land, 2 lake
"""

import numpy as np

from femtic_mesh_common import out_path, write_lines
from femtic_tetra_common import (
    CStream, LAKE, LAND, SEA, angle_at, div, hypot, input_path,
    intersect_segments, intersection_of_lines, load_context, outer_product)


# --------------------------------------------------------------------------
# nodes
class NodeList:
    """Nodes of the 2-D mesh or of the boundary curves."""

    def __init__(self):
        self.x = []
        self.y = []
        self.z = []
        self.fixed = []
        self.location = []
        self.triangles = []

    def __len__(self):
        return len(self.x)

    def add(self, x, y, fixed, z=0.0, location=-1):
        self.x.append(x)
        self.y.append(y)
        self.z.append(z)
        self.fixed.append(fixed)
        self.location.append(location)
        self.triangles.append([])
        return len(self.x) - 1

    def remove(self, node):
        for values in (self.x, self.y, self.z, self.fixed, self.location,
                       self.triangles):
            del values[node]

    def make_all_fixed(self):
        self.fixed = [True] * len(self.x)

    def add_triangle(self, node, triangle):
        ids = self.triangles[node]
        if triangle not in ids:
            ids.append(triangle)

    def erase_triangle(self, node, triangle):
        ids = self.triangles[node]
        if triangle in ids:
            ids.remove(triangle)


def node_vtk_chunks(nodes):
    n = len(nodes)
    yield ("# vtk DataFile Version 2.0\nNodeList\nASCII\n"
           "DATASET UNSTRUCTURED_GRID\n")
    yield f"POINTS {n} float\n"
    zero = "%.9f" % 0.0
    for x, y in zip(nodes.x, nodes.y):
        yield "%.9f %.9f %s\n" % (x, y, zero)
    yield f"CELLS {n} {n * 2}\n"
    for i in range(n):
        yield f"1 {i}\n"
    yield f"CELL_TYPES {n}\n"
    yield "1\n" * n
    yield f"CELL_DATA {n}\nSCALARS Location int\nLOOKUP_TABLE default\n"
    for location in nodes.location:
        yield f"{location}\n"


def node_table_chunks(nodes, first=0, with_height=False):
    """node_bound_curve.stp* / node_mesh.stp* format."""
    n = len(nodes) - first
    yield "%10d\n" % n
    for count in range(n):
        i = first + count
        if with_height:
            yield "%10d%25.12e%25.12e%25.12e%10d\n" % (
                count, nodes.x[i], nodes.y[i], nodes.z[i], nodes.location[i])
        else:
            yield "%10d%25.12e%25.12e%25.12e\n" % (
                count, nodes.x[i], nodes.y[i], 0.0)


def read_node_table(path, with_height=False):
    """Read node_*.stp1/2 (with_height False) or node_*.stp3 (True)."""
    stream = CStream(path)
    nodes = NodeList()
    for i in range(stream.integer()):
        if stream.integer() != i:
            raise ValueError(f"Node ID of {path} is wrong")
        x, y, z = stream.real(), stream.real(), stream.real()
        if with_height:
            nodes.add(x, y, True, z, stream.integer(-1))
        else:
            nodes.add(x, y, True)
    return nodes


def text_rounded(value):
    """The value after writing with %.12e and reading it back."""
    return float("%.12e" % value)


# --------------------------------------------------------------------------
# boundary curves
class Curve:
    def __init__(self, nodes, geo_type):
        self.nodes = list(nodes)
        self.type = geo_type

    def coords(self, node_list):
        return [(node_list.x[i], node_list.y[i]) for i in self.nodes]

    def is_adjacent(self, node0, node1):
        """BoundaryCurve::nodePairOfBoundaryCurve."""
        ids = self.nodes
        if node0 in ids and node1 in ids:
            gap = abs(ids.index(node0) - ids.index(node1))
            return gap == 1 or gap == len(ids) - 1
        return False

    def insert_between(self, node0, node1, new_node):
        ids = self.nodes
        if node0 in ids and node1 in ids:
            i0 = ids.index(node0)
            i1 = ids.index(node1)
            gap = abs(i0 - i1)
            if gap == 1:
                ids.insert(max(i0, i1), new_node)
            elif gap == len(ids) - 1:
                ids.append(new_node)

    def is_clockwise(self, node_list):
        return is_clockwise(self.nodes, node_list)

    def contains_point(self, x, y, node_list):
        """BoundaryCurve::included: winding angle test."""
        angle_sum = 0.0
        pre = self.nodes[-1]
        for cur in self.nodes:
            x1, y1 = node_list.x[pre], node_list.y[pre]
            x2, y2 = node_list.x[cur], node_list.y[cur]
            angle = angle_at(x1, y1, x, y, x2, y2)
            if outer_product(x, y, x1, y1, x2, y2) > 0.0:
                angle_sum += angle
            else:
                angle_sum -= angle
            pre = cur
        if not self.is_clockwise(node_list):
            angle_sum *= -1.0
        return abs(angle_sum - 3.14159265359 * 2.0) < 1.0e-6

    def point_index(self, x, y, node_list):
        """Position of the node at (x, y), or -1."""
        for count, i in enumerate(self.nodes):
            if hypot(x - node_list.x[i], y - node_list.y[i]) < 1.0e-12:
                return count
        return -1


def is_clockwise(ids, node_list):
    area = 0.0
    pre = ids[-1]
    for cur in ids:
        area += outer_product(0.0, 0.0, node_list.x[pre], node_list.y[pre],
                              node_list.x[cur], node_list.y[cur])
        pre = cur
    return area > 0.0


def _sides(curve, other, node_list):
    """
    BoundaryCurve::addNumLhsAndRhs summed over the points of 'other'
    (vectorised). Returns (number on the left, number on the right).
    """
    ids = np.array(curve.nodes)
    n = len(ids)
    px = np.array([node_list.x[i] for i in curve.nodes])
    py = np.array([node_list.y[i] for i in curve.nodes])
    sx, sy, sid = np.roll(px, 1), np.roll(py, 1), np.roll(ids, 1)
    block = max(1, 2000000 // n)
    left = right = 0
    for node in other.nodes:
        x, y = node_list.x[node], node_list.y[node]
        visible = np.zeros(n, dtype=bool)
        for start in range(0, n, block):
            stop = min(start + block, n)
            ax = px[start:stop, None]
            ay = py[start:stop, None]
            cur = ids[start:stop, None]
            val1 = (y - ay) * (sx - ax) + (x - ax) * (ay - sy)
            val2 = (y - ay) * (px - ax) + (x - ax) * (ay - py)
            row, col = np.nonzero((val1 * val2 <= 0.0)
                                  & (cur != sid) & (cur != ids))
            v12 = val1[row, col] * val2[row, col]
            ax = px[start + row]
            ay = py[start + row]
            cx, cy, dx, dy = sx[col], sy[col], px[col], py[col]
            val3 = (dy - cy) * (ax - cx) + (dx - cx) * (cy - ay)
            val4 = (dy - cy) * (x - cx) + (dx - cx) * (cy - y)
            v34 = val3 * val4
            hit = (~((np.abs(v12) < 1.0e-12) & (np.abs(v34) < 1.0e-12))
                   & (v34 <= 0.0))
            blocked = np.zeros(stop - start, dtype=bool)
            blocked[row[hit]] = True
            visible[start:stop] = ~blocked
        on_right = (px - sx) * (y - sy) - (py - sy) * (x - sx) > 0
        right += int(np.count_nonzero(visible & on_right))
        left += int(np.count_nonzero(visible & ~on_right))
    return left, right


class BoundaryCurves:
    """BoundaryCurveList: the curves and the nodes on them."""

    def __init__(self):
        self.nodes = NodeList()
        self.outer = []
        self.inner = []
        self.sub_inner = []
        self.outer_to_inner = None
        self.inner_to_sub = None
        self._pairs = None

    def all_curves(self):
        return self.outer + self.inner + self.sub_inner

    def exchange_land_and_sea(self):
        for curve in self.all_curves():
            if curve.type == SEA:
                curve.type = LAND
            elif curve.type == LAND:
                curve.type = SEA

    def is_pair(self, node0, node1):
        """nodePairOfBoundaryCurve: are the two nodes neighbours on a curve?"""
        if self._pairs is None:
            self._index_pairs()
        if self._pairs is False:      # a curve visits a node twice
            return any(c.is_adjacent(node0, node1) for c in self.all_curves())
        key = (node0, node1) if node0 < node1 else (node1, node0)
        return key in self._pairs

    def _index_pairs(self):
        pairs = set()
        for curve in self.all_curves():
            ids = curve.nodes
            if len(set(ids)) != len(ids) or len(ids) < 2:
                self._pairs = False
                return
            for a, b in zip(ids, ids[1:] + ids[:1]):
                pairs.add((a, b) if a < b else (b, a))
        self._pairs = pairs

    def add_node_between(self, node0, node1):
        """addNewNodeBetweenSegment. Returns the new node ID or -1."""
        nodes = self.nodes
        mx = 0.5 * (nodes.x[node0] + nodes.x[node1])
        my = 0.5 * (nodes.y[node0] + nodes.y[node1])
        new = nodes.add(mx, my, False)
        found = False
        for curve in self.all_curves():
            if curve.is_adjacent(node0, node1):
                curve.insert_between(node0, node1, new)
                found = True
        if not found:
            nodes.remove(new)
            return -1
        self._pairs = None if self._pairs is not False else False
        return new

    def remove_node(self, node):
        """Delete the node and its entries; other IDs are not renumbered."""
        self.nodes.remove(node)
        for curve in self.all_curves():
            if node in curve.nodes:
                curve.nodes.remove(node)
        self._pairs = None

    def relate_inner_to_outer(self):
        self.outer_to_inner = [[] for _ in self.outer]
        for i_in, inner in enumerate(self.inner):
            for i_out, outer in enumerate(self.outer):
                left, right = _sides(outer, inner, self.nodes)
                if right > left:
                    if inner.type == outer.type:
                        raise ValueError(
                            "Geological type of an inner boundary equals "
                            "that of the outer boundary around it")
                    self.outer_to_inner[i_out].append(i_in)
                    break
            else:
                raise ValueError("Outer boundary including an inner boundary "
                                 "is not found")

    def relate_sub_inner_to_inner(self):
        self.inner_to_sub = [[] for _ in self.inner] if self.inner else None

    # -- files --------------------------------------------------------------
    def curve_chunks(self):
        for title, curves in (("*OuterBoundary", self.outer),
                              ("*InnerBoundary", self.inner),
                              ("*Sub-innerBoundary", self.sub_inner)):
            yield "%s\n%10d\n" % (title, len(curves))
            for curve in curves:
                yield "%10d%10d\n" % (len(curve.nodes), curve.type)
                for node in curve.nodes:
                    yield "%10d\n" % node

    def relation_chunks(self):
        for curves, table in ((self.outer, self.outer_to_inner),
                              (self.inner, self.inner_to_sub)):
            yield "%10d\n" % len(curves)
            for i in range(len(curves)):
                ids = table[i] if table is not None else []
                yield "%10d%s\n" % (len(ids), "".join("%10d" % j
                                                      for j in ids))

    def read_curves(self, path):
        stream = CStream(path)
        for target in (self.outer, self.inner, self.sub_inner):
            stream.word()
            for _ in range(stream.integer()):
                count, geo_type = stream.integer(), stream.integer()
                target.append(Curve([stream.integer() for _ in range(count)],
                                    geo_type))

    def read_relations(self, path):
        stream = CStream(path)
        tables = []
        for _ in range(2):
            count = stream.integer()
            tables.append([[stream.integer()
                            for _ in range(stream.integer())]
                           for _ in range(count)] if count > 0 else None)
        self.outer_to_inner, self.inner_to_sub = tables

    def vtk_chunks(self):
        nodes = self.nodes
        curves = self.all_curves()
        stack = [i for curve in curves for i in curve.nodes]
        n = len(stack)
        zero = "%.9f" % 0.0
        yield ("# vtk DataFile Version 2.0\nBoundaryList2D\nASCII\n"
               "DATASET UNSTRUCTURED_GRID\n")
        yield f"POINTS {n} float\n"
        for i in stack:
            yield "%.9f %.9f %s\n" % (nodes.x[i], nodes.y[i], zero)
        yield f"CELLS {n} {n * 3}\n"
        count = 0
        for curve in curves:
            if not curve.nodes:
                continue
            first = count
            for _ in range(len(curve.nodes) - 1):
                yield f"2 {count} {count + 1}\n"
                count += 1
            yield f"2 {count} {first}\n"
            count += 1
        yield f"CELL_TYPES {n}\n"
        yield "3\n" * n
        yield f"CELL_DATA {n}\nSCALARS ID int\nLOOKUP_TABLE default\n"
        for i in range(n):
            yield f"{i}\n"
        yield "SCALARS BoundaryType int\nLOOKUP_TABLE default\n"
        for kind, group in enumerate((self.outer, self.inner,
                                      self.sub_inner)):
            for curve in group:
                yield f"{kind}\n" * len(curve.nodes)
        yield "SCALARS Type int\nLOOKUP_TABLE default\n"
        for curve in curves:
            yield f"{curve.type}\n" * len(curve.nodes)
        yield "SCALARS Length float\nLOOKUP_TABLE default\n"
        for curve in curves:
            ids = curve.nodes
            for i, node in enumerate(ids):
                other = ids[(i + 1) % len(ids)]
                yield "%.9f\n" % hypot(nodes.x[other] - nodes.x[node],
                                       nodes.y[other] - nodes.y[node])

    # -- dict form ------------------------------------------------------------
    def to_dict(self):
        def plain(curves):
            return [{"nodes": list(c.nodes), "type": c.type} for c in curves]

        def copy(table):
            return None if table is None else [list(t) for t in table]

        return {"outer": plain(self.outer), "inner": plain(self.inner),
                "sub_inner": plain(self.sub_inner),
                "outer_to_inner": copy(self.outer_to_inner),
                "inner_to_sub_inner": copy(self.inner_to_sub)}

    def set_from_dict(self, data):
        for key, target in (("outer", self.outer), ("inner", self.inner),
                            ("sub_inner", self.sub_inner)):
            target.extend(Curve(c["nodes"], c["type"]) for c in data[key])
        for key, name in (("outer_to_inner", "outer_to_inner"),
                          ("inner_to_sub_inner", "inner_to_sub")):
            table = data.get(key)
            setattr(self, name,
                    None if not table else [list(t) for t in table])

    def node_array(self):
        return np.column_stack((
            [text_rounded(v) for v in self.nodes.x],
            [text_rounded(v) for v in self.nodes.y]))


# --------------------------------------------------------------------------
# coast lines
def read_coast_lines(params):
    """
    Read coast_line.dat.

    params: FILE (str, default 'coast_line.dat').
    Returns {"COAST_LINES": [{"XY": [(x, y)], "FIXED": [bool],
    "CLOSED": bool}]} with the values as written in the file (rows are
    'x y end_flag fix_flag').
    """
    stream = CStream(params.get("FILE", "coast_line.dat"))
    lines = []
    count = stream.integer()
    if count < 0:
        # the first line must be the number of coast lines; the C++ code
        # does not check it and silently treats the whole surface as land
        raise ValueError(f"{stream.path}: number of coast lines is negative "
                         "(is the count line missing?)")
    for _ in range(count):
        xy, fixed, closed = [], [], False
        while not stream.eof:
            x, y = stream.real(), stream.real()
            flag, fix = stream.integer(), stream.integer()
            xy.append((x, y))
            fixed.append(fix == 1)
            if flag in (1, -1):
                closed = flag == 1
                break
            if stream.fail and not stream.eof:
                raise ValueError(f"Bad value in {stream.path}")
        if not xy:
            raise ValueError(f"{stream.path} holds fewer lines than declared")
        lines.append({"XY": xy, "FIXED": fixed, "CLOSED": closed})
    return {"COAST_LINES": lines}


def _smooth(stack, control):
    """CoastLine::coastLineSmoothing."""
    iterations, threshold_angle, threshold_distance = control["COAST_SMOOTHING"]
    threshold_angle = 3.14159265359 / 180.0 * threshold_angle
    for _ in range(int(iterations)):
        satisfied = True
        i = 0
        while i + 2 < len(stack):
            a, b, c = stack[i], stack[i + 1], stack[i + 2]
            if abs(angle_at(a[0], a[1], b[0], b[1], c[0], c[1])) \
                    < threshold_angle:
                del stack[i + 1]
                satisfied = False
                i += 2
            else:
                i += 1
        n = len(stack)
        x = np.array([p[0] for p in stack])
        y = np.array([p[1] for p in stack])
        kept = []
        i = 0
        while i < n:
            start = i + 1
            while start < n:
                stop = min(start + 4096, n)
                near = np.nonzero(np.hypot(x[start:stop] - x[i],
                                           y[start:stop] - y[i])
                                  < threshold_distance)[0]
                if near.size:
                    i = start + int(near[0])
                    start = i + 1
                    satisfied = False
                else:
                    start = stop
            kept.append(stack[i])
            i += 1
        stack[:] = kept
        if satisfied:
            return


def _roughen(line, ctx):
    """CoastLine::roughenCoastLine. Points are (x, y, fixed)."""
    points = line["points"]
    ratio_limit = ctx.control["MAX_EDGE_RATIO"]

    def distance(a, b):
        return hypot(a[0] - b[0], a[1] - b[1])

    def limit(a, b):
        return min(ctx.coast_line_length(a[0], a[1]),
                   ctx.coast_line_length(b[0], b[1]))

    def subdivide(stack, start, end, length, maximum):
        count = int(length / maximum) + 1
        step_x = (end[0] - start[0]) / count
        step_y = (end[1] - start[1]) / count
        for i in range(1, count):
            stack.append((start[0] + step_x * i, start[1] + step_y * i,
                          False))

    stack = [points[0]]
    segment_start = previous = points[0]
    current_length = 0.0
    added_previous = True
    for point in points[1:]:
        segment = distance(point, previous)
        current_length += segment
        maximum = limit(segment_start, point)
        if segment > maximum:
            # as in the C++ code this compares the last point with itself
            if (not added_previous and not stack[-1][2] and len(stack) > 2
                    and div(distance(stack[-1], stack[-1]),
                            distance(previous, stack[-1])) > ratio_limit):
                stack[-1] = previous
                added_previous = True
            subdivide(stack, previous, point, segment, maximum)
            stack.append(point)
            segment_start = previous = point
            current_length = 0.0
            added_previous = True
            continue
        if point[2]:
            if (not stack[-1][2] and len(stack) > 2
                    and div(distance(stack[-1], stack[-1]),
                            distance(point, stack[-1])) > ratio_limit):
                stack.pop()
            stack.append(point)
            segment_start = previous = point
            current_length = 0.0
            added_previous = True
            continue
        if current_length > maximum and not added_previous:
            stack.append(previous)
            segment_start = previous
            previous = point
            current_length = segment
            added_previous = False
            continue
        previous = point
        added_previous = False

    segment = distance(stack[0], stack[-1])
    maximum = limit(stack[0], stack[-1])
    if segment > maximum:
        subdivide(stack, stack[-1], stack[0], segment, maximum)
    if not stack[0][2] and len(stack) > 2:
        if div(distance(stack[1], stack[0]),
               distance(stack[-1], stack[0])) > ratio_limit:
            del stack[0]
    _smooth(stack, ctx.control)
    line["points"] = stack
    if len(stack) < 3:
        line["closed"] = False


def _coast_vtk_chunks(lines):
    closed = [line["points"] for line in lines
              if line["closed"] and line["points"]]
    total = sum(len(points) for points in closed)
    zero = "%.9f" % 0.0
    yield ("# vtk DataFile Version 2.0\nCoastLine\nASCII\n"
           "DATASET UNSTRUCTURED_GRID\n")
    yield f"POINTS {total} float\n"
    for points in closed:
        for p in points:
            yield "%.9f %.9f %s\n" % (p[0], p[1], zero)
    yield f"CELLS {total} {total * 3}\n"
    count = 0
    for points in closed:
        first = count
        for _ in range(len(points) - 1):
            yield f"2 {count} {count + 1}\n"
            count += 1
        yield f"2 {count} {first}\n"
        count += 1
    yield f"CELL_TYPES {total}\n"
    yield "3\n" * total
    yield f"CELL_DATA {total}\nSCALARS PointID int\nLOOKUP_TABLE default\n"
    for i in range(total):
        yield f"{i}\n"
    yield "SCALARS Length float\nLOOKUP_TABLE default\n"
    for points in closed:
        for i, p in enumerate(points):
            q = points[(i + 1) % len(points)]
            yield "%.9f\n" % hypot(q[0] - p[0], q[1] - p[1])


def _domain_crossing(domain, p, q):
    """Util::getCoordOfIntersectionPoint with the domain outline."""
    upper_left = (domain.xmax, domain.ymin)
    upper_right = (domain.xmax, domain.ymax)
    lower_right = (domain.xmin, domain.ymax)
    lower_left = (domain.xmin, domain.ymin)
    for a, b in ((upper_left, upper_right), (upper_right, lower_right),
                 (lower_right, lower_left), (lower_left, upper_left)):
        if intersect_segments(*p, *q, *a, *b):
            return intersection_of_lines(*p, *q, *a, *b)
    return 0.0, 0.0


def _build_curves(lines, ctx):
    """BoundaryCurveList::makeBoundaryCurvesCoastLine."""
    domain = ctx.domain
    curves = BoundaryCurves()
    nodes = curves.nodes

    def add_between(start, end, ids):
        maximum = min(ctx.coast_line_length(*start),
                      ctx.coast_line_length(*end))
        length = hypot(end[0] - start[0], end[1] - start[1])
        if length <= maximum:
            return
        count = int(length / maximum) + 1
        step_x = (end[0] - start[0]) / count
        step_y = (end[1] - start[1]) / count
        for i in range(1, count):
            ids.append(nodes.add(start[0] + step_x * i,
                                 start[1] + step_y * i, True))

    def coord(node):
        return nodes.x[node], nodes.y[node]

    def domain_outline():
        corners = ((domain.xmax, domain.ymin), (domain.xmax, domain.ymax),
                   (domain.xmin, domain.ymax), (domain.xmin, domain.ymin))
        ids = []
        for k in range(4):
            ids.append(nodes.add(*corners[k], True))
            add_between(corners[k], corners[(k + 1) % 4], ids)
        return ids

    if not lines:
        curves.outer.append(Curve(domain_outline(), SEA))
        return curves

    segments = []
    for line in lines:
        points = line["points"]
        if not line["closed"] or len(points) < 3:
            continue
        count = len(points)
        ids = []
        was_inside = domain.within(*points[-1][:2])
        crosses = False
        first_segment = -1
        for i, (x, y, fixed) in enumerate(points):
            on_boundary = domain.on_boundary(x, y)
            if on_boundary or domain.within(x, y):
                if on_boundary:
                    crosses = True
                elif not was_inside:
                    ids.append(nodes.add(*_domain_crossing(
                        domain, points[i - 1][:2], (x, y)), True))
                    crosses = True
                ids.append(nodes.add(x, y, fixed))
                if i == 0:
                    first_segment = len(segments)
                elif i == count - 1 and crosses and first_segment >= 0:
                    if first_segment >= len(segments):
                        raise ValueError(
                            "A coast line touches the domain boundary without "
                            "leaving the domain (the C++ code crashes here)")
                    ids.extend(segments[first_segment])
                    segments[first_segment], ids = ids, segments[first_segment]
                was_inside = True
            else:
                if was_inside:
                    if i == 0:
                        first_segment = len(segments)
                    ids.append(nodes.add(*_domain_crossing(
                        domain, points[i - 1][:2], (x, y)), True))
                    segments.append(ids)
                    ids = []
                    crosses = True
                was_inside = False
        if not crosses and len(ids) >= 3:
            if is_clockwise(ids, nodes):
                ids.reverse()
                curves.inner.append(Curve(ids, LAND))
            else:
                curves.inner.append(Curve(ids, LAKE))

    if not segments:
        ids = domain_outline()
        curves.outer.append(Curve(ids, SEA if curves.inner else LAND))
        return curves

    # join the pieces along the outline: land polygons, then sea polygons
    ends = [(domain.distance_from_upper_left(*coord(seg[0])),
             domain.distance_from_upper_left(*coord(seg[-1])))
            for seg in segments]
    for backwards, geo_type in ((False, LAND), (True, SEA)):
        if backwards:
            array = sorted(((e, s), k) for k, (s, e) in enumerate(ends))
        else:
            array = sorted(((s, e), k) for k, (s, e) in enumerate(ends))
        head = -1 if backwards else 0     # point where a piece is entered
        tail = 0 if backwards else -1     # point where it is left
        while array:
            stack = []
            ids = []
            current = 0
            while True:
                key, k = array[current]
                piece = segments[k]
                ids.extend(reversed(piece) if backwards else piece)
                stack.append(k)
                position = coord(piece[tail])
                edge = domain.edge_id(*position)
                left_at = key[1]

                following = None
                for j, (next_key, next_k) in enumerate(array):
                    if left_at < next_key[0]:
                        if next_k not in stack:
                            following = j
                        break

                def walk(position, edge):
                    corner = domain.end_coord(edge)
                    add_between(position, corner, ids)
                    ids.append(nodes.add(*corner, True))
                    return corner, domain.next_edge_cw(edge)

                if following is not None:
                    target = coord(segments[array[following][1]][head])
                    target_edge = domain.edge_id(*target)
                    if target_edge < 0:
                        domain.start_coord(target_edge)
                    while edge != target_edge:
                        position, edge = walk(position, edge)
                    add_between(position, target, ids)
                    current = following
                    continue

                first_key, first_k = array[0]
                target = coord(segments[first_k][head])
                target_edge = domain.edge_id(*target)
                if target_edge < 0:
                    domain.start_coord(target_edge)
                if target_edge == edge and first_key[0] < left_at:
                    position, edge = walk(position, edge)
                while edge != target_edge:
                    position, edge = walk(position, edge)
                add_between(position, target, ids)
                break
            curves.outer.append(Curve(ids, geo_type))
            array = [item for item in array if item[1] not in stack]
    return curves


# --------------------------------------------------------------------------
def make_tetra_mesh_step1(params):
    """
    makeTetraMesh -stp 1: boundary curves of the earth surface.

    params: the input keys of femtic_tetra_common.load_context, plus
            COAST_LINES (list, see read_coast_lines) or COAST_LINE_FILE,
            OUT_DIR (str or None).
    Returns {"nodes": (n, 2) [km], "boundary": boundary dict,
             "coast_lines": coarsened lines, "files": [paths]}.
    """
    ctx = load_context(params)
    control = ctx.control
    given = params.get("COAST_LINES")
    if given is None:
        given = read_coast_lines(
            {"FILE": input_path(params, "COAST_LINE_FILE",
                                "coast_line.dat")})["COAST_LINES"]
    sign = -1.0 if control["INVERT_YCOORD"] else 1.0
    lines = []
    for item in given:
        fixed = item.get("FIXED") or [False] * len(item["XY"])
        lines.append({"closed": bool(item["CLOSED"]),
                      "points": [(float(p[0]), sign * float(p[1]), bool(f))
                                 for p, f in zip(item["XY"], fixed)]})

    files = []
    out_dir = params.get("OUT_DIR", ".")

    def write(name, chunks):
        if out_dir is not None:
            path = out_path(out_dir, name)
            write_lines(path, chunks)
            files.append(path)

    write("coastLine_fine.vtk", _coast_vtk_chunks(lines))
    for line in lines:
        _roughen(line, ctx)
    write("coastLine_rough.vtk", _coast_vtk_chunks(lines))

    curves = _build_curves(lines, ctx)
    curves.relate_inner_to_outer()
    curves.relate_sub_inner_to_inner()
    curves.nodes.make_all_fixed()
    if control["EXCHANGE"]:
        curves.exchange_land_and_sea()
    write("boundary_curve_stp1.vtk", curves.vtk_chunks())
    write("boundary_curve_node_stp1.vtk", node_vtk_chunks(curves.nodes))
    write("boundary_curves.stp1", curves.curve_chunks())
    write("boundary_curves_relation.stp1", curves.relation_chunks())
    write("node_bound_curve.stp1", node_table_chunks(curves.nodes))

    return {"nodes": curves.node_array(), "boundary": curves.to_dict(),
            "coast_lines": [{"XY": [p[:2] for p in line["points"]],
                             "CLOSED": line["closed"]} for line in lines],
            "files": files}
