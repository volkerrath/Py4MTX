"""
femtic_tetra_triangulation.py - constrained Delaunay mesher and step 2 of
makeTetraMesh.

Python translation of parts of makeTetraMesh v1.3.2 (C++) by Yoshiya Usui,
MIT License, Copyright (c) 2021; see LICENSE.txt.

Provenance
----------
Author : Claude (Anthropic)
Date   : 2026-12-12
Note   : AI-generated code. Review before production use.

Entry point: make_tetra_mesh_step2(params) (re-exported by
femtic_make_tetra_mesh.py).

The order in which nodes and triangles are created follows the C++ code
exactly, so that the node and triangle numbering is the same. That includes
glibc's rand(), used when the point search leaves the mesh.
"""

import heapq

import numpy as np

from femtic_mesh_common import out_path, write_lines
from femtic_tetra_boundary import (BoundaryCurves, NodeList, node_table_chunks,
                                   node_vtk_chunks, read_node_table,
                                   text_rounded)
from femtic_tetra_common import (
    LAKE, LAND, OUTSIDE, SEA, UNKNOWN, LOC_COAST_LINE, LOC_LAKE,
    LOC_LAKE_LINE, LOC_LAND, LOC_OUT_OF_DOMAIN, LOC_SEA, LOC_UNKNOWN,
    CStream, angle_at, div, hypot, in_circle, input_path, intersect_segments,
    load_context)

INSIDE_TRIANGLE, OUTSIDE_TRIANGLE, ON_EDGE, ON_NODE = 0, 1, 2, 3
# edge number from the sum of its two local node numbers
_EDGE_FROM_SUM = {1: 0, 2: 2, 3: 1}


class GlibcRand:
    """The rand() of glibc with its default seed."""

    def __init__(self, seed=1):
        state = [seed]
        for i in range(1, 31):
            state.append((16807 * state[i - 1]) % 2147483647)
        for i in range(31, 34):
            state.append(state[i - 31])
        for i in range(34, 344):
            state.append((state[i - 31] + state[i - 3]) & 0xFFFFFFFF)
        self.state = state[-31:]

    def __call__(self):
        value = (self.state[0] + self.state[-3]) & 0xFFFFFFFF
        self.state.append(value)
        del self.state[0]
        return value >> 1


class Triangulation:
    """TriangleList: the 2-D mesh of one plane."""

    def __init__(self, ctx, curves=None, rng=None, plane="surface", layer=-1):
        self.ctx = ctx
        self.curves = curves if curves is not None else BoundaryCurves()
        self.rng = rng if rng is not None else GlibcRand()
        self.plane = plane
        self.layer = layer
        self.nodes = NodeList()
        self.tn = []        # node IDs of each triangle
        self.ta = []        # adjacent triangle across edge (i, i+1)
        self.te = []        # edge number seen from the adjacent triangle
        self.dom = []       # domain type
        self.sat = []       # satisfies the edge-length criterion
        self.tri2bc = {}    # mesh node -> boundary-curve node
        self.bc2tri = {}    # boundary-curve node -> mesh node

    def max_length(self, x, y):
        """Control::calcMaximumEdgeLength for the plane of this mesh."""
        return self.ctx.plane_length(x, y, self.plane, self.layer)

    def _new_triangle(self, nodes, adjacent, edges, domain):
        self.tn.append(list(nodes))
        self.ta.append(list(adjacent))
        self.te.append(list(edges))
        self.dom.append(domain)
        self.sat.append(False)

    def _link(self, triangle, edge, other, other_edge):
        if triangle < 0:
            raise RuntimeError("Missing neighbour (broken mesh)")
        self.ta[triangle][edge] = other
        self.te[triangle][edge] = other_edge

    # -- point location -------------------------------------------------------
    def _locate(self, t, x, y):
        """Triangle::doesLocateInTriangle. Returns (type, side)."""
        node_x, node_y = self.nodes.x, self.nodes.y
        n0, n1, n2 = self.tn[t]
        x0, y0 = node_x[n0], node_y[n0]
        x1, y1 = node_x[n1], node_y[n1]
        x2, y2 = node_x[n2], node_y[n2]
        eps = 1.0e-9
        det0 = (x1 - x0) * (y - y0) - (y1 - y0) * (x - x0)
        det1 = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
        det2 = (x0 - x2) * (y - y2) - (y0 - y2) * (x - x2)
        if det0 > -eps and det1 > -eps and det2 > -eps:
            z0, z1, z2 = abs(det0) < eps, abs(det1) < eps, abs(det2) < eps
            if z0 and z1:
                return ON_NODE, 1
            if z1 and z2:
                return ON_NODE, 2
            if z2 and z0:
                return ON_NODE, 0
            if z0:
                return ON_EDGE, 0
            if z1:
                return ON_EDGE, 1
            if z2:
                return ON_EDGE, 2
            return INSIDE_TRIANGLE, -1
        cx = (x0 + x1 + x2) / 3.0
        cy = (y0 + y1 + y2) / 3.0
        adjacent = self.ta[t]
        side = -1
        if intersect_segments(x0, y0, x1, y1, cx, cy, x, y):
            side = adjacent[0]
            if side >= 0:
                return OUTSIDE_TRIANGLE, side
        if intersect_segments(x1, y1, x2, y2, cx, cy, x, y):
            side = adjacent[1]
            if side >= 0:
                return OUTSIDE_TRIANGLE, side
        if intersect_segments(x2, y2, x0, y0, cx, cy, x, y):
            side = adjacent[2]
        return OUTSIDE_TRIANGLE, side

    def _search(self, x, y):
        """
        Returns (ID, side, type); the ID is a node for ON_NODE and a triangle
        otherwise. The walk always starts at triangle 0, as in the C++ code.
        """
        count = len(self.tn)
        t = 0
        locate = self._locate
        for _ in range(count):
            kind, side = locate(t, x, y)
            if kind == OUTSIDE_TRIANGLE:
                t = side if side >= 0 else self.rng() % count
                continue
            if kind == ON_NODE:
                return self.tn[t][side], side, kind
            return t, side, kind
        for t in range(count):
            kind, side = locate(t, x, y)
            if kind == ON_NODE:
                return self.tn[t][side], side, kind
            if kind != OUTSIDE_TRIANGLE:
                return t, side, kind
        raise RuntimeError(f"Triangle enclosing ({x}, {y}) is not found")

    # -- insertion ------------------------------------------------------------
    def insert(self, x, y, boundary_node=-1):
        """insertNewNodeAndFlip. Returns (node ID, location type)."""
        found, side, kind = self._search(x, y)
        if kind == ON_NODE:
            return found, kind
        t = found
        nodes = self.nodes
        new = nodes.add(x, y, False)
        if boundary_node >= 0:
            self.tri2bc.setdefault(new, boundary_node)
            self.bc2tri.setdefault(boundary_node, new)
        new1 = len(self.tn)
        new2 = new1 + 1
        n = list(self.tn[t])
        a = list(self.ta[t])
        e = list(self.te[t])
        domain = self.dom[t]
        add, erase = nodes.add_triangle, nodes.erase_triangle

        if side < 0:
            self.tn[t] = [new, n[0], n[1]]
            self.ta[t] = [new2, a[0], new1]
            self.te[t] = [2, e[0], 0]
            self.sat[t] = False
            self._new_triangle((new, n[1], n[2]), (t, a[1], new2),
                               (2, e[1], 0), domain)
            self._new_triangle((new, n[2], n[0]), (new1, a[2], t),
                               (2, e[2], 0), domain)
            if a[0] >= 0:
                self._link(a[0], e[0], t, 1)
            if a[1] >= 0:
                self._link(a[1], e[1], new1, 1)
            if a[2] >= 0:
                self._link(a[2], e[2], new2, 1)
            stack = [t, new1, new2]
            add(new, t)
            add(new, new1)
            add(new, new2)
            add(n[0], new2)
            add(n[1], new1)
            erase(n[2], t)
            add(n[2], new1)
            add(n[2], new2)
        else:
            s = side
            u = a[s]
            if u < 0:
                raise RuntimeError("A point lies on the outline of the super "
                                   "triangle")
            su = e[s]
            m = list(self.tn[u])
            b = list(self.ta[u])
            f = list(self.te[u])
            domain_u = self.dom[u]
            self.tn[t] = [new, n[(s + 2) % 3], n[s]]
            self.ta[t] = [new1, a[(s + 2) % 3], u]
            self.te[t] = [2, e[(s + 2) % 3], 0]
            self.sat[t] = False
            self.tn[u] = [new, m[(su + 1) % 3], m[(su + 2) % 3]]
            self.ta[u] = [t, b[(su + 1) % 3], new2]
            self.te[u] = [2, f[(su + 1) % 3], 0]
            self.sat[u] = False
            self._new_triangle(
                (new, n[(s + 1) % 3], n[(s + 2) % 3]),
                (new2, a[(s + 1) % 3], t), (2, e[(s + 1) % 3], 0), domain)
            self._new_triangle(
                (new, m[(su + 2) % 3], m[su]),
                (u, b[(su + 2) % 3], new1), (2, f[(su + 2) % 3], 0), domain_u)
            for neighbour, edge, target in (
                    (a[(s + 2) % 3], e[(s + 2) % 3], t),
                    (b[(su + 1) % 3], f[(su + 1) % 3], u),
                    (a[(s + 1) % 3], e[(s + 1) % 3], new1),
                    (b[(su + 2) % 3], f[(su + 2) % 3], new2)):
                if neighbour >= 0:
                    self._link(neighbour, edge, target, 1)
            stack = [t, u, new1, new2]
            add(new, t)
            add(new, u)
            add(new, new1)
            add(new, new2)
            erase(n[(s + 1) % 3], t)
            erase(n[(s + 1) % 3], u)
            add(n[(s + 1) % 3], new1)
            add(n[(s + 1) % 3], new2)
            add(n[(s + 2) % 3], new1)
            add(m[(su + 2) % 3], new2)
        self._flip_edges(x, y, stack)
        return new, kind

    def _flip_edges(self, x, y, stack):
        """edgeFlipping after the insertion of (x, y)."""
        tn, ta, te = self.tn, self.ta, self.te
        node_x, node_y = self.nodes.x, self.nodes.y
        tri2bc = self.tri2bc
        is_pair = self.curves.is_pair
        add, erase = self.nodes.add_triangle, self.nodes.erase_triangle
        limit = len(tn) * 10
        count = 0
        while stack:
            count += 1
            if count > limit:
                raise RuntimeError("Edge flipping does not end")
            t = stack[-1]
            u = ta[t][1]
            eu = te[t][1]
            if u < 0:
                stack.pop()
                continue
            n = list(tn[t])
            if (n[1] in tri2bc and n[2] in tri2bc
                    and is_pair(tri2bc[n[1]], tri2bc[n[2]])):
                stack.pop()
                continue
            a = list(ta[t])
            m = list(tn[u])
            b = list(ta[u])
            f = list(te[u])
            if not in_circle(node_x[m[0]], node_y[m[0]],
                             node_x[m[1]], node_y[m[1]],
                             node_x[m[2]], node_y[m[2]], x, y):
                stack.pop()
                continue
            i1 = (eu + 1) % 3
            i2 = (eu + 2) % 3
            tn[t][2] = m[i2]
            ta[t][1] = b[i1]
            ta[t][2] = u
            te[t][1] = f[i1]
            te[t][2] = 0
            tn[u] = [n[0], m[i2], n[2]]
            ta[u] = [t, b[i2], a[2]]
            te[u] = [2, f[i2], 0]
            self._link(a[0], 2, t, 0)
            self._link(a[2], 0, u, 2)
            if b[i1] >= 0:
                self._link(b[i1], f[i1], t, 1)
            if b[i2] >= 0:
                self._link(b[i2], f[i2], u, 1)
            add(n[0], u)
            erase(n[1], u)
            erase(n[2], t)
            add(m[i2], t)
            if u not in stack:
                stack.append(u)

    # -- constraint recovery --------------------------------------------------
    def _elements_between(self, node0, node1):
        """searchElemBetweenNodes: triangles crossed by segment 0-1."""
        tn = self.tn
        node_x, node_y = self.nodes.x, self.nodes.y
        x0, y0 = node_x[node0], node_y[node0]
        x1, y1 = node_x[node1], node_y[node1]

        def crosses(a, b):
            return intersect_segments(x0, y0, x1, y1, node_x[a], node_y[a],
                                      node_x[b], node_y[b])

        found = []
        t = edge = -1
        for t in list(self.nodes.triangles[node0]):
            others = []
            for i in range(3):
                node = tn[t][i]
                if node == node0:
                    continue
                if node == node1:
                    return found
                others.append(i)
            if len(others) != 2:
                raise RuntimeError("Broken triangle")
            if crosses(tn[t][others[0]], tn[t][others[1]]):
                found.append(t)
                edge = _EDGE_FROM_SUM[others[0] + others[1]]
                break
        if not found:
            raise RuntimeError("A boundary segment crosses no triangle")
        for _ in range(len(tn)):
            previous_edge = self.te[t][edge]
            t = self.ta[t][edge]
            if t < 0:
                raise RuntimeError("A boundary segment leaves the mesh")
            if tn[t][(previous_edge + 2) % 3] == node1:
                found.append(t)
                return found
            for i in range(3):
                if i == previous_edge:
                    continue
                pair = (i, (i + 1) % 3)
                a, b = tn[t][pair[0]], tn[t][pair[1]]
                if a == node1 or b == node1:
                    return found
                if crosses(a, b):
                    found.append(t)
                    edge = _EDGE_FROM_SUM[pair[0] + pair[1]]
        raise RuntimeError("Search along a boundary segment does not end")

    def _recover(self, node0, node1):
        triangles = self._elements_between(node0, node1)
        if not triangles:
            return
        if len(triangles) == 2:
            self._flip_two(triangles, node0, node1)
        else:
            self._refill(triangles, node0, node1)

    def _flip_two(self, triangles, start, end):
        """flipEdgeOfTwoTriangles."""
        tn, ta, te = self.tn, self.ta, self.te
        t = u = -1
        for i in range(3):
            if tn[triangles[0]][i] == start:
                t, u = triangles
                break
            if tn[triangles[1]][i] == start:
                u, t = triangles
                break
        if t < 0 or u < 0 or u not in ta[t]:
            raise RuntimeError("Cannot flip the edge of two triangles")
        edge = ta[t].index(u)
        n, a, e = list(tn[t]), list(ta[t]), list(te[t])
        m, b, f = list(tn[u]), list(ta[u]), list(te[u])
        eu = e[edge]
        tn[t] = [start, n[edge], end]
        outer1, outer2 = a[(edge + 2) % 3], b[(eu + 1) % 3]
        ta[t] = [outer1, outer2, u]
        edge1, edge2 = e[(edge + 2) % 3], f[(eu + 1) % 3]
        te[t] = [edge1, edge2, 0]
        if outer1 >= 0:
            self._link(outer1, edge1, t, 0)
        if outer2 >= 0:
            self._link(outer2, edge2, t, 1)
        tn[u] = [start, end, m[eu]]
        outer3, outer4 = b[(eu + 2) % 3], a[(edge + 1) % 3]
        ta[u] = [t, outer3, outer4]
        edge3, edge4 = f[(eu + 2) % 3], e[(edge + 1) % 3]
        te[u] = [2, edge3, edge4]
        if outer3 >= 0:
            self._link(outer3, edge3, u, 1)
        if outer4 >= 0:
            self._link(outer4, edge4, u, 2)
        self.nodes.add_triangle(start, u)
        self.nodes.add_triangle(end, t)
        self.nodes.erase_triangle(n[edge], u)
        self.nodes.erase_triangle(m[eu], t)

    def _refill(self, triangles, start, end):
        """Re-triangulate the polygon on both sides of segment start-end."""
        tn, ta, te = self.tn, self.ta, self.te
        node_x, node_y = self.nodes.x, self.nodes.y
        inside = set(triangles)
        surrounding = []

        def walk(first, last):
            group = [first]
            t = -1
            for candidate in triangles:
                if first in tn[candidate]:
                    t = candidate
                    break
            if t < 0:
                raise RuntimeError("Polygon node is not found")
            node = first
            count = 0
            while node != last:
                count += 1
                if count > len(triangles):
                    raise RuntimeError("Walk around the polygon does not end")
                if node not in tn[t]:
                    raise RuntimeError("Broken polygon")
                local = tn[t].index(node)
                adjacent = ta[t][local]
                following = tn[t][(local + 1) % 3]
                if adjacent not in inside:
                    group.append(following)
                    surrounding.append((adjacent, te[t][local]))
                    t = ta[t][(local + 1) % 3]
                    node = following
                else:
                    t = adjacent
            return group

        group1 = walk(start, end)
        group2 = walk(end, start)

        for t in triangles:
            n, a, e = list(tn[t]), list(ta[t]), list(te[t])
            if n[0] < 0:
                raise RuntimeError("A triangle occurs twice in a polygon")
            for i in range(3):
                tn[t][i] = -1
                ta[t][i] = -1
                te[t][i] = -1
                if a[i] >= 0:
                    self._link(a[i], e[i], -1, -1)
                self.nodes.erase_triangle(n[i], t)

        used = 0
        for group in (group1, group2):
            if len(group) < 3:
                raise RuntimeError("Degenerate polygon")
            i = 0
            count = 0
            while len(group) >= 3:
                count += 1
                if count >= 10000:
                    raise RuntimeError("Polygon cannot be filled")
                size = len(group)
                n0 = group[i]
                n1 = group[(i + 1) % size]
                n2 = group[(i + 2) % size]
                if ((node_x[n1] - node_x[n0]) * (node_y[n2] - node_y[n0])
                        - (node_y[n1] - node_y[n0])
                        * (node_x[n2] - node_x[n0])) > 0:
                    t = triangles[used]
                    tn[t] = [n0, n1, n2]
                    for node in (n0, n1, n2):
                        self.nodes.add_triangle(node, t)
                    group.remove(n1)
                    used += 1
                i = (i + 1) % len(group)

        # adjacency
        for t in triangles:
            for i in range(3):
                if ta[t][i] >= 0:
                    continue
                a, b = tn[t][i], tn[t][(i + 1) % 3]
                for u in triangles:
                    if u == t:
                        continue
                    for j in range(3):
                        c, d = tn[u][j], tn[u][(j + 1) % 3]
                        if (a == c and b == d) or (a == d and b == c):
                            self._link(t, i, u, j)
                            self._link(u, j, t, i)
                for u, j in surrounding:
                    if u < 0:
                        raise RuntimeError("Polygon reaches the super "
                                           "triangle")
                    c, d = tn[u][j], tn[u][(j + 1) % 3]
                    if (a == c and b == d) or (a == d and b == c):
                        self._link(t, i, u, j)
                        self._link(u, j, t, i)

    # -- initial mesh ---------------------------------------------------------
    def add_super_triangle(self):
        ctx = self.ctx
        length, cx, cy = ctx.super_triangle(self.plane)
        corners = ((cx - 1.0 * length, cy - 1.73 * length),
                   (cx + 2.0 * length, cy),
                   (cx - 1.0 * length, cy + 1.73 * length))
        ids = [self.nodes.add(x, y, False) for x, y in corners]
        self._new_triangle(ids, (-1, -1, -1), (-1, -1, -1), UNKNOWN)
        for node in ids:
            self.nodes.add_triangle(node, 0)

    def _insert_loop(self, curve):
        """Insert the points of one boundary curve and recover its edges."""
        points = self.curves.nodes
        first_id = curve.nodes[0]
        first, _ = self.insert(points.x[first_id], points.y[first_id],
                               first_id)
        previous = first
        for boundary_node in curve.nodes[1:]:
            node, kind = self.insert(points.x[boundary_node],
                                     points.y[boundary_node], boundary_node)
            if kind == ON_NODE:
                previous = node
                continue
            self._recover(previous, node)
            previous = node
        self._recover(previous, first)

    def make_rough_triangles(self):
        curves = self.curves
        for i_outer, outer in enumerate(curves.outer):
            self._insert_loop(outer)
            table = curves.outer_to_inner
            for i_inner in (table[i_outer] if table is not None else []):
                self._insert_loop(curves.inner[i_inner])
                sub = curves.inner_to_sub
                for i_sub in (sub[i_inner] if sub is not None else []):
                    self._insert_loop(curves.sub_inner[i_sub])

    # -- domain types ---------------------------------------------------------
    def _shared_triangles(self, node0, node1):
        """getTriangleShareTwoNodes: (left, right) of the edge 0-1."""
        x, y = self.nodes.x, self.nodes.y
        left = right = -1
        for t in self.nodes.triangles[node0]:
            i0 = i1 = other = -1
            for i, node in enumerate(self.tn[t]):
                if node == node0:
                    i0 = i
                elif node == node1:
                    i1 = i
                else:
                    other = node
            if i0 < 0 or i1 < 0:
                continue
            if ((x[node1] - x[node0]) * (y[other] - y[node0])
                    - (y[node1] - y[node0]) * (x[other] - x[node0])) > 0:
                right = t
            else:
                left = t
            if right >= 0 and left >= 0 and left != right:
                return left, right
            if self.ta[t][_EDGE_FROM_SUM[i0 + i1]] < 0 \
                    and (right >= 0 or left >= 0):
                return left, right
        raise RuntimeError("A boundary edge is missing from the mesh (do the "
                           "boundary curves cross each other?)")

    def _mesh_node(self, boundary_node):
        node = self.bc2tri.get(boundary_node)
        if node is None:
            raise RuntimeError("A boundary node is not a node of the mesh")
        return node

    def _paint_curve(self, curve, clockwise):
        inner, outer = [], set()
        previous = self._mesh_node(curve.nodes[-1])
        for boundary_node in curve.nodes:
            node = self._mesh_node(boundary_node)
            left, right = self._shared_triangles(previous, node)
            inside = right if clockwise else left
            if inside < 0:
                raise RuntimeError("No triangle inside a boundary edge")
            inner.append(inside)
            outer.add(left if clockwise else right)
            previous = node
        found = set(inner)
        front = list(found)
        ta = self.ta
        while front:
            following = []
            for t in front:
                for u in ta[t]:
                    if u < 0 or u in outer or u in found:
                        continue
                    found.add(u)
                    following.append(u)
            front = following
        for t in found:
            self.dom[t] = curve.type

    def assign_domain_types(self):
        curves = self.curves
        self.dom = [OUTSIDE] * len(self.tn)
        for i_outer, outer in enumerate(curves.outer):
            self._paint_curve(outer, True)
            table = curves.outer_to_inner
            for i_inner in (table[i_outer] if table is not None else []):
                self._paint_curve(curves.inner[i_inner], False)
                sub = curves.inner_to_sub
                for i_sub in (sub[i_inner] if sub is not None else []):
                    self._paint_curve(curves.sub_inner[i_sub], False)

    # -- refinement -----------------------------------------------------------
    def refine_long_edges(self):
        control = self.ctx.control
        alpha, beta = control["ALPHA"], control["BETA"]
        x, y = self.nodes.x, self.nodes.y
        max_length = self.max_length
        self.sat = [False] * len(self.tn)
        for _ in range(int(control["ITER_MAX"][0])):
            new_x = np.empty(1024)
            new_y = np.empty(1024)
            count = 0
            for t in range(len(self.tn)):
                if self.sat[t] or self.dom[t] in (OUTSIDE, UNKNOWN):
                    continue
                n = self.tn[t]
                limits = [max_length(x[k], y[k]) for k in n]
                for i in range(3):
                    j = (i + 1) % 3
                    if hypot(x[n[i]] - x[n[j]], y[n[i]] - y[n[j]]) \
                            > alpha * min(limits[i], limits[j]):
                        break
                else:
                    self.sat[t] = True
                    continue
                cx = (x[n[0]] + x[n[1]] + x[n[2]]) / 3.0
                cy = (y[n[0]] + y[n[1]] + y[n[2]]) / 3.0
                closest = beta * max_length(cx, cy)
                if any(hypot(cx - x[k], cy - y[k]) < closest for k in n):
                    continue
                if count and np.any(np.hypot(cx - new_x[:count],
                                             cy - new_y[:count]) < closest):
                    continue
                if count == new_x.size:
                    new_x = np.concatenate((new_x, np.empty(count)))
                    new_y = np.concatenate((new_y, np.empty(count)))
                new_x[count] = cx
                new_y[count] = cy
                count += 1
            if not count:
                return
            for cx, cy in zip(new_x[:count].tolist(), new_y[:count].tolist()):
                self.insert(cx, cy)

    def _large_angle_candidate(self, t, heap, pending, max_angle, beta):
        """insertNodePairToContainer."""
        if self.dom[t] in (OUTSIDE, UNKNOWN):
            return
        x, y = self.nodes.x, self.nodes.y
        n = self.tn[t]
        points = [(x[k], y[k]) for k in n]
        largest, at = 0.0, 0
        for i in range(3):
            a, b, c = points[(i + 2) % 3], points[i], points[(i + 1) % 3]
            angle = abs(angle_at(a[0], a[1], b[0], b[1], c[0], c[1]))
            if angle > largest:
                largest, at = angle, i
        if largest <= max_angle:
            return
        i0, i1 = (at + 1) % 3, (at + 2) % 3
        mx = 0.5 * (points[i0][0] + points[i1][0])
        my = 0.5 * (points[i0][1] + points[i1][1])
        # the C++ code does not pass the layer index here
        closest = beta * self.ctx.plane_length(mx, my, self.plane)
        for px, py in points:
            if hypot(mx - px, my - py) < closest:
                return
        u = self.ta[t][(at + 1) % 3]
        if u >= 0:
            for k in self.tn[u]:
                if hypot(mx - x[k], my - y[k]) < closest:
                    return
        if largest not in pending:     # the C++ std::map keeps the first one
            pending[largest] = (n[i0], n[i1])
            heapq.heappush(heap, -largest)

    def refine_large_angles(self, keep_boundary=False):
        control = self.ctx.control
        max_angle = 3.14159265359 / 180.0 * control["MAX_ANGLE"]
        beta = control["BETA"]
        heap, pending = [], {}
        for t in range(len(self.tn)):
            self._large_angle_candidate(t, heap, pending, max_angle, beta)
        curves = self.curves
        x, y = self.nodes.x, self.nodes.y
        for _ in range(int(control["ITER_MAX"][1])):
            if not pending:
                return
            node0, node1 = pending.pop(-heapq.heappop(heap))
            bc0 = self.tri2bc.get(node0, -1)
            bc1 = self.tri2bc.get(node1, -1)
            added = -1
            if bc0 >= 0 and bc1 >= 0:
                if keep_boundary:
                    continue
                added = curves.add_node_between(bc0, bc1)
            mx = 0.5 * (x[node0] + x[node1])
            my = 0.5 * (y[node0] + y[node1])
            node, kind = self.insert(mx, my, added)
            if kind != ON_EDGE:
                if added >= 0:
                    curves.remove_node(added)
                continue
            for t in list(self.nodes.triangles[node]):
                self._large_angle_candidate(t, heap, pending, max_angle, beta)

    def assign_locations(self):
        """assignLocationToNodes."""
        location = self.nodes.location
        by_domain = {SEA: LOC_SEA, LAND: LOC_LAND, LAKE: LOC_LAKE,
                     OUTSIDE: LOC_OUT_OF_DOMAIN}
        for t, nodes in enumerate(self.tn):
            domain = self.dom[t]
            if domain == UNKNOWN:
                raise RuntimeError("Domain type of a triangle is unknown")
            here = by_domain.get(domain, LOC_UNKNOWN)
            for node in nodes:
                if location[node] == LOC_UNKNOWN:
                    location[node] = here
            for i in range(3):
                u = self.ta[t][i]
                if u >= 0 and self.dom[u] != domain:
                    line = (LOC_LAKE_LINE if LAKE in (domain, self.dom[u])
                            else LOC_COAST_LINE)
                    location[nodes[i]] = line
                    location[nodes[(i + 1) % 3]] = line

    def refine_triangles_on_coast(self):
        """insertNodeToTriangleWithAllNodesOnCoast."""
        x, y = self.nodes.x, self.nodes.y
        location = self.nodes.location
        for _ in range(1000):
            centres = []
            for t, nodes in enumerate(self.tn):
                if self.dom[t] not in (SEA, LAKE):
                    continue
                if all(location[k] in (LOC_COAST_LINE, LOC_LAKE_LINE)
                       for k in nodes):
                    centres.append((
                        (x[nodes[0]] + x[nodes[1]] + x[nodes[2]]) / 3.0,
                        (y[nodes[0]] + y[nodes[1]] + y[nodes[2]]) / 3.0))
            for cx, cy in centres:
                self.insert(cx, cy)
            pairs = []
            for domain, line in ((SEA, LOC_COAST_LINE),
                                 (LAKE, LOC_LAKE_LINE)):
                for t, nodes in enumerate(self.tn):
                    if self.dom[t] != domain:
                        continue
                    on_line = [k for k in nodes if location[k] == line]
                    if len(on_line) != 2:
                        continue
                    a, b = on_line
                    if (a in self.tri2bc and b in self.tri2bc
                            and self.curves.is_pair(self.tri2bc[a],
                                                    self.tri2bc[b])):
                        continue
                    pairs.append((min(a, b), max(a, b)))
            pairs = sorted(set(pairs))
            middles = [(0.5 * (x[a] + x[b]), 0.5 * (y[a] + y[b]))
                       for a, b in pairs]
            for mx, my in middles:
                self.insert(mx, my)
            if not centres and not middles:
                return

    def laplacian(self):
        x, y = self.nodes.x, self.nodes.y
        tn = self.tn
        node_tris = self.nodes.triangles
        tri2bc = self.tri2bc
        for _ in range(int(self.ctx.control["LAPLACIAN"])):
            for node in range(len(x)):
                if tri2bc.get(node, -1) >= 0:
                    continue
                triangles = node_tris[node]
                around = set()
                for t in triangles:
                    around.update(tn[t])
                around.discard(node)
                old_x, old_y = x[node], y[node]
                new_x = new_y = 0.0
                for k in sorted(around):
                    new_x += x[k]
                    new_y += y[k]
                x[node] = div(new_x, len(around))
                y[node] = div(new_y, len(around))
                for t in triangles:
                    a, b, c = tn[t]
                    if ((x[b] - x[a]) * (y[c] - y[a])
                            - (y[b] - y[a]) * (x[c] - x[a])) < 1.0e-6:
                        x[node], y[node] = old_x, old_y
                        break

    # -- files ----------------------------------------------------------------
    def height_deviation(self):
        """calcDeviationOfHeight."""
        x, y, z = self.nodes.x, self.nodes.y, self.nodes.z
        total = [0.0] * len(x)
        count = [0] * len(x)
        for n0, n1, n2 in self.tn:
            for a, b, c in ((n0, n1, n2), (n1, n2, n0), (n2, n0, n1)):
                total[a] += div(z[a] - z[b], hypot(x[a] - x[b], y[a] - y[b]))
                total[a] += div(z[a] - z[c], hypot(x[a] - x[c], y[a] - y[c]))
                count[a] += 2
        return [abs(div(s, float(n))) for s, n in zip(total, count)]

    def vtk_chunks(self):
        nodes = self.nodes
        n = len(nodes)
        m = len(self.tn)
        yield ("# vtk DataFile Version 2.0\nSurfaceTriangles\nASCII\n"
               "DATASET UNSTRUCTURED_GRID\n")
        yield f"POINTS {n} float\n"
        for p in zip(nodes.x, nodes.y, nodes.z):
            yield "%15.6e%15.6e%15.6e\n" % p
        yield f"CELLS {m} {m * 4}\n"
        for t in self.tn:
            yield "%10d%10d%10d%10d\n" % (3, t[0], t[1], t[2])
        yield f"CELL_TYPES {m}\n"
        yield ("%10d\n" % 5) * m
        yield f"CELL_DATA {m}\nSCALARS DomainType int\nLOOKUP_TABLE default\n"
        for domain in self.dom:
            yield "%10d\n" % domain
        yield "SCALARS TriangleSerial int\nLOOKUP_TABLE default\n"
        for i in range(m):
            yield "%10d\n" % i
        yield f"POINT_DATA {n}\nSCALARS Height float\nLOOKUP_TABLE default\n"
        for value in np.array(nodes.z, dtype=np.float32).tolist():
            yield "%15.6e\n" % value
        yield "SCALARS HeightDeviation float\nLOOKUP_TABLE default\n"
        with np.errstate(over="ignore"):
            deviation = np.array(self.height_deviation(),
                                 dtype=np.float32).tolist()
        for value in deviation:
            yield "%15.6e\n" % value
        yield "SCALARS NodeSerial int\nLOOKUP_TABLE default\n"
        for i in range(n):
            yield "%15d\n" % i

    def create_surface_triangles(self, write=lambda name, chunks: None):
        """createSurfaceTriangles; 'write' receives the VTK snapshots."""
        def snapshot(stage):
            write(f"surface_triangle.{stage}.vtk", self.vtk_chunks())

        self.add_super_triangle()
        self.make_rough_triangles()
        snapshot("rough")
        self.assign_domain_types()
        snapshot("rough.domain")
        self.refine_long_edges()
        snapshot("refine1_last")
        self.refine_large_angles()
        snapshot("refine2_last")
        self.assign_locations()
        self.refine_triangles_on_coast()
        snapshot("refine3_last")
        self.laplacian()
        snapshot("laplacian_last")

    # -- intermediate files ---------------------------------------------------
    def step2_triangles(self):
        """The triangles inside the domain, numbered as in the .stp2 file."""
        keep = [t for t, d in enumerate(self.dom)
                if d not in (OUTSIDE, UNKNOWN)]
        new_id = {t: i for i, t in enumerate(keep)}
        nodes, neighbors, edges, types = [], [], [], []
        for t in keep:
            nodes.append([k - 3 for k in self.tn[t]])
            neighbors.append([new_id.get(u, -1) for u in self.ta[t]])
            edges.append([self.te[t][i] if self.ta[t][i] in new_id else -1
                          for i in range(3)])
            types.append(self.dom[t])
        return {"nodes": nodes, "neighbors": neighbors, "edges": edges,
                "type": types}

    def set_triangles(self, table):
        for n, a, e, d in zip(table["nodes"], table["neighbors"],
                              table["edges"], table["type"]):
            self._new_triangle([int(v) for v in n], [int(v) for v in a],
                               [int(v) for v in e], int(d))

    def relate_nodes_to_triangles(self):
        for t, nodes in enumerate(self.tn):
            for node in nodes:
                self.nodes.add_triangle(node, t)


def triangle_table_chunks(table):
    """triangle_list.stp* format."""
    yield "%10d\n" % len(table["type"])
    for i, (n, a, e, d) in enumerate(zip(table["nodes"], table["neighbors"],
                                         table["edges"], table["type"])):
        yield ("%10d" * 11 + "\n") % (i, *n, *a, *e, d)


def read_triangle_table(path):
    stream = CStream(path)
    table = {"nodes": [], "neighbors": [], "edges": [], "type": []}
    for i in range(stream.integer()):
        if stream.integer() != i:
            raise ValueError(f"Triangle ID of {path} is wrong")
        for key in ("nodes", "neighbors", "edges"):
            table[key].append([stream.integer() for _ in range(3)])
        table["type"].append(stream.integer())
    return table


def node_map_chunks(mapping, offset=0):
    """node_curves2mesh.stp* format."""
    yield "%10d\n" % len(mapping)
    for key in sorted(mapping):
        yield "%10d%10d\n" % (key, mapping[key] - offset)


def read_node_map(path):
    stream = CStream(path)
    mapping = {}
    for _ in range(stream.integer()):
        key, value = stream.integer(-1), stream.integer(-1)
        mapping.setdefault(key, value)
    return mapping


# --------------------------------------------------------------------------
def make_tetra_mesh_step2(params):
    """
    makeTetraMesh -stp 2: 2-D mesh of the earth surface.

    params: the input keys of femtic_tetra_common.load_context, plus
            STEP1 (result of make_tetra_mesh_step1) or, without it, the files
            boundary_curves.stp1, boundary_curves_relation.stp1 and
            node_bound_curve.stp1 in IN_DIR,
            OUT_DIR (str or None),
            WRITE_STAGE_VTK (bool, default True): surface_triangle.*.vtk.
    Returns {"nodes": (n, 2) [km], "triangles": {"nodes", "neighbors",
             "edges", "type"}, "boundary": boundary dict,
             "boundary_nodes": (m, 2), "curves_to_mesh": {boundary node: node},
             "files": [paths]}.
    """
    ctx = load_context(params)
    curves = BoundaryCurves()
    previous = params.get("STEP1")
    if previous is None:
        curves.read_curves(input_path(params, "CURVES_FILE",
                                      "boundary_curves.stp1"))
        curves.read_relations(input_path(params, "RELATION_FILE",
                                         "boundary_curves_relation.stp1"))
        curves.nodes = read_node_table(input_path(params, "CURVE_NODE_FILE",
                                                  "node_bound_curve.stp1"))
    else:
        curves.set_from_dict(previous["boundary"])
        for x, y in np.asarray(previous["nodes"], dtype=float).tolist():
            curves.nodes.add(x, y, True)

    files = []
    out_dir = params.get("OUT_DIR", ".")

    def write(name, chunks):
        if out_dir is not None:
            path = out_path(out_dir, name)
            write_lines(path, chunks)
            files.append(path)

    mesh = Triangulation(ctx, curves)
    if params.get("WRITE_STAGE_VTK", True) and out_dir is not None:
        mesh.create_surface_triangles(write)
    else:
        mesh.create_surface_triangles()

    table = mesh.step2_triangles()
    write("triangle_list.stp2", triangle_table_chunks(table))
    write("node_mesh.stp2", node_table_chunks(mesh.nodes, first=3))
    write("boundary_curve_stp2.vtk", curves.vtk_chunks())
    write("boundary_curve_node_stp2.vtk", node_vtk_chunks(curves.nodes))
    write("boundary_curves.stp2", curves.curve_chunks())
    write("boundary_curves_relation.stp2", curves.relation_chunks())
    write("node_bound_curve.stp2", node_table_chunks(curves.nodes))
    write("node_curves2mesh.stp2", node_map_chunks(mesh.bc2tri, offset=3))

    nodes = np.array([[text_rounded(a), text_rounded(b)] for a, b
                      in zip(mesh.nodes.x[3:], mesh.nodes.y[3:])])
    return {"nodes": nodes, "triangles": table, "boundary": curves.to_dict(),
            "boundary_nodes": curves.node_array(),
            "curves_to_mesh": {k: v - 3 for k, v in mesh.bc2tri.items()},
            "files": files}
