"""
femtic_tetra_plc.py - step 4 of makeTetraMesh: piecewise linear complex
(output.poly, the TetGen input) built from the 2-D mesh with topography.

Python translation of parts of makeTetraMesh v1.3.2 (C++) by Yoshiya Usui,
MIT License, Copyright (c) 2021; see LICENSE.txt.

Provenance
----------
Author : Claude (Anthropic)
Date   : 2026-12-12
Note   : AI-generated code. Review before production use.

Entry point: make_tetra_mesh_step4(params) (re-exported by
femtic_make_tetra_mesh.py).
"""

import math
import os

import numpy as np

from femtic_mesh_common import out_path, write_lines
from femtic_tetra_boundary import (BoundaryCurves, Curve, NodeList,
                                   read_node_table)
from femtic_tetra_common import (
    AIR, LAKE, LAND, OUTSIDE, SEA, UNKNOWN, LOC_COAST_LINE, LOC_LAKE_LINE,
    CStream, div, input_path, load_context)
from femtic_tetra_surface import lake_of_curve_nodes, read_lake_data
from femtic_tetra_triangulation import (GlibcRand, Triangulation,
                                        read_node_map, read_triangle_table)

# corners of the analysis domain
XPLUS_YMINUS, XPLUS_YPLUS, XMINUS_YPLUS, XMINUS_YMINUS = 0, 1, 2, 3
# additional corner nodes: level + corner
TOP, SURFACE, BOTTOM = 0, 4, 8
# additional nodes on edges of the model
XMINUS_TOP, YMINUS_TOP, XPLUS_TOP, YPLUS_TOP = 0, 1, 2, 3
XMINUS_BOTTOM, YMINUS_BOTTOM, XPLUS_BOTTOM, YPLUS_BOTTOM = 4, 5, 6, 7
VERTICAL_AIR, VERTICAL_LAND = 8, 16


def _c_int(value):
    """static_cast<int> of a double on x86-64."""
    if not math.isfinite(value) or not -2147483649.0 < value < 2147483648.0:
        return -2147483648
    return int(value)


def geometric_terms(first, last, total):
    """
    Util::calculateTermsOfGeometricProgressionExceptLast: distances of the
    nodes inserted on an edge of length 'total', growing from 'first' to
    'last'.
    """
    terms = []
    if abs(first - last) < 1.0e-3:
        step = min(first, last)
        count = _c_int(div(total, step))
        if count < 1:
            terms = [total]
        else:
            acc = 0.0
            for _ in range(min(count, 10_000_000)):
                acc += step
                terms.append(acc)
    else:
        ratio = div(total - first, total - last)
        value = math.nan
        quotient = div(last, first)
        if ratio > 0.0 and quotient > 0.0:
            value = div(math.log(quotient), math.log(ratio))
        count = 1 + _c_int(value)
        if count < 1:
            terms = [total]
        else:
            acc = 0.0
            for i in range(min(count, 10_000_000)):
                acc += first * math.pow(ratio, i)
                terms.append(acc)
    if not terms:
        raise ValueError("Cannot divide an edge of the model")
    terms.pop()
    return terms


def read_sediment_thickness(params):
    """
    Read x_y_thickness.dat: 'numX numY', then 'x y thickness' with x running
    fastest.

    params: FILE (str, default 'x_y_thickness.dat').
    Returns {"NUM_X", "NUM_Y", "XYT": (numX*numY, 3) array}.
    """
    stream = CStream(params.get("FILE", "x_y_thickness.dat"))
    num_x, num_y = stream.integer(-1), stream.integer(-1)
    rows = []
    for _ in range(max(num_x * num_y, 0)):
        rows.append((stream.real(), stream.real(), stream.real(-1.0)))
    return {"NUM_X": num_x, "NUM_Y": num_y,
            "XYT": np.array(rows, dtype=float).reshape(-1, 3)}


class Sediment:
    """Bilinear interpolation of the thickness of the sediment layer."""

    def __init__(self, data, minimum, invert_y):
        self.num_x, self.num_y = data["NUM_X"], data["NUM_Y"]
        rows = np.asarray(data["XYT"], dtype=float).tolist()
        sign = -1.0 if invert_y else 1.0
        self.points = [(x, sign * y, minimum if t < 0.0 else t)
                       for x, y, t in rows]
        self.minimum = minimum

    def thickness(self, x, y):
        def right(a, b):
            return (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]) > 0

        for iy in range(self.num_y - 1):
            for ix in range(self.num_x - 1):
                k = ix + iy * self.num_x
                p00 = self.points[k]
                p10 = self.points[k + 1]
                p01 = self.points[k + self.num_x]
                p11 = self.points[k + self.num_x + 1]
                if not right(p00, p10) or right(p01, p11) \
                        or right(p00, p01) or not right(p10, p11):
                    continue
                low = p00[2] + div(x - p00[0], p10[0] - p00[0]) \
                    * (p10[2] - p00[2])
                high = p01[2] + div(x - p01[0], p11[0] - p01[0]) \
                    * (p11[2] - p01[2])
                y_low = p00[1] + div(x - p00[0], p10[0] - p00[0]) \
                    * (p10[1] - p00[1])
                y_high = p01[1] + div(x - p01[0], p11[0] - p01[0]) \
                    * (p11[1] - p01[1])
                return low + div(y - y_low, y_high - y_low) * (high - low)
        return self.minimum


class PlcBuilder:
    """The PLC part of TriangleList."""

    def __init__(self, ctx, mesh, lakes, sediment_data=None):
        self.ctx = ctx
        self.control = ctx.control
        self.domain = ctx.domain
        self.mesh = mesh
        self.curves = mesh.curves
        self.lakes = lakes
        self.lake_of = lake_of_curve_nodes(self.curves, lakes)
        self.sediment_data = sediment_data
        self.all_boundaries = bool(self.control["SURF_MESH"])
        self.nodes = []        # (x, y, z)
        self.facets = []       # (polygons, holes)
        self.corner = [-1] * 12
        self.side = [[] for _ in range(20)]
        self.sediment_node = {}
        self.rng = GlibcRand()
        self.stage_vtk = {}
        self.write_stage_vtk = True

    # -- small helpers ---------------------------------------------------------
    def _append(self, x, y, z):
        self.nodes.append((x, y, z))
        return len(self.nodes) - 1

    def _facet(self, *polygons, holes=()):
        self.facets.append(([list(p) for p in polygons], list(holes)))

    def _b2t(self, node):
        found = self.mesh.bc2tri.get(node)
        if found is None:
            raise ValueError("A boundary node is not a node of the mesh")
        return found

    def _t2b(self, node):
        return self.mesh.tri2bc.get(node, -1)

    def _mapped(self, table, curve, node):
        found = table[curve].get(node)
        if found is None:
            raise ValueError("A boundary node has no node at sea level")
        return found

    def _point(self, curve, i):
        node = curve.nodes[i]
        return self.curves.nodes.x[node], self.curves.nodes.y[node]

    def _corner_of(self, x, y):
        domain = self.domain
        eps = domain.EPS
        for index, (cx, cy) in enumerate((
                (domain.xmax, domain.ymin), (domain.xmax, domain.ymax),
                (domain.xmin, domain.ymax), (domain.xmin, domain.ymin))):
            if abs(x - cx) < eps and abs(y - cy) < eps:
                return index
        return -1

    def _length3(self, point):
        return self.ctx.length_3d(*point)

    def _divide(self, first, last, total, point):
        """Append the nodes dividing an edge; 'point(t)' gives coordinates."""
        return [self._append(*point(t))
                for t in geometric_terms(first, last, total)]

    def _sea_or_lake(self, curve):
        return curve.type in (SEA, LAKE)

    # -- meshes of additional planes -------------------------------------------
    def facet_from_surrounding(self, nodes, reverse, plane, domain_type,
                               layer=-1):
        """makeFacetFromSurroundingNodes: mesh a planar polygon."""
        if len(nodes) < 3:
            return
        work = list(nodes)
        if reverse:
            work.reverse()
        curves = BoundaryCurves()
        for node in work:
            x, y, z = self.nodes[node]
            if plane in ("surface", "top", "layer", "bottom"):
                curves.nodes.add(x, y, True)
            elif plane in ("yz_minus", "yz_plus"):
                curves.nodes.add(y, z, True)
            else:
                curves.nodes.add(z, x, True)
        curves.outer.append(Curve(range(len(work)), domain_type))

        mesh = Triangulation(self.ctx, curves, self.rng, plane, layer)

        def snapshot(stage):
            if self.write_stage_vtk:
                self.stage_vtk[f"surface_triangle_additional.{stage}.vtk"] = \
                    "".join(mesh.vtk_chunks())

        mesh.add_super_triangle()
        mesh.make_rough_triangles()
        snapshot("rough")
        mesh.assign_domain_types()
        mesh.refine_long_edges()
        snapshot("refine1_last")
        mesh.refine_large_angles(keep_boundary=True)
        snapshot("refine2_last")
        mesh.laplacian()
        snapshot("laplacian_last")

        depth = self.control["LAYERS"][layer] if plane == "layer" else None
        ids = dict(enumerate(work))
        for i in range(3, len(mesh.nodes)):
            if i - 3 in ids:
                continue
            ids[i - 3] = self._append(*self.ctx.point_3d(
                mesh.nodes.x[i], mesh.nodes.y[i], plane, depth))
        for t, triangle in enumerate(mesh.tn):
            if mesh.dom[t] in (OUTSIDE, UNKNOWN):
                continue
            try:
                self._facet([ids[k - 3] for k in triangle])
            except KeyError:
                raise ValueError("Meshing of a side face failed") from None

    def _side_of_sea_mesh(self, nodes):
        """searchTypeOfSideBoundary and the mesh of that face."""
        domain = self.domain
        for plane, test, reverse in (
                ("yz_minus", domain.on_minus_x, False),
                ("yz_plus", domain.on_plus_x, True),
                ("zx_minus", domain.on_minus_y, False),
                ("zx_plus", domain.on_plus_y, True)):
            if all(test(self.nodes[i][0], self.nodes[i][1]) for i in nodes):
                self.facet_from_surrounding(nodes, reverse, plane, SEA)
                return
        raise ValueError("A side face of the sea is not on one face of the "
                         "analysis domain")

    # -- the parts of the PLC ---------------------------------------------------
    def earth_surface(self):
        nodes = self.mesh.nodes
        self.nodes.extend(zip(nodes.x, nodes.y, nodes.z))
        for triangle in self.mesh.tn:
            self._facet(triangle)

    def inner_surface(self):
        """Sea level above land-surrounded seas and lakes (no SURF_MESH)."""
        curves = self.curves
        for i_outer in range(len(curves.outer)):
            table = curves.outer_to_inner
            for i_inner in (table[i_outer] if table is not None else []):
                inner = curves.inner[i_inner]
                if not self._sea_or_lake(inner):
                    continue
                self._facet([self._b2t(n) for n in inner.nodes])
                sub = curves.inner_to_sub
                for i_sub in (sub[i_inner] if sub is not None else []):
                    curve = curves.sub_inner[i_sub]
                    if self._sea_or_lake(curve):
                        self._facet([self._b2t(n) for n in curve.nodes])

    def sea_level_nodes(self):
        """makeBoundaryCurveForSeaAndLakeMeshes."""
        curves = self.curves
        location = self.mesh.nodes.location
        inserted = {}
        coast = (LOC_COAST_LINE, LOC_LAKE_LINE)

        def process(curve, outer):
            table = {}
            for i, node in enumerate(curve.nodes):
                mesh_node = self._b2t(node)
                if location[mesh_node] in coast:
                    table.setdefault(node, mesh_node)
                    continue
                if outer:    # a node is appended even if it already exists
                    x, y = self._point(curve, i)
                    last = self._append(x, y, 0.0)
                if node in inserted:
                    table.setdefault(node, inserted[node])
                    continue
                if not outer:
                    x, y = self._point(curve, i)
                    last = self._append(x, y, 0.0)
                table.setdefault(node, last)
                inserted.setdefault(node, last)
            return table

        return ([process(c, True) if self._sea_or_lake(c) else {}
                 for c in curves.outer],
                [process(c, False) for c in curves.inner],
                [process(c, False) for c in curves.sub_inner])

    def _lake_index_at(self, x, y):
        for curve in self.curves.all_curves():
            if curve.type == LAKE and curve.contains_point(x, y,
                                                           self.curves.nodes):
                node = curve.nodes[1]
                if node not in self.lake_of:
                    raise ValueError("A lake has no point in lake.dat")
                return self.lake_of[node]
        raise ValueError("A point of a lake is not inside any lake outline")

    def sea_surface_mesh(self, maps):
        """makeSurfMeshOfSea: triangles at sea (lake) level."""
        mesh = self.mesh
        inserted = {}
        for t, triangle in enumerate(mesh.tn):
            domain = mesh.dom[t]
            if domain not in (SEA, LAKE):
                continue
            ids = []
            for node in triangle:
                boundary_node = self._t2b(node)
                if boundary_node >= 0:
                    for table in (m for group in maps for m in group):
                        if boundary_node in table:
                            ids.append(table[boundary_node])
                            break
                    else:
                        raise ValueError("A boundary node has no node at sea "
                                         "level")
                    continue
                if node not in inserted:
                    x, y = mesh.nodes.x[node], mesh.nodes.y[node]
                    z = 0.0
                    if domain == LAKE:
                        z = -self.lakes[self._lake_index_at(x, y)][2]
                    inserted[node] = self._append(x, y, z)
                ids.append(inserted[node])
            self._facet(ids)

    def sediment_layer(self):
        data = self.sediment_data
        if data is None:
            raise ValueError("SEDIMENT needs x_y_thickness.dat")
        sediment = Sediment(data, self.control["SEDIMENT"],
                            self.control["INVERT_YCOORD"])
        mesh = self.mesh
        below = self.sediment_node
        for t, triangle in enumerate(mesh.tn):
            if mesh.dom[t] not in (SEA, LAKE):
                continue
            ids = []
            for node in triangle:
                if node not in below:
                    x, y, z = (mesh.nodes.x[node], mesh.nodes.y[node],
                               mesh.nodes.z[node])
                    z += sediment.thickness(x, y)
                    below[node] = self._append(x, y, z)
                ids.append(below[node])
            self._facet(ids)

        curves = self.curves
        for group, wanted in ((curves.outer, (SEA, LAKE)),
                              (curves.inner, (LAND,)),
                              (curves.sub_inner, (SEA, LAKE))):
            for curve in group:
                if curve.type not in wanted:
                    continue
                previous = self._b2t(curve.nodes[-1])
                for boundary_node in curve.nodes:
                    node = self._b2t(boundary_node)
                    self._facet([previous, node, below.setdefault(node, 0)])
                    self._facet([previous, below.setdefault(previous, 0),
                                 below.setdefault(node, 0)])
                    previous = node

    def top_and_bottom(self):
        domain = self.domain
        layers = self.control["LAYERS"]
        x0, x1 = domain.xmin, domain.xmax
        y0, y1 = domain.ymin, domain.ymax
        z0 = domain.zmin
        z1 = layers[0] if layers else domain.zmax
        ring = ((x1, y0), (x1, y1), (x0, y1), (x0, y0))
        corner = self.corner
        if not self.all_boundaries:
            start = len(self.nodes)
            for level, z in ((TOP, z0), (BOTTOM, z1)):
                for i, (x, y) in enumerate(ring):
                    corner[level + i] = self._append(x, y, z)
            self._facet(range(start, start + 4))
            self._facet(range(start + 4, start + 8))
            return

        # The edge lengths of the bottom edges are those of the top edges.
        xpym, xpyp, xmyp, xmym = [(x, y, z0) for x, y in ring]
        length = self._length3
        polygons = []
        for level, z, first_side in ((TOP, z0, XMINUS_TOP),
                                     (BOTTOM, z1, XMINUS_BOTTOM)):
            for i, (x, y) in enumerate(ring):
                corner[level + i] = self._append(x, y, z)
            xm, ym, xp, yp = range(first_side, first_side + 4)
            self.side[xm] += self._divide(
                length(xmym), length(xmyp), y1 - y0,
                lambda t: (x0, y0 + t, z))
            self.side[xp] += self._divide(
                length(xpym), length(xpyp), y1 - y0,
                lambda t: (x1, y0 + t, z))
            self.side[ym] += self._divide(
                length(xmym), length(xpym), x1 - x0,
                lambda t: (x0 + t, y0, z))
            self.side[yp] += self._divide(
                length(xmyp), length(xpyp), x1 - x0,
                lambda t: (x0 + t, y1, z))
            polygons.append(
                [corner[level + XMINUS_YMINUS]] + self.side[ym]
                + [corner[level + XPLUS_YMINUS]] + self.side[xp]
                + [corner[level + XPLUS_YPLUS]] + self.side[yp][::-1]
                + [corner[level + XMINUS_YPLUS]] + self.side[xm][::-1])
        self.facet_from_surrounding(polygons[0], False, "top", LAND)
        if layers:
            self.facet_from_surrounding(polygons[1], False, "layer", LAND, 0)
        else:
            self.facet_from_surrounding(polygons[1], False, "bottom", LAND)

    def side_of_sea(self, outer_map):
        """makeFacetOnSideOfSea."""
        domain = self.domain
        corner = self.corner
        for i_outer, curve in enumerate(self.curves.outer):
            if not self._sea_or_lake(curve):
                continue

            def at_sea_level(mesh_node):
                return self._mapped(outer_map, i_outer, self._t2b(mesh_node))

            side = []
            done = []
            previous_on_boundary = False
            for i, boundary_node in enumerate(curve.nodes):
                x, y = self._point(curve, i)
                if domain.on_boundary(x, y):
                    node = self._b2t(boundary_node)
                    side.append(node)
                    at_corner = self._corner_of(x, y)
                    if at_corner >= 0:
                        slot = SURFACE + at_corner
                        if self.all_boundaries:
                            for mesh_node in reversed(list(side)):
                                top = at_sea_level(mesh_node)
                                if corner[slot] < 0:
                                    corner[slot] = top
                                if top in side:
                                    break
                                side.append(top)
                            if done:
                                self._side_of_sea_mesh(side)
                        else:
                            if corner[slot] < 0:
                                corner[slot] = self._append(x, y, 0.0)
                            side.append(corner[slot])
                            if done:
                                self._facet(side)
                        done.append(list(side))
                        side = [corner[slot], node]
                    previous_on_boundary = True
                else:
                    if previous_on_boundary:
                        if self.all_boundaries:
                            for mesh_node in list(side)[-2::-1]:
                                top = at_sea_level(mesh_node)
                                if top in side:
                                    break
                                side.append(top)
                            if done:
                                self._side_of_sea_mesh(side)
                        elif done:
                            self._facet(side)
                        done.append(list(side))
                        side = []
                    previous_on_boundary = False

            if previous_on_boundary:
                if self.all_boundaries:
                    added = []
                    for mesh_node in reversed(side):
                        top = at_sea_level(mesh_node)
                        if top in side:
                            break
                        added.append(top)
                    side = added + side
                if not done:
                    raise ValueError("A sea outline touches the outline of "
                                     "the domain in one place only")
                for node in done[0]:
                    if node in side:
                        break
                    side.append(node)
                if self.all_boundaries:
                    self._side_of_sea_mesh(side)
                else:
                    self._facet(side)

    def sea_surface(self):
        """makeFacetOnSeaSurface."""
        domain = self.domain
        mesh = self.mesh
        curves = self.curves
        for i_outer, curve in enumerate(curves.outer):
            if not self._sea_or_lake(curve):
                continue
            outline = []
            count = len(curve.nodes)
            previous = domain.on_boundary(*self._point(curve, count - 1))
            for i, boundary_node in enumerate(curve.nodes):
                node = self._b2t(boundary_node)
                x, y = self._point(curve, i)
                if not domain.on_boundary(x, y):
                    outline.append(node)
                    previous = False
                    continue
                at_corner = self._corner_of(x, y)
                if at_corner >= 0:
                    if self.corner[SURFACE + at_corner] < 0:
                        raise ValueError("A corner node at sea level is "
                                         "missing")
                    outline.append(self.corner[SURFACE + at_corner])
                else:
                    following = self._point(curve, (i + 1) % count)
                    if not previous or not domain.on_boundary(*following):
                        outline.append(node)
                previous = True

            polygons, holes = [outline], []
            table = curves.outer_to_inner
            for i_inner in (table[i_outer] if table is not None else []):
                inner = curves.inner[i_inner]
                if inner.type != LAND:
                    continue
                ids = [self._b2t(n) for n in inner.nodes]
                polygons.append(ids)
                for t in mesh.nodes.triangles[ids[0]]:
                    if mesh.dom[t] == LAND:
                        n0, n1, n2 = mesh.tn[t]
                        x, y = mesh.nodes.x, mesh.nodes.y
                        holes.append(((x[n0] + x[n1] + x[n2]) / 3.0,
                                      (y[n0] + y[n1] + y[n2]) / 3.0, 0.0))
                        break
                if not holes:
                    raise ValueError("No land triangle inside an island")
            self._facet(*polygons, holes=holes)

    def _corners_of_land_surface(self):
        coords = [(0.0, 0.0, 0.0)] * 4
        nodes = self.mesh.nodes
        for curve in self.curves.outer:
            for i, boundary_node in enumerate(curve.nodes):
                x, y = self._point(curve, i)
                if not self.domain.on_boundary(x, y):
                    continue
                node = self._b2t(boundary_node)
                at_corner = self._corner_of(x, y)
                if at_corner >= 0:
                    coords[at_corner] = (nodes.x[node], nodes.y[node],
                                         nodes.z[node])
        return coords

    def side_of_air_and_land(self, outer_map, plane):
        """makeFacetOnSideOfAirAndLand."""
        domain = self.domain
        curves = self.curves
        corner, side = self.corner, self.side
        length = self.ctx.plane_length
        land_surface = self._corners_of_land_surface()
        sediment = self.control["SEDIMENT"] is not None
        if sediment:
            thickness = self.control["SEDIMENT"]
            land_surface = [(x, y, z + thickness)
                            for x, y, z in land_surface]
        x0, x1 = domain.xmin, domain.xmax
        y0, y1 = domain.ymin, domain.ymax
        start, end, target, reverse_air, reverse_land = {
            "yz_minus": (XMINUS_YPLUS, XMINUS_YMINUS, (x0, y1), False, True),
            "yz_plus": (XPLUS_YMINUS, XPLUS_YPLUS, (x1, y0), True, False),
            "zx_minus": (XMINUS_YMINUS, XPLUS_YMINUS, (x0, y0), False, True),
            "zx_plus": (XPLUS_YPLUS, XMINUS_YPLUS, (x1, y1), True, False),
        }[plane]

        def land_edge(at):
            """Nodes on the vertical edge below the ground."""
            if not side[VERTICAL_LAND + at]:
                bottom = self.nodes[corner[BOTTOM + at]]
                sx, sy, sz = land_surface[at]
                side[VERTICAL_LAND + at] += self._divide(
                    length(sx, sy, plane), length(bottom[0], bottom[1], plane),
                    bottom[2] - sz, lambda t: (sx, sy, sz + t))
            return side[VERTICAL_LAND + at]

        def air_edge(at):
            """Nodes on the vertical edge above sea level."""
            if not side[VERTICAL_AIR + at]:
                tx, ty, tz = self.nodes[corner[TOP + at]]
                side[VERTICAL_AIR + at] += self._divide(
                    length(tx, ty, plane), length(tx, ty, plane),
                    0.0 - tz, lambda t: (tx, ty, tz + t))
            return side[VERTICAL_AIR + at]

        land = [corner[BOTTOM + start]]
        air = [corner[TOP + start]]
        if self.all_boundaries:
            land += land_edge(start)[::-1]
            air += air_edge(start)

        def below(mesh_node):
            if not sediment:
                return mesh_node
            found = self.sediment_node.get(mesh_node)
            if found is None:
                raise ValueError("SEDIMENT needs SURF_MESH when there is sea "
                                 "on a side of the model")
            return found

        previous = -1
        for _ in range(len(curves.outer) * 4 + 16):
            curve_id, point_id = -1, -1
            for index, candidate in enumerate(curves.outer):
                if index == previous:
                    continue
                point_id = candidate.point_index(target[0], target[1],
                                                 curves.nodes)
                if point_id >= 0:
                    curve_id = index
                    break
            if curve_id < 0:
                raise ValueError("No boundary curve passes through a point of "
                                 "a side face (corner missing?)")
            curve = curves.outer[curve_id]
            boundary_node = curve.nodes[point_id]
            count = len(curve.nodes)
            on_land = curve.type == LAND
            finished = False

            node = self._b2t(boundary_node)
            if on_land:
                land.append(node)
                air.append(node)
            else:
                if sediment:
                    if previous >= 0:
                        land.append(node)
                land.append(below(node))
                if self.all_boundaries:
                    air.append(self._mapped(outer_map, curve_id,
                                            boundary_node))
                elif previous < 0:
                    air.append(corner[SURFACE + start])
                else:
                    air.append(node)

            before = self._point(curve, point_id)
            for i in range(1, count):
                at = (point_id + i) % count
                x, y = self._point(curve, at)
                if not domain.on_boundary(x, y):
                    if on_land:
                        land.pop()
                        air.pop()
                    else:
                        if not sediment:
                            land.pop()
                        if self.all_boundaries:
                            air.pop()
                    target = before
                    previous = curve_id
                    break
                boundary_node = curve.nodes[at]
                node = self._b2t(boundary_node)
                if on_land:
                    land.append(node)
                    air.append(node)
                else:
                    land.append(below(node))
                    if self.all_boundaries:
                        air.append(self._mapped(outer_map, curve_id,
                                                boundary_node))
                if self._corner_of(x, y) == end:
                    if self.all_boundaries:
                        land += land_edge(end)
                        air += air_edge(end)[::-1]
                    elif not on_land:
                        air.append(corner[SURFACE + end])
                    land.append(corner[BOTTOM + end])
                    air.append(corner[TOP + end])
                    finished = True
                    break
                before = (x, y)

            if finished:
                if not self.all_boundaries:
                    self._facet(land)
                    self._facet(air)
                    return
                which, step = {"yz_minus": (0, 1), "yz_plus": (2, -1),
                               "zx_minus": (1, -1), "zx_plus": (3, 1)}[plane]
                land += side[XMINUS_BOTTOM + which][::step]
                air += side[XMINUS_TOP + which][::step]
                self.facet_from_surrounding(air, reverse_air, plane, AIR)
                self.facet_from_surrounding(land, reverse_land, plane, LAND)
                return
        raise ValueError(f"Cannot close the {plane} face of the model")

    def lower_layers(self):
        """makeFacetOfLowerLayers."""
        depths = self.control["LAYERS"]
        if not depths:
            return
        domain = self.domain
        x0, x1 = domain.xmin, domain.xmax
        y0, y1 = domain.ymin, domain.ymax
        xm, ym, xp, yp = 0, 1, 2, 3
        length = self._length3
        corners_above = [self.corner[BOTTOM + i] for i in range(4)]
        above = [None] * 4
        above[ym] = list(self.side[YMINUS_BOTTOM])
        above[xp] = list(self.side[XPLUS_BOTTOM])
        above[yp] = list(self.side[YPLUS_BOTTOM])
        above[xm] = list(self.side[XMINUS_BOTTOM])
        xy = [self.nodes[i][:2] for i in corners_above]
        count = len(depths)
        for iz in range(count):
            bottom = iz + 1 == count
            z = domain.zmax if bottom else depths[iz + 1]
            points = [(x, y, z) for x, y in xy]
            corners = [self._append(*p) for p in points]
            edge = [None] * 4
            edge[xm] = self._divide(
                length(points[XMINUS_YMINUS]), length(points[XMINUS_YPLUS]),
                y1 - y0, lambda t: (x0, y0 + t, z))
            edge[xp] = self._divide(
                length(points[XPLUS_YMINUS]), length(points[XPLUS_YPLUS]),
                y1 - y0, lambda t: (x1, y0 + t, z))
            edge[ym] = self._divide(
                length(points[XMINUS_YMINUS]), length(points[XPLUS_YMINUS]),
                x1 - x0, lambda t: (x0 + t, y0, z))
            edge[yp] = self._divide(
                length(points[XMINUS_YPLUS]), length(points[XPLUS_YPLUS]),
                x1 - x0, lambda t: (x0 + t, y1, z))
            floor = ([corners[XMINUS_YMINUS]] + edge[ym]
                     + [corners[XPLUS_YMINUS]] + edge[xp]
                     + [corners[XPLUS_YPLUS]] + edge[yp][::-1]
                     + [corners[XMINUS_YPLUS]] + edge[xm][::-1])
            vertical = []
            for i in range(4):
                ux, uy, uz = self.nodes[corners_above[i]]
                low = self.nodes[corners[i]]
                vertical.append(self._divide(
                    length((ux, uy, uz)), length(low), low[2] - uz,
                    lambda t: (ux, uy, uz + t)))
            if bottom:
                self.facet_from_surrounding(floor, False, "bottom", LAND)
            else:
                self.facet_from_surrounding(floor, False, "layer", LAND,
                                            iz + 1)
            for first, second, k, plane, reverse in (
                    (XMINUS_YMINUS, XMINUS_YPLUS, xm, "yz_minus", True),
                    (XPLUS_YMINUS, XPLUS_YPLUS, xp, "yz_plus", True),
                    (XMINUS_YMINUS, XPLUS_YMINUS, ym, "zx_minus", False),
                    (XMINUS_YPLUS, XPLUS_YPLUS, yp, "zx_plus", False)):
                face = ([corners_above[first]] + vertical[first]
                        + [corners[first]] + edge[k]
                        + [corners[second]] + vertical[second][::-1]
                        + [corners_above[second]] + above[k][::-1])
                self.facet_from_surrounding(face, reverse, plane, LAND)
            corners_above = corners
            above = edge
            xy = [p[:2] for p in points]

    def _surrounding_nodes(self):
        """getNodesSurroundingAnalysisDomain."""
        domain = self.domain
        x0, x1 = domain.xmin, domain.xmax
        y0, y1 = domain.ymin, domain.ymax
        width, height = x1 - x0, y1 - y0
        entries = []
        for curve in self.curves.outer:
            if curve.type != LAND:
                continue
            for i, boundary_node in enumerate(curve.nodes):
                node = self._b2t(boundary_node)
                x, y = self._point(curve, i)
                if not domain.on_boundary(x, y):
                    continue
                if domain.on_plus_x(x, y):
                    entries.append((width + y - y0, node))
                elif domain.on_minus_x(x, y):
                    entries.append((2.0 * width + height + y1 - y, node))
                elif domain.on_plus_y(x, y):
                    entries.append((width + height + x1 - x, node))
                else:
                    entries.append((x - x0, node))
                px, py, _ = self.nodes[node]
                self.nodes[node] = (px, py, 0.0)
        for at, distance in ((XPLUS_YMINUS, width),
                             (XPLUS_YPLUS, width + height),
                             (XMINUS_YPLUS, 2.0 * width + height),
                             (XMINUS_YMINUS, 0.0)):
            if self.corner[SURFACE + at] >= 0:
                entries.append((distance, self.corner[SURFACE + at]))
        out, last = [], -99999
        for _, node in sorted(entries):
            if node >= 0 and node != last:
                out.append(node)
                last = node
        return out

    def extended_region(self):
        """makeFacetOfExtendedRegion."""
        extended = self.control["EXTENDED_REGION"]
        if not extended:
            return
        domain = self.domain
        plus_x, minus_x, plus_y, minus_y = extended
        xa, xb = domain.xmin - minus_x, domain.xmax + plus_x
        ya, yb = domain.ymin - minus_y, domain.ymax + plus_y
        xmid = 0.5 * (domain.xmin + domain.xmax)
        ymid = 0.5 * (domain.ymin + domain.ymax)
        ring = ((xb, ya), (xb, yb), (xa, yb), (xa, ya))
        levels = [[self._append(x, y, z) for x, y in ring]
                  for z in (domain.zmin, 0.0, domain.zmax)]
        top, surface, bottom = levels
        corner = self.corner

        self._facet(top, corner[TOP:TOP + 4],
                    holes=[(xmid, ymid, domain.zmin)])
        self._facet(surface, self._surrounding_nodes(),
                    holes=[(xmid, ymid, 0.0)])
        self._facet(bottom, corner[BOTTOM:BOTTOM + 4],
                    holes=[(xmid, ymid, domain.zmax)])
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
            self._facet([top[a], top[b], surface[b], surface[a]],
                        [surface[a], surface[b], bottom[b], bottom[a]])

    def build(self):
        """makePLCs."""
        self.earth_surface()
        if self.all_boundaries:
            if self.control["SEDIMENT"] is not None:
                self.sediment_layer()
            maps = self.sea_level_nodes()
            self.sea_surface_mesh(maps)
            self.top_and_bottom()
            self.side_of_sea(maps[0])
            for plane in ("yz_minus", "yz_plus", "zx_minus", "zx_plus"):
                self.side_of_air_and_land(maps[0], plane)
            self.lower_layers()
        else:
            self.inner_surface()
            self.top_and_bottom()
            self.side_of_sea(None)
            self.sea_surface()
            for plane in ("yz_minus", "yz_plus", "zx_minus", "zx_plus"):
                self.side_of_air_and_land(None, plane)
            self.extended_region()

    # -- files -------------------------------------------------------------------
    def vtk_chunks(self):
        nodes, facets = self.nodes, self.facets
        holes = [h for _, group in facets for h in group]
        total = len(nodes) + len(holes)
        yield ("# vtk DataFile Version 2.0\nPLC\nASCII\n"
               "DATASET UNSTRUCTURED_GRID\n")
        yield f"POINTS {total} float\n"
        for point in nodes:
            yield "%15.6e%15.6e%15.6e\n" % point
        for point in holes:
            yield "%15.6e%15.6e%15.6e\n" % point
        polygons = [p for group, _ in facets for p in group]
        data = sum(len(p) + 1 for p in polygons)
        yield (f"CELLS {len(polygons) + len(holes)} "
               f"{data + len(holes) * 2}\n")
        for polygon in polygons:
            yield ("%10d" * (len(polygon) + 1) + "\n") % (len(polygon),
                                                          *polygon)
        for i in range(len(nodes), total):
            yield "%10d%10d\n" % (1, i)
        cells = len(polygons) + len(holes)
        yield f"CELL_TYPES {cells}\n"
        yield ("%10d\n" % 7) * len(polygons)
        yield ("%10d\n" % 1) * len(holes)
        yield f"CELL_DATA {cells}\nSCALARS ID int\nLOOKUP_TABLE default\n"
        for i in range(cells):
            yield "%10d\n" % (i + 1)
        yield f"POINT_DATA {total}\nSCALARS NodeID int\nLOOKUP_TABLE default\n"
        for i in range(total):
            yield "%10d\n" % (i + 1)

    def poly_chunks(self):
        yield "%10d%10d%10d%10d\n" % (len(self.nodes), 3, 0, 0)
        yield "# Part 1\n"
        for i, point in enumerate(self.nodes):
            yield "%10d%30.15e%30.15e%30.15e\n" % (i + 1, *point)
        yield "# Part 2\n"
        yield "%10d%10d\n" % (len(self.facets), 0)
        hole_count = 0
        for i, (polygons, holes) in enumerate(self.facets):
            yield "%10d%10d #%d\n" % (len(polygons), len(holes), i + 1)
            for polygon in polygons:
                yield "%10d" % len(polygon) \
                    + "".join("%10d" % (k + 1) for k in polygon) + "\n"
            for hole in holes:
                hole_count += 1
                yield "%10d%30.15e%30.15e%30.15e\n" % (hole_count, *hole)
        yield "# Part 3\n0\n# Part 4\n0\n"


# --------------------------------------------------------------------------
def make_tetra_mesh_step4(params):
    """
    makeTetraMesh -stp 4: write the PLC (output.poly) for TetGen.

    params: the input keys of femtic_tetra_common.load_context, plus
            STEP3 (result of make_tetra_mesh_step3) or, without it, the files
            node_mesh.stp3, triangle_list.stp3, boundary_curves.stp3,
            boundary_curves_relation.stp3, node_bound_curve.stp3 and
            node_curves2mesh.stp3 in IN_DIR,
            LAKES ([(x, y, height)]; default: lake.dat in IN_DIR),
            SEDIMENT_DATA (see read_sediment_thickness; default:
            x_y_thickness.dat in IN_DIR; used with SEDIMENT and SURF_MESH),
            OUT_DIR (str or None),
            WRITE_STAGE_VTK (bool, default True):
            surface_triangle_additional.*.vtk (SURF_MESH only).
    Returns {"nodes": (n, 3) [km], "facets": [{"polygons": [[node IDs]],
             "holes": [(x, y, z)]}], "files"}; node IDs are 0-based.
    """
    given = dict(params)
    if given.get("OBSERVING_SITES") is None and not os.path.isfile(
            input_path(given, "OBSERVING_SITE_FILE", "observing_site.dat")):
        given["OBSERVING_SITES"] = {"POINTS": [], "LINES": []}
    ctx = load_context(given)
    curves = BoundaryCurves()
    previous = params.get("STEP3")
    if previous is None:
        mesh_nodes = read_node_table(
            input_path(params, "NODE_FILE", "node_mesh.stp3"),
            with_height=True)
        table = read_triangle_table(input_path(params, "TRIANGLE_FILE",
                                               "triangle_list.stp3"))
        curves.read_curves(input_path(params, "CURVES_FILE",
                                      "boundary_curves.stp3"))
        curves.read_relations(input_path(params, "RELATION_FILE",
                                         "boundary_curves_relation.stp3"))
        curves.nodes = read_node_table(input_path(params, "CURVE_NODE_FILE",
                                                  "node_bound_curve.stp3"))
        curve_map = read_node_map(input_path(params, "MAP_FILE",
                                             "node_curves2mesh.stp3"))
    else:
        mesh_nodes = NodeList()
        for (x, y, z), location in zip(
                np.asarray(previous["nodes"], dtype=float).tolist(),
                np.asarray(previous["location"]).tolist()):
            mesh_nodes.add(x, y, True, z, location)
        table = previous["triangles"]
        curves.set_from_dict(previous["boundary"])
        for x, y in np.asarray(previous["boundary_nodes"],
                               dtype=float).tolist():
            curves.nodes.add(x, y, True)
        curve_map = {int(k): int(v)
                     for k, v in previous["curves_to_mesh"].items()}

    mesh = Triangulation(ctx, curves)
    mesh.nodes = mesh_nodes
    mesh.set_triangles(table)
    mesh.relate_nodes_to_triangles()
    for curve_node in sorted(curve_map):
        mesh.bc2tri[curve_node] = curve_map[curve_node]
        mesh.tri2bc.setdefault(curve_map[curve_node], curve_node)

    lakes = params.get("LAKES")
    if lakes is None:
        lakes = read_lake_data(
            {"FILE": input_path(params, "LAKE_FILE", "lake.dat")})["LAKES"]
    sediment = params.get("SEDIMENT_DATA")
    if (sediment is None and ctx.control["SEDIMENT"] is not None
            and ctx.control["SURF_MESH"]):
        sediment = read_sediment_thickness(
            {"FILE": input_path(params, "SEDIMENT_FILE",
                                "x_y_thickness.dat")})

    out_dir = params.get("OUT_DIR", ".")
    builder = PlcBuilder(ctx, mesh, lakes, sediment)
    builder.write_stage_vtk = (out_dir is not None
                               and params.get("WRITE_STAGE_VTK", True))
    builder.build()

    files = []
    if out_dir is not None:
        for name, text in builder.stage_vtk.items():
            path = out_path(out_dir, name)
            write_lines(path, [text])
            files.append(path)
        for name, chunks in (("plc.vtk", builder.vtk_chunks()),
                             ("output.poly", builder.poly_chunks())):
            path = out_path(out_dir, name)
            write_lines(path, chunks)
            files.append(path)

    return {"nodes": np.array(builder.nodes, dtype=float),
            "facets": [{"polygons": polygons, "holes": holes}
                       for polygons, holes in builder.facets],
            "files": files}
