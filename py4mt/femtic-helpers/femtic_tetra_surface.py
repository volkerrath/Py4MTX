"""
femtic_tetra_surface.py - step 3 of makeTetraMesh: altitudes and sea depths
of the nodes of the 2-D mesh.

Python translation of parts of makeTetraMesh v1.3.2 (C++) by Yoshiya Usui,
MIT License, Copyright (c) 2021; see LICENSE.txt.

Provenance
----------
Author : Claude (Anthropic)
Date   : 2026-12-12
Note   : AI-generated code. Review before production use.

Entry point: make_tetra_mesh_step3(params) (re-exported by
femtic_make_tetra_mesh.py).
"""

import os

import numpy as np

from femtic_mesh_common import out_path, write_lines
from femtic_tetra_boundary import (BoundaryCurves, NodeList, node_table_chunks,
                                   node_vtk_chunks, read_node_table,
                                   text_rounded)
from femtic_tetra_common import (
    LAKE, LOC_COAST_LINE, LOC_LAKE, LOC_LAKE_LINE, LOC_LAND, LOC_SEA,
    LOC_UNKNOWN, _FLOAT, CStream, div, hypot, input_path, load_context)
from femtic_tetra_triangulation import (Triangulation, node_map_chunks,
                                        read_node_map, read_triangle_table,
                                        triangle_table_chunks)


def _scan_line(line):
    """iss >> x >> y >> z: zero for whatever cannot be read."""
    out = [0.0, 0.0, 0.0]
    pos = 0
    for i in range(3):
        while pos < len(line) and line[pos].isspace():
            pos += 1
        match = _FLOAT.match(line, pos)
        if match is None:
            break
        out[i] = float(match.group(0))
        pos = match.end()
    return out


def read_point_data(params):
    """
    Read an altitude or sea-depth file (lines 'x y z', km).

    params: FILE (str).
    Returns {"XYZ": (n, 3) array}. As in the C++ code, a blank or header line
    counts as a data point (0, 0, 0).
    """
    path = params["FILE"]
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Cannot open file {path}")
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        rows = [_scan_line(line.rstrip("\n")) for line in handle]
    return {"XYZ": np.array(rows, dtype=float).reshape(-1, 3)}


class PointData:
    """TopographyData: inverse-distance weighting of scattered points."""

    def __init__(self, xyz, ctx):
        xyz = np.array(xyz, dtype=float).reshape(-1, 3)
        max_dist, self.count, self.eps = ctx.control["INTERPOLATE"]
        self.max_dist = max_dist
        self.count = int(self.count)
        self.power = ctx.control["IDW_FACTOR"]
        if self.count < 1:
            raise ValueError("INTERPOLATE needs at least one point")
        domain = ctx.domain
        x, y = xyz[:, 0], xyz[:, 1]
        keep = ~((x < domain.xmin - max_dist) | (x > domain.xmax + max_dist)
                 | (y < domain.ymin - max_dist) | (y > domain.ymax + max_dist))
        xyz = xyz[keep]
        if ctx.control["INVERT_YCOORD"]:
            xyz[:, 1] *= -1.0
        self.x, self.y, self.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        # sorted by x, so that only a strip around a node has to be searched
        self.order = np.argsort(self.x, kind="stable")
        self.sorted_x = self.x[self.order]
        self.radius = 0.0
        if self.x.size:
            area = max(np.ptp(self.x), 1.0e-9) * max(np.ptp(self.y), 1.0e-9)
            self.radius = 2.0 * float(np.sqrt(area * self.count / self.x.size))
        self.radius = max(self.radius, 1.0e-6)

    def _nearest(self, x, y):
        """Indices and distances of the points used at (x, y)."""
        radius = self.radius
        while True:
            lo = np.searchsorted(self.sorted_x, x - radius, side="left")
            hi = np.searchsorted(self.sorted_x, x + radius, side="right")
            index = np.sort(self.order[lo:hi])
            dist = np.hypot(self.x[index] - x, self.y[index] - y)
            use = (dist <= self.max_dist) & (dist < 1.0e12)
            index, dist = index[use], dist[use]
            first = np.argsort(dist, kind="stable")[:self.count]
            if first.size == self.count and dist[first[-1]] < radius:
                break
            if radius >= self.max_dist or (lo == 0 and hi == self.x.size):
                break
            radius *= 2.0
        return index[first], dist[first]

    def value(self, x, y):
        index, dist = self._nearest(x, y)
        if not index.size:
            if not self.x.size:
                raise ValueError("No altitude / sea-depth data for a node "
                                 "(check ALTITUDE and SEA_DEPTH)")
            all_dist = np.hypot(self.x - x, self.y - y)
            return float(self.z[int(np.argmin(all_dist))])
        total = weight_sum = 0.0
        for d, z in zip(dist.tolist(), self.z[index].tolist()):
            weight = div(1.0, (self.eps + d) ** self.power)
            total += weight * z
            weight_sum += weight
        return div(total, weight_sum)


def read_lake_data(params):
    """
    Read lake.dat (number of lakes, then 'x y height' per lake).

    params: FILE (str, default 'lake.dat'). A missing file gives no lakes.
    Returns {"LAKES": [(x, y, height)]}.
    """
    path = params.get("FILE", "lake.dat")
    if not os.path.isfile(path):
        return {"LAKES": []}
    stream = CStream(path)
    count = stream.integer()
    if count < 0:
        raise ValueError("Total number of lakes is negative")
    lakes = []
    values = [0.0, 0.0, 0.0]
    for _ in range(count):
        values = [stream.real(v) for v in values]
        lakes.append(tuple(values))
    return {"LAKES": lakes}


def lake_of_curve_nodes(curves, lakes):
    """setupRelationBetweenNodesOnBoundaryAndLakeData."""
    table = {}
    for curve in curves.all_curves():
        if curve.type != LAKE:
            continue
        for index, lake in enumerate(lakes):
            if curve.contains_point(lake[0], lake[1], curves.nodes):
                for node in curve.nodes:
                    table.setdefault(node, index)
                break
    return table


def _altitudes(mesh, ctx, land, sea, lakes, lake_of):
    """interpolateAltitudeToNodes and editDeviatingHeight."""
    control = ctx.control
    _, min_alt, max_alt = control["ALTITUDE"] or ("", -10.0, 10.0)
    _, min_sea, max_sea = control["SEA_DEPTH"] or ("", 0.0, 10.0)
    nodes = mesh.nodes
    for i, location in enumerate(nodes.location):
        x, y = nodes.x[i], nodes.y[i]
        if location == LOC_COAST_LINE:
            nodes.z[i] = 0.0
        elif location == LOC_LAKE_LINE:
            curve_node = mesh.tri2bc.get(i)
            if curve_node is None or curve_node not in lake_of:
                raise ValueError("No lake height for a node on a lake shore "
                                 "(each lake needs a point in lake.dat)")
            nodes.z[i] = -lakes[lake_of[curve_node]][2]
        elif location == LOC_SEA:
            value = sea.value(x, y)
            if value < min_sea:
                value = min_sea
            elif value > max_sea:
                value = max_sea
            nodes.z[i] = value
        elif location in (LOC_LAND, LOC_LAKE):
            value = land.value(x, y)
            if value < min_alt:
                value = min_alt
            elif value > max_alt:
                value = max_alt
            nodes.z[i] = -value
        else:
            raise ValueError(f"Location of node {i} is unknown")

    threshold = control["HEIGHT_DEVIATION"]
    if threshold < 0.0:
        return
    eps = control["INTERPOLATE"][2]
    deviation = mesh.height_deviation()
    for i, location in enumerate(nodes.location):
        if not deviation[i] > threshold:
            continue
        if location not in (LOC_SEA, LOC_LAND):
            continue
        around = sorted({k for t in nodes.triangles[i] for k in mesh.tn[t]}
                        - {i})
        total = weight_sum = 0.0
        for k in around:
            weight = div(1.0, eps + hypot(nodes.x[k] - nodes.x[i],
                                          nodes.y[k] - nodes.y[i]))
            total += weight * nodes.z[k]
            weight_sum += weight
        nodes.z[i] = div(total, weight_sum)


def make_tetra_mesh_step3(params):
    """
    makeTetraMesh -stp 3: interpolate altitudes and sea depths.

    params: the input keys of femtic_tetra_common.load_context, plus
            STEP2 (result of make_tetra_mesh_step2) or, without it, the files
            node_mesh.stp2, triangle_list.stp2, boundary_curves.stp2,
            boundary_curves_relation.stp2, node_bound_curve.stp2 and
            node_curves2mesh.stp2 in IN_DIR,
            ALTITUDE_DATA, SEA_DEPTH_DATA ((n, 3) arrays; default: the files
            named by ALTITUDE and SEA_DEPTH in control.dat, in IN_DIR),
            LAKES ([(x, y, height)]; default: lake.dat in IN_DIR),
            OUT_DIR (str or None).
    Returns {"nodes": (n, 3) [km, z downward], "location": (n,) array,
             "triangles", "boundary", "boundary_nodes", "curves_to_mesh",
             "files"}.
    """
    ctx = load_context(params)
    control = ctx.control
    curves = BoundaryCurves()
    previous = params.get("STEP2")
    if previous is None:
        mesh_nodes = read_node_table(input_path(params, "NODE_FILE",
                                                "node_mesh.stp2"))
        table = read_triangle_table(input_path(params, "TRIANGLE_FILE",
                                               "triangle_list.stp2"))
        curves.read_curves(input_path(params, "CURVES_FILE",
                                      "boundary_curves.stp2"))
        curves.read_relations(input_path(params, "RELATION_FILE",
                                         "boundary_curves_relation.stp2"))
        curves.nodes = read_node_table(input_path(params, "CURVE_NODE_FILE",
                                                  "node_bound_curve.stp2"))
        curve_map = read_node_map(input_path(params, "MAP_FILE",
                                             "node_curves2mesh.stp2"))
    else:
        mesh_nodes = NodeList()
        for x, y in np.asarray(previous["nodes"], dtype=float).tolist():
            mesh_nodes.add(x, y, True)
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

    in_dir = params.get("IN_DIR", ".")

    def point_data(key, keyword):
        data = params.get(key)
        if data is None:
            entry = control[keyword]
            if entry is None:
                data = np.empty((0, 3))
            else:
                data = read_point_data(
                    {"FILE": os.path.join(in_dir, entry[0])})["XYZ"]
        return PointData(data, ctx)

    land = point_data("ALTITUDE_DATA", "ALTITUDE")
    sea = point_data("SEA_DEPTH_DATA", "SEA_DEPTH")
    mesh.nodes.location = [LOC_UNKNOWN] * len(mesh.nodes)
    mesh.assign_locations()
    lakes = params.get("LAKES")
    if lakes is None:
        lakes = read_lake_data(
            {"FILE": input_path(params, "LAKE_FILE", "lake.dat")})["LAKES"]
    _altitudes(mesh, ctx, land, sea, lakes, lake_of_curve_nodes(curves, lakes))

    files = []
    out_dir = params.get("OUT_DIR", ".")

    def write(name, chunks):
        if out_dir is not None:
            path = out_path(out_dir, name)
            write_lines(path, chunks)
            files.append(path)

    write("triangles_with_height.vtk", mesh.vtk_chunks())
    write("triangle_list.stp3", triangle_table_chunks(table))
    write("node_mesh.stp3", node_table_chunks(mesh.nodes, with_height=True))
    write("boundary_curve_stp3.vtk", curves.vtk_chunks())
    write("boundary_curve_node_stp3.vtk", node_vtk_chunks(curves.nodes))
    write("boundary_curves.stp3", curves.curve_chunks())
    write("boundary_curves_relation.stp3", curves.relation_chunks())
    write("node_bound_curve.stp3", node_table_chunks(curves.nodes))
    write("node_curves2mesh.stp3", node_map_chunks(mesh.bc2tri))

    nodes = mesh.nodes
    return {"nodes": np.array([[text_rounded(a), text_rounded(b),
                                text_rounded(c)] for a, b, c
                               in zip(nodes.x, nodes.y, nodes.z)]),
            "location": np.array(nodes.location),
            "triangles": table,
            "boundary": curves.to_dict(),
            "boundary_nodes": curves.node_array(),
            "curves_to_mesh": dict(mesh.bc2tri),
            "files": files}
