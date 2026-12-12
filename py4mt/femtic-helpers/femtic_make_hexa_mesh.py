"""
femtic_make_hexa_mesh.py - structured FEMTIC meshes from a rectangular grid.

Python translation of makeHexaMesh (C++) by Yoshiya Usui,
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

    result = make_hexa_mesh({"INPUT_FILE": "meshgen.inp"})

or without an input file (keys mirror the keywords of meshgen.inp):

    result = make_hexa_mesh({
        "MESH_TYPE": "HEXA",                 # HEXA TETRA TETRA2 DHEXA PRISM
        "X_COORDINATES": [...],              # km
        "Y_COORDINATES": [...],
        "Z_COORDINATES": [...],              # positive down
        "LAYERS": [2, 4, 8],                 # last z-cell index of each layer;
                                             # layer 1 is the air
        "LAYER_BLOCKS": [{"layers": (2, 3),  # block boundaries (cell index),
                          "x": -1,           # -1 = one block per cell
                          "y": [3, 6, 8]}],
        "INITIAL_RESISTIVITY": 100.0,
        "AIR_RESISTIVITY": 1.0e9,
        "ANOMALIES": [{"x": (-1, 1), "y": (-1, 1), "z": (1, 2),
                       "resistivity": 1.0, "fix": True}],
    })

Run as a script: edit the USER SECTION at the bottom.
"""

import math

import numpy as np

from femtic_mesh_common import TokenStream, out_path, write_lines

KM2M = 1000.0
EPS = 1.0e-12
MESH_TYPES = ("HEXA", "TETRA", "TETRA2", "DHEXA", "PRISM")

# Hexahedron node order: 0(x-,y-,z-) 1(x+,y-,z-) 2(x+,y+,z-) 3(x-,y+,z-),
# 4..7 the same at z+.  Hexahedron neighbours: 0 x-, 1 x+, 2 y-, 3 y+, 4 z-, 5 z+
XM, XP, YM, YP, ZM, ZP = range(6)
S = -1   # "same hexahedron"

TETRA_NODES = [[3, 0, 1, 7], [2, 3, 1, 7], [1, 0, 4, 7],
               [1, 2, 7, 6], [4, 7, 5, 1], [7, 6, 5, 1]]
TETRA_NEIGH = [   # (direction, sub-element) for faces 0..3
    [(S, 2), (S, 1), (XM, 3), (ZM, 4)],
    [(S, 0), (S, 3), (YP, 2), (ZM, 5)],
    [(XM, 5), (S, 4), (S, 0), (YM, 1)],
    [(YP, 4), (S, 5), (XP, 0), (S, 1)],
    [(S, 5), (YM, 3), (S, 2), (ZP, 0)],
    [(XP, 2), (S, 4), (S, 3), (ZP, 1)]]

# TETRA2: two parities, (ix+iy+iz) % 2
TETRA2_NODES = [
    [[0, 3, 7, 2], [0, 2, 5, 1], [0, 4, 5, 7], [2, 6, 7, 5], [0, 2, 7, 5]],
    [[1, 0, 4, 3], [1, 3, 6, 2], [1, 5, 6, 4], [3, 7, 4, 6], [1, 3, 4, 6]]]
_CORE = [(S, 3), (S, 2), (S, 1), (S, 0)]
TETRA2_NEIGH = [
    [[(YP, 0), (S, 4), (ZM, 3), (XM, 1)],
     [(XP, 0), (YM, 1), (ZM, 2), (S, 4)],
     [(ZP, 0), (S, 4), (XM, 2), (YM, 3)],
     [(ZP, 1), (S, 4), (XP, 3), (YP, 2)], _CORE],
    [[(XM, 1), (S, 4), (ZM, 2), (YM, 0)],
     [(YP, 1), (XP, 0), (ZM, 3), (S, 4)],
     [(ZP, 1), (S, 4), (YM, 3), (XP, 2)],
     [(ZP, 0), (S, 4), (YP, 2), (XM, 3)], _CORE]]

PRISM_NODES = [[4, 6, 5, 0, 2, 1], [4, 7, 6, 0, 3, 2]]
PRISM_NEIGH = [[(ZP, 0), (S, 1), (XP, 1), (YM, 1), (ZM, 0)],
               [(ZP, 1), (XM, 0), (YP, 0), (S, 0), (ZM, 1)]]

PLANES = ("YZMinus", "YZPlus", "ZXMinus", "ZXPlus", "XYMinus", "XYPlus")
HEXA_PLANE_NODES = [[7, 4, 0, 3], [6, 5, 1, 2], [5, 4, 0, 1],
                    [6, 7, 3, 2], [2, 3, 0, 1], [6, 7, 4, 5]]
# (sub-element, face) pairs per plane, then the earth surface
TETRA_FACES = [[(0, 2), (2, 0)], [(3, 2), (5, 0)], [(2, 3), (4, 1)],
               [(1, 2), (3, 0)], [(0, 3), (1, 3)], [(4, 3), (5, 3)],
               [(0, 3), (1, 3)]]
TETRA2_FACES = [   # [parity 0, parity 1]
    [[(0, 3), (2, 2)], [(0, 0), (3, 3)]],
    [[(1, 0), (3, 2)], [(1, 1), (2, 3)]],
    [[(1, 1), (2, 3)], [(0, 3), (2, 2)]],
    [[(0, 0), (3, 3)], [(1, 0), (3, 2)]],
    [[(0, 2), (1, 2)], [(0, 2), (1, 2)]],
    [[(2, 0), (3, 0)], [(2, 0), (3, 0)]],
    [[(0, 2), (1, 2)], [(0, 2), (1, 2)]]]
PRISM_FACES = [[(1, 1)], [(0, 2)], [(0, 3)], [(1, 2)],
               [(0, 4), (1, 4)], [(0, 0), (1, 0)], [(0, 4), (1, 4)]]

DEFAULTS = {"MESH_TYPE": "HEXA", "INITIAL_RESISTIVITY": 100.0,
            "AIR_RESISTIVITY": -1.0, "ANOMALIES": [], "LAYER_BLOCKS": [],
            "TOPOGRAPHY": False, "BATHYMETRY": False}


# ---------------------------------------------------------------- input
def read_meshgen_inp(params):
    """params: FILE.  Returns the parameter dict described above."""
    ts = TokenStream(params.get("FILE", "meshgen.inp"))
    out = {"LAYER_BLOCKS": [], "ANOMALIES": []}
    div = None

    def need_div():
        if div is None:
            raise ValueError("DIVISION_NUMBERS must come first.")
        return div

    def grouping():
        n = ts.integer()
        return -1 if n < 0 else [ts.integer() for _ in range(n)]

    while True:
        key = ts.word()
        if key == "END":
            break
        if key == "DIVISION_NUMBERS":
            div = (ts.integer(), ts.integer(), ts.integer())
        elif key in ("X_COORDINATES", "Y_COORDINATES", "Z_COORDINATES"):
            n = need_div()["XYZ".index(key[0])] + 1
            out[key] = [ts.real() for _ in range(n)]
        elif key == "NUMBERING_METHOD":
            if ts.integer() != 1:
                raise ValueError("Paramter specifing order of numbering must be one !!")
        elif key == "LAYERS":
            out["LAYERS"] = [ts.integer() for _ in range(ts.integer())]
        elif key == "LAYER":
            layers = (ts.integer(), ts.integer())
            out["LAYER_BLOCKS"].append(
                {"layers": layers, "x": grouping(), "y": grouping()})
        elif key in ("INITIAL_RESISTIVITY", "AIR_RESISTIVITY"):
            out[key] = ts.real()
        elif key == "ANOMALIES":
            for _ in range(ts.integer()):
                v = [ts.real() for _ in range(7)]
                out["ANOMALIES"].append(
                    {"x": (v[0], v[1]), "y": (v[2], v[3]), "z": (v[4], v[5]),
                     "resistivity": v[6], "fix": ts.integer() == 1})
        elif key in MESH_TYPES:
            out["MESH_TYPE"] = key
        else:
            raise ValueError(f"Improper data : {key}")
    return out


def _prepare(params):
    """Merge input file and explicit keys, check, expand the groupings."""
    p = dict(DEFAULTS)
    if params.get("INPUT_FILE"):
        p.update(read_meshgen_inp({"FILE": params["INPUT_FILE"]}))
    p.update(params)
    if p["MESH_TYPE"] not in MESH_TYPES:
        raise ValueError("Improper mesh type !")
    coords = [np.array(p[k], dtype=float) for k in
              ("X_COORDINATES", "Y_COORDINATES", "Z_COORDINATES")]
    nx, ny, nz = (len(c) - 1 for c in coords)
    gz = [0] + list(p["LAYERS"])
    nl = len(gz) - 1
    if gz[-1] != nz:
        raise ValueError("The Last number of the data of layers must be equal "
                         "to total division number of Z direction.")
    gx = [[0, nx]] + [None] * (nl - 1)
    gy = [[0, ny]] + [None] * (nl - 1)
    for entry in p["LAYER_BLOCKS"]:
        first, last = entry["layers"]
        if first < 2 or last > nl:
            raise ValueError("IDs of layers must be more than 1 and at most "
                             f"{nl}: StartID = {first}, EndID = {last}")
        for store, key, n in ((gx, "x", nx), (gy, "y", ny)):
            g = entry[key]
            g = list(range(n + 1)) if np.isscalar(g) else [0] + list(g)
            # like the C++ check, the last layer of a range is not tested
            if any(store[i] is not None for i in range(first - 1, last - 1)):
                raise ValueError(f"Layers {first}-{last}: data already read.")
            for i in range(first - 1, last):
                store[i] = g
    for i in range(1, nl):
        if gx[i] is None:
            raise ValueError(f"Data of layer {i + 1} has not been set.")
    _check_anomalies(p["ANOMALIES"], coords, gz)
    if p["INITIAL_RESISTIVITY"] < 0:
        raise ValueError("Initial resistivity value is less than zero !")
    return p, coords, (nx, ny, nz), gz, gx, gy


def _check_anomalies(anomalies, coords, gz):
    low = [coords[0][0], coords[1][0], coords[2][gz[1]]]
    for i, ano in enumerate(anomalies):
        for axis, key in enumerate("xyz"):
            a, b = ano[key]
            hi = coords[axis][-1]
            if min(a, b) < low[axis] - EPS or max(a, b) > hi + EPS:
                raise ValueError(f"{key.upper()} limits of anomaly {i} are out "
                                 f"of the range from {low[axis]} to {hi}.")
            if b <= a:
                raise ValueError(f"Upper {key} limit of anomaly {i} must be "
                                 "larger than the lower one.")
        if ano["resistivity"] < 0:
            raise ValueError(f"Resistivity value of anomaly {i} is negative !")


# ---------------------------------------------------------- resistivity model
def resistivity_distribution(params):
    """
    Parameter blocks and their resistivities.

    params: as for make_hexa_mesh.
    Returns {block_id (per hexahedron), resistivity, fixed, num_blocks,
    anomaly_blocks [(block, anomaly), ...]}.
    """
    p, coords, (nx, ny, nz), gz, gx, gy = _prepare(params)
    nl = len(gz) - 1
    ngx = [len(g) - 1 for g in gx]
    ngy = [len(g) - 1 for g in gy]
    accum = np.concatenate(([0], np.cumsum(np.multiply(ngx, ngy))))
    nblk = int(accum[-1])

    ix, iy = np.arange(nx), np.arange(ny)
    block = np.zeros((nz, ny, nx), dtype=np.int64)          # 0 = air
    layer_of = np.searchsorted(gz, np.arange(nz), "right") - 1
    for iz in range(gz[1], nz):
        lay = layer_of[iz]
        gix = np.searchsorted(gx[lay], ix, "right") - 1
        giy = np.searchsorted(gy[lay], iy, "right") - 1
        block[iz] = accum[lay] + ngx[lay] * giy[:, None] + gix[None, :]

    rho = np.full(nblk, float(p["INITIAL_RESISTIVITY"]))
    fix = np.zeros(nblk, dtype=bool)
    rho[0], fix[0] = p["AIR_RESISTIVITY"], True

    hits = []
    x, y, z = coords
    for lay in range(1, nl):
        if gz[lay] >= nz:
            continue
        z1, z2 = z[gz[lay]], z[gz[lay + 1]]
        for bx in range(ngx[lay]):
            x1, x2 = x[gx[lay][bx]], x[gx[lay][bx + 1]]
            for by in range(ngy[lay]):
                y1, y2 = y[gy[lay][by]], y[gy[lay][by + 1]]
                for i, ano in enumerate(p["ANOMALIES"]):
                    if (ano["x"][0] > x2 - EPS or ano["x"][1] < x1 + EPS
                            or ano["y"][0] > y2 - EPS or ano["y"][1] < y1 + EPS
                            or ano["z"][0] > z2 - EPS or ano["z"][1] < z1 + EPS):
                        continue
                    blk = int(block[gz[lay], gy[lay][by], gx[lay][bx]])
                    rho[blk] = ano["resistivity"]
                    fix[blk] = ano["fix"]
                    hits.append((blk, i))

    return {"block_id": block.ravel(), "resistivity": rho, "fixed": fix,
            "num_blocks": nblk, "anomaly_blocks": hits}


# ---------------------------------------------------------------- mesh
def make_grid(params):
    """
    Nodes (km) and hexahedra of the rectangular grid, numbered x, then y,
    then z.  Returns {nodes_km, hexahedra, neighbors, element_ids (nz,ny,nx)}.
    """
    _, (x, y, z), (nx, ny, nz), *_ = _prepare(params)
    zz, yy, xx = np.meshgrid(z, y, x, indexing="ij")
    nodes = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))
    ids = np.arange(nx * ny * nz).reshape(nz, ny, nx)
    nn1, plane = nx + 1, (nx + 1) * (ny + 1)
    node_ids = np.arange(plane * (nz + 1)).reshape(nz + 1, ny + 1, nx + 1)
    n0 = node_ids[:-1, :-1, :-1].ravel()
    offsets = np.array([0, 1, nn1 + 1, nn1])
    hexa = n0[:, None] + np.concatenate((offsets, offsets + plane))[None, :]

    pad = np.full((nz + 2, ny + 2, nx + 2), -1, dtype=np.int64)
    pad[1:-1, 1:-1, 1:-1] = ids
    neigh = np.column_stack([
        pad[1:-1, 1:-1, :-2].ravel(), pad[1:-1, 1:-1, 2:].ravel(),
        pad[1:-1, :-2, 1:-1].ravel(), pad[1:-1, 2:, 1:-1].ravel(),
        pad[:-2, 1:-1, 1:-1].ravel(), pad[2:, 1:-1, 1:-1].ravel()])
    return {"nodes_km": nodes, "hexahedra": hexa, "neighbors": neigh,
            "element_ids": ids}


def apply_topography(data):
    """
    Built-in synthetic hill of the C++ flag _TOPO (DHEXA only).

    data: nodes_km, Z_COORDINATES.  Returns {nodes_km}.
    """
    nodes = data["nodes_km"].copy()
    zmin, zmax = data["Z_COORDINATES"][0], data["Z_COORDINATES"][-1]
    x, y, z = nodes[:, 0], nodes[:, 1], nodes[:, 2]
    length = 0.45 * 0.5
    inside = ~((x > 1.0) | (x < -1.0) | (y > 1.0) | (y < -1.0))

    def flank(s):
        return np.where(s > 0.0,
                        0.45 + (s - length) / (1.0 - length) * (0.0 - 0.45),
                        0.0 + (s + 1.0) / (-length + 1.0) * (0.45 - 0.0))

    centre = (x < length) & (x > -length) & (y < length) & (y > -length)
    height = np.where(centre, 0.45,
                      np.where(np.abs(x) >= np.abs(y), flank(x), flank(y)))
    with np.errstate(divide="ignore", invalid="ignore"):
        factor = np.where(z >= 0.0, (zmax - z) / abs(zmax),
                          (z - zmin) / abs(zmin))
    nodes[:, 2] = np.where(inside, z - height * factor, z)
    return {"nodes_km": nodes}


def apply_bathymetry(data):
    """
    Built-in synthetic sea floor of the C++ flag _BATHYMETRY (DHEXA only).

    data: nodes_km, Z_COORDINATES, LAYERS.  Returns {nodes_km}.
    """
    nodes = data["nodes_km"].copy()
    zc = data["Z_COORDINATES"]
    zmax = zc[-1]
    zbot = zc[data["LAYERS"][1]]          # bottom of layer 2 (the sea)
    x, z = nodes[:, 0], nodes[:, 2]
    pi = math.acos(-1.0)
    rad = x * 360.0 * pi / 180.0
    wave = np.array([math.sin(v + pi * 0.5) for v in rad.tolist()])
    depth = 0.1 * (wave - 1.0) + 0.6
    with np.errstate(divide="ignore", invalid="ignore"):
        factor = np.where(z >= zbot, (zmax - z) / (zmax - zbot), z / zbot)
    nodes[:, 2] = np.where(z < 0.0, z, z + (depth - zbot) * factor)
    return {"nodes_km": nodes}


def _subdivide(table, neigh, hexa_neigh, ids):
    """Sub-element neighbours from a (direction, sub-element) table."""
    m = len(table)
    out = np.empty((len(ids), m, len(table[0])), dtype=np.int64)
    for sub, faces in enumerate(table):
        for face, (direction, other) in enumerate(faces):
            base = ids if direction == S else hexa_neigh[ids, direction]
            out[:, sub, face] = np.where(base < 0, -1, base * m + other)
    neigh[ids] = out


def build_mesh(params):
    """
    Full mesh for the requested MESH_TYPE (no resistivities).

    Returns {mesh_type, nodes (m), elements, neighbors, boundaries,
    sub_per_hexa, grid_shape (nx,ny,nz), surface_cell_z}.
    boundaries: HEXA    6 arrays of (element, 4 nodes)
                others  arrays of (element, face): 6 planes + earth surface
    """
    p, coords, (nx, ny, nz), gz, *_ = _prepare(params)
    mtype = p["MESH_TYPE"]
    grid = make_grid(p)
    nodes = grid["nodes_km"]
    hexa, hneigh, ids = grid["hexahedra"], grid["neighbors"], grid["element_ids"]
    zkm = coords[2].tolist()
    if p["TOPOGRAPHY"]:
        if mtype != "DHEXA":
            raise ValueError("Topography only supports DHEXA.")
        nodes = apply_topography({"nodes_km": nodes,
                                  "Z_COORDINATES": zkm})["nodes_km"]
    if p["BATHYMETRY"]:
        if mtype != "DHEXA":
            raise ValueError("Bathymetry only supports DHEXA.")
        nodes = apply_bathymetry({"nodes_km": nodes, "Z_COORDINATES": zkm,
                                  "LAYERS": gz[1:]})["nodes_km"]

    # earth surface: the BATHYMETRY build uses the sea floor, DHEXA only
    surf_z = gz[2] if (p["BATHYMETRY"] and mtype == "DHEXA") else gz[1]
    planes = [ids[:, :, 0], ids[:, :, -1], ids[:, 0, :], ids[:, -1, :],
              ids[0], ids[-1]]
    if mtype != "HEXA":
        planes.append(ids[surf_z])
    planes = [pl.ravel() for pl in planes]
    ne = nx * ny * nz
    all_ids = np.arange(ne)
    parity = None

    if mtype in ("HEXA", "DHEXA"):
        sub, elements, neighbors = 1, hexa, hneigh
        if mtype == "HEXA":
            boundaries = [np.column_stack((pl, hexa[pl][:, HEXA_PLANE_NODES[i]]))
                          for i, pl in enumerate(planes)]
        else:
            faces = [0, 1, 2, 3, 4, 5, 4]
            boundaries = [np.column_stack((pl, np.full(len(pl), faces[i])))
                          for i, pl in enumerate(planes)]
    else:
        if mtype == "TETRA":
            sub = 6
            elements = hexa[:, TETRA_NODES].reshape(-1, 4)
            tables, pair_table = [TETRA_NEIGH], [[f] for f in TETRA_FACES]
            node_tables = None
        elif mtype == "TETRA2":
            sub = 5
            iz, iy, ix = np.indices((nz, ny, nx))
            parity = ((ix + iy + iz) % 2).ravel()
            elements = np.empty((ne, 5, 4), dtype=np.int64)
            node_tables, tables, pair_table = TETRA2_NODES, TETRA2_NEIGH, TETRA2_FACES
            for k in (0, 1):
                elements[parity == k] = hexa[parity == k][:, node_tables[k]]
            elements = elements.reshape(-1, 4)
        else:
            sub = 2
            elements = hexa[:, PRISM_NODES].reshape(-1, 6)
            tables, pair_table = [PRISM_NEIGH], [[f] for f in PRISM_FACES]
        neighbors = np.empty((ne, sub, len(tables[0][0])), dtype=np.int64)
        for k, table in enumerate(tables):
            sel = all_ids if parity is None else all_ids[parity == k]
            _subdivide(table, neighbors, hneigh, sel)
        neighbors = neighbors.reshape(ne * sub, -1)

        boundaries = []
        for plane, pairs in zip(planes, pair_table):
            table = np.array(pairs)                     # (parities, m, 2)
            which = np.zeros(len(plane), dtype=int) if parity is None else parity[plane]
            chosen = table[which]                       # (n, m, 2)
            elem = plane[:, None] * sub + chosen[:, :, 0]
            boundaries.append(np.column_stack((elem.ravel(),
                                               chosen[:, :, 1].ravel())))

    return {"mesh_type": mtype, "nodes": nodes * KM2M, "elements": elements,
            "neighbors": neighbors, "boundaries": boundaries,
            "sub_per_hexa": sub, "grid_shape": (nx, ny, nz),
            "surface_cell_z": gz[1]}


# ---------------------------------------------------------------- writers
def _rows(array):
    for row in array.tolist():
        yield "".join(f"{v:10d}" for v in row) + "\n"


def write_femtic_mesh(data):
    """data: mesh (from build_mesh), FILE.  Writes mesh.dat."""
    mesh = data["mesh"]
    mtype, nodes = mesh["mesh_type"], mesh["nodes"]
    elements, neighbors = mesh["elements"], mesh["neighbors"]
    ne = len(elements)
    header = {"TETRA2": "TETRA", "PRISM": "PRISM_TETRA"}.get(mtype, mtype)

    def chunks():
        yield header + "\n"
        if mtype == "HEXA":
            nx, ny, nz = mesh["grid_shape"]
            yield f"{nx:10d}{ny:10d}{nz:10d}{mesh['surface_cell_z']:10d}\n"
        else:
            yield f"{len(nodes):10d}\n"
        for i, (x, y, z) in enumerate(nodes.tolist()):
            yield f"{i:10d}{x:20.6f}{y:20.6f}{z:20.6f}\n"
        if mtype != "HEXA":
            yield f"{ne:10d}\n"
        index = np.arange(ne)[:, None]
        if mtype == "DHEXA":
            blank = " " * 10
            for i, (row, nb) in enumerate(zip(elements.tolist(),
                                              neighbors.tolist())):
                yield f"{i:10d}" + "".join(f"{v:10d}" for v in row) + "\n"
                for n in nb:
                    yield (f"{blank}{n:10d}\n" if n < 0
                           else f"{blank}{1:10d}{n:10d}\n")
        elif mtype == "PRISM":
            ones = np.ones_like(index)
            yield from _rows(np.hstack((index, ones, neighbors, elements)))
        else:
            yield from _rows(np.hstack((index, neighbors, elements)))
        for plane in mesh["boundaries"]:
            yield f"{len(plane):10d}\n"
            yield from _rows(plane)

    write_lines(data["FILE"], chunks())
    return {"path": data["FILE"]}


def write_resistivity_block(data):
    """data: mesh, model (from resistivity_distribution), FILE."""
    mesh, model = data["mesh"], data["model"]
    mtype = mesh["mesh_type"]
    ids = np.repeat(model["block_id"], mesh["sub_per_hexa"])
    rho, fix = model["resistivity"].tolist(), model["fixed"].tolist()

    def chunks():
        yield f"{len(ids):10d}{model['num_blocks']:10d}\n"
        for i, blk in enumerate(ids.tolist()):
            yield f"{i:10d}{blk:10d}\n"
        for i, (value, fixed) in enumerate(zip(rho, fix)):
            flag = 1 if (i == 0 or fixed) else 0
            head = f"{i:10d}     {value:15.6e}"
            if mtype in ("TETRA", "TETRA2"):      # short format, as in C++
                yield f"{head}{flag:10d}\n"
            elif mtype == "PRISM":
                yield f"{head}{1.0e-20:15.6e}{1.0e20:15.6e}{1.0:10.1e}{flag:10d}\n"
            else:
                yield f"{head}{1.0e-20:15.6e}{1.0e20:15.6e}{1.0:15.6e}{flag:10d}\n"

    write_lines(data["FILE"], chunks())
    return {"path": data["FILE"]}


def write_vtk(data):
    """data: mesh, model, FILE.  Writes MeshData.vtk (ASCII)."""
    mesh, model = data["mesh"], data["model"]
    mtype, nodes, elements = mesh["mesh_type"], mesh["nodes"], mesh["elements"]
    ids = np.repeat(model["block_id"], mesh["sub_per_hexa"])
    ne, npe = len(elements), elements.shape[1]
    if mtype == "PRISM":
        elements = elements[:, [0, 2, 1, 3, 5, 4]]
    cell = {4: 10, 6: 13, 8: 12}[npe]

    def chunks():
        yield ("# vtk DataFile Version 2.0\nMeshData\nASCII\n"
               "DATASET UNSTRUCTURED_GRID\n")
        yield f"POINTS {len(nodes)} float\n"
        for x, y, z in nodes.tolist():
            yield f"{x:g} {y:g} {z:g}\n"
        yield f"CELLS {ne} {ne * (npe + 1)}\n"
        for row in elements.tolist():
            yield f"{npe} " + " ".join(map(str, row)) + "\n"
        yield f"CELL_TYPES {ne}\n" + f"{cell}\n" * ne
        yield f"CELL_DATA {ne}\nSCALARS BlockID int\nLOOKUP_TABLE default\n"
        yield from (f"{b}\n" for b in ids.tolist())
        yield "SCALARS Resistivity[Ohm-m] float\nLOOKUP_TABLE default\n"
        yield from (f"{r:g}\n" for r in model["resistivity"][ids].tolist())
        yield "SCALARS ElemID int\nLOOKUP_TABLE default\n"
        yield from (f"{i}\n" for i in range(ne))
        yield f"POINT_DATA {len(nodes)}\nSCALARS NodeID int\nLOOKUP_TABLE default\n"
        yield from (f"{i}\n" for i in range(len(nodes)))

    write_lines(data["FILE"], chunks())
    return {"path": data["FILE"]}


# ---------------------------------------------------------------- driver
def make_hexa_mesh(params):
    """
    Complete run (the C++ program 'makeHexaMesh').

    params: as in the module docstring, plus
      INPUT_FILE   optional meshgen.inp; explicit keys override it
      TOPOGRAPHY   bool, C++ flag _TOPO        [False]
      BATHYMETRY   bool, C++ flag _BATHYMETRY  [False]
      OUT_DIR      output directory, None = write nothing  ["."]
      VERBOSE      bool [False]

    Returns {mesh, model, files}.
    """
    p = _prepare(params)[0]
    model = resistivity_distribution(p)
    mesh = build_mesh(p)
    if p.get("VERBOSE", False):
        print(f"{mesh['mesh_type']}: {len(mesh['nodes'])} nodes, "
              f"{len(mesh['elements'])} elements, {model['num_blocks']} blocks")
        for blk, i in model["anomaly_blocks"]:
            print(f"  block {blk} set by anomaly {i}")
    files = {}
    out_dir = p.get("OUT_DIR", ".")
    if out_dir is not None:
        files["mesh"] = write_femtic_mesh(
            {"mesh": mesh, "FILE": out_path(out_dir, "mesh.dat")})["path"]
        files["resistivity_block"] = write_resistivity_block(
            {"mesh": mesh, "model": model,
             "FILE": out_path(out_dir, "resistivity_block_iter0.dat")})["path"]
        files["vtk"] = write_vtk(
            {"mesh": mesh, "model": model,
             "FILE": out_path(out_dir, "MeshData.vtk")})["path"]
    return {"mesh": mesh, "model": model, "files": files}


if __name__ == "__main__":
    # ======================================================================
    # USER SECTION
    # ======================================================================
    INPUT_FILE = "meshgen.inp"
    TOPOGRAPHY = False          # synthetic hill (C++ _TOPO), DHEXA only
    BATHYMETRY = False          # synthetic sea floor (C++ _BATHYMETRY)
    OUT_DIR = "."
    VERBOSE = True
    # Add MESH_TYPE etc. to the dict below to override the input file.
    # ======================================================================
    make_hexa_mesh({"INPUT_FILE": INPUT_FILE, "TOPOGRAPHY": TOPOGRAPHY,
                    "BATHYMETRY": BATHYMETRY, "OUT_DIR": OUT_DIR,
                    "VERBOSE": VERBOSE})
