"""
compare_tetgen2femtic.py - byte-compare the Python port with the C++ program.

Provenance
----------
Author : Claude (Anthropic)
Date   : 2026-12-12
Note   : AI-generated code. Review before production use.

Builds synthetic TetGen files, runs both codes, compares the output files.
Build the C++ binaries first with build_cpp.sh.
"""

import filecmp
import itertools
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from femtic_tetgen2femtic import tetgen_to_femtic  # noqa: E402

# ==========================================================================
# USER SECTION
# ==========================================================================
CPP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cpp_build")
CPP_BINARY = os.path.join(CPP_DIR, "tetgen2femtic")       # build_cpp.sh
CPP_BINARY_FIXED = os.path.join(CPP_DIR, "tetgen2femtic_fix")
NUM_CELLS = (16, 14, 14)        # hexahedral cells before splitting into tets
JITTER = 0.22                   # node perturbation as fraction of spacing
SEED = 7
# ==========================================================================


def graded(lo, hi, n):
    s = np.linspace(-1.0, 1.0, n + 1)
    s = np.sign(s) * np.abs(s) ** 1.5
    return lo + (hi - lo) * (s + 1.0) * 0.5


def make_tetgen(folder, num_cells, jitter, seed):
    rng = np.random.default_rng(seed)
    nx, ny, nz = num_cells
    x, y = graded(-30, 30, nx), graded(-30, 30, ny)
    z = np.concatenate((np.linspace(-20, 0, nz // 3 + 1),
                        np.linspace(0, 40, nz - nz // 3 + 1)[1:] ** 1.0))
    nid = lambda i, j, k: i + (nx + 1) * (j + (ny + 1) * k)
    pts = np.array([[x[i], y[j], z[k]] for k in range(nz + 1)
                    for j in range(ny + 1) for i in range(nx + 1)])
    for k in range(1, nz):
        for j in range(1, ny):
            for i in range(1, nx):
                h = np.array([min(x[i] - x[i - 1], x[i + 1] - x[i]),
                              min(y[j] - y[j - 1], y[j + 1] - y[j]),
                              min(z[k] - z[k - 1], z[k + 1] - z[k])])
                pts[nid(i, j, k)] += jitter * h * rng.uniform(-1, 1, 3)
    tets, attrs = [], []
    for k, j, i in itertools.product(range(nz), range(ny), range(nx)):
        zc = 0.5 * (z[k] + z[k + 1])
        xc = 0.5 * (x[i] + x[i + 1])
        if zc < 0:
            attr = 1                                     # air
        elif xc < -12 and zc < 4:
            attr = 2                                     # sea
        elif zc < 8:
            attr = 3
        elif zc < 22:
            attr = 4
        else:
            attr = 5
        for perm in itertools.permutations(range(3)):
            corner = [i, j, k]
            tet = [nid(*corner)]
            for axis in perm:
                corner[axis] += 1
                tet.append(nid(*corner))
            tets.append(tet)
            attrs.append(attr)
    tets = np.array(tets)
    faces = {}
    for e, tet in enumerate(tets):
        for f in range(4):
            key = tuple(sorted(np.delete(tet, f)))
            faces.setdefault(key, []).append((e, f))
    neigh = -np.ones((len(tets), 4), dtype=int)
    for owners in faces.values():
        if len(owners) == 2:
            (e0, f0), (e1, f1) = owners
            neigh[e0, f0], neigh[e1, f1] = e1 + 1, e0 + 1
    # outer faces, region interfaces and a few ordinary interior faces
    keep = [k for k, o in faces.items()
            if len(o) == 1 or attrs[o[0][0]] != attrs[o[1][0]]
            or rng.random() < 0.01]
    order = rng.permutation(len(keep))
    with open(os.path.join(folder, "model.1.node"), "w") as h:
        h.write(f"{len(pts)} 3 0 0\n")
        h.writelines(f"{n + 1} {p[0]:.17g} {p[1]:.17g} {p[2]:.17g}\n"
                     for n, p in enumerate(pts))
        h.write("# trailing comment as written by TetGen\n")
    with open(os.path.join(folder, "model.1.ele"), "w") as h:
        h.write(f"{len(tets)} 4 1\n")
        h.writelines(f"{e + 1} {t[0]+1} {t[1]+1} {t[2]+1} {t[3]+1} {attrs[e]}\n"
                     for e, t in enumerate(tets))
    with open(os.path.join(folder, "model.1.neigh"), "w") as h:
        h.write(f"{len(tets)} 4\n")
        h.writelines(f"{e + 1} {n[0]} {n[1]} {n[2]} {n[3]}\n"
                     for e, n in enumerate(neigh))
    with open(os.path.join(folder, "model.1.face"), "w") as h:
        h.write(f"{len(keep)} 1\n")
        for c, idx in enumerate(order):
            n = rng.permutation(keep[idx])
            h.write(f"{c + 1} {n[0]+1} {n[1]+1} {n[2]+1} 1\n")
    return len(tets)


def resistivity_text(spheres=True, fixed=None):
    text = ("5\n1 1.0e9 -1 1\n2 0.25 -1 1\n3 100.0 3 0\n"
            "4 10.0 5 0\n5 500.0 2 1\n0.0 0.0 0.0\n30.0\n")
    if spheres:
        text += ("3\n8 3.0 0.2 0.5\n15 6.0 0.1 0.4\n40 15.0 0.0 0.3\n"
                 "3\n0 0 0 3\n3 1.0\n6 2.0\n9 8.0\n"
                 "10 -5 0 2\n2 0.8\n8 5.0\n-8 12 0 1\n4 1.5\n")
    else:
        text += "0\n0\n"
    if fixed is not None:
        text += fixed
    return text


SEDIMENT = "1.0 -2.0\n18\n5.0\n0.2\n20\n6\n3.0\n2\n1 3\n2 3\n"
FIXED = "1\n2.0 3.0 6.0\n14 10 5\n25\n-1 1\n55.0\n"

CASES = [
    # name, C++ flags, Python options, resistivity text, fixed build
    ("plain", [], {}, resistivity_text(), False),
    ("no_spheres", [], {}, resistivity_text(spheres=False), False),
    ("rotate", ["-rotate"], {"ROTATE": True}, resistivity_text(), False),
    ("div_all", ["-div_all"], {"DIV_ALL": True}, resistivity_text(), False),
    ("sediment", ["-sediment"], {"INCLUDE_SEDIMENT": True},
     resistivity_text(), False),
    ("fixed_region", [], {"USE_ADDITIONAL_FIXED_REGION": True},
     resistivity_text(fixed=FIXED), True),
]


def main():
    base = tempfile.mkdtemp(prefix="t2f_")
    inputs = os.path.join(base, "inputs")
    os.makedirs(inputs)
    ne = make_tetgen(inputs, NUM_CELLS, JITTER, SEED)
    print(f"synthetic mesh: {ne} tetrahedra")
    failures = 0
    for name, flags, options, res_text, fixed in CASES:
        cpp_dir = os.path.join(base, name, "cpp")
        py_dir = os.path.join(base, name, "py")
        shutil.copytree(inputs, cpp_dir)
        for text, fname in ((res_text, "resistivity_attr.dat"),
                            (SEDIMENT, "sediment_layer.dat")):
            with open(os.path.join(cpp_dir, fname), "w") as handle:
                handle.write(text)
        binary = CPP_BINARY_FIXED if fixed else CPP_BINARY
        t0 = time.time()
        subprocess.run([binary, "model.1", *flags], cwd=cpp_dir, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        t1 = time.time()
        params = {"ROOT_NAME": os.path.join(cpp_dir, "model.1"),
                  "RESISTIVITY": os.path.join(cpp_dir, "resistivity_attr.dat"),
                  "SEDIMENT": os.path.join(cpp_dir, "sediment_layer.dat"),
                  "OUT_DIR": py_dir, **options}
        result = tetgen_to_femtic(params)
        t2 = time.time()
        names = ["mesh.dat", "resistivity_block_iter0.dat", "model.1.femtic.vtk"]
        if fixed:
            names.append("model.1.faceAboveFixedRegion.vtk")
        bad = [n for n in names
               if not filecmp.cmp(os.path.join(cpp_dir, n),
                                  os.path.join(py_dir, n), shallow=False)]
        failures += bool(bad)
        print(f"{name:14s} blocks={result['blocks']['num_blocks']:6d}  "
              f"C++ {t1 - t0:5.2f}s  py {t2 - t1:5.2f}s  "
              f"{'IDENTICAL' if not bad else 'DIFFERS: ' + ', '.join(bad)}")
    print("all cases identical" if not failures else f"{failures} case(s) differ"
          f" - see {base}")
    if not failures:
        shutil.rmtree(base)
    return failures


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
