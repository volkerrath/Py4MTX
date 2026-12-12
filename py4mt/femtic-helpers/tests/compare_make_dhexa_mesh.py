"""
compare_make_dhexa_mesh.py - byte-compare the Python port with makeDHexaMesh.

All inputs are synthetic (the author's example has no topography file).

Provenance
----------
Author : Claude (Anthropic)
Date   : 2026-12-12
Note   : AI-generated code. Review before production use.
"""

import filecmp
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from femtic_make_dhexa_mesh import make_dhexa_mesh  # noqa: E402

# ==========================================================================
# USER SECTION
# ==========================================================================
CPP_BINARY = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "cpp_build", "dhexamesh")    # built by build_cpp.sh
SEED = 11
KEEP_OUTPUT = False
# ==========================================================================

X = [-40, -25, -16, -11, -8, -6, -4.5, -3, -2, -1, 0, 1, 2, 3, 4.5, 6, 8, 11,
     16, 25, 40]
Y = [-40, -24, -15, -10, -7, -5, -3.5, -2.2, -1, 0, 1.3, 2.5, 4, 6, 9, 14, 23,
     40]
Z = [-30, -12, -6, -3, -1.6, -1.0, -0.6, -0.3, 0, 0.25, 0.55, 1.0, 1.6, 2.4,
     3.6, 5.5, 9, 16, 35]
NAMES = ["mesh.dat", "resistivity_block_iter0.dat", "MeshData.vtk"]

CUBOIDS = """CUBOIDS
0.3 -0.2 0.0
25.0
3
8 6 2.0 0.6
16 14 6.0 1.6
32 30 20.0 5.0
"""
ELLIPSOIDS = """ELLIPSOIDS
-1.0 1.5 0.0
-35.0
3
4.0 0.7 0.3 0.6 0.5
11.0 2.0 0.2 0.5 0.4
25.0 8.0 0.1 0.4 0.3
"""
ANOMALIES = """ANOMALIES
3
-4.5 4.5 -5 4 0.25 3.6 5.0 1
-25 25 -24 23 1.0 9 30.0 0
2 16 -40 40 0 1.0 700.0 0
"""


def obs_text(depth, lines):
    """Observation points (and optionally lines) at depth z = depth."""
    out = ["4"]
    for x, y in ((-3.1, -2.4), (0.4, 0.3), (2.7, 3.1), (5.2, -3.3)):
        out += [f"{x} {y} {depth}", "3", "1.0 0.3 0.0", "2.6 0.8 0.3",
                "7.0 2.0 0.5"]
    if lines:
        out += ["2",
                f"-12 -9 {depth}", f"9 7 {depth}", "3", "0.8 0.5", "2.5 1.2",
                "6.0 4.0",
                f"6 6 {depth}", f"14 -2 {depth}", "2", "1.0 0.7", "4.0 3.0"]
    else:
        out += ["0"]
    return "\n".join(out) + "\n"


def topo_text(kind, seed):
    """Scattered x y z points; z positive downwards (km)."""
    rng = np.random.default_rng(seed)
    near = rng.uniform(-14, 14, size=(5000, 2))
    far = rng.uniform(-45, 45, size=(3000, 2))
    xy = np.vstack([near, far])
    x, y = xy[:, 0], xy[:, 1]
    r2 = (x + 2.0) ** 2 + (y - 1.0) ** 2
    if kind == "land":          # hills above 0, a sea basin below
        z = (-0.55 * np.exp(-r2 / 30.0)
             + 0.9 / (1.0 + np.exp(-(x - 4.0 + 0.3 * y) / 1.0))
             - 0.15 * np.sin(x / 2.0) * np.cos(y / 2.5))
    else:                       # sea floor near 1 km with an island
        z = (1.0 - 1.6 * np.exp(-r2 / 18.0)
             - 0.9 * np.exp(-((x - 7) ** 2 + (y + 6) ** 2) / 6.0)
             + 0.12 * np.sin(x / 3.0) * np.sin(y / 2.0))
    rows = [f"{a:.4f} {b:.4f} {c:.5f}" for a, b, c in zip(x, y, z)]
    rows.insert(100, "")            # read as the point (0, 0, 0) by both
    return "\n".join(rows) + "\n"


def meshgen(kind, options):
    """meshgen.inp for one case."""
    text = [f"DIVISION_NUMBERS\n{len(X) - 1} {len(Y) - 1} {len(Z) - 1}"]
    for name, values in (("X", X), ("Y", Y), ("Z", Z)):
        text.append(f"{name}_COORDINATES\n" + " ".join(map(str, values)))
    text.append(f"TYPE\n{options.get('type', 1)}")
    if kind == "sea":
        text.append("SEA_DEPTH\n1.0\nSEA_RESISTIVITY\n0.3\n"
                    f"THRE_SEA_DEPTH\n{options.get('thre', 0.25)}")
    text.append("INITIAL_RESISTIVITY\n100.0\nAIR_RESISTIVITY\n1.0e+10")
    if "limit" in options:
        text.append(f"LEVEL_LIMIT_PARAM_CELL\n{options['limit']}")
    if options.get("two_d"):
        text.append("2D_STRUCTURE")
    text.append(CUBOIDS.strip())
    if options.get("ellipsoids"):
        text.append(ELLIPSOIDS.strip())
    if options.get("topo"):
        text.append("TOPO\ntopo.xyz\n3\n6.0\n0.001")
    text.append(ANOMALIES.strip())
    text.append("END")
    return "\n".join(text) + "\n"


# label, kind of model, options
CASES = [
    ("no_refinement", "flat", {"type": 0}),
    ("horizontal", "flat", {}),
    ("full", "flat", {"type": 2}),
    ("ellipsoid_lines", "flat", {"ellipsoids": True, "lines": True}),
    ("ellipsoid_lines_full", "flat",
     {"ellipsoids": True, "lines": True, "type": 2}),
    ("level_limit_0", "flat", {"limit": 0}),
    ("level_limit_1_full", "flat", {"limit": 1, "type": 2}),
    ("two_d", "flat", {"two_d": True}),
    ("sea_flat", "sea", {}),
    ("topo_none_refine", "land", {"topo": True, "type": 0}),
    ("topo_horizontal", "land", {"topo": True}),
    ("topo_full", "land", {"topo": True, "type": 2, "lines": True}),
    ("topo_limit_1", "land", {"topo": True, "limit": 1}),
    ("topo_two_d", "land", {"topo": True, "two_d": True}),
    ("sea_topo_horizontal", "sea", {"topo": True}),
    ("sea_topo_full", "sea", {"topo": True, "type": 2}),
    ("sea_topo_ellipsoid", "sea",
     {"topo": True, "ellipsoids": True, "lines": True, "type": 2,
      "limit": 1, "thre": 0.55}),
    ("sea_topo_two_d", "sea", {"topo": True, "two_d": True}),
]


def run_case(base, label, kind, options):
    cpp_dir = os.path.join(base, label, "cpp")
    py_dir = os.path.join(base, label, "py")
    os.makedirs(cpp_dir)
    files = {"meshgen.inp": meshgen(kind, options),
             "obs_site.dat": obs_text(1.0 if kind == "sea" else 0.0,
                                      options.get("lines", False))}
    if options.get("topo"):
        files["topo.xyz"] = topo_text(kind, SEED)
    for name, text in files.items():
        with open(os.path.join(cpp_dir, name), "w") as handle:
            handle.write(text)
    t0 = time.time()
    done = subprocess.run([CPP_BINARY], cwd=cpp_dir, stdout=subprocess.DEVNULL,
                          stderr=subprocess.PIPE, text=True)
    t1 = time.time()
    if done.returncode:
        print(f"{label:22s} C++ stopped: {done.stderr.strip()[-200:]}")
        return True
    result = make_dhexa_mesh({"INPUT_FILE": os.path.join(cpp_dir, "meshgen.inp"),
                              "OUT_DIR": py_dir})
    t2 = time.time()
    names = NAMES + (["depth.vtk"] if options.get("topo") else [])
    bad = [n for n in names
           if not filecmp.cmp(os.path.join(cpp_dir, n),
                              os.path.join(py_dir, n), shallow=False)]
    mesh, model = result["mesh"], result["model"]
    print(f"{label:22s} elements {len(mesh['elements']):7d} blocks "
          f"{model['num_blocks']:6d}  C++ {t1 - t0:5.2f}s  py {t2 - t1:5.2f}s  "
          f"{'IDENTICAL' if not bad else 'DIFFERS: ' + ', '.join(bad)}")
    return bool(bad)


def main():
    base = tempfile.mkdtemp(prefix="dhex_")
    failures = 0
    for label, kind, options in CASES:
        try:
            failures += run_case(base, label, kind, options)
        except Exception as error:                       # report, keep going
            print(f"{label:22s} Python stopped: {type(error).__name__}: {error}")
            failures += 1
    print("all cases identical" if not failures else
          f"{failures} case(s) differ - see {base}")
    if not failures and not KEEP_OUTPUT:
        shutil.rmtree(base)
    return failures


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
