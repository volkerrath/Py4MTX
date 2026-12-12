"""
compare_make_hexa_mesh.py - byte-compare the Python port with makeHexaMesh.

Provenance
----------
Author : Claude (Anthropic)
Date   : 2026-12-12
Note   : AI-generated code. Review before production use.
"""

import filecmp
import os
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from femtic_make_hexa_mesh import make_hexa_mesh  # noqa: E402

# ==========================================================================
# USER SECTION
# ==========================================================================
CPP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cpp_build")
CPP_BINARIES = {                      # built by build_cpp.sh
    "plain": os.path.join(CPP_DIR, "hexamesh"),
    "topo": os.path.join(CPP_DIR, "hexamesh_topo"),
    "bathy": os.path.join(CPP_DIR, "hexamesh_bathy"),
}
# ==========================================================================

# uneven blocks, odd cell counts, overlapping anomalies, both -1 groupings
INPUT = """DIVISION_NUMBERS
7 6 9
X_COORDINATES
-40 -9 -1.3 -0.35 0.1 0.8 7 40
Y_COORDINATES
-35 -6 -0.9 0.15 0.7 5.5 35
Z_COORDINATES
-30 -8 -1 0 0.3 0.7 1.5 4 12 45
LAYERS
4 3 5 7 9
LAYER 2 3
3 2 5 7
-1
LAYER 4 4
-1
2 3 6
INITIAL_RESISTIVITY
100.0
AIR_RESISTIVITY
1.0e+9
ANOMALIES
3
-1.0 1.0 -1.0 1.0 0.2 3.0 1.0 1
0.0 30.0 -20.0 2.0 1.0 20.0 3.3 0
-40 40 -35 35 0 0.3 0.3 1
{mesh_type}
END
"""

CASES = [("HEXA", "plain"), ("TETRA", "plain"), ("TETRA2", "plain"),
         ("DHEXA", "plain"), ("PRISM", "plain"), ("DHEXA", "topo"),
         ("DHEXA", "bathy"), ("TETRA", "bathy")]
NAMES = ["mesh.dat", "resistivity_block_iter0.dat", "MeshData.vtk"]


def run_case(base, label, text, build):
    cpp_dir = os.path.join(base, label, "cpp")
    py_dir = os.path.join(base, label, "py")
    os.makedirs(cpp_dir)
    inp = os.path.join(cpp_dir, "meshgen.inp")
    with open(inp, "w") as handle:
        handle.write(text)
    t0 = time.time()
    subprocess.run([CPP_BINARIES[build]], cwd=cpp_dir, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t1 = time.time()
    # TOPOGRAPHY / BATHYMETRY stand for the C++ compile-time flags
    make_hexa_mesh({"INPUT_FILE": inp, "OUT_DIR": py_dir,
                    "TOPOGRAPHY": build == "topo",
                    "BATHYMETRY": build == "bathy"})
    t2 = time.time()
    bad = [n for n in NAMES
           if not filecmp.cmp(os.path.join(cpp_dir, n),
                              os.path.join(py_dir, n), shallow=False)]
    print(f"{label:24s} C++ {t1 - t0:5.2f}s  py {t2 - t1:5.2f}s  "
          f"{'IDENTICAL' if not bad else 'DIFFERS: ' + ', '.join(bad)}")
    return bool(bad)


def main():
    base = tempfile.mkdtemp(prefix="hex_")
    failures = 0
    for mesh_type, build in CASES:
        if build == "bathy" and mesh_type != "DHEXA":
            continue          # the C++ bathymetry build rejects other types
        failures += run_case(base, f"{mesh_type}_{build}",
                             INPUT.format(mesh_type=mesh_type), build)
    example = os.environ.get("HEXA_EXAMPLE", "")
    if os.path.isfile(example):
        with open(example) as handle:
            text = handle.read()
        failures += run_case(base, "author_example", text, "plain")
    print("all cases identical" if not failures else
          f"{failures} case(s) differ - see {base}")
    if not failures:
        shutil.rmtree(base)
    return failures


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
