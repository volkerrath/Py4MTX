"""
compare_make_tetra_mesh.py - run the compiled C++ makeTetraMesh and the Python
translation on the same synthetic inputs and compare every output file byte by
byte.

Provenance
----------
Author : Claude (Anthropic)
Date   : 2026-12-12
Note   : AI-generated code. Review before production use.

Build the C++ programs first: sh tests/build_cpp.sh /path/to/femtic-helpers
Lines:  IDENTICAL  all output files are equal
        REJECTED   C++ and Python both stop at the same step (bad input)
        FAIL       anything else
"""

import filecmp
import glob
import os
import random
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]

from femtic_make_tetra_mesh import make_tetra_mesh  # noqa: E402
from tetra_cases import (blob, control_text, sites_text,  # noqa: E402
                         step1_cases, topo_files, write_case)

SKIPPED_FILES = ("makeTetraMesh.log",)


def sediment_file(seed):
    """Random x_y_thickness.dat."""
    rng = random.Random(seed)
    rows = ["6 5\n"]
    for j in range(5):
        for i in range(6):
            thickness = rng.choice([-1.0, rng.uniform(0.2, 1.0)])
            rows.append(f"{-60 + 24 * i + rng.uniform(-2, 2):.4f} "
                        f"{-60 + 30 * j + rng.uniform(-2, 2):.4f} "
                        f"{thickness:.4f}\n")
    return "".join(rows)


def add_keywords(files, keywords, seed):
    files["control.dat"] = files["control.dat"].replace(
        "END\n", keywords + "END\n")
    if "SEDIMENT" in keywords:
        files["x_y_thickness.dat"] = sediment_file(seed)
    return files


OPTIONS = {
    "plain": "",
    "extended": "EXTENDED_REGION\n100 120 130 140\n",
    "idw": "HEIGHT_DEVIATION\n0.02\nIDW_FACTOR\n2.5\n"
           "INTERPOLATE\n12.0 4 0.001\n",
    "layers": "LAYERS\n3\n20.0 45.0 70.0\n",
    "surf": "SURF_MESH\n",
    "surf_layers": "SURF_MESH\nLAYERS\n3\n20.0 45.0 70.0\nMAX_ANGLE\n179.9\n",
    "surf_layers_150": "SURF_MESH\nLAYERS\n1\n35.0\n",
    "surf_sediment": "SURF_MESH\nSEDIMENT\n0.5\n",
    "surf_refine": "SURF_MESH\nOUTER_EDGE_LENGTH\n8.0\nSUPER_TRIANGLE\n2.0\n"
                   "ITER_MAX\n30 100\nMAX_ANGLE\n110.0\nALPHA\n1.3\n",
}


def random_case(seed):
    """Random domain, coast lines, sites and keywords."""
    rng = random.Random(1000 + seed)
    x0, x1 = -rng.uniform(30, 80), rng.uniform(30, 80)
    y0, y1 = -rng.uniform(30, 80), rng.uniform(30, 80)
    domain = (f"{x0:.3f} {x1:.3f}\n{y0:.3f} {y1:.3f}\n"
              f"{-rng.uniform(60, 150):.3f} {rng.uniform(80, 200):.3f}\n")
    lines = []
    for _ in range(rng.randint(1, 4)):
        lines.append((blob(rng, rng.uniform(x0, x1) * rng.choice((1.0, 1.7)),
                           rng.uniform(y0, y1) * rng.choice((1.0, 1.7)),
                           rng.uniform(4, 45), rng.randint(5, 90),
                           clockwise=rng.random() < 0.3,
                           wobble=rng.uniform(0.0, 0.3),
                           fixed=rng.choice((0.0, 0.1))), 1))
    sites = sites_text([(round(rng.uniform(-15, 15), 3),
                         round(rng.uniform(-15, 15), 3),
                         [(2.0, 0.8), (6.0, 2.0)])
                        for _ in range(rng.randint(1, 4))])
    keywords = OPTIONS[rng.choice(list(OPTIONS))]
    if rng.random() < 0.2:
        keywords += "COAST_SMOOTHING\n4 60.0 2.0\n"
    from tetra_cases import coast_text
    files = {"analysis_domain.dat": domain,
             "control.dat": control_text(rotation=round(rng.uniform(0, 90), 2)
                                         if rng.random() < 0.3 else 0.0),
             "observing_site.dat": sites,
             "coast_line.dat": coast_text(lines)}
    if rng.random() < 0.15:
        add_keywords(files, "INVERT_YCOORD\n", seed)
    return add_keywords(topo_files(seed, files), keywords, seed)


def compare(folder, files, program):
    """Returns (status, detail)."""
    shutil.rmtree(folder, ignore_errors=True)
    write_case(folder, files)
    out = os.path.join(folder, "py")
    os.makedirs(out)
    stop = None
    for step in (1, 2, 3, 4):
        try:
            run = subprocess.run([program, "-stp", str(step)], cwd=folder,
                                 capture_output=True, timeout=300)
            code = run.returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
        try:
            make_tetra_mesh({"IN_DIR": folder, "OUT_DIR": out,
                             "STEPS": (step,) if step == 1 else
                             tuple(range(1, step + 1))})
            error = None
        except Exception as exception:       # compared with the C++ result
            error = f"{type(exception).__name__}: {exception}"
        if code or error:
            if code and error:
                stop = f"REJECTED at step {step}: {error}"
                break
            return "FAIL", f"step {step}: C++ returned {code}, Python {error}"
        names = [os.path.basename(p) for p in glob.glob(f"{folder}/*")
                 if os.path.isfile(p)]
        names = [n for n in names if n not in files and n not in SKIPPED_FILES]
        bad = sorted(n for n in names
                     if not os.path.isfile(f"{out}/{n}")
                     or not filecmp.cmp(f"{folder}/{n}", f"{out}/{n}",
                                        shallow=False))
        if bad:
            return "FAIL", f"step {step}: different files {bad}"
    if stop:
        return "REJECTED", stop
    return "IDENTICAL", f"{len(names)} files"


if __name__ == "__main__":
    # ======================================================================
    # USER SECTION
    PROGRAM = os.path.join(HERE, "cpp_build", "maketetra")
    WORK_DIR = os.path.join(HERE, "cpp_build", "tetra_runs")
    SEEDS = (11,)                  # seeds of the named cases
    OPTION_NAMES = ("plain", "extended", "idw", "layers", "surf",
                    "surf_layers", "surf_layers_150", "surf_sediment",
                    "surf_refine")
    RANDOM_SEEDS = range(0, 200)   # random cases
    VERBOSE = False                # print every case
    # ======================================================================

    totals = {}
    jobs = []
    for seed in SEEDS:
        for option in OPTION_NAMES:
            for name, files in step1_cases(seed).items():
                jobs.append((f"{seed}/{option}/{name}", add_keywords(
                    topo_files(seed, files), OPTIONS[option], seed)))
    jobs += [(f"random/{seed}", random_case(seed)) for seed in RANDOM_SEEDS]

    for label, files in jobs:
        status, detail = compare(os.path.join(WORK_DIR, label), files, PROGRAM)
        group = label.split("/")[1] if not label.startswith("random") \
            else "random"
        totals.setdefault(group, {}).setdefault(status, 0)
        totals[group][status] += 1
        if VERBOSE or status == "FAIL":
            print(f"{status:9s} {label:45s} {detail}")
        shutil.rmtree(os.path.join(WORK_DIR, label), ignore_errors=True)
    for group, counts in totals.items():
        print(f"{group:16s}", ", ".join(f"{k} {v}"
                                        for k, v in sorted(counts.items())))
    failed = sum(c.get("FAIL", 0) for c in totals.values())
    print("FAILURES:", failed)
    sys.exit(1 if failed else 0)
