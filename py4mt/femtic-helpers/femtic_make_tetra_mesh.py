"""
femtic_make_tetra_mesh.py - make the TetGen input (PLC) of a 3-D tetrahedral
mesh with topography and bathymetry for FEMTIC.

Python translation of makeTetraMesh v1.3.2 (C++) by Yoshiya Usui, MIT
License, Copyright (c) 2021; see LICENSE.txt.

Provenance
----------
Author : Claude (Anthropic)
Date   : 2026-12-12
Note   : AI-generated code. Review before production use.

Callable functions (dict in, dict out; lengths in km):

    make_tetra_mesh(params)        steps 1-4 (or those in STEPS)
    make_tetra_mesh_step1(params)  boundary curves from the coast lines
    make_tetra_mesh_step2(params)  2-D mesh of the earth surface
    make_tetra_mesh_step3(params)  altitudes and sea depths of its nodes
    make_tetra_mesh_step4(params)  PLC: output.poly for TetGen, plc.vtk

Input files (in IN_DIR): control.dat, analysis_domain.dat,
observing_site.dat, coast_line.dat and, when needed, the altitude and
sea-depth files named in control.dat, lake.dat and x_y_thickness.dat.

Example
-------
    result = make_tetra_mesh({"IN_DIR": "run", "OUT_DIR": "run/out"})
    print(len(result["step4"]["nodes"]))

The input data can also be given in the dict, instead of the files:
CONTROL, ANALYSIS_DOMAIN, OBSERVING_SITES, COAST_LINES, ALTITUDE_DATA,
SEA_DEPTH_DATA, LAKES, SEDIMENT_DATA.
"""

import os

from femtic_tetra_boundary import make_tetra_mesh_step1, read_coast_lines
from femtic_tetra_common import (read_analysis_domain, read_control,
                                 read_observing_sites)
from femtic_tetra_plc import (make_tetra_mesh_step4, read_sediment_thickness)
from femtic_tetra_surface import (make_tetra_mesh_step3, read_lake_data,
                                  read_point_data)
from femtic_tetra_triangulation import make_tetra_mesh_step2

__all__ = [
    "make_tetra_mesh", "make_tetra_mesh_step1", "make_tetra_mesh_step2",
    "make_tetra_mesh_step3", "make_tetra_mesh_step4", "read_control",
    "read_analysis_domain", "read_observing_sites", "read_coast_lines",
    "read_point_data", "read_lake_data", "read_sediment_thickness",
]

_STEPS = {1: make_tetra_mesh_step1, 2: make_tetra_mesh_step2,
          3: make_tetra_mesh_step3, 4: make_tetra_mesh_step4}

# intermediate files read by a step when the previous one was not run here
_STAGE_FILES = (("CURVES_FILE", "boundary_curves"),
                ("RELATION_FILE", "boundary_curves_relation"),
                ("CURVE_NODE_FILE", "node_bound_curve"),
                ("NODE_FILE", "node_mesh"),
                ("TRIANGLE_FILE", "triangle_list"),
                ("MAP_FILE", "node_curves2mesh"))


def make_tetra_mesh(params):
    """
    Run steps of makeTetraMesh, handing the results on as dicts.

    params:
        IN_DIR  (str, default '.')   folder with the input files
        OUT_DIR (str or None)        folder for the output files (default
                                     IN_DIR); None writes nothing
        STEPS   (default (1,2,3,4))  consecutive step numbers
        WRITE_STAGE_VTK (bool)       surface_triangle*.vtk, default True
        plus the parameters of the step functions.
    A run which does not start at step 1 reads the intermediate files of the
    previous step from OUT_DIR.
    Returns {"step1": ..., "step4": ...} with the results of the steps run.
    """
    params = dict(params)
    in_dir = params.setdefault("IN_DIR", ".")
    out_dir = params.setdefault("OUT_DIR", in_dir)
    steps = tuple(params.pop("STEPS", (1, 2, 3, 4)))
    if (not steps or any(s not in _STEPS for s in steps)
            or steps != tuple(range(steps[0], steps[-1] + 1))):
        raise ValueError("STEPS must be consecutive numbers from 1 to 4")

    results = {}
    for step in steps:
        given = dict(params)
        if f"step{step - 1}" in results:
            given[f"STEP{step - 1}"] = results[f"step{step - 1}"]
        elif step > 1 and given.get(f"STEP{step - 1}") is None:
            if out_dir is None:
                raise ValueError("Without the previous step, OUT_DIR must "
                                 "hold its intermediate files")
            for key, name in _STAGE_FILES:
                given.setdefault(key, os.path.join(out_dir,
                                                   f"{name}.stp{step - 1}"))
        results[f"step{step}"] = _STEPS[step](given)
    return results


if __name__ == "__main__":
    # ======================================================================
    # USER SECTION
    IN_DIR = "."             # folder with the input files
    OUT_DIR = "."            # folder for the output files
    STEPS = (1, 2, 3, 4)     # steps to run, consecutive
    WRITE_STAGE_VTK = True   # write the intermediate surface_triangle*.vtk
    # ======================================================================

    RESULT = make_tetra_mesh({"IN_DIR": IN_DIR, "OUT_DIR": OUT_DIR,
                              "STEPS": STEPS,
                              "WRITE_STAGE_VTK": WRITE_STAGE_VTK})
    for NAME, VALUES in RESULT.items():
        print(f"{NAME}: {len(VALUES['nodes'])} nodes, "
              f"{len(VALUES['files'])} files")
