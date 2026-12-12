FEMTIC mesh helpers in Python
=============================

Translated from the C++ tools of Yoshiya Usui (MIT, see LICENSE.txt).
Author of the translation: Claude (Anthropic), 2026-12-12.
AI-generated code: review before production use.

Requirements: Python 3 and numpy.


Contents
--------
femtic_tetgen2femtic.py      TetGen2Femtic    tetgen_to_femtic(params)
femtic_make_hexa_mesh.py     makeHexaMesh     make_hexa_mesh(params)
femtic_make_dhexa_mesh.py    makeDHexaMesh    make_dhexa_mesh(params)
femtic_make_tetra_mesh.py    makeTetraMesh     make_tetra_mesh(params)
  femtic_tetra_common.py       inputs, edge-length rules
  femtic_tetra_boundary.py     step 1: boundary curves
  femtic_tetra_triangulation.py step 2: 2-D mesh
  femtic_tetra_surface.py      step 3: altitudes and sea depths
  femtic_tetra_plc.py          step 4: output.poly for TetGen
femtic_mesh_common.py        shared file helpers
tests/                       byte comparison against the C++ programs


Calling convention
------------------
Each public function takes one dict and returns one dict. CAPITAL keys are
user parameters, lower-case keys are data. Indices in the dicts are 0-based.
Node coordinates are in m, except in makeTetraMesh, which keeps km like its
input files. Each main script also has a USER SECTION for direct runs.

    from femtic_tetgen2femtic import tetgen_to_femtic
    r = tetgen_to_femtic({"ROOT_NAME": "model.1", "OUT_DIR": "out"})

    from femtic_make_hexa_mesh import make_hexa_mesh
    r = make_hexa_mesh({"INPUT_FILE": "meshgen.inp", "OUT_DIR": "out"})

    from femtic_make_dhexa_mesh import make_dhexa_mesh
    r = make_dhexa_mesh({"INPUT_FILE": "meshgen.inp", "OUT_DIR": "out"})

    from femtic_make_tetra_mesh import make_tetra_mesh
    r = make_tetra_mesh({"IN_DIR": "run", "OUT_DIR": "out"})
    poly_nodes = r["step4"]["nodes"]        # (n, 3), km

make_tetra_mesh runs steps 1 to 4 and hands the results on as dicts. STEPS
selects consecutive steps; a run starting after step 1 reads the previous
step's files from OUT_DIR. make_tetra_mesh_step1 .. step4 can be called
directly. All inputs can also be given as dict entries (CONTROL,
ANALYSIS_DOMAIN, OBSERVING_SITES, COAST_LINES, ALTITUDE_DATA,
SEA_DEPTH_DATA, LAKES, SEDIMENT_DATA); the read_* functions return them in
the expected form. Errors are raised as exceptions where the C++ exits.

make_dhexa_mesh reads obs_site.dat from the folder of INPUT_FILE unless
OBS_SITE_FILE, OBS_POINTS or OBS_LINES is given.

OUT_DIR=None returns the results without writing files.

C++ command line / compile flag       dict key
----------------------------------    ---------------------------
-sediment                             INCLUDE_SEDIMENT
-rotate                               ROTATE
-div_all                              DIV_ALL
-D_ADDITIONAL_FIXED_AREA              USE_ADDITIONAL_FIXED_REGION
-D_TOPO                               TOPOGRAPHY
-D_BATHYMETRY                         BATHYMETRY
-thread                               none (the C++ only prints it)
-stp N                                STEPS=(N,)

For makeTetraMesh, the manual says that the control.dat keyword SURF_MESH is
always required. Both the SURF_MESH branch and the other one are ported.


Verification
------------
Output files were byte-identical to the C++ programs (g++ 13.3, x86-64):
  TetGen2Femtic  plain, no spheres, rotate, div_all, sediment, fixed region
                 (18 816 tetrahedra); plain, sediment, fixed region (233 280)
  makeHexaMesh   HEXA, TETRA, TETRA2, DHEXA, PRISM, DHEXA with topography and
                 with bathymetry, the author's example, a 60x60x40 TETRA2 grid
  makeDHexaMesh  the author's example without its TOPO entry (topo.xyz is
                 not supplied; 1 555 014 elements); 18 synthetic cases:
                 no, horizontal and full refinement, ellipsoids,
                 observation lines, level limit, 2D structure, sea, land
                 topography, sea floor with island
makeTetraMesh: all files of steps 1-4, on synthetic inputs (no example input
is supplied by the author). tests/compare_make_tetra_mesh.py covers named
cases with and without SURF_MESH, LAYERS, SEDIMENT, EXTENDED_REGION and
refinement options, plus 200 random cases; where an input is rejected, both
programs stop at the same step. Random inputs with several outlines often
overlap and are rejected; the 49 with one outline all passed steps 1-2.
A larger case (+-500 km, 60 sites, 2 x 200 000 topography points; 33 237
and 68 697 PLC nodes) was also identical. The TetGen step itself was not run,
and no real survey data has been used with any of the four tools.

To repeat:
    sh tests/build_cpp.sh /path/to/femtic-helpers
    python tests/compare_tetgen2femtic.py
    HEXA_EXAMPLE=/path/to/meshgen.inp python tests/compare_make_hexa_mesh.py
    python tests/compare_make_dhexa_mesh.py
    python tests/compare_make_tetra_mesh.py

Speed of make_dhexa_mesh on the author's example (2 cores): 28 s and 1.4 GB
peak memory; the C++ built with -O2 took 48 s.

Speed of make_tetra_mesh on the larger case: about 20 s, against 115 s for
the C++. Step 3 is faster in Python (6 s against 111 s), step 2 slower (13 s
against 4 s).


Problems found in the C++ code (behaviour kept unless stated)
------------------------------------------------------------
1. TetGen2Femtic, maximum edge length near sites: with three or more
   radius/length circles the outer segments are also extrapolated inwards and
   the minimum is taken. Circles (3 km, 1 km), (6, 2), (9, 8) give -1000 m at
   4.5 km where 1500 m is meant, so blocks there are split to single elements.
2. TetGen2Femtic: a site with zero circles segfaults the C++ program. The
   Python version ignores such a site (differs from C++).
3. TetGen2Femtic, *.faceAboveFixedRegion.vtk: CELL_TYPES, CELL_DATA and
   POINT_DATA headers use mesh-wide counts, so the file is not valid VTK.
4. makeHexaMesh, TETRA and TETRA2: resistivity block lines lack the min, max
   and n columns that HEXA, DHEXA and PRISM write. Check that your FEMTIC
   version reads them as intended.
5. makeDHexaMesh, observation lines: the value found at the second end point,
   and then beside the line, overwrites the earlier one instead of taking
   the smaller. Line (0,0,0)-(1,0,0), radius/length (1, 0.1), (3, 0.5),
   (10, 2): 2 km before the start gives 0.5 km, the nearer end alone 0.3.
6. makeDHexaMesh, topography file: a blank or header line is read as the
   point (0, 0, 0) and changes the mesh. Use files with data lines only.
7. makeDHexaMesh, sea model without an air layer (read from the code, not
   tested): the C++ reads outside its element array. The port stops the
   upward search there (differs from C++).

makeTetraMesh. Items marked (run) were seen in test runs; the others come
from reading the code and are reproduced as they are.
8.  (run) SURF_MESH with LAYERS stops with "Index of layer is improper" as
    soon as a lower-layer mesh has a triangle wider than MAX_ANGLE. With the
    default 150, all 20 named test cases and 12 of 13 random ones that got
    that far stopped. With 179.9 none did, at the price of allowing very flat
    triangles.
9.  (run) The first line of coast_line.dat (number of lines) is not checked.
    If it is missing, a negative number is read and the whole surface is
    taken as land. The port raises an error (differs from C++).
10. (run) A coast-line vertex exactly on the outline of the analysis domain
    is duplicated and step 2 fails.
11. (run) lake.dat y values are not inverted by INVERT_YCOORD.
12. (run) SEDIMENT without SURF_MESH stops if there is sea on a model side.
13. LAYERS without SURF_MESH cuts the model off at the first layer depth.
14. With SURF_MESH and LAYERS, node spacing on the bottom edges is computed
    from the coordinates of the top edges. On side faces, the edge length is
    evaluated with (x, y) used as in-plane coordinates.
15. Ellipsoid settings are read up to the first line containing END, so
    CENTER, ROTATION and ELLIPSOIDS must come before EXTENDED_REGION.
16. Observation lines: as item 5, the second end point overrides the first.
17. Coast-line coarsening: the point-removal test compares the last point
    with itself.
18. Altitude and sea-depth files: a blank or header line is read as (0,0,0).
19. coast_line.dat: a last line without end flag adds a point (0, 0).
20. A coast line touching the domain outline without leaving the domain
    crashes the C++. The port raises an error.


Left out
--------
- TetGen2Femtic boundary classification by face marker (switched off in C++).
- makeHexaMesh binary VTK branch (writes points only) and numbering orders
  other than x-y-z (the C++ input reader rejects them).
- makeDHexaMesh compile flags _MERGE, _LAYERS, _VERTICAL_LENGTH_CTRL,
  _TOPO_FUNC, _DEBUG_WRITE (not set in the supplied Makefile), and the
  spherical observation-point regions (unreachable in the C++).
- makeTetraMesh compile flags _TOPO_FUNC, _MOD_FOR_NMT,
  _SEA_MESH_INDEPENDENTLY (not set in the supplied Makefile; _USE_OMP and
  _THICKNESS_FUNC are set there and are what was ported). NUM_THREADS is read
  and ignored.
