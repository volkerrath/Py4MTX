#!/bin/sh
# Build the original C++ tools for the comparison tests.
# Author: Claude (Anthropic), 2026-12-12. AI-generated; review before use.
# Usage: sh build_cpp.sh /path/to/femtic-helpers
set -e
SRC="$1"
[ -d "$SRC" ] || { echo "usage: sh build_cpp.sh /path/to/femtic-helpers"; exit 1; }
OUT="$(cd "$(dirname "$0")" && pwd)/cpp_build"
mkdir -p "$OUT"
CXX="${CXX:-g++}"
FLAGS="-O2 -DNDEBUG -w -include cstring -include cstdlib -include cmath"
T="$SRC/TetGen2Femtic/src"
H="$SRC/makeHexaMesh/src"
"$CXX" $FLAGS "$T"/*.cpp -o "$OUT/tetgen2femtic"
"$CXX" $FLAGS -D_ADDITIONAL_FIXED_AREA "$T"/*.cpp -o "$OUT/tetgen2femtic_fix"
"$CXX" $FLAGS "$H"/*.cpp -o "$OUT/hexamesh"
"$CXX" $FLAGS -D_TOPO "$H"/*.cpp -o "$OUT/hexamesh_topo"
"$CXX" $FLAGS -D_BATHYMETRY "$H"/*.cpp -o "$OUT/hexamesh_bathy"
"$CXX" $FLAGS "$SRC/makeDHexaMesh/src"/*.cpp -o "$OUT/dhexamesh"
"$CXX" $FLAGS -include climits -fopenmp -D_USE_OMP -D_THICKNESS_FUNC \
    "$SRC/makeTetraMesh/src"/*.cpp -o "$OUT/maketetra"
echo "binaries in $OUT"
