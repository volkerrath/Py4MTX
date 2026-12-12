"""
tetra_cases.py - synthetic makeTetraMesh inputs for the comparison tests.

Provenance
----------
Author : Claude (Anthropic)
Date   : 2026-12-12
Note   : AI-generated code. Review before production use.
"""

import math
import os
import random


def blob(rng, cx, cy, radius, count, clockwise=False, wobble=0.25, fixed=0.0):
    """Closed wavy polygon as coast_line.dat rows."""
    phase1, phase2 = rng.uniform(0, 6.3), rng.uniform(0, 6.3)
    rows = []
    for i in range(count):
        t = 2.0 * math.pi * i / count
        if clockwise:
            t = -t
        r = radius * (1.0 + wobble * math.sin(3 * t + phase1)
                      + 0.5 * wobble * math.sin(7 * t + phase2)
                      + 0.05 * rng.uniform(-1, 1))
        rows.append((cx + r * math.cos(t), cy + r * math.sin(t),
                     int(rng.random() < fixed)))
    return rows


def coast_text(lines):
    text = [f"{len(lines)}\n"]
    for rows, flag in lines:
        for i, (x, y, fix) in enumerate(rows):
            end = flag if i == len(rows) - 1 else 0
            text.append(f"{x:.6f} {y:.6f} {end} {fix}\n")
    return "".join(text)


def control_text(extra="", ellipsoids=None, center=(0.0, 0.0, 0.0),
                 rotation=0.0):
    ellipsoids = ellipsoids or [(15.0, 3.0, 0.2, 0.3, 0.5),
                                (35.0, 6.0, 0.1, 0.2, 0.3),
                                (90.0, 15.0, 0.0, 0.0, 0.0)]
    text = ["CENTER\n%s %s %s\n" % center, "ROTATION\n%s\n" % rotation,
            "ELLIPSOIDS\n%d\n" % len(ellipsoids)]
    text += [" ".join(map(str, e)) + "\n" for e in ellipsoids]
    text += [extra, "END\n"]
    return "".join(text)


def sites_text(points, lines=()):
    text = [f"{len(points)}\n"]
    for x, y, spheres in points:
        text.append(f"{x} {y}\n{len(spheres)}\n")
        text += [f"{r} {h}\n" for r, h in spheres]
    text.append(f"{len(lines)}\n")
    for start, end, layers in lines:
        text.append("%s %s\n%s %s\n%d\n" % (*start, *end, len(layers)))
        text += [f"{r} {h}\n" for r, h in layers]
    return "".join(text)


def step1_cases(seed):
    """name -> {file name: text}."""
    rng = random.Random(seed)
    domain = "-50 50\n-50 50\n-100 100\n"
    sites = sites_text([(3.0, 4.0, [(2.0, 0.8), (6.0, 2.0), (12.0, 4.0)]),
                        (-10.0, -5.0, [(1.5, 1.0), (8.0, 3.0)])])
    line_sites = sites_text(
        [(3.0, 4.0, [(2.0, 0.8), (6.0, 2.0)])],
        [((-20.0, -15.0), (15.0, 18.0), [(1.0, 1.0), (4.0, 2.5),
                                         (9.0, 6.0)])])

    def case(lines, control=None, site=None, box=domain):
        return {"analysis_domain.dat": box,
                "control.dat": control or control_text(),
                "observing_site.dat": site or sites,
                "coast_line.dat": coast_text(lines)}

    coast = (blob(rng, -55.0, -10.0, 60.0, 90), 1)
    island = (blob(rng, 25.0, 20.0, 9.0, 40), 1)
    lake = (blob(rng, -20.0, -15.0, 6.0, 30, clockwise=True), 1)
    second = (blob(rng, 52.0, -38.0, 27.0, 50), 1)
    open_line = (blob(rng, 0.0, 30.0, 5.0, 10), -1)
    start_inside = (blob(rng, -38.0, 38.0, 26.0, 60), 1)
    across = (blob(rng, 0.0, -62.0, 33.0, 70, fixed=0.15), 1)

    # points lying exactly on the outline of the domain
    edge = ([(-60.0, -20.0, 0), (-50.0, -18.0, 0), (-30.0, -15.0, 0),
             (-10.0, -5.0, 0), (5.0, -8.0, 0), (30.0, -25.0, 0),
             (50.0, -30.0, 0), (60.0, -35.0, 0), (60.0, -70.0, 0),
             (-60.0, -70.0, 0)], 1)
    speck = ([(10.0, 10.0, 0), (10.4, 10.1, 0), (10.2, 10.5, 0)], 1)

    # coast lines which do not cross each other
    west = (blob(rng, -70.0, 0.0, 33.0, 70), 1)
    east = (blob(rng, 60.0, -20.0, 30.0, 60), 1)
    north = (blob(rng, 5.0, 62.0, 22.0, 50), 1)
    middle = (blob(rng, 0.0, -10.0, 9.0, 40), 1)

    # edge_points and crossing_lines are rejected in step 2 (C++ and Python)
    cases = {
        "edge_points": case([edge]),
        "edge_points_reversed": case([(edge[0][::-1], 1)]),
        "speck": case([coast, speck], control_text(
            "COAST_SMOOTHING\n3 10.0 1.0\n")),
        "no_coast": case([]),
        "one_coast": case([coast]),
        "coast_island_lake": case([coast, island, lake]),
        "island_only": case([island]),
        "lake_only": case([lake]),
        "two_coasts": case([west, east, middle]),
        "three_coasts": case([west, east, north, middle]),
        "crossing_lines": case([start_inside, second, across]),
        "open_line": case([coast, open_line]),
        "clockwise_crossing": case(
            [(blob(rng, 55.0, 10.0, 40.0, 80, clockwise=True), 1)]),
        "rotated": case([coast, island], control_text(
            center=(5.0, -3.0, 1.0), rotation=30.0)),
        "smoothing": case([coast, island], control_text(
            "COAST_SMOOTHING\n5 100.0 1.2\nMAX_EDGE_RATIO\n1.5\n")),
        "exchange_outer": case([coast, lake], control_text(
            "EXCHANGE\nOUTER_EDGE_LENGTH\n4.0\n")),
        "invert_y": case([coast, island], control_text("INVERT_YCOORD\n")),
        "line_sites": case([coast, island], site=line_sites),
        "fixed_points": case([across, (blob(rng, 10.0, 5.0, 14.0, 120,
                                            fixed=0.2), 1)]),
        "lake_in_island": case([
            coast, (blob(rng, 27.0, 22.0, 14.0, 60), 1),
            (blob(rng, 27.0, 22.0, 4.0, 24, clockwise=True), 1)]),
        "large_angles": case([coast, island, lake], control_text(
            "ITER_MAX\n30 300\nMAX_ANGLE\n100.0\n")),
        "refine_options": case([coast, island], control_text(
            "ALPHA\n1.2\nBETA\n0.35\nLAPLACIAN\n0\nSUPER_TRIANGLE\n3.0\n")),
        "fine": case([coast, island, lake], control_text(ellipsoids=[
            (20.0, 0.8, 0.0, 0.0, 0.0), (60.0, 2.5, 0.2, 0.1, 0.1),
            (90.0, 6.0, 0.0, 0.0, 0.0)])),
    }
    return cases


def write_case(folder, files):
    os.makedirs(folder, exist_ok=True)
    for name, text in files.items():
        with open(os.path.join(folder, name), "w") as handle:
            handle.write(text)


def topo_files(seed, case_files):
    """
    Altitude, sea-depth and lake files for steps 3 and 4. Returns the files
    with the matching keywords added to control.dat.
    """
    rng = random.Random(seed + 7)

    def points(count, func):
        rows = []
        for _ in range(count):
            x, y = rng.uniform(-90, 90), rng.uniform(-90, 90)
            rows.append(f"{x:.4f} {y:.4f} {func(x, y):.5f}\n")
        return "".join(rows)

    files = dict(case_files)
    files["altitude.dat"] = points(1500, lambda x, y: 0.4 + 0.8
                                   * math.sin(x / 17.0) * math.cos(y / 23.0))
    files["sea_depth.dat"] = points(900, lambda x, y: 1.5 + 1.2
                                    * math.sin(x / 31.0 + y / 19.0))
    lakes = []
    rows = files["coast_line.dat"].split("\n")[1:]
    line = []
    for row in rows:
        if not row:
            continue
        x, y, end, _ = row.split()
        line.append((float(x), float(y)))
        if end != "0":
            cx = sum(p[0] for p in line) / len(line)
            cy = sum(p[1] for p in line) / len(line)
            lakes.append((cx, cy, round(rng.uniform(0.1, 0.5), 3)))
            line = []
    sign = -1.0 if "INVERT_YCOORD" in files["control.dat"] else 1.0
    files["lake.dat"] = f"{len(lakes)}\n" + "".join(
        f"{x:.4f} {sign * y:.4f} {h}\n" for x, y, h in lakes)
    extra = ("ALTITUDE\naltitude.dat\n0.05 1.0\n"
             "SEA_DEPTH\nsea_depth.dat\n0.1 2.5\n")
    text = files["control.dat"]
    files["control.dat"] = text.replace("END\n", extra + "END\n")
    return files
