#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
py4mt_bundle.py - pack a script together with the py4mt modules it needs.

Algorithm
---------
1. The script is parsed with ast; nothing is executed.  All imports are
   collected, wherever they sit in the file (also inside functions, try/except
   and if blocks):  "import x.y", "from x import a, b", relative imports, and
   importlib.import_module("x") / __import__("x") with a literal name.
2. Each name is looked up in the order
       modules directory  ->  its sub-directories  ->  directory of the script
   (sub-directories named old or __pycache__ and hidden ones are skipped; this
   is the sys.path that the py4mt scripts set up).  A hit is a package
   (x/__init__.py, with all parent packages), a compiled extension (x*.so,
   x*.pyd) or x.py.  The first hit wins.  Names without a hit are external
   (standard library, numpy, scipy, ...) and are only reported.
3. Every hit is scanned in turn, until no new file appears (transitive closure).
4. The files are written to a .zip or .tar archive, with the layout
       <prefix>/modules/...      <prefix>/scripts/...
   The default prefix is py4mt, so unpacking the archive in $PY4MTX_ROOT
   recreates $PY4MTX_ROOT/py4mt/modules/, which the scripts put on sys.path.

Usage
-----
    python3 py4mt_bundle.py SCRIPT [SCRIPT ...] [-o OUT] [-m DIR] [-p PREFIX]
                            [-d] [-n]

    -o OUT     archive name; the format follows the suffix: .zip, .tgz,
               .tar.gz, .tar.bz2, .tar.xz.  Default: <script>_<YYYY-MM-DD>.zip
               (date in Paris time), in the current directory.  If OUT is an
               existing directory the default name is created inside it.
    -m DIR     modules directory (repeatable).  Default: the first directory
               "modules" above the script that holds .py files, else
               $PY4MTX_ROOT/py4mt/modules.
    -p PREFIX  top-level folder inside the archive (default py4mt; "" for none).
    -d         also pack X_readme.md, README_X.md and X_changelog.md of each
               packed X.py.
    -n         dry run: only list what would be packed.

Examples
--------
    python3 py4mt_bundle.py scripts/femtic/femtic_ens_post.py
    python3 py4mt_bundle.py scripts/general/mt_plot_data.py -d -o plot.tgz
    python3 py4mt_bundle.py a.py b.py -m ~/py4mt/modules -n

Limits
------
- The result is a superset: lazy and conditional imports are followed too.
- Imports with a computed name are reported as warnings and not followed.
- Data and config files are not packed.  Extension modules are copied as they
  are (they match one Python version); f2py sources are not packed.
- External packages are listed, not packed.  Their list is exact only from
  Python 3.10 on (sys.stdlib_module_names); older versions also list stdlib.

Author: Claude (Anthropic)
Generated: 2026-12-19
AI-generated code: review before use in production.
"""
from __future__ import annotations

import argparse
import ast
import datetime as dt
import os
import sys
import tarfile
import tokenize
import warnings
import zipfile
from pathlib import Path

STDLIB = frozenset(getattr(sys, "stdlib_module_names", ())) | frozenset(
    sys.builtin_module_names
)
SKIP_DIRS = {"old", "__pycache__"}
EXT_SUFFIXES = (".so", ".pyd")
TAR_MODES = {
    ".tar.gz": "w:gz", ".tgz": "w:gz",
    ".tar.bz2": "w:bz2", ".tbz2": "w:bz2",
    ".tar.xz": "w:xz", ".txz": "w:xz",
}


# ---------------------------------------------------------------- lookup ----
def search_path(modules_dirs, script_dir):
    """Directories searched for imports, in order."""
    dirs = []
    for m in modules_dirs:
        dirs.append(m)
        for sub in sorted(p for p in m.rglob("*") if p.is_dir()):
            rel = sub.relative_to(m).parts
            if any(q in SKIP_DIRS or q.startswith(".") for q in rel):
                continue
            dirs.append(sub)
    if script_dir not in dirs:
        dirs.append(script_dir)
    return dirs


def lookup(name, dirs):
    """All files that "import name" could mean in dirs (package, ext, .py)."""
    if not name.isidentifier():
        return []
    hits = []
    for d in dirs:
        pkg = d / name / "__init__.py"
        if pkg.is_file():
            hits.append(pkg)
        for suf in EXT_SUFFIXES:
            hits += sorted(d.glob(name + ".*" + suf))
            if (d / (name + suf)).is_file():
                hits.append(d / (name + suf))
        py = d / (name + ".py")
        if py.is_file():
            hits.append(py)
    return hits


def resolve_dotted(parts, dirs, note):
    """Files for "import a.b.c": package __init__ files plus the module file."""
    files = []
    for part in parts:
        hits = lookup(part, dirs)
        if not hits:
            break  # remaining parts are attributes (or missing)
        if len(hits) > 1:
            note("'%s' found %d times, using %s" % (part, len(hits), hits[0]))
        files.append(hits[0])
        if hits[0].name != "__init__.py":
            break
        dirs = [hits[0].parent]
    return files


# ------------------------------------------------------------------ scan ----
def scan(path):
    """Return ([(level, module, names)], [lineno of computed imports])."""
    with tokenize.open(path) as fh:
        src = fh.read()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # e.g. invalid escape sequences
        tree = ast.parse(src, filename=str(path))
    refs, dynamic = [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            refs += [(0, a.name, ()) for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            refs.append((node.level, node.module or "", tuple(a.name for a in node.names)))
        elif isinstance(node, ast.Call):
            f = node.func
            fname = f.id if isinstance(f, ast.Name) else getattr(f, "attr", None)
            if fname in ("import_module", "__import__"):
                a0 = node.args[0] if node.args else None
                if isinstance(a0, ast.Constant) and isinstance(a0.value, str):
                    mod = a0.value.lstrip(".")
                    refs.append((len(a0.value) - len(mod), mod, ()))
                else:
                    dynamic.append(node.lineno)
    return refs, dynamic


# ---------------------------------------------------------------- bundle ----
class Bundle:
    def __init__(self, modules_dirs):
        self.modules_dirs = modules_dirs
        self.root = modules_dirs[0].parent
        self.files = {}  # Path -> kind (script, module, local, ext, doc)
        self.external = set()
        self.notes = []

    def note(self, msg):
        if msg not in self.notes:
            self.notes.append(msg)

    def kind_of(self, path):
        if path.suffix in EXT_SUFFIXES:
            return "ext"
        if any(path.is_relative_to(m) for m in self.modules_dirs):
            return "module"
        return "local"

    def resolve(self, cur, level, mod, names, dirs):
        parts = [p for p in mod.split(".") if p]
        base = None
        if level:
            base = cur.parent
            for _ in range(level - 1):
                base = base.parent
        files = resolve_dotted(parts, [base] if level else dirs, self.note) if parts else []
        pkg_dir = None  # directory in which the imported names may be modules
        if parts and files and len(files) == len(parts) and files[-1].name == "__init__.py":
            pkg_dir = files[-1].parent
        elif not parts and level:
            pkg_dir = base
        if pkg_dir is not None:
            for n in names:
                if n != "*":
                    files += resolve_dotted([n], [pkg_dir], self.note)
        if not files:
            if level:
                self.note("%s: unresolved relative import of '%s%s'"
                          % (self.show(cur), "." * level, mod))
            elif parts and parts[0] not in STDLIB:
                self.external.add(parts[0])
        elif not level and parts[0] in STDLIB:
            self.note("%s: local file shadows standard library module '%s'"
                      % (self.show(files[0]), parts[0]))
        if level and (base / "__init__.py").is_file():
            files.insert(0, base / "__init__.py")
        return files

    def follow(self, script):
        dirs = search_path(self.modules_dirs, script.parent)
        self.files.setdefault(script, "script")
        todo, seen = [script], {script}
        while todo:
            cur = todo.pop()
            if cur.suffix != ".py":
                continue
            try:
                refs, dynamic = scan(cur)
            except (SyntaxError, ValueError, OSError) as exc:
                self.note("cannot parse %s: %s" % (self.show(cur), exc))
                continue
            for ln in dynamic:
                self.note("%s:%d: import with computed name, not followed"
                          % (self.show(cur), ln))
            for level, mod, names in refs:
                for f in self.resolve(cur, level, mod, names, dirs):
                    if f not in seen:
                        seen.add(f)
                        self.files.setdefault(f, self.kind_of(f))
                        todo.append(f)

    def add_docs(self):
        for p in [q for q in self.files if q.suffix == ".py"]:
            for name in ("%s_readme.md", "README_%s.md", "%s_changelog.md"):
                q = p.with_name(name % p.stem)
                if q.is_file():
                    self.files.setdefault(q, "doc")

    def arc_rel(self, path):
        for m in self.modules_dirs:
            if path.is_relative_to(m):
                return "modules/" + path.relative_to(m).as_posix()
        if path.is_relative_to(self.root):
            return path.relative_to(self.root).as_posix()
        return "scripts/" + path.name

    def show(self, path):
        return self.arc_rel(path)

    def entries(self, prefix):
        """Sorted [(kind, source, archive name)]; name clashes are dropped."""
        out, used = [], {}
        for src, kind in self.files.items():
            arc = self.arc_rel(src)
            arc = prefix + "/" + arc if prefix else arc
            if used.setdefault(arc, src) != src:
                self.note("name clash %s: %s skipped" % (arc, src))
                continue
            out.append((kind, src, arc))
        return sorted(out, key=lambda e: (e[0] != "script", e[2]))


# ------------------------------------------------------------------- I/O ----
def find_modules_dirs(script, explicit):
    if explicit:
        dirs = [Path(os.path.abspath(os.path.expanduser(d))) for d in explicit]
        bad = [str(d) for d in dirs if not d.is_dir()]
        if bad:
            sys.exit("error: not a directory: " + ", ".join(bad))
        return dirs
    for p in [script.parent, *script.parent.parents]:
        cand = p / "modules"
        if cand.is_dir() and any(cand.glob("*.py")):
            return [cand]
    root = os.environ.get("PY4MTX_ROOT")
    if root and (Path(root) / "py4mt" / "modules").is_dir():
        return [Path(os.path.abspath(Path(root) / "py4mt" / "modules"))]
    sys.exit("error: no modules directory found, use -m DIR")


def today_paris():
    try:
        from zoneinfo import ZoneInfo
        return dt.datetime.now(ZoneInfo("Europe/Paris")).date().isoformat()
    except Exception:  # no tz database: local date
        return dt.date.today().isoformat()


def write_archive(out, entries):
    name = out.name.lower()
    if name.endswith(".zip"):
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9,
                             strict_timestamps=False) as z:
            for _, src, arc in entries:
                z.write(src, arc)
        return
    for suf, mode in TAR_MODES.items():
        if name.endswith(suf):
            break
    else:
        sys.exit("error: unknown archive suffix: %s" % out.name)

    def anon(ti):
        ti.uid = ti.gid = 0
        ti.uname = ti.gname = ""
        return ti

    with tarfile.open(out, mode) as t:
        for _, src, arc in entries:
            t.add(src, arcname=arc, recursive=False, filter=anon)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Pack a script with the py4mt modules it depends on.",
        epilog="See the module docstring for the algorithm and limits.")
    ap.add_argument("scripts", nargs="+", metavar="SCRIPT")
    ap.add_argument("-o", "--output", metavar="OUT")
    ap.add_argument("-m", "--modules", action="append", default=[], metavar="DIR")
    ap.add_argument("-p", "--prefix", default="py4mt")
    ap.add_argument("-d", "--docs", action="store_true")
    ap.add_argument("-n", "--dry-run", action="store_true")
    args = ap.parse_args(argv)

    scripts = [Path(os.path.abspath(s)) for s in args.scripts]
    for s in scripts:
        if not s.is_file() or s.suffix != ".py":
            sys.exit("error: not a python script: %s" % s)

    bundle = Bundle(find_modules_dirs(scripts[0], args.modules))
    for s in scripts:
        bundle.follow(s)
    if args.docs:
        bundle.add_docs()
    entries = bundle.entries(args.prefix.strip("/"))

    for kind, _, arc in entries:
        print("%-7s %s" % (kind, arc))
    if bundle.external:
        print("\nexternal (not packed): " + ", ".join(sorted(bundle.external)))
    for msg in bundle.notes:
        print("warning: " + msg, file=sys.stderr)
    if args.dry_run:
        print("\n%d files (dry run, nothing written)" % len(entries))
        return 0

    out = Path(args.output) if args.output else Path(".")
    if out.is_dir():
        out = out / ("%s_%s.zip" % (scripts[0].stem, today_paris()))
    write_archive(out, entries)
    print("\nwrote %s: %d files, %d kB packed" % (
        out, len(entries), (out.stat().st_size + 1023) // 1024))
    return 0


if __name__ == "__main__":
    sys.exit(main())
