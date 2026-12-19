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
       ->  <root>/scripts (top level only)
   (sub-directories named old or __pycache__ and hidden ones are skipped; this
   is the sys.path that the py4mt scripts set up).  A hit is a package
   (x/__init__.py, with all parent packages), a compiled extension (x*.so,
   x*.pyd) or x.py.  The first hit wins.  Names without a hit are external
   (standard library, numpy, scipy, ...) and are only reported.
   If a packed name also exists in an old/ directory, a warning is printed:
   the rglob loop in the script preambles puts old/ on sys.path too, in front
   of modules/, so the original run may have imported the old file.
3. Every hit is scanned in turn, until no new file appears (transitive closure).
4. The files are written to a .zip or .tar archive, with the layout
       <prefix>/modules/...      <prefix>/scripts/...
   The default prefix is py4mt, so unpacking the archive in $PY4MTX_ROOT
   recreates $PY4MTX_ROOT/py4mt/modules/, which the scripts put on sys.path.
5. For sharing without a full Py4MTX installation (unless -r is given), a
   commented block is inserted at the top of each packed SCRIPT, below its
   docstring.  Two things are done, each only where it is needed:
   - The scripts read the environment variables PY4MTX_ROOT and PY4MTX_DATA.
     If any packed file uses them in code, the block sets both when they are
     not set (variables set in the shell are respected):
         PY4MTX_ROOT  = the folder that contains the folder py4mt/ holding the
                        script, wherever the archive was unpacked
         PY4MTX_DATA  = <PY4MTX_ROOT>/py4mt/data
     The top-level lines of the script that read them from the environment
     (PY4MTX_ROOT = os.environ["PY4MTX_ROOT"], also with .get(...)) are
     commented out, each with a note line above it; the block then defines
     the two names.  Other lines are not changed: an inline use of
     os.environ["PY4MTX_ROOT"] still works, because the block sets the
     variable in os.environ too (so the modules find it as well).
   - A script that uses modules but never touches sys.path (it relies on the
     user's PYTHONPATH or IDE settings) gets py4mt/modules and its
     sub-folders put on sys.path, with the loop that the other scripts use.
   A short BUNDLE.txt is added: how to run, the variables, the external
   packages to install, compiled extensions.  If the prefix is not py4mt the
   scripts cannot find their modules and no block is added (warning).

Usage
-----
    python3 py4mt_bundle.py SCRIPT [SCRIPT ...] [-o OUT] [-m DIR] [-p PREFIX]
                            [-d] [-r] [-n]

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
    -r         raw: pack the files unchanged (no block in the scripts, no lines
               commented out, no BUNDLE.txt).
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
- Data and config files are not packed.  The data paths in the script
  settings (built on PY4MTX_DATA) still have to be pointed to the user's data.
  Extension modules are copied as they are (they match one Python version and
  platform); f2py sources are not packed.
- External packages are listed, not packed.  Their list is exact only from
  Python 3.10 on (sys.stdlib_module_names); older versions also list stdlib.

Author: Claude (Anthropic)
Generated: 2026-12-19
Updated: 2026-12-19 (the PY4MTX_* lines of the packed scripts are commented out,
         the block defines the variables)
AI-generated code: review before use in production.
"""
from __future__ import annotations

import argparse
import ast
import datetime as dt
import io
import os
import re
import sys
import tarfile
import time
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
ENV_RE = re.compile(r"PY4MTX_[A-Z0-9_]+")
# import name -> install name, where they differ
PIP_NAMES = {"sklearn": "scikit-learn", "fitz": "PyMuPDF", "PIL": "Pillow",
             "sksparse": "scikit-sparse", "pywt": "PyWavelets",
             "IPython": "ipython", "pylab": "matplotlib"}

# Inserted at the top of each packed script (after docstring and __future__).
_P_TITLE = """\
# -- py4mt_bundle: Py4MTX environment ---------------------------------------
"""
_P_ENV_COMMENT = """\
# The Py4MTX scripts and modules read two environment variables:
#   PY4MTX_ROOT  the folder that CONTAINS the folder py4mt/ (the modules are
#                expected in $PY4MTX_ROOT/py4mt/modules)
#   PY4MTX_DATA  your data folder; the paths in the settings of this script
#                are built on it and must point to your own data
# So that this script runs as unpacked, the lines of the script that read
# them from the environment are commented out (see the notes "py4mt_bundle:
# commented out") and the two variables are set here.  If a variable is set
# in the shell it is used, otherwise:
#   PY4MTX_ROOT = the folder that contains the folder py4mt/ holding this file
#   PY4MTX_DATA = <PY4MTX_ROOT>/py4mt/data
# To use other folders, set the variables in the shell before starting, or
# replace setdefault(...) below by an assignment.
"""
_P_PATH_COMMENT = """\
# This script does not extend sys.path itself, so this block puts the folder
# py4mt/modules and its sub-folders on sys.path, as the other Py4MTX scripts
# do in their preamble.
"""
_P_HEAD = """\
from pathlib import Path as _Path
try:
    _here = _Path(__file__).resolve()
except NameError:  # interactive session: start at the current folder
    _here = _Path.cwd().resolve() / "_"
for _up in _here.parents:
    if _up.name == "py4mt":
"""
_P_ENV = """\
        _os.environ.setdefault("PY4MTX_ROOT", str(_up.parent))
        _os.environ.setdefault("PY4MTX_DATA", str(_up / "data"))
"""
_P_PATH = """\
        for _p in [_up / "modules", *(_up / "modules").rglob("*")]:
            if _p.is_dir() and str(_p) not in _sys.path:
                _sys.path.insert(0, str(_p))
"""
_P_NAME = """\
{name} = _os.environ["{name}"]  # KeyError: not set, and no folder py4mt/ above
"""
_P_END = """\
        break
# -- end of py4mt_bundle block ----------------------------------------------
"""


def prologue(env=True, path=False, names=()):
    """The block to insert: env = defaults for PY4MTX_ROOT / PY4MTX_DATA,
    path = py4mt/modules and its sub-folders on sys.path, names = the
    variables PY4MTX_* whose lines in the script are commented out: the block
    defines them."""
    imports = ("import os as _os\n" if env else "") + (
        "import sys as _sys\n" if path else "")
    end = _P_END.replace("# --", "".join(_P_NAME.format(name=n)
                                         for n in names) + "# --", 1)
    return (_P_TITLE + (_P_ENV_COMMENT if env else "")
            + (_P_PATH_COMMENT if path else "") + imports + _P_HEAD
            + (_P_ENV if env else "") + (_P_PATH if path else "") + end)


PROLOGUE = prologue()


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
    scripts_root = modules_dirs[0].parent / "scripts"  # some scripts add it
    if scripts_root.is_dir() and scripts_root not in dirs:
        dirs.append(scripts_root)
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
        self.block_info = {}  # archive name of script -> what its block does
        self.commented = {}  # archive name of script -> PY4MTX_* names commented out
        self.old_dirs = sorted(p for m in modules_dirs for p in m.rglob("old")
                               if p.is_dir())  # not searched, only compared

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
        elif not level:
            if parts[0] in STDLIB:
                self.note("%s: local file shadows standard library module '%s'"
                          % (self.show(files[0]), parts[0]))
            for old in lookup(parts[0], self.old_dirs):
                self.note("'%s' also exists in %s (not packed); the script "
                          "preambles may put old/ in front of modules/"
                          % (parts[0], old.parent.name + "/" + old.name))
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


def read_py(path):
    """(text, encoding) of a python file; newlines are kept as they are."""
    raw = Path(path).read_bytes()
    enc, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
    return raw.decode(enc), enc


def parse(text):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ast.parse(text)


def touches_sys_path(tree):
    """True if the code (not comments or strings) uses sys.path anywhere."""
    return any(isinstance(n, ast.Attribute) and n.attr == "path"
               and isinstance(n.value, ast.Name) and n.value.id == "sys"
               for n in ast.walk(tree))


def env_statements(tree, lines):
    """[(node, name)]: the top-level statements that only read one variable
    PY4MTX_X from the environment into the name PY4MTX_X, such as
    PY4MTX_ROOT = os.environ["PY4MTX_ROOT"] or the same with .get(...) /
    os.getenv(...), and that take whole lines (not "a = 1; b = 2")."""
    out = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            target, value = node.target, node.value
        else:
            continue
        if not (isinstance(target, ast.Name) and ENV_RE.fullmatch(target.id)):
            continue
        keys = {c.value for c in ast.walk(value)
                if isinstance(c, ast.Constant) and isinstance(c.value, str)}
        reads = any(isinstance(c, ast.Attribute) and c.attr in ("environ", "getenv")
                    for c in ast.walk(value))
        if not (reads and target.id in keys):
            continue
        first = lines[node.lineno - 1]
        last = lines[node.end_lineno - 1].encode("utf-8")  # offsets are utf-8 bytes
        rest = last[node.end_col_offset:].decode("utf-8").strip()
        if first[:node.col_offset].strip() or (rest and not rest.startswith("#")):
            continue
        out.append((node, target.id))
    return out


def inject_prologue(path, env=True, modules=False):
    """(bytes, with_path, names): the script with the block after its
    docstring and __future__ imports.  env: define the PY4MTX_* defaults and
    comment out the top-level lines that read them from the environment (names
    = the variables of these lines, which the block defines).  modules: the
    bundle holds modules; a script that never touches sys.path then gets
    py4mt/modules on sys.path (with_path True).  bytes is None if no block is
    needed; the result is None if the block cannot be inserted safely."""
    text, enc = read_py(path)
    if _P_TITLE.strip() in text:  # a bundled script that is bundled again
        return None, False, ()
    tree = parse(text)
    with_path = modules and not touches_sys_path(tree)
    if not env and not with_path:
        return None, False, ()
    lines = list(io.StringIO(text, newline=""))  # split on \n, \r\n, \r only
    nl = "\r\n" if "\r\n" in text else "\n"
    found = env_statements(tree, lines) if env else []
    names = tuple(dict.fromkeys(n for _, n in found))
    block_text = prologue(env, with_path, names)
    body, i = tree.body, 0
    if (body and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)):
        i = 1
    while (i < len(body) and isinstance(body[i], ast.ImportFrom)
           and body[i].module == "__future__"):
        i += 1
    if i:
        at = body[i - 1].end_lineno
    else:  # no header statements: go below shebang, coding line and comments
        at = 0
        while at < len(lines) and lines[at].lstrip().startswith("#"):
            at += 1
    # comment out the environment lines, from the bottom up (line numbers)
    for node, name in sorted(found, key=lambda t: -t[0].lineno):
        if node.lineno <= at:  # cannot be: only docstring and __future__ above
            return None
        for k in range(node.lineno - 1, node.end_lineno):
            lines[k] = "# " + lines[k]
        lines[node.lineno - 1:node.lineno - 1] = [
            "# py4mt_bundle: commented out; %s is set in the block at the top%s"
            % (name, nl)]
    if at and not lines[at - 1].endswith(("\n", "\r")):
        lines[at - 1] += nl
    lines[at:at] = [nl + block_text.replace("\n", nl) + nl]
    new = "".join(lines)
    # safety: apart from the block and the commented-out lines, the syntax
    # tree must be unchanged
    n_block = len(parse(block_text).body)
    ntree = parse(new)
    drop = {id(n) for n, _ in found}
    rest = ast.Module(ntree.body[:i] + ntree.body[i + n_block:], [])
    old = ast.Module([n for n in tree.body if id(n) not in drop], [])
    if ast.dump(rest) != ast.dump(old):
        return None
    return new.encode(enc), with_path, names


def uses_env(paths):
    """True if the code of any file uses a PY4MTX_* variable (as a name or as
    a literal key); comments and docstrings that only mention it do not count."""
    for p in paths:
        if p.suffix != ".py":
            continue
        try:
            tree = parse(read_py(p)[0])
        except (UnicodeDecodeError, SyntaxError, ValueError, OSError):
            continue
        for n in ast.walk(tree):
            if isinstance(n, ast.Name) and ENV_RE.fullmatch(n.id):
                return True
            if (isinstance(n, ast.Constant) and isinstance(n.value, str)
                    and ENV_RE.fullmatch(n.value)):
                return True
    return False


def bundle_text(bundle, entries, prefix, env):
    """Content of BUNDLE.txt (ASCII)."""
    scripts = [a for k, _, a in entries if k == "script"]
    ext = [a for k, _, a in entries if k == "ext"]
    L = ["py4mt bundle", "============",
         "Scripts : " + ", ".join(Path(a).name for a in scripts),
         "Created : %s (Paris time), with py4mt_bundle.py" % today_paris(), "",
         "Run", "---",
         "Unpack anywhere, keep the folder name py4mt/, then for example",
         "    python3 " + scripts[0],
         "Paths and switches are set in the settings at the top of each script.",
         ""]
    if env:
        L += ["Environment", "-----------",
              "The Py4MTX scripts read two environment variables.  In the scripts",
              "of this archive the lines that read them (for example",
              "PY4MTX_ROOT = os.environ[\"PY4MTX_ROOT\"]) are commented out, each with",
              "a note \"py4mt_bundle: commented out\", and a block at the top of each",
              "script sets the variables instead.  A variable that is set in your",
              "shell is used; if not:",
              "    PY4MTX_ROOT  folder that contains py4mt/",
              "                 default: the place where you unpacked it",
              "    PY4MTX_DATA  your data folder",
              "                 default: <PY4MTX_ROOT>/py4mt/data",
              "To use other folders, set the variables in the shell, or edit the",
              "block (setdefault -> assignment).  The modules are not changed; they",
              "find the variables in os.environ, where the block puts them.",
              "Input and output paths in the script settings are built on",
              "PY4MTX_DATA and follow the author's data layout: point them to",
              "your own data.", ""]
    if bundle.external:
        names = ["%s (%s)" % (n, PIP_NAMES[n]) if n in PIP_NAMES else n
                 for n in sorted(bundle.external)]
        head = "Python packages to install (import name, install name if different)"
        L += [head, "-" * len(head)]
        line = " "
        for n in names:
            if len(line) + len(n) + 2 > 76:
                L.append(line)
                line = " "
            line += " " + n + ","
        L += [line.rstrip(","), ""]
    on_path = [Path(a).name for a, t in bundle.block_info.items()
               if "sys.path" in t]
    if on_path:
        L += ["Module path", "-----------",
              "These scripts do not set up sys.path themselves; the block at the",
              "top now puts py4mt/modules on it: " + ", ".join(on_path), ""]
    if ext:
        L += ["Compiled extension (tied to Python version and platform; the",
              "sources are not included):"] + ["    " + a for a in ext] + [""]
    head = "Contents (%d files besides this one)" % len(entries)
    L += [head, "-" * len(head)]
    L += ["    " + a for _, _, a in entries]
    return ("\n".join(L) + "\n").encode("ascii", "replace")


def add_env_support(bundle, entries, prefix):
    """Entries -> members (kind, source, archive name, data): the scripts get
    the block (environment defaults, module path) where needed and BUNDLE.txt
    is added."""
    env = uses_env([src for _, src, _ in entries])
    has_modules = any(k == "module" for k, _, _ in entries)
    if (env or has_modules) and prefix.split("/")[-1] != "py4mt":
        bundle.note("prefix is not 'py4mt': the scripts look for "
                    "$PY4MTX_ROOT/py4mt/modules, no block added to the scripts")
        env = has_modules = False
    members = []
    for kind, src, arc in entries:
        data = None
        if kind == "script":
            try:
                res = inject_prologue(src, env, has_modules)
            except (SyntaxError, UnicodeDecodeError, ValueError):
                res = None
            if res is None:
                bundle.note("%s: block not added (cannot be inserted safely)"
                            % arc)
            elif res[0] is not None:
                data = res[0]
                parts = []
                if env:
                    parts.append("environment defaults")
                if res[2]:
                    parts.append("%s commented out" % " + ".join(res[2]))
                    bundle.commented[arc] = res[2]
                if res[1]:
                    parts.append("modules on sys.path")
                bundle.block_info[arc] = " + ".join(parts)
        members.append((kind, src, arc, data))
    text = bundle_text(bundle, entries, prefix, env)
    name = (prefix + "/" if prefix else "") + "BUNDLE.txt"
    members.append(("info", None, name, text))
    return members


def write_archive(out, members):
    """members: (kind, source, archive name) or (..., data); data (bytes)
    replaces the content of source (None source: a new member)."""
    members = [(m + (None,))[:4] for m in members]
    name = out.name.lower()
    if name.endswith(".zip"):
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9,
                             strict_timestamps=False) as z:
            for _, src, arc, data in members:
                if data is None:
                    z.write(src, arc)
                    continue
                if src is None:
                    info = zipfile.ZipInfo(arc, time.localtime()[:6])
                    info.external_attr = 0o644 << 16
                else:
                    info = zipfile.ZipInfo.from_file(src, arc, strict_timestamps=False)
                info.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(info, data, compresslevel=9)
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
        for _, src, arc, data in members:
            if data is None:
                t.add(src, arcname=arc, recursive=False, filter=anon)
                continue
            if src is None:
                ti = tarfile.TarInfo(arc)
                ti.mtime, ti.mode = time.time(), 0o644
            else:
                ti = t.gettarinfo(src, arcname=arc)
            ti.size = len(data)
            t.addfile(anon(ti), io.BytesIO(data))


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Pack a script with the py4mt modules it depends on.",
        epilog="See the module docstring for the algorithm and limits.")
    ap.add_argument("scripts", nargs="+", metavar="SCRIPT")
    ap.add_argument("-o", "--output", metavar="OUT")
    ap.add_argument("-m", "--modules", action="append", default=[], metavar="DIR")
    ap.add_argument("-p", "--prefix", default="py4mt")
    ap.add_argument("-d", "--docs", action="store_true")
    ap.add_argument("-r", "--raw", action="store_true")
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
    prefix = args.prefix.strip("/")
    entries = bundle.entries(prefix)
    if args.raw:
        members = [e + (None,) for e in entries]
    else:
        members = add_env_support(bundle, entries, prefix)

    for kind, _, arc, data in members:
        patched = data is not None and kind == "script"
        tag = "  (added: %s)" % bundle.block_info[arc] if patched else ""
        print("%-7s %s%s" % (kind, arc, tag))
    if bundle.external:
        print("\nexternal (not packed): " + ", ".join(sorted(bundle.external)))
    for msg in bundle.notes:
        print("warning: " + msg, file=sys.stderr)
    if args.dry_run:
        print("\n%d files (dry run, nothing written)" % len(members))
        return 0

    out = Path(args.output) if args.output else Path(".")
    if out.is_dir():
        out = out / ("%s_%s.zip" % (scripts[0].stem, today_paris()))
    write_archive(out, members)
    print("\nwrote %s: %d files, %d kB packed" % (
        out, len(members), (out.stat().st_size + 1023) // 1024))
    return 0


if __name__ == "__main__":
    sys.exit(main())
