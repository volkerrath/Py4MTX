"""
femtic_mesh_common.py - small helpers shared by the FEMTIC mesh-tool ports.

Provenance
----------
Author : Claude (Anthropic)
Date   : 2026-12-12
Note   : AI-generated code. Review before production use.

The algorithms are translated from the FEMTIC helper tools by
Yoshiya Usui (MIT License, Copyright (c) 2021); see LICENSE.txt.
"""

import os


class TokenStream:
    """Whitespace-separated token reader, mimicking C++ 'ifs >> value'."""

    def __init__(self, path):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Cannot open file {path}")
        with open(path, "r", encoding="utf-8-sig", errors="replace") as handle:
            self.tokens = handle.read().split()
        self.path = path
        self.pos = 0

    def word(self):
        if self.pos >= len(self.tokens):
            raise ValueError(f"Unexpected end of file in {self.path}")
        token = self.tokens[self.pos]
        self.pos += 1
        return token

    def integer(self):
        return int(self.word())

    def real(self):
        return float(self.word())


def out_path(out_dir, name):
    """Join OUT_DIR and a file name, creating the directory if needed."""
    os.makedirs(out_dir, exist_ok=True)
    return os.path.join(out_dir, name)


def write_lines(path, chunks):
    """Write an iterable of strings (each with its own newlines)."""
    with open(path, "w", encoding="ascii", newline="\n") as handle:
        handle.writelines(chunks)
