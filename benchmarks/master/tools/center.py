#!/usr/bin/env python3
"""Centre the tables and figures of ../README.md on GitHub.

Each table (a run of lines that start with "|") and each figure (a line that starts with "![") gets a
<div align="center"> wrapper, with the blank lines that GitHub needs to read Markdown in HTML blocks.
Blocks that already have the wrapper are not changed, so the script can run again after edits.
"""
import os

README = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "README.md")
OPEN, CLOSE = '<div align="center">', "</div>"


def is_block_line(line):
    return line.startswith("|") or line.startswith("![")


def main():
    lines = open(README).read().split("\n")
    out, i, wrapped = [], 0, 0
    in_code = False
    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            in_code = not in_code
        if in_code or not is_block_line(line):
            out.append(line)
            i += 1
            continue
        j = i
        kind = line[0]
        while j < len(lines) and lines[j].startswith(kind if kind == "|" else "!["):
            j += 1
        prev = next((x for x in reversed(out) if x.strip()), "")
        if prev == OPEN:
            out.extend(lines[i:j])
        else:
            if out and out[-1].strip():
                out.append("")
            out += [OPEN, ""] + lines[i:j] + ["", CLOSE]
            if j < len(lines) and lines[j].strip():
                out.append("")
            wrapped += 1
        i = j
    open(README, "w").write("\n".join(out))
    print(f"wrapped {wrapped} blocks")


if __name__ == "__main__":
    main()
