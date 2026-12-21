#!/usr/bin/env python3
"""Examine all prose in the code tree against ASD-STE100.

The script examines Markdown files, docstrings, source comments, and CLI
strings. The script uses the `asd-ste100-checker` engine with the glossary
in `ste_glossary.yaml`.
"""

from __future__ import annotations

import argparse
import ast
import glob
import io
import os
import re
import sys
import tokenize
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GLOSSARY = ROOT / "ste_glossary.yaml"


@dataclass
class ProseUnit:
    """The `ProseUnit` type holds one prose item from a source file."""

    path: str
    line: int
    kind: str
    text: str
    text_type: str = "description"


_SCI_TOKEN_RE = re.compile(
    r"\b(?:"
    r"[123]D|\d+x\d+|"
    r"f32|f64|fp32|fp64|u8|u16|u32|u64|i8|i16|i32|i64|usize|isize|"
    r"R2C|C2R|P\d+/Q\d+|V4|V8|M4|M8|F4|"
    r"nm|ps|fs|mol|kJ|kcal|ms|us|ns|eV|GiB|MiB|KiB|MB|GB|cm|bar|"
    r"O\(N(?:\^\d+)?\)|O\(dt\^2\)"
    r")\b"
)
_AXIS_TERM_RE = re.compile(r"\b([XYZ])-?(axis|axes|slab|slabs|row|rows|pencil|pencils|plane|planes)\b")
_SINGLE_MATH_VAR_RE = re.compile(r"(?<![A-Za-z0-9_'-])([b-hj-zB-HJ-Z])(?![A-Za-z0-9_'-])")


def clean_markdown_inline(text: str, hyphen_map: list[tuple[re.Pattern[str], str]]) -> str:
    """Replace code spans, formulas, links, and glossary nouns with clean strings."""
    # Replace Markdown links (`[name](url)`) with the link name.
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    # Replace bare URLs with a neutral noun.
    text = re.sub(r"https?://\S+", "link", text)
    # Replace code spans with a simple noun to keep grammar correct.
    text = re.sub(r"`[^`]+`", "value", text)
    # Replace formula spans with a simple noun.
    text = re.sub(r"\$[^$]+\$", "value", text)
    # Remove Markdown `*` and `_` symbols.
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"(?<!\w)\*([^*]+)\*(?!\w)", r"\1", text)
    # Remove GitHub warning headers such as `[!WARNING]`.
    text = re.sub(r"\[!(?:NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]", "", text)
    # Join known glossary nouns into single tokens for the parser.
    for pat, repl in hyphen_map:
        text = pat.sub(repl, text)
    # The regex normalizes axis nouns such as `X-slab` and `Z-axis`.
    text = _AXIS_TERM_RE.sub(r"\2", text)
    # Replace unit tokens, SIMD types, and single-character formula symbols.
    text = _SCI_TOKEN_RE.sub("value", text)
    text = _SINGLE_MATH_VAR_RE.sub("value", text)
    # Replace special line and arrow symbols with ASCII characters.
    text = text.replace("\u2014", " - ").replace("\u2013", " - ").replace("\u2192", " to ")
    text = text.replace("\u2194", " and ")
    return " ".join(text.split())


def is_prose_comment(text: str) -> bool:
    """Give `True` when a comment contains prose and not only formulas."""
    stripped = text.strip()
    if not stripped:
        return False
    # Ignore symbol lines such as `========` or `--------`.
    if re.fullmatch(r"[=\-*#_~/:.+\s0-9]+", stripped):
        return False
    # Calculate the count of prose tokens with two or more characters, without code spans.
    no_code = re.sub(r"`[^`]+`", "", stripped)
    no_math = re.sub(r"\$[^$]+\$", "", no_code)
    words = re.findall(r"\b[A-Za-z]{2,}\b", no_math)
    if len(words) < 3:
        return False
    # Ignore formula lines where operators have a larger count than characters.
    non_space = re.sub(r"\s+", "", no_math)
    alpha = sum(ch.isalpha() for ch in non_space)
    if non_space and (alpha / len(non_space)) < 0.45:
        return False
    return True


def extract_markdown(path: Path, hyphen_map: list[tuple[re.Pattern[str], str]]) -> list[ProseUnit]:
    """Read prose paragraphs, headings, and list items from a Markdown file."""
    rel = str(path.relative_to(ROOT))
    lines = path.read_text(encoding="utf-8").splitlines()
    units: list[ProseUnit] = []
    in_fence = False
    para: list[str] = []
    para_start = 1

    def flush_para() -> None:
        nonlocal para
        if not para:
            return
        joined = clean_markdown_inline(" ".join(para), hyphen_map)
        if is_prose_comment(joined):
            units.append(ProseUnit(rel, para_start, "markdown", joined, "description"))
        para = []

    for lineno, raw in enumerate(lines, 1):
        s = raw.strip()
        if s.startswith("```"):
            flush_para()
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if not s:
            flush_para()
            continue
        # Ignore Markdown tables and symbol lines.
        if s.startswith("|") or re.fullmatch(r"[-*_]{3,}", s):
            flush_para()
            continue
        # Headings are short names. The script examines each heading as one unit.
        if s.startswith("#"):
            flush_para()
            heading = clean_markdown_inline(s.lstrip("#").strip(), hyphen_map)
            if is_prose_comment(heading):
                units.append(ProseUnit(rel, lineno, "heading", heading, "description"))
            continue
        # Quote lines.
        if s.startswith(">"):
            s = s.lstrip(">").strip()
            if not s or re.fullmatch(r"\[![A-Z]+\]", s):
                flush_para()
                continue
        # Parse bullet and index list items.
        m_list = re.match(r"^(?:[-*+]|\d+[.)])\s+(.*)$", s)
        if m_list:
            flush_para()
            item = clean_markdown_inline(m_list.group(1), hyphen_map)
            if is_prose_comment(item):
                units.append(ProseUnit(rel, lineno, "list-item", item, "description"))
            continue
        if not para:
            para_start = lineno
        para.append(s)

    flush_para()
    return units


def strip_c_comment(line: str) -> tuple[str | None, str]:
    """Give `(kind, comment_text)` for a Rust, Rattle, or GLSL line."""
    s = line.strip()
    if s.startswith("//!"):
        return "doc", s[3:].strip()
    if s.startswith("///"):
        return "doc", s[3:].strip()
    if s.startswith("//"):
        return "inline", s[2:].strip()
    # Find a `//` comment at the end of a line, not in a string.
    in_str = False
    esc = False
    i = 0
    while i + 1 < len(line):
        ch = line[i]
        if esc:
            esc = False
            i += 1
            continue
        if ch == "\\" and in_str:
            esc = True
            i += 1
            continue
        if ch == '"':
            in_str = not in_str
            i += 1
            continue
        if not in_str and ch == "/" and line[i + 1] == "/":
            return "inline", line[i + 2 :].strip()
        i += 1
    return None, ""


def extract_c_style(
    path: Path,
    hyphen_map: list[tuple[re.Pattern[str], str]],
    include_inline: bool,
) -> list[ProseUnit]:
    """Read all comments from Rust, Rattle, and GLSL files."""
    rel = str(path.relative_to(ROOT))
    lines = path.read_text(encoding="utf-8").splitlines()
    units: list[ProseUnit] = []

    buf: list[str] = []
    buf_kind: str | None = None
    buf_start = 1

    def flush() -> None:
        nonlocal buf, buf_kind
        if not buf or buf_kind is None:
            buf = []
            buf_kind = None
            return
        if buf_kind == "inline" and not include_inline:
            buf = []
            buf_kind = None
            return
        joined = clean_markdown_inline(" ".join(buf), hyphen_map)
        if is_prose_comment(joined):
            units.append(ProseUnit(rel, buf_start, buf_kind, joined, "description"))
        buf = []
        buf_kind = None

    for lineno, raw in enumerate(lines, 1):
        kind, body = strip_c_comment(raw)
        if kind is None:
            flush()
            continue
        # Make a new paragraph on empty comment lines, bullet items, or symbol lines.
        if not body or re.fullmatch(r"[=\-*#_~]+", body):
            flush()
            continue
        is_bullet = bool(re.match(r"^(?:[-*+]|\d+[.)])\s+", body))
        if kind != buf_kind or is_bullet:
            flush()
            buf_kind = kind
            buf_start = lineno
            if is_bullet:
                body = re.sub(r"^(?:[-*+]|\d+[.)])\s+", "", body)
            buf.append(body)
        else:
            if not buf:
                buf_start = lineno
            buf.append(body)

    flush()
    return units


def extract_antt_comments(
    path: Path,
    hyphen_map: list[tuple[re.Pattern[str], str]],
    include_inline: bool,
) -> list[ProseUnit]:
    """Read line comments from AnTT specification and proof files."""
    if not include_inline:
        return []
    rel = str(path.relative_to(ROOT))
    lines = path.read_text(encoding="utf-8").splitlines()
    units: list[ProseUnit] = []
    buf: list[str] = []
    start = 1

    def flush() -> None:
        nonlocal buf
        if not buf:
            return
        joined = clean_markdown_inline(" ".join(buf), hyphen_map)
        if is_prose_comment(joined):
            units.append(ProseUnit(rel, start, "antt-comment", joined, "description"))
        buf = []

    for lineno, raw in enumerate(lines, 1):
        s = raw.strip()
        if s.startswith("--"):
            body = s[2:].strip()
            if not body:
                flush()
            else:
                if not buf:
                    start = lineno
                buf.append(body)
        else:
            flush()
    flush()
    return units


def extract_python(
    path: Path,
    hyphen_map: list[tuple[re.Pattern[str], str]],
    include_inline: bool,
) -> list[ProseUnit]:
    """Collect docstrings and line comments from a Python file."""
    rel = str(path.relative_to(ROOT))
    src = path.read_text(encoding="utf-8")
    units: list[ProseUnit] = []

    tree = ast.parse(src, filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                doc_node = node.body[0]
                doc_str = doc_node.value.value
                # Divide the docstring at empty lines into paragraphs.
                para: list[str] = []
                p_line = doc_node.lineno
                for offset, raw in enumerate(doc_str.splitlines()):
                    s = raw.strip()
                    if not s:
                        if para:
                            cleaned = clean_markdown_inline(" ".join(para), hyphen_map)
                            if is_prose_comment(cleaned):
                                units.append(ProseUnit(rel, p_line, "py-doc", cleaned, "description"))
                            para = []
                        continue
                    m_bul = re.match(r"^(?:[-*+]|\d+[.)])\s+(.*)$", s)
                    if m_bul:
                        if para:
                            cleaned = clean_markdown_inline(" ".join(para), hyphen_map)
                            if is_prose_comment(cleaned):
                                units.append(ProseUnit(rel, p_line, "py-doc", cleaned, "description"))
                            para = []
                        cleaned = clean_markdown_inline(m_bul.group(1), hyphen_map)
                        if is_prose_comment(cleaned):
                            units.append(ProseUnit(rel, doc_node.lineno + offset, "py-doc", cleaned, "description"))
                        continue
                    if not para:
                        p_line = doc_node.lineno + offset
                    para.append(s)
                if para:
                    cleaned = clean_markdown_inline(" ".join(para), hyphen_map)
                    if is_prose_comment(cleaned):
                        units.append(ProseUnit(rel, p_line, "py-doc", cleaned, "description"))

    if include_inline:
        buf: list[str] = []
        buf_start = 1
        prev_line = -10

        def flush_py() -> None:
            nonlocal buf
            if not buf:
                return
            cleaned = clean_markdown_inline(" ".join(buf), hyphen_map)
            if is_prose_comment(cleaned):
                units.append(ProseUnit(rel, buf_start, "py-comment", cleaned, "description"))
            buf = []

        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.COMMENT:
                text = tok.string.lstrip("#").strip()
                lineno = tok.start[0]
                if tok.string.startswith("#!") or text.startswith(("type:", "noqa", "fmt:")):
                    continue
                if lineno == prev_line + 1 and buf:
                    buf.append(text)
                else:
                    flush_py()
                    buf = [text]
                    buf_start = lineno
                prev_line = lineno
        flush_py()

    return units


def extract_cli_strings(path: Path, hyphen_map: list[tuple[re.Pattern[str], str]]) -> list[ProseUnit]:
    """Read CLI error strings from `params.rt`."""
    rel = str(path.relative_to(ROOT))
    units: list[ProseUnit] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        for m in re.finditer(r'"([^"\\]{12,})"', line):
            s = m.group(1)
            # The parser ignores format strings, CLI flag tables, and paths.
            if "{" in s or "--" in s or "/" in s or "\\" in s:
                continue
            cleaned = clean_markdown_inline(s, hyphen_map)
            if is_prose_comment(cleaned):
                units.append(ProseUnit(rel, lineno, "cli-text", cleaned, "description"))
    return units


def load_glossary_engine(glossary_path: Path):
    """Initialize the `ste100` `DictionaryEngine` with the glossary and noun map."""
    import yaml
    from ste100.core.schema import GlossaryEntry, WordStatus
    from ste100.dictionary.engine import DictionaryEngine, _entry_to_record

    eng = DictionaryEngine()
    eng.load()
    eng.merge_glossary(glossary_path)

    # Add five physics and code nouns that have verb entries in the default dictionary.
    for tn in ("bond", "charge", "lock", "count", "sum"):
        rec = _entry_to_record(
            GlossaryEntry(word=tn, part_of_speech="noun", status=WordStatus.TECHNICAL_NOUN)
        )
        eng.records.append(rec)
        eng._index[tn] = rec
        eng._index[tn + "s"] = rec

    raw = yaml.safe_load(glossary_path.read_text(encoding="utf-8")) or {}
    hyphen_map: list[tuple[re.Pattern[str], str]] = []
    hyphen_nouns = [
        w for w in raw.get("technical_nouns", [])
        if isinstance(w, str) and "-" in w
    ]
    # Add joined strings for glossary nouns with `-` to keep each noun as one token.
    for term in sorted(hyphen_nouns, key=len, reverse=True):
        joined = term.replace("-", "")
        rec = _entry_to_record(
            GlossaryEntry(word=joined, part_of_speech="noun", status=WordStatus.TECHNICAL_NOUN)
        )
        eng.records.append(rec)
        eng._index_record(rec)
        pat = re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE)
        hyphen_map.append((pat, joined))

    return eng, hyphen_map


def collect_units(hyphen_map: list[tuple[re.Pattern[str], str]], include_inline: bool) -> list[ProseUnit]:
    """Collect all prose units across the source tree."""
    units: list[ProseUnit] = []

    for md_path in sorted(ROOT.glob("*.md")) + sorted((ROOT / "docs").glob("*.md") if (ROOT / "docs").exists() else []):
        units.extend(extract_markdown(md_path, hyphen_map))

    c_globs = ["md/src/*.rt", "sim/src/*.rt", "gpu/src/*.rs", "gpu/shaders/*.comp"]
    for pat in c_globs:
        for p in sorted(glob.glob(str(ROOT / pat))):
            units.extend(extract_c_style(Path(p), hyphen_map, include_inline))

    for pat in ["scripts/*.py", "benchmarks/*.py"]:
        for p in sorted(glob.glob(str(ROOT / pat))):
            units.extend(extract_python(Path(p), hyphen_map, include_inline))

    for pat in ["md/specs/*.antt", "md/proofs/*.antt", "scripts/antt_models/*.antt"]:
        for p in sorted(glob.glob(str(ROOT / pat))):
            units.extend(extract_antt_comments(Path(p), hyphen_map, include_inline))

    units.extend(extract_cli_strings(ROOT / "md" / "src" / "params.rt", hyphen_map))
    return units


def main() -> None:
    parser = argparse.ArgumentParser(description="Check repository English prose against ASD-STE100.")
    parser.add_argument("--glossary", type=Path, default=DEFAULT_GLOSSARY, help="Path to ste_glossary.yaml")
    parser.add_argument("--no-inline", action="store_true", help="Check docs and docstrings only")
    parser.add_argument(
        "--fail-on",
        choices=["error", "warning", "none"],
        default="error",
        help="Minimum severity that causes a non-zero exit code",
    )
    parser.add_argument("--summary-only", action="store_true", help="Print counts by file and rule")
    parser.add_argument("--files", nargs="*", help="Limit check to specific relative file paths")
    args = parser.parse_args()

    from ste100.core.analyzer import analyze
    from ste100.core.schema import Severity

    eng, hyphen_map = load_glossary_engine(args.glossary)
    units = collect_units(hyphen_map, include_inline=not args.no_inline)
    if args.files:
        wanted = set(args.files)
        units = [u for u in units if u.path in wanted]

    err_count = 0
    warn_count = 0
    by_rule: dict[str, int] = {}
    by_file: dict[str, int] = {}

    for u in units:
        res = analyze(u.text, text_type=u.text_type, dictionary=eng)
        for f in res.findings:
            sev = f.severity
            if sev == Severity.INFO:
                continue
            if u.kind == "heading" and f.rule_id == "STE-TOPIC-SENTENCE":
                continue
            if sev == Severity.ERROR:
                err_count += 1
            elif sev == Severity.WARNING:
                warn_count += 1
            by_rule[f.rule_id] = by_rule.get(f.rule_id, 0) + 1
            by_file[u.path] = by_file.get(u.path, 0) + 1
            if not args.summary_only:
                sug = ""
                if f.suggestions:
                    opts = ", ".join(s.replacement for s in f.suggestions[:3])
                    sug = f" -> try: {opts}"
                print(f"{u.path}:{u.line}: [{f.rule_id}] ({sev.value}) {f.message}{sug}")

    print(f"\nASD-STE100 summary: {len(units)} prose units checked, {err_count} errors, {warn_count} warnings.")
    if by_rule:
        print("By rule:", ", ".join(f"{k}={v}" for k, v in sorted(by_rule.items(), key=lambda kv: -kv[1])))
    if args.summary_only and by_file:
        print("By file:")
        for fp, cnt in sorted(by_file.items(), key=lambda kv: -kv[1]):
            print(f"  {fp:42s} {cnt}")

    if args.fail_on == "error" and err_count > 0:
        sys.exit(1)
    if args.fail_on == "warning" and (err_count + warn_count) > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
