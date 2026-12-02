"""Static validator for revised-main.tex (pure Python standard library).

Checks LaTeX environment balance, brace balance, unescaped underscores,
tabular column counts, cross-references, citations, and key benchmark numbers
plus dissected trace IDs.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

STALE_PHRASES = (
    "masih menunggu penyelesaian benchmark",
    "masih dalam proses penyelesaian",
    "belum selesai pada saat laporan ini disusun",
    "Rencana pelaporan hasil benchmark 100 soal",
    "Sedang diverifikasi (FINA-16)",
    "Setelah benchmark selesai, analisis akan diperluas",
    "Kesimpulan mengenai efektivitas relatif belum dapat diambil",
)

REQUIRED_TOKENS = (
    "27,00",
    "40,07",
    "19,00",
    "31,66",
    "98,21",
    "2.881,32",
    "26,26",
    "39,46",
    "19,19",
    "31,98",
    "21,25",
    "36,96",
    "50,00",
    "52,50",
    "12,50",
    "27,08",
    "45,00",
    "307.193,44",
    "54,50",
    "93,00",
    "44,34",
    "34,28",
    "5a80afcf554299485f5986b9",
    "5ac0b1835542992a796ded65",
    "5adc393f5542996e685252e7",
    "5a85e24a5542994775f6067f",
)


def _extract_tabular_spec(line: str) -> str | None:
    marker = r"\begin{tabular}{"
    pos = line.find(marker)
    if pos == -1:
        return None
    i = pos + len(marker)
    depth = 1
    start = i
    while i < len(line) and depth > 0:
        if line[i] == "{":
            depth += 1
        elif line[i] == "}":
            depth -= 1
        i += 1
    return line[start : i - 1] if depth == 0 else None


def validate_tex(tex_path: Path) -> int:
    if not tex_path.is_file():
        print(f"VALIDATION FAILED: file not found: {tex_path}", file=sys.stderr)
        return 1

    raw_bytes = tex_path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    text = raw_bytes.decode("utf-8")
    lines = text.splitlines()
    errors: list[str] = []

    # 1. Stale placeholder phrase check
    lower_text = text.lower()
    for phrase in STALE_PHRASES:
        if phrase.lower() in lower_text:
            errors.append(f"Stale placeholder phrase found: {phrase!r}")

    # 2. Environment balance check (skipping verbatim contents)
    env_stack: list[tuple[str, int]] = []
    env_pairs = 0
    in_verbatim = False
    for lineno, line in enumerate(lines, start=1):
        if in_verbatim:
            if r"\end{verbatim}" in line:
                in_verbatim = False
                if not env_stack or env_stack[-1][0] != "verbatim":
                    errors.append(f"Line {lineno}: unmatched \\end{{verbatim}}")
                else:
                    env_stack.pop()
                    env_pairs += 1
            continue

        code = re.sub(r"(?<!\\)%.*$", "", line)
        for match in re.finditer(r"\\(begin|end)\{([^}]+)\}", code):
            kind, name = match.group(1), match.group(2)
            if kind == "begin":
                env_stack.append((name, lineno))
                if name == "verbatim":
                    in_verbatim = True
                    break
            else:
                if not env_stack or env_stack[-1][0] != name:
                    top = env_stack[-1] if env_stack else None
                    errors.append(f"Line {lineno}: \\end{{{name}}} does not match {top}")
                else:
                    env_stack.pop()
                    env_pairs += 1

    if env_stack:
        errors.append(f"Unclosed environments: {env_stack}")

    # 3. Brace balance & unescaped '_' checks outside verbatim and equation
    in_verbatim = False
    in_equation = False
    brace_depth = 0
    for lineno, line in enumerate(lines, start=1):
        if r"\begin{verbatim}" in line:
            in_verbatim = True
            continue
        if r"\end{verbatim}" in line:
            in_verbatim = False
            continue
        if in_verbatim:
            continue
        if r"\begin{equation}" in line:
            in_equation = True
        if r"\end{equation}" in line:
            in_equation = False

        code = re.sub(r"(?<!\\)%.*$", "", line)
        clean_braces = code.replace(r"\{", "").replace(r"\}", "")
        for ch in clean_braces:
            if ch == "{":
                brace_depth += 1
            elif ch == "}":
                brace_depth -= 1
                if brace_depth < 0:
                    errors.append(f"Line {lineno}: extra closing brace '}}'")
                    brace_depth = 0

        if not in_equation:
            no_math = re.sub(r"\$[^$]*\$", "", code)
            no_special = re.sub(
                r"\\(?:label|ref|cite|url|includegraphics|bibitem)\{[^}]*\}",
                "",
                no_math,
            )
            if re.search(r"(?<!\\)_", no_special):
                errors.append(
                    f"Line {lineno}: possible unescaped '_' in: {line.strip()[:100]}"
                )

    if brace_depth != 0:
        errors.append(f"Unbalanced braces at EOF: depth={brace_depth}")

    # 4. Tabular column count check
    in_tabular = False
    expected_cols = 0
    tabular_start = 0
    for lineno, line in enumerate(lines, start=1):
        spec = _extract_tabular_spec(line)
        if spec is not None:
            spec_clean = re.sub(r"@\{[^}]*\}", "", spec)
            spec_clean = re.sub(r"p\{[^}]*\}", "p", spec_clean)
            expected_cols = sum(1 for ch in spec_clean if ch in "lcrp")
            in_tabular = True
            tabular_start = lineno
            continue
        if in_tabular:
            if r"\end{tabular}" in line:
                in_tabular = False
                continue
            code = re.sub(r"(?<!\\)%.*$", "", line).strip()
            if not code or code in {r"\toprule", r"\midrule", r"\bottomrule"}:
                continue
            if r"\\" in code:
                amp_count = len(re.findall(r"(?<!\\)&", code))
                if amp_count != expected_cols - 1:
                    errors.append(
                        f"Line {lineno} (tabular from {tabular_start}): "
                        f"expected {expected_cols - 1} '&', got {amp_count}: {code[:100]}"
                    )

    # 5. Cross-references and citations
    labels = set(re.findall(r"\\label\{([^}]+)\}", text))
    refs = set(re.findall(r"\\ref\{([^}]+)\}", text))
    missing_refs = refs - labels
    if missing_refs:
        errors.append(f"Missing labels for \\ref: {sorted(missing_refs)}")

    bibitems = set(re.findall(r"\\bibitem\{([^}]+)\}", text))
    cites: set[str] = set()
    for group in re.findall(r"\\cite\{([^}]+)\}", text):
        for key in group.split(","):
            cites.add(key.strip())
    missing_cites = cites - bibitems
    if missing_cites:
        errors.append(f"Missing bibitems for \\cite: {sorted(missing_cites)}")

    # 6. Required benchmark numbers & dissected trace IDs
    for token in REQUIRED_TOKENS:
        if token not in text:
            errors.append(f"Expected benchmark number/ID missing: {token!r}")

    if errors:
        print(f"VALIDATION FAILED ({tex_path.name}):", file=sys.stderr)
        for err in errors:
            print(f" - {err}", file=sys.stderr)
        return 1

    print(
        f"[OK] {tex_path.name} valid! lines={len(lines)}, sha256={sha256}, "
        f"envs={env_pairs}, labels={len(labels)}, bibitems={len(bibitems)}."
    )
    return 0


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Validate LaTeX structure, escaping, references, and key numbers."
    )
    parser.add_argument(
        "--tex",
        type=Path,
        default=repo_root / "revised-main.tex",
        help="Path to the .tex file (default: <repo>/revised-main.tex).",
    )
    args = parser.parse_args()
    return validate_tex(args.tex.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
