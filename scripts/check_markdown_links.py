"""Verify relative Markdown links across root *.md and docs/*.md (stdlib only).

By default, when run inside a Git repository, verifies BOTH that every relative
link exists on disk AND that the target file is tracked in the Git index
(`git ls-files`), catching gitignored/untracked local files before push.
Pass `--disk-only` when running on an exported directory without `.git`.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


def _strip_fenced_code_blocks(text: str) -> str:
    out_lines: list[str] = []
    in_fence = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if not in_fence:
            out_lines.append(line)
    return "\n".join(out_lines)


def _get_git_tracked_files(root: Path) -> set[str]:
    output = subprocess.check_output(
        ["git", "-C", str(root), "ls-files"],
        text=True,
        encoding="utf-8",
    )
    return {line.strip() for line in output.splitlines() if line.strip()}


def check_links(root: Path, disk_only: bool = False) -> int:
    root = root.resolve()
    md_files = sorted(root.glob("*.md"))
    docs_dir = root / "docs"
    if docs_dir.is_dir():
        md_files.extend(sorted(docs_dir.glob("*.md")))

    use_git = (not disk_only) and (root / ".git").exists()
    tracked = _get_git_tracked_files(root) if use_git else None

    checked = 0
    missing: list[tuple[str, str, str]] = []

    for md in md_files:
        text = _strip_fenced_code_blocks(md.read_text(encoding="utf-8"))
        md_rel = md.relative_to(root).as_posix()
        for match in LINK_RE.finditer(text):
            raw_target = match.group(1).strip()
            target = raw_target.split("#", 1)[0].strip()
            if not target or target.startswith(("http://", "https://", "mailto:")):
                continue

            checked += 1
            resolved = (md.parent / target).resolve()
            try:
                rel_posix = resolved.relative_to(root).as_posix()
            except ValueError:
                missing.append((md_rel, raw_target, "OUTSIDE_REPO"))
                continue

            if not resolved.is_file():
                missing.append((md_rel, raw_target, f"NOT_FOUND ({rel_posix})"))
            elif tracked is not None and rel_posix not in tracked:
                missing.append((md_rel, raw_target, f"UNTRACKED_IN_GIT ({rel_posix})"))

    mode = "disk+git" if use_git else "disk-only"
    print(
        f"Checked {checked} relative links across {len(md_files)} Markdown files "
        f"({mode}). Missing: {len(missing)}"
    )
    for md_rel, raw_target, reason in missing:
        print(f" - {md_rel}: ({raw_target}) -> {reason}", file=sys.stderr)
    return 0 if not missing else 1


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Verify relative Markdown links on disk and in git ls-files."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=repo_root,
        help="Repository root directory (default: parent of scripts/).",
    )
    parser.add_argument(
        "--disk-only",
        action="store_true",
        help="Check file existence on disk without requiring git ls-files membership.",
    )
    args = parser.parse_args()
    return check_links(args.root, disk_only=args.disk_only)


if __name__ == "__main__":
    raise SystemExit(main())
