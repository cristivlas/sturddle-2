#!/usr/bin/env python3
"""Update copyright year notices in git-tracked files."""

import argparse
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP_PATHS = (Path("test/runs"),)


def git_files(root: Path) -> list[Path]:
    res = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], capture_output=True, check=True)
    paths = []
    for entry in res.stdout.split(b"\0"):
        if not entry:
            continue
        rel = Path(entry.decode("utf-8", errors="surrogateescape"))
        if any(rel == s or s in rel.parents for s in SKIP_PATHS):
            continue
        p = root / rel
        if p.is_file() and not p.is_symlink():
            paths.append(p)
    return paths


def update_file(path: Path, pattern: re.Pattern[str], from_year: str, to_year: str, dry_run: bool) -> list[tuple[int, str, str]]:
    try:
        with path.open("rb") as f:
            if b"\x00" in f.read(8192):
                return []
        with path.open("r", encoding="utf-8", newline="") as f:
            text = f.read()
    except (OSError, UnicodeDecodeError):
        return []

    if from_year not in text:
        return []

    changes = []
    out_lines = []
    for idx, line in enumerate(text.splitlines(keepends=True), start=1):
        new_line, count = pattern.subn(rf"\g<1>{to_year}", line)
        if count:
            changes.append((idx, line.rstrip("\r\n"), new_line.rstrip("\r\n")))
        out_lines.append(new_line)

    if changes and not dry_run:
        with path.open("w", encoding="utf-8", newline="") as f:
            f.write("".join(out_lines))

    return changes


def main():
    parser = argparse.ArgumentParser(description="Update copyright year notices.")
    parser.add_argument("-n", "--dry-run", action="store_true", help="Preview without modifying files")
    parser.add_argument("-v", "--verbose", action="store_true", help="Show changed lines")
    parser.add_argument("--from-year", default="2026", help="Year to replace (default: 2026)")
    parser.add_argument("--to-year", default="2027", help="New year (default: 2027)")
    args = parser.parse_args()

    pattern = re.compile(rf"((?:copyright|\(c\)|\xa9)[^\r\n]*?)\b{re.escape(args.from_year)}\b", re.IGNORECASE)

    files = lines = 0
    for path in git_files(ROOT):
        changes = update_file(path, pattern, args.from_year, args.to_year, args.dry_run)
        if not changes:
            continue
        files += 1
        lines += len(changes)
        print(path.relative_to(ROOT))
        if args.verbose:
            for line_no, old_line, new_line in changes:
                print(f"  {line_no}: - {old_line}")
                print(f"  {line_no}: + {new_line}")

    action = "to update" if args.dry_run else "updated"
    print(f"{lines} lines in {files} files {action}")


if __name__ == "__main__":
    main()
