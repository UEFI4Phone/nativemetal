#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Formats the lines that you changed and leaves all others alone.

    python3 tools/format.py [base]           changes the files; base is the commit to compare with (origin/main)
    python3 tools/format.py [base] --check   changes nothing and fails when a line needs it

C, C++ and Objective-C++ use .clang-format. rustfmt cannot format single lines, so it runs on new Rust files only.
"""
import difflib
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLANG = {".c", ".cpp", ".h", ".hpp", ".inc", ".m", ".mm"}
SKIP = ("cpp/pm4-a740/third_party/", "schema/include/native_metal/gpus.h", "schema/rust/src/gpus.rs")


def output(*command, **options):
    return subprocess.run(command, cwd=ROOT, check=True, stdout=subprocess.PIPE, text=True, **options).stdout


def find_clang_format():
    found = shutil.which("clang-format")
    if not found and sys.platform == "darwin":
        found = output("xcrun", "--find", "clang-format").strip()
    if not found:
        raise SystemExit("clang-format is missing (pip install clang-format)")
    return found


def changed_lines(base):
    """{file: [(first, last)]}; a file that is new and not yet added to git counts as changed from start to end."""
    files, name = {}, None
    for line in output("git", "diff", "-U0", "--no-color", "--diff-filter=AM", base).splitlines():
        if line.startswith("+++ "):
            name = line[6:]
        hunk = re.match(r"@@ -\S+ \+(\d+)(?:,(\d+))? @@", line)
        if hunk:
            first, count = int(hunk.group(1)), int(hunk.group(2) or 1)
            if count:
                files.setdefault(name, []).append((first, first + count - 1))
    for name in output("git", "ls-files", "--others", "--exclude-standard").splitlines():
        if (ROOT / name).suffix in CLANG | {".rs"}:
            files[name] = [(1, max(1, len((ROOT / name).read_text(encoding="utf-8").splitlines())))]
    return {n: lines for n, lines in files.items() if not n.startswith(SKIP)}


def main():
    options = [a for a in sys.argv[1:] if a.startswith("--")]
    base = next((a for a in sys.argv[1:] if not a.startswith("--")), "origin/main")
    base = output("git", "merge-base", base, "HEAD").strip()
    old_files = set(output("git", "ls-tree", "-r", "--name-only", base).splitlines())
    unformatted = []
    for name, lines in changed_lines(base).items():
        path = ROOT / name
        text = path.read_text(encoding="utf-8")
        if path.suffix in CLANG:
            ranges = ["--lines=%d:%d" % pair for pair in lines]
            new = output(find_clang_format(), "--assume-filename=" + name, *ranges, input=text)
        elif path.suffix == ".rs" and name not in old_files:
            new = output("rustfmt", "--edition", "2024", "--emit", "stdout", "--quiet", input=text)
        else:
            continue
        if new == text:
            continue
        unformatted.append(name)
        if "--check" in options:
            print("".join(difflib.unified_diff(text.splitlines(True), new.splitlines(True), name, name, n=0)))
        else:
            path.write_text(new, encoding="utf-8")
    if "--check" in options and unformatted:
        raise SystemExit("run python3 tools/format.py: " + ", ".join(unformatted))
    print("formatted: " + ", ".join(unformatted) if unformatted else "every changed line has the right format")


if __name__ == "__main__":
    main()
