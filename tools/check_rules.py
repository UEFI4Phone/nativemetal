#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Checks the rules of CONTRIBUTING.md that a script can check.

    python3 tools/check_rules.py            fails when a file has more special cases than tools/rules.json allows
    python3 tools/check_rules.py --update   writes today's numbers

The driver has many old special cases for a GPU model, a program or an exact system build. The numbers may only go down;
a new one needs --update, so that it shows up in the review.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIMITS = ROOT / "tools" / "rules.json"
FOLDERS = ["cpp/air-to-nir", "cpp/compiler-shim", "cpp/pm4-a740", "objc", "rust", "schema"]
SUFFIXES = {".c", ".cpp", ".h", ".hpp", ".inc", ".mm", ".rs"}
# The places that define the models.
HOME = {"schema/rust/src/resource.rs", "schema/include/native_metal/resource_contract.h",
        "cpp/air-to-nir/include/air_to_nir/air_to_nir_cabi.h"}
RULES = {
    "model": ("asks for one GPU model; ask for the generation or the value instead",
              re.compile(r"\bis_a\d{3}\b|is_adreno\d{3}|IS_ADRENO\d{3}|ADRENO_?\d{3}_CHIP_ID|NM_AIR_CHIP_ADRENO_\d{3}"
                         r"|\b0x(?:43|44)0[0-9a-fA-F]{5}(?![0-9a-fA-F])")),
    "program": ("treats a program by its name", re.compile(r"\bgetprogname\s*\(|\bprocessName\b")),
    "system build": ("asks for an exact system build", re.compile(r'"2[0-9][A-Z][0-9]{2,5}[a-z]?"')),
}
UPSTREAM = {"tools/generate_rd_manifest.py"}  # has a default path from upstream, kept as it is
HOME_PATH = re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+/")


def count():
    found = {name: {} for name in RULES}
    for folder in FOLDERS:
        for path in sorted((ROOT / folder).rglob("*")):
            name = path.relative_to(ROOT).as_posix()
            if path.suffix not in SUFFIXES or not path.is_file():
                continue
            if any(part in ("tests", "third_party", "target", "build", "harness-host") for part in path.parts):
                continue
            text = re.sub(r"/\*.*?\*/", "", path.read_text(encoding="utf-8"), flags=re.S)
            for line in text.split("\n"):
                code = line.split("//")[0]
                for rule, (_, pattern) in RULES.items():
                    if pattern.search(code) and not (rule == "model" and name in HOME):
                        found[rule][name] = found[rule].get(name, 0) + 1
    return found


def main():
    found = count()
    total = ", ".join("%s %d" % (rule, sum(files.values())) for rule, files in found.items())
    if "--update" in sys.argv:
        LIMITS.write_text(json.dumps(found, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print("written:", total)
        return
    limits = json.loads(LIMITS.read_text(encoding="utf-8"))
    wrong = []
    for rule, files in found.items():
        for name, n in files.items():
            allowed = limits[rule].get(name, 0)
            if n > allowed:
                wrong.append("%s: %d lines, %d allowed: %s" % (name, n, allowed, RULES[rule][0]))
    for path in list((ROOT / "docs").glob("*")) + list((ROOT / "tools").rglob("*.*")) + list(ROOT.glob("*.md")):
        if path.is_file() and path.suffix in (".md", ".html", ".json", ".py", ".sh", ".mk", ".patch"):
            name = path.relative_to(ROOT).as_posix()
            if name not in UPSTREAM and HOME_PATH.search(path.read_text(encoding="utf-8")):
                wrong.append("%s: contains a personal folder path" % name)
    if wrong:
        raise SystemExit("See CONTRIBUTING.md:\n  " + "\n  ".join(wrong))
    print("rules kept (%s)" % total)


if __name__ == "__main__":
    main()
