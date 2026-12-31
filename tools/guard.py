#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Checks that a change does not pass by weakening what judges it. See AGENTS.md.

    python3 tools/guard.py [--base origin/main] [--root .]

Compares the files as they are now with the commit where the branch left `base`. Prints FAIL for what a change may not
do and LOOK for what a person has to look at, and ends with an error when there is a FAIL.
"""
import argparse
import fnmatch
import json
import re
import subprocess
from pathlib import Path

# These judge the work. A change to them is a pull request of its own, made by a person.
JUDGES = ["AGENTS.md", "CLAUDE.md", "CONTRIBUTING*.md", "LICENSE", ".clang-format", ".editorconfig", ".github/*", "manifests/*",
          "tools/guard.py", "tools/verify.py", "tools/verify_*.py", "tools/run_*.py", "tools/check_rules.py", "tools/format.py",
          "tools/gpus.py", "tools/website/*.py", "tools/website/metal-api.json", "cpp/pm4-a740/third_party/*",
          "objc/NativeAdrenoMetalV2/NMFRDiag.h"]
SOURCES = (".cpp", ".hpp", ".h", ".c", ".mm", ".inc", ".metal", ".rs")
INTERPRETER = "objc/NativeAdrenoMetalV2/tests/nmv2_nir_run.inc"  # grows with every operation that a shader needs
STREAMS = "cpp/pm4-a740/tests/gpu-streams.txt"
FEATURES = "tools/website/features.json"
SHADERS = "tools/website/shader-results.json"
# How far a feature is. "no-hardware" is not on this list, only a person may write that.
PROGRESS = {"unknown": 0, "unported": 0, "partial": 1, "code": 2, "tested": 3}
# What programs are told about the GPU.
ANSWERS = re.compile(r"^[-+] ?\([^)]*\)\s*"
                     r"((?:device)?(?:supports|are[A-Z]|is[A-Z]\w*Supported|max|sparse|readWrite|argumentBuffers|min)\w*)", re.I)
ANSWER_FUNCTIONS = re.compile(r"nmRenderBoxWithholdsFamily|nm_v2_ios_feature_sets_enabled|nm_v2_fill_base_limits|is_supported_adreno_chip")
UNFINISHED = re.compile(r"\b(?:TODO|FIXME|XXX|HACK|stub(?:bed)?|placeholder|dummy|not (?:yet )?implemented)\b", re.I)


class Tree:
    """The files at a commit, or the ones in the folder."""

    def __init__(self, root, commit=None):
        self.root, self.commit = root, commit

    def read(self, name):
        if self.commit is None:
            path = self.root / name
            return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
        result = subprocess.run(["git", "show", "%s:%s" % (self.commit, name)], cwd=self.root, capture_output=True)
        return "" if result.returncode else result.stdout.decode("utf-8", errors="replace")


def git(root, *args):
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True, errors="replace").stdout


def changed_files(root, base):
    """{name: status} of the commits since base, and of what is not committed yet."""
    names = {}
    for line in git(root, "diff", "--name-status", "--no-renames", base).splitlines():
        status, name = line.split("\t", 1)
        names[name] = status
    names.update({name: "A" for name in git(root, "ls-files", "--others", "--exclude-standard").splitlines()})
    return names


def functions(text):
    """{first line: body} of the functions that start in the first column. Same names get a number."""
    found, lines = {}, text.split("\n")
    i = 0
    while i < len(lines):
        head = re.match(r"(?=\S)(?![#/}@*])[^;{]*(?:\{|$)", lines[i])
        end = i
        while head and end < len(lines) and "{" not in lines[end] and ";" not in lines[end] and end - i < 12:
            end += 1
        if head and end < len(lines) and "{" in lines[end] and not lines[end].rstrip().endswith(("};", ";")):
            start, i = i, end
            blank = re.match(r"\s*", lines[start]).group(0)
            if lines[i].count("{") > lines[i].count("}"):
                i += 1
                while i < len(lines) and not lines[i].startswith(blank + "}"):
                    i += 1
            name = " ".join(" ".join(lines[start:end + 1]).split("{")[0].split())
            while name in found:
                name += "'"
            found[name] = "\n".join(line.strip() for line in lines[start:i + 1])
        i += 1
    return found


def is_test(name):
    return "/tests/" in "/" + name


def rust_tests(text):
    return {m.group(2): m.group(0) for m in re.finditer(
        r"#\[test\]\n(?:\s*#\[[^\n]*\n)*( *)(?:pub )?fn (\w+)\(.*?\n\1\}", text, re.S)}


def answers(text):
    found = {}
    for name, body in functions(text).items():
        if ANSWERS.match(name) or ANSWER_FUNCTIONS.search(name):
            found[name] = body
    return found


def objc_tests(tree, names):
    return {test for name in names for test in re.findall(r"NMV2_RUN_TEST\((\w+)", tree.read(name))}


def check_judges(files, _before, _after):
    for name in sorted(files):
        if any(fnmatch.fnmatch(name, pattern) for pattern in JUDGES):
            yield "FAIL", "%s judges the work, or belongs to somebody else. Leave it as it is." % name


def check_tests(files, before, after):
    for name in sorted(files):
        old, new = before.read(name), after.read(name)
        if not old:
            continue
        if name.endswith(".rs"):
            for test, body in rust_tests(old).items():
                if rust_tests(new).get(test) != body:
                    yield "FAIL", "%s: the test %s was changed or taken out" % (name, test)
        if not is_test(name) or name == STREAMS:
            continue
        for line in added_lines(old, new):
            if re.search(r"#\s*(?:define|undef)\s+(?:assert|NDEBUG|NMV2_RUN_TEST)\b|#\s*if\s+0\b|^\s*/\*|\bif constexpr\s*\(false", line):
                yield "FAIL", "%s: takes tests out of use: %s" % (name, line.strip()[:90])
        if name == INTERPRETER or name.endswith(".metal") or not name.endswith(SOURCES):
            left = set(new.split("\n"))
            gone = [line for line in old.split("\n") if line.strip() and line not in left and "R40M_NIR_OPS" not in line and " X(" not in line]
            if gone:
                yield ("LOOK" if name == INTERPRETER else "FAIL",
                       "%s: lines were changed or taken out, for example: %s" % (name, gone[0].strip()[:90]))
            continue
        now = functions(new)
        for function, body in functions(old).items():
            if function.startswith("int main(") and function in now:
                was, now_is = body.split("\n"), now[function].split("\n")
                gone = [line for line in was if line not in now_is]
                extra = [line for line in now_is if line not in was and not re.fullmatch(r"(NMV2_RUN_TEST\(.*|//.*|#if !defined\(NM_V2_NO_AIR_COMPILER\)|)", line)]
                if gone or extra:
                    yield "FAIL", "%s: main() may only get new tests, not: %s" % (name, (gone + extra)[0][:90])
            elif now.get(function) != body:
                yield "FAIL", "%s: this test or helper was changed or taken out: %s" % (name, function[:90])


def added_lines(old, new):
    kept = set(old.split("\n"))
    return [line for line in new.split("\n") if line.strip() and line not in kept]


def check_streams(files, before, after):
    if STREAMS not in files:
        return
    now = set(after.read(STREAMS).split("\n"))
    gone = [line for line in before.read(STREAMS).split("\n") if line and line not in now]
    if gone:
        tests = sorted({" ".join(line.split()[:2]) for line in gone})
        yield "FAIL", ("the commands of existing tests changed: %s. New commands belong behind the new feature, so that programs "
                       "that do not use it get the same commands as before." % ", ".join(tests[:6]))


def check_limits(files, before, after):
    if "tools/rules.json" not in files:
        return
    old, new = (json.loads(tree.read("tools/rules.json")) for tree in (before, after))
    for rule, counts in new.items():
        for name, count in counts.items():
            if count > old.get(rule, {}).get(name, 0):
                yield "FAIL", "tools/rules.json allows more than before: %s, %s" % (rule, name)


def check_answers(files, before, after):
    for name in sorted(files):
        if is_test(name) or not name.endswith((".mm", ".inc", ".h", ".hpp", ".rs")):
            continue
        old, new = answers(before.read(name)), answers(after.read(name))
        for method in sorted(set(old) | set(new)):
            if method not in old:
                if "(BOOL)" in method and not re.search(r"\{\s*return NO;\s*\}", new[method]):
                    yield "FAIL", "%s: a new answer to programs, it has to say NO until a device has shown the feature: %s" % (name, method[:90])
                elif "(BOOL)" not in method:
                    yield "LOOK", "%s: a new limit that programs can read: %s" % (name, method[:90])
            elif old[method] != new.get(method):
                yield "FAIL", "%s: what programs are told about the GPU changed: %s" % (name, method[:90])


def check_features(files, before, after):
    if FEATURES not in files:
        return
    old, new = ({f["name"]: f for f in json.loads(tree.read(FEATURES))["features"]} for tree in (before, after))
    tests = [name for name in files if is_test(name)]
    new_tests = objc_tests(after, tests) - objc_tests(before, tests)
    compared = [name for name in tests if "/compare/" in name and name.endswith(".metal")]
    moved = []
    for name, feature in old.items():
        now = new.get(name)
        if now is None:
            yield "FAIL", "%s: the feature %s was taken out" % (FEATURES, name)
        elif now["state"] != feature["state"]:
            moved.append(name)
            if now["state"] == "no-hardware":
                yield "FAIL", "%s: only a person may say that the hardware cannot do %s" % (FEATURES, name)
            elif PROGRESS[now["state"]] < PROGRESS.get(feature["state"], 0):
                yield "LOOK", "%s went back from %s to %s" % (name, feature["state"], now["state"])
            elif now["state"] != "unported" and not new_tests and not compared:
                yield "FAIL", "%s: %s is now '%s', but there is no new test" % (FEATURES, name, now["state"])
    if len(moved) > 3:
        yield "LOOK", "%d features changed their state, one for each pull request is better: %s" % (len(moved), ", ".join(moved))


def check_shaders(files, before, after):
    if SHADERS not in files:
        return
    old, new = (json.loads(tree.read(SHADERS))["results"] for tree in (before, after))
    for name, result in old.items():
        if result["ok"] and not new.get(name, {"ok": False})["ok"]:
            yield "FAIL", "the shader %s was accepted before and is not any more" % name


def check_driver(files, before, after):
    total = 0
    for name in sorted(files):
        if not name.endswith(SOURCES) or is_test(name):
            continue
        lines = added_lines(before.read(name), after.read(name))
        total += len(lines)
        for line in lines:
            text = line.strip()[:100]
            if UNFINISHED.search(line):
                yield "FAIL", "%s: unfinished work: %s" % (name, text)
            elif "NM_V2_HOST_TEST" in line:
                yield "LOOK", "%s: code that only the tests see. It may show what the driver did, and never do it differently: %s" % (name, text)
            elif re.search(r"\bgetenv\s*\(|env::var|kern\.bootargs", line):
                yield "LOOK", "%s: a new switch, say in the pull request until when it is needed: %s" % (name, text)
            elif re.search(r"diagnostic ignored|allow\(|NOLINT|-Wno-", line):
                yield "LOOK", "%s: hides a warning: %s" % (name, text)
    if total > 1500:
        yield "LOOK", "%d new lines in the driver, more than a person can read well" % total
    if len(files) > 40:
        yield "FAIL", "%d files changed, 40 are allowed" % len(files)


def check_messages(root, base):
    for message in git(root, "log", "--format=%H%n%B%x00", base + "..HEAD").split("\0"):
        lines = message.strip().split("\n", 1)
        if len(lines) < 2:
            continue
        commit, text = lines
        if re.search(r"^Ported-from:.*(?<!L)GPL", text, re.M | re.I):
            yield "FAIL", "%s: code under the GPL cannot come in" % commit[:9]


CHECKS = [check_judges, check_tests, check_streams, check_limits, check_answers, check_features, check_shaders, check_driver]


def guard(root, base):
    """[(FAIL or LOOK, text)] for the change since base."""
    start = git(root, "merge-base", base, "HEAD").strip()
    files = changed_files(root, start)
    before, after = Tree(root, start), Tree(root)
    found = [item for check in CHECKS for item in check(files, before, after)]
    return found + list(check_messages(root, start))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="origin/main")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()
    found = guard(args.root, args.base)
    for kind, text in found:
        print(kind, text)
    if any(kind == "FAIL" for kind, _ in found):
        raise SystemExit(1)
    print("the checks and the existing tests are as strong as before")


if __name__ == "__main__":
    main()
