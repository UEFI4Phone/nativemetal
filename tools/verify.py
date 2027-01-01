#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Runs all checks and tests, about half a minute. See AGENTS.md.

    python3 tools/verify.py [--base origin/main]

The result is also written to build/verify/report.md. It says what was tried on this computer, and nothing about the
picture on a device.

    NM_MESA_SRC, NM_MESA_BUILD   a build of the pinned Mesa, when it is not the one that tools/build_mesa.py made in
                                 build/mesa; without one the shader compiler is not tested
    RUSTUP_TOOLCHAIN             1.98.0, when the default Rust is older
"""
import argparse
import concurrent.futures
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "build" / "verify"
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "tools"))

import guard  # noqa: E402

PYTHON = sys.executable
OBJC, CPP, RUST = "driver tests", "command tests", "Rust tests"


def call(command, **env):
    result = subprocess.run(command, cwd=ROOT, env={**os.environ, **env}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, errors="replace")
    return result.returncode, result.stdout


def tests(kind):
    """Runs one kind of tests. The build folder stays, so that the next run compiles only what changed."""
    env = {"CARGO_TARGET_DIR": str(WORK / "cargo")}
    if kind == OBJC:
        return call([PYTHON, "tools/run_objc_tests.py", "--build-dir", str(WORK / "driver")], **env)
    if kind == CPP:
        return call([PYTHON, "tools/run_cpp_tests.py"], **env)
    return call(["cargo", "test", "--quiet", "--workspace"], **env)


def plan_of_checks(base):
    checks = {
        "GPU table": [PYTHON, "tools/gpus.py", "--check"],
        "website": [PYTHON, "tools/website/build.py", "--check"],
        "code rules": [PYTHON, "tools/check_rules.py"],
        "format": [PYTHON, "tools/format.py", base, "--check"],
        "schemas": [PYTHON, "tools/verify_schemas.py"],
        "Mesa registers": [PYTHON, "tools/verify_mesa_pin.py"],
    }
    jobs = {name: (lambda command=command: call(command)) for name, command in checks.items()}
    jobs.update({kind: (lambda kind=kind: tests(kind)) for kind in (OBJC, CPP, RUST)})
    return jobs


class Report:
    def __init__(self):
        self.lines, self.failed = [], False

    def add(self, result, name, text=""):
        self.failed |= result == "FAIL"
        line = "%-5s %s%s" % (result, name, ": " + text if text else "")
        self.lines.append(line)
        print(line, flush=True)


def run_checks(base, report):
    jobs = plan_of_checks(base)
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        for name, job in [(name, pool.submit(job)) for name, job in jobs.items()]:
            code, output = job.result()
            if code:
                log = WORK / (name.replace(" ", "-") + ".log")
                log.write_text(output, encoding="utf-8")
                print("\n".join(output.splitlines()[-25:]))
                report.add("FAIL", name, "all of it is in " + str(log.relative_to(ROOT)))
            else:
                summary = re.findall(r"^\d+ tests: .*", output, re.M)
                report.add("PASS", name, summary[-1] if summary else "")


def check_tools(report):
    version = re.search(r"rustc 1\.(\d+)", call(["rustc", "--version"])[1])
    if not version or int(version.group(1)) < 98:
        raise SystemExit("Rust 1.98 or newer is needed: rustup toolchain install 1.98.0, then export RUSTUP_TOOLCHAIN=1.98.0")
    if sys.platform != "darwin":
        report.add("LOOK", OBJC, "NOT RUN, they need a Mac")
    elif not os.path.isfile(os.path.join(os.environ.get("NM_MESA_BUILD") or ROOT / "build/mesa/build", "src/compiler/nir/libnir.a")):
        report.add("LOOK", "shader compiler", "NOT TESTED, please run python3 tools/build_mesa.py once")
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="origin/main", help="the branch that the change is for")
    args = parser.parse_args()
    began, report = time.time(), Report()
    WORK.mkdir(parents=True, exist_ok=True)
    changes = guard.git(ROOT, "status", "--porcelain").strip()
    with_compiler = check_tools(report)
    start = guard.git(ROOT, "merge-base", args.base, "HEAD").strip()
    if not with_compiler and any(name.startswith("cpp/air-to-nir/") for name in guard.changed_files(ROOT, start)):
        report.add("FAIL", "shader compiler", "it was changed, and cannot be tested here")
    found = guard.guard(ROOT, args.base)
    for kind, text in found:
        report.add(kind, "guard", text)
    if not any(kind == "FAIL" for kind, _ in found):
        report.add("PASS", "guard", "the checks and the existing tests are as strong as before")
    run_checks(args.base, report)
    result = "NOT READY" if report.failed else "READY for a pull request. Not tested on a device"
    head = "%s, commit %s%s, %d s" % (result, guard.git(ROOT, "rev-parse", "--short", "HEAD").strip(), " with changes" if changes else "", time.time() - began)
    (WORK / "report.md").write_text("%s\n\n```\n%s\n```\n" % (head, "\n".join(report.lines)), encoding="utf-8")
    print("\n" + head)
    raise SystemExit(1 if report.failed else 0)


if __name__ == "__main__":
    main()
