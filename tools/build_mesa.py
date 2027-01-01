#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Download the version of Mesa in manifests/mesa_pin.json and build its shader compiler, on a Mac with Xcode.

It needs glslang, and a newer bison than the one of macOS: brew install bison glslang
The result goes to build/mesa, where tools/run_objc_tests.py and tools/verify.py look for it. This takes a few minutes
and about 700 MB.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from run_objc_tests import MESA_LIBS, ROOT

OFF = ("glx", "egl", "gbm", "gles1", "gles2", "llvm", "xmlconfig", "zstd", "expat", "libunwind", "valgrind", "lmsensors")
EMPTY = ("gallium-drivers", "platforms", "video-codecs", "tools", "vulkan-layers")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pin = json.loads((ROOT / "manifests/mesa_pin.json").read_text(encoding="utf-8"))
    ap.add_argument("--repository", default=pin["mesa_repository"] + ".git", help="take Mesa from here")
    args = ap.parse_args()
    folder = ROOT / "build/mesa"
    source, build, tools = folder / "src", folder / "build", folder / "venv/bin"
    brew = [d for d in ("/opt/homebrew/opt/bison/bin", "/usr/local/opt/bison/bin") if os.path.isdir(d)]
    env = {**os.environ, "PATH": os.pathsep.join([str(tools), *brew, os.environ["PATH"]])}

    def run(*command: object, cwd: Path = folder) -> None:
        subprocess.run([str(part) for part in command], cwd=cwd, env=env, check=True)

    bison = subprocess.run(["bison", "--version"], env=env, stdout=subprocess.PIPE, text=True).stdout.split("\n")[0]
    if int(bison.split()[-1].split(".")[0]) < 3 or not shutil.which("glslangValidator", path=env["PATH"]):
        raise SystemExit("glslang is missing, or %s is too old. Please run: brew install bison glslang" % bison)
    source.mkdir(parents=True, exist_ok=True)
    if not (tools / "meson").exists():
        run(sys.executable, "-m", "venv", "venv")
        run(tools / "pip", "install", "--quiet", "meson==1.10.1", "ninja", "mako", "pyyaml", "packaging")
    run("git", "init", "--quiet", cwd=source)
    run("git", "fetch", "--quiet", "--depth", "1", args.repository, pin["mesa_commit"], cwd=source)
    run("git", "checkout", "--quiet", "--force", pin["mesa_commit"], cwd=source)
    run("git", "apply", ROOT / "cpp/air-to-nir/mesa/adreno_840_id.patch", cwd=source)
    if not (build / "build.ninja").exists():
        run("meson", "setup", build, source, "--buildtype=release", "-Db_ndebug=true", "--wrap-mode=nodownload",
            "-Dvulkan-drivers=freedreno", "-Dfreedreno-kmds=kgsl", "-Dopengl=false",
            *("-D%s=disabled" % name for name in OFF), *("-D%s=" % name for name in EMPTY))
    run("ninja", "-C", build, *MESA_LIBS)
    print("Mesa is ready in", build.relative_to(ROOT))


if __name__ == "__main__":
    main()
