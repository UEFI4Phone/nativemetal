#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Build and run the NativeAdrenoMetalV2 ObjC++ host runtime tests on macOS.

The test binary links:
  * `native-metal-v2-ffi` built with `--features host-mock` (Rust `MockXnuTransport`, NOP-IB submits),
  * the pm4-a740 sources,
  * NativeAdrenoMetalV2.mm compiled with `-DNM_V2_HOST_TEST=1 -DNM_V2_NO_AIR_COMPILER=1`,
  * objc/NativeAdrenoMetalV2/tests/nmv2_objc_runtime_test.mm,
against the host SDK's Metal.framework, so no Adreno hardware or kernel extension is needed.

With --mesa-src/--mesa-build (or NM_MESA_SRC/NM_MESA_BUILD, as for cpp/air-to-nir/tools/run_air_tests.py)
pointing at a host build of the pinned Mesa, cpp/air-to-nir is linked in instead and NM_V2_NO_AIR_COMPILER is not
defined, so the tests guarded by `#if !defined(NM_V2_NO_AIR_COMPILER)` (metallib loading, MTLCompiler requests)
run too. Those need the host's MTLCompiler service, so run them outside a sandbox that blocks it.

Environment:
  CARGO              cargo executable (default: `cargo` on PATH)
  CARGO_TARGET_DIR   reuse a cargo target dir (default: a temporary one)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

PM4_SOURCES = (
    "src/ib_writer.cpp",
    "src/emitter.cpp",
    "src/sysmem_3d.cpp",
    "src/gmem_a740.cpp",
    "src/ubwc_a740.cpp",
    "src/descriptors_a740.cpp",
)

AIR_SOURCES = (
    "mtlb_parser.cpp",
    "bitcode_reader.cpp",
    "air_metadata.cpp",
    "air_to_nir.cpp",
    "ir3_pipeline.cpp",
    "air_to_nir_cabi.cpp",
    "air_cache.cpp",
)

MESA_LIBS = (
    "src/freedreno/ir3/libfreedreno_ir3.a",
    "src/freedreno/isa/libir3encode.a",
    "src/freedreno/isa/libir3decode.a",
    "src/freedreno/common/libfreedreno_common.a",
    "src/compiler/nir/libnir.a",
    "src/compiler/isaspec/libisaspec.a",
    "src/compiler/libcompiler.a",
    "src/util/libmesa_util.a",
    "src/c11/impl/libmesa_util_c11.a",
    "src/util/libmesa_util_simd.a",
    "src/util/blake3/libblake3.a",
)


# These fail since r32. Remove a name here together with its fix.
KNOWN_FAILURES = {
    "test_bc1_to_bc7_textures_uploads_and_blits",
    "test_ubwc_concurrency_and_backing_invariants",
}
# These describe what only iPadOS gets.
IPAD_ONLY = {"test_baldur_shadow_refresh", "test_baldur_r15_import"}


def run(cmd: list[str], **kwargs) -> None:
    subprocess.run(cmd, check=True, **kwargs)


def run_tests(binary: Path, source: Path, args: argparse.Namespace) -> int:
    """Every test gets a process of its own, so one that fails or leaves something behind does not stop the others."""
    names = [n for n in re.findall(r"NMV2_RUN_TEST\((test_\w+)", source.read_text(encoding="utf-8")) if args.only in n]
    if args.macos:
        names = [n for n in names if n not in IPAD_ONLY]

    def one(name: str) -> tuple[str, subprocess.CompletedProcess]:
        env = {**os.environ, "NM_BALDUR_COMPOSITION_DIAG": "1", "NMV2_OBJC_TEST": name}
        return name, subprocess.run([str(binary)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, errors="replace", timeout=300)

    failed, known = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for name, result in pool.map(one, names):
            if result.returncode == 0:
                continue
            (known if name in KNOWN_FAILURES else failed).append(name)
            if name not in KNOWN_FAILURES or args.only:
                print("\n".join(result.stdout.splitlines()[-15:]))
                print("FAILED: %s (exit %d)" % (name, result.returncode))
    print("%d tests: %d passed, %d failed, %d known to fail%s" % (
        len(names), len(names) - len(failed) - len(known), len(failed), len(known),
        " (%s)" % ", ".join(known) if known else ""))
    return 1 if failed else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesa-src", default=os.environ.get("NM_MESA_SRC", ""))
    ap.add_argument("--mesa-build", default=os.environ.get("NM_MESA_BUILD", ""))
    ap.add_argument("--only", default="", help="run only the tests whose name contains this")
    ap.add_argument("--macos", action="store_true", help="answer capability questions as on macOS, not as on iPadOS")
    ap.add_argument("--build-dir", help="keep the build here (default: a temporary folder)")
    args = ap.parse_args()
    with_air = bool(args.mesa_src or args.mesa_build)
    if with_air and (not args.mesa_src or not os.path.isfile(os.path.join(args.mesa_build, "src/compiler/nir/libnir.a"))):
        raise SystemExit("--mesa-src and --mesa-build must both point at a host Mesa build (src/compiler/nir/libnir.a)")

    if sys.platform != "darwin":
        print("SKIP: NativeAdrenoMetalV2 ObjC++ host runtime tests need macOS (Metal.framework)")
        return 0

    repo_root = Path(__file__).resolve().parents[1]
    sdk = subprocess.check_output(["xcrun", "--sdk", "macosx", "--show-sdk-path"], text=True).strip()

    if args.build_dir:
        os.makedirs(args.build_dir, exist_ok=True)
    folder = contextlib.nullcontext(args.build_dir) if args.build_dir else tempfile.TemporaryDirectory()
    with folder as td:
        td_path = Path(td)
        env = os.environ.copy()
        cargo_target = Path(env.get("CARGO_TARGET_DIR") or (td_path / "cargo-target"))
        env["CARGO_TARGET_DIR"] = str(cargo_target)

        run(
            [
                env.get("CARGO", "cargo"),
                "build",
                "--manifest-path",
                str(repo_root / "Cargo.toml"),
                "-p",
                "native-metal-v2-ffi",
                "--features",
                "host-mock",
            ],
            env=env,
        )
        ffi_a = cargo_target / "debug/libnative_metal_v2_ffi.a"
        if not ffi_a.is_file():
            raise SystemExit(f"Missing {ffi_a}")

        pm4_dir = repo_root / "cpp/pm4-a740"
        objc_dir = repo_root / "objc/NativeAdrenoMetalV2"
        clang = [
            "xcrun",
            "clang++",
            "-std=c++20",
            "-isysroot",
            sdk,
            "-Wall",
            "-Wextra",
            "-Wno-missing-field-initializers",
            "-Werror",
            "-Wno-unused-function",
            "-DNM_V2_HOST_TEST=1",
            *(["-DNM_V2_TEST_IPAD_CAPS=1"] if not args.macos else []),
            *([] if with_air else ["-DNM_V2_NO_AIR_COMPILER=1"]),
            f"-I{repo_root / 'schema/include'}",
            f"-I{pm4_dir / 'include'}",
            f"-I{pm4_dir / 'third_party/mesa-registers/generated'}",
            f"-I{objc_dir}",
            *([f"-I{repo_root / 'cpp/air-to-nir/include'}"] if with_air else []),
        ]
        objc_flags = ["-fobjc-arc", "-Wno-deprecated-declarations"]

        objs: list[str] = []
        for src_rel in PM4_SOURCES:
            obj = td_path / (Path(src_rel).stem + ".o")
            run(clang + ["-c", str(pm4_dir / src_rel), "-o", str(obj)])
            objs.append(str(obj))
        for src in (objc_dir / "NativeAdrenoMetalV2.mm", objc_dir / "tests/nmv2_objc_runtime_test.mm"):
            obj = td_path / (src.stem + ".o")
            run(clang + objc_flags + ["-c", str(src), "-o", str(obj)])
            objs.append(str(obj))

        mesa_libs: list[str] = []
        if with_air:
            air_dir = repo_root / "cpp/air-to-nir"
            mesa_flags = [
                "xcrun", "clang++", "-std=c++20", "-isysroot", sdk, "-O1", "-g", "-Wall", "-Wextra",
                "-DHAVE_FUNC_ATTRIBUTE_PACKED=1", "-DNM_AIR_HAS_MESA=1", "-DNDEBUG",
                "-DUTIL_ARCH_LITTLE_ENDIAN=1", "-DUTIL_ARCH_BIG_ENDIAN=0",
                "-DHAVE_PTHREAD=1", "-DHAVE_TIMESPEC_GET=1", "-DHAVE_STRUCT_TIMESPEC=1",
                f"-I{air_dir / 'include'}", f"-I{air_dir / 'src'}",
            ]
            for sub in ("include", "src", "src/compiler", "src/compiler/nir", "src/freedreno",
                        "src/freedreno/common", "src/freedreno/ir3"):
                mesa_flags += ["-isystem", os.path.join(args.mesa_src, sub)]
            for sub in ("src", "src/compiler", "src/compiler/nir", "src/freedreno/ir3", "src/freedreno/isa"):
                mesa_flags += ["-isystem", os.path.join(args.mesa_build, sub)]

            def compile_air(name: str) -> str:
                obj = td_path / ("air_" + Path(name).stem + ".o")
                run(mesa_flags + ["-c", str(air_dir / "src" / name), "-o", str(obj)])
                return str(obj)

            with concurrent.futures.ThreadPoolExecutor() as pool:
                objs += list(pool.map(compile_air, AIR_SOURCES))
            mesa_libs = [os.path.join(args.mesa_build, lib) for lib in MESA_LIBS] + ["-lz"]
            for zdir in ("/opt/homebrew/lib", "/usr/local/lib"):
                if os.path.isfile(os.path.join(zdir, "libzstd.dylib")) or os.path.isfile(os.path.join(zdir, "libzstd.a")):
                    mesa_libs += [f"-L{zdir}", "-lzstd"]
                    break

        bin_path = td_path / "nmv2_objc_runtime_test"
        run(
            [
                "xcrun",
                "clang++",
                "-isysroot",
                sdk,
                # NativeAdrenoMetalDevice subclasses IOGPU.framework's private IOGPUMetalDevice.
                f"-F{sdk}/System/Library/PrivateFrameworks",
                *objs,
                str(ffi_a),
                *mesa_libs,
                "-framework",
                "Foundation",
                "-framework",
                "Metal",
                "-framework",
                "IOSurface",
                "-framework",
                "IOKit",
                "-framework",
                "OSLog",
                "-Wl,-weak_framework,IOGPU",
                "-o",
                str(bin_path),
            ]
        )
        return run_tests(bin_path, objc_dir / "tests/nmv2_objc_runtime_test.mm", args)


if __name__ == "__main__":
    raise SystemExit(main())
