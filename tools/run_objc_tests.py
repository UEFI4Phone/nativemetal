#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Build and run the NativeAdrenoMetalV2 ObjC++ host runtime tests on macOS.

The test binary links:
  * `native-metal-v2-ffi` built with `--features host-mock` (Rust `MockXnuTransport`, NOP-IB submits),
  * the pm4-a740 sources,
  * NativeAdrenoMetalV2.mm compiled with `-DNM_V2_HOST_TEST=1 -DNM_V2_NO_AIR_COMPILER=1`,
  * objc/NativeAdrenoMetalV2/tests/nmv2_objc_runtime_test.mm,
against the host SDK's Metal.framework, so no Adreno hardware or kernel extension is needed.

With a host build of the pinned Mesa, cpp/air-to-nir is linked in instead and NM_V2_NO_AIR_COMPILER is not defined.
tools/build_mesa.py makes one in build/mesa, which is used when it is there; --mesa-src/--mesa-build or
NM_MESA_SRC/NM_MESA_BUILD name another one. Then the tests guarded by `#if !defined(NM_V2_NO_AIR_COMPILER)` (metallib
loading, MTLCompiler requests) run too. Those need the host's MTLCompiler service, so run them outside a sandbox that
blocks it.

A run with --build-dir compiles only what changed since the last run with the same folder.

Environment:
  CARGO              cargo executable (default: `cargo` on PATH)
  CARGO_TARGET_DIR   reuse a cargo target dir (default: a temporary one)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import json
import os
import re
import shlex
import shutil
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


# Tests that may fail for now, each with the reason. Remove a name here together with its fix.
KNOWN_FAILURES: set[str] = set()
# These describe what only iPadOS gets.
IPAD_ONLY = {"test_baldur_shadow_refresh", "test_baldur_r15_import"}
# These need the Metal compiler of macOS 27, like the devices. GitHub has only macOS 26 so far.
NEEDS_MACOS_27 = {
    "test_baldur_r40m_tessellation",  # the Mac's GPU runs NMTessellateMetallib.h, which was made for system 27
    "test_example_shaders",           # some examples use Metal 4.1
    "test_baldur_r40m_stdlib_values",  # older compilers bring their own frexp and do not ask the driver
}


ROOT = Path(__file__).resolve().parents[1]
MESA = ROOT / "build/mesa"
SHADER_RESULTS = ROOT / "tools/website/shader-results.json"


def run(cmd: list[str], **kwargs) -> None:
    """Runs a build step. Its output is shown only when it fails."""
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", **kwargs)
    if result.returncode:
        print(result.stdout, flush=True)
        raise SystemExit("DID NOT BUILD: %s" % " ".join(Path(part).name for part in cmd if part.endswith((".mm", ".cpp", ".toml"))))


def compile_object(cmd: list[str], source: Path, obj: Path) -> str:
    """Compiles, unless the object is newer than every file that went into it and the command is the same."""
    cmd = [*cmd, "-c", str(source), "-o", str(obj)]
    made_from, made_by = obj.with_suffix(".d"), obj.with_suffix(".cmd")
    if obj.is_file() and made_from.is_file() and made_by.is_file() and made_by.read_text() == "\n".join(cmd):
        files = made_from.read_text().split(":", 1)[1].replace("\\\n", " ")
        paths = [Path(f.replace("\\ ", " ")) for f in re.findall(r"(?:\\.|\S)+", files)]
        if all(p.is_file() and p.stat().st_mtime_ns < obj.stat().st_mtime_ns for p in paths):
            return str(obj)
    made_by.unlink(missing_ok=True)
    run([*cmd, "-MMD", "-MF", str(made_from)])
    made_by.write_text("\n".join(cmd))
    return str(obj)


def patched_mesa_file(name: str, mesa_build: Path, folder: Path, sdk: str) -> str:
    """Compiles a file of Mesa's ir3 with our patch, the way Mesa's build does. Linked first, it takes the place of the
    one in libfreedreno_ir3.a."""
    patch = ROOT / "cpp/air-to-nir/mesa" / (name + ".patch")
    entries = json.loads((mesa_build / "compile_commands.json").read_text(encoding="utf-8"))
    entry = next(e for e in entries if e["file"].endswith(f"/ir3/{name}.c") and "libfreedreno_ir3.a.p" in e["command"])
    original = (Path(entry["directory"]) / entry["file"]).resolve()
    source, obj = folder / (name + ".c"), folder / (name + ".o")
    newest = max(patch.stat().st_mtime_ns, original.stat().st_mtime_ns)
    if obj.is_file() and obj.stat().st_mtime_ns > newest:
        return str(obj)
    shutil.copyfile(original, source)
    run(["patch", "--silent", str(source), str(patch)])
    command = shlex.split(entry["command"])
    flags = command[1:command.index("-MD")]
    run([command[0], "-I" + str(original.parent), *flags, "-c", str(source), "-o", str(obj)], cwd=mesa_build,
        env={**os.environ, "SDKROOT": sdk})
    return str(obj)


def check_example_shaders(output: str, update: bool) -> str:
    """Compares what the compiler said about tools/website/shaders with the kept results. Returns what is wrong."""
    lines = [line.split("\t") for line in output.splitlines() if line.startswith("SHADER\t")]
    results = {name: {"ok": False, "error": error[:100]} if error else {"ok": True} for _, name, error in sorted(lines)}
    kept = json.loads(SHADER_RESULTS.read_text(encoding="utf-8"))
    if update:
        kept["results"] = results
        SHADER_RESULTS.write_text(json.dumps(kept, indent=1) + "\n", encoding="utf-8")
        print("written:", SHADER_RESULTS.relative_to(ROOT))
        return ""
    names = sorted(set(results) | set(kept["results"]))
    different = [name for name in names if results.get(name) != kept["results"].get(name)]
    if not different:
        return ""
    return "shader results changed: %s\nIf that is what you want, run this with --update-shaders" % ", ".join(
        "%s (now %s)" % (name, results.get(name)) for name in different)


# Programs beside the large test. The first list is linked with the driver; behind a name are the switches of each run.
# The second list asks the Mac's own GPU, so that we know what the right answer is.
METAL4 = ["", "NM_METAL4"]
NPU = "NM_METAL4 NM_METAL4_NPU NM_METAL4_NPU_FORCE"
PROGRAMS = {
    "function_link_test": [""],
    "function_link_compat_test": [""],
    "feature_switches_test": ["", "NM_METAL4 NM_MESH_SHADERS"],
    "metal4_npu_route_test": [*METAL4, NPU, NPU + " INJECT", NPU + " INJECT FAIL_TRANSPORT"],
    **{"metal4_%s_test" % name: METAL4 for name in (
        "archive", "compiler", "copy", "feedback", "indirect_dispatch", "indirect_draw", "ml", "refusal", "residency",
        "scene", "tensor")},
    # These have nothing to say while the switch is off.
    **{"metal4_%s" % name: ["NM_METAL4"] for name in (
        "barrier_test", "draw_cost", "drawable_test", "failed_frame_test", "frame_test", "full_frame_test",
        "index_middle_test", "index_tail_test", "present_test", "refused_pass_test", "render_targets_test",
        "resource_ids_test", "steps_test", "stride_stencil_test")},
}
REFERENCES = ["function_link_reference", "indirect_commands_reference", "memoryless_reference", "mesh_reference",
              "packed_vertex_reference", "raster_order_reference", "sample_positions_reference", "tile_chain_reference", "tile_formats_reference", "tile_samples_reference",
              *("metal4_%s_reference" % name for name in (
                  "binding", "compiler", "copy", "feedback_errors", "grid", "indirect", "join", "mixed", "render",
                  "tables", "targets", "tensor")), "npu_matmul_reference", "npu_ops_reference", "npu_rpc_reference"]
# The queue by itself: it is a layer over any MTLCommandQueue and needs neither the driver nor an Apple GPU.
ON_ANY_MAC = ["metal4_queue_test"]
# Written for both: built without the driver, they show that Apple's Metal 4 does what we ask of ours.
ALSO_ON_APPLE = ["metal4_feedback_test", "metal4_frame_test", "metal4_full_frame_test", "metal4_indirect_dispatch_test",
                 "metal4_indirect_draw_test", "metal4_render_targets_test", "metal4_scene_test", "metal4_steps_test",
                 "metal4_stride_stencil_test"]


def run_programs(link: list[str], flags: list[str], folder: Path, only: str) -> int:
    """Builds and runs PROGRAMS and, on a Mac with an Apple GPU, the others. Returns how many failed."""
    tests = ROOT / "objc/NativeAdrenoMetalV2/tests"
    frameworks = [part for name in ("Foundation", "Metal", "QuartzCore", "IOSurface") for part in ("-framework", name)]

    def one(job: tuple[str, bool]) -> list[str]:
        name, own = job
        binary, source = folder / (name if own else name + "-apple"), tests / (name + ".mm")
        inputs = [str(tests / "nmv2_tile_chain_test.metal")] if name == "tile_chain_reference" else []
        command = [*flags, "-UNDEBUG", *([] if own or name not in ALSO_ON_APPLE else ["-UNM_V2_HOST_TEST"]), str(source),
                   *(link if own else []), *frameworks, "-o", str(binary)]
        built = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if built.returncode:
            return [built.stdout + "\nDID NOT BUILD: %s" % binary.name]
        wrong = []
        for switches in PROGRAMS[name] if own else [""]:
            env = {**os.environ, **{key: "1" for key in switches.split()}}
            result = subprocess.run([str(binary), *inputs], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, errors="replace", timeout=300)
            if result.returncode:
                wrong.append("\n".join(result.stdout.splitlines()[-15:]) + "\nFAILED: %s %s" % (binary.name, switches))
        if not wrong:
            binary.unlink()  # each has the whole driver in it
        return wrong

    machine = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string", "hw.model"], stdout=subprocess.PIPE, text=True).stdout
    apple = "Apple" in machine and "VirtualMac" not in machine
    jobs = [(name, True) for name in PROGRAMS] + [(name, False) for name in ON_ANY_MAC + (REFERENCES + ALSO_ON_APPLE if apple else [])]
    jobs = [job for job in jobs if only in job[0]]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        failed = [text for texts in pool.map(one, jobs) for text in texts]
    print("\n".join(failed), end="\n" if failed else "")
    print("%d programs: %d failed%s" % (len(jobs), len(failed), "" if apple else ", no Apple GPU to compare with"))
    return len(failed)


def run_tests(binary: Path, source: Path, args: argparse.Namespace, with_air: bool) -> int:
    """Every test gets a process of its own, so one that fails or leaves something behind does not stop the others."""
    names = [n for n in re.findall(r"NMV2_RUN_TEST\((test_\w+)", source.read_text(encoding="utf-8")) if args.only in n]
    if args.macos:
        names = [n for n in names if n not in IPAD_ONLY]

    version = subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip()
    too_new = [n for n in names if n in NEEDS_MACOS_27 and not args.only] if int(version.split(".")[0]) < 27 else []
    names = [n for n in names if n not in too_new]

    def one(name: str) -> tuple[str, subprocess.CompletedProcess]:
        env = {**os.environ, "NM_BALDUR_COMPOSITION_DIAG": "1", "NMV2_OBJC_TEST": name}
        if name == "test_baldur_frdiag":
            env["NM_R16_TEST"] = "1"
        return name, subprocess.run([str(binary)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, errors="replace", timeout=300)

    failed, known, left_out, shaders = [], [], [], ""
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for name, result in pool.map(one, names):
            if name == "test_example_shaders" and "SHADER\t" in result.stdout and result.returncode == 0:
                shaders = check_example_shaders(result.stdout, args.update_shaders)
                if shaders:
                    print(shaders)
                    failed.append(name)
            if result.returncode == 0 and "RAN %s\n" % name in result.stdout:
                continue
            if result.returncode == 0 and not with_air:
                left_out.append(name)
                continue
            (known if name in KNOWN_FAILURES else failed).append(name)
            if name not in KNOWN_FAILURES or args.only:
                print("\n".join(result.stdout.splitlines()[-15:]))
                print("FAILED: %s (%s)" % (name, "exit %d" % result.returncode if result.returncode else "it did not run"))
    print("%d tests: %d passed, %d failed, %d known to fail%s%s" % (
        len(names), len(names) - len(failed) - len(known) - len(left_out), len(failed), len(known),
        " (%s)" % ", ".join(known) if known else "",
        ", %d need the shader compiler and did not run" % len(left_out) if left_out else ""))
    if too_new:
        print("%d more tests need macOS 27 and did not run here: %s" % (len(too_new), ", ".join(too_new)))
    return 1 if failed else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesa-src", default=os.environ.get("NM_MESA_SRC", ""))
    ap.add_argument("--mesa-build", default=os.environ.get("NM_MESA_BUILD", ""))
    ap.add_argument("--only", default="", help="run only the tests whose name contains this")
    ap.add_argument("--macos", action="store_true", help="answer capability questions as on macOS, not as on iPadOS")
    ap.add_argument("--build-dir", help="keep the build here (default: a temporary folder)")
    ap.add_argument("--update-shaders", action="store_true", help="write tools/website/shader-results.json")
    args = ap.parse_args()
    if not args.mesa_src and not args.mesa_build and (MESA / "build/src/compiler/nir/libnir.a").is_file():
        args.mesa_src, args.mesa_build = str(MESA / "src"), str(MESA / "build")
    with_air = bool(args.mesa_src or args.mesa_build)
    if with_air and (not args.mesa_src or not os.path.isfile(os.path.join(args.mesa_build, "src/compiler/nir/libnir.a"))):
        raise SystemExit("--mesa-src and --mesa-build must both point at a host Mesa build (src/compiler/nir/libnir.a)")

    if sys.platform != "darwin":
        print("SKIP: NativeAdrenoMetalV2 ObjC++ host runtime tests need macOS (Metal.framework)")
        return 0

    repo_root = ROOT
    sdk = subprocess.check_output(["xcrun", "--sdk", "macosx", "--show-sdk-path"], text=True).strip()

    if args.build_dir:
        os.makedirs(args.build_dir, exist_ok=True)
    folder = contextlib.nullcontext(args.build_dir) if args.build_dir else tempfile.TemporaryDirectory()
    with folder as td:
        td_path = Path(td).resolve()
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

        # The long files first, so that they do not wait for a place at the end.
        work = [(clang + objc_flags, objc_dir / name, td_path / (Path(name).stem + ".o"))
                for name in ("NativeAdrenoMetalV2.mm", "tests/nmv2_objc_runtime_test.mm")]
        work += [(clang, pm4_dir / name, td_path / (Path(name).stem + ".o")) for name in PM4_SOURCES]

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

            work += [(mesa_flags, air_dir / "src" / name, td_path / ("air_" + Path(name).stem + ".o")) for name in AIR_SOURCES]
            mesa_libs = [patched_mesa_file(name, Path(args.mesa_build), td_path, sdk) for name in ("ir3_shader", "ir3_sched")]
            mesa_libs += [*(os.path.join(args.mesa_build, lib) for lib in MESA_LIBS), "-lz"]
            for zdir in ("/opt/homebrew/lib", "/usr/local/lib"):
                if os.path.isfile(os.path.join(zdir, "libzstd.dylib")) or os.path.isfile(os.path.join(zdir, "libzstd.a")):
                    mesa_libs += [f"-L{zdir}", "-lzstd"]
                    break

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(6, os.cpu_count() or 1)) as pool:
            objs = list(pool.map(lambda job: compile_object(*job), work))

        bin_path = td_path / "nmv2_objc_runtime_test"
        test_object = str(td_path / "nmv2_objc_runtime_test.o")
        frameworks = [part for name in ("Foundation", "Metal", "IOSurface", "IOKit", "OSLog") for part in ("-framework", name)]
        # NativeAdrenoMetalDevice subclasses IOGPU.framework's private IOGPUMetalDevice.
        link = [f"-F{sdk}/System/Library/PrivateFrameworks", *(obj for obj in objs if obj != test_object), str(ffi_a),
                *mesa_libs, *frameworks, "-Wl,-weak_framework,IOGPU"]
        run(["xcrun", "clang++", "-isysroot", sdk, test_object, *link, "-o", str(bin_path)])
        failed = run_tests(bin_path, objc_dir / "tests/nmv2_objc_runtime_test.mm", args, with_air)
        if with_air:
            failed += run_programs(link, clang + objc_flags, td_path, args.only)
        return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
