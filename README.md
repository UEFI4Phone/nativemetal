# NativeMetal for the Adreno 840

[中文](README.zh.md) · [Progress](docs/progress.html) · [Supported GPUs](docs/support.html)

A native Metal driver for the Lenovo Legion Y700 Gen5 (TB323FU, Snapdragon SM8850P, Adreno 840) running iPadOS 27. It
compiles Metal shaders straight to Adreno code and builds the GPU's command streams itself; there is no Vulkan layer.

This is a fork of [UniXNU/NativeMetal](https://github.com/UniXNU/NativeMetal), which targets the Adreno 740 and 750. The
Adreno 8xx code began in [mzakamin-hub/iceland-gpu-userland](https://github.com/mzakamin-hub/iceland-gpu-userland).

## State

`main` is R41.3, the version that runs on the tablet. The home screen, apps, Minecraft and Genshin Impact work there.

[docs/progress.html](docs/progress.html) shows which Metal features and methods the driver has, and
[docs/progress.json](docs/progress.json) has the same numbers as data. The driver reports the GPU families Apple1 to
Apple3. It goes up only when the features of a family really work.

Only the Adreno 840 is tried with this version. The 740 and 750 code from upstream is still here; all other models are
refused. See [docs/support.html](docs/support.html).

Biggest gaps: tile shaders and imageblocks in fragment shaders, raster order groups, mesh shaders, ray tracing, sparse
textures, and all of Metal 4.

## How it works

| Step | Folder |
|---|---|
| Metal objects and encoders | `objc/NativeAdrenoMetalV2` |
| Shader compiler: Apple's AIR to NIR, then Mesa's ir3 | `cpp/air-to-nir` |
| Planning of passes, barriers and resources | `rust/metal-plan` |
| Command streams and descriptors | `cpp/pm4-a740` (the A840 paths are in here too) |
| Submission to the kernel driver | `rust/backend-xnu-adreno` |

## Tests

These run without the GPU, so a pass is not proof for the tablet:

```sh
python3 tools/run_cpp_tests.py
python3 tools/run_objc_tests.py   # macOS only
```

The finished driver also needs Mesa at the commit in `manifests/mesa_pin.json` and the UniXNU kernel driver. Neither is
in this repository. The upstream [documentation](https://unixnu.com/drivers/native-metal) describes the build.

## Updating the progress page

```sh
python3 tools/progress.py
```

The states are in `tools/progress/features.json`, each with its evidence: a piece of code, a test, the driver's own
answer, or a small shader in `tools/progress/shaders`. The script looks the evidence up in the source and stops when it is
gone. `tools/progress/shader-results.json` holds the compiler's results for those shaders, taken by hand on a Mac.

## Changing the code

[CONTRIBUTING.md](CONTRIBUTING.md) has the rules, mostly about supporting several GPUs and system versions at once.

## Licence

BSD-2-Clause-Patent, see [LICENSE](LICENSE). Some files are MIT and say so.
[cpp/pm4-a740/NOTICE.opd2515](cpp/pm4-a740/NOTICE.opd2515) lists the projects that the Adreno 8xx code comes from. It was
written for a sister project, so some paths in it are not in this repository. Commits name the pull request or project that
a change was taken from in a `Ported-from` line.
