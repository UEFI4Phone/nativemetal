# NativeMetal

[中文](README.zh.md), [website](https://uefi4phone.github.io/nativemetal/)

A Metal driver for Adreno GPUs. NativeMetal brings native Metal to devices with a Qualcomm Adreno GPU. It compiles shaders straight to the GPU's own instructions, with fewer layers in between.

This is a shared project. The aim is one code base for many Adreno GPUs, and everyone who joins has a different device to try it on.

## Supported GPUs

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/gpus-en-dark.svg">
  <img src="docs/images/gpus-en-light.svg" alt="Adreno 840 is being ported; 750 and 740 are not tested yet; 830, 829 and 810 are ported by other projects; 680 and 650 are very different">
</picture>

| GPU | State |
|---|---|
| Adreno 840 | Port in progress |
| Adreno 750, 740 | Not tested on a device yet. Reports are welcome |
| Adreno 830, 829, 810 | We have seen that other projects ported them. Pull requests are welcome here |
| Adreno 680, 650 | Very different hardware. Pull requests are welcome |

The [website](https://uefi4phone.github.io/nativemetal/) has a page for each GPU: which Metal features it has, what is missing, and how it differs from the 840.

## Progress

Metal on the Adreno 840. Apple2 to Apple7 are Apple's names for the versions of its graphics processors. For details, please see [Apple's Metal feature tables](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/progress-en-dark.svg">
  <img src="docs/images/progress-en-light.svg" alt="The features from Apple2 to Apple7 on the Adreno 840, one square each">
</picture>

The driver reports Apple1 to Apple3 to apps. It reports a higher family only once the features of that family work.

The largest gaps: mesh shaders, ray tracing, sparse textures, and parts of Metal 4. Command buffers that a shader fills, and what most Metal 4 programs need, are there but off by default.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/design-en-dark.svg">
  <img src="docs/images/design-en-light.svg" alt="The app calls the Metal objects; the shader compiler and the planner prepare the commands, which go to the kernel driver">
</picture>

The code that hands the commands to the kernel driver is in `rust/backend-xnu-adreno`. The folder for the commands is called `pm4-a740`, but it holds generation 8 as well.

## Contributing

If you want to bring NativeMetal to your Adreno device, or if you ran into a problem, please see [CONTRIBUTING.md](CONTRIBUTING.md).

These tests need no GPU, so passing them does not prove that a device is fine:

```sh
python3 tools/run_cpp_tests.py
brew install bison glslang && python3 tools/build_mesa.py   # once, macOS only
python3 tools/run_objc_tests.py                             # macOS only
```

You need Rust 1.98 or newer. `tools/build_mesa.py` downloads and builds the shader compiler of Mesa. Without it, the tests that need the shader compiler are left out. The complete driver also needs the UniXNU kernel driver, which is not in this repository. The upstream [documentation](https://unixnu.com/drivers/native-metal) explains how to build it.

## Credits

NativeMetal uses code and methods from these projects. Thanks to their authors.

<!-- credits.json -->
| Project | Authors | What it is used for | Licence |
|---|---|---|---|
| [UniXNU/NativeMetal](https://github.com/UniXNU/NativeMetal) | Jelly10086, zus12873, breezeczz, rponeawa, Allenwdk | Most of the driver. This repository started from its commit 19d7e705. | BSD-2-Clause-Patent |
| [iceland-gpu-userland](https://github.com/mzakamin-hub/iceland-gpu-userland) | mzakamin-hub | The generation 8 (Adreno 840) code: commands, descriptors, cache order. | MIT, BSD-2-Clause-Patent |
| [UniXNU/NativeMetal#141](https://github.com/UniXNU/NativeMetal/pull/141) | zhangxucheng018 | The pull request through which the Adreno 840 code came to us. | BSD-2-Clause-Patent |
| [unixnu-elden](https://github.com/Thxsry/unixnu-elden) | Thxsry | The Adreno 830 code that the iceland project started from. | MIT |
| [Mesa](https://gitlab.freedesktop.org/mesa/mesa) |  | The register database, the ir3 shader compiler, and Turnip as the reference for register values and command order. | MIT |
| [Direct3D 11 reference tessellator](https://gitlab.freedesktop.org/mesa/mesa/-/tree/main/src/poly/cl) | Microsoft | The points of a tessellated patch, after its version in Mesa. | MIT |
| [UniXNU/AdrenoMetal](https://github.com/UniXNU/AdrenoMetal) | rponeawa, bluseliu50, Jelly10086, HuJK, Allenwdk, GIT-LINCC, zus12873 | The limits that a device reports, texture alignment, and the pacing of the window server. | MIT |
| [UniXNU/UniXNU](https://github.com/UniXNU/UniXNU) |  | The kernel driver that the commands go to. It is not in this repository. | BSD-2-Clause-Patent |
| [ios-on-switch-lmao](https://github.com/brunostjohn/ios-on-switch-lmao) | brunostjohn | Waiting without a lock, reading the attachments of a render pass, and the thread of the shader compiler. Only files marked MIT. | MIT |
| [UniXNU-xiaomipad8pro](https://github.com/lenzhang/UniXNU-xiaomipad8pro) | lenzhang | The method for a draw that reads its own attachments. No text is copied. |  |
| [UniXNU/NativeMetal#119](https://github.com/UniXNU/NativeMetal/pull/119) | snwct | Binary archives. | BSD-2-Clause-Patent |
| UniXNU/NativeMetal#149, #152 | Kerfand | The table that finds the resources of a pass, and the shader cache in memory. The two pull requests are not online any more. | BSD-2-Clause-Patent |
| [UniXNU/NativeMetal#154](https://github.com/UniXNU/NativeMetal/pull/154) | ye3912 | Writing the shader cache to disk in the background. | BSD-2-Clause-Patent |
| [snwct/NativeMetal_SM8750](https://github.com/snwct/NativeMetal_SM8750) | snwct | Barycentric coordinates and vertex amplification. The order of submissions and events in the Metal 4 queue, and its pipeline archives. | BSD-2-Clause-Patent |
| [UniXNU/NativeMetal#108](https://github.com/UniXNU/NativeMetal/pull/108) | BapiGso | SIMD groups of 32 in compute shaders. | BSD-2-Clause-Patent |
| [UniXNU/NativeMetal#121](https://github.com/UniXNU/NativeMetal/pull/121) | Weverses | Calculating with the elements of a SIMD matrix. | BSD-2-Clause-Patent |
| [UniXNU/NativeMetal#158, #159, #160](https://github.com/UniXNU/NativeMetal/pull/160) | DinnerABC | The LOD bias of a sampler, LOD queries, and atomics on memory that may be missing. | BSD-2-Clause-Patent |
| [UniXNU/NativeMetal#167, #168, #169, #170](https://github.com/UniXNU/NativeMetal/pull/167) | DinnerABC | Metal 4: copies, feedback, residency, tensors and machine learning, and handing matrix work to the NPU. | BSD-2-Clause-Patent |
| [PiPiGaui/NativeHexagon#5](https://github.com/PiPiGaui/NativeHexagon/pull/5) | DinnerABC | How to call the service on the NPU. Only files marked BSD-2-Clause-Patent. | BSD-2-Clause-Patent |
| [UniXNU/NativeMetal#162, #163](https://github.com/UniXNU/NativeMetal/pull/162) | InSnh-Gd | Missing functions of the shader language, alignment, and shorter code for filling memory. | BSD-2-Clause-Patent |
| [UniXNU/NativeMetal#173, #177](https://github.com/UniXNU/NativeMetal/pull/177) | zus12873 | Every image that a compute shader writes is tracked. A test of the idle surface publisher. | BSD-2-Clause-Patent |
| [AristraHane/AetherMetal](https://github.com/AristraHane/AetherMetal) | @hane.fly, Aristra | The design of imageblocks in fragment functions, raster order groups and memoryless targets. The code here is our own. | BSD-2-Clause-Patent |
| [bobsixsixsix-boop, Y700 Gen5 macOS](https://github.com/bobsixsixsix-boop/legion-y700-macos) | bobsixsixsix-boop | cpp/air-to-nir/mesa/ir3_sched.patch: fewer registers for shaders that fetch many texels, with Mesa !47680. | MIT |
| [GuangYiDing/NativeMetal](https://github.com/GuangYiDing/NativeMetal/tree/opd2515) | GuangYiDing, XiaoDingSiRen | The counting rules in BaldurPassShadow, and indirect commands that a shader encodes: nm_icb.h, icb_layout.h, air_indirect_commands, NMIndirectDispatch. Its own list of origins is cpp/pm4-a740/NOTICE.opd2515. | BSD-2-Clause-Patent, MIT |
| [AnyPS5](https://boykopovar.github.io/AnyPS5/progress.html) | boykopovar | The idea for the progress page. No code is copied. |  |
<!-- end of credits -->

The upstream history was not kept when this repository was published, so it does not show who first wrote a line. Please look it up upstream. Changes that were added later name their source as `Ported-from` in the commit message.

## Licence

BSD-2-Clause-Patent, see [LICENSE](LICENSE). The notices of the code that came from MIT projects are in [NOTICE](NOTICE).

Apple and Metal are trademarks of Apple Inc. Adreno is a trademark of Qualcomm Incorporated. All rights belong to their respective owners.
