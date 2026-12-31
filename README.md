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

The largest gaps: tile shaders, imageblocks in fragment shaders, raster order groups, mesh shaders, ray tracing, sparse textures, and all of Metal 4.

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
python3 tools/run_objc_tests.py   # macOS only
```

You need a recent Rust; we use 1.98. The complete driver also needs the version of Mesa in `manifests/mesa_pin.json` and the UniXNU kernel driver, which are not in this repository. The upstream [documentation](https://unixnu.com/drivers/native-metal) explains how to build it.

## Origin and licence

This repository started from [UniXNU/NativeMetal](https://github.com/UniXNU/NativeMetal), which is made for the Adreno 740 and 750. The first code for generation 8 came from [mzakamin-hub/iceland-gpu-userland](https://github.com/mzakamin-hub/iceland-gpu-userland). Commits that take work from another project say so in a `Ported-from` line.

BSD-2-Clause-Patent, see [LICENSE](LICENSE). A few files are MIT and say so. [cpp/pm4-a740/NOTICE.opd2515](cpp/pm4-a740/NOTICE.opd2515) lists where the generation 8 code comes from; it was written for a sister project, so some of its paths are not in this repository.

Apple and Metal are trademarks of Apple Inc. Adreno is a trademark of Qualcomm Incorporated. All rights belong to their respective owners.
