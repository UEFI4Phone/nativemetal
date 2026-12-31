# NativeMetal（Adreno 840）

[English](README.md) · [进度](docs/progress.html) · [支持的 GPU](docs/support.html)

联想拯救者 Y700 五代（TB323FU，骁龙 SM8850P，Adreno 840）运行 iPadOS 27 用的原生 Metal 驱动。它把 Metal
着色器直接编译成 Adreno 代码，自己生成 GPU 命令，中间不经过 Vulkan。

本仓库从 [UniXNU/NativeMetal](https://github.com/UniXNU/NativeMetal) 分出来，上游面向 Adreno 740 和 750。Adreno 8xx
的代码最初来自 [mzakamin-hub/iceland-gpu-userland](https://github.com/mzakamin-hub/iceland-gpu-userland)。

## 状态

`main` 是 R41.3，也就是平板上正在用的版本。桌面、应用、Minecraft 和原神都能正常使用。

[docs/progress.html](docs/progress.html) 列出驱动已经有哪些 Metal 功能和接口，
[docs/progress.json](docs/progress.json) 是同一份数据。驱动对应用报告 Apple1 到 Apple3，只有某一级的功能真正能用了才会往上报。

这个版本只在 Adreno 840 上试过。上游的 740 和 750 代码还在，其他型号会直接拒绝，见 [docs/support.html](docs/support.html)。

最大的缺口：tile 着色器和片段着色器里的 imageblock、光栅顺序组、网格着色器、光线追踪、稀疏纹理，以及整个 Metal 4。

## 结构

| 步骤 | 目录 |
|---|---|
| Metal 对象和编码器 | `objc/NativeAdrenoMetalV2` |
| 着色器编译：苹果的 AIR 转 NIR，再交给 Mesa 的 ir3 | `cpp/air-to-nir` |
| 渲染过程、屏障和资源的规划 | `rust/metal-plan` |
| 命令流和描述符 | `cpp/pm4-a740`（A840 的部分也在这里） |
| 提交给内核驱动 | `rust/backend-xnu-adreno` |

## 测试

测试不经过 GPU，通过了也不代表平板上没问题：

```sh
python3 tools/run_cpp_tests.py
python3 tools/run_objc_tests.py   # 只能在 macOS 上运行
```

完整的驱动还需要 `manifests/mesa_pin.json` 里那个版本的 Mesa 和 UniXNU 内核驱动，这两样不在本仓库里。编译方法见上游的
[文档](https://unixnu.com/drivers/native-metal)。

## 更新进度页

```sh
python3 tools/progress.py
```

各项状态写在 `tools/progress/features.json` 里，每项都带依据：一段代码、一个测试、驱动自己的回答，或者
`tools/progress/shaders` 里的一个小着色器。脚本会去源码里核对，依据不在了就停下来。
`tools/progress/shader-results.json` 是这些着色器的编译结果，在 Mac 上手动测得。

## 改代码

规则见 [CONTRIBUTING.zh.md](CONTRIBUTING.zh.md)，主要讲怎么同时支持不同的 GPU 和系统版本。

## 许可证

BSD-2-Clause-Patent，见 [LICENSE](LICENSE)。少数文件是 MIT，文件里有注明。
[cpp/pm4-a740/NOTICE.opd2515](cpp/pm4-a740/NOTICE.opd2515) 列出了 Adreno 8xx
代码的来源；它原本是给另一个同类项目写的，所以里面有些路径不在本仓库。取自其他项目的改动，提交说明里都有 `Ported-from`。
