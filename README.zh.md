# NativeMetal

[English](README.md)，[网站](https://uefi4phone.github.io/nativemetal/)

Adreno GPU 的 Metal 驱动。NativeMetal 让高通 Adreno GPU 的设备用上原生 Metal。它把着色器直接编译成 Adreno 的 GPU 指令，减少中间层。

这是一个大家一起做的项目。目标是用一份代码支持多种 Adreno；每个人手里的设备不同，正好互相补上。

## 支持的 GPU

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/gpus-zh-dark.svg">
  <img src="docs/images/gpus-zh-light.svg" alt="Adreno 840 正在移植；750 和 740 暂时未实际测试；830、829、810 其他项目已移植；680 和 650 差距较大">
</picture>

| GPU | 现在的情况 |
|---|---|
| Adreno 840 | 正在移植 |
| Adreno 750、740 | 暂时未实际测试，欢迎反馈 |
| Adreno 830、829、810 | 我们已经观察到其他项目已经移植，欢迎在这里提交 PR |
| Adreno 680、650 | 差距较大，欢迎 PR |

[网站](https://uefi4phone.github.io/nativemetal/)上每个 GPU 有自己的一页：有哪些 Metal 功能、缺什么、和 840 有哪些不同。

## 进度

Adreno 840 上的 Metal。Apple2 到 Apple7 是苹果对不同版本图形处理器的划分，详情请参考[Metal 功能表](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf)。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/progress-zh-dark.svg">
  <img src="docs/images/progress-zh-light.svg" alt="Adreno 840 上 Apple2 到 Apple7 的功能，一个方块一项">
</picture>

驱动对应用报告 Apple1 到 Apple3，某一级的功能真正能用了才往上报。

现在最大的缺口：网格着色器、光线追踪、稀疏纹理，以及 Metal 4 的一部分。由着色器写入的间接命令，还有 Metal 4 的常用功能已经有代码，默认关闭。

## 它是怎么工作的

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/design-zh-dark.svg">
  <img src="docs/images/design-zh-light.svg" alt="应用调用 Metal 对象，再经过着色器编译和计划，生成 GPU 命令，交给内核驱动">
</picture>

提交给内核驱动的代码在 `rust/backend-xnu-adreno`。命令部分的文件夹叫 `pm4-a740`，第 8 代的代码也在里面。

## 参与开发

如果你想把 NativeMetal 移植到你的 Adreno 设备上，或者遇到了问题，请看 [CONTRIBUTING.zh.md](CONTRIBUTING.zh.md)。

这些测试不需要 GPU，通过了也不代表真机上没问题：

```sh
python3 tools/run_cpp_tests.py
brew install bison glslang && python3 tools/build_mesa.py   # 只需要一次，只能在 macOS 上跑
python3 tools/run_objc_tests.py                             # 只能在 macOS 上跑
```

需要 Rust 1.98 或更新的版本。`tools/build_mesa.py` 会下载 Mesa，并编译其中的着色器编译器；没有它，需要着色器编译器的测试不会运行。完整的驱动还需要 UniXNU 内核驱动，它不在本仓库里。编译方法见上游的[文档](https://unixnu.com/drivers/native-metal)。

## Credit

NativeMetal 使用了下面这些项目的代码和方法，感谢它们的作者。

<!-- credits.json -->
| 项目 | 作者 | 用在哪里 | 许可证 |
|---|---|---|---|
| [UniXNU/NativeMetal](https://github.com/UniXNU/NativeMetal) | Jelly10086, zus12873, breezeczz, rponeawa, Allenwdk | 大部分驱动代码。本仓库从它的 19d7e705 开始。 | BSD-2-Clause-Patent |
| [iceland-gpu-userland](https://github.com/mzakamin-hub/iceland-gpu-userland) | mzakamin-hub | 第 8 代（Adreno 840）的代码：命令、描述符、缓存顺序。 | MIT, BSD-2-Clause-Patent |
| [UniXNU/NativeMetal#141](https://github.com/UniXNU/NativeMetal/pull/141) | zhangxucheng018 | 我们通过这个 PR 取得了 Adreno 840 的代码。 | BSD-2-Clause-Patent |
| [unixnu-elden](https://github.com/Thxsry/unixnu-elden) | Thxsry | iceland 项目所基于的 Adreno 830 代码。 | MIT |
| [Mesa](https://gitlab.freedesktop.org/mesa/mesa) |  | 寄存器定义、ir3 着色器编译器，以及作为寄存器值和命令顺序参考的 Turnip。 | MIT |
| [Direct3D 11 reference tessellator](https://gitlab.freedesktop.org/mesa/mesa/-/tree/main/src/poly/cl) | Microsoft | 曲面细分的取点方法，来自它在 Mesa 里的版本。 | MIT |
| [UniXNU/AdrenoMetal](https://github.com/UniXNU/AdrenoMetal) | rponeawa, bluseliu50, Jelly10086, HuJK, Allenwdk, GIT-LINCC, zus12873 | 设备上报的各项上限、纹理对齐，以及窗口服务的出帧节奏。 | MIT |
| [UniXNU/UniXNU](https://github.com/UniXNU/UniXNU) |  | 接收命令的内核驱动，不在本仓库里。 | BSD-2-Clause-Patent |
| [ios-on-switch-lmao](https://github.com/brunostjohn/ios-on-switch-lmao) | brunostjohn | 不加锁的等待、读取渲染通道的附件、着色器编译线程。只用了标明 MIT 的文件。 | MIT |
| [UniXNU-xiaomipad8pro](https://github.com/lenzhang/UniXNU-xiaomipad8pro) | lenzhang | 绘制时读取自己附件的处理方法，没有复制代码。 |  |
| [UniXNU/NativeMetal#119](https://github.com/UniXNU/NativeMetal/pull/119) | snwct | 二进制归档。 | BSD-2-Clause-Patent |
| UniXNU/NativeMetal#149, #152 | Kerfand | 查找渲染通道资源的表，以及内存里的着色器缓存。这两个 PR 现在已经打不开。 | BSD-2-Clause-Patent |
| [UniXNU/NativeMetal#154](https://github.com/UniXNU/NativeMetal/pull/154) | ye3912 | 在后台把着色器缓存写入磁盘。 | BSD-2-Clause-Patent |
| [snwct/NativeMetal_SM8750](https://github.com/snwct/NativeMetal_SM8750) | snwct | 重心坐标和顶点放大，以及 Metal 4 队列里提交和事件的顺序、管线归档。 | BSD-2-Clause-Patent |
| [UniXNU/NativeMetal#108](https://github.com/UniXNU/NativeMetal/pull/108) | BapiGso | 计算着色器里 32 个一组的 SIMD。 | BSD-2-Clause-Patent |
| [UniXNU/NativeMetal#121](https://github.com/UniXNU/NativeMetal/pull/121) | Weverses | 对 SIMD 矩阵的元素做运算。 | BSD-2-Clause-Patent |
| [UniXNU/NativeMetal#158, #159, #160](https://github.com/UniXNU/NativeMetal/pull/160) | DinnerABC | 采样器的 LOD 偏移、LOD 查询，以及对可能不存在的内存做原子操作。 | BSD-2-Clause-Patent |
| [UniXNU/NativeMetal#167, #168, #169, #170](https://github.com/UniXNU/NativeMetal/pull/167) | DinnerABC | Metal 4 的拷贝、反馈、驻留集、张量和机器学习，以及把矩阵运算交给 NPU。 | BSD-2-Clause-Patent |
| [PiPiGaui/NativeHexagon#5](https://github.com/PiPiGaui/NativeHexagon/pull/5) | DinnerABC | 调用 NPU 服务的方法。只用了标明 BSD-2-Clause-Patent 的文件。 | BSD-2-Clause-Patent |
| [UniXNU/NativeMetal#162, #163](https://github.com/UniXNU/NativeMetal/pull/162) | InSnh-Gd | 着色器语言里缺少的函数、对齐，以及更短的内存填充代码。 | BSD-2-Clause-Patent |
| [UniXNU/NativeMetal#173, #177](https://github.com/UniXNU/NativeMetal/pull/177) | zus12873 | 记录计算着色器写入的每一张图像，以及空闲时图像发布的测试。 | BSD-2-Clause-Patent |
| [AristraHane/AetherMetal](https://github.com/AristraHane/AetherMetal) | @hane.fly, Aristra | 片段着色器里的 imageblock、光栅顺序组和不占内存的目标，参考了它的设计。这里的代码是我们自己写的。 | BSD-2-Clause-Patent |
| [bobsixsixsix-boop, Y700 Gen5 macOS](https://github.com/bobsixsixsix-boop/legion-y700-macos) | bobsixsixsix-boop | cpp/air-to-nir/mesa/ir3_sched.patch：大量读取纹理的着色器少用寄存器，包括 Mesa !47680。 | MIT |
| [GuangYiDing/NativeMetal](https://github.com/GuangYiDing/NativeMetal/tree/opd2515) | GuangYiDing, XiaoDingSiRen | BaldurPassShadow 里的统计规则，以及由着色器编码的间接命令：nm_icb.h、icb_layout.h、air_indirect_commands、NMIndirectDispatch。它自己的来源说明在 cpp/pm4-a740/NOTICE.opd2515。 | BSD-2-Clause-Patent, MIT |
| [AnyPS5](https://boykopovar.github.io/AnyPS5/progress.html) | boykopovar | 进度页面的想法，没有复制代码。 |  |
<!-- end of credits -->

发布的时候没有带上上游的提交记录，所以在这里看不到每一行代码原来的作者，请到上游查看。后来加入的改动，来源写在提交说明的 `Ported-from` 里。

## 许可证

本项目使用 BSD-2-Clause-Patent 许可证，请看 [LICENSE](LICENSE)。来自 MIT 项目的代码，版权声明在 [NOTICE](NOTICE)。

本项目中提到的 Apple、Metal 是 Apple Inc. 的商标，Adreno 是 Qualcomm Incorporated（高通）的商标，最终权利归相关公司所有。
