# 参与开发

[English](CONTRIBUTING.md)

如果你想把 NativeMetal 移植到你的 Adreno 设备上，这里是详细信息。

## 报告问题

如果你在使用或者移植的时候遇到问题，请先看看 [Issues](https://github.com/UEFI4Phone/nativemetal/issues) 里是否已经有同样的问题。如果没有，可以[选一个模板](https://github.com/UEFI4Phone/nativemetal/issues/new/choose)新建一个。同时，请提供 GPU 型号、系统版本、出错时的日志、能稳定重现的步骤，并详细描述你遇到的情况。

同时，欢迎告诉我们其他 GPU 的支持情况，这有助于我们更新支持进度。

## 移植新的 GPU

如果你的 GPU 还没有支持，可以按照下面的步骤移植：

1. 在 `schema/gpus.json` 里填写这个 GPU 的参数，然后运行 `python3 tools/gpus.py`。参数可以在 Mesa 的 `freedreno_devices.py` 里找到。
2. 让驱动接受这个 GPU。需要改两个地方：`schema/rust/src/resource.rs` 里的 `is_supported_adreno_chip`，和 `cpp/air-to-nir/src/air_to_nir_cabi.cpp` 里的 `nm_air_compiler_create`。
3. 运行 `python3 tools/run_cpp_tests.py --update-streams`。请确认 `gpu-streams.txt` 里只增加了新 GPU 的内容，其他 GPU 的内容没有变化。
4. 在真机上测试桌面和一个使用 Metal 的应用。如果测试通过，请把 `state` 写成 `porting`，并在 `devices` 里写上设备和系统版本；如果暂时未实际测试，请写 `untested`。

同时，内核驱动也需要支持这个 GPU。内核驱动在 UniXNU 里，不在本仓库。

如果代码来自其他已经移植的项目，请保留原作者的提交记录，或者在提交说明里写清楚来源，具体见“提交 PR”。

## 兼容不同的 GPU

我们希望用同一份代码支持不同的 GPU。GPU 之间的差别有三种，请先确认你遇到的是哪一种，再按照对应的方式写。

**数值不同**，例如图块内存大小、对齐、寄存器数量。请把数值写进 `schema/gpus.json`，代码从表里读取。

```cpp
// 错：如果加一个 829，它会用到 740 的大小，超过它实际的图块内存
const uint32_t memory = is_a840 ? 0xfcc000u : is_a750 ? 0x2ac000u : 0x2f4000u;

// 对：增加 GPU 的时候，这一行不需要改
const uint32_t memory = gpu->tile_memory;
```

**命令格式不同**，例如第 7 代和第 8 代的寄存器布局。请按照第几代来区分，不要按照型号区分。每一代写一个函数，只在一个地方选择：

```cpp
switch (gpu->generation) {
    case 7: return write_resolve_a7xx(writer, area);
    case 8: return write_resolve_a8xx(writer, area);
}
return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
```

**某个型号有问题**，需要绕过。请在表里增加一项，名字写需要做什么，不要写型号，例如用 `flush_before_resolve`，不要用 `is_a829`。同时请注明问题的现象、在哪台设备上出现、什么时候可以删除。其他 GPU 有同样的问题时，在表里打开这一项就可以。

另外，所有改动都请注意这三点：

- **遇到不认识的 GPU，请直接拒绝，不要当成 740。** `nm_gpu_info()` 对不认识的 GPU 返回 `NULL`，这时创建设备应该失败。如果用其他 GPU 的参数继续运行，GPU 会卡死，而且很难排查。
- **修改一个 GPU 的时候，不要影响其他 GPU。** `tools/run_cpp_tests.py` 会给每个 GPU 生成一遍命令，和之前的结果比较。如果有变化，它会列出是哪个 GPU 和哪个测试。如果你确实需要修改公共部分，请用 `--update-streams` 更新，并在 PR 里说明原因。
- **如果没有在真机上测试，请在 PR 里说明。** 电脑上的测试只能确认命令没有变化，不能确认画面正确。

旧代码里还有三百多处直接判断型号，不需要专门去改。如果你修改了某个函数，请把这个函数里的一起换掉。`tools/check_rules.py` 会统计数量，数量只能减少，不能增加。

## 兼容不同的系统版本

系统更新之后，私有接口可能会改变。所以请检查接口是否存在，不要判断系统版本：

```objc
// 错：这个方法可能在更早的版本里已经有，也可能在下一个版本里去掉
if (@available(iOS 27.0, *)) [drawable presentAfterMinimumDuration:seconds];

// 对
if ([drawable respondsToSelector:@selector(presentAfterMinimumDuration:)]) [drawable presentAfterMinimumDuration:seconds];
```

- 私有函数请用 `dlsym` 获取。如果获取不到，就使用公开接口。两种情况都需要测试。
- 如果需要按照偏移读写系统内部的结构，请只在确认过的系统版本上运行（例如 `24A446`），其他版本不做任何操作。请只在没有其他办法的时候这样写。
- `TARGET_OS_*` 只用来解决编译的问题。
- 如果功能还没有完成，`supports…` 请返回 `NO`，创建的时候返回 `nil` 和具体的错误。请不要写一个什么都不做、但返回成功的函数，这样会黑屏，而且很难找到原因。

## 代码规范

**名字要说明用途。** 请不要在名字里写版本号、日期或者代号。例如 `nm_r16_event` 在代码里出现了 68 次，但是从名字看不出它是用来写诊断日志的。

**注释要说明原因。** 请写为什么这样做，改掉会有什么影响。代码本身能看懂的内容不需要重复，修改记录请写在提交说明里。下面是我们代码里的例子：

```cpp
// 错
// v228: Non-overlapping unaligned buffer copies execute directly on Adreno 750 A2D
// (FMT6_8_UINT) with ZERO batch split and ZERO synchronous GPU fence drain!

// 对
// The 2D engine can copy single bytes. Only overlapping ranges need the CPU.
```

**一行只写一条语句。** 如果函数超过六十行左右，请按照步骤拆开，并给每一步取一个名字。

**新功能请写在单独的文件里。** `NativeAdrenoMetalV2.mm` 已经有五万七千行，请不要继续往里面增加功能。可以参考曲面细分，它在 `NMTessellation.inc` 里。新文件请不要超过 1500 行。

**出错的时候请直接报告错误。** 请不要忽略错误、返回 0，或者跳过这次绘制，这样会让问题很难排查。

**新增的开关请写清楚期限。** 代码里已经有四百多个环境变量。如果需要增加，请说明默认值、原因和什么时候删除。如果只是为了排查问题，请在排查完之后删除。

比较新的功能可以用下面的变量打开或者关闭。等功能在真机上测试之后，会删掉对应的开关。

| 变量 | 默认 | 作用 |
| --- | --- | --- |
| `NM_METAL4` | 关闭，写 `1` 打开 | Metal 4 |
| `NM_METAL4_NPU` | 关闭，写 `1` 打开 | 把 Metal 4 机器学习的运算交给 NPU。需要我们还没有的内核服务，没有在真机上运行过 |
| `NM_INDIRECT_COMMANDS` | 关闭，写 `1` 打开 | 在着色器里编码间接命令 |
| `NM_MESH_SHADERS` | 关闭，写 `1` 打开 | 把网格展开成普通绘制 |
| `NM_TILE_SHADERS` | 打开，写 `0` 关闭 | Tile 着色器，以及片段着色器里的 imageblock |
| `NM_RASTER_ORDER` | 打开，写 `0` 关闭 | 光栅顺序组 |
| `NM_MEMORYLESS` | 打开，写 `0` 关闭 | 不占内存的渲染目标在使用时才分配内存 |

**可以使用 AI 写代码，但请你自己先看完并且理解每一行。** 请特别注意这几种情况：到处增加不需要的检查、重复写已经有的函数、用注释重复代码的内容、没有测试却写“已验证”。如果有这些情况，我们会请你修改之后再提交。

**格式由工具统一。** 缩进 4 格，一行最多 120 列。`python3 tools/format.py` 只会整理你修改过的行。代码和注释请用英文，PR 和 Issue 可以用中文或者英文。

## 提交 PR

- 一个 PR 请只做一件事。改名、移动代码和调整格式，请和功能修改分开提交，方便我们检查。
- 请说明原来的情况、修改的内容，以及在哪台设备和哪个系统版本上测试过。
- 如果使用了其他项目的代码，请在提交说明里增加一行 `Ported-from:`，写上网址、作者和许可证。GPL 的代码不能放进来。
- 如果修改了保存到磁盘的格式，请把版本号加一，不然更新之后会读到旧的数据。着色器缓存是 `NM_AIR_CACHE_FORMAT_VERSION`，管线缓存是 `kFormatVersion`，二进制归档是 `kNmbaFormatVersion`。
- 如果功能的支持情况有变化，请同时修改 `tools/website/features.json`。网站上的内容由脚本和源码核对，如果不一致，检查不会通过。

提交之前请运行：

```sh
python3 tools/format.py
python3 tools/check_rules.py
python3 tools/website/build.py
python3 tools/run_cpp_tests.py
python3 tools/run_objc_tests.py   # 只能在 macOS 上运行
```
