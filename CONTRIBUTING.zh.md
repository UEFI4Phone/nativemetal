# 参与开发

[English](CONTRIBUTING.md)

每个人手里通常只有一台设备，代码却要跑在所有 Adreno 上。所以这里的规则主要管两件事：改动不能弄坏你手里没有的 GPU；没参与过的人也能看懂代码、敢改代码。

## 报告问题

在 [Issues](https://github.com/UEFI4Phone/nativemetal/issues/new/choose) 里选一个模板。最有用的是这三样：GPU 型号、系统版本、出错时的日志。能稳定重现的步骤，比长篇描述更有用。

如果你有 740 或 750，跑得正常也请告诉我们：这一版还没有在它们上面试过。

## 加一个 GPU

1. 在 `schema/gpus.json` 里填好这个型号的参数，来源是 Mesa 的 `freedreno_devices.py`，然后运行 `python3 tools/gpus.py`。
2. 让驱动接受这个型号：`schema/rust/src/resource.rs` 里的 `is_supported_adreno_chip`，和 `cpp/air-to-nir/src/air_to_nir_cabi.cpp` 里的 `nm_air_compiler_create`。
3. 运行 `python3 tools/run_cpp_tests.py --update-streams`。`gpu-streams.txt` 里应该只多出新型号的行，原有型号的行一个都不变。
4. 在真机上跑桌面和一个用 Metal 的应用。跑过了，`state` 写 `works`，并在 `devices` 里写上设备和系统版本；没跑过，写 `untested`。

内核驱动也要支持这个型号，它在 UniXNU 里，不在本仓库。

如果代码来自已经移植好的项目，请保留原作者的提交记录，或者在提交说明里写清楚来源（见“提交”）。

## 一份代码，多种 GPU

GPU 之间的差别只有三种，每种有自己的写法。动手前先想清楚是哪一种。

**数值不同**，例如图块内存大小、对齐、寄存器数量。数值写进 `schema/gpus.json`，代码从表里取。

```cpp
// 错：加一个 829，它会拿到 740 的大小，比它实际有的图块内存还大
const uint32_t memory = is_a840 ? 0xfcc000u : is_a750 ? 0x2ac000u : 0x2f4000u;

// 对：加型号时这一行不用动
const uint32_t memory = gpu->tile_memory;
```

**命令格式不同**，例如第 7 代和第 8 代的寄存器布局。按“第几代”分，不按型号分。每一代写成一个函数，只在一个地方选择：

```cpp
switch (gpu->generation) {
    case 7: return write_resolve_a7xx(writer, area);
    case 8: return write_resolve_a8xx(writer, area);
}
return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
```

**某个型号有毛病**，要绕过去。在表里加一项，名字写要做什么，不写是谁：写 `flush_before_resolve`，不写 `is_a829`。旁边注明看到的现象、在哪台设备上看到、什么时候可以删。下一个有同样毛病的型号，只要在表里打开它。

另外三条，对所有改动都有效：

- **不认识的型号要拒绝，不能当成 740。** `nm_gpu_info()` 遇到没见过的型号会返回 `NULL`，这时创建设备就要失败。带着别人的参数继续跑，GPU 会卡死，而且很难查。
- **改一个 GPU，其他 GPU 的命令不能变。** `tools/run_cpp_tests.py` 会把同一批画面分别给每个 GPU 生成命令，再和上次比较，变了就列出是哪个 GPU、哪个测试。如果是有意改公共部分，用 `--update-streams` 更新，并在说明里写清楚为什么每个 GPU 都该变。
- **没在真机上跑过，就写没跑过。** 电脑上的测试只能证明命令和以前一样，不能证明画面是对的。

老代码里还有三百多处直接问型号。不用专门去清理；改到哪个函数，就把那个函数里的一起换掉。`tools/check_rules.py` 会数，这个数只能减少。

## 不同的系统版本

系统更新随时可能改掉私有接口，所以问“有没有”，不问“是几点几”：

```objc
// 错：这个方法可能在更早的版本里就有，也可能在下一个版本里消失
if (@available(iOS 27.0, *)) [drawable presentAfterMinimumDuration:seconds];

// 对
if ([drawable respondsToSelector:@selector(presentAfterMinimumDuration:)]) [drawable presentAfterMinimumDuration:seconds];
```

- 私有函数用 `dlsym` 取，取不到就走公开接口那条路。两条路都要跑过。
- 按偏移读写系统内部结构的代码，只在核对过的那个系统编号上运行（例如 `24A446`），其他编号什么都不做。没有别的办法时才这样写。
- `TARGET_OS_*` 只用来解决编译不过的问题。
- 没做完的功能就回答没有：`supports…` 返回 `NO`，创建时返回 `nil` 和一条说得清的错误。假装成功的空函数，最后只会变成一块黑屏，没人知道是哪里来的。

## 代码怎么写

**名字说做什么。** 名字里不放版本号、日期和代号。`nm_r16_event` 在代码里出现了 68 次，光看名字猜不到它是写诊断日志的。

**注释写原因。** 写为什么这样做、改掉会怎样。代码已经说了的不用再念一遍，改动历史放进提交说明。下面这段来自我们自己的代码：

```cpp
// 错
// v228: Non-overlapping unaligned buffer copies execute directly on Adreno 750 A2D
// (FMT6_8_UINT) with ZERO batch split and ZERO synchronous GPU fence drain!

// 对
// The 2D engine can copy single bytes. Only overlapping ranges need the CPU.
```

**一行一条语句，一屏一个函数。** 函数超过六十行左右，就按步骤拆开，每一步取个名字。

**新功能放进自己的文件。** `NativeAdrenoMetalV2.mm` 已经有五万七千行，不要再往里加功能；参考曲面细分的做法，它在 `NMTessellation.inc` 里。新文件不超过 1500 行。

**错误在哪里发生，就在哪里报出来。** 不写“以防万一”的兜底：吞掉错误、返回 0、跳过这次绘制，都会让一个好查的错误变成难查的错误。

**开关要有期限。** 代码里已经有四百多个环境变量。新加的要写清默认值、为什么需要、什么时候删。只是为了查一个问题，查完就删。

**用 AI 写的代码，由提交的人负责。** 提交前自己读完每一行，能说出这一行为什么在。常见的毛病有：到处加空检查和兜底、重写一遍已经有的函数、注释把代码念一遍、没跑过却写“已验证”。这样的 PR 会被退回。

格式由工具统一：缩进 4 格，一行最多 120 列。`python3 tools/format.py` 只整理你改过的行，不动别人的旧代码。代码和注释用英文，PR 和 Issue 用中文或英文都可以。

## 提交

- 一个 PR 只做一件事。改名、挪代码、调格式和改行为分开提交，不然没法审。
- 说明写三件事：原来是什么样、改了什么、在哪台设备和哪个系统上跑过什么。没跑过就写没跑过。
- 借用别人的代码，在提交说明里加一行 `Ported-from:`，写网址、作者和许可证。GPL 的代码不能放进来。
- 改了存到磁盘的格式，就把版本号加一，否则更新后会读到旧数据：着色器缓存是 `NM_AIR_CACHE_FORMAT_VERSION`，管线缓存是 `kFormatVersion`，二进制归档是 `kNmbaFormatVersion`。
- 功能的状态变了，同时改 `tools/website/features.json`。网站上的数字是脚本从源码里核对出来的，对不上就通不过。

提交前运行：

```sh
python3 tools/format.py
python3 tools/check_rules.py
python3 tools/website/build.py
python3 tools/run_cpp_tests.py
python3 tools/run_objc_tests.py   # 只能在 macOS 上跑
```
