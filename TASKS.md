# 任务表

这里写的是接下来要做的 Metal 功能，按照顺序排列。开始之前请先看 [AGENTS.md](AGENTS.md)。

- 一次只做一项，一项一个分支、一个 PR。
- 请先看有没有人已经在做：`git ls-remote --heads origin`、`gh pr list`。如果有，请跳过，做下一项。
- 每个功能现在的状态在 `tools/website/features.json`，网站上的网格也是从这里来的。这个文件里只写顺序和要求，不重复写状态。
- “依据”里写的 Mesa 文件都在 `build/mesa/src/src/freedreno` 下面。

## 第一组：核对着色器函数

着色器函数能编译，不代表结果正确。这一组让每个函数在 Mac 的苹果 GPU 上和在我们的编译器里各算一遍，然后比较。结果可以完全自动判断，所以请先做这一组。

做法：在 `objc/NativeAdrenoMetalV2/tests/compare/` 里增加 `.metal` 文件，写法参考里面已有的文件。整数必须完全相同；浮点数在第一行写允许的误差，例如 `// float: 1e-6`，最大 1e-3。

| 编号 | 内容 | 说明 |
| --- | --- | --- |
| 1.1 | `metal_math`：三角、指数、对数、取整、`fmod`、`modf`、`frexp`、`ldexp`、`nextafter` 等 | 请特别检查 ±0、无穷大、NaN 和很小的数 |
| 1.2 | `metal_integer`：`short`、`ushort`、`char`、`uchar` 的所有函数，`int` 和 `uint` 还没有核对的函数 | 有符号和无符号都要写 |
| 1.3 | `metal_geometric`、`metal_matrix`、`metal_relational`、`metal_common` | `normalize` 请避开长度为 0 的向量 |
| 1.4 | `metal_pack`，以及所有数值类型之间的转换、`as_type` | 超出范围的浮点数转整数没有规定结果，请不要比较 |
| 1.5 | `long`、`ulong` 的运算 | 解释器目前最多 32 位，需要先扩展 |
| 1.6 | `threadgroup` 内存、原子操作、`threadgroup_barrier` | 只比较和执行顺序无关的结果，例如总和 |
| 1.7 | `quad_` 和 `simd_` 开头的函数 | 解释器目前一次只运行一个线程，需要先扩展。苹果和 Adreno 的 SIMD 宽度可能不同，请只比较和宽度无关的结果 |
| 1.8 | 指针：通用地址空间、结构体、数组、`constant` 表 | |

完成的标准：这一项里的每个函数都至少有一个 kernel，`python3 tools/run_objc_tests.py --only test_kernels` 通过。

如果结果不同，请先判断是哪一边的问题。脚本会把编译器生成的中间代码存成 `.nir` 文件，并打印路径。

- 中间代码正确，是解释器算错了：修改 `nmv2_nir_run.inc`。
- 中间代码不正确，是编译器的问题：请把 kernel、输入、两边的结果和原因写进 PR，从 `compare/` 里去掉这一个 kernel。然后再单独提交一个 PR 修复，并把 kernel 加回来。

## 第二组：单独的小功能

每一项都可以在一个 PR 里完成。完成的标准是 AGENTS.md 里的，加上这里写的“验收”。

### 2.1 acquire/release 原子操作

- 网站上是“暂未确定”，因为测试用的着色器还没有编译成功。请先写出正确的测试着色器，再看编译器是否保留了内存顺序。
- 验收：检查中间代码里的屏障和 `memory_order` 对应。只比较总和不够，因为没有屏障时，结果也经常是对的。

### 2.2 深度测试之后的覆盖 `post_depth_coverage`

- 依据：`registers/adreno/a6xx.xml` 的 `POSTDEPTHCOVERAGE`。现在着色器能编译，但是标记没有作用。
- 验收：有标记的着色器会打开这一位，没有标记的不变。两种情况都要有测试。

### 2.3 可变光栅化率

- 依据：Mesa 的 `fragment_density_map`，`vulkan/tu_cmd_buffer.cc`、`vulkan/tu_device.cc`。
- 这一项比较大，请拆成两个 PR：先做 `MTLRasterizationRateMap` 对象和坐标换算，再做渲染命令。
- 验收：坐标换算和 Mac 上同样参数的 `MTLRasterizationRateMap` 比较，每个查询函数都要比较。

### 2.4 纹理视图池、颜色附件映射、着色器日志

- 三项分开做。这三项主要是接口，硬件部分很少。
- 验收：映射之后写进命令的附件顺序；池里的视图和直接创建的视图，描述符完全相同；日志超出缓冲区时不会写到外面。

### 2.5 SIMD 矩阵乘 `x * y`

- 现状：`tools/website/shaders/8_mul_plain.metal` 已经能编译，还没有核对结果。
- 验收：在 `compare/` 里增加一个 kernel，结果和苹果 GPU 相同。一个矩阵分布在 64 个线程里，所以请和 1.7 一起做。

### 2.6 Tile 着色器读取颜色附件

- 现状：tile 着色器能读片段着色器写的 imageblock，还读不到已经画好的颜色。每个采样只能有一个 32 位值。
- 请先支持更大的 imageblock 结构，再支持隐式布局（颜色附件）。两项分开提交。
- 验收：同一个场景在苹果 GPU 上画一遍，作为参考答案，写法参考 `tests/tile_formats_reference.mm`。

## 第三组：Metal 4

目标是让一个普通的 Metal 4 程序画出一帧完整的画面。请按照下面的顺序做，前一项没有完成，后面的用不上。

大部分接口可以直接转给已有的 Metal 3 编码器和管线，代码在 `NMMetal4.inc`、`NMMetal4Device.inc`、`NMMetal4Queue.hpp`。开关是 `NM_METAL4=1`，默认关闭。

| 编号 | 内容 | 现在有什么 | 还缺什么 |
| --- | --- | --- | --- |
| 3.1 | 创建对象 | 没有描述符的队列、分配器、命令缓冲。同一个命令缓冲可以每帧重复使用 | `newMTL4CommandQueueWithDescriptor:error:`、`newCommandAllocatorWithDescriptor:error:` |
| 3.2 | 渲染编码器 | 一个颜色目标，清成黑色，画一个三角形 | 视口、裁剪、剔除、深度模板、混合颜色、存储方式；实例、索引、间接绘制；多个颜色目标 |
| 3.3 | 参数表 | 缓冲地址，没有用到的位置可以空着 | 纹理、采样器、顶点步长、`setArgumentTable:atStages:` |
| 3.4 | 编译器 | 没有特化的计算函数 | 着色器库、渲染管线、函数特化、异步编译 |
| 3.5 | 同步 | 事件的等待和通知 | 屏障、栅栏、驻留集。Metal 4 不会自动处理依赖，这一项是新的，请先写设计 |
| 3.6 | 显示到屏幕 | 没有 | `waitForDrawable:`、`signalDrawable:` |
| 3.7 | 计算和拷贝 | 一维的 `dispatchThreadgroups` | `dispatchThreads`、间接派发、所有拷贝、填充和 mipmap |

- 验收：同一个场景用 Metal 3 和 Metal 4 各写一遍，两边写进 GPU 的绘制命令应该相同。场景请从 3.2 开始，每完成一项增加一点，到 3.6 时包括纹理、深度、索引绘制和显示。
- 可以以后再做：计数器堆、管线归档、灵活渲染管线、纹理视图池、张量和机器学习、Metal 4 的光线追踪。

## 第四组：请先写设计

下面的功能会影响很多地方。请先提交一个只有设计的 PR（`docs/design/功能名.md`），写清楚硬件怎样支持、需要改哪些文件、怎样验证、分成几个 PR。**得到同意之后再写代码。**

- 间接命令里的曲面细分和屏障，以及着色器编码时还不支持的命令（`NM_INDIRECT_COMMANDS=1`）
- 网格着色器的编译。现在只有把网格展开成普通绘制的部分（`NM_MESH_SHADERS=1`）
- 动态库
- 光线追踪。840 有求交指令，见 `vulkan/tu_nir_lower_ray_query.cc`，加速结构的格式需要另外确认

## 请不要做

- 修改对外报告的 GPU Family，或者把 `supports…` 改成 `YES`。这些需要先在真机上测试。
- 稀疏纹理。这个需要修改内核，内核不在这个仓库。
- MetalKit、Metal Performance Shaders、MetalFX。这些是系统框架，只能在真机上检查。
- 修改频率、供电和温控。
- 整理、改名或者重写已经能用的代码。
