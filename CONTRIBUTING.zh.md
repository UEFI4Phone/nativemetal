# 代码规范

[English](CONTRIBUTING.md)

同一套代码要跑在不同的 GPU 和系统版本上。原则只有一条：**改一个版本，不能影响其他版本。**

带 ✔ 的规则由 `python3 tools/check_rules.py` 自动检查，每次推送都会运行。

## GPU 型号

1. **不要问“是不是 840”。** ✔ 命令格式不同，就问是哪一代；数值不同，就去取那个数值。

   ```cpp
   // 不要这样：再加一个型号，这一行就错了
   const uint32_t tileMemory = isA840 ? 0xfcc000u : 0x2f4000u;

   // 要这样：数值跟着型号走，代码不用改
   const uint32_t tileMemory = nm_tile_memory_usable(chipId);
   ```

2. **型号的编号和参数只写在一个地方。** ✔ 就是 `schema/resource_contract.schema`，以及和它对应的 C、Rust 文件。
   参数取自 Mesa 的 `freedreno_devices.py`，注明出处。
3. **不认识的型号要报错**，不能当成 740 继续跑。猜错会让 GPU 卡死。
4. **测过的才默认开启。** 新型号先放在测试开关后面，有人在真机上跑过再打开，同时更新 `tools/progress/chips.json`。
5. **给一个型号加功能时，其他型号生成的命令必须一个字节都不变**，用测试证明。

老代码里还有约 370 行直接问型号。这个数只能减少，不能增加。

## 系统版本

1. **问有没有这个功能，不问系统是几点几。** 用 `respondsToSelector:`，或者检查 `dlsym` 的结果是不是空。
2. **找不到就走普通路径**，不能崩溃，也不能假装成功。
3. `TARGET_OS_*` 只用在编译不过的地方，比如 macOS 才有的头文件。
4. **依赖系统内部地址或结构的代码，必须核对完整的系统编号**（例如 `24A446`），不一致就什么都不做。 ✔ 新增要说明理由。

## 设备和应用的特例

1. Y700 专用的代码放在名字带 `Baldur` 的文件里，或者用 `NM_BALDUR_*` 开关包起来，不要混进公共代码。
2. **不按应用名字做特殊处理。** ✔ 游戏出问题，要找到驱动里的原因。现有的例外是系统自己的桌面、图标和快照服务，
   以及原神（按名字开启分块渲染）。等分块渲染对所有游戏默认开启，原神这一条就该删掉。
3. 每个开关都写清楚默认值，以及什么时候可以删掉。

## 存到磁盘的数据和接口

1. 编译结果或文件格式变了，就把版本号加一：着色器缓存用 `NM_AIR_CACHE_FORMAT_VERSION`，管线缓存用
   `kFormatVersion`，二进制归档用 `kNmbaFormatVersion`。否则更新后会读到旧数据。
2. 文件里要有芯片编号，读取时核对；对不上就重新生成，不报错。
3. C++、Rust 和 Objective-C 共用的结构只在 `schema/` 里定义，改完运行 `python3 tools/verify_schemas.py`。

## 什么时候算“支持”

1. 功能真正能用，`supports…` 才回答 `YES`。空函数、黑屏、跳过绘制都不算支持。
2. 每个功能都要有测试，并更新 `tools/progress/features.json`。Mac 上通过不等于平板上通过，两者分开写。

## 提交

1. `main` 只放真机确认过的版本，开发在分支上进行，一个分支只做一件事。
2. 借用其他项目的代码，在提交说明里写 `Ported-from:`，带上网址、作者和许可证。GPL 项目的代码不能复制进来。
3. 不要写进个人路径、账号或设备序列号。 ✔
4. 推送前运行：

   ```sh
   python3 tools/check_rules.py && python3 tools/progress.py && python3 tools/run_cpp_tests.py && python3 tools/run_objc_tests.py
   ```

如果确实需要增加特例，运行 `python3 tools/check_rules.py --update`，并在提交说明里写清理由。
