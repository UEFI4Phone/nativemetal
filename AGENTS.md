# 给 AI 的说明

这个仓库是 Adreno GPU 的 Metal 驱动。请按照 [TASKS.md](TASKS.md) 的顺序实现功能，并且自己验证。代码怎样写请看 [CONTRIBUTING.zh.md](CONTRIBUTING.zh.md)。

## 准备

需要一台苹果芯片的 Mac：

```sh
export RUSTUP_TOOLCHAIN=1.98.0
export NM_MESA_SRC=...      # Mesa 源码，版本见 manifests/mesa_pin.json
export NM_MESA_BUILD=...    # 上面这份源码的编译结果
python3 tools/verify.py     # 大约半分钟
```

如果没有修改任何内容就不通过，请先告诉使用者。

## 每一项怎样做

1. 从 `origin/main` 新建分支 `feature/功能名`，选 TASKS.md 里最前面一个没有人做的。
2. 先查清楚硬件怎样工作：本仓库的代码、`$NM_MESA_SRC`、苹果的公开文档。不要猜寄存器。
3. 先写测试，确认它现在会失败，再实现功能。新功能写在单独的文件里。
4. 运行 `python3 tools/format.py` 和 `python3 tools/verify.py`，直到没有 `FAIL`。
5. 推送分支，提交 PR，然后做下一项。

同一个问题改了三次还没有解决，就写清楚试过什么、卡在哪里，提交成草稿 PR，然后做下一项。

请不要直接推送到 `main`，也不要自己合并。

## 怎样验证

- **着色器**：在 `objc/NativeAdrenoMetalV2/tests/compare/` 里增加 `.metal` 文件。脚本会在 Mac 的苹果 GPU 上和我们的编译器里各算一遍，再比较结果。如果提示 `operation`，请在 `tests/nmv2_nir_run.inc` 里增加这个操作。
- **GPU 命令**：新建 `tests/nmv2_功能名_test.inc`，在 `nmv2_objc_runtime_test.mm` 里引用，并在 `main` 里增加 `NMV2_RUN_TEST(test_功能名, dev);`。用 `r40m_draws(dev)` 检查寄存器的值，例子在 `nmv2_r40m_features_test.inc`。正确的值来自 Mesa，不要从我们自己的输出里复制。
- **画面**：只能由人在真机上看。请在 PR 里写要运行什么、应该看到什么。

只运行一个测试：`python3 tools/run_objc_tests.py --build-dir build/tests --only 名字`

`verify.py` 里，`FAIL` 必须解决，`LOOK` 请在 PR 里解释。

## 完成之后

- 在 `tools/website/features.json` 里更新状态：验证通过写 `tested`，有代码但是还没有验证写 `code`，只完成一部分写 `partial`。`evidence` 写 `"test:测试名"`，然后运行 `python3 tools/website/build.py`。
- 比较大的功能可以分几次合并。没有在真机上测试之前，请用环境变量控制，默认关闭，写法参考 `feature_switches.hpp`。
- `supports…` 继续返回 `NO`，GPU Family 也不变，等真机测试之后再改。
- PR 里写：改了什么、硬件的依据、怎样验证、`build/verify/report.md` 的内容、真机上要测试什么。没有在真机上运行过，就写没有运行过。

## 请不要做

- 不要连接、重启、刷写设备，不要打开串口，不要修改签名和沙箱。
- 不要为了通过而修改已有的测试和检查。如果认为检查有错，请告诉使用者。
- 不要写返回成功、实际什么都不做的函数，也不要用黑色、0 或者跳过绘制来消除错误。
- 不要复制 GPL 的代码。使用其他项目的代码时，请写 `Ported-from:`，并增加到 `NOTICE` 和 `tools/website/credits.json`。
- 不要在代码和 PR 里写具体的游戏、本机路径和个人信息。
- 不要顺便整理其他代码，不要修改仓库以外的文件，不要自己下载软件。
