# Rules for the code

[中文](CONTRIBUTING.zh.md)

One code base has to run on several GPUs and system versions. The main rule: **a change for one version must not affect the
others.**

`python3 tools/check_rules.py` checks the rules marked ✔. It runs on every push.

## GPU models

1. **Do not ask "is this an 840".** ✔ If the commands differ, ask for the generation. If a number differs, look the number
   up.

   ```cpp
   // No: the next model makes this line wrong
   const uint32_t tileMemory = isA840 ? 0xfcc000u : 0x2f4000u;

   // Yes: the number belongs to the model, the code stays the same
   const uint32_t tileMemory = nm_tile_memory_usable(chipId);
   ```

2. **Model numbers and their values have one home.** ✔ It is `schema/resource_contract.schema` with its C and Rust files.
   Take the values from Mesa's `freedreno_devices.py` and say so.
3. **An unknown model is an error.** Never treat it as a 740: a wrong guess can hang the GPU.
4. **On by default only after a test.** A new model starts behind a test switch. It is turned on once someone has run it on
   the device; update `tools/progress/chips.json` in the same change.
5. **When one model changes, the commands for all others stay the same to the byte.** Show it with a test.

About 370 older lines still ask for a model. That number may only go down.

## System versions

1. **Ask whether something is there, not which version is running.** Use `respondsToSelector:`, or check whether `dlsym`
   returned null.
2. **If it is not there, take the normal path.** Do not crash and do not pretend that it worked.
3. Use `TARGET_OS_*` only where the code would not compile, such as for headers that only macOS has.
4. **Code that relies on addresses or layouts inside the system must compare the full build number** (such as `24A446`) and
   do nothing when it differs. ✔ A new one needs a reason.

## Special cases for a device or an app

1. Code for the Y700 goes into files with `Baldur` in the name or behind an `NM_BALDUR_*` switch, not into shared code.
2. **No special treatment by app name.** ✔ When a game has a problem, find the cause in the driver. Today's exceptions are
   the system's own home screen, icon and snapshot services, and Genshin Impact, which gets tiled rendering by its name. That
   last one should go once tiled rendering is the default for all games.
3. Every switch says what its default is and when it can be removed.

## Stored data and interfaces

1. When the compiled result or a file format changes, raise its version: `NM_AIR_CACHE_FORMAT_VERSION` for the shader cache,
   `kFormatVersion` for the pipeline cache, `kNmbaFormatVersion` for binary archives. Otherwise an update reads old data.
2. Files contain the chip number, and the reader compares it. When it differs, build the data again without an error.
3. Structures that C++, Rust and Objective-C share are defined only in `schema/`. Run `python3 tools/verify_schemas.py`
   after a change.

## When something counts as supported

1. `supports...` answers `YES` only when the feature works. An empty function, a black picture or a skipped draw is not
   support.
2. Every feature gets a test and an entry in `tools/progress/features.json`. Passing on a Mac is not the same as passing on
   the tablet; keep the two apart.

## Commits

1. `main` holds only versions confirmed on the device. Work happens in branches, one subject each.
2. Code from another project gets a `Ported-from:` line with its address, author and licence. Do not copy code from GPL
   projects.
3. No personal folder paths, accounts or serial numbers. ✔
4. Before a push:

   ```sh
   python3 tools/check_rules.py && python3 tools/progress.py && python3 tools/run_cpp_tests.py && python3 tools/run_objc_tests.py
   ```

If a new special case is really needed, run `python3 tools/check_rules.py --update` and give the reason in the commit.
