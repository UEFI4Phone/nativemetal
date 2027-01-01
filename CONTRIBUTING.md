# Contributing

[中文](CONTRIBUTING.zh.md)

If you want to bring NativeMetal to your Adreno device, this page has the details.

## Reporting a problem

If you run into a problem while using or porting the driver, please look under [Issues](https://github.com/UEFI4Phone/nativemetal/issues) first to see whether it is already there. If it is not, you can [pick a form](https://github.com/UEFI4Phone/nativemetal/issues/new/choose) and open a new one. Please give the GPU, the system version, the log from when it went wrong and steps that show the problem every time, and describe what you see in detail.

You are also welcome to tell us how other GPUs do. It helps us keep the list of supported GPUs up to date.

## Adding a GPU

If your GPU is not supported yet, you can add it like this:

1. Fill in its values in `schema/gpus.json`, taken from Mesa's `freedreno_devices.py`, and run `python3 tools/gpus.py`.
2. Let the driver accept it: `is_supported_adreno_chip` in `schema/rust/src/resource.rs` and `nm_air_compiler_create` in `cpp/air-to-nir/src/air_to_nir_cabi.cpp`.
3. Run `python3 tools/run_cpp_tests.py --update-streams`. `gpu-streams.txt` should gain the lines of the new GPU, and no line of another GPU should change.
4. Run the desktop and an app that uses Metal on a real device. If that worked, set `state` to `porting` and add the device and system version to `devices`. If you could not try it, use `untested`.

The kernel driver has to support the GPU as well. It is part of UniXNU, not of this repository.

If the code comes from a project that already has the port, keep its authors' commits or name the source in yours (see "Pull requests").

## One code base, many GPUs

We want one code base for all GPUs. They differ in three ways, and each has its own form in the code, so please check first which one you have.

**A different value**, such as the size of tile memory, an alignment, or the number of registers. The value goes into `schema/gpus.json` and the code reads it from the table.

```cpp
// Wrong: an 829 would get the size of the 740, which is more tile memory than it has
const uint32_t memory = is_a840 ? 0xfcc000u : is_a750 ? 0x2ac000u : 0x2f4000u;

// Right: this line stays as it is when a GPU is added
const uint32_t memory = gpu->tile_memory;
```

**A different command format**, such as the register layout of generation 7 and generation 8. Ask for the generation, not for the model. Write one function per generation and choose in one place:

```cpp
switch (gpu->generation) {
    case 7: return write_resolve_a7xx(writer, area);
    case 8: return write_resolve_a8xx(writer, area);
}
return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
```

**A fault of one model** that needs a workaround. Add a field to the table and name it after what to do, not after who needs it: `flush_before_resolve`, not `is_a829`. Next to it, write what went wrong, on which device, and when the field can go. The next GPU with the same fault only switches it on.

Three more rules hold for every change:

- **Refuse an unknown GPU. Never treat it as a 740.** `nm_gpu_info()` returns `NULL` for a GPU it does not know, and creating the device has to fail then. Going on with another model's values hangs the GPU, and that is hard to trace.
- **A change for one GPU leaves the commands of the others alone.** `tools/run_cpp_tests.py` builds the same scenes for every GPU, compares the commands with the last ones, and names each GPU and test that differs. If you meant to change a shared part, update the file with `--update-streams` and explain why every GPU should change.
- **If it did not run on a device, say so.** The tests on a computer show that the commands are the same as before. They do not show that the picture is right.

More than three hundred lines of old code still ask for the model. You do not have to go through them; when you change a function, please convert the ones in it. `tools/check_rules.py` counts them, and the number may only go down.

## Different system versions

Any system update can change a private interface, so ask whether something is there, not which version is running:

```objc
// Wrong: the method may exist in an earlier version, or be gone in the next
if (@available(iOS 27.0, *)) [drawable presentAfterMinimumDuration:seconds];

// Right
if ([drawable respondsToSelector:@selector(presentAfterMinimumDuration:)]) [drawable presentAfterMinimumDuration:seconds];
```

- Look private functions up with `dlsym`, and take the public way when one is missing. Run both ways.
- Code that reads or writes the system's own structures by offset runs only on the exact build it was checked against (such as `24A446`) and does nothing on others. Write such code only when there is no other way.
- Use `TARGET_OS_*` only for what would not compile otherwise.
- If a feature is not finished, answer that it is missing: `supports…` returns `NO`, and creating the object returns `nil` with an error that says why. An empty function that reports success ends as a black screen, and nobody can tell where it came from.

## Writing the code

**A name says what the thing does.** Keep version numbers, dates and code names out of it. `nm_r16_event` appears 68 times in our code, and nobody could guess from the name that it writes the diagnostic log.

**A comment gives the reason.** Say why it is done this way and what happens if it is changed. Do not repeat what the code already says, and leave its history to the commit message. This one is from our own code:

```cpp
// Wrong
// v228: Non-overlapping unaligned buffer copies execute directly on Adreno 750 A2D
// (FMT6_8_UINT) with ZERO batch split and ZERO synchronous GPU fence drain!

// Right
// The 2D engine can copy single bytes. Only overlapping ranges need the CPU.
```

**One statement per line, one function per screen.** Split a function at around sixty lines and give each step a name.

**A new feature gets its own file.** `NativeAdrenoMetalV2.mm` has fifty-seven thousand lines; do not add features to it. Tessellation shows how: it lives in `NMTessellation.inc`. A new file stays under 1500 lines.

**Report an error where it happens.** No "just in case" fallbacks: swallowing the error, returning 0 or skipping the draw turns an error that is easy to find into one that is not.

**A switch has an end date.** The code already reads more than four hundred environment variables. For a new one, write down the default, why it exists, and when it goes. If it was for finding one bug, delete it when the bug is found.

These variables switch the newer features. A switch goes away when its feature was tested on a device.

| Variable | Default | What it does |
| --- | --- | --- |
| `NM_METAL4` | off, `1` switches it on | Metal 4 |
| `NM_METAL4_NPU` | off, `1` switches it on | Hands the machine learning of Metal 4 to the NPU. Needs a kernel service that we do not have; it never ran on a device |
| `NM_INDIRECT_COMMANDS` | off, `1` switches it on | Indirect commands that a shader encodes |
| `NM_MESH_SHADERS` | off, `1` switches it on | Turns meshes into ordinary draws |
| `NM_TILE_SHADERS` | on, `0` switches it off | Tile shaders, and imageblocks in fragment functions |
| `NM_RASTER_ORDER` | on, `0` switches it off | Raster order groups |
| `NM_MEMORYLESS` | on, `0` switches it off | Memoryless targets get memory only when they are used |

**You can use AI to write code, but please read and understand every line yourself first.** Watch for these: checks and fallbacks that nothing needs, a second copy of a function that exists, comments that repeat the code, and "verified" on something that never ran. If we find them, we will ask you to change the pull request.

A tool takes care of the format: four spaces, 120 columns. `python3 tools/format.py` touches only the lines you changed. Code and comments are in English; pull requests and issues can be in English or Chinese.

## Pull requests

- One pull request does one thing. Renaming, moving and formatting go into separate commits from a change in behaviour, or nobody can review it.
- Describe three things: how it was, what you changed, and what you ran on which device and system. If you did not run it, say so.
- When you use someone else's code, add a `Ported-from:` line to the commit message with the address, the author and the licence. GPL code cannot go in.
- When you change a format that is stored on disk, raise its version, or an update will read old data: `NM_AIR_CACHE_FORMAT_VERSION` for shaders, `kFormatVersion` for pipelines, `kNmbaFormatVersion` for binary archives.
- When the state of a feature changes, change `tools/website/features.json` with it. A script checks the numbers on the website against the source, and fails when they do not match.

Before you push:

```sh
python3 tools/format.py
python3 tools/check_rules.py
python3 tools/website/build.py
python3 tools/run_cpp_tests.py
python3 tools/run_objc_tests.py   # macOS only
```
