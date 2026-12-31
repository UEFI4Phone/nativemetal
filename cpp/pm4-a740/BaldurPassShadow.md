# A840 pass shadow (R41)

The route selector still runs exactly as before. A840 shadow is an observer, not an input to it.
No policy decision, command, barrier, lifetime, register, surface, boot word, kernel selector or FR
packet is changed by this code. No profiling mode is switched on. Start a test process with
`NATIVE_METAL_DISABLE_PASS_SHADOW=1` to disable collection. The environment is read once;
an iPad app does not need any environment variables. No tablet results are implied.

## Reading the results

* `nm_pm4_a840_shadow_snapshot` in `include/pm4_a740/BaldurPassShadow.h` copies cumulative process
  counts and up to the latest 64 physical render passes (oldest to newest). The lock attempt never
  waits; retry a busy snapshot later. Only successful PM4 emissions are counted. Submissions,
  actual display flips, and completed GPU jobs are different things. Fused spans are recorded once
  with their original pass count. The MSAA pre-clear is part of the same pass and the original
  requested clear is recorded even if the emitter then changes it into a load. No blit or compute
  entry is miscounted as a render pass. The shadow includes only passes with an attachment payload.
* `nmTelemetrySnapshot` includes process counters `r41_shadow_*`; valid=0 means a busy read,
  lost counts contention while publishing a batch. No new device communication mechanism.
* The input, not the output after clipping and culling, determines the triangle estimate. Indexed
  primitives with restart have an upper bound only. Indirect draw arguments are not CPU-read;
  the known direct portion is recorded and the indirect flag is set. The union of scissor boxes
  is a bounding box, never a measure of actual shaded pixels. Missing or multi-viewport coverage
  is not reported as a measured zero. The active colour/depth/stencil bits have corresponding
  load/clear/store/resolve, layout and transient/unbacked flags. An unbacked attachment (no VA)
  is distinct from a backed transient. A metal memoryless attachment emulated with backing
  need not be identifiable as memoryless by the emitter.
* Bandwidth is estimated as logical bytes, not measured DDR traffic: area × layers ×
  bytes-per-pixel × (samples × (load + store) + resolve), summed across attachments including
  separate stencil. No compression ratio, cache hit, overdraw or shader traffic inferred.
  `min_tiles` is a lower bound before alignment on the entire uncompressed area using A840
  usable GMEM; `tiles` and `active_tiles` count actual planned and scissor-clipped GMEM tiles,
  or zero on SYSMEM. `route` is the selected policy, `actual` is where the pass ran, and
  the VSC/LRZ flags reflect actual emitter selection rather than a promised speedup.
* `gpu_ns` is populated only from existing successful, CPU-visible profiling intervals (19.2 MHz).
  0 = unknown. In deep FR mode, never use partial watchdog snapshots. `prior_ns` is an EWMA
  of matching pass shapes and routes seen in earlier completed profiles; 128 bounded buckets,
  equality checked, weight 1/4 on new samples. No comparison between distinct shaders is assumed
  exact just because their geometry and resources match. No new GPU timestamps, waits or reads
  from unprofiled workloads. A profiled batch longer than 64 retains times only for its tail.

## Interpretation

Desktop and icon-service policies remain fixed, and the normal application default and
override still take precedence. The hint is a **candidate for testing**, not an assertion of
hardware availability. Keep is used for feedback and explicit ordering, unsupported or unsafe
geometry, and ambiguous cases. Try tiled for memoryless, MSAA and transient attachments; use
clipped work for eligible partial load/store repaints. Consider depth-heavy scenes of >512²
pixels and >=32 draws for LRZ, with VSC when multiple active tiles are possible. In a later
experiment the real planner must still validate IB2, visibility buffers, pipe count, depth state,
format and fallback restrictions. The no-VSC-buffer bit is explicitly recorded even when the
workload would be a good candidate. Persistent UBWC colour-only passes without explicit scissor
and small <5-draw <=512² passes favour direct render; a single large colour with <=2 input
triangles is a post-process *candidate*, not a request to replace the shader with compute.

## Origin

Hints adapted as independent policy code from GuangYiDing/NativeMetal opd2515 cb9fc5f,
`cpp/pm4-a8xx/src/emitter_a8xx.cpp` and `tests/a8xx_perf_rules_test.cpp`, based on the
mzakamin-hub iceland GPU project (BSD-2-Clause-Patent AND MIT; see NOTICE.opd2515 and the
repository LICENSE). The source decision paths were read as text only. No emitter from
opd2515 or PR 141 is built. Test pass and PM4 fixtures are from this project's local emitter.

## Host regression

From a workspace containing the release's `pmtest/route32.cc` and the local NativeMetal git history:

    bash ../r41/heavy.sh bash NativeMetal/cpp/pm4-a740/tests/run_baldur_shadow.sh
    bash ../r41/heavy.sh python3 -I NativeMetal/cpp/pm4-a740/tests/baldur_pass_parity.py

The first command covers route guardrails, counters, failure/drop handling, clipped UI,
multi-tile depth scenes, MSAA, synthetic timestamp feedback, history lookup, ring eviction, and
a deliberate draw-count threshold mutation under ASan/UBSan. The second compares the local
Golden emitter (9aede49; PM4 same as aa2f69d) against the shadow-enabled and shadow-disabled
variants using identical jobs, then deliberately flips a bit to test the comparator. This checks
IB1/IB2, segment metadata, relocations and patches, plus the borrowed direct-ring submission
form both with and without the existing timestamp profiler. The profiler is never turned on
by the shadow itself. Host equality is not a tablet performance comparison.
