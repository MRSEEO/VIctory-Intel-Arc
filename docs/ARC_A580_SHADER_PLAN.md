# Problematic Shader & Pipeline Recovery Plan (Intel Arc A580 / Xe-HPG)

This document tracks shaders and pipelines that are currently quarantined (`warm-bad.txt`, Intel IGC compile guards), refused by the Intel D3D12 driver with `0x80070057` (`E_INVALIDARG`), or intentionally deferred (Ray Tracing / BVH).

> **Ordering Rule:** Re-enable shader groups one at a time while verifying zero TDRs, zero `cargo clippy` warnings, passing unit tests (`victory-shader`, `victory-gpu`), and updated cache discriminators whenever DXIL emission changes.

---

## Group 1 — Intel IGC Multi-Minute Hangs & Compile-Time Guards (`warm-bad.txt` + `CS_ShadowRenderTiled`)

### Current Quarantine
- **Quarantine file:** `%LOCALAPPDATA%\victory\cache\pipelines\warm-bad.txt` (read by `crates/victory-gpu/src/pipeline/{library.rs,make.rs,pipeline.rs}` and `apps/victory/src/prebuild.rs`; automatically appended by the `--prebuild` watchdog at `VICTORY_PREBUILD_TIMEOUT_S=90`):
  - `0705fe43639c8313a1443a0791bcfa67` (`compute 922e1d0ee1e19a85`) — IGC hang (>12 min, 6+ GB RAM)
  - `49c8cd18eeefb5fd527971a6553c520f` (`compute be6ce5d849d51127`) — ~18 min IGC compile time
  - `0610a38f2114bc5023430f1d5811341a` (`hung for 45 s`)
  - `1de42a1d2777eeb18dae6d560e200b22` (`hung for 45 s`)
  - `d5fc10c58ce53f81186da1c94ccdb106` (`hung for 45 s`)
- **Compile guards:**
  - `VICTORY_SKIP_TILED_SHADOWS=1` (default ON on Intel, `pipeline/make.rs`) — skips oversized `CS_ShadowRenderTiled` (>24 KB container).
  - `VICTORY_MAX_CS_DXIL_KB=1536` (default on Intel, `pipeline/host.rs`) — drops abnormally huge compute DXIL payloads before handing them to IGC.

### Root Cause
RDNA2 -> DXIL translation emits very large CFG / `phi` graphs with heavy live-register pressure on these shaders. On Xe-HPG, `SIMD32` allows only 32 scalar 32-bit registers per lane before spilling into the 8 MB L2 cache, driving `igc-default64.dll`'s optimizer and register allocator into super-linear compile times.

### Recovery Plan
1. Extract and inventory the 5 `warm-bad.txt` compute shaders + `CS_ShadowRenderTiled` (DXIL size, basic-block count, `phi` count, waterfall depth, `[WaveSize(32)]` presence).
2. Shrink emitted DXIL before IGC:
   - Further audit `[WaveSize(32)]` emission so independent compute kernels compile at `SIMD16`/`SIMD8` (2x–4x more GRFs per lane).
   - Port additional IR/bitcode simplification passes (`opt.rs`, lean spread/masked-patch reductions) and validate rendering with `VICTORY_SHADER_OPT=63`.
3. **Exit criterion:** Isolated Stage-2 `.pso` compile completes in `< 3–5 s` with `< 1 GB` RAM spike and zero runtime GPU hangs.

---

## Group 2 — Driver `0x80070057` (`E_INVALIDARG`) Pipeline Refusals (31 Remaining on Arc A580)

### Current Verified Breakdown (as of 2026-12-03, DXC 1.9 on Arc A580; `refused=37`, `not_translated=2` in live run `175331`)

Earlier DXC 1.9 + D3D12 Debug Layer validation breakdown across 32 baseline pipelines, updated for Batch E-2 / Wave E shader optimizations:

| Category | Count | Root Cause on Intel Arc A580 (Xe-HPG) | Status / Fix Path |
| :--- | :---: | :--- | :--- |
| **`CS_AlphTransmissionPrefilterMip`** (`#2da4beb386509b77`) | ~~1~~ -> **0** | Missing per-instruction `lanes.guards` in `resource.rs` under Wave32 | **FIXED (2026-11-28)** — validated & running live in 3D |
| **24 Mesh/Pixel pairs** (17 `PS_*AlphaPrepass*` / `PS_WindshieldWiperMask`; all 24 `MS_*` succeed!) + **`CS_VisHair`** (`#b6df66af105d8b2d`) | **25** | Hardware capability: Arc A580 reports **`AtomicInt64OnTypedResourceSupported == FALSE`** (`D3D12_FEATURE_DATA_D3D12_OPTIONS9`), while the translated shaders emit 64-bit typed texture/buffer atomics (`Interlocked*` on `R64_UINT` / typed UAV) | Needs software/fallback lowering (e.g., `RWByteAddressBuffer` 64-bit atomics if `AtomicInt64OnGroupShared` / raw 64-bit atomics are supported, or split 32-bit emulation / alternate visibility buffer path) |
| **Compute shaders with Wave64 LDS lane-branch regions** (incl. `2cc4c197ee29e291`, `369cbe906ea72764`, `02384a60fda6f2d0`, `6b82bc7d22016cb5`) | **4** | Console Wave64 shaders with LDS read/write inside a single lane-branch region under Wave32 host (`VICTORY_WAVE_WIDE` is unsafe due to TDR risk on divergent loops) | `2cc4c197ee29e291` sped up cleanly via Batch E-2/Wave E (`4.4–4.7 ms` live); remaining refused kernels need safe Wave32 lowering / paired fallback |
| **Water compute shaders** (`5dc3b25986622949`, `6f225b641c5b0708`) | **2** | Require **hardware FP64** (`DoublePrecisionFloatShaderOps == FALSE` on Xe-HPG) in addition to Wave64 LDS patterns | **`water_tile_append` / `water_light_writers` + Wave E/Batch E-2 (`a3662f9`, `6121ff5`) landed** (halved cutscene water cost); full FP64 fallback (`df64`) & further `5dc3b259` boat-scene optimization (`38.5 ms` in `F#3540`) remain open |

**Current runtime count:** **`37` refused (`0x80070057`) / `2` untranslated** (`arc_a580_20261203_175331.log`, `0` TDRs). Refusals remain hardware-capability-bound on Xe-HPG (64-bit typed atomics, FP64, or Wave64-only LDS lane regions).

---

## Group 3 — Ray Tracing / BVH Shaders (`VICTORY_SKIP_RT_WITHOUT_BVH`)

### Current Status
Intentionally skipped on Intel Arc while `VICTORY_BVH_BUILDER=0`:
- `CS_RaytracingResolve`, `CS_ScreenProbes_ActivateRays`, `CS_IrradianceCache_*`, `CS_ScreenProbe_RayMiss`, `CS_Primary_ShadeVerify`, `CS_Raytrace`, `CS_RayMiss`, `CS_RayPrePass`, `image_bvh`.

Indirect lighting currently uses the lightweight `VICTORY_AMBIENT=0.5` stand-in pass.

### Re-Enablement Plan (Final Stage)
1. Enable **only after** baseline 3D performance (>10–15 fps), VRAM headroom (`<= 7.2 GB`), and Group 1/2 gaps are stabilized.
2. Test incrementally via existing opt-in flags: `VICTORY_BVH_BUILDER=1`, `VICTORY_RT_RESOLVE=1`, `VICTORY_ACTIVATE_RAYS=1`, `VICTORY_RT_SHADERS=1`.
3. Enforce Xe-HPG RTU/SLM hardware rules:
   - Never use `groupshared` (SLM) inside `RayQuery` kernels or run SLM-heavy async compute concurrently with RT (RTU and SLM share the same 192 KB L1 per Xe-core).
   - Minimize ray payload (256 B base stack), keep `MaxRecursionDepth = 1`, avoid `NO_DUPLICATE_ANYHIT_SHADER`, and prefer DXR 1.0 `TraceRay` (immutable RTPSOs) to engage Xe-HPG's hardware Thread Sorting Unit (TSU).

---

## Profiling Tooling for Shader Changes

`VICTORY_GPU_PROF=auto` samples D3D12 GPU timestamps on frames 59, 119, and so on. The following `[60F]` report ranks the ten most expensive sampled GPU operations and includes CPU copy, readback and synchronization timings for the window.

Use `VICTORY_SHADER_OPT=63` for in-game profiling. The WIDE pass in `127` corrupted eyes and other textures on Arc A580 even when restricted to compute. See the [November 30 run log](ARC_A580_PORT_LOG.md#2026-11-30--wide-disabled-after-arc-a580-rendering-regression) for the rollback and cache behavior.
