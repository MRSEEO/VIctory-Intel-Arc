# Intel Arc A580 8 GB + Windows 10 — Engineering Port & Run Log

**Target Hardware & OS:** Intel Arc A580 8 GB (Xe-HPG / Alchemist ACM-G10, `VEN_8086&DEV_56A2`, driver `32.0.101.9175`) on Windows 10 x64 (`10.0.19045`) with **DirectX 12 Agility SDK 1.620.2**, **DXC 1.9.2609.5**, and **Intel XeSS 2 SDK** (optional `--features xess`).  
**Workload Profile:** Heavy Xbox Series X|S (Scarlett / D3D12.X / RDNA2) titles (~26,700 shaders, Series S 720p + upscaler profile).  
**Related Docs:** [Roadmap & Open Issues](ROADMAP.md) · [Shader Recovery Plan](ARC_A580_SHADER_PLAN.md) · [Setup Guide](GUIDE.md)

---

## Latest Milestone — Phase 5 (2026-11-28): Full 3D Scene Coherence, `VICTORY_VIEW_GUARD`, `d16` Integer Buffers & Wave32 Recovery

**Status:** Verified live on Intel Arc A580 8 GB (`arc_a580_20261128_042325.log`, **0 TDRs / 0 crashes / 0 device removals**).

### 1. Changes Implemented

1. **Safe Bindless Texture Eviction & Requeue (`crates/victory-gpu/src/{descriptor/host.rs,draw.rs,residency.rs}`)**
   - Replaced destructive FIFO eviction of active bindless textures under 8 GB VRAM pressure with stale/unmapped-first reclamation and an evicted-slot requeue queue (`requeue_evicted_bindless`) so active scene textures are not permanently nulled and reload automatically once VRAM headroom recovers.
2. **Exact Copies for Misaligned Buffer Views (`crates/victory-gpu/src/{shadow.rs,descriptor/host.rs,host.rs}`, `VICTORY_VIEW_BYTES=1`)**
   - Ported `shadow::exact` + `view_home` for raw/structured/typed buffer views whose byte offset into their host shadow copy violates host D3D12 alignment rules (previously left null, causing missing walls, ceilings, and static room geometry).
   - Clamped `View::Constant` sizes to D3D12's 64 KiB limit (`constant_bytes`) while keeping CBVs off the `shadow::exact` path and preserving structured `off_elements` checks (`!offset.is_multiple_of(16) && !offset.is_multiple_of(stride)`), eliminating a transient regression (`30,441` `exact()` requests / `4,414` allocations per frame dropped back to **`7.3` asked / `2.7` made per frame**).
3. **Raw-Copied Descriptor Heap Synchronization & Table Deduplication (`crates/victory-gpu/src/{watch.rs,descriptor.rs,descriptor/host.rs,draw.rs}`, `VICTORY_HEAP_SYNC=1`)**
   - Added tracked write-watch scanning (`sync_heaps`) for descriptor records copied by the title directly into its heap as raw bytes.
   - Added `HostHeap::slot_tabled()` for buffer/CBV descriptor-table entries in `draw.rs` (`table_entry` and `tables`, bounded by `n <= 64` for large tables overlapping bindless ranges) and skipped `host.copied_tabled(index, frame)` in `heap_buffers`.
   - Result: `sync_heaps` dropped from **265 ms -> 69.2 ms** (`115,898` tabled slots left to draws), and `heap_buffers` dropped from **314 ms -> 46.1 ms**.
4. **Cross-View Physical-Page Write Guards (`crates/victory-gpu/src/{inplace.rs,watch.rs}`, `VICTORY_VIEW_GUARD=1`)**
   - Switched `inplace::VIEWS` to `RwLock` and indexed physical `(section, offset)` pages across aliased virtual views (`pages`, `shown_elsewhere`, `pages_of`, `views_of_section`), triggering `watch::views_mapped` under strict `GUARDS -> VIEWS.read()` lock order.
   - Ensures streamed prop geometry and character outfits written through another virtual mapping of the same physical memory are detected and uploaded instead of reading stale/zero bytes.
5. **16-Bit Integer Typed Buffers (`crates/victory-shader/src/emit/{shader.rs,mod.rs,lower.rs}`, `crates/victory-gpu/src/{descriptor/host.rs,draw.rs,pipeline/host.rs}`)**
   - Added `VIEW_INTEGER` (bit 31), `VIEW_SIGNED` (bit 30), `VIEW_STRIDE_BITS` (low 30 bits), and `SLOT_TABLE_STRIDES = 252` (with zero-sweep `heap_strides()` binding), while preserving `STRIDE_CBV = u32::MAX` compatibility and Intel Arc's `indexed_slots()` (`1,000,000`) clamp.
   - Added `integer_view()`, `slot_word()`, `d16_channels()`, and integer `d16` load/store support in `lower.rs`. Applied `nan_guard` exclusively to the float conversion path *before* integer `select` so negative `SINT` bit patterns (e.g., `-1 = 0xFFFF_FFFF`) are never misclassified as float NaNs and zeroed.
   - Bumped `STRIDE_ABI_VERSION` to **`3`** so disk DXIL/PSO caches automatically invalidate older ABI v2 translations.
6. **Safe Wave32 Dead-Edge Guard Fix (`crates/victory-shader/src/resource.rs`)**
   - Updated `Tracer::at` from block index to `Site = (block, inst)` and fed per-instruction `lanes.guards[at.0][at.1]` into `Tracer::descriptor()` and `Tracer::live()`.
   - Recovered `alphaResolve:CS_AlphTransmissionPrefilterMip` (`#2da4beb386509b77`) on Wave32 **without** risky `VICTORY_WAVE_WIDE` loop widening.

### 2. Verification & Live Run Telemetry (`arc_a580_20261128_042325.log`)

| Check | Result |
| :--- | :--- |
| `cargo clippy -p victory-shader -p victory-gpu --all-targets -- -D warnings` | **PASSED** (0 warnings) |
| `cargo clippy -p victory-gpu --features "diagnostics,xess" --all-targets -- -D warnings` | **PASSED** (0 warnings) |
| `cargo test -p victory-shader --lib` | **240 passed**, 0 failed, 3 ignored |
| `cargo test -p victory-gpu --lib --features xess -- --test-threads=1` | **186 passed**, 0 failed, 1 ignored |
| `victory translate --validate --list` (full ~26.5k shader pack, DXC 1.9) | **0 new regressions**; `CS_AlphTransmissionPrefilterMip` (`#2da4beb386509b77`) **validated** |

#### Live Run Comparison on Intel Arc A580 8 GB (Series S 720p + XeSS-SR XMX + XeLL)

| Metric | Pre-Fix (`035425.log`) | Post-Fix (`042325.log`) | Notes |
| :--- | :--- | :--- | :--- |
| Stability / TDRs | 0 TDR | **0 TDR / 0 crashes** | Stable sustained 3D gameplay rendering |
| `0x80070057` refused pipelines | 32 | **31** | `CS_AlphTransmissionPrefilterMip` compiled & ran at frame 1304 |
| `shadow::exact` (`VICTORY_VIEW_BYTES`) | `30,441 asked / 4,414 made` | **`7.3 asked / 2.7 made`** (`241 kept`) | Regression completely eliminated |
| `sync_heaps` (`VICTORY_HEAP_SYNC`) | `265 ms` (`85.5k` waited) | **`69.2 ms`** (`13.4k` waited, `115.9k` left to draws) | Still a primary CPU optimization target |
| `heap_buffers` pass | `314 ms` | **`46.1 ms`** | 6.8x faster via `copied_tabled()` skip |
| Frame rate / frame time | — | **2.6–2.8 fps** (`359–379 ms/frame`, `6,061–6,077 draws/frame`) | `109.1 ms` prepare (`50.1 ms` copies `106.4 MB`, `2.4 ms` textures `4.9 MB`), `139.9 ms` GPU, `30.5 ms` readback (`27.8 MB`) |
| Bindless texture uploads | — | **`32,302` uploaded (`2,115 MB`)**, `22,004` queued | Textures load steadily without disappearing; slow under 8 GB VRAM cap |
| Visual state | Missing props/clothing, spiking triangles | **Walls/ceiling/doors/exterior intact, outfits intact, zero spiking triangles** | Remaining: low FPS, slow texture streaming, dark shadowed areas (no RT/BVH) |

---

## Phase 1 (P0) — Windows 10 Agility SDK, DXC 1.8/1.9, 1M Heap Clamp & Intel IGC Correctness

**Date:** 2026-11-26  
**Status:** Completed and verified on Intel Arc A580 (`32.0.101.9175`), Windows 10 `10.0.19045`, Agility SDK `1.620.2`, DXC `1.9.2609.5`.

### Key Changes
1. **Explicit Agility SDK Initialization on Windows 10 (`crates/victory-gpu/src/agility.rs`, `host.rs`, `pipeline/host.rs`, `crates/victory-shader/src/emit/host.rs`)**
   - Initializes `ID3D12DeviceFactory` via `D3D12GetInterface(CLSID_D3D12SDKConfiguration)` -> `ID3D12SDKConfiguration1::CreateDeviceFactory` (cached via `OnceLock`), auto-detecting `D3D12SDKVersion` from `D3D12Core.dll`.
   - Routes Debug Layer / GBV / DRED via `factory.GetConfigurationInterface` and versioned root-signature serialization via `ID3D12DeviceConfiguration::SerializeVersionedRootSignature`, fixing `0x80070057` on Win10 system `d3d12.dll` for SM 6.6 `0xc01` directly indexed heap flags.
2. **Modern DXC 1.8 / 1.9 Enforcement (`crates/victory-shader/src/emit/validator.rs`)**
   - Prioritizes bundled `dxil.dll` + `dxcompiler.dll`, checks `IDxcVersionInfo::GetVersion() >= 1.8`, and rejects legacy Windows 10 SDK DXC 1.7 with diagnostics.
3. **1,000,000 Descriptor Heap Clamp & Synchronized Metadata (`descriptor/host.rs`, `emit/shader.rs`, `shader_cache.rs`, `pipeline/library.rs`)**
   - Probes `HEAP_VIEWS`, falls back to `PORTABLE_VIEWS = 1_000_000` (`set_view_heap_limit(999_999)`), clamps `strides` and shader indices via `emit::indexed_slots()`, and includes `host_settings()` in disk shader and pipeline cache keys.
4. **Intel IGC (Xe-HPG) Shader Correctness (`emit/lower.rs`, `emit/bitcode.rs`, `emit/mod.rs`)**
   - **IGC `dot4AddPacked` constant-folding workaround:** scalar expansion for compile-time constant multiplicands (`known_i32` / `eval_u32`) while keeping dynamic inputs on SM 6.4 `@dx.op.dot4AddPacked`.
   - **Bitwise `v_med3` NaN guard:** integer `select` on `as_int(...)` prior to `as_float()` prevents IGC from mis-folding into `FMNMX`.
   - **Wave32 `lane_bit` / `console_lane` audit** and **`OPTIONS3::BarycentricsSupported == false` fallback** (strips `SV_Barycentrics` and switches to fallback interpolation).
   - **`DoublePrecisionFloatShaderOps` (`supports_f64`) probe** for cards without hardware FP64.
5. **Upload Alignment & Texture Format Promotion (`list.rs`, `host.rs`, `resource.rs`)**
   - Strict power-of-two alignment checks in `allocate_upload`, 512-byte host buffer size alignment, cached `D3D12_FEATURE_DATA_FORMAT_SUPPORT`, and RTV/UAV format promotion preserving typeless `RTV | UAV`.

---

## Phase 2 (P1) — `WaveLaneCountMin/Max` (`8..32`), SIMD16/SIMD8 Unlock, `VICTORY_SHADER_OPT=127` & `ExecuteIndirect` Compaction

**Date:** 2026-11-27  
**Status:** Completed and verified (`231` shader tests, `134` GPU tests).

### Key Changes
1. **SIMD16/SIMD8 Unlock (`emit/lower.rs`, `emit/shader.rs`, `emit/wave.rs`, `host.rs`)**
   - Probes `WaveLaneCountMin/Max` (`8..32` on Arc A580) and performs RPO static analysis (`analyze_wave_requirements`) plus post-optimization pruning (`optimise_module`) to omit `[WaveSize(32)]` on compute shaders without cross-lane wave intrinsics, wave masks, or fixed-wave LDS assumptions — reducing GRF register spilling into Xe-HPG's 8 MB L2 cache.
   - Fixed untracked 64-bit scalar masks in `v_cndmask_b32` (`lane_bit` audit) and added `VICTORY_WAVE_SIZE_MODE=auto|force32|legacy`.
2. **Wide Vector Load Coalescing (`emit/bitcode/opt.rs`, `emit/lower.rs`)**
   - Added opt-in `VICTORY_SHADER_OPT=127` (`opt::WIDE = 64`) coalescing scalar `s_buffer_load_dwordx2..x16` into 4-component `rawBufferLoad.f32`, keyed cleanly in `shader_cache`.
3. **GPU Indirect Draw Compaction & Batching (`crates/victory-gpu/src/indirect.rs`, `indirect/batch.rs`, `draw.rs`)**
   - Added per-list `CompactionScratch` stripping `instanceCount == 0` / `vertexCount == 0` / `groupCount == 0` records while preserving strict draw order (`<= 4096` single-pass compute; `> 4096` 3-pass prefix-sum scatter), plus `CS_BatchCompact` (up to 256 single-record indirects/pass) and split `0/1` dispatch counters.
   - Controlled via `VICTORY_INDIRECT_COMPACT=1|0` and `VICTORY_INDIRECT_BATCH=1|0|2`.

---

## Phase 3 (P2/P3) — 8 GB VRAM `pareto-residency`, Mip Clamping, `D32` Demotion, RAM Leak Fix, `igdext64.dll` Loader & ULC Preservation

**Date:** 2026-11-27  
**Status:** Completed and verified (`151` GPU tests + live `igdext64.dll` ReBAR test on Arc A580).

### Key Changes
1. **8 GB VRAM Budget & 16 MiB Placed Pools (`residency.rs`, `pool.rs`, `resource.rs`, `shadow.rs`, `texture.rs`)**
   - Calibrated local VRAM soft/hard limits for 8 GB GPUs (`6.6 / 7.0 GiB`, clamped to `dxgi_budget - 256 MiB`, overridable via `VICTORY_VRAM_CEILING_MB`), OS RAM/commit hysteresis, speculative prefetch caps, 500 ms `E_OUTOFMEMORY` backoff, and 16 MiB `CreatePlacedResource` texture & staging pools.
2. **Mip Clamping, Stencil-Unused `D32_FLOAT` Demotion & System RAM Leak Fix**
   - `VICTORY_TEXTURE_DROP_MIPS` + `VICTORY_TEXTURE_MAX_DIM=1024` preserves native resolution on textures `<= 1024x1024` and drops top mips on `2048`/`4096` textures (skipping mipless / UI textures).
   - `VICTORY_DEPTH_DROP_STENCIL=auto` demotes stencil-unused non-UAV depth textures to `D32_FLOAT` with lazy `"d32"` PSO variants and automatic promotion on stencil access.
   - Fixed host RAM growth (`HostHeap::release()` clears `kept` outside mutex and retires COM refs; immediate `Detached::release_tables()`; `descriptor::purge_stale_views()`, `Spans::sizes` cap, `resource::purge_stale_placed()`).
3. **Dynamic Intel `igdext64.dll` Loader (`igdext.rs`)**
   - Dynamically locates `igdext64.dll` from Intel's DriverStore (never redistributed), probes `OPTIONS16::GPUUploadHeapSupported` (`false` on Win10), verifies ReBAR via `_INTC_D3D12_QueryCpuVisibleVidmem`, and enforces compile-time write-only access (`WriteOnlyMappedBuffer`).
   - Verified MSVC x64 struct ABI (`IntcD3d12ResourceDesc0002`, `sizeof == 32`, `ResourceFlagCpuVisibleVideoMemory` at offset `24`): live Arc A580 test confirmed `dxgi_local = +16 MiB, dxgi_nonlocal = +0 MiB`. *(Note: currently disabled by default in `launch_arc_a580.cmd` pending investigation of a driver `0xc0000005` during full title runs.)*
4. **ULC Fast-Clear & `STATE_COMMON` Reduction (`host.rs`, `list.rs`, `resource.rs`, `draw.rs`, `indirect.rs`, `ffx/rgb9e5.rs`)**
   - Synthesizes `OptimizedClearValue` for non-typeless RT/DS (Reverse-Z `0.0`), tracks placed/aliased initialization, batches RT/DS barriers at Render Pass boundaries, and eliminates redundant `-> D3D12_RESOURCE_STATE_COMMON` transitions respecting D3D12 state decay rules.

---

## Phase 4 (P3) — `igdext64.dll` Cached Blobs, World-Entry Anti-TDR Single-Submit & Intel XeSS 2 (`--features xess`)

**Date:** 2026-11-27  
**Status:** Completed and verified (`168` GPU tests with `diagnostics,xess` + live `igdext64.dll` hardware test on Arc A580).

### Key Changes
1. **Per-PSO Atomic Disk Cache (`pipeline/blob_cache.rs`, `igdext.rs`, `pipeline/host.rs`)**
   - Sharded 256-directory `.pso` storage backed by `_INTC_D3D12_GetCachedBlob`, atomic temp-file + rename writes, 48-byte `VIPSOB01` BLAKE3 headers, full Phase 1–5 cache discriminators, async Stage-2 harvesting during gameplay (`VICTORY_INTEL_BLOB_STAGE2=async`), and synchronous `WAIT_FOR_READY` during `--prebuild`. Eliminates the ~1.35 GB monolithic `host-pipelines.bin` working set.
2. **DRED + Windows TDR Audit + World-Entry Single-Submit (`tdr.rs`, `host.rs`, `queue.rs`, `pipeline/make.rs`)**
   - Logs Windows `TdrLevel`/`TdrDelay`/`TdrDdiDelay` on startup; activates DRED + optional Intel Breadcrumbs prior to device creation.
   - `world_single_submit_active()` (`VICTORY_WORLD_SINGLE_SUBMIT=auto`) submits non-empty command lists individually during shader-warm bursts and initial 3D world frames to prevent 2-second Windows TDRs, returning to normal batching afterwards.
3. **Optional Intel XeSS 2 Module (`--features xess`, `crates/victory-gpu/src/xess/`)**
   - Dynamically loads `libxess.dll`, `libxell.dll`, and optional `libxess_fg.dll` via `AddDllDirectory` + `LoadLibraryExW` (cleanly falls back when DLLs are absent).
   - **XeSS-SR (XMX):** intercepts `amd_fidelityfx_upscaler_xbox.dll` (`ffxCreateContext`/`Destroy`/`Configure`/`Query`/`Dispatch`), maps Reverse-Z/HDR/MV flags, handles RGB9E5 packing, and supplies Halton jitter offsets. Confirmed live on Arc A580 (`render=[1280,720] -> upscale=[1920,1080], xmx_hw=true, result=0`).
   - **XeLL:** independent low-latency sleep & 6 required frame markers (automatically bypassed on 30 fps intro/menus).
   - **XeSS-FG (opt-in `VICTORY_XESS_FG=1`, default `0`):** strictly capped to 1:1 (`MAX_INTERPOLATED_FRAMES_1_TO_1 = 1`, no MFG x2).

---

## P0 Live Bring-Up Hotfixes (2026-11-27 to 2026-11-28)

Summary of the 6 major root-cause fixes that took Intel Arc A580 from early crashes to sustained TDR-free 3D rendering:

1. **Title Root Signature Routing via Agility SDK (`agility.rs`, `root.rs`):** Routed `d3d12_xs!D3D12Serialize*RootSignature` through Agility SDK `ID3D12DeviceConfiguration`, eliminating `frame=32` `0xc0000005` crash when Win10 system `d3d12.dll` rejected SM 6.6 `0x0401`/`0x0c00` bindless flags.
2. **Retail 72-Byte `PresentX` Plane, Intel IGC Guards & `rpcrt4` HLE (`queue.rs`, `host.rs`, `pipeline/make.rs`, `victory-hle/src/modules/rpcrt4.rs`):** Expanded `PresentX` `Plane` from 48 B to retail 72 B (fixed black menus); disabled D3D12 background shader work on Intel (`VICTORY_D3D12_BACKGROUND=0`); serialized IGC compiles via `IGC_LOCK`; added `VICTORY_SKIP_TILED_SHADOWS`, `VICTORY_SKIP_RT_WITHOUT_BVH`, 18 s pre-watchdog hang dump, and `UuidCreate` HLE.
3. **`CopyResource` Plane-Mismatch Crash & `Present` Drop Fix (`list.rs`, `host.rs`):** Guarded `CopyResource`/`CopyTextureRegion`/`ResolveSubresource` against mismatched `R32G8X24_TYPELESS` vs `D32_FLOAT` plane counts (fixed `igd12um64xeh.dll+0x1dbfe0` crash); removed `list.untouched()` skip in `Host::submit` that dropped `Present` composition lists under `single_submit`.
4. **Unfilled `0xFFFFFFFF` Indirect Slots & Video Playback Smoothness (`indirect.rs`, `indirect/batch.rs`, `texture.rs`, `xess/xell.rs`):** Unconditionally rejected unfilled `0xFFFFFFFF` indirect mesh/draw records (previously clamped to `DispatchMesh(65535,1,1)` -> GPU hang); ported `movie_plane()` + `hot_textures()` (`HOT_FRAMES = 64`) and separated `sim_frame`/`render_frame` in `XeLL` to fix intro/menu frame doubling.
5. **Compute/Pixel Shader Hang & Deadlock Fixes (`emit/lower.rs`, `emit/bitcode.rs`, `host.rs`, `descriptor/host.rs`, `prebuild.rs`, `scripts/prebuild_shards.ps1`):**
   - Added 2048-slot sampler heap (`umin(index, 2047)`), `host_blend` for integer RTVs, `CreateCommandSignature` outside mutex, `CopyTextureRegion` cross-format guards, `STRIDE_CBV`, 4-shard `--prebuild` + 90 s IGC watchdog (`warm-bad.txt`), and release `WriteBufferImmediate` live GPU breadcrumbs (`LiveBreadcrumb`).
   - Fixed strict post-dominance barrier placement in divergent `do-while` loops (`lane_regions`), added RDNA2-faithful LDS OOB bounds checks (`program_lds_dwords`), eliminated `abort_block` barrier deadlocks on latch loop iteration caps (via Cooper–Harvey–Kennedy `idom`), added shared nested pixel loop budget (`VICTORY_PIXEL_LOOP_BUDGET=256`), switched pixel `WaveActive*` helper-lane handling to reduction identities (eliminating non-uniform `createHandleFromHeap`), and lowered quad swizzles (`ds_swizzle_b32` & DPP) to native `quadReadLaneAt`/`quadOp` (eliminating hidden IGC waterfall hangs on helper lanes).
6. **Intel Xe-HPG Blitter Hang Workaround (`CS_AliasRead`, `crates/victory-gpu/src/texture.rs`, `draw.rs`):**
   - Live breadcrumbs + D3D12 Debug Layer (0 validation errors) isolated the final 3D-entry TDR to `CopyTextureRegion(DEFAULT buffer <- 1024x1024 R32_UINT UAV texture)` inside `texture::alias()` (`R32_UINT -> R9G9B9E5_SHAREDEXP`).
   - Replaced Copy #1 with bit-exact `CS_AliasRead` (`VICTORY_ALIAS_COMPUTE=1`) and split `State::bind()` into Phase A (preparation + `forget_host` if compute ran) and Phase B (host pipeline/root binding). Verified with 2 permanent GPU tests (`0` Debug Layer messages) and a 7.5-minute live 3D run with **0 TDRs**.
