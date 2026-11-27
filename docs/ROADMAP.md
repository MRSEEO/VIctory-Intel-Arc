# Roadmap & Known Issues — Intel Arc A580 8 GB (Windows 10 + Agility SDK)

**Last updated:** 2026-11-28  
**Full engineering log:** [docs/ARC_A580_PORT_LOG.md](ARC_A580_PORT_LOG.md) · **Shader recovery details:** [docs/ARC_A580_SHADER_PLAN.md](ARC_A580_SHADER_PLAN.md)

---

## Completed & Verified (Passing on Intel Arc A580 8 GB, Win10 19045)

- [x] **Windows 10 Agility SDK 1.620 + DXC 1.8/1.9 + Intel XeSS 2 SDK:** Explicit `ID3D12SDKConfiguration1::CreateDeviceFactory`, title + host SM 6.6 root-signature serialization via `ID3D12DeviceConfiguration`, modern DXC version gate, dynamic `igdext64.dll` / `libxess.dll` / `libxell.dll` loading.
- [x] **1M Descriptor Heap & 2048 Sampler Heap:** Clamped CBV/SRV/UAV heap (`1,000,000`), synchronized `strides` (`STRIDE_CBV = u32::MAX`, `VIEW_INTEGER | VIEW_SIGNED`, `SLOT_TABLE_STRIDES = 252`), 2048-slot sampler heap matching `umin(index, 2047)`.
- [x] **Intel IGC Shader Correctness:** Constant-folding `dot4AddPacked` scalar workaround, bitwise `v_med3` NaN guard, `BarycentricsSupported=false` fallback, `WaveLaneCountMin/Max` (`8..32`) probing & SIMD16/8 unlock, 64-bit `EXEC` / `lane_bit` audit, `helper_own()` reduction identity, quad swizzle intrinsics (`quadReadLaneAt`/`quadOp`), strict post-dominance loop barriers, LDS OOB bounds checks, latch loop exit without `abort_block` barrier deadlock, shared nested pixel loop budget (`VICTORY_PIXEL_LOOP_BUDGET=256`).
- [x] **Zero-TDR 3D Rendering:** Eliminated all startup/3D-entry crashes and TDRs (`PresentX` 72 B retail plane, `CopyResource` plane-mismatch guard, `CopyTextureRegion` cross-format routing, unfilled `0xFFFFFFFF` indirect rejection, `CS_AliasRead` workaround for Intel Xe-HPG `1024x1024 R32_UINT` blitter hang, `world_single_submit` anti-TDR state machine, `LiveBreadcrumb` `WriteBufferImmediate` + DRED).
- [x] **3D Visual Coherence & Stability:**
  - Safe bindless texture eviction + requeue (active scene textures no longer permanently drop to null).
  - `shadow::exact` + `view_home` (`VICTORY_VIEW_BYTES=1`) restoring walls, ceilings, floors, and static room geometry.
  - `VICTORY_HEAP_SYNC=1` + `slot_tabled()` + `copied_tabled()` skip (raw-copied descriptor heap sync without regression).
  - `VICTORY_VIEW_GUARD=1` cross-view physical-page write guards (streamed props and character clothing stay intact).
  - `d16` integer typed buffer support (`STRIDE_ABI_VERSION=3`, eliminating spiking/jumping triangles and mesh deformation).
  - Wave32 `resource.rs` `lanes.guards` fix recovering `CS_AlphTransmissionPrefilterMip` (`#2da4beb386509b77`).
- [x] **Live Upscaling & Sharded Pre-build:** Working Intel **XeSS-SR (XMX) + XeLL** (`--features xess`), per-PSO atomic `.pso` cache (`Get Cached Blob`), 4-shard `--prebuild` / `--prebuild-fast` with 90 s IGC watchdog (`warm-bad.txt`), and opt-in pre-world Bink intro skip (`VICTORY_SKIP_INTRO=1`).
- [x] **Automated Test Suite & Asset Policy:** `240` `victory-shader` tests + `186` `victory-gpu` tests passing on live Intel Arc A580 hardware, `0` clippy warnings, strict Rule #1 zero-asset policy (`cargo xtask policy`).

---

## Open Issues & Priority Work (Contributions / PRs Welcome!)

### Priority 1 — Frame Rate & CPU/GPU Bottlenecks (Currently ~2.6–2.8 fps / 359 ms/frame on Arc A580)
Latest breakdown (`arc_a580_20261128_042325.log`, 6,061 draws/frame):
- `139.9 ms` GPU time
- `109.1 ms` CPU prepare (`50.1 ms` buffer copies `106.4 MB`, `2.4 ms` textures `4.9 MB`)
- `69.2 ms` `sync_heaps` (`1,112` changed heap pages, `69.5 MB` scanned/frame)
- `46.1 ms` `heap_buffers` pass
- `30.5 ms` GPU readback (`27.8 MB/frame`)

**Tasks:**
- [ ] **Optimize `sync_heaps` (`69 ms/frame`) and `heap_buffers` (`46 ms/frame`):**
  - Port parallel / multi-threaded slot mirroring (`land::each_view`) and list-level view caching (`make_listed` / `list_views`) for descriptor tables.
  - Reduce redundant page scans in `descriptor::sync_heaps` (skip known draw-table page ranges faster; avoid re-mirroring unchanged words).
- [ ] **Reduce CPU->GPU copy overhead (`50 ms / 106 MB/frame`) & readback (`30.5 ms / 27.8 MB/frame`):**
  - Evaluate `VICTORY_CARD_REHASH_RUNS=1`, `VICTORY_JOIN_COPIES=1`, and `VICTORY_LATE_WAIT=1..3` stability/FPS trade-offs on Arc A580.
  - Port lightweight GPU span profiler (`VICTORY_CARD_SPANS=1`) and async timestamp Top-10 PSO profiler (`VICTORY_PROFILE=1`) to pinpoint the `140 ms` GPU hotspots.
- [ ] **A/B Performance Tuning:**
  - Benchmark `VICTORY_D3D12_DRED=0` + `VICTORY_DRED_MARKERS=0` (currently ON by default in `launch_arc_a580.cmd` for crash telemetry).
  - Benchmark `VICTORY_SHADER_OPT=127` (wide vector loads), `VICTORY_PORT_CBV=2` (1M-heap-safe mode), `VICTORY_XESS_QUALITY=balanced|performance`, and opt-in 1:1 `VICTORY_XESS_FG=1`.

### Priority 2 — Faster Bindless Texture Streaming & Lighting on 8 GB VRAM
- [ ] **Accelerate bindless texture streaming under 8 GB VRAM pressure:**
  - Textures stream in reliably now (`32,302` uploaded, `22,004` queued), but initial convergence is slow and some clothing/surface patches remain low-mip for several seconds.
  - Investigate background copy-queue uploads (`VICTORY_UPLOAD_AHEAD`) and smarter priority/eviction heuristics under the `6.6 / 7.0 GiB` ceiling.
- [ ] **Interior / Indirect Lighting:**
  - Port `placed unordered texture view` mirroring (including `dimension=3` 3D volume textures) to fix `WARN placed unordered texture view not mirrored` and improve dark shadowed faces/interiors without relying solely on `VICTORY_AMBIENT`.
- [ ] **1M Descriptor Heap Dynamic Slot Pressure in Open World:**
  - Monitor `no free dynamic descriptor slots` during long open-world traversal and evaluate rebalancing `VICTORY_DYNAMIC_SLOTS` if dynamic allocations saturate on 1M-capped heaps.

### Priority 3 — Fix Intel `igdext64.dll` Driver `0xc0000005` for Disabled Extensions
Three `igdext64.dll` extensions pass isolated unit tests on Arc A580 but hit an access violation (`0xc0000005`) inside Intel's extension DLL during full title runs and are currently defaulted to `0` in `launch_arc_a580.cmd`:
- [ ] **`VICTORY_CPU_VISIBLE_VRAM_MB`** (`_INTC_D3D12_CreateCommittedResource1` CPU-Visible VRAM over ReBAR)
- [ ] **`VICTORY_INTEL_THROTTLE`** (`_INTC_D3D12_CreateCommandQueue` `MAX_PERFORMANCE = 255`)
- [ ] **`VICTORY_INTEL_BREADCRUMBS`** (`_INTC_EnableGpuCrashDumps` / `_INTC_D3D12_SetEventMarker`)

*(Note: `_INTC_D3D12_GetCachedBlob` works cleanly and is ON by default.)*

### Priority 4 — Remaining 31 Refused `0x80070057` Pipelines & Quarantined Shaders
See [docs/ARC_A580_SHADER_PLAN.md](ARC_A580_SHADER_PLAN.md) for exact hashes and root causes:
- [ ] **25 pipelines requiring `AtomicInt64OnTypedResourceSupported`** (24 `PS_*AlphaPrepass*`/`PS_WindshieldWiperMask` mesh pairs + `CS_VisHair` `#b6df66af105d8b2d`): evaluate raw-buffer / 32-bit split emulation on Xe-HPG.
- [ ] **4 Wave64 LDS compute shaders & 2 FP64 water compute shaders**: safe Wave32 lowering without `VICTORY_WAVE_WIDE` + paired-FP32 emulation for hardware without FP64.
- [ ] **5 `warm-bad.txt` compute shaders + `CS_ShadowRenderTiled`**: DXIL size/`phi` reduction and SIMD16/8 unlocking so Intel IGC compiles them in `< 5 s`.

### Priority 5 — Multi-GPU Testing & Ray Tracing / BVH (Future)
- [ ] **Community Hardware Matrix:** Collect reports on Intel Arc A380 / A750 / A770, Battlemage B570 / B580 (where FP64 / SER / OMM / cache sizes differ), Intel Arc iGPUs (Meteor Lake / Lunar Lake), NVIDIA, and AMD on Windows 10 & 11.
- [ ] **Ray Tracing / BVH (`VICTORY_BVH_BUILDER=1`):** Re-enable incrementally only after VRAM headroom (`<= 7.2 GB`) and baseline FPS targets are met, maintaining strict Xe-HPG RTU/SLM L1 isolation (no `groupshared` in `RayQuery` kernels, `MaxRecursionDepth = 1`).

---

## Mandatory Verification Checklist for Pull Requests

```powershell
cargo xtask policy
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
cargo test -p victory-shader --lib
cargo test -p victory-gpu --lib --features xess -- --test-threads=1
cargo test --workspace --locked
cargo build --release -p victory --features xess
```
