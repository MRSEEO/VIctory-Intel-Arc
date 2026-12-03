# Roadmap & Known Issues — Intel Arc A580 8 GB (Windows 10 + Agility SDK)

**Last updated:** 2026-12-03 (`75aa418` / `arc_a580_20261203_175331.log`)  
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
- [x] **Automated Test Suite & Asset Policy:** On `75aa418` (`perf/neon-draw-encode-memo-and-dyn`), Clippy (`--locked --all-targets -- -D warnings`, default & `xess,diagnostics`) passed with 0 warnings; `victory-shader --lib` passed (`258+`), `victory-gpu --lib` passed `360/361` (1 ignored, 1 pre-existing `igdext` host-memory assertion), release `--features xess` builds cleanly, and `cargo xtask policy` enforces Rule #1 zero-asset hygiene.
- [x] **DONE — Priority 1 (CPU/GPU Host Hot-Path & Visual Coherence):** Completed `host/aside` R2 descriptor sweep, `VICTORY_TABLE_MEMO=1` + `host/place` + `host/card_steps` + `host/send` optimizations, `buffer_barriers` coalescing (`~24.4k -> ~315` emitted/f), `reaper` background offloading, `GetWriteWatch` guard fast-paths (`0` failed calls), `VICTORY_RENDER_PASS=0` watchdog fix, `VICTORY_EMPTY_CONSTANTS=null` black-terrain-tile fix, and `Batch E-2` compute passes (cutscenes reached **12.0–13.6 fps**, heavy outdoor/boat scene reached stable **6.5–6.9 fps** at `0` TDRs in `175331.log`).
- [x] **DONE — Priority 2 (8 GB VRAM Streaming, Tiled Mips, UAVs & Precompiled PSOs):** Implemented `tiles.rs` levels-on-demand (`VICTORY_LEVELS_MIN_KB=256`), physical VRAM R1 drain (`pool.rs`/`residency.rs`), `texture/ahead` COPY-queue first uploads + `VICTORY_TEXTURE_BUDGET_MB=3200` starvation fix (eliminated cutscene texture blinking; `DXGI Dedicated 6.3–6.6 / ~7.0 GiB`, `Shared 3.5–3.9 GiB`), placed 2D/3D texture UAV mirroring (`PR #2`), and `0x1c8`/`0x218` precompiled PSOs (`75aa418`, matching warm visuals & `0` pending).
- [x] **DONE — Priority 3 (`igdext64.dll` Triage):** `_INTC_D3D12_GetCachedBlob` works cleanly ON by default; `Auto` breadcrumbs guarded (`BreadcrumbsMode::Auto => false`); `VICTORY_CPU_VISIBLE_VRAM_MB=128` live-tested (`155216.log`: inflated `Shared` `3.85->4.58 GiB` and corrupted streamed textures) -> **abandoned (`=0` permanent)**; `VICTORY_INTEL_THROTTLE=0` kept off.

---

## Open Issues & Priority Work (Contributions / PRs Welcome!)

### Priority 1 — Further Frame Rate Optimization (Outdoor/Boat Scene & Host CPU)

Current live Series S (`launch_arc_a580.cmd` + XeSS Performance, `arc_a580_20261203_175331.log`): **12.0–13.6 fps** (`73–84 ms/frame`) in cutscenes and **6.5–6.9 fps** (`145–154 ms/frame`, `3.5k–3.9k` draws) in the heavy outdoor/boat scene (`0` TDRs). Remaining hotspots to push outdoor >10 fps:

- [ ] **Optimize remaining heavy compute kernels on DG2:**
  - `5dc3b25986622949` (water compute: up to **`38.5–40.6 ms`** in the heavy boat scene `F#3540`), `915ed81ea580a276` (`6.4–8.3 ms`), `87df99711607dd60` (`6.9 ms`), and `0a5ecfee6b79e13b` (`6.0–20.0 ms`).
- [ ] **Remaining host CPU & dynamic slot tuning:**
  - Further trim `draw_encode(thr)` / `submit_prep` per-frame work and monitor `dynamic descriptor slots` headroom under 1M-capped heaps (`145k/262k` free in `175331.log`).

### Priority 2 — Remaining Refused Pipelines (`0x80070057`) & Quarantined Shaders (`warm-bad.txt`)
See [docs/ARC_A580_SHADER_PLAN.md](ARC_A580_SHADER_PLAN.md) for exact hashes and root causes:
- [ ] **25 pipelines requiring `AtomicInt64OnTypedResourceSupported`** (24 `PS_*AlphaPrepass*`/`PS_WindshieldWiperMask` mesh pairs + `CS_VisHair` `#b6df66af105d8b2d`): evaluate raw-buffer / 32-bit split emulation on Xe-HPG.
- [ ] **4 Wave64 LDS compute shaders & 2 FP64 water compute shaders**: safe Wave32 lowering without `VICTORY_WAVE_WIDE` + paired-FP32 emulation for hardware without FP64.
- [ ] **5 `warm-bad.txt` compute shaders + `CS_ShadowRenderTiled`**: DXIL size/`phi` reduction and SIMD16/8 unlocking so Intel IGC compiles them in `< 5 s`.

### Priority 3 — Multi-GPU Testing & Ray Tracing / BVH (Future)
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
