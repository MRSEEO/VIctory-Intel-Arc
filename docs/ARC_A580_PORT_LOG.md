# Intel Arc A580 8 GB + Windows 10 — Engineering Port & Run Log

**Target Hardware & OS:** Intel Arc A580 8 GB (Xe-HPG / Alchemist ACM-G10, `VEN_8086&DEV_56A2`, driver `32.0.101.9175`) on Windows 10 x64 (`10.0.19045`) with **DirectX 12 Agility SDK 1.620.2**, **DXC 1.9.2609.5**, and **Intel XeSS 2 SDK** (optional `--features xess`).  
**Workload Profile:** Heavy Xbox Series X|S (Scarlett / D3D12.X / RDNA2) titles (~26,700 shaders, Series S 720p + upscaler profile).  
**Related Docs:** [Roadmap & Open Issues](ROADMAP.md) · [Shader Recovery Plan](ARC_A580_SHADER_PLAN.md) · [Setup Guide](GUIDE.md)  
*(Historical entries prior to 2026-12-03 EOD refer to `launch_arc_a580_mystery.cmd`, now renamed to [`launch_arc_a580.cmd`](../launch_arc_a580.cmd).)*

---

## 2026-12-01 — 8×8 Shadow-Cube Root Cause (`5cf00dc39042edaf`) & Stage 1–2 Recovery

### 1. Root Cause & Fix of the 8×8 Lighting Cube Grid (Stage 2 — Live-Verified)

- **Culprit shader:** **`5cf00dc39042edaf`** (`shadowmask:CS_GenerateShadowMasks_Checkerboard_NoHair`, 23,140 B, native Wave32 `[numthreads(4, 8, 1)]`).
- **Live bisection on Intel Arc A580:**
  1. Skipping all 5 `sr_denoising` compute shaders (`035000.log`) and running `d3e5b737ea7cc150, 71883e40620a567a` in `VICTORY_WAVE_WIDE` (`034250.log`, `d3e5b737` took 50–82 ms GPU) kept the cubes → ruled out `sr_denoising` and W64→W32 `APPROXIMATE` lighting.
  2. Skipping `11eeb27c2d15980d, d3e5b737ea7cc150` while keeping `f0c91b4d2578f5bf` (`CS_GenerateMaterialMasks`) on (`035747.log`) removed the cubes along with local lights → ruled out `f0c91b4d2578f5bf`.
  3. Skipping all 5 `shadowmask` compute shaders (`040747.log`: `0a5ecfee6b79e13b`, `5cf00dc39042edaf`, `559d9f0184e15fe3`, `0ea6fac38d096770`, `307e048e4cdd99d4`) eliminated the cubes completely (scene dark because shadow mask stayed `0`).
  4. Skipping `559d9f0184e15fe3, 0a5ecfee6b79e13b` (`041403.log`) kept lights on and cubes present.
  5. Skipping `0ea6fac38d096770, 307e048e4cdd99d4` (`094608.log`) kept lights on and cubes present → uniquely isolated **`5cf00dc39042edaf`**.
- **Exact mechanism (reproduced on live Arc A580 hardware):**
  - Inside `5cf00dc39042edaf`, lane 0 (`tid.x == 0 && tid.y == 0`) allocates a per-pixel shadow tile and writes `256 + tile_idx` to `LDS[0]` (`007b60: ds_write_b32`) inside a divergent `if (lane == 0)` branch, followed by `s_waitcnt lgkmcnt(0)`. After reconvergence, all 32 lanes read `LDS[0]` (`007c38: ds_read_b32`) with **no `s_barrier`**, relying on RDNA2 Wave32 lockstep.
  - Because `split_lds` only ran for Wave64 groups `> 32`, `victory-shader` emitted zero `dx.op.barrier` in native Wave32 shaders. Under DXIL/Intel IGC (LLVM `LoadPRE` across lane branches / async Xe-HPG SLM writes), our live Arc A580 GPU probe reproduced `[333, 0, 0, ..., 0]` — only lane 0 saw `LDS[0] >= 256` and wrote its 2 pixels in the corner of every 8×8 tile, while lanes `1..31` read `0 < 256` and skipped the other 62 pixels.
- **Changes implemented:**
  - `crates/victory-shader/src/emit/lower.rs`: added CFG reachability analysis `has_unbarriered_lds_rw` + `intra_wave_lds` TGSM memory fences (`dx.op.barrier(80, 8)` = `GroupMemoryBarrier()`, no threadgroup execution sync so zero deadlock risk) with per-block deduplication (`LdsFenceState`), and pinned `[WaveSize(32)]` for Wave32 shaders with unbarriered intra-wave LDS.
  - `crates/victory-shader/src/emit/wave64_tests.rs`: added live Arc A580 GPU regression test `unbarriered_wave32_lds_broadcast_works_on_gpu` (single broadcast `[333; 32]` + 4-iteration loop `[406; 32]`; previously `[333, 0, ..., 0]`).
  - `launch_arc_a580_mystery.cmd`: persisted `VICTORY_AMBIENT_MOST=0`.
- **Verification & live run (`arc_a580_20261201_133700.log`):**
  - `cargo clippy --locked -p victory-shader -p victory-gpu --all-features -- -D warnings` (0 warnings), `victory-shader` (242/242), `victory-gpu` (268/268), `cargo build --release --locked -p victory --features xess`, and `victory.exe translate --validate --pipelines` on `5cf00dc39042edaf` and `0ea6fac38d096770` (2/2 validated + PSO created).
  - Live Arc A580 run confirmed **8×8 lighting cubes are completely gone** and room lighting renders smoothly (`F#2400`: `7.2–7.4 fps`, `134.9–139.5 ms`, `CPU 90.0–98.5 ms`).

### 2. Bindless Texture Sweep Starvation & Camera-Rotation Texture Garbage Race (Live-Verified)

- **`texture_sweep` starvation (`17fadfb`, `crates/victory-gpu/src/descriptor/host.rs`):**
  - `TextureQueue::active_len(frame)` previously counted ~6,000 future `TABLED_GRACE` writes (`due = frame + 60`) and post-upload rechecks (`checked.0 != 0`) against `SHORT = 4_000`, keeping `sweep_part`'s `put_back = 0` and leaving `9,916` world textures unmade.
  - Filtered `active_len(frame)` to actively due slots (`checked.0 == 0 && (due <= frame || (looks == 0 && due <= frame + 1))`) and raised `sweep_part` `MOST` from `512` to `2048`. Live run (`arc_a580_20261201_135348.log`) dropped `free_unmade` textures from **9,916 → 27** (`shown=154,872 / 159,531`).
- **Camera-rotation texture garbage flashes (`crates/victory-gpu/src/{resource.rs,texture.rs,list.rs,descriptor.rs,descriptor/host.rs,host.rs,draw.rs}`):**
  - **Root cause:** When turning the camera, GTA VI streams/mip-upgrades `30–169` textures/frame (`25,035` mip-view replacements). Worker threads recording arbitrary command list `#K` queued `CopyTextureRegion` lazily into `#K`'s prelude (`list.defer_texture`), then **immediately** called `host.mirror(index, handle, true)` on the CPU into the live shader-visible `ID3D12DescriptorHeap`. In-flight frames (`VICTORY_LATE_WAIT=3`) and earlier command lists `#0..#(K-1)` sampled newly placed `pool.rs` 16 MiB slices (or uncopied higher mips `0..2` of existing placed textures) before `CopyTextureRegion` executed, flashing raw recycled VRAM garbage for 1 frame.
  - **Architectural fix:**
    1. Added `HostTexture::gpu_mips: AtomicU32` (`u32::MAX` for unuploaded title-filled textures, `0` for GPU-owned RT/DS/UAV) with `mips_ready(wanted_first)` and `note_gpu_uploaded(first)` updated on GPU completion (`finish_textures`), plus `texture::host_written_on(list, dst)` and direct-upload tracking for `alias()` / movie planes / GPU copies.
    2. Hoisted non-aliasing `TextureUpload`s across all lists in a submission into a single submission-head upload prelude (`HostList::upload_prelude`) ahead of list `#0` (when `!split_groups`).
    3. Deferred live bindless SRV publication (`PendingTextureMirror` + `HostHeap::pending_publish` refcounted map + `publish_uploaded_words` without re-queuing `self.textures`) until `FINISHED >= submission` (`finish_textures`), preserving the previous clean lower-mip SRV (or null for brand-new slots) during upload; promoted non-CBV tables with unready title textures (`< 256` slots) to private `fresh` dynamic slots for zero 1-frame lag; switched `MADE_LATE` to `Weak<HostTexture>` to prevent UAF in `make_waiting()`.
  - **Verification & live run (`arc_a580_20261201_142621.log`):**
    - `clippy --all-features -D warnings` (0 warnings), `victory-gpu` (`269/269`, added `pending_publish_tracks_refcounts_cancellation_and_superseding`), `victory-shader` (`242/242`), `release --features xess` built.
    - User confirmed live on Arc A580: **texture garbage flashes during camera rotation completely eliminated** (`F#1740 [60F]`: `154.3 ms / 6.5 fps`, `CPU 116.1 ms + WAIT 6.9 ms`, `GPU 59.6 ms (dxgi_active ~94.4 ms, idle_gap 59.9 ms)`, `buffer_copies 39.6 ms` with `3,043/3,286` failed `GetWriteWatch` calls = `14.2 ms`, `Shared 4,536 MiB`, GPU Top-2 `0709e835` + `e4576c6e` = `18.9 ms / 31.9%`).

### 3. Stage 3 — Wave 1 FPS & Memory Optimization (WriteWatch, `SplitLdsPlan`, Residency Priority & Adaptive Staging)

- **Wave 1a (live-verified in `arc_a580_20261201_145417.log`):**
  1. **Zero failed `GetWriteWatch` calls (`crates/victory-gpu/src/{watch.rs,shadow.rs,host.rs}`):** Added `WatchKind { Kernel, Guard }`, `known_guarded_any`, `writes_guarded_only`, and `WATCHED_GUARD (3)` / `Shadow::kernel_watched()` so guarded physical-view buffers (including the 174 MiB heap) and texture views skip failing `GetWriteWatch` kernel syscalls. Live result: `watch_failed` dropped **`3,043–5,110 / frame` → `0 / 239`**, cutting `write_watch` from **`14.2–24.6 ms` → `2.3–7.2 ms`**.
  2. **Minimal CFG `SplitLdsPlan` & SIMD16 unlock (`crates/victory-shader/src/emit/{lower.rs,wave64_tests.rs}`):** Replaced per-instruction `split_lds` barriers + redundant `lds_meetings` with CFG dataflow (`compute_split_lds_plan`) placing `lds_meeting()` only at actual RAW/WAR/atomic transitions in `all[b]` blocks and hoisting loop-entry barriers out of read-only inner loops; unlocked SIMD16 (`needs_fixed_wave = one_wave_lds && !(split_lds_all.is_some() && group_sync() != 0)`). Added live Arc A580 GPU test `split_lds_matmul_loop_hoists_barriers_unlocks_simd16_and_runs_on_gpu`. Live result: `0709e8356abd9082` (`CS_SmallMatMulAligned`) **`9.6 → 0.7 ms` (13.7×)**, `e4576c6eca0f8ce3` (`CS_SmallMatMul`) **`9.3 → 0.8 ms` (11.6×)**, total GPU **`59.6 → 40.3 ms` (`-19.3 ms`)**, `6.5 → 9.0 fps` even before removing the `WINDOW_TAILS` copy regression.
- **Wave 1b (fixing 145417 regressions + Arc A750 memory notes):**
  1. **Divergent LDS atomic+write fix (`crates/victory-shader/src/emit/lower.rs`):** Fixed `lds_regions_valid` so divergent `ds_add*` + `ds_write*` (append/compaction) is allowed without rejecting Wave64→Wave32 splitting — restoring `caf96a3229145fa6` (`CS_CollisionRaytraced_2776e795_Wrapped`) from `0x80070057` (`3/3` compute PSOs validated + created live on Arc A580).
  2. **Texture backlog & copy-volume fix (`crates/victory-gpu/src/draw.rs`, `launch_arc_a580_mystery.cmd`):** Reverted `VICTORY_WINDOW_KB=1024 + VICTORY_WINDOW_TAILS=1` (which caused overlapping tail copies: `host->gpu 61 → 161–214 MB/frame`, `Shared 4.54 → 5.41 GiB`); made `heap_textures` time budget adaptive (`50 ms` when `due.len() >= 512` for 3-frame scene loads, `VICTORY_TEXTURE_STAGE_MS=8` in steady state).
  3. **Residency priority & 8 MiB staging blocks (`crates/victory-gpu/src/{host.rs,pool.rs,resource.rs}`, `launch_arc_a580_mystery.cmd`):** Added `Host::set_residency_priority` (`VICTORY_RESIDENCY_HIGH=1`, `ID3D12Device1::SetResidencyPriority`: `HIGH` on RT/DS/UAV/device buffers, `LOW` on 16 MiB world texture heaps and title-filled textures) and `staging_block_bytes()` (`VICTORY_STAGING_BLOCK_MB=8`, default `8 MiB` on 8 GB / `<=32 GiB` hosts).
  - **Verification:** `cargo clippy --locked -p victory-shader -p victory-gpu --all-targets -- -D warnings` (0 warnings), `victory-shader` (`243/243`), `victory-gpu --all-features` (`269/269`), `cargo build --release --locked -p victory --features xess`, `victory.exe translate --validate --pipelines` (`3/3` on `caf96a3229145fa6`, `SmallMatMul`, `SmallMatMulAligned`).
  - **Live run (`arc_a580_20261201_151616.log`, commit `b0dfa19`):** Texture backlog eliminated (`caf96a3229145fa6` built, `refused=33`), `watch_failed=0`, `SmallMatMul*` down to `1.3 ms`, cutscene reached **11 fps** (`F#1440`: `8.6 fps / 116.6 ms`, `GPU 35.8 ms`; `F#1560` heavy gameplay: `5.5 fps / 181.9 ms`, `CPU 93.9 ms + WAIT 51.8 ms`, `GPU 58.9 ms / dxgi_active~134 ms`, `DXGI Dedicated 6480/7247 MiB (89.4%)`, `Shared 4557 MiB`, `textures_upload 25.7–29.4 ms` for only `3.7–4.9 MB`).

- **Wave 2 — Levels-on-Demand (`tiles.rs`), `VICTORY_CARD_WINDOWS_MB=768`, and `heap_textures` Fast-Path:**
  1. **Tiled mip levels-on-demand (`crates/victory-gpu/src/tiles.rs`, `resource.rs`, `texture.rs`, `descriptor/host.rs`, `list.rs`, `host.rs`, `profiler.rs`):** Ported D3D12 Tier 2 `CreateReservedResource` + `UpdateTileMappings` (`VICTORY_LEVELS_ON_DEMAND=1`, `VICTORY_LEVELS_MIN_KB=64`) with **16 MiB `LOW`-priority tile heaps** on 8 GB GPUs, compatible with `VICTORY_TEXTURE_MAX_DIM=1024` (`base`) and fence-gated via `Tiled::gpu_shown` / `finish_textures` so mip upgrades never expose half-copied tiles. Skips `CopyTextureRegion` on unheld standard mips and frees `~1.5–2.3 GiB` Dedicated VRAM.
  2. **Move hot vertex/index/constant windows onto GDDR6 (`launch_arc_a580_mystery.cmd`):** Enabled `VICTORY_CARD_WINDOWS_MB=768` (guarded to 80% of soft VRAM ceiling in `shadow.rs`, `HIGH` residency priority) using VRAM freed by `tiles.rs` to cut PCIe stalls (`dxgi_active~134 ms`, `fence_wait 51.8 ms`).
  3. **Eliminate 200×/frame `heap_textures` re-scans (`crates/victory-gpu/src/{draw.rs,descriptor/host.rs}`):** Added `HostHeap::queue_epoch` + `has_remapped_or_reshown()` fast-path and accounted full `tex_started.elapsed()` in `budget.elapsed`, stopping 199 redundant `QueryVideoMemoryInfo` + `TextureQueue` scans per frame after list #1 drains `due` (`textures_upload 26–29 ms` → expected `~3–6 ms`).
  - **Verification:** `cargo clippy --locked -p victory-shader -p victory-gpu --all-targets --all-features -- -D warnings` (0 warnings), `victory-gpu --all-features` (`271/271`, incl. live Arc A580 GPU test `tiles::tests::reserved_texture_maps_levels_on_demand_on_live_gpu`), `victory-shader` (`243/243`), `cargo build --release --locked -p victory --features xess`.
  - **Live run (`arc_a580_20261201_162935.log`, commit `cffa5d6`):** `levels on demand` saved **`1,716 MiB` VRAM** (`714 MiB` given vs `2,430 MiB` full across `9,911` alive textures, `pool.rs` heaps halved `186 → 90` with `0` half-empty and **`0` texture evictions**); `VICTORY_CARD_WINDOWS_MB=768` moved `756 MiB` of vertex/index/constant windows onto GDDR6 (`Card shadow buffers: 642 → 1,398 MiB`), cutting GPU time nearly in half (`51.9 ms → 27.1–29.0 ms`, `gpu_sync_wait 51.8 → 17.2 ms`). Exposed two Wave 2 regressions: `let_go_idle()` read `host.bytes == 0` for tiled textures (churning `10,098` tiled textures and spiking `reaper_bg` to `64–185 ms`), and `due.len() >= 512` kept `textures_upload` pinned at `50.5–54.8 ms/frame` even after scene load.

- **Wave 3a — Fix Tiled Churn, Adaptive `textures_upload` Span, Zero-Alloc `guard()`, and Batched Parallel `Step::Fill`:**
  1. **Stop `let_go_idle()` tiled texture churn (`crates/victory-gpu/src/{tiles.rs,resource.rs}`):** Added lock-free `AtomicU64` `Tiled::given_bytes()` and `HostTexture::resident_bytes()`, used in `let_go_idle()` so tiled textures properly count toward `most` instead of `0` bytes.
  2. **Fix steady-state `textures_upload` cap (`crates/victory-gpu/src/draw.rs`):** Switched adaptive catch-up from `due.len() >= 512 -> 50 ms` to total queue `census[1]` (`>= 12,000 -> 32 ms`, `>= 6,000 -> 16 ms`, `< 6,000 -> VICTORY_TEXTURE_STAGE_MS = 8 ms`), cutting post-load `textures_upload` from `50–55 ms` to `~8 ms`.
  3. **Zero-alloc `guard()` & batched parallel `Step::Fill` (`crates/victory-gpu/src/{watch.rs,host.rs}`):** Eliminated double `GUARDS` lock and per-call `Vec<usize>` heap allocation on the clean path of `watch::guard()` (`g.clean.range(first..last).count() == last - first`), skipped no-op `j.asked` bumps when `guarded.is_empty()`, and batched `Step::Fill` copies in `Batch::fills` with parallel `wide_run` execution.
  - **Verification:** `cargo clippy --locked -p victory-shader -p victory-gpu --all-targets --all-features -- -D warnings` (0 warnings), `victory-gpu --all-features` (`271/271`), `victory-shader` (`243/243`), `cargo build --release --locked -p victory --features xess`.
  - **Live run (`arc_a580_20261201_172404.log`, commit `d0147b2`):** Full 5,727-draw gameplay improved `5.5 → 7.2 fps` (`181.9 → 139.1 ms`, `+31%`), cutscene `9.3 fps` (`107.8 ms`). Exposed why textures loaded slowly (`55–58` tex/frame) and occasionally disappeared: (a) `residency::refresh`/`resource::room`/`let_go_idle` did not subtract `tiles::free_bytes()` (`185–288 MiB` reusable free tiles) from `accounted`, tripping `vram_pressured()` at `F#1401` (`6,147 MiB`), which made `draw.rs` evict ~1,440 live on-screen bindless textures while `room == true` and blocked `requeue_evicted_bindless`; (b) `VICTORY_LEVELS_MIN_KB=64` sent 33,021 small textures through `CreateReservedResource` + `GetResourceTiling` + `UpdateTileMappings` + double `SPANS` locks + `committed()`, and `texture_sweep` scanned 32,768 slots every 100 ms even under backlog.

- **Wave 3b — Stop Disappearing Textures & Restore Fast Texture Intake:**
  1. **Tile-heap headroom accounting (`crates/victory-gpu/src/{tiles.rs,residency.rs,resource.rs}`):** Added `tiles::free_bytes()` and subtracted it alongside `pool::texture_room()` in `residency::refresh`, `resource::room`, and `resource::let_go_idle`.
  2. **Never evict live textures on soft VRAM pressure (`crates/victory-gpu/src/draw.rs`):** Restricted live `evict_bindless_lru` strictly to `critical_now` (`!room || vram_critical()`), leaving soft `vram_pressured()` to dead/stale reclamation only; allowed `requeue_evicted_bindless` whenever `room && !vram_critical()`.
  3. **3× faster texture intake (`crates/victory-gpu/src/{resource.rs,descriptor/host.rs,draw.rs}`, `launch_arc_a580_mystery.cmd`):** Raised `VICTORY_LEVELS_MIN_KB=256` (keeps `<256 KiB` textures on fast 16 MiB `pool::texture` while large textures keep >85% of levels-on-demand VRAM savings), tuned `VICTORY_CARD_WINDOWS_MB=512` for `+256 MiB` VRAM headroom below `vram_pressured()`, merged `first_viewed`+`next_start` into single-lock `placed_mip_hint()` short-circuiting `committed()` (`VirtualQuery`), throttled `texture_sweep` to `500 ms` while `due >= 4,000`, and adjusted adaptive `span` (`>=10k → 32 ms`, `>=4k → 16 ms`, else `8 ms`).
  - **Verification:** `cargo clippy --locked -p victory-shader -p victory-gpu --all-targets --all-features -- -D warnings` (0 warnings), `victory-gpu --all-features` (`271/271`), `victory-shader` (`243/243`), `cargo build --release --locked -p victory --features xess`.

- **Batch 1 — Cross-Crate Integration (Wave A `a4fb3b4` + Wave B `a510740` + Wave E-shaders `6609683`):**
  1. **Wave A — Texture UMA Aliasing, `Rule::Start`, Queue & Tiled Guards (`a4fb3b4`, 11 files in `crates/victory-gpu/src/`):** Added `Rule::Start` (`HEAD=4096`), key-CAS `unmake_stale`, `first_mip` dim `4&5`, `AWAY_MS=3000`, `Kin::Moved|Sized`, staging `CopyDescriptorsSimple`, `let_go_idle` `resting_bytes()`/`resident_bytes()` accounting, fresh-not-starved `TextureQueue`, `fresh_tables` `texture_slot_tabled`, TLS `placed_bytes_from` cache, `title_memory_written` watch path, and 5 `Tiled`/fence-gating guards (non-poisoning `mirror_words_inner`, `wait_for` wake on `commit_shown`, `PendingTextureMirror::cancel` re-queue) while keeping the 1M `PORTABLE_VIEWS` cap intact.
  2. **Wave B — `ClzeroLoop` Patching, Lean/Parallel `xmem` Remaps & `dstorage` Window (`a510740`, 3 files in `crates/victory-loader/` & `crates/victory-hle/`):** Added atomic `cmpxchg16b` patching for `ClzeroLoop`/`Monitorx`/`Mwaitx`/`Clwb` with `PATCHING`-guarded concurrent `#UD` recovery and lock-free `SEEN`; added `VICTORY_MAP_LEAN`, persistent `Section.window`, `SHOWN`/`pages_written`, `lift_thread`, parallel `scatter`/`map_aliases`, `dstorage` persistent window, post-write notifications, `BELOW_NORMAL` worker priority default, and 3 disjoint TLS scratch slots (`SCRATCH_LIMIT = 2 MiB`).
  3. **Wave E-shaders — Guarded CS Sampling, Fused Exchange Barriers, Bounded `legacy_mul` & Guarded `SLOT_FAULTS` (`6609683`, 4 files in `crates/victory-shader/src/emit/`):** Added dominance-safe CS sample coalescing/guarding (PS implicit-LOD kept unguarded), ping-pong + exact CFG reachability `optimize_exchanges`, IEEE-754-safe `bounded()`/`legacy_mul` & `simplify_guarded_selects`, and guarded `SLOT_FAULTS` stores while preserving all Arc P0 invariants (`dot4AddPacked`, bitwise `v_med3` NaN guard, `lane_bit`, `heap_views()`, `SplitLdsPlan`/`lds_regions_valid`). Verified DXIL metrics (`dxc -dumpbin`, `4/4` `translate_and_validate_dxbc_fixtures` + live Arc A580 compute PSOs): `ab5455fc6abb804f` `barrier(9)` `37→12`, `sampleLevel` `155/155` conditional, `sel_i32` `4801→1163` (`sel_all=2905`, `fcmp_0=590`); `0a5ecfee6b79e13b` `barrier(9)=3`, `sel_i32=455`; `f0c91b4d2578f5bf` `barrier(9)=3`, `sel_i32=200`; `caf96a3229145fa6` `barrier(9)=1`, `SLOT_FAULTS` `urem+rawBufferStore` `32/32` conditional.
  4. **Integration Hooks (`crates/victory-hle/src/modules/{xmem.rs,dstorage.rs,d3d12x.rs}`, `crates/victory-gpu/src/{resource.rs,queue.rs}`, `launch_arc_a580_mystery.cmd`):** Wired `victory_gpu::title_memory_written` from `xmem::pages_written` and `dstorage::into_destination`; added `resource::use_many_page_mapper` / `many_page_mapper`, batched `queue::copy_page_mappings`, and registered `xmem::map_aliases` in `d3d12x::create_device`; changed `launch_arc_a580_mystery.cmd` line 152 to `if not defined VICTORY_DSTORAGE_PRIORITY set "VICTORY_DSTORAGE_PRIORITY=-1"`.
  - **Verification (integrated):** `cargo clippy --locked -p victory-gpu -p victory-shader -p victory-loader -p victory-hle --all-targets --all-features -- -D warnings` (0 warnings); `victory-shader --lib` (`249 passed, 0 failed, 4 ignored`); `victory-gpu --lib --all-features` (`280 passed, 0 failed, 1 ignored`); `victory-hle --lib` (`110 passed, 0 failed`); `victory-loader --lib console_insn` (`8 passed, 0 failed`); `cargo build --release --locked -p victory --features xess` PASS.

### 4. Earlier Stage 1 Fixes on `perf/neon-draw-encode-memo-and-dyn` (`32a79c6`..`5b33f3f`)

- **PR #12 & `CpuPrepUs` recovery (`32a79c6`, `8516dcd`):** closed all 6 `VICTORY_TABLE_MEMO=1` invalidation holes (`HostHeap::is_mirrored`, `ensure_states_batched -> bool`, `mark_stencil_used`, post-dispatch/ambient epoch bumps, deferred `host.mirror` after budget/upload checks), replaced `Vec<bool>` with L1D `Vec<u64>` bitmap + per-list `DynSlab`, batched `CopyDescriptors`/`keep_batch`, and added `shadow.rs` / `host.rs` fast paths.
- **Texture streaming & ambient stand-in (`85111e0`..`d542072`, `b0962c9`, `426b307`):** tuned `VICTORY_TEXTURE_BUDGET_MB=2816` + 512px/256px mip drop (`KLBF_TEX_FIFO=0`), unblocked `texture_sweep` via `TextureQueue::active_len(frame)` with `MOST=512`, and added `VICTORY_AMBIENT_MOST=0` to eliminate purple/cyan ambient stand-in blocks.
- **30 s render-thread watchdog crash (`5b33f3f`):** replaced blocking `pso_for_d32` (`igc_lock()`) with non-blocking `try_pso_for_d32` (`try_igc_lock()`) in `pipeline/host.rs` + `draw.rs`, preventing `0xc0000005` at `+0x23cf683` during long background IGC compiles.

---

## 2026-11-30 — Victory GPU Render Path Follow-up

- Dynamic descriptor recycling clears retained resources and strides before slots become available again. The matching heap backing stays alive while cleanup runs outside the heap registry lock.
- Texture staging preserves the last GPU contents when detiling fails. A first upload with no valid source uses zeros rather than partially written staging data. Failed detiles remain eligible for refresh.
- Submission uses the inherited D3D12 command-list interface directly. Deferred work reads the clock only where the elapsed time is recorded. Removed unused helpers and gated XeSS profiling and reserve code on the `xess` feature.
- Descriptor tests verify slot ownership independently of fence-delayed retirement and use a fixed queue budget. The Intel DXGI VRAM probe runs in its own process so other GPU tests cannot skew its memory delta.

With `--locked`, Clippy passed with `-D warnings` for all targets, both with all features and without default features. Tests passed for `victory-shader` (242), `victory-gpu` with all features (264), and `victory-gpu` without default features (249). The release build with XeSS passed. In-game frame-time measurements remain pending.

## 2026-11-30 — Frame Path Audit

- With `LATE_WAIT=3` and `LATE_RECYCLE=2`, the remaining read-induced settles included 1,079 accesses that overlapped a declared 174 MiB buffer UAV. The GPU compared the overlapping pieces and reported zero changes in this capture. The wait checks potential writes before the GPU completes. The current shader-wide `stores` flag cannot identify the specific UAV that a store targets. A per-UAV change needs a proven descriptor origin for each store or atomic and conservative handling of unresolved sources.
- Successful `GetWriteWatch` calls in one journal epoch now contribute to a union of covered pages. A later refresh can reuse the journal across adjacent successful queries. Holes still require a query or the existing view-guard path. The frame profile reports kernel calls, failures and journal reuse alongside elapsed watch time.
- The three prior captures reported `ab5455fc6abb804f` at 19.8–36.1 ms in sampled heavy windows. The archive analyzer showed 6,505 IR instructions and 165 per-lane branches. `0709e8356abd9082` and `e4576c6eca0f8ce3` recurred in all 11 heavy windows despite having 516 and 803 IR instructions. Runtime weights for these smaller programs should be assessed with dispatch counts and dimensions.
- The scripted Series S A/B reached the same opening scene with `VICTORY_KEYS=12:Enter`. In frame windows ending at frame 1320, A and B averaged 269.6 and 266.1 ms with 4,528 and 4,512 draws respectively. Fence and present waits were 145.7 and 145.3 ms. Kernel watch time was 17.6 and 18.4 ms. B logged 5,155 watch calls per frame, including 4,913 failures, and 4,249 journal reuses. The comparable heavy windows show no clear speedup from merging coverage. The logs are under `target/frame-ab/a` and `target/frame-ab/b`.
- The follow-up bypasses `GetWriteWatch` for ranges fully covered by stable physical views and uses the existing guard path. Unconfirmed and mixed ranges use the existing query. At frame 1320, the bypass reduced calls from 5,155 to 3,174 and kernel watch time from 18.4 to 14.5 ms per frame. Frame time was 254.7 ms versus 266.1 ms in the control, with 4,438 versus 4,512 draws. The other heavy window remained at about 278 ms. The MysteryGame A580 launcher enables `VICTORY_WATCH_VIEW_SKIP=1` by default. The follow-up log is under `target/frame-ab/view-skip`.

## 2026-11-30 — WIDE Disabled After Arc A580 Rendering Regression

An in-game trial of `VICTORY_RELAY=2` with the MysteryGame profile reproduced missing character eyes. Keep relay off for this profile. Check the eyes against the relay-off baseline before reconsidering any relay change.

In-game testing confirmed that `VICTORY_SHADER_OPT=127` broke character eyes and other textures on Arc A580. The compute-only restriction still reproduced the corruption. The same content rendered correctly with `VICTORY_SHADER_OPT=63`.

The MysteryGame launcher now defaults to `63`. The runtime masks out bit 64 (`WIDE`) from `VICTORY_SHADER_OPT`, so stale overrides such as `127` or `0x7f` use the existing `63` shader and PSO cache keys. WIDE remains covered by shader tests.

The MysteryGame profile also moves to `VICTORY_LATE_WAIT=3` by default after successful in-game testing on Arc A580. The earlier stage 2 runs were around 3–4 FPS. Stage 3 queues presentation work without the two unconditional PresentX settles from stage 2. Use `OPT=63` and stage 3 for the next warmed-cache frame-time baseline. The launcher still accepts an explicit `VICTORY_LATE_WAIT` override.

---

## 2026-11-29 — Arc A580 Residency, Frame Profiling & CPU Copies

The earlier Series S 720p → 1080p XeSS-SR runs held roughly 6.3–6.4 GiB of a 6.8 GiB local budget with about 20,000 live world textures. The November 29 release passed the build checks below. The November 30 entry records the outcome of the compute-only WIDE trial.

### Residency and texture streaming

- `evict_bindless_lru` and `evict_bindless_lru_with_min_bytes` clear `quick` and `made`, bump `EVICTION_EPOCH`, and retire resources outside the locks. Small, UI, 3D, BC6H and table-backed slots are protected. When `!room`, the fallback keeps `min_age=16` and lowers the minimum size to 128 KiB.
- `VICTORY_TEXTURE_ADAPTIVE_MIP=1` keeps the low-pressure mip limit (1024 px in this profile) below 65% of the world-texture budget. From 65% it can drop one additional mip toward 512 px, and from 82% it can drop two toward 256 px. VRAM pressure can promote the tier earlier.
- Freed slices in the 16 MiB texture pool carry a fence of `started_count() + 2`. Reclamation waits for that fence and the applicable quarantine, 500 ms under critical pressure or 1000 ms under pressure.
- `VICTORY_HEAP_FULL_EVERY=256` schedules a full heap sweep and uses `prune_absent_slots` to preserve live cache entries. Under `!room`, `texture_sweep` runs every four frames and checks `already_resident` before `VirtualQuery`.

### Profiling and release changes

- `FRAME PROFILE` reports 60-frame windows (`[60F]`) and spikes at 150 ms or above without resetting `Meter` counters. CPU counters cover heap sync and buffers, draw encoding, copies (`write_watch` measures `GetWriteWatch`), readback, indirect compaction, texture uploads, background reaping, and present/fence/settle waits. Memory counters cover DXGI dedicated/shared memory, render targets, world textures, card shadows, compaction scratch, XeSS, pool heaps and pending reaper work.
- `VICTORY_GPU_PROF=auto` records D3D12 timestamps on frames 59, 119, and so on. The next `[60F]` report prints the sampled GPU Top 10.
- `VICTORY_SHADER_OPT=127` with `VICTORY_WIDE_CS_ONLY=1` limits four-dword `rawBufferLoad` to explicit compute SRV/UAV loads (`HwStage::Cs`, `!picked`). Translation discriminator bit 9 gives compute-only WIDE its own shader/PSO cache key. Earlier all-stage WIDE runs showed missing eyes and texture flicker.
- XeSS-SR uses `INVERTED_DEPTH` for the reverse-Z input. `VICTORY_XESS_SANITIZE=1` enables the FP16 HDR pre-pass that clamps NaN, infinity and negative color inputs before XeSS.
- `VICTORY_FAST_COPY=1` uses userspace `rep movsb` with an exact-RIP VEH. `wide_refresh` goes parallel with at least four refreshes, or with at least two totaling 256 KiB or more. The November 29 MysteryGame profile used `VICTORY_LATE_WAIT=2`, `VICTORY_CARD_BUFFERS_MB=768`, `VICTORY_CARD_BUFFERS_MIN_MB=1`, `VICTORY_CARD_REHASH_RUNS=1` and `VICTORY_TABLE_MEMO=0`.
- Preserve placed-resource initialization and `DiscardResource` handling, avoid transitions to `COMMON` on scratch and render targets, and retain `VICTORY_VIEW_GUARD`, the 1M `PORTABLE_VIEWS` limit and `world_single_submit`.

### In-game baseline before the current release

These are individual `[60F]` windows from `%LOCALAPPDATA%\victory\logs`, read with `py -3` as UTF-16LE. Times and draw counts are per-frame averages. `reaper_bg` is background worker time. The older copy records report readback but have no `write_watch` field.

| Log suffix / frame | Frame time / fps | Draws / dropped | `buffer_copies` / host→GPU | `readback` | `reaper_bg` | `gpu_sync_wait` / `stale` / settles |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `074616` / 1500 | 281.1 ms / 3.6 | 5,461 / 388 | 57.4 ms / 92.7 MB | 17.1 ms | 40.6 ms | 135.6 ms / 98.8 ms / 7.0 |
| `074616` / 1560 | 227.1 ms / 4.4 | 4,903 / 357 | 49.5 ms / 81.1 MB | 16.9 ms | 44.0 ms | 90.9 ms / 70.5 ms / 7.3 |
| `075626` / 1680 | 224.2 ms / 4.5 | 4,595 / 414 | 50.0 ms / 83.6 MB | 16.2 ms | 38.3 ms | 95.1 ms / 76.3 ms / 7.9 |
| `080701` / 1980 | 235.7 ms / 4.2 | 4,554 / 332 | 47.5 ms / 80.8 MB | 22.9 ms | 38.9 ms | 93.0 ms / 79.5 ms / 7.5 |

Recurring compute hotspots include `0a5ecfee6b79e13b`, `f0c91b4d2578f5bf`, `0709e8356abd9082`, `e4576c6eca0f8ce3` and, in some samples, `ab5455fc6abb804f`. The large `stale` component motivates tracking settles associated with `title memory changed under shader writes` in the next run.

### Build verification and local tooling

| Check | Result |
| :--- | :--- |
| `cargo clippy -p victory-shader -p victory-gpu --all-targets --all-features --locked -- -D warnings` | Passed |
| `cargo test -p victory-gpu --features xess --locked -- --test-threads=1` | 240 passed, 1 ignored |
| `cargo test -p victory-shader --lib --locked` | 240 passed, 3 ignored |
| `cargo build --release -p victory --features xess --locked` | Passed |

Local Codex tooling uses `rust-lsp@rust-lsp-local` and `rust-analyzer 1.98.1`. The local MCP server build includes a Windows executable-suffix fix. A smoke test opened a Rust document and retrieved its syntax tree through MCP.

### November 29 on-card test plan

The compute-only WIDE trial called for an early PSO prebuild and an in-game check of eyes, lighting, texture flicker and dark-corner blocks. Continue the performance comparisons with `VICTORY_SHADER_OPT=63`. Compare `[60F]` values for `buffer_copies`, `write_watch`, `readback`, `reaper_bg`, `stale`, settles and dropped draws. The relationship between dropped draws and the dark-corner artifacts remains open.

---

## Milestone — Phase 5 (2026-11-28): Full 3D Scene Coherence, `VICTORY_VIEW_GUARD`, `d16` Integer Buffers & Wave32 Recovery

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

---

## Batch 2A — Waves C1/C2 + D1/D2 GPU Host Hot-Path, UMA Memory & Async Submit

**Date:** 2026-12-01  
**Status:** Integrated and verified (`cargo clippy --locked --all-targets --all-features -- -D warnings`: 0 warnings; `victory-gpu`: `307 passed; 0 failed; 1 ignored`; `victory-shader`: `249 passed; 0 failed; 4 ignored`; `victory --bin victory prebuild`: `3 passed; 0 failed`; `cargo build --release --locked -p victory --features xess`: OK).

### Key Changes
1. **Wave C1 — UMA Memory, Watch Parts & Carding (`ba552ba`: `watch.rs`, `shadow.rs`, `wc.rs`):**
   - 4 KiB `page_parts`, `RwLock<Journal>` + lock-free `Bits`/`PUBLISHED`/`PROTECTED` with `guard()` outside `JOURNAL`, `watch::title_memory_written` integration, `Shadow::ranged`, 4 KiB `landings`, `VICTORY_CARD_BUFFERS_MIN_KB` (64 KiB threshold), and `wc::skip_back`.
2. **Wave D1 — Bindless Views, Descriptor Copy Batching & Static Root Flags (`e8e707e`: `descriptor.rs`, `draw.rs`, `pipeline/host.rs`):**
   - `RwLock` `VIEWS` + atomic `last_used` + `make_waiting`, command-list-scoped `PendingCopyBatch` across all exit/migration/teardown paths, `KLBF_HEAP_SKIP=1`, `FreshTable`/`VICTORY_READY_ONCE`, `finish_batch_before_draw`, `read_barriers`, and `root_descriptor_flags` (`DATA_STATIC_WHILE_SET_AT_EXECUTE` on CBVs + static SRVs, `DATA_VOLATILE` on UAVs/title SRVs).
3. **Waves C2 + D2 — Reaper, Async Submit & Host Batching (`d280974`: `list.rs`, `reaper.rs`, `queue.rs`, `queue/behind.rs`, `host.rs`, `host/card_steps.rs`, `host/send.rs`):**
   - Single-reset `HostState` + `IDLE_MOST=384`, parallel `reaper` + `recycle_tagged` + `bury_lag`, `queue/behind.rs` + `many_page_mapper` + anti-TDR guard, `host/card_steps.rs`, `host/send.rs`, `finish_textures`, `card.sync` coalescing, `record_texture_upload_batch`, `upload_pool_budget`, and 5 s telemetry divisor.
4. **Integration Touches (`launch_arc_a580_mystery.cmd`, `apps/victory/src/prebuild.rs`):**
   - Replaced `VICTORY_CARD_BUFFERS_MIN_MB=1` with `VICTORY_CARD_BUFFERS_MIN_KB=64` so `64 KiB..1 MiB` buffers card into VRAM by default.
   - Bumped `prebuild_tag()` from `prebuild-v7-translator-fp\0` to `prebuild-v8-root-data-static\0` to invalidate stale `prebuilt-pipelines*.txt` caches for the updated `DATA_STATIC_WHILE_SET_AT_EXECUTE` serialized root signatures.

### Pre-Merge Bugs Caught & Fixed (`verifier-2`, 9 total)
- **Wave C1 (`uma-mem`, 3):** (1) unrounded `len` carding threshold `qualifies_for_card(len, size, least)` preventing `<64 KiB` buffers from rounding up into the VRAM card cap; (2) `let_go_idle()` `!has_card_owned` guard for uncarded WC loose windows; (3) `copy_back_with()` flushing/releasing `card_owned` even when `differing` is empty.
- **Wave D1 (`draw-pipe`, 2):** (4) `drop_read_barriers()` bumping `memo_epoch` on mid-bind `u32::MAX` abort; (5) `record_still_live()` refreshing `last_used` for live table entries under `views_read()`.
- **Waves C2+D2 (`submit-reaper`, 4):** (6) Arc A580 `scratch_gpu_buffer` Path 2 passing `allow_uav=true` and verifying `state == COMMON` (never `UPLOAD` for `COPY_DEST`); (7) `Host::card_steps` checking `line.readbacks` (`VICTORY_LATE_RECYCLE=2`); (8) `fill_prefix` scanning `flight.own` refreshes; (9) `execute_parts` preserving `parts` on single-submit fallback.

### New Environment Flags
- Default-ON (opt-out `=0`): `VICTORY_PAGE_PARTS`, `VICTORY_LIGHT_REFRESH`, `VICTORY_LAND_ECHO`, `VICTORY_WC_NO_BACK_UNCARDED`, `VICTORY_READY_ONCE`, `VICTORY_ASYNC_SUBMIT` (auto-enabled under `VICTORY_LATE_WAIT=3`), `VICTORY_CARD_STEPS`, `VICTORY_SEND_OWN`.
- Threshold / A/B: `VICTORY_CARD_BUFFERS_MIN_KB=64` (set in `launch_arc_a580_mystery.cmd`), `VICTORY_RELAY` (unchanged default `0` for A/B).

---

## Batch 2B — VRAM Fragmentation Relief, GPU `host/place.rs`, Reaper/Draw/Indirect Opts & Wave E Shaders

**Date:** 2026-12-02  
**Status:** Integrated and independently audited across 3 parallel swarm workstreams (`f3cc5c8`, `b095993`, `a3662f9`; 17 pre-merge bugs caught and fixed by `vram-review`, `place-review`, and `shader-review`).

### Key Changes
1. **VRAM Pool, Tiled Heaps, Residency, Texture Probing & `igdext` Locking (`f3cc5c8`: `pool.rs`, `tiles.rs`, `residency.rs`, `texture.rs`, `igdext.rs`):**
   - `pool.rs`: size-tiered `4/8/16 MiB` blocks on 8 GB cards (preserving 64 KiB alignment and rejecting `>64 KiB`/MSAA), densest-block-first + best-fit `Ranges::take`, O(1) `committed_bytes`/`resting_bytes`, capped 8 GB `texture_room()` credit (`128 MiB`, `0` when critical), outside-lock heap drops, and `Reclaim::armed` accounting.
   - `tiles.rs`: lowered 8 GB tile heap default to `4 MiB` (64 tiles, growing up to 1024), small (`<=4`) vs large (`>4`) class split, immediate empty-heap drop under pressure, capped `free_bytes()` (`64 MiB`).
   - `residency.rs`: capped 8 GB `soft` at `<=92%` of DXGI budget with dual `raw_used`/`accounted` `soft..hard` hysteresis so fragmented slack never masks physical DXGI overflow.
   - `texture.rs`: zero-syscall `inplace::cover` fast path (`VICTORY_MAPPED_BY_VIEWS`) + 256-block batched `K32QueryWorkingSetEx` (`probe_readable_pages`), redundant `committed()` skip in `held_levels()`, and in-place `fingerprint()` hashing.
   - `igdext.rs`: wrapped `IntelExtContext::ctx` in `Mutex<RawExtCtx>` and converted `alloc_mode` to double-checked write-once `OnceLock<u8>`.
2. **GPU `Step::Copy` (`host/place.rs`), Reaper/Pool Thrash Fix, `draw_encode` & Batched Split Indirect (`b095993`: `host/place.rs`, `host.rs`, `reaper.rs`, `list.rs`, `draw.rs`, `indirect.rs`, `indirect/batch.rs`):**
   - Ported `host/place.rs` (`VICTORY_COPIES_IN_PLACE`, default ON) with `ShadowIndex` (`all_spans` + `written_spans`), `place_copy`, `place_source`, overlap-aware `place_cbv`, and `placed_read_split` (`needs_settle` for cross-list different-shadow refreshes).
   - Fixed `reaper_bg` reset/drop spikes & 17k pending buildup via `with_landed_retire()` + parallel `reaper::dispose_vec`, preserved system-RAM pools (`UPLOAD_POOL=16 MiB`, `SPARE=64 MiB`, `IDLE_BUDGETS=256`) under VRAM-only pressure while evicting CPU-visible VRAM chunks, and batched `list::keep_idle_all()`.
   - Cut `draw_encode` overhead via `HostList::texture_state_epoch`-keyed `targets_ready`, VB/IB/RT dirty-tracking, unchanged `set_heaps`/`set_targets` early returns, `barrier_needs_sync`, and zero-alloc `State::bind`/`tables_into`.
   - Added `batch::KIND_SPLIT_DISPATCH = 3` and `batch::COUNT_SLOT = 8` in `CS_BatchCompact` (with WARP GPU test) to batch split tile-class compute dispatches.
3. **Wave E Generic Shader Compiler Passes (`a3662f9`: `victory-shader/src/{emit/bitcode/opt.rs,emit/lower.rs,emit/wave64_tests.rs,structure.rs}`):**
   - Strengthened `opt::bounded()` + `f32::is_normal()` FTZ guards + post-lowering `legacy_mul` fold (`legacy_mul_zero_test_mask`), linear-time O(N) reverse-dataflow `simplify_guarded_selects()`, pure DXIL/bitwise identities, exact next-exchange interference coloring + `(8, 4)` 4-bank exchange plan.
   - Added `Bools::restrict_existing()`/`factor_and()`, positive monotone `compute_uniform_sets()` fixed-point, recursive `source_is_wave64_uniform`, guarded-uniform VALU companion scalar phis (`bool_strictly_dominates`), and canonical-BDD `wave64_ballots`/`known_some` dominance reuse — cutting `6f225b64` innermost per-light loop barriers `2 -> 0` (total `29 -> 23`, compile `7.38 -> 5.48 s`), `5dc3b259` barriers `20 -> 17`, `ab5455fc` barriers `12 -> 1` (compile `13.19 -> 1.45 s`), and 15-shader IR lines `-7.3%`.
4. **Integration Touches (`profiler.rs`, `launch_arc_a580_mystery.cmd`):**
   - Updated `profiler.rs` to print `held={held}/{committed} MiB` for tiered `pool.rs` heaps.
   - Switched `VICTORY_INDIRECT_BATCH=2` in `launch_arc_a580_mystery.cmd` so adjacent split tile-class compute dispatches coalesce into `CS_BatchCompact`.

### Pre-Merge Bugs Caught & Fixed (17 total)
- **`vram-review` (1):** `pool.rs` `HELD` u64 underflow + double-free of `piece` on `SetPrivateDataInterface` error -> `Reclaim::armed` + `len == 0` `Ranges` guards + outside-lock heap drops.
- **`place-review` (8):** `ShadowIndex` `exact` hijack & `.take(64)` truncation; `targets_ready` missing 5 mid-bind texture transition paths; `place_cbv` strict-containment miss on 64 KiB root CBVs & cross-list CPU-reader staleness; `barrier()` missing aliasing/UAV/ULC-elided sync; `rectangles()` partial-failure `vb_ready_mask`; `Step::Plane((at, len))` range; `peek()` `is_in_place` fallback; `placed_read_split` `needs_settle` for different-shadow `Step::Refresh`.
- **`shader-review` (8):** loop-varying phi guard in `guarded_uniform_plan`; implicit-accumulator/partial-dst VALUs (`v_fmac_f32`/`v_cvt_f16_f32`); whole-wave section range skip + `uniform_phis` fallback; recursive `source_is_wave64_uniform` + `!cache.glc`; non-uniform diamond SGPR propagation (`compute_uniform_sets`); `legacy_mul` zero-check coverage; subnormal FTZ `is_normal()`; bare signed `FMin(0.0, -Inf)` check.

---

## Visual Stability Fix — Black Flickering Terrain Tiles (`VICTORY_EMPTY_CONSTANTS=null`) & Companion GPU Fixes

**Date:** 2026-12-03  
**Status:** Live-verified on Intel Arc A580 8 GB (opening cutscene riverbank & outdoor beach/roads/bridges completely clean, 0 shader-cache invalidation); verified with `cargo clippy --locked -p victory-shader -p victory-gpu --all-targets -- -D warnings` (0 warnings), `victory-shader` (`258 passed; 0 failed; 4 ignored`), `victory-gpu --features xess` (`331/332` under `--test-threads=1` + `watch::tests::written_pages_are_reported_to_every_asker` passing standalone), and `cargo build --locked --release -p victory --features xess`.

### Root Cause — Jumping Black Rectangular Terrain Holes
- **Symptom:** Axis-aligned world-space pitch-black rectangular patches flickering/jumping across outdoor ground, sand, roads, bridges, and the opening-cutscene riverbank (depth buffer present, colour G-buffer targets empty `GB0..GB3 = (0, 0, 0)`).
- **Mechanism:** Colour-pass terrain mesh shaders (e.g. `MS_VS_TransformLit` `7cf19b4fb4254927` in `frame-3898`) read a clip plane from `s1+72` (`View::Constant(0, 0)`) and emit `SV_ClipDistance.x = dot(row0, clipPos)`. Previously `draw.rs` allocated a non-zero live GPU address from `list.scratch(0)` and `HostHeap::constant_at` issued `CreateConstantBufferView(BufferLocation = gpu, SizeInBytes = 0)`. On Intel Arc Xe-HPG, a `SizeInBytes == 0` CBV with a non-zero `BufferLocation` returns leftover memory from the upload ring buffer rather than zero; when `dot(garbage, clipPos) < 0`, hardware clipping discarded entire terrain tiles out of the colour pass while the depth pass (no `SV_ClipDistance`) retained depth, producing jumping black tiles.

### Key Changes
1. **Null CBV for Empty (`size == 0`) Constant Buffer Views (`descriptor/host.rs`, `draw.rs`, `launch_arc_a580_mystery.cmd`):**
   - Added `empty_constants_null()` (`VICTORY_EMPTY_CONSTANTS`, default ON / `null`; `0`/`off`/`false`/`raw` restores legacy behaviour for A/B) and `constant_desc(gpu, size)` mapping `size == 0` to `D3D12_CONSTANT_BUFFER_VIEW_DESC::default()` (`BufferLocation = 0, SizeInBytes = 0`, which reads zero) and capping non-empty sizes via `constant_bytes(size)`.
   - Routed both `HostHeap::constant_at` and `View::Constant` in `make` through `constant_desc(gpu, size)`, short-circuited `size == 0` in `draw.rs` to bypass `place_cbv`/`list.scratch(0)`/`defer_fill`, added unit test assertions in `constant_bytes_clamps_to_64k_and_view_kind_tags_integers`, and added `VICTORY_EMPTY_CONSTANTS=null` to `launch_arc_a580_mystery.cmd`.
2. **1D Xbox `DispatchMesh` Promotion (`indirect.rs`, `indirect/batch.rs`):**
   - Promoted `(X > 0, 0, 0)` indirect mesh dispatch records (e.g. `CS_CalcChunkOffsets` 1D Xbox mesh args) to `(X, 1, 1)` across all indirect clamp/compaction shaders (`CompactionScratch` + `batch.rs`), with permanent WARP GPU test `warp_1d_mesh_dispatch_promotes_zero_yz_to_one`.
3. **`OMSetDepthBounds` + `DEPTH_STENCIL1` PSO Stream Support (`host.rs`, `list.rs`, `draw.rs`, `pipeline/host.rs`):**
   - Probed `D3D12_FEATURE_DATA_D3D12_OPTIONS2.DepthBoundsTestSupported`, plumbed `OMSetDepthBounds` through `list.rs`/`draw.rs` (including cut-list state replay), and upgraded graphics/mesh PSO creation to `CD3DX12_PIPELINE_STATE_STREAM` with `DEPTH_STENCIL1` when `DepthBoundsTestEnable` is requested.
4. **Placed 2D/3D Texture UAV Mirroring & F9 Capture Hotkey (`resource.rs`, `descriptor.rs`, `descriptor/host.rs`, `capture.rs`):**
   - Enabled host backing/mirroring for placed 2D/3D texture UAV views and added one-shot `F9` (`VK_F9`) capture arming + auto-`mkdir` under `VICTORY_CAPTURE`.

---

## 2026-12-03 — VRAM R1/R2, Async Ahead Uploads, Barrier Batching & RenderPass Triage (`de3fb41`..`f1619bb`)

### Key Changes
1. **Durability, Telemetry & Physical VRAM R1 (`de3fb41`, `803d6c0`: `xgamesave.rs`, `igdext.rs`, `pool.rs`, `residency.rs`, `resource.rs`, `tiles.rs`, `draw.rs`, `host.rs`):**
   - Added X1 save durability (`xgamesave.rs`), `Auto` breadcrumbs guard (`breadcrumbs_requested_for`), split drop-reason counters (`record_dropped_reason`), and bounded dynamic-descriptor slot waits (`VICTORY_DYNAMIC_WAIT` / `VICTORY_DYNAMIC_WAIT_MS`, `wait_for_slots`).
   - Implemented physical VRAM R1 drain (`VICTORY_VRAM_R1`, `drain_plan_for`, `drain_order`, `used_above_80_soft`) and shrank pool/tile heap footprints with spare-hole accounting (`usable_credit`, `pool_usage_disjoins_usable_sparse_and_pending_reclaim_and_tracks_held`).
2. **F3 COPY-Queue Ahead Uploads & R2 Aside Sweep / CPU Host Path (`2d19792`, `68eb9c0`, `4522ea9`: `texture/ahead.rs`, `host/aside.rs`, `descriptor.rs`, `descriptor/host.rs`, `draw.rs`, `host.rs`, `list.rs`, `reaper.rs`):**
   - Added asynchronous COPY-queue texture upload-ahead (`VICTORY_UPLOAD_AHEAD`, `VICTORY_UPLOAD_AHEAD_MB`, `texture/ahead.rs`) and `VICTORY_RELAY_COPY_QUEUE` A/B probing (`alt` relay tested and abandoned).
   - Ported R2 aside descriptor sweep (`host/aside.rs`, `VICTORY_HEAP_PASS_ASIDE`, `VICTORY_SWEEP_FIRST`), incremental `heap_buffers`/`sync_heaps` span scans (`flush_dirty_spans`), faster `reaper` resets, and scoped epoch invalidation for `VICTORY_TABLE_MEMO` (`memo_copy`).
3. **Barrier Batching & `VICTORY_RENDER_PASS=0` Fix (`0db9606`, `ae12e6d`, `f1619bb`: `host/render_pass.rs`, `host/card_steps.rs`, `watch.rs`, `host.rs`, `draw.rs`, `launch_arc_a580_mystery.cmd`):**
   - Added upload/buffer barrier coalescing (`VICTORY_BATCH_BUFFER_BARRIERS`: queued `~24.2k/f` -> `~389/f` emitted) and optional D3D12 `RenderPass` orchestration (`host/render_pass.rs`).
   - Live testing (`arc_a580_20261203_101447.log` `mode=Auto`, `arc_a580_20261203_101651.log` `mode=Preserve`) showed unclosed render passes across resource ops (e.g., `DiscardResource`) trapping `victory-late-wait` in `Host::wait_for_fence` until Breakpad watchdog dumps (`306714f6-...` minidump).
   - **`f1619bb` fix:** defaulted `VICTORY_RENDER_PASS=0` (`launch_arc_a580_mystery.cmd`), defaulted `VICTORY_TABLE_MEMO=1`, and added 18 s pre-watchdog hang dumps (`log_pre_watchdog_dump`).

### Verification (`f1619bb`, `arc_a580_20261203_102918.log` & `103151.log`)
- Zero watchdogs / zero TDRs on both runs; `102918`: `F#1860 112.3 ms (8.9 fps)`, `F#1980 146.6 ms (6.8 fps)`, `memo_hit 54–59%`, `DXGI Dedicated 6392 / 7030 MiB (90.9%)`; `103151`: `F#900 137.3 ms (7.3 fps)`, `buffer_barriers` `queued=24244.6/f coalesced=23837.7/f emitted=389.4/f`.

---

## 2026-12-03 — Batch E-2 Compute Shader Passes & PS/MS Regression Fix (`6121ff5`, `64071ab`)

### Key Changes
1. **Batch E-2 Shader Compiler Optimizations (`6121ff5`: `victory-shader/src/emit/{bitcode.rs,bitcode/opt.rs,lower.rs,mod.rs,shader.rs,water_tile_append.rs,water_light_writers.rs}`, `victory-shader/src/resource.rs`, `victory-gpu/src/shader_cache.rs`):**
   - Added cross-half barriers, `finite_normal_nonzero` / `bounded_inner` `legacy_mul` simplifications, `VICTORY_WAVE_AGNOSTIC_GROUP` SIMD16/SIMD8 unlock, `coalesce_raw_loads_x4` (`VICTORY_WIDE_SAFE`), and water tile-append (`VICTORY_WATER_TILE_APPEND`) / light-writer (`VICTORY_WATER_LOCAL_PLAIN`, `VICTORY_WATER_ALL_WRITE`) specializations with updated `shader_cache.rs` keys.
2. **Regression Triage & Fix (`64071ab`: `victory-gpu/src/{texture/ahead.rs,draw.rs}`, `victory-shader/src/{resource.rs,emit/bitcode/opt.rs,emit/lower.rs,emit/shader.rs}`):**
   - Live runs `arc_a580_20261203_143727.log` and `144905.log` hit `10` untranslated shaders (`not_trans=10`, missing Lucia eyes / plastic shading) and `48–57` eviction-heavy frames with flickering textures.
   - Restored `needs_init` + staging-growth rejection in `texture/ahead.rs` (`needs_init_placed_texture_is_rejected_for_copy_and_preserves_flag`), restored `let_go_idle()`/`pool::room()` pressure release & LRU `min_age` in `draw.rs`, and scoped `Tracer::waterfall_shape` (`resource.rs`) + `coalesce_raw_loads_x4` (`optimise_for_stage` in `opt.rs`/`shader.rs`) strictly to `compute` (`CS`), restoring all 8 broken `PS`/`MS` shaders cleanly (`not_trans=2`).

### Live Arc A580 Results (`143727.log` / `144905.log` & `151642.log` / `152219.log` vs `102918.log`)
- **Shader speedups:**
  - `f0c91b4d2578f5bf` (`CS_GenerateMaterialMasks`): `7.9–8.2 ms` (`102918`) -> dropped out of sampled GPU Top-10 (`143727`/`144905`/`151642`).
  - `0a5ecfee6b79e13b`: `6.3–11.4 ms` (`102918`) -> median `6.10 ms` / min `3.20 ms` (`143727`) and median `5.90 ms` / min `3.30 ms` (`144905`).
  - `2cc4c197ee29e291`: `6.0–8.2 ms` (`102918`) -> median `4.60 ms` (`143727`) and `4.40 ms` (`144905`).
  - `915ed81ea580a276`: `2.20 ms` (`102918`) -> `1.50–2.40 ms` (`143727`), `1.20 ms` (`144905`).
- **Post-fix cutscene/world (`151642.log`, `152219.log`):** cutscene visuals clean (`13.1–13.9 fps` peak, `F#1560 71.7 ms`, `DXGI Dedicated 6424–6589 / 7151–7233 MiB`).

---

## 2026-12-03 — Batch F-1 Texture Starvation Fix, `host/send.rs` & Memory Probes (`4afa283`)

### Key Changes & Findings
- **Texture upload starvation fix & CPU opt (`4afa283`: `draw.rs`, `host.rs`, `host/send.rs`, `inplace.rs`, `residency.rs`, `shadow.rs`, `launch_arc_a580_mystery.cmd`):**
  - Fixed `texture_upload_time_exceeded` / `texture_stage_floor_guarantees_progress_past_sweep_overhead` in `draw.rs` so sweep bookkeeping no longer burns the frame upload budget before uploading due textures, and raised `VICTORY_TEXTURE_BUDGET_MB=3200` in `launch_arc_a580_mystery.cmd`.
- **Rejected experiments (kept off permanently):**
  - **`VICTORY_SEND_OWN_REUSE=1` (`154623.log`):** hashing/reusing owned upload slices recovered negligible bandwidth while adding hashing overhead -> gated off by default (`VICTORY_SEND_OWN_REUSE=0`) in `ef76f4b`.
  - **`VICTORY_CPU_VISIBLE_VRAM_MB=128` (`155216.log`):** ballooned `Shared (PCIe)` from `3853–3926 MiB` to `4475–4686 MiB` (`DXGI Dedicated 6541–6574 MiB`) and caused severe world-streaming texture garbage and missing water -> **abandoned; keep `0`**.
- **In-place Win10 heap probe (`155216.log`, `VICTORY_INPLACE_PROBE=1`):** confirmed `OpenExistingHeapFromFileMapping` succeeds cleanly on committed `SEC_COMMIT` sections (`64 MB of a committed section never touched: ok; opened in 7.7 ms; working set 779 -> 846`), while reserved sections (`3977 MB, reserved: refused as a heap until it is made with SEC_COMMIT`) are refused by Windows 10.
- **Live clean baseline (`154623.log`):** cutscene blinking eliminated (**`13.2 fps`** at `F#1800 75.9 ms`; Florida/outdoor **`7.3–8.1 fps`** at `F#2700 137.1 ms` / `F#2820 123.0 ms`; `DXGI Dedicated 6586–6633 / 7209–7218 MiB`, `Shared 3853–3926 MiB`, `0` TDRs).

---

## 2026-12-03 — Batch F-2 Precompiled PSOs (`0x1c8`/`0x218`), Black-3D Fix & Final Verification (`ef76f4b`, `75aa418`)

### Initial Implementation & Black-3D Regression (`ef76f4b` -> `163310.log`)
- Added `crates/victory-gpu/src/pipeline/precompiled.rs` + device vtable slots `0x1c8` (graphics/mesh) and `0x218` (compute) (`VICTORY_PRECOMPILED_PSO=1`), and switched `host/send.rs` slice reuse to opt-in `VICTORY_SEND_OWN_REUSE=1` (default `0`).
- **Regression (`arc_a580_20261203_163310.log`):** loading/menus (`#540..#660`, `drop=0`) rendered cleanly, but 3D entry (`#704`) produced a black screen (`ab_results.json` `gfx_only`: `center_nz_pct = 0.0%`, `nz_pct = 0.0–0.13%`), while `cs_only` (`0x218` only) rendered cleanly.
- **Root cause:** `1,429 / 1,441` 3D shader pairs in `163310` matched `154623`, yet `0x1c8` missed `early-pipelines.txt` (`51` `VS+PS` ready before 3D vs `642` in `154623`) and `host-pipelines.bin` (`blob_hits` froze at `1657`, `making=498`, `343/367` `VS+PS` pipelines missing, `pso=493` drops/frame under `VICTORY_PIPELINE_WAIT_MS=0`); isolation showed `484/683` bound `0x1c8` PSOs `pending` (`102/856` `0x2b0` key matches) and untranslated Xbox formats.

### Root Fix (`75aa418`: `precompiled.rs`, `device.rs`, `pipeline.rs`, `pipeline/host.rs`, `make.rs`, `draw.rs`, `host.rs`)
1. **DXGI Format Parity (`precompiled.rs`):** applied `crate::resource::pc_format` (`118->45`, `119->46`, `120->47`) to `parse_input_layout` and `depth_format`, and `crate::resource::target_format(pc_format(...))` to `RTFormats` (`963` `dsv=118`, `232` `rt=86`, `12` `rt=67`), matching `GraphicsState::read` in `pipeline/host.rs`.
2. **Depth-Stencil & Blend Tail Parity (`precompiled.rs`):** in `decode_depth_stencil`, set `!stencil_on` `StencilWriteMask = 0` (`646/646` matching `0x2b0` PSOs) and decoded `FrontFace`/`BackFace.StencilFunc` (`dc >> 8` / `dc >> 20`); in `decode_blend`, kept unused tail slots (`i >= num_rt`) at D3D12 defaults instead of hardware-replicated `CB_BLENDn_CONTROL` words. Exact `0x2b0` key matches increased from `102/856` to `527/856`.
3. **Isolation Toggles, Bounded Trace & Test (`device.rs`, `precompiled.rs`):** kept `VICTORY_PRECOMPILED_PSO=0`, `VICTORY_PRECOMPILED_GRAPHICS`, `VICTORY_PRECOMPILED_COMPUTE`, and bounded `VICTORY_PRECOMPILED_TRACE=1`, plus a `0x1c8` regression test in `precompiled.rs`.

### Final Verification (`75aa418`)
- **Live A/B matrix (`verify_live_results.json`, `VICTORY_PRECOMPILED_TRACE=1`):**
  - `both_on_cold` (`world_at=31.8 s`): `0x1c8` `bound=697, built_ok=634, bound_pending=48, exec_psos=628`, `frame-789..821.png` `nz_pct=88.73–88.84%`, `center_nz_pct=100.0%`.
  - `both_on_warm` (`world_at=30.5 s`): `0x1c8` `bound=692, built_ok=679, bound_pending=0, exec_psos=668, total_execs=349,034`, `0x218` `bound=841, built_ok=541, bound_pending=0, total_execs=323,183`, `0x2b0` `bound=179, built_ok=179, total_execs=147,653`; `frame-846..854.png` `nz_pct=88.73–88.82%`, `center_nz_pct=100.0%`, visually matching `both_off_ctrl` (`=0`, `frame-950..958.png` `nz_pct=88.73%`, `center_nz_pct=100.0%`).
- **Sustained live Series S run (`arc_a580_20261203_175331.log`, 3,540+ frames through cutscene + Florida airboat):**
  - **Stability & Precompiled:** `0` TDRs; `0x1c8 decoded=25450 ok=25449 rejected=1`, `0x218 decoded=2689 ok=2689 rejected=0`, `making=0`, `live=2716`.
  - **Frame Times & Memory:** peak cutscene **`13.6 fps`** (`F#1260 73.3 ms`), heavy Florida/airboat **`6.5–6.7 fps`** (`F#3540 152.5 ms`, `draws=3855`, `disp=1524`, `GPU 115.1 ms / dxgi_active~113.1 ms`); `DXGI Dedicated 6490–6623 / 7128–7139 MiB (90.9–92.9%)`, `Shared (PCIe) 3601–3959 MiB`, `buffer_barriers` `queued=24438.5/f -> coalesced=24106.2/f -> emitted=314.9/f`, `write_watch 2.5 ms` (`watch_failed=0`), top remaining GPU hotspot `5dc3b25986622949` (`38.5 ms` in `F#3540`).
- **Pre-docs build & test status reported for `75aa418`:** `cargo clippy --locked -p victory-shader -p victory-gpu --all-targets -- -D warnings` (and `-p victory-gpu --all-targets --features "xess,diagnostics"`) passed with 0 warnings; `cargo test --locked -p victory-gpu --lib` `360 passed, 1 ignored, 1 pre-existing failure` (`igdext::tests::intel_ext_context_is_send_sync_and_concurrent_calls_serialize_safely` at `igdext.rs:2195`); `cargo build --locked --release -p victory --features xess` passed.
