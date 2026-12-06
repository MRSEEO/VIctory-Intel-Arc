# Intel Arc A580 — Water Tiled Light Shaders (`5dc3b25986622949`, `6f225b641c5b0708`) Status

Status as of `2026-12-04` (paused before loop/store-election IR passes to prioritize `HostList::run_deferred` latency work).

## 1. Completed & GPU-Verified Change (Wave-Size-Agnostic Multi-Wave LDS Exchange)

Implemented in [lower.rs](file:///c:/RDPUserFiles/klbf-lab-main/crates/victory-shader/src/emit/lower.rs) and [opt.rs](file:///c:/RDPUserFiles/klbf-lab-main/crates/victory-shader/src/emit/bitcode/opt.rs):

- **Root constraint removed:** Both water tiled light compute shaders (`[8, 8, 1]`, 64 threads, 128 program LDS dwords) previously fell into fixed `[WaveSize(32)]` because `ExchangePlan` only supported pairs of 32-lane waves, forcing `SIMD32` on Intel Arc A580 (32 scalar GRFs/lane cap before spilling into the 8 MB L2 cache).
- **Multi-wave exchange (`ExchangePlan::multi_waves`):**
  - When `WaveSizeMode::Auto`, `wave_agnostic_group_on()`, `group_sync() != 0`, `group == 64`, `host_max_wave() == 32`, `8 <= host_min_wave() < 32`, and no unsectioned fixed-wave instructions are used (`v_mbcnt*`, `v_readlane_b32`/`v_writelane_b32`, `ds_(b)permute`, `v_permlane*`, non-quad `ds_swizzle`, non-quad/non-1D `dpp`, `lane_constant_masks`, general mask-as-data, `AddH`, `f64` wave sums, or wave prefixes):
    - Drops `[WaveSize(32)]` (`self.s.wave_size = None`) so Intel IGC can select `SIMD16` (64 scalar GRFs/lane) or `SIMD8` (128 scalar GRFs/lane).
    - `wave_base()` dynamically steps the entry LDS atomic counter by `dx.op.waveGetLaneCount` (opcode `112`), deriving `wave_id = base >> firstbitLo(w)` and `wave_count = 64 >> firstbitLo(w)` in `wave_info()` (`<= 8` waves on `min_wave = 8`).
    - Implements variable-wave cross-wave exchange paths: `exchange_any()` (via `waveAnyTrue`), `exchange_multi_reduce()` (associative `wave_reduce` across active `0..wave_count` LDS slots), and shared `exchange_first_lanes()` (`try_batch_readfirstlane` + `v_readfirstlane_b32`, unguarded lane-0 load or `waveActiveBallot` + `firstbitLo` winner selection).
    - Extended `Module::fuse_exchanges(..., slot_stride)` in `opt.rs` to fuse independent multi-wave exchanges into a single barrier without assuming stride `2`.
- **Verification (executed & passed):**
  - Added hardware test `emit::wave64_tests::multi_wave_exchange_unlocks_variable_simd_and_runs_on_gpu` in [wave64_tests.rs](file:///c:/RDPUserFiles/klbf-lab-main/crates/victory-shader/src/emit/wave64_tests.rs): `[8, 8, 1]` Wave64 compute shader with 512 B program LDS, `s_barrier`, wave-wide `s_cbranch_scc0`, `WAVE_OR_V7_TO_S7`, and guarded + unguarded `v_readfirstlane_b32`. Asserts `wave_size == None`, `PSV0` range `(0, u32::MAX)`, passes `dxil.dll` validation, compiles on local Intel Arc A580 via `Host::compute_pipeline`, and produces exact expected output across all 64 lanes.

## 2. DXIL Audit Findings (Deferred — Left Untouched)

Audited disassembled DXIL for `5dc3b25986622949` and `6f225b641c5b0708` (`water_light_writers.rs` widens `s_and_saveexec_b64` at 3 froxel loops per shader so barriers/control stay uniform, causing all 64 threads to write `RWTexture3D` in parallel):

1. **Duplicate froxel `RWTexture3D` writes in all 3 loops per shader (`loop1`, `loop2`, `loop3`):**
   - `loop1` (`%6441` / `%10199`): `textureStore` block (`%6462` / `%10220`) is guarded by `%4275` / `%4317`, contains `0` barriers / `0` `Effect::Lanes` / `0` `Effect::Reads`, and has `0` values used outside the store block; Z bounds and stored colors are uniform for lanes satisfying the guard.
   - `loop2` (`%6794` / `%10551`) and `loop3` (`%7151` / `%10905`): Z bounds, handles, and all `value0..value3` operands come purely from exchanged group reductions/uniform cbuffers; `(coord0, coord1)` use `Select(%725/%729, uniform_tile, fallback)` computed from `fptoui(cbuf * pixel_uv)`.
   - All 6 loop exit blocks (`%6537`/`%6871`/`%7229`, etc.) reference induction PHIs from loop headers/latches (never values from inside the store block itself), whereas `block 1005` (per-thread clear) and `block 227`/`7300` (per-pixel writes) depend on `textureGather`/`bufferLoad`/`waveGetLaneIndex` and must keep running on every active lane.
2. **Loop-invariant handle lookups (`hoist_loop_invariants` / LICM):**
   - Each froxel Z-loop recalculates `createHandleFromHeap(..., nonUniform=false)` + `annotateHandle` + `add/lshr/UMin` per Z iteration from loop-invariant inputs.
3. **Planned next step when resuming shader work:**
   - Implement pure `Term::Br(h)` preheader LICM (`hoist_loop_invariants`) and a strict single-writer election pass in `opt.rs` (only when `0` barriers/`Effect::Lanes`/`Effect::Reads` in loop, `handle`/`Z`/`values`/bounds are statically uniform under the active guard, AND runtime `waveActiveAllEqual(coord0, coord1)` holds across active guard lanes -> elect 1 lane via `waveActiveBallot` + `firstbitLo` for the store block so partial/straddling froxel tiles cannot lose writes).
