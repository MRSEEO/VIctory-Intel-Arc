<p align="center"><img src="docs/klbf/logo.svg" width="110" alt="VIctory Arc Port"></p>
<h1 align="center">VIctory — Intel Arc (Xe-HPG) &amp; Windows 10 Agility SDK Fork</h1>
<p align="center">
  <img src="https://img.shields.io/badge/platform-Windows%2010%20%2F%2011%20x64-0078D6" alt="Windows 10 / 11 x64">
  <img src="https://img.shields.io/badge/primary%20target-Intel%20Arc%20A580%208%20GB-0068B5" alt="Intel Arc A580 8 GB">
  <img src="https://img.shields.io/badge/D3D12-Agility%20SDK%201.620%20%2B%20DXC%201.9-2ea44f" alt="Agility SDK 1.620 + DXC 1.9">
  <img src="https://img.shields.io/badge/upscaler-Intel%20XeSS%202%20(XMX)%20%2B%20XeLL-0068B5" alt="Intel XeSS 2 + XeLL">
  <img src="https://img.shields.io/badge/license-GPL--3.0-555" alt="GPL-3.0">
</p>

<p align="center">
  <b>An open-source Xbox Series X|S (Scarlett) GDK &amp; D3D12.X compatibility layer for Windows PCs, actively ported and stress-tested for Intel Arc (Xe-HPG / Alchemist) GPUs on Windows 10 with DirectX 12 Agility SDK, DXC 1.8/1.9, and optional Intel XeSS-SR (XMX) + XeLL.</b>
</p>

This repository runs **any legally obtained Xbox Series X|S (Scarlett) title** natively on Windows by translating console runtime APIs (`kernelx`, `xgameruntime`, DirectStorage, `d3d12_xs` -> host D3D12) and compiling RDNA2 console shaders to Shader Model 6.6 DXIL.

While the upstream forks primarily targeted high-VRAM AMD RDNA3/4 and NVIDIA RTX 40/50 cards on Windows 11, this fork focuses on **Intel Arc A580 8 GB (Xe-HPG, 8 MB L2, 1M descriptor heap cap, no hardware FP64 / barycentrics / 64-bit typed atomics) on Windows 10**, while keeping full compatibility with AMD and NVIDIA GPUs.

> [!IMPORTANT]
> **No game files or proprietary vendor DLLs are included in this repository.** You supply your own legally obtained Xbox Series X|S title dump and official runtime DLLs (Microsoft Agility SDK, DXC 1.8/1.9, and optionally Intel XeSS 2 SDK or AMD FidelityFX SDK). Rule #1 is strictly enforced by [`cargo xtask policy`](docs/asset-policy.md).

---

## Documentation Map

| Document | Contents |
| :--- | :--- |
| **[docs/ROADMAP.md](docs/ROADMAP.md)** | **What is completed vs. what still needs fixing**, prioritized engineering tasks, and high-impact PR ideas |
| **Complete technical changelog** ([docs/ARC_A580_PORT_LOG.md](docs/ARC_A580_PORT_LOG.md)) | Full engineering log (Phases 1–5, Batches 1–2B & F-1/F-2, Batch E-2) and live telemetry on Intel Arc A580 8 GB |
| **[docs/ARC_A580_SHADER_PLAN.md](docs/ARC_A580_SHADER_PLAN.md)** | Breakdown of remaining `0x80070057` hardware-limited pipelines, `warm-bad.txt` IGC hangs, and RT/BVH plan |
| **[docs/GUIDE.md](docs/GUIDE.md)** | Step-by-step build, official DLL placement, shader pre-build, launch options, and troubleshooting guide |
| **[docs/architecture.md](docs/architecture.md)** | High-level crate architecture (`victory-gpu`, `victory-shader`, `victory-hle`, `victory-loader`, `victory-formats`) |
| **[docs/asset-policy.md](docs/asset-policy.md)** | Strict zero-asset repository policy and enforcement rules (`cargo xtask policy`) |
| **[docs/klbf/MEASUREMENT.md](docs/klbf/MEASUREMENT.md)** &amp; **[docs/klbf/results.md](docs/klbf/results.md)** | Shared frame-rate benchmarking methodology (`tools/fps-session.py`) and upstream KLBF Lab AMD test logs |

---

## Current Status on Intel Arc A580 8 GB (Windows 10 19045)

Tested on **Intel Arc A580 8 GB (`0x8086:0x56A2`, driver `32.0.101.9175`, ReBAR ON)**, Windows 10 x64 (`10.0.19045`), Agility SDK `1.620.2`, DXC `1.9.2609.5`, Intel XeSS 2 SDK (`--features xess`).

### What Passes Today

| Area | Status | Verified Result |
| :--- | :---: | :--- |
| **Windows 10 Agility SDK &amp; DXC 1.8/1.9** | ✅ Passes | Explicit `ID3D12SDKConfiguration1::CreateDeviceFactory` + title/host SM 6.6 root-signature serialization; rejects legacy Win10 DXC 1.7 |
| **1M Descriptor Heap &amp; 2048 Sampler Heap** | ✅ Passes | Clamped `1,000,000` CBV/SRV/UAV heap (`indexed_slots`), `STRIDE_CBV` + `VIEW_INTEGER\|VIEW_SIGNED` (`STRIDE_ABI_VERSION=3`), 2048 sampler heap |
| **Intro, Menus &amp; 2D UI Composition** | ✅ Passes | 30 fps, retail 72-byte `PresentX` plane composition, sharp 2D UI (`VICTORY_TEXTURE_MAX_DIM=1024`), optional `--no-intro` (`VICTORY_SKIP_INTRO=1`) |
| **Live 3D Frame Rate & Stability** | ✅ Passes | **0 TDRs / 0 crashes** through 3,540+ frames (`12.0–13.6 fps` cutscenes, **6.5–6.9 fps** heavy outdoor/boat scene in `175331.log`); `CS_AliasRead` + `VICTORY_RENDER_PASS=0` + `Batch E-2` |
| **3D Geometry, Props &amp; Outfits** | ✅ Passes | Walls, ceilings, foliage, props, outfits, and terrain intact (`VICTORY_EMPTY_CONSTANTS=null`, `VICTORY_VIEW_BYTES`, `VICTORY_HEAP_SYNC`, `VICTORY_VIEW_GUARD`, `d16` buffers, placed 2D/3D UAVs) |
| **Bindless Texture Streaming (8 GB VRAM)** | ✅ Passes | `tiles.rs` levels-on-demand + COPY-queue `texture/ahead` + `VICTORY_TEXTURE_BUDGET_MB=3200` keep scenes hydrated without blinking (`DXGI Dedicated 6.3–6.6 GiB`, `Shared 3.5–3.9 GiB`) |
| **Intel XeSS-SR (XMX) &amp; XeLL** | ✅ Passes | Live XMX hardware upscaling (`960x540 -> 1920x1080` Performance, `result=0`) + XeLL low-latency markers (`--features xess`) |
| **Per-PSO Cache &amp; Precompiled `0x1c8`/`0x218`** | ✅ Passes | Atomic 256-shard `.pso` cache (`Get Cached Blob`) + 4-shard `--prebuild-fast` + `VICTORY_PRECOMPILED_PSO=1` (`75aa418`, `0` pending warm) |
| **Automated Test Suite &amp; CI Checks** | ✅ Passes | `258+` `victory-shader` + `360/361` `victory-gpu` (`1` pre-existing host `igdext` RAM check, `1` ignored); `0` clippy warnings; `cargo xtask policy` passing |

### Known Issues &amp; What Still Needs Fixing

Full details and concrete engineering tasks live in **[docs/ROADMAP.md](docs/ROADMAP.md)** and **[docs/ARC_A580_SHADER_PLAN.md](docs/ARC_A580_SHADER_PLAN.md)**:

| Issue | Current Impact | Tracking Link |
| :--- | :--- | :--- |
| **Outdoor / Boat Scene GPU &amp; CPU Hotspots (~6.5–6.9 fps)** | Main heavy outdoor bottleneck is water compute `5dc3b25986622949` (`38.5 ms` in `F#3540`), `915ed81ea580a276` (`~6–8 ms`), and host `draw_encode`/`sync_heaps` work across `3.5k–3.9k` draws | [Roadmap — Priority 1](docs/ROADMAP.md#priority-1--further-frame-rate-optimization-outdoorboat-scene--host-cpu) |
| **Dark Shadowed Interiors (No Hardware RT/BVH)** | RT/BVH shaders are intentionally disabled on Intel without BVH (`VICTORY_BVH_BUILDER=0`); indirect lighting relies on `VICTORY_AMBIENT=0.5` | [Roadmap — Priority 3](docs/ROADMAP.md#priority-3--multi-gpu-testing--ray-tracing--bvh-future) |
| **Hardware-Limited `0x80070057` Pipelines (`37` refused / `2` untranslated)** | On Xe-HPG: `AtomicInt64OnTypedResourceSupported == FALSE` (alpha-prepass pairs + `CS_VisHair`), Wave64 LDS lane regions, and FP64 water computes | [Shader Recovery Plan — Group 2](docs/ARC_A580_SHADER_PLAN.md#group-2--driver-0x80070057-e_invalidarg-pipeline-refusals-31-remaining-on-arc-a580) |
| **5 `warm-bad.txt` + `CS_ShadowRenderTiled` IGC Hangs** | Quarantined because Intel IGC hits multi-minute compile times under `SIMD32` GRF spilling; needs DXIL/CFG size reduction | [Shader Recovery Plan — Group 1](docs/ARC_A580_SHADER_PLAN.md#group-1--intel-igc-multi-minute-hangs--compile-time-guards-warm-badtxt--cs_shadowrendertiled) |
| **Disabled `igdext64.dll` Extensions** | `VICTORY_CPU_VISIBLE_VRAM_MB=128` caused `Shared` bloat + texture corruption (kept `0`); `VICTORY_INTEL_THROTTLE=0` kept off (`Get Cached Blob` works ON by default) | [Roadmap — Completed](docs/ROADMAP.md#completed--verified-passing-on-intel-arc-a580-8-gb-win10-19045) |

---

## Quick Start

For full instructions (including Windows page-file setup, AMD/NVIDIA flags, and troubleshooting), see **[docs/GUIDE.md](docs/GUIDE.md)**.

1. **Build** (requires Rust 1.88+ and MSVC Build Tools):
   ```powershell
   cargo build --release -p victory --features xess
   ```
2. **Place official runtime DLLs** (never committed to Git):
   - **DirectX 12 Agility SDK 1.614+** (`D3D12Core.dll`) -> `D3D12\`
   - **DXC 1.8 or 1.9** (`dxil.dll` + `dxcompiler.dll`) -> repository root (Windows 10 SDK DXC 1.7 is rejected)
   - **Intel XeSS 2 SDK** (`libxess.dll`, `libxell.dll`, optional `libxess_fg.dll`) -> `xess\` *(optional; omit or set `VICTORY_XESS=0` to use AMD FidelityFX SDK or simple scaling)*
3. **Pre-build early pipelines once** (recommended after every update):
   ```cmd
   launch_arc_a580.cmd --prebuild-fast "C:\Path\To\Title\shaders.rpf"
   ```
4. **Launch your Xbox Series X|S title**:
   ```cmd
   launch_arc_a580.cmd "C:\Path\To\Title\<title>.exe"
   ```
   *(Add `--no-intro` to skip pre-world startup Bink videos, or set `VICTORY_GAME_EXE` / `VICTORY_GAME_DIR` in your environment.)*

---

## Call for Community Testing &amp; Pull Requests

This project has so far been hardware-verified mainly on **one Intel Arc A580 8 GB (Windows 10)** machine. **Community test reports and Pull Requests are very welcome!**

### What We Would Love Help Testing
- **Intel Arc Alchemist:** A380, A580, A750, A770 (8 GB &amp; 16 GB, Windows 10 &amp; Windows 11, newer Intel driver branches).
- **Intel Arc Battlemage:** B570, B580 (Xe2 — check hardware capability deltas, FP64/atomics/L2 behavior, and whether `CS_AliasRead` is needed on Xe2).
- **Intel Arc iGPUs** (Meteor Lake / Lunar Lake / Arrow Lake) and **AMD / NVIDIA** regression testing.
- **Any Xbox Series X|S titles** — report your GPU, driver version, Windows build, console profile, session length, FPS, log excerpt (`%LOCALAPPDATA%\victory\logs`), and visual/crash findings in an Issue.

### High-Impact PR Opportunities
1. Further optimizing `5dc3b25986622949` (water compute, `38.5 ms` in the heavy outdoor/boat scene) and remaining `draw_encode`/`sync_heaps` CPU work to push outdoor gameplay above `10+ fps`.
2. Emulating 64-bit typed UAV atomics (`AtomicInt64OnTypedResourceSupported == FALSE`, recovering 25 refused pipelines on Xe-HPG), paired-FP32 (`df64`), and safe Wave64 LDS lowering.
3. DXIL size / `phi` reduction passes to un-quarantine `warm-bad.txt` and `CS_ShadowRenderTiled` on Intel IGC.
4. Incremental RT / BVH validation (`VICTORY_BVH_BUILDER=1`) honoring Xe-HPG's 192 KB L1/SLM RTU isolation once outdoor FPS headroom allows.

Before opening a PR, please run the full check suite (matching `.github/workflows/ci.yml`):
```powershell
cargo xtask policy
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
cargo test --workspace --locked
```

---

## Fork Lineage &amp; Credits

This repository is built directly on the open-source work of the Xbox Series X|S compatibility community — thank you to every author and contributor:

- **[@Marvisak](https://github.com/Marvisak)** — **[VIctory](https://github.com/Marvisak/VIctory)**: the original Rust Xbox Series X|S (Scarlett) GDK / D3D12.X compatibility layer and RDNA2 -> DXIL translator.
- **[@PastiiJay](https://github.com/PastiiJay)** — **[KLBF Lab](https://github.com/PastiiJay/klbf-lab)**: our direct base repository (AMD/general rendering stability fixes, `VICTORY_AMBIENT`, plane composition, resilient pipeline pre-build, shared FPS measurement method, and user guide).
- **[@fxceless](https://github.com/fxceless)** (`hyphennn`) — **[victory-fork](https://github.com/fxceless/victory-fork)**: major GPU and shader improvements ported into this build (`pareto-residency`, `shadow::exact` / `VICTORY_VIEW_BYTES`, `VICTORY_HEAP_SYNC`, `VICTORY_VIEW_GUARD`, `d16` integer typed buffers + `SLOT_TABLE_STRIDES`, `resource.rs` Wave32 `lanes.guards`, `rpcrt4` HLE, `CopyTextureRegion` guards, `movie_plane` &amp; `hot_textures`).
- **[@myokex](https://github.com/myokex)** — **[victory-amd](https://github.com/myokex/victory-amd)**: pipeline retention across runs, placed texture sweep, and large-dispatch splitting.
- **[@DexNom](https://github.com/DexNom)** (`STRIDE_CBV` / PR #66) and **[@AvatarManz](https://github.com/AvatarManz)** (2048 sampler heap / PR #121, single-wave group widening / PR #109).
- **[@Geckomacabre](https://github.com/Geckomacabre)** (`vx-layer`), **[@MiamiGame](https://github.com/MiamiGame)** ([XTP](https://github.com/MiamiGame/XTP)), **[@zocram4cc](https://github.com/zocram4cc)**, **[@BrokeAsh](https://github.com/BrokeAsh)**, **[@gmankab](https://github.com/gmankab)**, **[@HandshakeHackin](https://github.com/HandshakeHackin)**, **JappertjeV**, and upstream VIctory PRs (#334, #1271, #1366, #1393, #1599, #1696).

### License

Licensed under **GPL-3.0-or-later** ([LICENSE](LICENSE)), preserving all upstream copyright notices from VIctory, `fxceless/victory-fork`, and KLBF Lab. Product and vendor names (Xbox, DirectX, Intel Arc, XeSS, AMD, NVIDIA) belong to their respective owners; this project is independent and not affiliated with them.
