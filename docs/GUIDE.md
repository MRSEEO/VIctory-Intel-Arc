# Setup & Running Guide (Windows 10 / 11 — Intel Arc, AMD & NVIDIA)

This guide walks through building and running this Xbox Series X|S (Scarlett) compatibility layer from scratch on Windows 10 or Windows 11. **No game files or proprietary SDK DLLs are included** — you supply your own legally obtained Xbox Series X|S title files and official vendor runtime DLLs.

In the examples below, replace **`C:\Titles\MyXboxTitle`** and **`<title>.exe`** with the folder and executable path of your own Xbox Series X|S title.

---

## 1. Requirements

- **OS:** Windows 10 x64 (19045+) or Windows 11 x64.
- **GPU:** DirectX 12 GPU with Shader Model 6.6 support.
  - Tested on **Intel Arc A580 8 GB (Xe-HPG / Alchemist)** on Windows 10 with **Resizable BAR (ReBAR) enabled in BIOS**.
  - Upstream base also tested on **AMD Radeon RX 9070 XT / RX 6800 / RX 6900 XT** and **NVIDIA RTX** GPUs.
- **RAM:** **32 GB RAM** recommended (or 16 GB RAM + a 32–48 GB Windows page file; heavy titles commit ~20+ GB).
- **Disk Space:** ~15 GB free for build tools, Rust artifacts, and the per-PSO shader cache (`%LOCALAPPDATA%\victory\cache`).

### Windows Page File (required on 16 GB RAM systems)

```powershell
SystemPropertiesPerformance.exe
```

Go to **Advanced** -> **Virtual memory: Change...** -> set **Custom size** (Initial `32768` MB, Maximum `49152` MB) on your fastest SSD -> **Set** -> **OK** -> restart Windows.

---

## 2. Install Build Tools (once)

Open **PowerShell** and install Git, Rust, and Microsoft C++ Build Tools via `winget`:

```powershell
winget install --id Git.Git -e --source winget
winget install --id Rustlang.Rustup -e --source winget
winget install --id Microsoft.VisualStudio.2022.BuildTools -e --source winget --override "--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
```

Close and reopen PowerShell so `git` and `cargo` are on `PATH`.

---

## 3. Build `victory.exe`

```powershell
# Recommended build with optional Intel XeSS-SR (XMX) + XeLL support:
cargo build --release -p victory --features xess

# Standard build (without XeSS support):
cargo build --release -p victory
```

Output binary: `target\release\victory.exe`.

---

## 4. Download Required Official Runtime DLLs (Windows 10 / Intel Arc)

Because proprietary vendor binaries are never committed to this repository (see [docs/asset-policy.md](asset-policy.md)), place the official runtime DLLs in the repository root (or beside `victory.exe`, or point environment variables at them):

| Component | Required Files | Minimum / Tested Version | Placement |
| :--- | :--- | :--- | :--- |
| **Microsoft DirectX 12 Agility SDK** *(required on Windows 10)* | `D3D12Core.dll` *(optional: `d3d12SDKLayers.dll` for debug)* | `1.614+` *(tested: `1.620.2`)* | `<repo>\D3D12\` (or `VICTORY_D3D12_SDK_PATH`) |
| **DirectX Shader Compiler (DXC)** *(required)* | `dxil.dll` + `dxcompiler.dll` | **`1.8` or `1.9`** *(tested: `1.9.2609.5`; Win10 SDK `1.7` is rejected)* | `<repo>\` (or `VICTORY_DXC_DIR`) |
| **Intel XeSS 2 SDK** *(optional, for `--features xess`)* | `libxess.dll`, `libxell.dll` *(optional: `libxess_fg.dll`)* | XeSS 2.x ([github.com/intel/xess](https://github.com/intel/xess)) | `<repo>\xess\` (or `VICTORY_XESS_DIR`) |
| **AMD FidelityFX SDK** *(optional, if using AMD FSR instead of XeSS)* | `amd_fidelityfx_loader_dx12.dll` (`Kits\FidelityFX\signedbin`) | FidelityFX SDK v2.4.0 ([GPUOpen](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/releases)) | Set `VICTORY_FFX_DIR` |

> **Auto-discovery order:**
> - `D3D12Core.dll`: `VICTORY_D3D12_SDK_PATH` -> `<exe_dir>\D3D12` -> `<exe_dir>` -> up to 3 parent directories -> `<cwd>\D3D12`.
> - `dxil.dll` + `dxcompiler.dll`: `VICTORY_DXIL` -> `VICTORY_DXC_DIR` -> `<exe_dir>` / `<exe_dir>\D3D12` -> up to 3 parent directories -> `<cwd>`.
> - `libxess.dll` / `libxell.dll`: `VICTORY_XESS_DIR` -> `<exe_dir>\xess` -> `<exe_dir>` -> up to 3 parent directories -> `<cwd>\xess`.

---

## 5. Pre-Build Shaders & Launch on Intel Arc A580

The bundled [launch_arc_a580.cmd](../launch_arc_a580.cmd) script configures all verified **Intel Arc A580 8 GB + Windows 10** Series S defaults (`VICTORY_CONSOLE=series-s`, `1M` descriptor heap cap, `VICTORY_WAVE_SIZE_MODE=auto`, `VICTORY_SHADER_OPT=63`, `VICTORY_PRECOMPILED_PSO=1`, `VICTORY_TEXTURE_MAX_DIM=1024`, `VICTORY_TEXTURE_BUDGET_MB=3200`, `VICTORY_RENDER_PASS=0`, `VICTORY_TABLE_MEMO=1`, `VICTORY_LATE_WAIT=2`, `VICTORY_INTEL_CACHED_BLOB=auto`, `VICTORY_XESS=1`, `VICTORY_XESS_QUALITY=performance`, `VICTORY_XELL=1`).

On Arc A580 (Series S 720p -> 1080p XeSS Performance, `arc_a580_20261203_175331.log`), this profile reaches **12.0–13.6 fps** in cutscenes and **6.5–6.9 fps** stably through the heavy outdoor/boat scene (`DXGI Dedicated 6.3–6.6 GiB`, `Shared 3.5–3.9 GiB`, **0 TDRs**).

### Step 1 — Pre-build early pipelines (recommended once after every update)

```cmd
launch_arc_a580.cmd --prebuild-fast "C:\Titles\MyXboxTitle\shaders.rpf"
```

- `--prebuild-fast`: fast 4-shard Stage-1 compile of `early-pipelines.txt` (Stage-2 ISA upgrades finish asynchronously in-game).
- `--prebuild`: 4-shard Stage-2 `wait` compile of `early-pipelines.txt`.
- `--prebuild-all`: full shader-pack compile (takes longer; automatically catches Intel IGC hangs at 90 s, records them to `warm-bad.txt`, and resumes).

### Step 2 — Run the title

```cmd
launch_arc_a580.cmd "C:\Titles\MyXboxTitle\<title>.exe"
```

Or skip pre-world startup Bink videos:

```cmd
launch_arc_a580.cmd --no-intro "C:\Titles\MyXboxTitle\<title>.exe"
```

You can also set `VICTORY_GAME_EXE` or `VICTORY_GAME_DIR` once in your shell instead of passing the path every time. Full session logs are saved to `%LOCALAPPDATA%\victory\logs\arc_a580_<timestamp>.log`.

### Useful Overrides (A/B Testing)

| Variable | Default in Launcher | Description |
| :--- | :--- | :--- |
| `VICTORY_D3D12_DRED` / `VICTORY_DRED_MARKERS` | `0` / `0` | Crash/TDR telemetry (`0` by default for normal FPS runs; set `1` when debugging a TDR). |
| `VICTORY_LATE_WAIT` | `2` | Pipeline submission wait depth (`2` = verified Series S balance; reduce to `0` if troubleshooting hangs). |
| `VICTORY_PRECOMPILED_PSO` | `1` | Precompiled Xbox `0x1c8`/`0x218` PSO decoders (`0` restores legacy `E_NOTIMPL` stream-only fallback; `VICTORY_PRECOMPILED_GRAPHICS`/`_COMPUTE` isolate slots). |
| `VICTORY_AMBIENT` | `0.5` | Indirect lighting stand-in while RT/BVH is off (`constant:0.35` for dark interiors, `0` when RT is on). |
| `VICTORY_XESS` / `VICTORY_XESS_QUALITY` | `1` / `performance` | Intel XeSS-SR (`performance` / `balanced` / `quality`); set `0` to fall back to `VICTORY_FFX_DIR` or `VICTORY_FFX_SIMPLE=1`. |
| `VICTORY_XESS_FG` | `0` | Experimental strict 1:1 XeSS Frame Generation (`libxess_fg.dll` required). |
| `VICTORY_VIEW_BYTES` / `VICTORY_HEAP_SYNC` / `VICTORY_VIEW_GUARD` | `1` / `1` / `1` | Core 3D geometry/prop coherence passes (set `0` individually only for A/B bisection). |
| `VICTORY_SKIP_INTRO` | `0` | `--no-intro` sets `3` (skips up to 3 pre-world Bink startup videos). |

---

## 6. Running on AMD / NVIDIA GPUs

This fork preserves full compatibility with AMD and NVIDIA GPUs. For AMD Radeon cards (e.g., RX 9070 XT / RX 6800 / RX 6900 XT), you can use the upstream KLBF Lab settings:

```powershell
$env:VICTORY_SHADER_OPT = '0'
$env:VICTORY_SKIP_PIPELINES = (Get-Content docs\klbf\skip-amd.txt -Raw).Trim()
$env:VICTORY_LATE_WAIT = '1'
$env:VICTORY_WIDE_BACK = '1'
$env:VICTORY_PIPELINE_WAIT_MS = '24'
$env:VICTORY_RELAY_COPY_QUEUE = '0'
$env:VICTORY_FFX_DIR = 'C:\FidelityFX-SDK\Kits\FidelityFX\signedbin'

target\release\victory.exe translate --cache --pipelines --jobs 8 C:\Titles\MyXboxTitle\shaders.rpf
target\release\victory.exe run --console series-s C:\Titles\MyXboxTitle\<title>.exe --execute
```

---

## 7. Troubleshooting

| Symptom | Fix |
| :--- | :--- |
| DXC version error (`DXC 1.7 rejected`) | Place **DXC 1.8 or 1.9** (`dxil.dll` + `dxcompiler.dll`) in the repo root or set `VICTORY_DXC_DIR`. |
| `0x80070057` on root signatures on Windows 10 | Ensure **Agility SDK 1.614+ (`D3D12Core.dll`)** is in `D3D12\` or set `VICTORY_D3D12_SDK_PATH`. |
| `amd_fidelityfx_loader_dx12.dll not found` | Either build with `--features xess` + place `libxess.dll`/`libxell.dll` in `xess\`, set `VICTORY_FFX_DIR`, or run with `VICTORY_FFX_SIMPLE=1`. |
| Crash ~3 seconds after launch / OOM | Increase Windows page file to 32–48 GB and close background browsers/apps. |
| `X3506` or `vs_5_1` compiler error | Copy x64 `d3dcompiler_47.dll` from a recent Windows SDK (`Redist\D3D\x64`) beside `victory.exe`. |
| Stale cache errors after updating | Delete `%LOCALAPPDATA%\victory\cache\pipelines` and re-run `launch_arc_a580.cmd --prebuild-fast`. |
| Device removed / TDR after ~1 minute | Set `VICTORY_LATE_WAIT=0`, `VICTORY_D3D12_DRED=1`, `VICTORY_DRED_MARKERS=1`, and open an issue with `%LOCALAPPDATA%\victory\logs\arc_a580_*.log`. |
| Controller not responding | Plug in the controller **before** launching `victory.exe`. |

---

## 8. Linux / Proton (Community Notes)

Primary testing is on Windows 10/11, though community testers have run the upstream base under Wine/Proton on AMD GPUs:

- Slow frames while `wineserver` pegs a CPU core: use a Wine build with tree-based view tracking ([CachyOS/wine-cachyos#50](https://github.com/CachyOS/wine-cachyos/pull/50)).
- `X3506` / `vs_5_1` errors: place x64 `d3dcompiler_47.dll` next to `victory.exe` and set `d3dcompiler_47=n,b` in Wine DLL overrides.
