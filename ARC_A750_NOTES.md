# Intel Arc A750 notes (branch `arc-a750-mesh-rest`)

This branch is [MRSEEO/VIctory-Intel-Arc](https://github.com/MRSEEO/VIctory-Intel-Arc) at `b8006e9` plus one fix that
made it run stably on an Arc A750 8 GB (Ryzen 7 5700X, 32 GB RAM, Windows 11).

## The fix: mesh rest (`crates/victory-gpu/src/mesh_rest.rs`)

Without it the A750 hung with `DXGI_ERROR_DEVICE_HUNG` (0x887A0006) about two minutes into the world. The Intel
driver hangs when a mesh pipeline stays bound on a command list while copies, clears, dispatches or barriers are
recorded after it. A list with a mesh pipeline bound now gets a trivial vertex pipeline (the "rest" pipeline)
before anything else is recorded into it and before it closes. A run of mesh dispatches keeps its single bind.

`VICTORY_MESH_REST`: `off`, `bind` (bind the rest pipeline), or `draw` (bind it and draw one clipped point, for a
driver that only takes in a pipeline at a draw). The default is `bind` on Intel and `off` on other cards.
`launch_arc_a750.cmd` sets `draw`, which is what was tested.

Ported by hand from PR #546 of trustno1-coder/VIctory-NVIDIA
(https://github.com/trustno1-coder/VIctory-NVIDIA/pull/546). Changed files:
`mesh_rest.rs` (new), `lib.rs`, `host.rs` (`HostList::leave_mesh`, `mesh_bound`, `rests`), `draw.rs`, and `list.rs`
(`with_state` / `host_list` leave the mesh pipeline; `*_keeping_mesh` variants for binding-only calls, state
setters and mesh dispatches).

## Also added: `VICTORY_LEAVE_OUT`

`pipeline/make.rs` reads a comma-separated list of pipeline hashes from `VICTORY_LEAVE_OUT` and leaves those
pipelines out. It does nothing unless the variable is set. On this PC the VIctory-INTEL leave-out list gave dark
rooms with orange blotches and no fps gain, so it is not used.

## Results on this PC

- No hang for 15+ minutes (before: hang at about 2 minutes).
- 6-9 fps in the world with the Windows "High performance" power plan (3-5 fps on Balanced).
- The frame is limited by the CPU work in the layer (draw encoding about 250 ms of thread time per frame, submit
  preparation 50-150 ms on one thread); the GPU is about 50% busy.

Tried and not kept: `VICTORY_XESS_FG=1` (crash at start), `VICTORY_TURBO_THREADS=10` with
`VICTORY_REAPER_THREADS=6` (no gain), `VICTORY_AMBIENT=1`, `KLBF_REBAR_UPLOAD=1` (no gain).

## Build and run

```
cargo build --release -p victory --features xess
```

It needs the same runtime files as the base fork: Agility SDK `D3D12Core.dll` 1.620.2 in `D3D12\`, DXC 1.9
(`dxil.dll`, `dxcompiler.dll`) in the repo root, and the XeSS 2.1.1 DLLs in `xess\`. Run the full shader pre-build
once (`launch_arc_a750.cmd --prebuild-all <game exe>`, about 20 minutes), then `launch_arc_a750.cmd <game exe>`.
No game files are included; you need your own copy.
