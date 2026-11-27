//! A console wave64 compute program on a host of 32-lane waves: a wave reduction inside a
//! per-lane branch, with that branch taken wave-wide ([`crate::structure::structure_wide`])
//! so that the two host waves can exchange their halves inside it. Lowered, validated by
//! `dxil.dll` when present, and run on the host GPU when it takes waves of 32.

use std::collections::HashSet;

use super::host::{Dispatch, Host, Root, View};
use super::{HostShader, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{ShaderError, io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

/// 64 threads in one console wave. Each thread t holds the bit `1 << (t >> 1)`; the threads
/// below s0 (a root constant) OR theirs over the wave inside `if (t < s0) { ... }` and store
/// the result to dword 0 of the raw UAV.
/// `skip`: the branch past the body when no thread is below s0: `s_cbranch_execz`, or
/// `s_cbranch_scc0` on the SCC `s_and_saveexec` sets ("some lane is left").
fn program(skip: u32) -> NativeProgram {
    let mut words = vec![
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x2C0C_0081, // v_lshrrev_b32 v6, 1, v0
        0x340E_0B06, // v_lshlrev_b32 v7, v6, v5
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        skip | 23,   // the branch to the restore of EXEC
    ];
    words.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ]);
    native(&words)
}

/// A wave64 compute program of 64 threads (one console wave; the thread index in v0) with 4
/// root constants in s0..s3 and a raw UAV's descriptor in s[8:11], then `body`.
fn native(body: &[u32]) -> NativeProgram {
    native_of(body, true, 64)
}

/// The same for a console of 32-lane waves when `wave64` is not set, with `threads` threads.
fn native_of(body: &[u32], wave64: bool, threads: u32) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
    ];
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1, // 5 user SGPRs: s0..s4
            threads: [threads, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// `program()` for a host of 32-lane waves, with the branches closing `wide` taken wave-wide.
fn lowered(native: &NativeProgram, p: &ir::Program, wide: &HashSet<usize>) -> Result<HostShader, ShaderError> {
    let st = structure::structure_wide(p, wide).expect("structure");
    let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let lowered = lower::lower(&lower::Parts {
        native,
        p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    });
    lower::TEST_HOST_WAVE.set(was);
    let lowered = lowered?;
    Ok(HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views,
    })
}

#[test]
fn a_sum_of_halves_over_the_wave_is_the_consoles_tree_bit_for_bit() {
    // thread t holds the 16-bit float with bits 0x3C00 + 37 t (1.0 and up, with odd
    // mantissas, so that additions round); all of them store the wave's sum
    let mut words = vec![
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00, // v_add_nc_u32 v7, 0x3c00, v7
    ];
    // (the wave OR's words with v_add_f16 for v_or_b32: opcode 50 for 28)
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| if w >> 25 == 28 { w & 0x01FF_FFFF | 50 << 25 } else { w }));
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ]);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert_eq!(p.blocks.iter().flat_map(|b| &b.insts).filter(|i| i.name() == "v_add_f16").count(), 6);
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // the console's sum: lanes 2k and 2k+1, then pairs, ... each addition rounded to 16 bits
    // (to nearest, ties to even); values here are normal numbers
    let wide = |h: u16| f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13);
    let narrow = |f: f32| {
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    let add = |a: u16, b: u16| narrow(wide(a) + wide(b));
    let terms: Vec<u16> = (0..64u16).map(|t| 0x3C00 + 37 * t).collect();
    let mut tree = terms.clone();
    while tree.len() > 1 {
        tree = tree.chunks(2).map(|c| add(c[0], c[1])).collect();
    }
    let in_a_row = terms.iter().copied().reduce(add).unwrap();
    assert_ne!(tree[0], in_a_row, "these terms tell the tree from another order");
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 32?): {e}; not run");
            return;
        }
    };
    let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(1)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    // (the high half is lane 0's term's: zero)
    assert_eq!(out[0][0], u32::from(tree[0]), "tree {:#x}, in a row {in_a_row:#x}", tree[0]);
    eprintln!("ran on the hardware device: the sum {:#x} of the console's tree", tree[0]);
}

/// One `v_add_f16` whose exact result lies between two halves: 1 + 3/1024 (0x3C03) plus 2
/// (0x4000) is 3 + 1.5 steps of that range, which the console rounds up to 0x4202. The
/// host's `f32tof16` may give 0x4201 (toward zero); with `VICTORY_F16_NEAREST=1` the
/// translation gives the console's whatever the host does.
#[test]
fn a_16_bit_sum_rounds_to_nearest_when_asked_to() {
    let words = [
        0x7E0E_02FF,
        0x0000_3C03, // v_mov_b32 v7, 0x3c03
        0x7E0C_02FF,
        0x0000_4000, // v_mov_b32 v6, 0x4000
        0x6400_0D07, // v_add_f16 v0, v7, v6
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ];
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert!(p.blocks.iter().flat_map(|b| &b.insts).any(|i| i.name() == "v_add_f16"));
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for nearest in [false, true] {
        let was = lower::TEST_F16_NEAREST.replace(Some(nearest));
        let shader = lowered(&native, &p, &HashSet::new());
        lower::TEST_F16_NEAREST.set(was);
        let shader = shader.expect("lower");
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        let Ok(host) = Host::new(false) else {
            eprintln!("no SM 6.6 hardware device; not run");
            return;
        };
        let Ok((root, pso)) = host.compute_pipeline(&shader) else {
            eprintln!("the hardware device does not take this program; not run");
            return;
        };
        let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(1)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        let got = out[0][0] & 0xFFFF;
        eprintln!("v_add_f16 0x3c03 + 0x4000 on the hardware device, nearest {nearest}: {got:#x}");
        if nearest {
            assert_eq!(got, 0x4202);
        } else {
            assert!(got == 0x4201 || got == 0x4202, "{got:#x}");
        }
    }
}

#[test]
fn a_wave_or_inside_a_lane_branch_needs_the_branch_wave_wide() {
    for (skip, name) in [(0xBF88_0000, "s_cbranch_execz"), (0xBF84_0000, "s_cbranch_scc0")] {
        a_wave_or_inside(skip, name);
    }
}

fn a_wave_or_inside(skip: u32, name: &str) {
    let native = program(skip);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let branch = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == name))
        .expect("the branch");
    // per lane, the two host waves cannot meet inside the branch
    lower::take_needs();
    let per_lane = lowered(&native, &p, &HashSet::new());
    assert!(
        matches!(&per_lane, Err(ShaderError::Unsupported { what, .. }) if *what == "a wave reduction where not every lane runs"),
        "{:?}",
        per_lane.err()
    );
    // ... and the lowering names the block, around which that branch is the one to widen
    let needs = lower::take_needs();
    let st = structure::structure(&p).expect("structure");
    assert_eq!(lower::branches_around(&st, &needs), Some(vec![branch]));
    // (taken, past the body, when every lane's bit is clear)
    assert_eq!(st.wave_any[branch], Some(false));
    // wave-wide, every lane runs the reduction (EXEC stays a guard on what it does there)
    let wide = HashSet::from([branch]);
    let st = structure::structure_wide(&p, &wide).expect("structure");
    let inside = match p.blocks[branch].exit {
        ir::Exit::Branch { not_taken, .. } => not_taken,
        _ => unreachable!(),
    };
    assert!(st.guards[inside].iter().any(Option::is_some));
    let shader = lowered(&native, &p, &wide).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // On a GPU that takes waves of 32 (two host waves for the console's one): the OR is of
    // both halves, whichever half's lanes take the branch.
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 32?): {e}; not run");
            return;
        }
    };
    // (threads below s0 take the branch; thread t gives bit t >> 1)
    for (below, expected) in [(64u32, u32::MAX), (40, 0x000F_FFFF), (33, 0x0001_FFFF), (10, 0x1F), (1, 1)] {
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if let (RootType::Constants, 0, 0) = (u.root, u.slot, u.dword) {
                ud[u.index as usize] = below;
            }
        }
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(1)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        assert_eq!(out[0][0], expected, "{name}: {below} threads in the branch");
    }
    eprintln!("ran on the hardware device ({name}): the OR of both halves in every case");
}

/// Runs `shader` on the hardware device with the root constants `s0`, `s1` and gives dword 0
/// of the UAV; None (and a line) without a device that takes it.
fn on_the_card(shader: &HostShader, constants: [u32; 2]) -> Option<u32> {
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return None;
    };
    let Ok((root, pso)) = host.compute_pipeline(shader) else {
        eprintln!("the hardware device does not take this program; not run");
        return None;
    };
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if let (RootType::Constants, 0, d @ 0..=1) = (u.root, u.slot, u.dword) {
            ud[u.index as usize] = constants[d as usize];
        }
    }
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(1)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    Some(out[0][0])
}

/// A 32-lane console wave. A register holds a lane mask on one path (the lanes below s0)
/// and a number on the other, and is read as a number after the join, as the trace programs
/// keep their lanes' masks and their node numbers on one stack
/// (`deferred_tiled:CS_LaserLightShadowRaytracing`, s46 at 0x104, 0x75c and 0x188). The
/// mask arrives as the ballot of its lanes.
#[test]
fn a_lane_mask_joined_with_a_number_is_read_as_the_number_it_is() {
    let words = [
        0x7D88_0000, // v_cmp_gt_u32 vcc_lo, s0, v0
        0xBE94_036A, // s_mov_b32 s20, vcc_lo
        0xBF06_8001, // s_cmp_eq_u32 s1, 0
        0xBF85_0001, // s_cbranch_scc1 over the next
        0xBE94_0385, // s_mov_b32 s20, 5
        0x7E00_0214, // v_mov_b32 v0, s20
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ];
    let native = native_of(&words, false, 32);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for (below, other, expected) in [(32u32, 0u32, u32::MAX), (10, 0, 0x3FF), (0, 0, 0), (10, 1, 5)] {
        let Some(got) = on_the_card(&shader, [below, other]) else { return };
        assert_eq!(got, expected, "{below} lanes in the mask, s1 = {other}");
    }
    eprintln!("ran on the hardware device: the mask's bits, or the number");
}

/// A 32-lane console wave. `if (t < s0) { ... SCC = (s1 == 7) }` and a branch on SCC after
/// the join: the skip brings the SCC of `s_and_saveexec` ("some lane is left") along
/// (`rtdirectionalshadows:CS_RTShadowTrace32HQ_TiledFarOnly`, 0x360-0x39c). On the console
/// the skip is taken by the wave, so with some lane inside every lane sees the inner test.
/// A lane that skipped on its own would see "some lane is left" instead: refused per lane,
/// right with the branch taken wave-wide. Lane 31 stores what it saw.
#[test]
fn scc_of_a_mask_operation_joined_with_a_scalar_test_needs_the_skip_wave_wide() {
    let words = [
        0x7D88_0000, // v_cmp_gt_u32 vcc_lo, s0, v0
        0xBE8D_3C6A, // s_and_saveexec_b32 s13, vcc_lo
        0xBF88_0001, // s_cbranch_execz over the next
        0xBF06_8701, // s_cmp_eq_u32 s1, 7
        0xBEFE_030D, // s_mov_b32 exec_lo, s13
        0xBF85_0002, // s_cbranch_scc1 to "seven"
        0x7E0A_0281, // v_mov_b32 v5, 1
        0xBF82_0001, // s_branch over the next
        0x7E0A_0282, // seven: v_mov_b32 v5, 2
        0x7DA4_009F, // v_cmpx_eq_u32 exec_lo, 31, v0
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | 5 << 8, // buffer_store_dword v5, off, s[8:11], 0
    ];
    let native = native_of(&words, false, 32);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let branch = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execz"))
        .expect("the skip");
    lower::take_needs();
    let per_lane = lowered(&native, &p, &HashSet::new());
    assert!(
        matches!(&per_lane, Err(ShaderError::Unsupported { what, .. }) if *what == "a lane mask read as data"),
        "{:?}",
        per_lane.err()
    );
    let st = structure::structure(&p).expect("structure");
    assert_eq!(lower::branches_around(&st, &lower::take_needs()), Some(vec![branch]));
    let shader = lowered(&native, &p, &HashSet::from([branch])).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    // (lanes below s0 inside, s1) -> what lane 31 stores: 2 if SCC was set at the branch
    for (below, s1, expected) in [(0u32, 7u32, 1u32), (10, 7, 2), (10, 3, 1), (32, 3, 1), (32, 7, 2)] {
        let Some(got) = on_the_card(&shader, [below, s1]) else { return };
        assert_eq!(got, expected, "{below} lanes inside, s1 = {s1}");
    }
    eprintln!("ran on the hardware device: the inner test's SCC for every lane once some lane is inside");
}

/// Reads `(min, max)` wave lane counts from a translated DXIL container's `PSV0`.
fn psv_wave_range(dxil: &[u8]) -> (u32, u32) {
    let c = crate::dxbc::Container::parse(dxil).expect("parse DXIL container");
    let psv = c.part(crate::dxbc::FourCC::PSV0).expect("PSV0 part").data;
    // Byte 0..4: info size (48); info starts at byte 4; WaveLaneCountMin/Max at info[16..24].
    let min = u32::from_le_bytes(psv[20..24].try_into().unwrap());
    let max = u32::from_le_bytes(psv[24..28].try_into().unwrap());
    (min, max)
}

fn lower_with_host(
    native: &NativeProgram,
    min_wave: u32,
    max_wave: u32,
    mode: lower::WaveSizeMode,
) -> lower::Lowered {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, native).expect("io::raise");
    let prev_min = lower::TEST_HOST_MIN_WAVE.replace(Some(min_wave));
    let prev_max = lower::TEST_HOST_WAVE.replace(Some(max_wave));
    let prev_mode = lower::TEST_WAVE_SIZE_MODE.replace(Some(mode));
    let out = lower::lower(&lower::Parts {
        native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    });
    lower::TEST_HOST_MIN_WAVE.set(prev_min);
    lower::TEST_HOST_WAVE.set(prev_max);
    lower::TEST_WAVE_SIZE_MODE.set(prev_mode);
    out.expect("lower")
}

/// Verifies static cross-lane analysis + `WaveLaneCountMin = 8` (Intel Arc A580 `8..32`):
/// - Independent CS omits `[WaveSize(32)]` in `Auto` (PSV0 `0..u32::MAX`) so IGC picks SIMD16/8.
/// - `Force32` A/B mode forces `[WaveSize(32)]` (PSV0 `32..32`).
/// - Small-group CS (`threads = [8, 1, 1]`) with LDS omits `[WaveSize(32)]` in `Auto` because
///   8 threads already fit inside a single SIMD8 wave, whereas `Legacy` forced `WaveSize(32)`.
/// - `v_permlane16_b32` (cross-lane) correctly retains `[WaveSize(32)]` in `Auto`.
#[test]
fn independent_cs_omits_wave_size_and_force32_emits_it() {
    // Pure independent CS: v0 = s0 + 1; store v0 to UAV.
    let plain_words = [
        0x4A00_0081, // v_add_nc_u32 v0, 1, v0
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ];
    let plain = native_of(&plain_words, false, 64);
    let auto = lower_with_host(&plain, 8, 32, lower::WaveSizeMode::Auto);
    assert_eq!(auto.wave_size, None, "independent CS must omit [WaveSize]");
    assert_eq!(psv_wave_range(&auto.dxil), (0, u32::MAX));
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut auto.dxil.clone()).expect("Auto DXIL validation");
    }

    let forced = lower_with_host(&plain, 8, 32, lower::WaveSizeMode::Force32);
    assert_eq!(forced.wave_size, Some(32), "Force32 A/B mode must emit [WaveSize(32)]");
    assert_eq!(psv_wave_range(&forced.dxil), (32, 32));
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut forced.dxil.clone()).expect("Force32 DXIL validation");
    }

    // Small group (8 threads <= WaveLaneCountMin=8) declaring LDS: fits in 1 SIMD8 wave.
    let mut small_lds = native_of(&plain_words, false, 8);
    if let StageIo::Cs(cs) = &mut small_lds.io {
        // rsrc2 bits 15..23 encode lds_size in 512-byte blocks -> 1 block = 128 dwords.
        cs.rsrc2 |= 1 << 15;
    }
    let small_auto = lower_with_host(&small_lds, 8, 32, lower::WaveSizeMode::Auto);
    assert_eq!(
        small_auto.wave_size, None,
        "group <= WaveLaneCountMin (8) with LDS fits in 1 SIMD8 wave without [WaveSize(32)]"
    );
    let small_legacy = lower_with_host(&small_lds, 8, 32, lower::WaveSizeMode::Legacy);
    assert_eq!(
        small_legacy.wave_size,
        Some(32),
        "Legacy mode retains old one_wave && lds_dwords > 0 heuristic"
    );

    // Cross-lane `v_permlane16_b32` MUST keep [WaveSize(32)] even in Auto mode.
    let permlane_words = [
        0xD777_0001,
        0x0201_0100, // v_permlane16_b32 v1, v0, 0, 0
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | 1 << 8, // buffer_store_dword v1, off, s[8:11], 0
    ];
    let permlane = native_of(&permlane_words, false, 32);
    let pl_auto = lower_with_host(&permlane, 8, 32, lower::WaveSizeMode::Auto);
    assert_eq!(
        pl_auto.wave_size,
        Some(32),
        "v_permlane16_b32 requires fixed [WaveSize(32)]"
    );
    assert_eq!(psv_wave_range(&pl_auto.dxil), (32, 32));
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut pl_auto.dxil.clone()).expect("v_permlane DXIL validation");
    }
}

/// If `bitcode::opt` eliminates a dead cross-lane operation and there is no
/// fixed-wave LDS dependency, `Shader::optimise_module()` must prune `wave_size`
/// back to `None` in `Auto` mode.
#[test]
fn post_opt_dead_wave_op_prunes_wave_size() {
    // v_permlane16_b32 writes v1, which is NEVER stored; only constant 7 is stored.
    let words = [
        0xD777_0001,
        0x0201_0100, // v_permlane16_b32 v1, v0, 0, 0 (dead!)
        0x7E04_0287, // v_mov_b32 v2, 7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | 2 << 8, // buffer_store_dword v2, off, s[8:11], 0
    ];
    let prog = native_of(&words, false, 32);
    let out = lower_with_host(&prog, 8, 32, lower::WaveSizeMode::Auto);
    assert!(!out.wave_ops, "dead v_permlane should be removed by bitcode::opt");
    assert_eq!(
        out.wave_size, None,
        "pruned dead wave op must also drop [WaveSize(32)] so IGC can use SIMD16/8"
    );
    assert_eq!(psv_wave_range(&out.dxil), (0, u32::MAX));
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut out.dxil.clone()).expect("pruned DXIL validation");
    }
}

/// Audits `lane_bit` for 64-bit `EXEC` / constant lane masks on a Wave32 host:
/// selects `0x1111_1111` vs `0x2222_2222` using a 64-bit scalar mask with bits
/// set ONLY in the upper half (`s[16:17] = 0xFFFF_0000_0000_0000`, console lanes
/// `48..63`). Under Wave32 (`host_max_wave = 32`), `lane_bit` must use
/// `console_lane()` (`0..63`) so `lane < 32` does NOT fold to true and only
/// console lanes `48..63` observe the true branch.
#[test]
fn wave64_exec_constant_upper_half_mask_activates_only_upper_lanes_on_wave32() {
    // Build scalar 64-bit mask s[16:17] = (lo=0x0000_0000, hi=0xFFFF_0000) -> lanes 48..63.
    // v_cndmask_b32 v2, 0, 1, s[16:17] -> 1 for lanes 48..63, 0 for lanes 0..47.
    // Store v2 into UAV dword [v0] (each thread writes its own slot).
    let words = [
        0xBE90_0380, // s_mov_b32 s16, 0
        0xBE91_03FF,
        0xFFFF_0000, // s_mov_b32 s17, 0xFFFF0000
        0xD501_0002,
        0x0041_0280, // v_cndmask_b32 v2, 0, 1, s[16:17]
        0x3406_0082, // v_lshlrev_b32 v3, 2, v0
        0xE070_1000,
        0x8002_0203, // buffer_store_dword v2, v3, s[8:11], 0 offen
    ];
    let prog = native(&words);
    let out = lower_with_host(&prog, 8, 32, lower::WaveSizeMode::Auto);
    assert_eq!(out.wave_size, Some(32));
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut out.dxil.clone()).expect("DXIL validation failed");
    }
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: out.dxil,
        user_data: out.user_data,
        samplers: out.samplers,
        static_samplers: Vec::new(),
        root_cbvs: out.root_cbvs,
        root_srvs: out.root_srvs,
        root_uavs: out.root_uavs,
        root_indexed_views: Vec::new(),
    };
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let Ok((root, pso)) = host.compute_pipeline(&shader) else {
        eprintln!("hardware device refused shader; not run");
        return;
    };
    let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    let res = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(64)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    for lane in 0..64usize {
        let want = u32::from(lane >= 48);
        assert_eq!(
            res[0][lane], want,
            "64-bit upper-half mask lane {lane}: expected {want}, got {}",
            res[0][lane]
        );
    }
}

/// Probes `(WaveLaneCountMin, WaveLaneCountMax)` on the hardware GPU (expecting `8..32` on Arc A580).
#[test]
fn host_wave_lane_counts_probe() {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (min, max) = host
        .wave_lane_counts()
        .expect("OPTIONS1 WaveLaneCountMin/Max query must succeed");
    assert!(min.is_power_of_two() && max.is_power_of_two() && min <= max, "{min}..{max}");
    eprintln!("hardware GPU wave lane range: {min}..{max}");
}

/// Regression test for the `CS_SortRayTiles` (`a1bf269d5b19f025`) TDR on Intel Arc A580:
/// a 256-thread console wave64 compute shader with LDS + cross-half wave ops (`split_lds`)
/// and a per-lane divergent do-while loop containing `ds_add_u32`.
///
/// Previously `lane_regions` used non-strict post-dominance (`pdom[d]` includes `d`), so a
/// loop branch block `d` reachable from its own back edge was falsely treated as an all-lane
/// block (`all[d] == true`), causing `split_lds` to emit `dx.op.barrier(80, 9)` inside the
/// divergent loop and deadlock the 8 Wave32 waves of the workgroup.
#[test]
fn divergent_loop_lds_atomic_has_no_barrier_inside_loop_and_runs_on_gpu() {
    let words = [
        // v1 = 0 (LDS address 0), v2 = 1 (increment), v3 = 0 (iter)
        0x7E02_0280, // v_mov_b32 v1, 0
        0x7E04_0281, // v_mov_b32 v2, 1
        0x7E06_0280, // v_mov_b32 v3, 0
        // Trigger `exchange` + `split_lds` (cross-half wave op, just like CS_SortRayTiles).
        0xD765_0007,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v7, -1, 0
        0xD766_0007,
        0x0002_0EC1, // v_mbcnt_hi_u32_b32 v7, -1, v7
        // Zero @lds[0] and synchronize group.
        0xD834_0000,
        0x0000_0101, // ds_write_b32 v1, v1
        0xBF8A_0000, // s_barrier
        // v5 = (v0 & 3) + (v0 >> 6) + 1  (divergent BOTH within each Wave32 and across all 8 waves: 1..7 iters)
        0x360A_0083, // v_and_b32 v5, 3, v0
        0x2C0C_0086, // v_lshrrev_b32 v6, 6, v0
        0x4A0A_0B06, // v_add_nc_u32 v5, v6, v5
        0x4A0A_0A81, // v_add_nc_u32 v5, 1, v5
        // Per-lane do-while loop (exact CS_SortRayTiles idiom):
        0xBE80_047E, // s_mov_b64 s[0:1], exec
        0xBE84_047E, // s_mov_b64 s[4:5], exec
        0xBF82_0002, // s_branch +2 (skip latch to body)
        // latch:
        0x87FE_0406, // s_and_b64 exec, s[6:7], s[4:5]
        0xBF80_0000, // s_nop 0
        // body:
        0xBE86_047E, // s_mov_b64 s[6:7], exec
        0x4A06_0681, // v_add_nc_u32 v3, 1, v3
        0xD800_0000,
        0x0000_0201, // ds_add_u32 v1, v2
        0x7DA4_0B03, // v_cmpx_eq_u32 exec, v3, v5
        0x8A84_7E04, // s_andn2_b64 s[4:5], s[4:5], exec
        0xBF85_FFF7, // s_cbranch_scc1 latch (-9 dwords)
        // exit:
        0xBEFE_0400, // s_mov_b64 exec, s[0:1]
        0xBF8A_0000, // s_barrier
        0xD8D8_0000,
        0x0400_0001, // ds_read_b32 v4, v1
        0xE070_0000,
        0x8002_0400, // buffer_store_dword v4, off, s[8:11], 0
    ];
    let mut prog = native_of(&words, true, 256);
    if let StageIo::Cs(cs) = &mut prog.io {
        // 2560 B (5 * 512 B = 640 dwords) of console LDS, matching CS_SortRayTiles.
        cs.rsrc2 |= 5 << 15;
    }
    let out = lower_with_host(&prog, 8, 32, lower::WaveSizeMode::Auto);
    assert_eq!(out.wave_size, Some(32));
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut out.dxil.clone()).expect("DXIL validation failed");
    }
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: out.dxil,
        user_data: out.user_data,
        samplers: out.samplers,
        static_samplers: Vec::new(),
        root_cbvs: out.root_cbvs,
        root_srvs: out.root_srvs,
        root_uavs: out.root_uavs,
        root_indexed_views: Vec::new(),
    };
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let Ok((root, pso)) = host.compute_pipeline(&shader) else {
        eprintln!("hardware device refused shader; not run");
        return;
    };
    let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    let res = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(4)],
                samplers: &[],
                groups: [4, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch hung or failed: {e}"));
    // Sum_{tid=0..255} ((tid & 3) + (tid >> 6) + 1) = 384 + 384 + 256 = 1024.
    assert_eq!(res[0][0], 1024);
}

/// Regression test for out-of-bounds console LDS accesses (observed in `CS_SortRayTiles` on
/// `groupId.x >= 1`): console LDS is 512 B (128 dwords), with host-private `exchange`/`halves`
/// slots appended past dword 128. Writes at dwords `128..383` must be dropped so they never
/// corrupt `exchange`/`halves` or neighbouring threadgroups' SLM, and reads past dword 128
/// must return 0.
#[test]
fn oob_lds_writes_and_reads_match_rdna2_and_preserve_exchange_slots() {
    let words = [
        // v1 = (v0 + 128) * 4 -> byte offsets 512..1532 (dwords 128..383, ALL OOB past 128 dwords,
        // directly targeting host-private exchange/halves slots at 128..136 and beyond!).
        0x4A02_00FF,
        0x0000_0080, // v_add_nc_u32 v1, 128, v0
        0x3402_0282, // v_lshlrev_b32 v1, 2, v1
        0x7E04_02FF,
        0xDEAD_BEEF, // v_mov_b32 v2, 0xDEADBEEF
        // Attempt OOB write and OOB atomic add past console LDS limit.
        0xD834_0000,
        0x0000_0201, // ds_write_b32 v1, v2
        0xD800_0000,
        0x0000_0201, // ds_add_u32 v1, v2
        // Also write a known in-bounds value to dword 0 (v3 = 0, v4 = 0x12345678).
        0x7E06_0280, // v_mov_b32 v3, 0
        0x7E08_02FF,
        0x1234_5678, // v_mov_b32 v4, 0x12345678
        0xD834_0000,
        0x0000_0403, // ds_write_b32 v3, v4
        0xBF8A_0000, // s_barrier
        // Read OOB dword (must return 0) into v5, and in-bounds dword 0 into v6.
        0xD8D8_0000,
        0x0500_0001, // ds_read_b32 v5, v1
        0xD8D8_0000,
        0x0600_0003, // ds_read_b32 v6, v3
        // Run a cross-half wave64 op AFTER the OOB writes to confirm exchange/halves survived.
        0xD765_0007,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v7, -1, 0
        0xD766_0007,
        0x0002_0EC1, // v_mbcnt_hi_u32_b32 v7, -1, v7
        // Store v5 (OOB read -> 0), v6 (in-bounds -> 0x12345678), v7 (lane 0..63) for thread 0..63.
        // Only write from lane v0 == 63 so v7 must equal 63 (verifying upper half relabelling).
        0x7D84_00BF, // v_cmp_eq_u32 vcc, 63, v0
        0xBE80_246A, // s_and_saveexec_b64 s[0:1], vcc
        0xE070_0000,
        0x8002_0500, // buffer_store_dword v5, off, s[8:11], 0  (offset 0)
        0xE070_0004,
        0x8002_0600, // buffer_store_dword v6, off, s[8:11], 0 offset:4
        0xE070_0008,
        0x8002_0700, // buffer_store_dword v7, off, s[8:11], 0 offset:8
        0xBEFE_0400, // s_mov_b64 exec, s[0:1]
    ];
    let mut prog = native_of(&words, true, 256);
    if let StageIo::Cs(cs) = &mut prog.io {
        // 512 B (1 * 512 B = 128 dwords) of console LDS.
        cs.rsrc2 |= 1 << 15;
    }
    let out = lower_with_host(&prog, 8, 32, lower::WaveSizeMode::Auto);
    assert_eq!(out.wave_size, Some(32));
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut out.dxil.clone()).expect("DXIL validation failed");
    }
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: out.dxil,
        user_data: out.user_data,
        samplers: out.samplers,
        static_samplers: Vec::new(),
        root_cbvs: out.root_cbvs,
        root_srvs: out.root_srvs,
        root_uavs: out.root_uavs,
        root_indexed_views: Vec::new(),
    };
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let Ok((root, pso)) = host.compute_pipeline(&shader) else {
        eprintln!("hardware device refused shader; not run");
        return;
    };
    let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    let res = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(4)],
                samplers: &[],
                groups: [4, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    assert_eq!(res[0][0], 0, "OOB LDS read must return 0");
    assert_eq!(res[0][1], 0x1234_5678, "in-bounds LDS read must succeed");
    assert_eq!(res[0][2], 63, "console lane 63 must survive OOB LDS writes");
}

/// Regression test for the `abort_block` post-loop barrier deadlock (`CS_SortRayTiles`
/// `a1bf269d5b19f025` and 6 other compute shaders in `list 6`):
/// in a 256-thread console wave64 shader with a single-predecessor `Branch -> Jump(header)`
/// latch loop followed by `s_barrier`, half the waves hit the 4096-iteration cap while the
/// other half exit after 1 iteration. Capped lanes must exit via the normal loop exit edge
/// and meet their sibling waves at `s_barrier` instead of branching to `abort_block` (`ret void`).
#[test]
fn divergent_loop_hitting_iteration_cap_reaches_post_loop_barrier_on_gpu() {
    let words = [
        // v1 = 0 (LDS address 0), v2 = 1 (increment), v3 = 0 (iter)
        0x7E02_0280, // v_mov_b32 v1, 0
        0x7E04_0281, // v_mov_b32 v2, 1
        0x7E06_0280, // v_mov_b32 v3, 0
        // Trigger `exchange` + `split_lds` (wave64 -> 8x Wave32).
        0xD765_0007,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v7, -1, 0
        0xD766_0007,
        0x0002_0EC1, // v_mbcnt_hi_u32_b32 v7, -1, v7
        // Zero @lds[0] and sync.
        0xD834_0000,
        0x0000_0101, // ds_write_b32 v1, v1
        0xBF8A_0000, // s_barrier
        // Waves 0..3 (v0 < 128) target 8193 iters (> 4096 cap); waves 4..7 (v0 >= 128) target 1 iter.
        0x2C0C_0087, // v_lshrrev_b32 v6, 7, v0
        0x4C0C_0C81, // v_sub_nc_u32 v6, 1, v6
        0x340A_0C8D, // v_lshlrev_b32 v5, 13, v6
        0x4A0A_0A81, // v_add_nc_u32 v5, 1, v5
        // Per-lane do-while loop with single-predecessor `Branch -> Jump(header)` latch:
        0xBE80_047E, // s_mov_b64 s[0:1], exec
        0xBE84_047E, // s_mov_b64 s[4:5], exec
        0xBF82_0002, // s_branch +2 (skip latch to body)
        // latch:
        0x87FE_0406, // s_and_b64 exec, s[6:7], s[4:5]
        0xBF80_0000, // s_nop 0
        // body:
        0xBE86_047E, // s_mov_b64 s[6:7], exec
        0x4A06_0681, // v_add_nc_u32 v3, 1, v3
        0xD800_0000,
        0x0000_0201, // ds_add_u32 v1, v2
        0x7DA4_0B03, // v_cmpx_eq_u32 exec, v3, v5
        0x8A84_7E04, // s_andn2_b64 s[4:5], s[4:5], exec
        0xBF85_FFF7, // s_cbranch_scc1 latch (-9 dwords)
        // exit:
        0xBEFE_0400, // s_mov_b64 exec, s[0:1]
        0xBF8A_0000, // s_barrier
        0xD8D8_0000,
        0x0400_0001, // ds_read_b32 v4, v1
        0xE070_0000,
        0x8002_0400, // buffer_store_dword v4, off, s[8:11], 0
    ];
    let mut prog = native_of(&words, true, 256);
    if let StageIo::Cs(cs) = &mut prog.io {
        cs.rsrc2 |= 5 << 15;
    }
    let out = lower_with_host(&prog, 8, 32, lower::WaveSizeMode::Auto);
    assert_eq!(out.wave_size, Some(32));
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut out.dxil.clone())
            .expect("DXIL validation failed");
    }
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: out.dxil,
        user_data: out.user_data,
        samplers: out.samplers,
        static_samplers: Vec::new(),
        root_cbvs: out.root_cbvs,
        root_srvs: out.root_srvs,
        root_uavs: out.root_uavs,
        root_indexed_views: Vec::new(),
    };
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let Ok((root, pso)) = host.compute_pipeline(&shader) else {
        eprintln!("hardware device refused shader; not run");
        return;
    };
    let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    let res = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(4)],
                samplers: &[],
                groups: [4, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch deadlocked or failed: {e}"));
    // 128 lanes hit the 4096-iteration cap cleanly and exit to `s_barrier`; 128 lanes run 1 iter.
    assert_eq!(res[0][0], 128 * 4096 + 128);
}
