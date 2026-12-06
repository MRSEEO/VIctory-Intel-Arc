//! Targeted GFX10 water/volumetric ISA patches (`VICTORY_WATER_PATCH=1`, off by default).
//!
//! Adapted from `cnf` (`larp-shader::emit::by_hash::code`):
//! - `CS_TV_Tiled` (`5dc3b25986622949`): nop `v_cmpx_eq_u32 exec, 0, v19` at `0x224` so every
//!   water lane initializes `LDS[0]=0, LDS[4]=-1` even when thread 0 is dry.
//! - `TV_Tiled_LocalLights` (`6f225b641c5b0708`): same LDS init fix at `0x238`, plus on wave32
//!   hosts replace `v_mov` + `v_readfirstlane` (`0x3030..0x3044`) with direct scalar `s_mov_b32 s88`.
//! - `CS_TransmissionVolumetrics` (`6871d6e4b3ac9a10`): same LDS init fix at `0x1c0` & `0x58b8`
//!   (fixes waterline black 16x16 blocks).

use crate::native::{HwStage, NativeProgram};

const S_NOP: u32 = 0xBF80_0000;

struct Patch {
    len: usize,
    fnv: u64,
    from: usize,
    to: usize,
    every_host: bool,
    words: &'static [u32],
}

const PATCHES: &[Patch] = &[
    // CS_TV_Tiled (5dc3b25986622949)
    Patch {
        len: 14528,
        fnv: 0xdd96_a4a9_16a1_62b7,
        from: 0x224,
        to: 0x228,
        every_host: true,
        words: &[S_NOP],
    },
    // TV_Tiled_LocalLights (6f225b641c5b0708) — LDS init
    Patch {
        len: 22592,
        fnv: 0x8ea4_3934_218a_8a8f,
        from: 0x238,
        to: 0x23c,
        every_host: true,
        words: &[S_NOP],
    },
    // TV_Tiled_LocalLights (6f225b641c5b0708) — light-bit loop scalar move
    Patch {
        len: 22592,
        fnv: 0x8ea4_3934_218a_8a8f,
        from: 0x3030,
        to: 0x3044,
        every_host: false,
        words: &[
            0xBED8_0300, // s_mov_b32 s88, s0
            0xBF82_0002, // s_branch 2
            0xBED8_0306, // s_mov_b32 s88, s6
        ],
    },
    // CS_TransmissionVolumetrics (6871d6e4b3ac9a10) — first copy LDS init
    Patch {
        len: 44800,
        fnv: 0x19f9_5310_bb6c_3a94,
        from: 0x1c0,
        to: 0x1c4,
        every_host: true,
        words: &[S_NOP],
    },
    // CS_TransmissionVolumetrics (6871d6e4b3ac9a10) — second copy LDS init
    Patch {
        len: 44800,
        fnv: 0x19f9_5310_bb6c_3a94,
        from: 0x58b8,
        to: 0x58bc,
        every_host: true,
        words: &[S_NOP],
    },
];

fn fnv1a_64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

pub(super) fn matches(native: &NativeProgram, wave32_host: bool) -> bool {
    if native.stage != HwStage::Cs {
        return false;
    }
    let len = native.code.len();
    let fnv = fnv1a_64(&native.code);
    PATCHES
        .iter()
        .any(|p| p.len == len && p.fnv == fnv && (p.every_host || wave32_host))
}

pub(super) fn rewrite(native: &mut NativeProgram, wave32_host: bool) {
    if native.stage != HwStage::Cs {
        return;
    }
    let len = native.code.len();
    let fnv = fnv1a_64(&native.code);
    for p in PATCHES {
        if p.len != len || p.fnv != fnv || (!p.every_host && !wave32_host) {
            continue;
        }
        if p.to > native.code.len() || p.from >= p.to || (p.to - p.from) % 4 != 0 {
            continue;
        }
        let words = p.words.iter().copied().chain(std::iter::repeat(S_NOP));
        for (at, word) in (p.from..p.to).step_by(4).zip(words) {
            native.code[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fnv1a_matches_known_empty_and_nonempty_vectors() {
        assert_eq!(fnv1a_64(b""), 0xcbf2_9ce4_8422_2325);
        assert_ne!(fnv1a_64(b"abc"), fnv1a_64(b"abd"));
    }
}
