//! Every active lane in the water tiled light programs (`5dc3b25986622949`,
//! `6f225b641c5b0708`) writes the tile's froxel column instead of narrowing `EXEC`
//! to one lane (`VICTORY_WATER_ALL_WRITE=0`: disabled, default: enabled).

use std::sync::OnceLock;

use crate::native::{HwStage, NativeProgram};

pub(super) const TILED: [u8; 16] = [
    0x24, 0x12, 0x6c, 0x14, 0xdc, 0x76, 0x19, 0xb0, 0x82, 0xef, 0x57, 0x12, 0x96, 0x03, 0x88, 0x90,
];
pub(super) const LOCAL_LIGHTS: [u8; 16] = [
    0x70, 0x99, 0xa5, 0x7f, 0xde, 0xd1, 0x42, 0x61, 0x3b, 0x44, 0xf4, 0x10, 0x46, 0x3d, 0x6b, 0xe6,
];

/// `(offset, original_word, patched_word)`: `s_and_saveexec_b64 sD, sM` -> `s_mov_b64 sD, exec`.
const TILED_SITES: [(usize, u32, u32); 3] = [
    (0x2da4, 0xBE86_2406, 0xBE86_047E),
    (0x31c0, 0xBE98_2400, 0xBE98_047E),
    (0x3644, 0xBE98_2400, 0xBE98_047E),
];
const LOCAL_SITES: [(usize, u32, u32); 3] = [
    (0x4d20, 0xBE86_244A, 0xBE86_047E),
    (0x5128, 0xBE98_244A, 0xBE98_047E),
    (0x55a8, 0xBE98_244A, 0xBE98_047E),
];

/// Whether the all-lane writer patch is on (`VICTORY_WATER_ALL_WRITE`, default `1`).
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_WATER_ALL_WRITE").map_or(true, |v| v.trim() != "0")
    })
}

/// Patches `native` if its digest, stage, wave64, byte length, and all 3 site words match.
pub(super) fn rewrite(digest: &[u8; 16], native: &mut NativeProgram) {
    let (sites, len) = match *digest {
        TILED => (&TILED_SITES, 14528),
        LOCAL_LIGHTS => (&LOCAL_SITES, 22592),
        _ => return,
    };
    if native.stage != HwStage::Cs || !native.wave64 || native.code.len() != len {
        return;
    }
    let word = |code: &[u8], at: usize| u32::from_le_bytes(code[at..at + 4].try_into().unwrap());
    if sites.iter().any(|&(at, was, _)| word(&native.code, at) != was) {
        return;
    }
    for &(at, _, now) in sites {
        native.code[at..at + 4].copy_from_slice(&now.to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::{ComputeIo, StageIo};

    fn dummy_cs(len: usize) -> NativeProgram {
        NativeProgram {
            stage: HwStage::Cs,
            code: vec![0u8; len],
            wave64: true,
            io: StageIo::Cs(ComputeIo {
                threads: [8, 8, 1],
                rsrc2: 0,
            }),
            layout: Vec::new(),
            used: Vec::new(),
            vgprs: 16,
        }
    }

    #[test]
    fn water_light_writers_patches_exact_signature_only() {
        assert!(on());
        let mut tiled = dummy_cs(14528);
        for &(at, was, _) in &TILED_SITES {
            tiled.code[at..at + 4].copy_from_slice(&was.to_le_bytes());
        }
        // Mismatched digest leaves code untouched.
        rewrite(&[0u8; 16], &mut tiled);
        assert_eq!(
            u32::from_le_bytes(tiled.code[0x2da4..0x2da8].try_into().unwrap()),
            0xBE86_2406
        );
        // Exact digest + length + all 3 words patches all 3 sites.
        rewrite(&TILED, &mut tiled);
        for &(at, _, now) in &TILED_SITES {
            assert_eq!(
                u32::from_le_bytes(tiled.code[at..at + 4].try_into().unwrap()),
                now
            );
        }
    }
}
