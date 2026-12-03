//! Lower the wave-wide allocation of two transmission tile lists on wave32 hosts.
//!
//! Each lane reserves its own slot with an atomic add of 1 (exact at any wave size).
//! - `VICTORY_WATER_TILE_APPEND=0`: disable the rewrite (default: enabled).
//! - `VICTORY_WATER_LOCAL_PLAIN=1`: route local-light water tiles to the plain list
//!   (default: `0` / disabled to preserve local water lighting quality).

use std::ops::Range;
use std::sync::OnceLock;

use crate::ShaderError;
use crate::native::{HwStage, NativeProgram};

pub(super) const CONTAINER_ID: [u8; 16] = [
    0xf5, 0xd1, 0x0c, 0xde, 0x74, 0x33, 0x37, 0x82, 0xf3, 0x0f, 0x9b, 0xb5, 0x56, 0xc0, 0x73, 0xd4,
];
const PROGRAM_ID: u64 = 0x377a_8d97_4fb8_631f;
const PROGRAM_BYTES: usize = 2112;

/// Whether the per-lane append rewrite is on (`VICTORY_WATER_TILE_APPEND`, default `1`).
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_WATER_TILE_APPEND").map_or(true, |v| v.trim() != "0")
    })
}

/// Whether local-light water tiles are redirected to the plain list
/// (`VICTORY_WATER_LOCAL_PLAIN`, default `0` / false to preserve local water lights).
pub(super) fn local_plain() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_WATER_LOCAL_PLAIN").is_ok_and(|v| v.trim() == "1")
    })
}

/// Redirects the class test at `0x6a0` (`v_cmpx_eq_u32 exec, 0, v10` -> `v_cmpx_eq_u32 exec, v10, v10`)
/// so every tile enters the plain list (opt-in only via `VICTORY_WATER_LOCAL_PLAIN=1`).
pub(super) fn local_to_plain(native: &mut NativeProgram) -> Result<(), ShaderError> {
    const AT: usize = 0x6a0;
    const WAS: u32 = 0x7DA4_1480;
    const NOW: u32 = 0x7DA4_150A;
    if native.code.len() != PROGRAM_BYTES
        || u32::from_le_bytes(native.code[AT..AT + 4].try_into().unwrap()) != WAS
    {
        return Err(ShaderError::Malformed(
            "unexpected transmission tile program class test",
        ));
    }
    native.code[AT..AT + 4].copy_from_slice(&NOW.to_le_bytes());
    Ok(())
}

pub(super) fn rewrite(native: &mut NativeProgram) -> Result<(), ShaderError> {
    if native.stage != HwStage::Cs || !native.wave64 || native.code.len() != PROGRAM_BYTES {
        return Err(ShaderError::Malformed(
            "unexpected transmission tile program",
        ));
    }
    let code = &mut native.code;
    let fingerprint = code.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    });
    if fingerprint != PROGRAM_ID {
        return Err(ShaderError::Malformed(
            "unexpected transmission tile program body",
        ));
    }
    let mut unit_move: [u8; 4] = code[0x6c4..0x6c8].try_into().unwrap();
    unit_move[0] |= 1;
    let nop: [u8; 4] = code[0x6d8..0x6dc].try_into().unwrap();
    inline_append(
        code,
        0x6a8..0x704,
        unit_move,
        nop,
        &[0x6dc..0x6e4, 0x6f0..0x6f4],
    );
    inline_append(
        code,
        0x70c..0x774,
        unit_move,
        nop,
        &[0x740..0x748, 0x74c..0x754, 0x75c..0x760, 0x770..0x774],
    );
    Ok(())
}

fn inline_append(
    code: &mut [u8],
    body: Range<usize>,
    unit_move: [u8; 4],
    nop: [u8; 4],
    kept: &[Range<usize>],
) {
    let mut append = Vec::with_capacity(body.len());
    append.extend_from_slice(&unit_move);
    for range in kept {
        append.extend_from_slice(&code[range.clone()]);
    }
    let written = append.len();
    let body = &mut code[body];
    body[..written].copy_from_slice(&append);
    for slot in body[written..].chunks_exact_mut(4) {
        slot.copy_from_slice(&nop);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::{ComputeIo, StageIo};

    fn dummy_cs(code: Vec<u8>) -> NativeProgram {
        NativeProgram {
            stage: HwStage::Cs,
            code,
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
    fn water_tile_append_defaults_and_signature_guards() {
        assert!(on(), "VICTORY_WATER_TILE_APPEND defaults to enabled");
        assert!(
            !local_plain(),
            "VICTORY_WATER_LOCAL_PLAIN must default to disabled to preserve local water lights"
        );
        let mut wrong = dummy_cs(vec![0u8; PROGRAM_BYTES]);
        assert!(rewrite(&mut wrong).is_err());
        assert!(local_to_plain(&mut wrong).is_err());
        wrong.code[0x6a0..0x6a4].copy_from_slice(&0x7DA4_1480u32.to_le_bytes());
        assert!(local_to_plain(&mut wrong).is_ok());
        assert_eq!(
            u32::from_le_bytes(wrong.code[0x6a0..0x6a4].try_into().unwrap()),
            0x7DA4_150A
        );
    }
}
