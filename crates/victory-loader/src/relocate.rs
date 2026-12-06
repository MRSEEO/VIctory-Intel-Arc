use std::ops::Range;

use iced_x86::{Decoder, DecoderOptions, Instruction, OpKind, Register};
#[cfg(windows)]
use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
#[cfg(windows)]
use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
#[cfg(windows)]
use windows_sys::Win32::System::Threading::GetCurrentProcess;

#[derive(Debug, Clone, Copy)]
pub struct Moved {
    pub rva: u32,
    pub len: u32,
    pub room: u32,
    pub sites: u32,
    pub extra: &'static [u32],
    pub fields: &'static [(u32, i32)],
}

#[derive(Debug, thiserror::Error)]
pub enum MoveError {
    #[error("the image's headers cannot be read")]
    Headers,
    #[error("range {0} (title+{1:#x}) has {2} references in this image, not {3}")]
    Sites(usize, u32, u32, u32),
    #[error("an absolute pointer at title+{0:#x} points into range {1}")]
    Pointer(u32, usize),
    #[error("the operand at title+{0:#x} may address range {1} from the image base")]
    ImageRelative(u32, usize),
    #[error("the instruction at title+{0:#x} named for range {1} has no RIP-relative operand")]
    Extra(u32, usize),
    #[error("no room near the image for {0:#x} bytes")]
    NoRoom(usize),
    #[error("the block of ours is out of reach of the reference at title+{0:#x}")]
    Reach(u32),
    #[error("the code at title+{0:#x} cannot be made writable")]
    Protect(u32),
}

struct Layout {
    code: Vec<Range<u32>>,
    functions: Vec<(u32, u32)>,
    pointers: Vec<u32>,
}

unsafe fn layout(base: usize) -> Option<Layout> {
    unsafe {
        let u16_at = |at: usize| ((base + at) as *const u16).read_unaligned();
        let u32_at = |at: usize| ((base + at) as *const u32).read_unaligned();
        if u16_at(0) != 0x5A4D {
            return None;
        }
        let pe = u32_at(0x3C) as usize;
        if u32_at(pe) != 0x4550 || u16_at(pe + 24) != 0x20B {
            return None;
        }
        let sections = u16_at(pe + 6) as usize;
        let optional = pe + 24;
        let first = optional + u16_at(pe + 20) as usize;
        let directory =
            |i: usize| (u32_at(optional + 112 + 8 * i), u32_at(optional + 112 + 8 * i + 4));
        let mut code = Vec::new();
        for s in 0..sections {
            let at = first + 40 * s;
            if u32_at(at + 36) & 0x2000_0000 != 0 {
                code.push(u32_at(at + 12)..u32_at(at + 12) + u32_at(at + 8));
            }
        }
        let (table, size) = directory(3);
        let mut functions: Vec<(u32, u32)> = (0..size as usize / 12)
            .map(|i| {
                (
                    u32_at(table as usize + 12 * i),
                    u32_at(table as usize + 12 * i + 4),
                )
            })
            .filter(|&(b, e)| b < e)
            .collect();
        functions.sort_unstable();
        let (relocations, size) = directory(5);
        let mut pointers = Vec::new();
        let mut at = relocations as usize;
        let end = at + size as usize;
        while at + 8 <= end {
            let (page, block) = (u32_at(at), u32_at(at + 4) as usize);
            if block < 8 {
                break;
            }
            for e in (at + 8..at + block).step_by(2) {
                let entry = u16_at(e);
                if entry >> 12 == 10 {
                    pointers.push(page + (entry & 0xFFF) as u32);
                }
            }
            at += block;
        }
        Some(Layout {
            code,
            functions,
            pointers,
        })
    }
}

fn holder(ranges: &[(u32, u32, usize)], rva: u32) -> Option<usize> {
    let i = ranges.partition_point(|&(begin, ..)| begin <= rva);
    let (begin, len, index) = *ranges.get(i.checked_sub(1)?)?;
    (rva - begin < len).then_some(index)
}

#[derive(Debug, Clone, Copy)]
pub struct Site {
    pub field: u32,
    pub range: usize,
}

unsafe fn decode(
    base: usize,
    begin: u32,
    end: u32,
    mut each: impl FnMut(&Instruction, &Decoder<'_>),
) {
    let bytes = unsafe {
        std::slice::from_raw_parts((base + begin as usize) as *const u8, (end - begin) as usize)
    };
    let mut at = 0;
    let mut ins = Instruction::default();
    while at < bytes.len() {
        if bytes[at] == 0xCC {
            at += 1;
            continue;
        }
        let mut decoder = Decoder::with_ip(
            64,
            &bytes[at..],
            (base + begin as usize + at) as u64,
            DecoderOptions::NONE,
        );
        let mut good = 0;
        while decoder.can_decode() {
            decoder.decode_out(&mut ins);
            if ins.is_invalid() {
                break;
            }
            each(&ins, &decoder);
            good = decoder.position();
        }
        at += good.max(1);
    }
}

/// # Safety
/// `base` is a PE32+ image laid out as mapped.
pub unsafe fn search(
    base: usize,
    moved: &[Moved],
) -> Result<(Vec<Site>, u32, u32, Vec<Range<u32>>), MoveError> {
    let layout = unsafe { layout(base) }.ok_or(MoveError::Headers)?;
    let mut ranges: Vec<(u32, u32, usize)> = moved
        .iter()
        .enumerate()
        .map(|(i, m)| (m.rva, m.len, i))
        .collect();
    ranges.sort_unstable();
    let (lowest, highest) = match (ranges.first(), ranges.last()) {
        (Some(first), Some(last)) => (first.0, last.0 + last.1),
        _ => return Ok((Vec::new(), 0, 0, layout.code)),
    };

    for &at in &layout.pointers {
        let to = unsafe { ((base + at as usize) as *const u64).read_unaligned() };
        if let Some(range) = to
            .checked_sub(base as u64)
            .and_then(|rva| holder(&ranges, u32::try_from(rva).ok()?))
        {
            return Err(MoveError::Pointer(at, range));
        }
    }

    let mut candidates: Vec<u32> = Vec::new();
    for section in &layout.code {
        let code = unsafe {
            std::slice::from_raw_parts((base + section.start as usize) as *const u8, section.len())
        };
        for (i, w) in code.windows(4).enumerate() {
            let value = u32::from_le_bytes([w[0], w[1], w[2], w[3]]);
            let next = section
                .start
                .wrapping_add(i as u32 + 4)
                .wrapping_add(value);
            if next.wrapping_sub(lowest.wrapping_sub(4)) >= highest - lowest + 4
                && value.wrapping_sub(lowest) >= highest - lowest
            {
                continue;
            }
            if [0u32, 1, 2, 4]
                .iter()
                .any(|&tail| holder(&ranges, next.wrapping_add(tail)).is_some())
                || holder(&ranges, value).is_some()
            {
                candidates.push(section.start + i as u32);
            }
        }
    }

    let mut sites: Vec<Site> = Vec::new();
    let mut counts = vec![0u32; moved.len()];
    let mut done_until = 0u32;
    let mut c = 0;
    while c < candidates.len() {
        let at = candidates[c];
        if at < done_until {
            c += 1;
            continue;
        }
        let Some(section) = layout.code.iter().find(|s| s.contains(&at)) else {
            c += 1;
            continue;
        };
        let i = layout.functions.partition_point(|&(begin, _)| begin <= at);
        let (begin, end) = match i.checked_sub(1).map(|i| layout.functions[i]) {
            Some((begin, end)) if at < end => (begin, end),
            before => (
                before.map_or(section.start, |(_, end)| end.max(section.start)),
                layout
                    .functions
                    .get(i)
                    .map_or(section.end, |&(begin, _)| begin.min(section.end)),
            ),
        };
        let mut image_relative = None;
        unsafe {
            decode(base, begin, end, |ins, decoder| {
                let rva = (ins.ip() - base as u64) as u32;
                if (0..ins.op_count()).all(|op| ins.op_kind(op) != OpKind::Memory) {
                    return;
                }
                let offsets = decoder.get_constant_offsets(ins);
                if ins.is_ip_rel_memory_operand() {
                    let to = ins.ip_rel_memory_address().wrapping_sub(base as u64);
                    if let Some(range) = u32::try_from(to)
                        .ok()
                        .and_then(|to| holder(&ranges, to))
                        && offsets.displacement_size() == 4
                    {
                        sites.push(Site {
                            field: rva + offsets.displacement_offset() as u32,
                            range,
                        });
                        counts[range] += 1;
                    }
                } else if ins.memory_base() != Register::None
                    || ins.memory_index() != Register::None
                {
                    let displacement = ins.memory_displacement64();
                    if offsets.displacement_size() == 4
                        && let Some(range) = holder(&ranges, displacement as u32)
                    {
                        image_relative.get_or_insert((rva, range));
                    }
                }
            });
        }
        if let Some((rva, range)) = image_relative {
            return Err(MoveError::ImageRelative(rva, range));
        }
        done_until = end;
        c += 1;
    }

    for (i, m) in moved.iter().enumerate() {
        if counts[i] != m.sites {
            return Err(MoveError::Sites(i, m.rva, counts[i], m.sites));
        }
    }

    let mut outside: Vec<Site> = Vec::new();
    for (range, m) in moved.iter().enumerate() {
        for &at in m.extra {
            let mut field = None;
            unsafe {
                let bytes = std::slice::from_raw_parts((base + at as usize) as *const u8, 15);
                let mut decoder =
                    Decoder::with_ip(64, bytes, (base + at as usize) as u64, DecoderOptions::NONE);
                let ins = decoder.decode();
                let offsets = decoder.get_constant_offsets(&ins);
                if !ins.is_invalid()
                    && ins.is_ip_rel_memory_operand()
                    && offsets.displacement_size() == 4
                {
                    field = Some(at + offsets.displacement_offset() as u32);
                }
            }
            outside.push(Site {
                field: field.ok_or(MoveError::Extra(at, range))?,
                range,
            });
        }
        for &(field, value) in m.fields {
            if unsafe { ((base + field as usize) as *const i32).read_unaligned() } != value {
                return Err(MoveError::Extra(field, range));
            }
            outside.push(Site { field, range });
        }
    }
    sites.append(&mut outside);
    Ok((sites, lowest, highest, layout.code))
}

/// # Safety
/// `base` is the mapped title image for this build; no title code runs yet.
#[cfg(windows)]
pub unsafe fn move_data(base: usize, moved: &[Moved]) -> Result<Vec<usize>, MoveError> {
    let (sites, lowest, highest, code) = unsafe { search(base, moved) }?;
    if moved.is_empty() {
        return Ok(Vec::new());
    }
    // Keep address modulo 64 for aligned SSE/AVX stores into moved tables.
    let span =
        |m: &Moved| ((m.rva & 63) as usize + m.room.max(m.len) as usize).next_multiple_of(64);
    let total: usize = moved.iter().map(span).sum();
    let block = crate::tls::near_block(
        base + lowest as usize,
        (highest - lowest) as usize,
        total,
    )
    .map_err(|_| MoveError::NoRoom(total))? as usize;
    let mut homes = Vec::with_capacity(moved.len());
    let mut next = block;
    for m in moved {
        homes.push(next + (m.rva & 63) as usize);
        next += span(m);
    }
    let aimed: Vec<(u32, i32)> = sites
        .iter()
        .map(|s| {
            let delta = homes[s.range] as i64 - (base + moved[s.range].rva as usize) as i64;
            let old = unsafe { ((base + s.field as usize) as *const i32).read_unaligned() };
            i32::try_from(old as i64 + delta)
                .map(|new| (s.field, new))
                .map_err(|_| MoveError::Reach(s.field))
        })
        .collect::<Result<_, _>>()?;

    unsafe {
        for (m, &home) in moved.iter().zip(&homes) {
            std::ptr::copy_nonoverlapping(
                (base + m.rva as usize) as *const u8,
                home as *mut u8,
                m.len as usize,
            );
        }
        for section in &code {
            let start = base + section.start as usize;
            let mut old = 0u32;
            if VirtualProtect(
                start as *const _,
                section.len(),
                PAGE_EXECUTE_READWRITE,
                &mut old,
            ) == 0
            {
                return Err(MoveError::Protect(section.start));
            }
            for &(field, new) in aimed.iter().filter(|(field, _)| section.contains(field)) {
                ((base + field as usize) as *mut i32).write_unaligned(new);
            }
            VirtualProtect(start as *const _, section.len(), old, &mut old);
            FlushInstructionCache(GetCurrentProcess(), start as *const _, section.len());
        }
    }
    tracing::debug!(
        ranges = moved.len(),
        references = aimed.len(),
        block = format_args!("{block:#x}"),
        bytes = total,
        "title data: moved"
    );
    Ok(homes)
}

/// # Safety
/// `base` is a mapped PE32+ image.
pub unsafe fn function_ends(base: usize, starts: &[u32]) -> Vec<Option<u32>> {
    let Some(layout) = (unsafe { layout(base) }) else {
        return vec![None; starts.len()];
    };
    starts
        .iter()
        .map(|&start| {
            let i = layout.functions.partition_point(|&(begin, _)| begin < start);
            layout
                .functions
                .get(i)
                .filter(|&&(begin, _)| begin == start)
                .map(|&(_, end)| end)
                .or_else(|| {
                    let limit = layout
                        .functions
                        .get(i)
                        .map_or(u32::MAX, |&(begin, _)| begin)
                        .min(start.saturating_add(256));
                    layout
                        .functions
                        .get(i.wrapping_sub(1))
                        .is_none_or(|&(_, end)| end <= start)
                        .then_some(())?;
                    let bytes = unsafe {
                        std::slice::from_raw_parts(
                            (base + start as usize) as *const u8,
                            (limit - start) as usize,
                        )
                    };
                    let mut decoder =
                        Decoder::with_ip(64, bytes, start as u64, DecoderOptions::NONE);
                    while decoder.can_decode() {
                        let ins = decoder.decode();
                        if ins.is_invalid() {
                            return None;
                        }
                        if ins.mnemonic() == iced_x86::Mnemonic::Ret {
                            return Some(ins.next_ip() as u32);
                        }
                    }
                    None
                })
        })
        .collect()
}
