//! Steps of a submission that read title memory flights in the air may still
//! write, executed on the GPU in flight order instead of synchronously
//! settling and copying back to the CPU (`VICTORY_CARD_STEPS`, default `1`;
//! `0` disables for A/B testing; `2` also executes dependent `Step::Copy` on
//! the GPU).
//!
//! Ported from `_ref_cgbj/crates/victory-gpu/src/host/card_steps.rs` and
//! adapted for VIctory Neptune's `HostList::scratch`/`HostList::upload`
//! buffers so `Step::Fill` targets (CBV ring copies out of GTA VI's 174 MiB
//! skinning UAV heap, root CBVs, and buffer-to-texture uploads) are filled
//! directly on the GPU without touching `draw.rs`, `descriptor.rs`, or
//! `shadow.rs`.

use std::sync::Arc;

use super::*;
use crate::shadow::Shadow;

/// `VICTORY_CARD_STEPS`:
/// - `1` (default ON): execute blocked `Step::Fill` on the GPU via `CopyBufferRegion`
/// - `2`: execute blocked `Step::Fill` and `Step::Copy` on the GPU
/// - `0`: disabled (synchronous `settle()` on `WHY_READ`)
pub(super) fn stage() -> u32 {
    static STAGE: OnceLock<u32> = OnceLock::new();
    *STAGE.get_or_init(|| match std::env::var("VICTORY_CARD_STEPS").ok().as_deref() {
        Some("0") => 0,
        Some("2") => 2,
        Some("1") | None => 1,
        _ => 1,
    })
}

/// Intermediate device-local staging buffer size per pooled `Own` (`4 MiB`).
const BETWEEN: u64 = 4 << 20;

/// Maximum pooled `Own` lists (between buffer is allocated lazily only for stage-2 copies).
const MAX_POOLED: usize = 32;

/// Maximum steps taken in a single submission.
const MOST: usize = 12288;

const FILL_COPY_HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), SRV(t1), UAV(u0)"
cbuffer Part : register(b0) { uint meta_at; uint fill_count; };
ByteAddressBuffer meta : register(t0);
ByteAddressBuffer src  : register(t1);
RWByteAddressBuffer dst : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    if (gid.x >= fill_count) return;
    uint3 d = meta.Load3(meta_at + gid.x * 12u);
    uint src_off = d.x;
    uint dst_off = d.y;
    uint words = d.z;
    uint vec_words = words & ~3u;
    for (uint i = gtid.x * 4u; i < vec_words; i += 256u) {
        dst.Store4(dst_off + i * 4u, src.Load4(src_off + i * 4u));
    }
    if (gtid.x < (words & 3u)) {
        uint j = vec_words + gtid.x;
        dst.Store(dst_off + j * 4u, src.Load(src_off + j * 4u));
    }
}
"#;

struct FillPass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn fill_pass(host: &Host) -> Option<&'static FillPass> {
    static PASS: OnceLock<Option<FillPass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let code =
            compile(FILL_COPY_HLSL, windows::core::s!("main"), windows::core::s!("cs_5_1")).ok()?;
        // SAFETY: `code` is valid DXBC with embedded root signature.
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).ok()?;
            let pso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .ok()?;
            name(&pso, || "victory: card_steps batched fill copy".into());
            Some(FillPass { root, pso })
        }
    })
    .as_ref()
}

/// GPU-writable destination for a [`Step::Fill`] executed on the card.
#[derive(Clone)]
pub(super) enum FillTo {
    /// A GPU-writable buffer (initial state `COMMON`) and byte offset inside it.
    BufferAt(ID3D12Resource, u64),
}

/// Title memory that an in-flight (or currently landing) submission writes.
pub(super) struct Writer {
    flight: u64,
    shadow: Option<Arc<Shadow>>,
    from: usize,
    to: usize,
    copy: bool,
}

/// Multi-shadow `place_copy` range that wrote identical bytes into every shadow
/// in `targets` at the end of `flight`.
#[derive(Clone)]
pub(super) struct Mirror {
    flight: u64,
    from: usize,
    to: usize,
    targets: Vec<Arc<Shadow>>,
}

/// Collects title-memory writers from `items` in the flight line.
pub(super) fn writers(items: &[Late]) -> Vec<Writer> {
    let mut out = Vec::new();
    for item in items {
        match item {
            Late::Run(flight) => {
                for (shadow, ranges) in &flight.back {
                    out.extend(ranges.iter().map(|&(from, to)| Writer {
                        flight: flight.number,
                        shadow: Some(shadow.clone()),
                        from,
                        to,
                        copy: false,
                    }));
                }
                for &i in &flight.order {
                    for &(_, at, [row, rows, pitch]) in &flight.lists[i].host().deferred().backs {
                        out.push(Writer {
                            flight: flight.number,
                            shadow: None,
                            from: at,
                            to: at + rows.saturating_sub(1) * pitch + row,
                            copy: false,
                        });
                    }
                }
                out.extend(flight.own.iter().flat_map(|t| t.copied(flight.number)));
            }
            Late::Write(at, _, bytes) => out.push(Writer {
                flight: u64::MAX,
                shadow: None,
                from: *at,
                to: at.saturating_add(*bytes),
                copy: false,
            }),
            Late::Signal(..) => {}
        }
    }
    out
}

/// Collects surviving multi-shadow `place_copy` mirrors from `items`.
pub(super) fn mirrors(items: &[Late]) -> Vec<Mirror> {
    let mut out = Vec::new();
    for item in items {
        if let Late::Run(flight) = item {
            for (from, to, targets) in &flight.mirrors {
                out.push(Mirror {
                    flight: flight.number,
                    from: *from,
                    to: *to,
                    targets: targets.clone(),
                });
            }
        }
    }
    out
}

/// Destinations of stage-2 GPU copies that have not landed yet.
pub(super) fn copies(line: &Line) -> Vec<Writer> {
    if stage() < 2 {
        return Vec::new();
    }
    let flying = line.line.iter().filter_map(|l| match l {
        Late::Run(flight) => flight.own.as_ref().map(|t| (flight.number, t)),
        _ => None,
    });
    let landing = line.landing.iter().filter(|w| w.copy).map(|w| Writer {
        shadow: w.shadow.clone(),
        ..*w
    });
    flying
        .flat_map(|(num, t)| t.copied(num))
        .chain(landing)
        .collect()
}

/// Whether `runs` refresh another host copy of a destination in `copies`, or
/// read it in a plane upload step (where the stage-2 copy is not in title
/// memory yet).
pub(super) fn copied_read(copies: &[Writer], runs: &[&HostList]) -> bool {
    if copies.is_empty() {
        return false;
    }
    runs.iter().any(|list| {
        list.deferred().copies.iter().any(|step| match step {
            Step::Refresh(shadow, at, len) => copies.iter().any(|w| {
                w.from < at.saturating_add(*len)
                    && *at < w.to
                    && w.shadow
                        .as_ref()
                        .is_none_or(|s| !Arc::ptr_eq(s, shadow))
            }),
            Step::Plane((at, len), _) => {
                copies
                    .iter()
                    .any(|w| w.from < at.saturating_add(*len) && *at < w.to)
            }
            _ => false,
        })
    })
}

/// Abstract description of one deferred step for dependency planning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Does {
    Copy {
        dst: usize,
        src: usize,
        len: usize,
        asked: bool,
    },
    Fill {
        src: usize,
        len: usize,
        asked: bool,
        to: bool,
    },
    Read {
        from: usize,
        to: usize,
        asked: bool,
    },
    Refresh {
        shadow: usize,
        from: usize,
        to: usize,
    },
    Run,
}

fn meet(a: (usize, usize), b: (usize, usize)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

fn reads_writes(d: &Does) -> Option<((usize, usize), (usize, usize))> {
    match *d {
        Does::Copy { dst, src, len, .. } => {
            Some(((src, src.saturating_add(len)), (dst, dst.saturating_add(len))))
        }
        Does::Fill { src, len, .. } => Some(((src, src.saturating_add(len)), (0, 0))),
        _ => None,
    }
}

fn touched(ranges: &[(usize, usize)], r: (usize, usize)) -> bool {
    r.0 < r.1 && touches(ranges, r.0, r.1)
}

/// Selects the steps of `does` to execute on the GPU, ordered with their
/// execution level (every read in a level runs before every write in that
/// level). Returns `Err(reason)` if any blocking step or dependent CPU read
/// cannot safely move to the GPU.
fn plan(does: &[Does], stage: u32) -> Result<Vec<(usize, u32)>, &'static str> {
    let takes = |d: &Does| match *d {
        Does::Copy { .. } if stage < 2 => {
            Err("a buffer copy (VICTORY_CARD_STEPS=2 does it on the card)")
        }
        Does::Fill { to: false, .. } => {
            Err("a fill whose target buffer is not GPU-writable")
        }
        _ => Ok(()),
    };
    let mut taken = vec![false; does.len()];
    let (mut read, mut written) = (Vec::new(), Vec::new());
    let mut more = Vec::new();
    let mut has_any_copy = false;
    for (i, d) in does.iter().enumerate() {
        match *d {
            Does::Run => return Err("a CPU Step::Run intervenes"),
            Does::Read { asked: true, .. } => return Err("a texture or plane reads written memory"),
            Does::Copy { asked, .. } => {
                has_any_copy = true;
                if asked {
                    more.push(i);
                }
            }
            Does::Fill { asked: true, .. } => more.push(i),
            _ => {}
        }
    }
    let mut taken_count = 0usize;
    while !more.is_empty() {
        let (mut reads, mut writes) = (Vec::new(), Vec::new());
        for i in std::mem::take(&mut more) {
            takes(&does[i])?;
            taken[i] = true;
            taken_count += 1;
            if let Some((r, w)) = reads_writes(&does[i]) {
                if w.0 < w.1 && meet(r, w) {
                    return Err("a self-overlapping copy");
                }
                reads.push(r);
                writes.push(w);
            }
        }
        if taken_count > MOST {
            return Err("too many dependent steps");
        }
        if !has_any_copy {
            break;
        }
        let had_writes = writes.iter().any(|w| w.0 < w.1);
        join_ranges(&mut read, reads);
        if had_writes {
            join_ranges(&mut written, writes);
        }
        for (i, d) in does.iter().enumerate() {
            if taken[i] || matches!(d, Does::Fill { to: false, .. }) {
                continue;
            }
            if written.is_empty() && !matches!(d, Does::Copy { .. }) {
                continue;
            }
            if let Some((r, w)) = reads_writes(d)
                && (touched(&written, r) || touched(&written, w) || touched(&read, w))
            {
                more.push(i);
            }
        }
    }
    let order: Vec<usize> = (0..does.len()).filter(|&i| taken[i]).collect();
    if written.is_empty() {
        return Ok(order.into_iter().map(|i| (i, 0u32)).collect());
    }
    // Anything left on the CPU that reads what an earlier taken copy writes
    // would observe stale bytes before the GPU copy runs.
    let mut behind: Vec<(usize, usize)> = Vec::new();
    for (i, d) in does.iter().enumerate() {
        if taken[i] {
            if let Some((_, w)) = reads_writes(d)
                && w.0 < w.1
            {
                join_ranges(&mut behind, [w]);
            }
            continue;
        }
        match *d {
            Does::Read { from, to, .. } if touched(&behind, (from, to)) => {
                return Err("a texture or plane reads what a taken copy writes");
            }
            Does::Fill { src, len, .. } if touched(&behind, (src, src.saturating_add(len))) => {
                return Err("a non-GPU fill reads what a taken copy writes");
            }
            _ => {}
        }
    }
    let mut out: Vec<(usize, u32)> = Vec::with_capacity(order.len());
    let mut copies: Vec<usize> = Vec::new();
    for &i in &order {
        let Some((r, w)) = reads_writes(&does[i]) else {
            continue;
        };
        let writes = w.0 < w.1;
        let mut level = 0;
        let ahead: Box<dyn Iterator<Item = usize>> = if writes {
            Box::new(0..out.len())
        } else {
            Box::new(copies.iter().copied())
        };
        for k in ahead {
            let (j, at): (usize, u32) = out[k];
            let Some((jr, jw)) = reads_writes(&does[j]) else {
                continue;
            };
            if at >= level && (meet(jw, r) || meet(jw, w) || meet(jr, w)) {
                level = at + 1;
            }
        }
        if writes {
            copies.push(out.len());
        }
        out.push((i, level));
    }
    Ok(out)
}

fn elsewhere(does: &[Does], shadow: usize, from: usize, to: usize) -> bool {
    does.iter().any(|d| match *d {
        Does::Refresh {
            shadow: s,
            from: a,
            to: b,
        } => s != shadow && meet((a, b), (from, to)),
        _ => false,
    })
}

/// Local check for in-place buffers without editing `shadow.rs`: in-place
/// buffers are only created when `crate::inplace::level() > 0` and always
/// carry `D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER`.
fn is_in_place(shadow: &Shadow) -> bool {
    if crate::inplace::level() == 0 {
        return false;
    }
    // SAFETY: live D3D12 resource.
    unsafe {
        shadow
            .buffer
            .GetDesc()
            .Flags
            .contains(D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER)
    }
}

/// Whether `[ov_from, ov_to)` is fully covered by mirrors at `flight >= min_flight`
/// that updated both `candidate` and `other` with identical bytes.
fn mirrored_between(
    mirrors: &[Mirror],
    min_flight: u64,
    ov_from: usize,
    ov_to: usize,
    candidate: &Arc<Shadow>,
    other: &Arc<Shadow>,
) -> bool {
    let mut spans: Vec<(usize, usize)> = mirrors
        .iter()
        .filter(|m| {
            m.flight >= min_flight
                && m.from < ov_to
                && m.to > ov_from
                && m.targets.iter().any(|t| Arc::ptr_eq(t, candidate))
                && m.targets.iter().any(|t| Arc::ptr_eq(t, other))
        })
        .map(|m| (m.from.max(ov_from), m.to.min(ov_to)))
        .collect();
    if spans.is_empty() {
        return false;
    }
    spans.sort_unstable_by_key(|s| s.0);
    let mut covered = ov_from;
    for (a, b) in spans {
        if a > covered {
            return false;
        }
        covered = covered.max(b);
        if covered >= ov_to {
            return true;
        }
    }
    covered >= ov_to
}

struct WriterIndex {
    sorted: Vec<Writer>,
    max_to: Vec<usize>,
    extra: Vec<Writer>,
}

impl WriterIndex {
    fn new(mut writers: Vec<Writer>) -> Self {
        writers.sort_unstable_by_key(|w| w.from);
        let mut max_to = Vec::with_capacity(writers.len());
        let mut hi = 0usize;
        for w in &writers {
            hi = hi.max(w.to);
            max_to.push(hi);
        }
        Self {
            sorted: writers,
            max_to,
            extra: Vec::new(),
        }
    }

    fn push(&mut self, w: Writer) {
        self.extra.push(w);
    }

    fn visit_overlapping<'a>(&'a self, from: usize, to: usize, mut f: impl FnMut(&'a Writer) -> bool) -> bool {
        let mut idx = self.sorted.partition_point(|w| w.from < to);
        while idx > 0 {
            idx -= 1;
            if self.max_to[idx] <= from {
                break;
            }
            let w = &self.sorted[idx];
            if w.to > from && !f(w) {
                return false;
            }
        }
        for w in &self.extra {
            if meet((w.from, w.to), (from, to)) && !f(w) {
                return false;
            }
        }
        true
    }
}

/// Finds a [`Shadow`] that holds the latest GPU bytes for `[from, to)` after all
/// earlier writers run. Allows multiple overlapping writer shadows only when
/// every non-selected shadow's overlapping write is mirrored onto the chosen
/// shadow by a `place_copy` mirror at the same or later flight.
fn holder_with<'a>(
    visit: impl FnOnce(&mut dyn FnMut(&'a Writer) -> bool),
    mirrors: &[Mirror],
    from: usize,
    to: usize,
) -> Result<Arc<Shadow>, &'static str> {
    let mut overlapping: Vec<(&'a Arc<Shadow>, usize, usize, u64)> = Vec::new();
    let mut unique: Vec<&'a Arc<Shadow>> = Vec::new();
    let mut non_shadow = false;
    let mut on_writer = |w: &'a Writer| -> bool {
        let Some(s) = &w.shadow else {
            non_shadow = true;
            return false;
        };
        overlapping.push((s, w.from, w.to, w.flight));
        if !unique.iter().any(|u| Arc::ptr_eq(u, s)) {
            unique.push(s);
        }
        true
    };
    visit(&mut on_writer);
    if non_shadow {
        return Err("a read-back or bottom-of-pipe write overlaps this range");
    }
    let covers = |shadow: &Shadow| {
        let (start, len) = shadow.span();
        !is_in_place(shadow) && (from as u64) >= start && (to as u64) <= start + len
    };
    if unique.len() <= 1 {
        let shadow = match unique.first() {
            Some(&s) => s.clone(),
            None => crate::shadow::find(from as u64, (to - from) as u64)
                .ok_or("no host copy of it")?,
        };
        if !covers(&shadow) {
            return Err("no host copy holds all of it");
        }
        return Ok(shadow);
    }
    if !mirrors.is_empty() {
        for &candidate in &unique {
            if !covers(candidate) {
                continue;
            }
            let ok = overlapping.iter().all(|&(other, wf, wt, wflight)| {
                Arc::ptr_eq(other, candidate)
                    || mirrored_between(
                        mirrors,
                        wflight,
                        wf.max(from),
                        wt.min(to),
                        candidate,
                        other,
                    )
            });
            if ok {
                return Ok(candidate.clone());
            }
        }
    }
    Err("flights write this range through two different host copies")
}

fn holder_indexed(
    writers: &WriterIndex,
    mirrors: &[Mirror],
    from: usize,
    to: usize,
) -> Result<Arc<Shadow>, &'static str> {
    holder_with(
        |f| {
            writers.visit_overlapping(from, to, f);
        },
        mirrors,
        from,
        to,
    )
}

#[cfg(test)]
fn holder(
    writers: &[Writer],
    mirrors: &[Mirror],
    from: usize,
    to: usize,
) -> Result<Arc<Shadow>, &'static str> {
    holder_with(
        |f| {
            for w in writers {
                if meet((w.from, w.to), (from, to)) && !f(w) {
                    break;
                }
            }
        },
        mirrors,
        from,
        to,
    )
}

fn does_of(
    written: &[(usize, usize)],
    runs: &[&HostList],
) -> (Vec<Does>, Vec<(usize, usize)>, Vec<Option<FillTo>>) {
    let mut does = Vec::new();
    let mut steps = Vec::new();
    let mut fill_targets = Vec::new();
    for list in runs {
        let list_id = std::ptr::from_ref::<HostList>(list) as usize;
        for (i, step) in list.deferred().copies.iter().enumerate() {
            let mut target = None;
            does.push(match step {
                &Step::Copy(dst, src, len) => Does::Copy {
                    dst,
                    src,
                    len,
                    asked: touches(written, src, src.saturating_add(len))
                        || touches(written, dst, dst.saturating_add(len)),
                },
                Step::Fill(_, src, len, to) => {
                    let asked = touches(written, *src, src.saturating_add(*len));
                    if asked {
                        target = to.clone();
                    }
                    Does::Fill {
                        src: *src,
                        len: *len,
                        asked,
                        to: to.is_some(),
                    }
                }
                Step::Texture(staging, _) => {
                    let (at, len) = staging.memory();
                    Does::Read {
                        from: at,
                        to: at.saturating_add(len),
                        asked: touches(written, at, at.saturating_add(len)),
                    }
                }
                &Step::Plane((at, len), _) => Does::Read {
                    from: at,
                    to: at.saturating_add(len),
                    asked: touches(written, at, at.saturating_add(len)),
                },
                Step::Refresh(shadow, at, len) => Does::Refresh {
                    shadow: Arc::as_ptr(shadow) as usize,
                    from: *at,
                    to: at.saturating_add(*len),
                },
                Step::Run(_) => Does::Run,
                Step::GpuWrite(..) | Step::CardOwns(..) | Step::Host(_) | Step::Budget(_) => continue,
            });
            steps.push((list_id, i));
            fill_targets.push(target);
        }
    }
    (does, steps, fill_targets)
}

fn mapped(from: usize, to: usize, known: &mut crate::turbo::FastSet<usize>) -> bool {
    const PAGE: usize = 4096;
    (from / PAGE..to.div_ceil(PAGE)).all(|page| {
        known.contains(&page) || {
            let there = read_into((page * PAGE).max(from) as *const u8, &mut [0]);
            if there {
                known.insert(page);
            }
            there
        }
    })
}

fn fill_to(runs: &[&HostList], step: (usize, usize)) -> Option<FillTo> {
    let list = runs
        .iter()
        .find(|l| std::ptr::from_ref::<HostList>(l) as usize == step.0)?;
    match list.deferred().copies.get(step.1)? {
        Step::Fill(_, _, _, to) => to.clone(),
        _ => None,
    }
}

struct Op {
    from: (Arc<Shadow>, usize),
    len: usize,
    at: u64,
    level: u32,
    to: To,
}

enum To {
    Copy(Arc<Shadow>, usize),
    BufferAt(ID3D12Resource, u64),
}

/// Records one level of GPU copies into an open `list`:
/// - `reads`: `(src_shadow_buf, src_offset, at_in_between, len)`
/// - `copy_writes`: `(dst_shadow_buf, dst_offset, at_in_between, len)`
/// - `fill_writes`: `(fill_buf, fill_offset, at_in_between, len)`
///
/// `between` starts in `COMMON` on `first == true` and is left in `COPY_SOURCE`.
/// All `shadow` buffers start in `COMMON` and are left in `COMMON`.
/// `fill_writes` buffers start in `COMMON` (first level) and stay in `COPY_DEST`
/// until [`finish_fills`] transitions them once to `GENERIC_READ`.
fn record(
    first: bool,
    list: &ID3D12GraphicsCommandList,
    between: &ID3D12Resource,
    reads: &[(&ID3D12Resource, u64, u64, u64)],
    copy_writes: &[(&ID3D12Resource, u64, u64, u64)],
    fill_writes: &[(&ID3D12Resource, u64, u64, u64)],
) {
    let common = D3D12_RESOURCE_STATE_COMMON;
    let source = D3D12_RESOURCE_STATE_COPY_SOURCE;
    let dest = D3D12_RESOURCE_STATE_COPY_DEST;
    let mut sources: Vec<&ID3D12Resource> = Vec::new();
    let mut copy_dests: Vec<&ID3D12Resource> = Vec::new();
    for (all, out) in [(reads, &mut sources), (copy_writes, &mut copy_dests)] {
        for &(buffer, ..) in all {
            if !out.iter().any(|b| b.as_raw() == buffer.as_raw()) {
                out.push(buffer);
            }
        }
    }
    let both = |b: &ID3D12Resource| copy_dests.iter().any(|d| d.as_raw() == b.as_raw());
    let mut barriers = Vec::with_capacity(1 + sources.len());
    barriers.push(transition(between, dest, source));
    barriers.extend(
        sources
            .iter()
            .map(|b| transition(b, source, if both(b) { dest } else { common })),
    );
    let done: Vec<D3D12_RESOURCE_BARRIER> = copy_dests
        .iter()
        .map(|b| transition(b, dest, common))
        .collect();
    // SAFETY: open command list; live buffers; callers verified offsets/lengths.
    unsafe {
        if first {
            // Wait for earlier flights' shaders writing into `shadow.buffer`.
            list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(None),
                    }),
                },
            }]);
        } else {
            list.ResourceBarrier(&[transition(between, source, dest)]);
        }
        for &(buffer, offset, at, len) in reads {
            list.CopyBufferRegion(between, at, buffer, offset, len);
        }
        list.ResourceBarrier(&barriers);
        for &(buffer, offset, at, len) in copy_writes {
            list.CopyBufferRegion(buffer, offset, between, at, len);
        }
        for &(buffer, offset, at, len) in fill_writes {
            list.CopyBufferRegion(buffer, offset, between, at, len);
        }
        if !done.is_empty() {
            list.ResourceBarrier(&done);
        }
    }
}

/// Transitions all distinct `fill_writes` target buffers from `COPY_DEST` to
/// `GENERIC_READ` so subsequent lists in the same `ExecuteCommandLists` can
/// read them as CBV / COPY_SOURCE / SRV / VB / IB, and they implicitly decay
/// back to `COMMON` when the `ExecuteCommandLists` finishes.
fn finish_fills(list: &ID3D12GraphicsCommandList, fill_buffers: &[&ID3D12Resource]) {
    if fill_buffers.is_empty() {
        return;
    }
    let barriers: Vec<D3D12_RESOURCE_BARRIER> = fill_buffers
        .iter()
        .map(|b| {
            transition(
                b,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            )
        })
        .collect();
    // SAFETY: open list; live fill target buffers currently in `COPY_DEST`.
    unsafe {
        list.ResourceBarrier(&barriers);
    }
}

/// Records pure `Step::Fill` ops (no `To::Copy`) directly from `shadow.buffer`
/// to each list's scratch/upload buffer without routing through `own.between`.
/// Batches 4-byte-aligned UAV-capable fills per `(src, dst)` buffer pair into
/// one compute dispatch (`FILL_COPY_HLSL`) so thousands of tiny CBV fills take
/// ~10–20 dispatches instead of ~12,000 `CopyBufferRegion` calls.
fn record_pure_fills(
    host: &Host,
    own: &mut Own,
    ops: &[Op],
) -> usize {
    let common = D3D12_RESOURCE_STATE_COMMON;
    let copy_src = D3D12_RESOURCE_STATE_COPY_SOURCE;
    let copy_dst = D3D12_RESOURCE_STATE_COPY_DEST;
    let srv_state = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    let uav_state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    let generic_read = D3D12_RESOURCE_STATE_GENERIC_READ;

    let pass = fill_pass(host);
    let mut dst_uav_ok: crate::turbo::FastMap<usize, bool> = crate::turbo::FastMap::default();
    let mut unique_dsts: crate::turbo::FastMap<usize, &ID3D12Resource> =
        crate::turbo::FastMap::default();
    let mut unique_srcs: crate::turbo::FastMap<usize, &ID3D12Resource> =
        crate::turbo::FastMap::default();

    let mut direct_copies: Vec<(&ID3D12Resource, u64, &ID3D12Resource, u64, u64)> = Vec::new();
    let mut direct_srcs: crate::turbo::FastSet<usize> = crate::turbo::FastSet::default();
    let mut direct_dsts: crate::turbo::FastSet<usize> = crate::turbo::FastSet::default();

    let mut compute_groups: crate::turbo::FastMap<(usize, usize), Vec<[u32; 3]>> =
        crate::turbo::FastMap::default();
    let mut compute_srcs: crate::turbo::FastSet<usize> = crate::turbo::FastSet::default();
    let mut compute_dsts: crate::turbo::FastSet<usize> = crate::turbo::FastSet::default();
    let mut total_compute = 0usize;

    for op in ops {
        let To::BufferAt(dst_buf, dst_off) = &op.to else {
            continue;
        };
        let src_buf = &op.from.0.buffer;
        let src_off = op.from.0.offset(op.from.1 as u64);
        let len = op.len as u64;
        let src_raw = src_buf.as_raw() as usize;
        let dst_raw = dst_buf.as_raw() as usize;
        unique_srcs.entry(src_raw).or_insert(src_buf);
        if let std::collections::hash_map::Entry::Vacant(e) = unique_dsts.entry(dst_raw) {
            e.insert(dst_buf);
            own.list.keep(dst_buf);
        }
        let uav_ok = *dst_uav_ok.entry(dst_raw).or_insert_with(|| {
            // SAFETY: live D3D12 buffer.
            unsafe { dst_buf.GetDesc() }
                .Flags
                .contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
        });
        let can_compute = pass.is_some()
            && uav_ok
            && len > 0
            && len.is_multiple_of(4)
            && src_off.is_multiple_of(4)
            && dst_off.is_multiple_of(4)
            && src_off.saturating_add(len) <= u32::MAX as u64
            && dst_off.saturating_add(len) <= u32::MAX as u64
            && ((total_compute + 1) as u64).saturating_mul(12) <= u32::MAX as u64;
        if can_compute {
            compute_groups
                .entry((src_raw, dst_raw))
                .or_default()
                .push([src_off as u32, *dst_off as u32, (len / 4) as u32]);
            compute_srcs.insert(src_raw);
            compute_dsts.insert(dst_raw);
            total_compute += 1;
        } else {
            direct_copies.push((dst_buf, *dst_off, src_buf, src_off, len));
            direct_srcs.insert(src_raw);
            direct_dsts.insert(dst_raw);
        }
    }

    // Ensure `own.meta` upload buffer can hold all compute fill descriptors.
    let meta_bytes = (total_compute as u64).saturating_mul(12);
    let use_compute = if total_compute > 0 && pass.is_some() {
        let need = meta_bytes.max(64 << 10).next_power_of_two();
        if own.meta.as_ref().is_none_or(|m| m.2 < meta_bytes) {
            own.meta = host
                .upload_buffer(need)
                .map(|(buf, ptr)| {
                    name(&buf, || "victory: card_steps fill meta".into());
                    (buf, ptr as usize, need)
                });
        }
        own.meta.is_some()
    } else {
        false
    };

    // Fallback to direct copies if `own.meta` allocation failed.
    if total_compute > 0 && !use_compute {
        for ((src_raw, dst_raw), entries) in compute_groups.drain() {
            let src_buf = unique_srcs[&src_raw];
            let dst_buf = unique_dsts[&dst_raw];
            direct_srcs.insert(src_raw);
            direct_dsts.insert(dst_raw);
            for [src_off, dst_off, words] in entries {
                direct_copies.push((
                    dst_buf,
                    u64::from(dst_off),
                    src_buf,
                    u64::from(src_off),
                    u64::from(words) * 4,
                ));
            }
        }
        compute_srcs.clear();
        compute_dsts.clear();
    }

    let list = &own.list.list;
    // SAFETY: open command list; live buffers; bounds validated above.
    unsafe {
        // Wait for earlier flights' shaders writing into `src_shadow.buffer`.
        list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(None),
                }),
            },
        }]);

        if !direct_copies.is_empty() {
            for &(dst_buf, dst_off, src_buf, src_off, len) in &direct_copies {
                list.CopyBufferRegion(dst_buf, dst_off, src_buf, src_off, len);
            }
            let mut mid = Vec::with_capacity(direct_srcs.len() + direct_dsts.len());
            for &src_raw in &direct_srcs {
                let to = if compute_srcs.contains(&src_raw) {
                    srv_state
                } else {
                    common
                };
                mid.push(transition(unique_srcs[&src_raw], copy_src, to));
            }
            for &dst_raw in &direct_dsts {
                if compute_dsts.contains(&dst_raw) {
                    mid.push(transition(unique_dsts[&dst_raw], copy_dst, uav_state));
                }
            }
            if !mid.is_empty() {
                list.ResourceBarrier(&mid);
            }
        }

        if use_compute
            && let Some(pass) = pass
            && let Some((meta_buf, meta_ptr, _)) = &own.meta
        {
            list.SetComputeRootSignature(&pass.root);
            list.SetPipelineState(&pass.pso);
            list.SetComputeRootShaderResourceView(1, meta_buf.GetGPUVirtualAddress());
            let mut cursor = 0usize;
            for ((src_raw, dst_raw), entries) in &compute_groups {
                if entries.is_empty() {
                    continue;
                }
                let src_buf = unique_srcs[src_raw];
                let dst_buf = unique_dsts[dst_raw];
                let start_bytes = (cursor * 12) as u32;
                let dst_meta = (*meta_ptr as *mut [u32; 3]).add(cursor);
                std::ptr::copy_nonoverlapping(entries.as_ptr(), dst_meta, entries.len());
                cursor += entries.len();

                list.SetComputeRootShaderResourceView(2, src_buf.GetGPUVirtualAddress());
                list.SetComputeRootUnorderedAccessView(3, dst_buf.GetGPUVirtualAddress());
                let total = entries.len() as u32;
                let mut done = 0u32;
                while done < total {
                    let n = (total - done)
                        .min(D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION);
                    let constants = [start_bytes + done * 12, n];
                    list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                    list.Dispatch(n, 1, 1);
                    done += n;
                }
            }
        }

        let mut end = Vec::with_capacity(compute_srcs.len() + unique_dsts.len());
        for &src_raw in &compute_srcs {
            end.push(transition(unique_srcs[&src_raw], srv_state, common));
        }
        for (&dst_raw, &dst_buf) in &unique_dsts {
            let from = if compute_dsts.contains(&dst_raw) {
                uav_state
            } else {
                copy_dst
            };
            end.push(transition(dst_buf, from, generic_read));
        }
        if !end.is_empty() {
            list.ResourceBarrier(&end);
        }
    }
    if use_compute { total_compute } else { 0 }
}

struct Own {
    list: HostList,
    between: Option<ID3D12Resource>,
    meta: Option<(ID3D12Resource, usize, u64)>,
    needs_reset: bool,
}

// SAFETY: D3D12 objects are free-threaded; touched by one thread at a time.
unsafe impl Send for Own {}

static POOL: Mutex<Vec<Own>> = Mutex::new(Vec::new());

/// Since the last frame-rate line: fills on card, buffer copies on card,
/// bytes copied on card, submissions refused (fell back to settle), compute fills.
static DONE: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Releases pooled `card_steps` staging buffers under critical VRAM pressure.
pub(super) fn trim() {
    if crate::residency::critical_commit() {
        let gone = std::mem::take(&mut *POOL.lock().unwrap_or_else(|e| e.into_inner()));
        drop(gone);
    } else if crate::residency::vram_critical() {
        let mut gone = Vec::new();
        {
            let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
            for own in pool.iter_mut() {
                if let Some(buf) = own.between.take() {
                    gone.push(buf);
                }
            }
        }
        drop(gone);
    }
}

/// Steps taken off a submission by [`Host::card_steps`].
pub(super) struct Taken {
    own: Box<Own>,
    steps: crate::turbo::FastSet<(usize, usize)>,
    copied: Vec<(Arc<Shadow>, usize, usize)>,
}

impl Taken {
    pub(super) fn list(&self) -> &HostList {
        &self.own.list
    }

    /// Whether step `i` of `list` is handled on the GPU by this `Taken`.
    pub(super) fn takes(&self, list: &HostList, i: usize) -> bool {
        self.steps.contains(&(std::ptr::from_ref(list) as usize, i))
    }

    fn copied(&self, flight: u64) -> impl Iterator<Item = Writer> {
        self.copied.iter().map(move |(shadow, from, to)| Writer {
            flight,
            shadow: Some(shadow.clone()),
            from: *from,
            to: *to,
            copy: true,
        })
    }

    /// Test constructor wrapping a `HostList` into a `Taken` for `fill_prefix` coverage.
    #[cfg(test)]
    pub(super) fn from_list_for_test(list: HostList, between: ID3D12Resource) -> Self {
        Self {
            own: Box::new(Own {
                list,
                between: Some(between),
                meta: None,
                needs_reset: false,
            }),
            steps: crate::turbo::FastSet::default(),
            copied: Vec::new(),
        }
    }

    /// The submission has landed: releases held refs (so fill buffers return
    /// to `UPLOAD_POOL` with refcount 1) and recycles the `Own` list + buffer.
    pub(super) fn landed(self) {
        let mut own = *self.own;
        drop(own.list.take_held());
        if crate::residency::critical_commit() {
            drop(own);
            return;
        }
        if crate::residency::vram_critical() {
            own.between = None;
        }
        if own.needs_reset {
            own.list.reset_for_idle();
            own.needs_reset = false;
        }
        let overflow = {
            let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
            if pool.len() < MAX_POOLED {
                pool.push(own);
                None
            } else {
                Some(own)
            }
        };
        drop(overflow);
    }
}

/// Whether any step in `runs` depends on pending recycled texture readbacks
/// (`LINE.readbacks`, active under `VICTORY_LATE_RECYCLE=2` with `!relay()`).
fn readbacks_blocked(readbacks: &[(usize, usize)], runs: &[&HostList]) -> bool {
    if readbacks.is_empty() {
        return false;
    }
    for list in runs {
        for step in &list.deferred().copies {
            if let Step::Refresh(_, at, len) | Step::GpuWrite(_, at, len, _) = step
                && touches(readbacks, *at, at.saturating_add(*len))
            {
                return true;
            }
        }
    }
    blocked_by(readbacks, runs, false).is_some()
}

impl Host {
    /// With flights in the air (`late_exact()`): if what blocks `runs` is
    /// `Step::Fill` (or stage-2 `Step::Copy`) reading from `LINE.written`,
    /// builds a prelude `HostList` that performs the copies on the GPU in
    /// flight order instead of waiting for the GPU fence on the CPU.
    pub(super) fn card_steps(&self, runs: &[&HostList]) -> Option<Taken> {
        if stage() == 0 || !late_exact() {
            return None;
        }
        let (written, readbacks, copies) = {
            let line = line();
            if line.written.is_empty() {
                return None;
            }
            (line.written.clone(), line.readbacks.clone(), copies(&line))
        };
        if readbacks_blocked(&readbacks, runs) {
            return None;
        }
        blocked_by(&written, runs, false)?;
        let taken = if copied_read(&copies, runs) {
            Err("a stage-2 copy is read through another host copy")
        } else {
            self.take_steps(&written, runs)
        };
        match taken {
            Ok(taken) => taken,
            Err(why) => {
                DONE[3].fetch_add(1, Ordering::Relaxed);
                static LOGGED_REASONS: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
                let mut seen = LOGGED_REASONS.lock().unwrap_or_else(|e| e.into_inner());
                if !seen.contains(&why) && seen.len() < 16 {
                    seen.push(why);
                    drop(seen);
                    tracing::info!(reason = why, "card_steps refused a blocked submission (logged once per reason)");
                }
                None
            }
        }
    }

    fn take_steps(
        &self,
        written: &[(usize, usize)],
        runs: &[&HostList],
    ) -> Result<Option<Taken>, &'static str> {
        let (does, steps, mut fill_targets) = does_of(written, runs);
        let chosen = plan(&does, stage())?;
        if chosen.is_empty() {
            return Ok(None);
        }
        let has_copies = chosen
            .iter()
            .any(|&(i, _)| matches!(does[i], Does::Copy { .. }));
        let (writers_raw, mirrors) = {
            let line = line();
            let mut all = writers(&line.line);
            all.extend(line.landing.iter().map(|w| Writer {
                shadow: w.shadow.clone(),
                ..*w
            }));
            // Guard against recycled readback ranges (`VICTORY_LATE_RECYCLE=2`).
            all.extend(line.readbacks.iter().map(|&(from, to)| Writer {
                flight: u64::MAX,
                shadow: None,
                from,
                to,
                copy: false,
            }));
            let mut all_mirrors = mirrors(&line.line);
            all_mirrors.extend(line.landing_mirrors.iter().cloned());
            (all, all_mirrors)
        };
        let mut writers = WriterIndex::new(writers_raw);
        let mut ops: Vec<Op> = Vec::with_capacity(chosen.len());
        let mut places: crate::turbo::FastMap<(usize, usize, usize, u32), u64> =
            crate::turbo::FastMap::default();
        let mut held: crate::turbo::FastMap<(usize, usize), Arc<Shadow>> =
            crate::turbo::FastMap::default();
        let mut room: crate::turbo::FastSet<usize> = crate::turbo::FastSet::default();
        let mut end = 0u64;
        for &(i, level) in &chosen {
            let Some(((src, _), (dst, _))) = reads_writes(&does[i]) else {
                continue;
            };
            let (Does::Copy { len, .. } | Does::Fill { len, .. }) = does[i] else {
                continue;
            };
            if len == 0 {
                return Err("nothing to read");
            }
            let from = match held.get(&(src, len)) {
                Some(from) => from.clone(),
                None => {
                    let from = holder_indexed(&writers, &mirrors, src, src + len)?;
                    held.insert((src, len), from.clone());
                    from
                }
            };
            let at = if has_copies {
                let place = (Arc::as_ptr(&from) as usize, src, len, level);
                match places.get(&place) {
                    Some(&at) => at,
                    None => {
                        if end + len as u64 > BETWEEN {
                            return Err("too much at once");
                        }
                        if !mapped(src, src + len, &mut room) {
                            return Err("not all of what it reads is mapped");
                        }
                        let at = end;
                        end = (end + len as u64).next_multiple_of(256);
                        places.insert(place, at);
                        at
                    }
                }
            } else {
                if !mapped(src, src + len, &mut room) {
                    return Err("not all of what it reads is mapped");
                }
                0
            };
            let to = match does[i] {
                Does::Copy { .. } => {
                    let to = holder_indexed(&writers, &mirrors, dst, dst + len)?;
                    if elsewhere(&does, Arc::as_ptr(&to) as usize, dst, dst + len) {
                        return Err("another host copy of what it writes is read");
                    }
                    if !mapped(dst, dst + len, &mut room) {
                        return Err("not all of what it writes is mapped");
                    }
                    writers.push(Writer {
                        flight: u64::MAX,
                        shadow: Some(to.clone()),
                        from: dst,
                        to: dst + len,
                        copy: true,
                    });
                    held.clear();
                    To::Copy(to, dst)
                }
                _ => match fill_targets[i].take().or_else(|| fill_to(runs, steps[i])) {
                    Some(FillTo::BufferAt(buffer, offset)) => To::BufferAt(buffer, offset),
                    None => return Err("fill target missing"),
                },
            };
            ops.push(Op {
                from: (from, src),
                len,
                at,
                level,
                to,
            });
        }
        let Some(mut own) = self.own_list(has_copies) else {
            return Err("no host list or buffer for it");
        };
        // First refresh all read/written host copies so title CPU writes beside
        // shader writes are uploaded before `own.list` executes.
        let mut spans: crate::turbo::FastMap<usize, (Arc<Shadow>, usize, usize)> =
            crate::turbo::FastMap::default();
        for op in &ops {
            let to = match &op.to {
                To::Copy(to, dst) => Some((to, *dst)),
                To::BufferAt(..) => None,
            };
            for (shadow, at) in std::iter::once((&op.from.0, op.from.1)).chain(to) {
                let span = spans
                    .entry(Arc::as_ptr(shadow) as usize)
                    .or_insert_with(|| (shadow.clone(), at, at + op.len));
                (span.1, span.2) = (span.1.min(at), span.2.max(at + op.len));
            }
        }
        for (shadow, from, to) in spans.into_values() {
            shadow.refresh(&own.list, from as u64, (to - from) as u64);
        }
        let mut copied = Vec::new();
        for op in &ops {
            if let To::Copy(to, dst) = &op.to {
                to.gpu_writes(&own.list, *dst as u64, op.len as u64, WriteOrigin::FlatMemory);
                copied.push((to.clone(), *dst, *dst + op.len));
            }
        }
        #[cfg(feature = "diagnostics")]
        own.list.note_op(|| {
            format!(
                "{} steps done on the card, {end} bytes (VICTORY_CARD_STEPS)",
                ops.len()
            )
        });
        let compute_fills = if !has_copies {
            record_pure_fills(self, &mut own, &ops)
        } else {
            let between = own
                .between
                .as_ref()
                .expect("stage-2 own_list allocates between");
            let levels = ops.iter().map(|op| op.level).max().unwrap_or(0);
            let mut unique_fill_bufs: Vec<&ID3D12Resource> = Vec::new();
            for level in 0..=levels {
                let mut reads = Vec::new();
                let mut copy_writes = Vec::new();
                let mut fill_writes = Vec::new();
                for op in ops.iter().filter(|op| op.level == level) {
                    let len = op.len as u64;
                    let read = (
                        &op.from.0.buffer,
                        op.from.0.offset(op.from.1 as u64),
                        op.at,
                        len,
                    );
                    if places
                        .remove(&(Arc::as_ptr(&op.from.0) as usize, op.from.1, op.len, level))
                        .is_some()
                    {
                        reads.push(read);
                    }
                    match &op.to {
                        To::Copy(to, dst) => {
                            copy_writes.push((&to.buffer, to.offset(*dst as u64), op.at, len));
                        }
                        To::BufferAt(buffer, offset) => {
                            fill_writes.push((buffer, *offset, op.at, len));
                            if !unique_fill_bufs
                                .iter()
                                .any(|b| b.as_raw() == buffer.as_raw())
                            {
                                unique_fill_bufs.push(buffer);
                                own.list.keep(buffer);
                            }
                        }
                    }
                }
                if !reads.is_empty() || !copy_writes.is_empty() || !fill_writes.is_empty() {
                    record(
                        level == 0,
                        &own.list.list,
                        between,
                        &reads,
                        &copy_writes,
                        &fill_writes,
                    );
                }
            }
            finish_fills(&own.list.list, &unique_fill_bufs);
            0
        };
        own.list.close();
        own.needs_reset = true;
        let copy_count = ops.iter().filter(|op| matches!(op.to, To::Copy(..))).count();
        DONE[0].fetch_add((ops.len() - copy_count) as u64, Ordering::Relaxed);
        DONE[1].fetch_add(copy_count as u64, Ordering::Relaxed);
        DONE[2].fetch_add(
            ops.iter().map(|op| op.len as u64).sum(),
            Ordering::Relaxed,
        );
        DONE[4].fetch_add(compute_fills as u64, Ordering::Relaxed);
        Ok(Some(Taken {
            own: Box::new(own),
            steps: chosen.iter().map(|&(i, _)| steps[i]).collect(),
            copied,
        }))
    }

    fn own_list(&self, need_between: bool) -> Option<Own> {
        let pooled = POOL.lock().unwrap_or_else(|e| e.into_inner()).pop();
        if let Some(mut own) = pooled {
            if own.needs_reset {
                own.list.reset();
                own.needs_reset = false;
            } else {
                own.list.reopen_if_needed();
            }
            if need_between && own.between.is_none() {
                let between = self.uav_buffer(BETWEEN)?;
                name(&between, || "copies of title memory on the card".into());
                own.between = Some(between);
            }
            return Some(own);
        }
        let between = if need_between {
            let b = self.uav_buffer(BETWEEN)?;
            name(&b, || "copies of title memory on the card".into());
            Some(b)
        } else {
            None
        };
        let list = self.new_list().ok()?;
        Some(Own {
            list,
            between,
            meta: None,
            needs_reset: false,
        })
    }
}

/// Per-frame telemetry line for `VICTORY_CARD_STEPS`.
pub(super) fn log(frames: f64) {
    if stage() == 0 {
        return;
    }
    let frames = frames.max(1.0);
    let d: Vec<f64> = DONE
        .iter()
        .map(|d| d.swap(0, Ordering::Relaxed) as f64 / frames)
        .collect();
    if d.iter().all(|&v| v == 0.0) {
        return;
    }
    tracing::info!(
        "GPU card_steps per frame (VICTORY_CARD_STEPS={}): {:.2} fills ({:.2} compute), {:.2} copies, {:.1} KiB; {:.2} refused",
        stage(),
        d[0],
        d[4],
        d[1],
        d[2] / 1024.0,
        d[3],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn copy(dst: usize, src: usize, len: usize, asked: bool) -> Does {
        Does::Copy { dst, src, len, asked }
    }

    fn fill(src: usize, len: usize, asked: bool) -> Does {
        Does::Fill {
            src,
            len,
            asked,
            to: true,
        }
    }

    fn stuck(src: usize, len: usize) -> Does {
        Does::Fill {
            src,
            len,
            asked: false,
            to: false,
        }
    }

    fn planned(does: &[Does]) -> Vec<(usize, u32)> {
        plan(does, 2).unwrap()
    }

    #[test]
    fn independent_and_dependent_steps_plan_in_order() {
        let does = [
            copy(1000, 5000, 100, false),
            fill(2000, 64, true),
            Does::Refresh {
                shadow: 1,
                from: 0,
                to: 9000,
            },
            copy(3000, 6000, 100, true),
            fill(1000, 64, false),
            Does::Read {
                from: 3100,
                to: 4000,
                asked: false,
            },
            stuck(3100, 5),
        ];
        assert_eq!(planned(&does), [(1, 0), (3, 0)]);
        assert_eq!(
            plan(&[fill(0, 64, true), fill(32, 64, true)], 1),
            Ok(vec![(0, 0), (1, 0)])
        );
        assert_eq!(plan(&[fill(0, 64, false)], 1), Ok(vec![]));

        let taken = copy(1000, 5000, 100, true);
        assert_eq!(planned(&[taken, fill(1099, 64, false)]), [(0, 0), (1, 1)]);
        assert_eq!(planned(&[fill(1099, 64, false), taken]), [(0, 0), (1, 1)]);
        assert!(plan(&[taken], 1).is_err());
        assert!(plan(&[taken, Does::Run], 2).is_err());
        assert!(plan(&[taken, stuck(1050, 3)], 2).is_err());
        assert_eq!(planned(&[stuck(1050, 3), taken]), [(1, 0)]);
        assert!(plan(&[copy(1000, 1050, 100, true)], 2).is_err());
    }

    #[test]
    fn levels_preserve_sequential_semantics() {
        let mut seed = 12345u32;
        let mut random = move |n: u32| {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
            (seed >> 16) % n
        };
        let (mut done, mut refused) = (0, 0);
        for _ in 0..1000 {
            let does: Vec<Does> = (0..2 + random(8))
                .map(|_| {
                    let (at, other, len) = (
                        random(60) as usize,
                        random(60) as usize,
                        1 + random(8) as usize,
                    );
                    let asked = random(4) == 0;
                    match random(8) {
                        0..4 => copy(at, other, len, asked),
                        4..6 => fill(at, len, asked),
                        6 => stuck(at, len),
                        _ => Does::Read {
                            from: at,
                            to: at + len,
                            asked: false,
                        },
                    }
                })
                .collect();
            let Ok(chosen) = plan(&does, 2) else {
                refused += 1;
                continue;
            };
            done += 1;
            let start: Vec<u32> = (0..80).collect();
            let mut memory = start.clone();
            let mut wanted = Vec::new();
            for d in &does {
                let (from, to) = match *d {
                    Does::Read { from, to, .. } => (from, to),
                    _ => reads_writes(d).unwrap().0,
                };
                wanted.push(memory[from..to].to_vec());
                if let Does::Copy { dst, src, len, .. } = *d {
                    memory.copy_within(src..src + len, dst);
                }
            }
            let mut cpu = start.clone();
            let taken = |i: usize| chosen.iter().any(|c| c.0 == i);
            for (i, d) in does.iter().enumerate().filter(|&(i, _)| !taken(i)) {
                let (from, to) = match *d {
                    Does::Read { from, to, .. } => (from, to),
                    _ => reads_writes(d).unwrap().0,
                };
                assert_eq!(cpu[from..to], wanted[i][..]);
                if let Does::Copy { dst, src, len, .. } = *d {
                    cpu.copy_within(src..src + len, dst);
                }
            }
            let mut card = cpu.clone();
            for level in 0..=chosen.iter().map(|c| c.1).max().unwrap_or(0) {
                let of: Vec<usize> = chosen
                    .iter()
                    .filter(|c| c.1 == level)
                    .map(|c| c.0)
                    .collect();
                let before = card.clone();
                for i in of {
                    let ((from, to), (dst, _)) = reads_writes(&does[i]).unwrap();
                    assert_eq!(before[from..to], wanted[i][..]);
                    if matches!(does[i], Does::Copy { .. }) {
                        card[dst..dst + to - from].copy_from_slice(&before[from..to]);
                    }
                }
            }
            assert_eq!(card, memory);
        }
        assert!(done > 100 && refused > 20, "{done} {refused}");
    }

    #[test]
    fn gpu_record_copies_into_fill_and_shadow_targets_cleanly() {
        let Some(host) = host() else {
            return;
        };
        let (src, src_data) = host.shared_buffer(1 << 16).unwrap();
        let (fill_dst, fill_data) = host.shared_buffer(1 << 16).unwrap();
        // SAFETY: 64 KiB mappings.
        let (src_bytes, fill_bytes) = unsafe {
            (
                std::slice::from_raw_parts_mut(src_data, 1 << 16),
                std::slice::from_raw_parts_mut(fill_data, 1 << 16),
            )
        };
        for (i, (s, f)) in src_bytes.iter_mut().zip(fill_bytes.iter_mut()).enumerate() {
            *s = (i as u8).wrapping_mul(7) ^ (i >> 8) as u8;
            *f = 0xCC;
        }
        // Simulate a CPU-written CBV at offset 0..256 and a GPU-filled CBV at offset 256..736.
        fill_bytes[..256].fill(0x55);
        let expected_fill = src_bytes[4096..4096 + 480].to_vec();
        let mut own = host.own_list(true).unwrap();
        record(
            true,
            &own.list.list,
            own.between.as_ref().unwrap(),
            &[(&src, 4096, 0, 480)],
            &[],
            &[(&fill_dst, 256, 0, 480)],
        );
        finish_fills(&own.list.list, &[&fill_dst]);
        own.list.close();
        own.needs_reset = true;
        // Subsequent list in the same ExecuteCommandLists reads `fill_dst` (now in GENERIC_READ).
        let next = host.new_list().unwrap();
        let (readout, readout_data) = host.shared_buffer(1024).unwrap();
        // SAFETY: open list; live buffers.
        unsafe {
            next.list.CopyBufferRegion(&readout, 0, &fill_dst, 0, 256);
            next.list.CopyBufferRegion(&readout, 256, &fill_dst, 256, 480);
        }
        next.close();
        host.execute(&[&own.list, &next]);
        assert_eq!(host.log_messages(), None);
        // SAFETY: 1024-byte mapping.
        let readout_bytes = unsafe { std::slice::from_raw_parts(readout_data, 1024) };
        assert!(readout_bytes[..256].iter().all(|&b| b == 0x55));
        assert_eq!(&readout_bytes[256..256 + 480], &expected_fill[..]);
        assert!(fill_bytes[256 + 480..1024].iter().all(|&b| b == 0xCC));
        POOL.lock().unwrap().push(own);
    }

    #[test]
    fn readbacks_blocked_catches_refresh_gpu_write_and_fill_conflicts() {
        let Some(host) = host() else {
            return;
        };
        let backing = vec![0u8; 4096];
        let base = backing.as_ptr() as u64;
        let resource_id = base as usize ^ 0xA5A5;
        crate::shadow::register(resource_id, base, backing.len() as u64);
        let shadow = crate::shadow::find(base, backing.len() as u64).unwrap();

        let rb = [(base as usize + 256, base as usize + 512)];
        // Disjoint refresh + fill: not blocked by readbacks.
        let disjoint = host.new_list().unwrap();
        shadow.refresh(&disjoint, base + 1024, 256);
        disjoint.defer_fill(std::ptr::null_mut(), backing.as_ptr().wrapping_add(1024), 64);
        assert!(!readbacks_blocked(&rb, &[&disjoint]));
        disjoint.close();

        // Overlapping `Step::Refresh`: blocked by readbacks.
        let with_refresh = host.new_list().unwrap();
        shadow.refresh(&with_refresh, base + 300, 64);
        assert!(readbacks_blocked(&rb, &[&with_refresh]));
        with_refresh.close();

        // Overlapping `Step::GpuWrite`: blocked by readbacks.
        let with_write = host.new_list().unwrap();
        shadow.gpu_writes(&with_write, base + 400, 64, WriteOrigin::ViewUav);
        assert!(readbacks_blocked(&rb, &[&with_write]));
        with_write.close();

        // Overlapping `Step::Fill`: blocked by readbacks.
        let with_fill = host.new_list().unwrap();
        with_fill.defer_fill(std::ptr::null_mut(), backing.as_ptr().wrapping_add(256), 64);
        assert!(readbacks_blocked(&rb, &[&with_fill]));
        with_fill.close();

        // Empty readbacks never block.
        assert!(!readbacks_blocked(&[], &[&with_refresh, &with_write, &with_fill]));

        crate::shadow::unregister(resource_id, base);
        drop(backing);
    }

    #[test]
    fn holder_resolves_mirrored_place_copy_and_rejects_unmirrored_two_shadow_writes() {
        let Some(_host) = host() else {
            return;
        };
        let backing = vec![0u8; 256 << 10];
        let base = backing.as_ptr() as u64;
        let inner_addr = base + (64 << 10);
        let outer_tag = base as usize ^ 0xB101;
        let inner_tag = inner_addr as usize ^ 0xB102;
        crate::shadow::register(outer_tag, base, 256 << 10);
        crate::shadow::register(inner_tag, inner_addr, 32 << 10);
        let outer = crate::shadow::find(base, 4096).expect("outer shadow");
        let inner = crate::shadow::find(inner_addr, 4096).expect("inner shadow");
        assert_ne!(outer.id(), inner.id());

        let a = inner_addr as usize;
        let b = a + 64;
        let writers = vec![
            Writer { flight: 10, shadow: Some(inner.clone()), from: a, to: b, copy: false },
            Writer { flight: 10, shadow: Some(outer.clone()), from: a, to: b, copy: false },
        ];
        // Without a mirror, two different host copies MUST be rejected.
        assert!(holder(&writers, &[], a, b).is_err());

        // With a matching `place_copy` mirror at flight >= 10, both inner and wider outer reads resolve.
        let mirrors = vec![Mirror {
            flight: 10,
            from: a,
            to: b,
            targets: vec![inner.clone(), outer.clone()],
        }];
        let chosen = holder(&writers, &mirrors, a, b).expect("mirrored range resolves");
        assert!(Arc::ptr_eq(&chosen, &inner) || Arc::ptr_eq(&chosen, &outer));
        // Wider read spanning outside `inner` must select `outer`.
        let chosen_wide = holder(&writers, &mirrors, a - 64, b + 64).expect("wide read picks outer");
        assert!(Arc::ptr_eq(&chosen_wide, &outer));

        // A later unmirrored flight (flight 11) writing only `inner` must pick `inner` for [a, b)
        // and refuse a wide read outside `inner`.
        let mut writers2 = writers;
        writers2.push(Writer { flight: 11, shadow: Some(inner.clone()), from: a, to: b, copy: false });
        let chosen_latest = holder(&writers2, &mirrors, a, b).expect("later inner write picks inner");
        assert!(Arc::ptr_eq(&chosen_latest, &inner));
        assert!(holder(&writers2, &mirrors, a - 64, b + 64).is_err());

        crate::shadow::unregister(inner_tag, inner_addr);
        crate::shadow::unregister(outer_tag, base);
        drop((outer, inner, chosen, chosen_wide, chosen_latest, backing));
    }

    #[test]
    fn compute_fill_batch_copies_aligned_and_tail_fills_on_gpu() {
        let Some(host) = host() else {
            return;
        };
        let mut backing = vec![0u8; 8192];
        for (i, b) in backing.iter_mut().enumerate() {
            *b = ((i * 31 + 7) & 0xFF) as u8;
        }
        let base = backing.as_ptr() as u64;
        let tag = base as usize ^ 0xC301;
        crate::shadow::register(tag, base, backing.len() as u64);
        let shadow = crate::shadow::find(base, backing.len() as u64).expect("shadow");
        assert!(!shadow.carded());
        assert_eq!(shadow.update(base as usize, backing.len()), backing.len());
        let (fill_dst, fill_ptr) = host.shared_buffer(4096).unwrap();
        // SAFETY: 4096-byte mapping.
        let fill_bytes = unsafe { std::slice::from_raw_parts_mut(fill_ptr, 4096) };
        fill_bytes.fill(0xCC);
        fill_bytes[..256].fill(0x55);

        let mut own = host.own_list(false).unwrap();
        // 3 fills: 20B (4-dword vec + 1-dword tail), 480B (vec), 1028B (large + 1-dword tail).
        let ops = vec![
            Op {
                from: (shadow.clone(), base as usize + 64),
                len: 20,
                at: 0,
                level: 0,
                to: To::BufferAt(fill_dst.clone(), 256),
            },
            Op {
                from: (shadow.clone(), base as usize + 1024),
                len: 480,
                at: 0,
                level: 0,
                to: To::BufferAt(fill_dst.clone(), 512),
            },
            Op {
                from: (shadow.clone(), base as usize + 4096),
                len: 1028,
                at: 0,
                level: 0,
                to: To::BufferAt(fill_dst.clone(), 1024),
            },
        ];
        assert_eq!(record_pure_fills(host, &mut own, &ops), 3);
        own.list.close();
        own.needs_reset = true;
        let next = host.new_list().unwrap();
        let (readout, readout_ptr) = host.shared_buffer(4096).unwrap();
        // SAFETY: `fill_dst` transitioned to `GENERIC_READ` at the end of `own.list`.
        unsafe {
            next.list.CopyBufferRegion(&readout, 0, &fill_dst, 0, 4096);
        }
        next.close();
        host.execute(&[&own.list, &next]);
        assert_eq!(host.log_messages(), None);

        // SAFETY: 4096-byte mapping.
        let out = unsafe { std::slice::from_raw_parts(readout_ptr, 4096) };
        assert!(out[..256].iter().all(|&b| b == 0x55));
        assert_eq!(&out[256..276], &backing[64..84]);
        assert!(out[276..512].iter().all(|&b| b == 0xCC));
        assert_eq!(&out[512..992], &backing[1024..1504]);
        assert_eq!(&out[1024..2052], &backing[4096..5124]);
        assert!(out[2052..4096].iter().all(|&b| b == 0xCC));

        crate::shadow::unregister(tag, base);
        POOL.lock().unwrap().push(own);
        drop((shadow, backing));
    }
}
