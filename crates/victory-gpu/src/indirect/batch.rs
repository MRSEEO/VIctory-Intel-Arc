//! Batched clamping and zero-record elision for single-record `ExecuteIndirect`
//! calls (`max == 1`, `count == None`).
//!
//! Up to [`JOBS`] single-record executions across up to [`SOURCES`] argument
//! buffers are clamped in a single compute dispatch (`CS_BatchCompact`). For
//! every job `i`, the shader writes:
//! - the clamped indirect argument record to `dst_args[job.z]`, and
//! - a 32-bit live count (`1` if non-empty and within budget, else `0`) to
//!   `dst_counts[job.w]`.
//!
//! Callers pass `Some(&dst_counts)` at `job.w` to `ExecuteIndirect` so Intel
//! DG2's Command Streamer skips empty (`instanceCount == 0` / `vertexCount == 0`
//! / `groupCount == 0`) draws without stalling the pipeline, while eliminating
//! up to 255 Compute <-> Graphics switches per batch.

use windows::Win32::Graphics::Direct3D12::*;

use super::{Clamp, uav_barrier};
use crate::host::transition;

/// Synthetic batch job kind for split indirect dispatches (`USER_GROUP_BASE`,
/// 2 parts of up to 65,535 groups in X: 24 B args in one 32 B `SLOT`, 2×4 B
/// per-part `0/1` counts in one 8 B `COUNT_SLOT`).
pub(crate) const KIND_SPLIT_DISPATCH: u32 = 3;

/// Maximum jobs compacted by one batch pass.
pub(crate) const JOBS: u32 = 256;
/// Byte size of the upload job table: 16-byte header (count + pad) + `JOBS * 16`.
pub(crate) const TABLE: u64 = 16 + 16 * JOBS as u64;
/// Byte stride of each clamped argument slot in `batch_args` (`>= max(20, 2 * 12)`).
pub(crate) const SLOT: u32 = 32;
/// Byte stride of each count slot in `batch_counts` (1 count for single-record
/// jobs at `+0`, 2 per-part counts at `+0` and `+4` for [`KIND_SPLIT_DISPATCH`]).
pub(crate) const COUNT_SLOT: u32 = 8;
/// Maximum distinct source argument buffers bound per batch pass.
pub(crate) const SOURCES: usize = 8;
/// Maximum batches per device-local scratch chunk (`16 * 256 * 32 = 128 KiB` args,
/// `16 * 256 * 8 = 32 KiB` counts).
pub(crate) const BATCHES: u32 = 16;
/// Maximum deduplicated executions charged by one job (fits 32-bit cost * times).
pub(crate) const TIMES: u32 = 31;

pub(crate) const SOURCE: &str = r#"
#define RS "SRV(t0), SRV(t1), SRV(t2), SRV(t3), SRV(t4), SRV(t5), SRV(t6), SRV(t7), SRV(t8), UAV(u0), UAV(u1), UAV(u2)"
ByteAddressBuffer src0 : register(t0);
ByteAddressBuffer src1 : register(t1);
ByteAddressBuffer src2 : register(t2);
ByteAddressBuffer src3 : register(t3);
ByteAddressBuffer src4 : register(t4);
ByteAddressBuffer src5 : register(t5);
ByteAddressBuffer src6 : register(t6);
ByteAddressBuffer src7 : register(t7);
// Header: uint count at byte 0. Per job at 16 + i * 16:
//   x: source (0..2) | kind (4..7) | words (8..11) | times (16..31)
//   y: byte offset in source
//   z: byte offset in dst_args
//   w: byte offset in dst_counts
ByteAddressBuffer jobs : register(t8);
RWByteAddressBuffer dst_args : register(u0);
RWByteAddressBuffer dst_counts : register(u1);
RWByteAddressBuffer budget : register(u2);
#ifndef BUDGET_SHIFT
#define BUDGET_SHIFT 27
#endif
static const uint BUDGET = 1u << BUDGET_SHIFT;
static const uint MOST_DRAW = 1u << 23;
static const uint GROUPS = 1u << 20;
groupshared uint costs[64];
groupshared uint fits[64];
groupshared uint largest_asked;
groupshared uint all_asked;
uint load_src(uint source, uint at) {
    if (source == 0u) return src0.Load(at);
    if (source == 1u) return src1.Load(at);
    if (source == 2u) return src2.Load(at);
    if (source == 3u) return src3.Load(at);
    if (source == 4u) return src4.Load(at);
    if (source == 5u) return src5.Load(at);
    if (source == 6u) return src6.Load(at);
    return src7.Load(at);
}
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
    uint count = jobs.Load(0);
    bool active = id.x < count;
    uint4 job = uint4(0u, 0u, 0u, 0u);
    uint record[5] = { 0u, 0u, 0u, 0u, 0u };
    uint cost = 0u;
    uint asked = 0u;
    uint kind = 0u;
    uint words = 0u;
    bool non_empty = false;
    if (gi == 0u) {
        largest_asked = 0u;
        all_asked = 0u;
    }
    if (active) {
        job = jobs.Load4(16u + id.x * 16u);
        kind = (job.x >> 4u) & 15u;
        words = min((job.x >> 8u) & 15u, 5u);
        for (uint w = 0u; w < words; w++) {
            record[w] = load_src(job.x & 7u, job.y + w * 4u);
        }
        if (kind <= 1u) {
            // A record with >= MOST_DRAW vertices/indices per instance is an
            // unfilled title slot (e.g. 0xFFFFFFFF): reject to empty with 0 cost.
            if (record[0] >= MOST_DRAW) {
                record[0] = 0u;
                record[1] = 0u;
            }
            uint c = record[0];
            uint inst = min(record[1], (1u << 26) / max(c, 1u));
            record[1] = inst;
            non_empty = (c > 0u && inst > 0u);
            cost = non_empty ? (c * inst) : 0u;
        } else if (kind == 2u) {
            uint3 g = min(uint3(record[0], record[1], record[2]), uint3(65535u, 65535u, 65535u));
            if ((g.y != 0u && g.x > GROUPS / g.y) || (g.z != 0u && g.x * g.y > GROUPS / g.z)) {
                g = uint3(0u, 0u, 0u);
            }
            record[0] = g.x;
            record[1] = g.y;
            record[2] = g.z;
            non_empty = (g.x > 0u && g.y > 0u && g.z > 0u);
            cost = non_empty ? (g.x * g.y * g.z * 64u) : 0u;
        } else if (kind == 3u) {
            // Split dispatch (`USER_GROUP_BASE`, 2 parts of up to 65,535 groups in X):
            // matches `COMPACT_ORDERED_SOURCE` `IN_PARTS` clamping and per-part counts.
            uint3 asked3 = uint3(record[0], record[1], record[2]);
            uint3 g = min(asked3, uint3(65535u, 65535u, 65535u));
            if (g.y <= 1u && g.z <= 1u && asked3.x <= 2u * 65535u) {
                g.x = asked3.x;
            }
            if ((g.y != 0u && g.x > GROUPS / g.y) || (g.z != 0u && g.x * g.y > GROUPS / g.z)) {
                g = uint3(0u, 0u, 0u);
            }
            record[0] = g.x;
            record[1] = g.y;
            record[2] = g.z;
            non_empty = (g.x > 0u && g.y > 0u && g.z > 0u);
            cost = non_empty ? (g.x * g.y * g.z * 64u) : 0u;
        } else {
            // Unfilled mesh dispatch slots hold all-ones (0xFFFFFFFF): reject
            // > 65535 groups to empty so the GPU never launches 65,535 garbage
            // meshlet groups reading out-of-bounds buffers.
            if (record[0] > 65535u) {
                record[0] = 0u;
                record[1] = 0u;
                record[2] = 0u;
            }
            asked = record[0];
            // Console DispatchMesh indirect args are 1D (`X` only; e.g. `CS_CalcChunkOffsets` writes `(X, 0, 0, 0)`).
            uint3 g = (record[0] > 0u)
                ? uint3(record[0], 1u, 1u)
                : uint3(0u, min(record[1], 1u), min(record[2], 1u));
            record[0] = g.x;
            record[1] = g.y;
            record[2] = g.z;
            non_empty = (g.x > 0u);
            cost = non_empty ? (g.x * 128u) : 0u;
        }
        uint times = max(job.x >> 16u, 1u);
        cost = (cost > 0u && times > BUDGET / cost) ? (BUDGET + 1u) : (cost * times);
    }
    costs[gi] = cost;
    GroupMemoryBarrierWithGroupSync();
    if (active && kind == 10u && asked > 0u) {
        uint was;
        InterlockedMax(largest_asked, asked, was);
        InterlockedAdd(all_asked, min(asked, 1u << 24), was);
    }
    uint first = id.x - gi;
    uint n = count > first ? min(64u, count - first) : 0u;
    if (gi == 0u && n > 0u) {
        uint before;
        budget.InterlockedOr(0u, 0u, before);
        [allow_uav_condition]
        while (before < BUDGET) {
            uint next = before;
            for (uint j = 0u; j < n; j++) {
                uint c = costs[j];
                if (c > 0u && next < BUDGET && BUDGET - next >= c) {
                    next += c;
                }
            }
            if (next == before) break;
            uint prev;
            budget.InterlockedCompareExchange(0u, before, next, prev);
            if (prev == before) break;
            before = prev;
        }
        uint at = before;
        for (uint k = 0u; k < n; k++) {
            uint c = costs[k];
            uint fit = 1u;
            if (c > 0u) {
                bool ok = (at < BUDGET && BUDGET - at >= c);
                fit = ok ? 1u : 0u;
                if (ok) {
                    at += c;
                }
            }
            fits[k] = fit;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi == 0u && n > 0u && all_asked > 0u) {
        uint was;
        budget.InterlockedMax(4u, largest_asked, was);
        budget.InterlockedAdd(8u, all_asked, was);
    }
    if (!active) {
        return;
    }
    bool live = non_empty && (fits[gi] != 0u);
    if (kind == 3u) {
        uint3 g = live ? uint3(record[0], record[1], record[2]) : uint3(0u, 0u, 0u);
        for (uint part = 0u; part < 2u; part++) {
            uint before_x = part * 65535u;
            uint px = g.x > before_x ? min(g.x - before_x, 65535u) : 0u;
            dst_args.Store3(job.z + part * 12u, uint3(px, g.y, g.z));
            bool part_live = (px > 0u && g.y > 0u && g.z > 0u);
            dst_counts.Store(job.w + part * 4u, part_live ? 1u : 0u);
        }
        return;
    }
    if (!live) {
        record[0] = 0u;
        record[1] = 0u;
        if (kind > 1u) {
            record[2] = 0u;
        }
    }
    for (uint s = 0u; s < words; s++) {
        dst_args.Store(job.z + s * 4u, record[s]);
    }
    dst_counts.Store(job.w, live ? 1u : 0u);
}
"#;

/// Dword count of a single-argument indirect record of `kind`.
pub(crate) fn words(kind: u32) -> Option<u32> {
    if kind == KIND_SPLIT_DISPATCH {
        return Some(3);
    }
    super::min_stride(kind).map(|bytes| bytes / 4)
}

/// Packs a batch job's first word.
pub(crate) fn job(source: u32, kind: u32, times: u32) -> u32 {
    source | (kind << 4) | (words(kind).unwrap_or(0) << 8) | (times << 16)
}

/// CPU-filled upload table for an open batch pass.
#[derive(Default)]
pub(crate) struct Table {
    at: usize,
    args_base: u32,
    counts_base: u32,
    sources: [u64; SOURCES],
    times: Vec<u32>,
    known: crate::turbo::FastMap<(u32, u32, u32), u32>,
}

impl Table {
    /// Creates an empty job table mapped at `at`.
    ///
    /// # Safety
    /// `at` points to [`TABLE`] bytes of 4-byte aligned mapped upload memory
    /// that remain valid until the command list finishes executing.
    pub(crate) unsafe fn new(
        at: *mut u8,
        args_base: u32,
        counts_base: u32,
        sources: [u64; SOURCES],
    ) -> Table {
        // SAFETY: caller guarantees `at` is valid mapped upload memory.
        unsafe { at.cast::<u32>().write_volatile(0) };
        Table {
            at: at as usize,
            args_base,
            counts_base,
            sources,
            ..Table::default()
        }
    }

    /// Reserves or deduplicates a job for `(id, offset, kind)` and returns
    /// `(args_offset, count_offset)` in the batch scratch buffers.
    pub(crate) fn place(&mut self, id: u64, offset: u64, kind: u32) -> Option<(u64, u64)> {
        let source = self.sources.iter().position(|&s| s == id)? as u32;
        let offset = u32::try_from(offset).ok().filter(|o| o.is_multiple_of(4))?;
        offset.checked_add(words(kind)? * 4)?;
        let key = (source, offset, kind);
        let table = self.at as *mut u32;
        let offsets = |i: u32| {
            (
                u64::from(self.args_base + i * SLOT),
                u64::from(self.counts_base + i * COUNT_SLOT),
            )
        };
        if let Some(&i) = self.known.get(&key)
            && self.times[i as usize] < TIMES
        {
            self.times[i as usize] += 1;
            // SAFETY: slot `i < JOBS` inside mapped `TABLE`.
            unsafe {
                table
                    .add(4 + 4 * i as usize)
                    .write_volatile(job(source, kind, self.times[i as usize]));
            }
            return Some(offsets(i));
        }
        let i = self.times.len() as u32;
        if i == JOBS {
            return None;
        }
        self.times.push(1);
        self.known.insert(key, i);
        let (args_off, count_off) = offsets(i);
        // SAFETY: slot `i < JOBS` inside mapped `TABLE`.
        unsafe {
            let to = table.add(4 + 4 * i as usize);
            to.write_volatile(job(source, kind, 1));
            to.add(1).write_volatile(offset);
            to.add(2).write_volatile(args_off as u32);
            to.add(3).write_volatile(count_off as u32);
            table.write_volatile(i + 1);
        }
        Some((args_off, count_off))
    }
}

/// Records the batch compaction dispatch into `l`, leaving `dst_args` and
/// `dst_counts` in `D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT`.
#[allow(clippy::too_many_arguments)]
pub(super) fn record(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    dst_args: &ID3D12Resource,
    dst_counts: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    budget: u64,
    sources: [u64; SOURCES],
    jobs: u64,
) {
    // SAFETY: open command list, live pipeline/resources; sources & jobs table
    // are read in GENERIC_READ / promoted COMMON, dst buffers transition
    // `before -> UNORDERED_ACCESS -> INDIRECT_ARGUMENT`.
    unsafe {
        l.ResourceBarrier(&[
            uav_barrier(),
            transition(dst_args, before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            transition(dst_counts, before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        ]);
        l.SetComputeRootSignature(&c.root);
        l.SetPipelineState(&c.pso);
        for (i, source) in sources.into_iter().enumerate() {
            l.SetComputeRootShaderResourceView(i as u32, source);
        }
        l.SetComputeRootShaderResourceView(SOURCES as u32, jobs);
        l.SetComputeRootUnorderedAccessView(SOURCES as u32 + 1, dst_args.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(SOURCES as u32 + 2, dst_counts.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(SOURCES as u32 + 3, budget);
        l.Dispatch(JOBS.div_ceil(64), 1, 1);
        l.ResourceBarrier(&[
            transition(
                dst_args,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            ),
            transition(
                dst_counts,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            ),
        ]);
    }
}
