//! Per-submission owned upload memory for dirty card-buffer bytes
//! (`VICTORY_SEND_OWN`, default ON = `1`; `=0` disables for A/B testing).
//!
//! Ported from `_ref_cgbj/crates/victory-gpu/src/host/send.rs`. Without this,
//! `Host::card_before` records `CopyBufferRegion` directly from each copy's
//! shared `Card::staging`; under `VICTORY_RELAY=2` later submissions overwrite
//! `Card::staging` before the earlier submission's `card.sync` runs on the GPU
//! (causing the missing-eyes race). Copying dirty bytes into per-submission
//! owned upload memory right inside `card_before` eliminates that race and
//! packs short `<= 256 B` 4-byte-aligned runs into one compute scatter
//! dispatch per copy.

use super::*;
use crate::shadow::Shadow;

/// Whether dirty card-buffer uploads copy from per-submission owned memory
/// (`VICTORY_SEND_OWN`, default ON = `1`, `=0` disables).
pub(super) fn own() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_OWN").is_none_or(|v| v != "0"))
}

fn parse_own_reuse(raw: Option<&std::ffi::OsStr>) -> bool {
    raw.is_some_and(|v| v == "1")
}

/// Whether `>= 4 KiB` non-busy card-send runs hash and reuse immutable upload
/// slices across submissions (`VICTORY_SEND_OWN_REUSE`, default OFF = `0`, `=1` enables).
pub(super) fn own_reuse() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_own_reuse(std::env::var_os("VICTORY_SEND_OWN_REUSE").as_deref()))
}

/// Runs up to this many bytes (4-byte aligned) go as `(offset, value)` scatter pairs.
const SHORT: usize = 256;

/// Whether a run of `len` bytes at offset `at` goes as scatter pairs.
fn short(at: usize, len: usize) -> bool {
    len > 0 && len <= SHORT && at.is_multiple_of(4) && len.is_multiple_of(4)
}

const SCATTER: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer Part : register(b0) { uint at; uint count; };
ByteAddressBuffer pairs : register(t0);
RWByteAddressBuffer card : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) return;
    uint2 p = pairs.Load2(at + id.x * 8u);
    card.Store(p.x, p.y);
}
"#;

const SCATTER_MASKED: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer Part : register(b0) { uint at; uint count; };
ByteAddressBuffer masked : register(t0);
RWByteAddressBuffer card : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) return;
    uint3 m = masked.Load3(at + id.x * 12u);
    uint cur = card.Load(m.x);
    card.Store(m.x, (cur & m.y) | m.z);
}
"#;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    masked_pso: ID3D12PipelineState,
}

fn pass(host: &Host) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let code = compile(SCATTER, windows::core::s!("main"), windows::core::s!("cs_5_1")).ok()?;
        let masked_code =
            compile(SCATTER_MASKED, windows::core::s!("main"), windows::core::s!("cs_5_1")).ok()?;
        // SAFETY: `code` and `masked_code` are valid DXBC with identical embedded root signature.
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
            let masked_pso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: masked_code.as_ptr().cast(),
                        BytecodeLength: masked_code.len(),
                    },
                    ..Default::default()
                })
                .ok()?;
            name(&pso, || "victory: changed words sent to the card".into());
            name(&masked_pso, || "victory: changed partial words sent to the card".into());
            Some(Pass { root, pso, masked_pso })
        }
    })
    .as_ref()
}

/// Per-submission owned upload memory, persistently mapped.
pub(super) struct Memory {
    id: u64,
    buffer: ID3D12Resource,
    data: usize,
    size: u64,
}

// SAFETY: D3D12 buffer is free-threaded; upload slice contents remain immutable while shared.
unsafe impl Send for Memory {}
// SAFETY: Shared cached slices only expose immutable `buffer` handles across threads.
unsafe impl Sync for Memory {}

/// Minimum byte length of a long card-send run eligible for content-hashed reuse caching.
const CACHE_MIN_RUN: usize = 4096;

static NEXT_MEMORY_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
static CACHE_BACKING_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[derive(Clone, Copy, Eq, PartialEq, Hash)]
struct SliceKey {
    shadow_id: u64,
    offset: usize,
    len: usize,
}

struct CachedSlice {
    hash: [u8; 32],
    memory: std::sync::Arc<Memory>,
    mem_offset: u64,
    last_used: u64,
}

struct CacheBacking {
    memory: std::sync::Arc<Memory>,
    live_bytes: u64,
    last_used: u64,
}

#[derive(Default)]
struct CacheState {
    slices: crate::turbo::FastMap<SliceKey, CachedSlice>,
    backings: crate::turbo::FastMap<u64, CacheBacking>,
    backing_bytes: u64,
    seq: u64,
}

impl CacheState {
    fn sync_backing_metric(&self) {
        CACHE_BACKING_BYTES.store(self.backing_bytes, Ordering::Relaxed);
    }

    fn evict_backing(&mut self, mem_id: u64, recycled: &mut Vec<std::sync::Arc<Memory>>) {
        let Some(backing) = self.backings.remove(&mem_id) else {
            return;
        };
        self.backing_bytes = self.backing_bytes.saturating_sub(backing.memory.size);
        self.slices.retain(|_, slice| slice.memory.id != mem_id);
        recycled.push(backing.memory);
        self.sync_backing_metric();
    }

    fn remove_slice(&mut self, key: &SliceKey, recycled: &mut Vec<std::sync::Arc<Memory>>) {
        let Some(old) = self.slices.remove(key) else {
            return;
        };
        let mem_id = old.memory.id;
        drop(old);
        if let Some(backing) = self.backings.get_mut(&mem_id) {
            backing.live_bytes = backing.live_bytes.saturating_sub(key.len as u64);
            if backing.live_bytes == 0 {
                self.evict_backing(mem_id, recycled);
            }
        }
    }

    fn trim_to(&mut self, limit: u64, recycled: &mut Vec<std::sync::Arc<Memory>>) -> u64 {
        while self.backing_bytes > limit {
            let Some((&oldest_id, _)) = self.backings.iter().min_by_key(|(_, b)| b.last_used)
            else {
                self.backing_bytes = 0;
                break;
            };
            self.evict_backing(oldest_id, recycled);
        }
        self.sync_backing_metric();
        self.backing_bytes
    }

    fn lookup(
        &mut self,
        key: SliceKey,
        hash: &[u8; 32],
        recycled: &mut Vec<std::sync::Arc<Memory>>,
    ) -> Option<(std::sync::Arc<Memory>, u64)> {
        {
            let entry = self.slices.get_mut(&key)?;
            if &entry.hash == hash {
                self.seq = self.seq.wrapping_add(1);
                entry.last_used = self.seq;
                let mem = std::sync::Arc::clone(&entry.memory);
                let mem_offset = entry.mem_offset;
                if let Some(backing) = self.backings.get_mut(&mem.id) {
                    backing.last_used = self.seq;
                }
                return Some((mem, mem_offset));
            }
        }
        self.remove_slice(&key, recycled);
        None
    }

    fn insert_batch(
        &mut self,
        fresh: &std::sync::Arc<Memory>,
        entries: Vec<(SliceKey, [u8; 32], u64)>,
        budget: u64,
        recycled: &mut Vec<std::sync::Arc<Memory>>,
    ) {
        if entries.is_empty() {
            return;
        }
        for (key, _, _) in &entries {
            self.remove_slice(key, recycled);
        }
        let entry_bytes: u64 = entries.iter().map(|(k, _, _)| k.len as u64).sum();
        if budget == 0
            || fresh.size > budget
            || (fresh.size > (4 << 20) && entry_bytes.saturating_mul(4) < fresh.size)
        {
            return;
        }
        let _ = self.trim_to(budget.saturating_sub(fresh.size), recycled);
        self.seq = self.seq.wrapping_add(1);
        let seq = self.seq;
        self.backing_bytes = self.backing_bytes.saturating_add(fresh.size);
        self.backings.insert(
            fresh.id,
            CacheBacking {
                memory: std::sync::Arc::clone(fresh),
                live_bytes: entry_bytes,
                last_used: seq,
            },
        );
        for (key, hash, mem_offset) in entries {
            self.slices.insert(
                key,
                CachedSlice {
                    hash,
                    memory: std::sync::Arc::clone(fresh),
                    mem_offset,
                    last_used: seq,
                },
            );
        }
        self.sync_backing_metric();
    }
}

/// Reusable owned upload buffers returned after their submission finishes.
static SPARE: Mutex<Vec<Memory>> = Mutex::new(Vec::new());
/// Content-hashed immutable upload slices reused across unchanged `>= 4 KiB` runs.
static REUSE_CACHE: Mutex<Option<CacheState>> = Mutex::new(None);

/// Budget for pooled `SPARE` upload buffers, calibrated for 8 GB VRAM / 32 GB RAM.
fn kept_for(
    critical_commit: bool,
    vram_critical: bool,
    pressured: bool,
    vram_pressured: bool,
    limited_host_ram: bool,
) -> u64 {
    if critical_commit || vram_critical {
        0
    } else if pressured || vram_pressured {
        16 << 20
    } else if limited_host_ram {
        64 << 20
    } else {
        128 << 20
    }
}

fn cache_kept_for(
    critical_commit: bool,
    vram_critical: bool,
    pressured: bool,
    vram_pressured: bool,
    limited_host_ram: bool,
) -> u64 {
    if critical_commit || vram_critical {
        0
    } else if pressured || vram_pressured {
        16 << 20
    } else if limited_host_ram {
        32 << 20
    } else {
        48 << 20
    }
}

fn kept() -> u64 {
    kept_for(
        crate::residency::critical_commit(),
        crate::residency::vram_critical(),
        crate::residency::pressured(),
        crate::residency::vram_pressured(),
        crate::residency::limited_host_ram(),
    )
}

fn cache_kept_active() -> u64 {
    cache_kept_for(
        crate::residency::critical_commit(),
        crate::residency::vram_critical(),
        crate::residency::pressured(),
        crate::residency::vram_pressured(),
        crate::residency::limited_host_ram(),
    )
}

fn cache_kept() -> u64 {
    if own_reuse() { cache_kept_active() } else { 0 }
}

fn recycle_unreferenced(memories: Vec<std::sync::Arc<Memory>>, spare_limit: u64) {
    let mut returned = Vec::new();
    for arc_mem in memories {
        if let Ok(mem) = std::sync::Arc::try_unwrap(arc_mem) {
            returned.push(mem);
        }
    }
    let dropped = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        spare.extend(returned);
        spare.sort_by_key(|m| std::cmp::Reverse(m.size));
        let mut out = Vec::new();
        while spare.iter().map(|m| m.size).sum::<u64>() > spare_limit {
            out.push(spare.remove(0));
        }
        out
    };
    drop(dropped);
}

/// Trims spare `VICTORY_SEND_OWN` buffers and cached immutable upload slices
/// during periodic sweep or emergency reclaim.
pub(super) fn trim(cap: Option<u64>) {
    let limit = cap.unwrap_or_else(kept);
    let cache_limit = match cap {
        Some(c) => c.min(cache_kept()),
        None => cache_kept(),
    };
    let (evicted, cache_bytes) = {
        let mut cache = REUSE_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        let state = cache.get_or_insert_with(CacheState::default);
        let mut evicted = Vec::new();
        let bytes = state.trim_to(cache_limit, &mut evicted);
        (evicted, bytes)
    };
    let spare_limit = limit.saturating_sub(cache_bytes);
    recycle_unreferenced(evicted, spare_limit);
}

fn memory(host: &Host, size: u64) -> Option<Memory> {
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let fit = spare
            .iter()
            .enumerate()
            .filter(|(_, m)| m.size >= size)
            .min_by_key(|(_, m)| m.size)
            .map(|(i, _)| i);
        if let Some(i) = fit {
            return Some(spare.swap_remove(i));
        }
    }
    let size = size.max(4 << 20).next_power_of_two();
    let (buffer, data) = host.upload_buffer(size)?;
    name(&buffer, || "victory: submission owned card send".into());
    Some(Memory {
        id: NEXT_MEMORY_ID.fetch_add(1, Ordering::Relaxed),
        buffer,
        data: data as usize,
        size,
    })
}

/// Returns submission upload buffers to the spare pool once their GPU fence has
/// completed (`Arc` slices still referenced by `REUSE_CACHE` stay immutable until
/// evicted and trimmed).
pub(super) fn give_back(memories: Vec<std::sync::Arc<Memory>>) {
    let cache_bytes = CACHE_BACKING_BYTES.load(Ordering::Relaxed);
    let spare_limit = kept().saturating_sub(cache_bytes);
    recycle_unreferenced(memories, spare_limit);
}

/// Since the last frame-rate line: bytes copied via runs, runs copied, words
/// stored via scatter, microseconds spent capturing into owned memory, partial
/// dwords stored via byte-masked scatter, and bytes reused via cached slices.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 6] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 6];

struct Copy {
    /// `(dst_off, mem_idx, mem_from, len)` indexing into `Own::memories`.
    runs: Vec<(usize, usize, u64, usize)>,
    pairs: (u64, u32),
    masked: (u64, u32),
}

/// Splits sorted, disjoint dirty `ranges` for a shadow of `shadow_size` bytes
/// into aligned full-word scatter ranges, unique-dword `(word_off, byte_mask)`
/// partial-word entries, and long `CopyBufferRegion` `(offset, len)` runs.
fn classify_ranges(
    ranges: &[(usize, usize)],
    shadow_size: u64,
    pairs_at: u64,
) -> (Vec<(usize, usize)>, usize, Vec<(u32, u8)>, Vec<(usize, usize)>) {
    let mut pair_ranges = Vec::new();
    let mut words = 0usize;
    let mut masked_entries: Vec<(u32, u8)> = Vec::new();
    let mut long_ranges = Vec::new();
    let push_masked = |entries: &mut Vec<(u32, u8)>, word_off: u32, byte_mask: u8| {
        if let Some(last) = entries.last_mut()
            && last.0 == word_off
        {
            last.1 |= byte_mask;
        } else {
            entries.push((word_off, byte_mask));
        }
    };
    for &(a, b) in ranges {
        let len = b.saturating_sub(a);
        if len == 0 {
            continue;
        }
        if short(a, len)
            && b.saturating_sub(4) <= u32::MAX as usize
            && pairs_at.saturating_add(((words + len / 4) as u64) * 8) <= u32::MAX as u64
        {
            words += len / 4;
            pair_ranges.push((a, b));
            continue;
        }
        let last_word = (b - 1) & !3;
        let can_mask = len <= SHORT
            && (b as u64) <= shadow_size
            && (last_word as u64).saturating_add(4) <= shadow_size
            && last_word <= u32::MAX as usize;
        if can_mask {
            let head_end = a.next_multiple_of(4).min(b);
            let tail_start = b & !3;
            let mid_words = if head_end < tail_start {
                (tail_start - head_end) / 4
            } else {
                0
            };
            let pairs_ok = pairs_at.saturating_add(((words + mid_words) as u64) * 8)
                <= u32::MAX as u64;
            if pairs_ok {
                if a < head_end {
                    let word_off = (a & !3) as u32;
                    let lo = a & 3;
                    let hi = head_end - (a & !3);
                    let mask = ((1u8 << hi) - 1) & !((1u8 << lo) - 1);
                    push_masked(&mut masked_entries, word_off, mask);
                }
                if mid_words > 0 {
                    words += mid_words;
                    pair_ranges.push((head_end, tail_start));
                }
                if tail_start < b && tail_start >= head_end {
                    let word_off = tail_start as u32;
                    let hi = b - tail_start;
                    let mask = (1u8 << hi) - 1;
                    push_masked(&mut masked_entries, word_off, mask);
                }
                continue;
            }
        }
        long_ranges.push((a, len));
    }
    (pair_ranges, words, masked_entries, long_ranges)
}

/// Captured bytes for one submission's dirty card-buffer ranges.
pub(super) struct Own {
    memories: Vec<std::sync::Arc<Memory>>,
    copies: Vec<Copy>,
}

const RUNS_AT_A_TIME: usize = 4096;

/// Captures dirty ranges from each copy's `Card::staging` into per-submission
/// owned upload memory via nested D3D12 `Map`/`Unmap` (read-only on staging;
/// preserves `Shadow`'s outer persistent mapping). Reuses immutable cached `Arc`
/// upload slices for unchanged `>= 4 KiB` non-busy ranges via `blake3`.
pub(super) fn take(
    host: &Host,
    dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)],
    sent_as: u64,
) -> Option<Own> {
    take_with_reuse(host, dirty, sent_as, own_reuse())
}

fn take_with_reuse(
    host: &Host,
    dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)],
    sent_as: u64,
    reuse: bool,
) -> Option<Own> {
    let began = std::time::Instant::now();
    pass(host)?;
    let cache_budget = if reuse { cache_kept_active() } else { 0 };

    let mut per_copy_pairs: Vec<Vec<(usize, usize)>> = Vec::with_capacity(dirty.len());
    let mut per_copy_words: Vec<usize> = Vec::with_capacity(dirty.len());
    let mut per_copy_masked: Vec<Vec<(u32, u8)>> = Vec::with_capacity(dirty.len());
    let mut per_copy_long: Vec<Vec<(usize, usize)>> = Vec::with_capacity(dirty.len());
    let mut staged_ptrs: Vec<Option<(&ID3D12Resource, usize)>> = Vec::with_capacity(dirty.len());
    let mut mapped: Vec<(&ID3D12Resource, usize)> = Vec::with_capacity(dirty.len());

    let unmap_all = |mapped: Vec<(&ID3D12Resource, usize)>| {
        const WRITTEN_NONE: D3D12_RANGE = D3D12_RANGE { Begin: 0, End: 0 };
        for (res, _) in mapped {
            // SAFETY: balances earlier nested Map with zero CPU write range.
            unsafe { res.Unmap(0, Some(&WRITTEN_NONE)) };
        }
    };

    for (shadow, ranges) in dirty {
        let Some((staging, _, shadow_size)) = shadow.card_sides() else {
            per_copy_pairs.push(Vec::new());
            per_copy_words.push(0);
            per_copy_masked.push(Vec::new());
            per_copy_long.push(Vec::new());
            staged_ptrs.push(None);
            continue;
        };
        let (pair_ranges, words, masked_entries, long_ranges) =
            classify_ranges(ranges, shadow_size, 0);
        if pair_ranges.is_empty() && masked_entries.is_empty() && long_ranges.is_empty() {
            per_copy_pairs.push(Vec::new());
            per_copy_words.push(0);
            per_copy_masked.push(Vec::new());
            per_copy_long.push(Vec::new());
            staged_ptrs.push(None);
            continue;
        }
        let mut ptr = std::ptr::null_mut();
        // SAFETY: `staging` is a live persistently mapped `shared_buffer` (`Card::staging`).
        if unsafe { staging.Map(0, None, Some(&mut ptr)) }.is_err() || ptr.is_null() {
            unmap_all(mapped);
            return None;
        }
        let from = ptr as usize;
        mapped.push((staging, from));
        staged_ptrs.push(Some((staging, from)));
        per_copy_pairs.push(pair_ranges);
        per_copy_words.push(words);
        per_copy_masked.push(masked_entries);
        per_copy_long.push(long_ranges);
    }

    if mapped.is_empty() {
        return None;
    }

    // Collect `>= 4 KiB` non-busy long runs eligible for content-hashed reuse caching.
    struct HashCandidate {
        copy_idx: usize,
        run_idx: usize,
        key: SliceKey,
        src: usize,
    }
    let mut candidates: Vec<HashCandidate> = Vec::new();
    let mut candidate_bytes: u64 = 0;
    if cache_budget > 0 {
        for (copy_idx, (((shadow, _), long_ranges), ptr_opt)) in dirty
            .iter()
            .zip(&per_copy_long)
            .zip(&staged_ptrs)
            .enumerate()
        {
            let Some((_, from)) = ptr_opt else {
                continue;
            };
            let shadow_id = shadow.id();
            for (run_idx, &(a, len)) in long_ranges.iter().enumerate() {
                if len >= CACHE_MIN_RUN && !shadow.card_range_busy(a, a + len, sent_as) {
                    candidates.push(HashCandidate {
                        copy_idx,
                        run_idx,
                        key: SliceKey {
                            shadow_id,
                            offset: a,
                            len,
                        },
                        src: from + a,
                    });
                    candidate_bytes = candidate_bytes.saturating_add(len as u64);
                }
            }
        }
    }

    let mut candidate_hashes: Vec<[u8; 32]> = vec![[0u8; 32]; candidates.len()];
    if !candidates.is_empty() {
        if candidate_bytes >= (256 << 10) && candidates.len() >= 2 {
            let jobs_work: Vec<(usize, usize, usize)> = candidates
                .iter()
                .enumerate()
                .map(|(i, c)| (i, c.src, c.key.len))
                .collect();
            let results: Mutex<Vec<(usize, [u8; 32])>> =
                Mutex::new(Vec::with_capacity(candidates.len()));
            let chunk = jobs_work.len().div_ceil(4).max(1);
            let mut iter = jobs_work.into_iter();
            let mut jobs: Vec<Box<dyn FnOnce() + Send>> = Vec::new();
            loop {
                let part: Vec<(usize, usize, usize)> = iter.by_ref().take(chunk).collect();
                if part.is_empty() {
                    break;
                }
                let res_ref = &results;
                // SAFETY: `wide_run` joins all jobs before returning inside `take()`, while `mapped` stays held.
                let res_ptr = res_ref as *const Mutex<Vec<(usize, [u8; 32])>> as usize;
                jobs.push(Box::new(move || {
                    let mut local = Vec::with_capacity(part.len());
                    for (idx, src, len) in part {
                        // SAFETY: `[src..src+len)` lies inside live `Card::staging` for this copy.
                        let slice = unsafe { std::slice::from_raw_parts(src as *const u8, len) };
                        local.push((idx, *blake3::hash(slice).as_bytes()));
                    }
                    // SAFETY: `res_ptr` outlives `wide_run`.
                    let m = unsafe { &*(res_ptr as *const Mutex<Vec<(usize, [u8; 32])>>) };
                    m.lock().unwrap_or_else(|e| e.into_inner()).extend(local);
                }));
            }
            crate::shadow::wide_run(jobs);
            for (idx, hash) in results.into_inner().unwrap_or_else(|e| e.into_inner()) {
                candidate_hashes[idx] = hash;
            }
        } else {
            for (i, c) in candidates.iter().enumerate() {
                // SAFETY: `[c.src..c.src+c.key.len)` lies inside live `Card::staging`.
                let slice = unsafe { std::slice::from_raw_parts(c.src as *const u8, c.key.len) };
                candidate_hashes[i] = *blake3::hash(slice).as_bytes();
            }
        }
    }

    let mut per_copy_reused: Vec<Vec<(usize, std::sync::Arc<Memory>, u64, usize)>> =
        vec![Vec::new(); dirty.len()];
    let mut per_copy_miss_hash: Vec<Vec<Option<[u8; 32]>>> = per_copy_long
        .iter()
        .map(|runs| vec![None; runs.len()])
        .collect();
    let mut per_copy_is_hit: Vec<Vec<bool>> = per_copy_long
        .iter()
        .map(|runs| vec![false; runs.len()])
        .collect();
    let mut reused_bytes = 0u64;
    let mut evicted_on_lookup = Vec::new();
    if !candidates.is_empty() {
        let mut cache = REUSE_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        let state = cache.get_or_insert_with(CacheState::default);
        for (c, hash) in candidates.iter().zip(candidate_hashes.iter()) {
            if let Some((mem, mem_offset)) = state.lookup(c.key, hash, &mut evicted_on_lookup) {
                per_copy_is_hit[c.copy_idx][c.run_idx] = true;
                reused_bytes = reused_bytes.saturating_add(c.key.len as u64);
                per_copy_reused[c.copy_idx].push((c.key.offset, mem, mem_offset, c.key.len));
            } else {
                per_copy_miss_hash[c.copy_idx][c.run_idx] = Some(*hash);
            }
        }
    }

    // Plan exact `fresh` upload buffer layout (index 0) for pairs, masked, and missed runs.
    let mut at = 0u64;
    let mut copies = Vec::with_capacity(dirty.len());
    let mut fresh_long_specs: Vec<Vec<(usize, u64, usize, Option<[u8; 32]>)>> =
        Vec::with_capacity(dirty.len());
    for copy_idx in 0..dirty.len() {
        let words = per_copy_words[copy_idx];
        let mut masked_entries = std::mem::take(&mut per_copy_masked[copy_idx]);
        let long_ranges = &per_copy_long[copy_idx];
        let is_hit = &per_copy_is_hit[copy_idx];
        let miss_hashes = &per_copy_miss_hash[copy_idx];
        let mut overflow_long = Vec::new();

        let pairs_ok = words > 0
            && at.saturating_add((words as u64) * 8) <= u32::MAX as u64;
        let (pairs_at, kept_words) = if pairs_ok {
            let p_at = at;
            at += (words as u64 * 8).next_multiple_of(16);
            (p_at, words as u32)
        } else {
            if words > 0 {
                let demoted = std::mem::take(&mut per_copy_pairs[copy_idx]);
                for (a, b) in demoted {
                    overflow_long.push((a, b - a));
                }
            }
            (0, 0)
        };
        let masked_at = at;
        let masked_bytes = (masked_entries.len() as u64).saturating_mul(12);
        let masked_count = if !masked_entries.is_empty()
            && masked_at.saturating_add(masked_bytes) <= u32::MAX as u64
        {
            at += masked_bytes.next_multiple_of(16);
            masked_entries.len() as u32
        } else {
            for (word_off, byte_mask) in masked_entries.drain(..) {
                for lane in 0..4u32 {
                    if (byte_mask & (1u8 << lane)) != 0 {
                        overflow_long.push((word_off as usize + lane as usize, 1));
                    }
                }
            }
            0
        };
        per_copy_masked[copy_idx] = masked_entries;

        let mut fresh_specs = Vec::new();
        for (run_idx, &(a, len)) in long_ranges.iter().enumerate() {
            if is_hit[run_idx] {
                continue;
            }
            fresh_specs.push((a, at, len, miss_hashes[run_idx]));
            at += (len as u64).next_multiple_of(16);
        }
        // Any demoted overflow ranges (rare `> 4 GiB` scatter guard) appended beyond initial `long_ranges`:
        for &(a, len) in &overflow_long {
            fresh_specs.push((a, at, len, None));
            at += (len as u64).next_multiple_of(16);
        }
        fresh_long_specs.push(fresh_specs);
        copies.push(Copy {
            runs: Vec::new(),
            pairs: (pairs_at, kept_words),
            masked: (masked_at, masked_count),
        });
    }

    if at == 0 && reused_bytes == 0 {
        unmap_all(mapped);
        recycle_unreferenced(evicted_on_lookup, kept().saturating_sub(CACHE_BACKING_BYTES.load(Ordering::Relaxed)));
        return None;
    }

    let fresh = if at > 0 {
        let Some(mem) = memory(host, at) else {
            unmap_all(mapped);
            recycle_unreferenced(evicted_on_lookup, kept().saturating_sub(CACHE_BACKING_BYTES.load(Ordering::Relaxed)));
            return None;
        };
        Some(std::sync::Arc::new(mem))
    } else {
        None
    };

    let mut memories: Vec<std::sync::Arc<Memory>> = Vec::new();
    let mut mem_indices: crate::turbo::FastMap<u64, usize> = crate::turbo::FastMap::default();
    if let Some(ref f) = fresh {
        mem_indices.insert(f.id, 0);
        memories.push(std::sync::Arc::clone(f));
    }

    let mut moves: Vec<(usize, usize, usize)> = Vec::new();
    let mut pair_jobs: Vec<(usize, Vec<(usize, usize)>, usize)> = Vec::new();
    let mut masked_jobs: Vec<(usize, Vec<(u32, u8)>, usize)> = Vec::new();
    let mut cache_inserts: Vec<(SliceKey, [u8; 32], u64)> = Vec::new();

    for (copy_idx, (shadow, _)) in dirty.iter().enumerate() {
        let reused_list = std::mem::take(&mut per_copy_reused[copy_idx]);
        let fresh_specs = &fresh_long_specs[copy_idx];
        let copy = &mut copies[copy_idx];
        copy.runs.reserve(reused_list.len() + fresh_specs.len());
        for (dst_off, mem, mem_from, len) in reused_list {
            let mem_idx = match mem_indices.entry(mem.id) {
                std::collections::hash_map::Entry::Occupied(o) => *o.get(),
                std::collections::hash_map::Entry::Vacant(v) => {
                    let idx = memories.len();
                    memories.push(mem);
                    *v.insert(idx)
                }
            };
            copy.runs.push((dst_off, mem_idx, mem_from, len));
        }

        let Some((_, from)) = staged_ptrs[copy_idx] else {
            continue;
        };
        if let Some(ref f) = fresh {
            let shadow_id = shadow.id();
            for &(a, to, n, hash_opt) in fresh_specs {
                copy.runs.push((a, 0, to, n));
                moves.push((from + a, f.data + to as usize, n));
                if let Some(hash) = hash_opt {
                    cache_inserts.push((
                        SliceKey {
                            shadow_id,
                            offset: a,
                            len: n,
                        },
                        hash,
                        to,
                    ));
                }
            }
            if !per_copy_pairs[copy_idx].is_empty() {
                let mut to = f.data + copy.pairs.0 as usize;
                for chunk in per_copy_pairs[copy_idx].chunks(RUNS_AT_A_TIME) {
                    let chunk_words: usize = chunk.iter().map(|&(a, b)| (b - a) / 4).sum();
                    pair_jobs.push((from, chunk.to_vec(), to));
                    to += chunk_words * 8;
                }
            }
            if !per_copy_masked[copy_idx].is_empty() {
                let mut to = f.data + copy.masked.0 as usize;
                for chunk in per_copy_masked[copy_idx].chunks(RUNS_AT_A_TIME) {
                    masked_jobs.push((from, chunk.to_vec(), to));
                    to += chunk.len() * 12;
                }
            }
        }
    }

    let run_bytes: u64 = moves.iter().map(|m| m.2 as u64).sum();
    let run_count = moves.len() as u64;
    let word_count: u64 = copies.iter().map(|c| u64::from(c.pairs.1)).sum();
    let masked_count: u64 = copies.iter().map(|c| u64::from(c.masked.1)).sum();

    // Execute pair packing, masked packing, and run copies while nested mappings are held.
    let pack = |from: usize, ranges: &[(usize, usize)], to: usize| {
        let mut dst = to as *mut [u32; 2];
        for &(a, b) in ranges {
            for offset in (a..b).step_by(4) {
                // SAFETY: `from + offset` is inside `Card::staging`; `dst` is inside `fresh`.
                unsafe {
                    let word = ((from + offset) as *const u32).read_unaligned();
                    dst.write([offset as u32, word]);
                    dst = dst.add(1);
                }
            }
        }
    };
    let pack_masked = |from: usize, entries: &[(u32, u8)], to: usize| {
        let mut dst = to as *mut [u32; 3];
        for &(word_off, byte_mask) in entries {
            let mut keep_mask = 0xFFFF_FFFFu32;
            let mut set_bits = 0u32;
            for lane in 0..4u32 {
                if (byte_mask & (1u8 << lane)) != 0 {
                    let shift = lane * 8;
                    keep_mask &= !(0xFFu32 << shift);
                    // SAFETY: `from + word_off + lane` is inside `Card::staging` (validated in `classify_ranges`).
                    let byte = unsafe {
                        ((from + word_off as usize + lane as usize) as *const u8).read()
                    };
                    set_bits |= u32::from(byte) << shift;
                }
            }
            // SAFETY: `dst` is inside `fresh`.
            unsafe {
                dst.write([word_off, keep_mask, set_bits]);
                dst = dst.add(1);
            }
        }
    };
    if pair_jobs.len() >= 4 {
        let jobs: Vec<Box<dyn FnOnce() + Send>> = pair_jobs
            .into_iter()
            .map(|(from, ranges, to)| {
                Box::new(move || pack(from, &ranges, to)) as Box<dyn FnOnce() + Send>
            })
            .collect();
        crate::shadow::wide_run(jobs);
    } else {
        for (from, ranges, to) in pair_jobs {
            pack(from, &ranges, to);
        }
    }
    if masked_jobs.len() >= 4 {
        let jobs: Vec<Box<dyn FnOnce() + Send>> = masked_jobs
            .into_iter()
            .map(|(from, entries, to)| {
                Box::new(move || pack_masked(from, &entries, to)) as Box<dyn FnOnce() + Send>
            })
            .collect();
        crate::shadow::wide_run(jobs);
    } else {
        for (from, entries, to) in masked_jobs {
            pack_masked(from, &entries, to);
        }
    }

    if run_bytes >= (256 << 10) && moves.len() >= 4 {
        let chunk = moves.len().div_ceil(4).max(2);
        let mut iter = moves.into_iter();
        let mut jobs: Vec<Box<dyn FnOnce() + Send>> = Vec::new();
        loop {
            let part: Vec<(usize, usize, usize)> = iter.by_ref().take(chunk).collect();
            if part.is_empty() {
                break;
            }
            jobs.push(Box::new(move || {
                for (src, dst, n) in part {
                    // SAFETY: disjoint ranges within live `Card::staging` and `fresh`.
                    unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, n) };
                }
            }));
        }
        crate::shadow::wide_run(jobs);
    } else {
        for (src, dst, n) in moves {
            // SAFETY: disjoint ranges within live `Card::staging` and `fresh`.
            unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, n) };
        }
    }

    unmap_all(mapped);

    if let Some(ref f) = fresh
        && !cache_inserts.is_empty()
    {
        let mut cache = REUSE_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        let state = cache.get_or_insert_with(CacheState::default);
        state.insert_batch(f, cache_inserts, cache_budget, &mut evicted_on_lookup);
    }
    if !evicted_on_lookup.is_empty() {
        let spare_limit = kept().saturating_sub(CACHE_BACKING_BYTES.load(Ordering::Relaxed));
        recycle_unreferenced(evicted_on_lookup, spare_limit);
    }

    STATS[0].fetch_add(run_bytes, Ordering::Relaxed);
    STATS[1].fetch_add(run_count, Ordering::Relaxed);
    STATS[2].fetch_add(word_count, Ordering::Relaxed);
    STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    STATS[4].fetch_add(masked_count, Ordering::Relaxed);
    STATS[5].fetch_add(reused_bytes, Ordering::Relaxed);
    Some(Own { memories, copies })
}

impl Own {
    /// Records the owned copies and scatter dispatches into open `list`.
    ///
    /// Every touched `shadow.buffer` starts in `COMMON`:
    /// - Hashed shadows (`before.is_some()`) are transitioned to
    ///   `NON_PIXEL_SHADER_RESOURCE` ready for the hash compute pass.
    /// - Unhashed shadows (`before.is_none()`) are transitioned back to
    ///   `COMMON` (since `COPY_DEST` and `UNORDERED_ACCESS` never implicitly
    ///   decay) so both coalesced and standalone `card.sync` lists stay
    ///   100% D3D12-valid.
    ///
    /// # Safety
    /// `list` must be open for recording; caller binds compute state anew after this.
    pub(super) unsafe fn record(
        &self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)],
    ) {
        let common = D3D12_RESOURCE_STATE_COMMON;
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let dest = D3D12_RESOURCE_STATE_COPY_DEST;
        let (mut first, mut last) = (Vec::new(), Vec::new());
        for ((shadow, _), copy) in dirty.iter().zip(&self.copies) {
            for &(a, mem_idx, from, n) in &copy.runs {
                // SAFETY: caller's open list; live buffers; bounds validated in `take`.
                unsafe {
                    list.CopyBufferRegion(
                        &shadow.buffer,
                        a as u64,
                        &self.memories[mem_idx].buffer,
                        from,
                        n as u64,
                    );
                }
            }
            let mut state = (!copy.runs.is_empty()).then_some(dest);
            if copy.pairs.1 > 0 || copy.masked.1 > 0 {
                if let Some(was) = state {
                    first.push(transition(&shadow.buffer, was, write));
                }
                state = Some(write);
            }
            let hashed = shadow
                .card_sides()
                .is_some_and(|(_, before, _)| before.is_some());
            if let Some(was) = state {
                last.push(transition(&shadow.buffer, was, if hashed { read } else { common }));
            }
        }
        // SAFETY: open list; live resources.
        unsafe {
            if !first.is_empty() {
                list.ResourceBarrier(&first);
            }
            let any_pairs = self.copies.iter().any(|c| c.pairs.1 > 0);
            let any_masked = self.copies.iter().any(|c| c.masked.1 > 0);
            if let Some(pass) = pass(host)
                && (any_pairs || any_masked)
                && let Some(fresh) = self.memories.first()
            {
                list.SetComputeRootSignature(&pass.root);
                list.SetComputeRootShaderResourceView(1, fresh.buffer.GetGPUVirtualAddress());
                const MOST: u32 = 64 * D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
                if any_pairs {
                    list.SetPipelineState(&pass.pso);
                    for ((shadow, _), copy) in
                        dirty.iter().zip(&self.copies).filter(|(_, c)| c.pairs.1 > 0)
                    {
                        list.SetComputeRootUnorderedAccessView(
                            2,
                            shadow.buffer.GetGPUVirtualAddress(),
                        );
                        let (at, words) = copy.pairs;
                        let mut done = 0;
                        while done < words {
                            let n = (words - done).min(MOST);
                            let constants = [at as u32 + done * 8, n];
                            list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                            list.Dispatch(n.div_ceil(64), 1, 1);
                            done += n;
                        }
                    }
                }
                if any_masked {
                    list.SetPipelineState(&pass.masked_pso);
                    for ((shadow, _), copy) in
                        dirty.iter().zip(&self.copies).filter(|(_, c)| c.masked.1 > 0)
                    {
                        list.SetComputeRootUnorderedAccessView(
                            2,
                            shadow.buffer.GetGPUVirtualAddress(),
                        );
                        let (at, entries) = copy.masked;
                        let mut done = 0;
                        while done < entries {
                            let n = (entries - done).min(MOST);
                            let constants = [at as u32 + done * 12, n];
                            list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                            list.Dispatch(n.div_ceil(64), 1, 1);
                            done += n;
                        }
                    }
                }
            }
            if !last.is_empty() {
                list.ResourceBarrier(&last);
            }
        }
    }

    /// Consumes `Own` and returns the upload buffers to keep until the submission lands.
    pub(super) fn memory(self) -> Vec<std::sync::Arc<Memory>> {
        self.memories
    }
}

/// Per-frame telemetry line for `VICTORY_SEND_OWN`.
pub(super) fn log(frames: f64) {
    if !own() {
        return;
    }
    let frames = frames.max(1.0);
    let t: Vec<f64> = STATS
        .iter()
        .map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames)
        .collect();
    if t[0] == 0.0 && t[2] == 0.0 && t[4] == 0.0 && t[5] == 0.0 {
        return;
    }
    tracing::info!(
        "owned card sends per frame (VICTORY_SEND_OWN=1, reuse={}): {:.2} MiB in {:.1} runs + {:.0} scattered words + {:.0} masked dwords (reused={:.2} MiB, {:.2} ms taking)",
        u8::from(own_reuse()),
        t[0] / (1024.0 * 1024.0),
        t[1],
        t[2],
        t[4],
        t[5] / (1024.0 * 1024.0),
        t[3] / 1000.0,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn short_run_classification_and_spare_budget() {
        assert!(!short(0, 0));
        assert!(short(0, 4));
        assert!(short(16, 256));
        assert!(!short(16, 260));
        assert!(!short(2, 4));
        assert!(!short(0, 6));

        assert_eq!(kept_for(true, false, false, false, false), 0);
        assert_eq!(kept_for(false, true, false, false, false), 0);
        assert_eq!(kept_for(false, false, true, false, false), 16 << 20);
        assert_eq!(kept_for(false, false, false, true, false), 16 << 20);
        assert_eq!(kept_for(false, false, false, false, true), 64 << 20);
        assert_eq!(kept_for(false, false, false, false, false), 128 << 20);

        assert_eq!(cache_kept_for(true, false, false, false, false), 0);
        assert_eq!(cache_kept_for(false, true, false, false, false), 0);
        assert_eq!(cache_kept_for(false, false, true, false, false), 16 << 20);
        assert_eq!(cache_kept_for(false, false, false, true, false), 16 << 20);
        assert_eq!(cache_kept_for(false, false, false, false, true), 32 << 20);
        assert_eq!(cache_kept_for(false, false, false, false, false), 48 << 20);
    }

    #[test]
    fn scatter_shader_and_owned_upload_copy_exact_bytes() {
        let Some(host) = host() else {
            return;
        };
        let Some(p) = pass(host) else {
            return;
        };
        // Persistently mapped staging (just like `Card::staging`), verify nested Map/Unmap!
        let (staging, staging_ptr) = host.shared_buffer(4096).unwrap();
        let (card, card_ptr) = host.shared_buffer(4096).unwrap();
        // SAFETY: 4096-byte mappings.
        let (staging_bytes, card_bytes) = unsafe {
            (
                std::slice::from_raw_parts_mut(staging_ptr, 4096),
                std::slice::from_raw_parts_mut(card_ptr, 4096),
            )
        };
        card_bytes.fill(0xAA);
        for (i, b) in staging_bytes.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(13).wrapping_add(5);
        }
        // Nested Map on `staging` + Unmap with zero write range.
        let mut nested = std::ptr::null_mut();
        // SAFETY: live mapped shared buffer.
        unsafe { staging.Map(0, None, Some(&mut nested)) }.unwrap();
        assert_eq!(nested as usize, staging_ptr as usize);
        let mem = memory(host, 4096).unwrap();
        // Pack 2 short aligned words at offsets 16 and 20 + 1 long run at 512..1024.
        // SAFETY: inside `mem` (4 MiB) and `staging` (4 KiB).
        unsafe {
            std::ptr::copy_nonoverlapping(staging_ptr.add(512), mem.data as *mut u8, 512);
            let pairs = (mem.data + 512) as *mut [u32; 2];
            pairs.write([16, (staging_ptr.add(16) as *const u32).read_unaligned()]);
            pairs
                .add(1)
                .write([20, (staging_ptr.add(20) as *const u32).read_unaligned()]);
            const WRITTEN_NONE: D3D12_RANGE = D3D12_RANGE { Begin: 0, End: 0 };
            staging.Unmap(0, Some(&WRITTEN_NONE));
        }
        // Overwrite `staging` immediately (simulating a racing next submission under VICTORY_RELAY=2!).
        staging_bytes.fill(0x00);

        let list = host.new_list().unwrap();
        // SAFETY: open list; live buffers.
        unsafe {
            list.list.CopyBufferRegion(&card, 512, &mem.buffer, 0, 512);
            list.list.ResourceBarrier(&[transition(
                &card,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
            list.list.SetComputeRootSignature(&p.root);
            list.list.SetPipelineState(&p.pso);
            list.list
                .SetComputeRootShaderResourceView(1, mem.buffer.GetGPUVirtualAddress());
            list.list
                .SetComputeRootUnorderedAccessView(2, card.GetGPUVirtualAddress());
            let constants = [512u32, 2u32];
            list.list
                .SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
            list.list.Dispatch(1, 1, 1);
            list.list.ResourceBarrier(&[transition(
                &card,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
        list.close();
        host.execute(&[&list]);
        assert_eq!(host.log_messages(), None);
        // Verify `card` received the ORIGINAL bytes from `mem`, NOT the overwritten zeros!
        for off in (16..24).chain(512..1024) {
            let expected = (off as u8).wrapping_mul(13).wrapping_add(5);
            assert_eq!(card_bytes[off], expected, "mismatch at offset {off}");
        }
        assert_eq!(card_bytes[0], 0xAA);
        assert_eq!(card_bytes[24], 0xAA);
        give_back(vec![std::sync::Arc::new(mem)]);
    }

    #[test]
    fn masked_scatter_preserves_adjacent_gpu_bytes_and_coalesces_same_dword() {
        let ranges = vec![(1, 2), (3, 4), (6, 13), (32, 35), (64, 64 + 300)];
        let (pairs, words, masked, long) = classify_ranges(&ranges, 4096, 0);
        assert_eq!(pairs, vec![(8, 12)]);
        assert_eq!(words, 1);
        assert_eq!(
            masked,
            vec![(0, 0b1010), (4, 0b1100), (12, 0b0001), (32, 0b0111)]
        );
        assert_eq!(long, vec![(64, 300)]);

        let Some(host) = host() else {
            return;
        };
        let Some(p) = pass(host) else {
            return;
        };
        let (card, card_ptr) = host.shared_buffer(4096).unwrap();
        // SAFETY: 4096-byte mapping.
        let card_bytes = unsafe { std::slice::from_raw_parts_mut(card_ptr, 4096) };
        card_bytes.fill(0xAA);
        let mem = memory(host, 4096).unwrap();
        // Pack masked entries `(0, 0b1010)` -> bytes 1=0x11, 3=0x33; `(4, 0b1100)` -> bytes 6=0x66, 7=0x77.
        // SAFETY: inside `mem` (4 MiB).
        unsafe {
            let dst = mem.data as *mut [u32; 3];
            dst.write([0, 0x00FF_00FF, 0x3300_1100]);
            dst.add(1).write([4, 0x0000_FFFF, 0x7766_0000]);
        }
        let list = host.new_list().unwrap();
        // SAFETY: open list; live buffers.
        unsafe {
            list.list.SetComputeRootSignature(&p.root);
            list.list.SetPipelineState(&p.masked_pso);
            list.list
                .SetComputeRootShaderResourceView(1, mem.buffer.GetGPUVirtualAddress());
            list.list
                .SetComputeRootUnorderedAccessView(2, card.GetGPUVirtualAddress());
            let constants = [0u32, 2u32];
            list.list
                .SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
            list.list.Dispatch(1, 1, 1);
            list.list.ResourceBarrier(&[transition(
                &card,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
        list.close();
        host.execute(&[&list]);
        assert_eq!(host.log_messages(), None);
        assert_eq!(&card_bytes[0..8], &[0xAA, 0x11, 0xAA, 0x33, 0xAA, 0xAA, 0x66, 0x77]);
        assert_eq!(card_bytes[8], 0xAA);
        give_back(vec![std::sync::Arc::new(mem)]);
    }

    #[test]
    fn large_unchanged_range_reuses_immutable_cached_slice_and_misses_when_changed_or_busy() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(host) = host() else {
            return;
        };
        if pass(host).is_none() {
            return;
        }
        // Reset global counters/cache deterministically for this test.
        trim(Some(0));
        let (staging, staging_ptr) = host.shared_buffer(16384).unwrap();
        let (card, card_ptr) = host.shared_buffer(16384).unwrap();
        let start = 0x5_0000_0000usize;
        let gpu = unsafe { card.GetGPUVirtualAddress() };
        let shadow = std::sync::Arc::new(crate::shadow::Shadow::new_with_card_for_send_test(
            card.clone(),
            staging.clone(),
            gpu,
            start as u64,
            16384,
        ));
        // SAFETY: 16 KiB mappings from `shared_buffer`.
        let (staging_bytes, card_bytes) = unsafe {
            (
                std::slice::from_raw_parts_mut(staging_ptr, 16384),
                std::slice::from_raw_parts_mut(card_ptr, 16384),
            )
        };
        card_bytes.fill(0x55);
        for (i, b) in staging_bytes[1024..1024 + 8192].iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(37).wrapping_add(11);
        }

        // First take: cold miss -> copies 8192 B and populates REUSE_CACHE.
        STATS[0].store(0, Ordering::Relaxed);
        STATS[5].store(0, Ordering::Relaxed);
        let dirty = vec![(std::sync::Arc::clone(&shadow), vec![(1024, 1024 + 8192)])];
        let own1 = take_with_reuse(host, &dirty, 0, true).expect("first take succeeds");
        assert_eq!(STATS[0].load(Ordering::Relaxed), 8192);
        assert_eq!(STATS[5].load(Ordering::Relaxed), 0);

        // Overwrite `staging` immediately before recording/executing submission #1 (RELAY=2 race simulation):
        let expected_v1: Vec<u8> = (0..8192u32)
            .map(|i| (i as u8).wrapping_mul(37).wrapping_add(11))
            .collect();
        staging_bytes[1024..1024 + 8192].fill(0xEE);

        let list1 = host.new_list().unwrap();
        // SAFETY: `list1` is open and `shadow`/`own1` live across execution.
        unsafe { own1.record(host, &list1.list, &dirty) };
        list1.close();
        host.execute(&[&list1]);
        assert_eq!(&card_bytes[1024..1024 + 8192], &expected_v1[..]);
        give_back(own1.memory());

        // Restore original bytes -> second take hits cache with 0 memcpy!
        staging_bytes[1024..1024 + 8192].copy_from_slice(&expected_v1);
        card_bytes.fill(0x11);
        STATS[0].store(0, Ordering::Relaxed);
        STATS[5].store(0, Ordering::Relaxed);
        let own2 = take_with_reuse(host, &dirty, 0, true).expect("second take hits cache");
        assert_eq!(STATS[0].load(Ordering::Relaxed), 0);
        assert_eq!(STATS[5].load(Ordering::Relaxed), 8192);
        // Clobber staging again after `take()`: immutable cached Arc<Memory> is unaffected!
        staging_bytes[1024..1024 + 8192].fill(0x22);
        let list2 = host.new_list().unwrap();
        // SAFETY: open list.
        unsafe { own2.record(host, &list2.list, &dirty) };
        list2.close();
        host.execute(&[&list2]);
        assert_eq!(&card_bytes[1024..1024 + 8192], &expected_v1[..]);
        give_back(own2.memory());

        // Modify content -> hash mismatch forces fresh copy & writes updated bytes.
        staging_bytes[1024..1024 + 8192].copy_from_slice(&expected_v1);
        staging_bytes[2048] ^= 0xFF;
        STATS[0].store(0, Ordering::Relaxed);
        STATS[5].store(0, Ordering::Relaxed);
        let own3 = take_with_reuse(host, &dirty, 0, true).expect("modified content misses cache");
        assert_eq!(STATS[0].load(Ordering::Relaxed), 8192);
        assert_eq!(STATS[5].load(Ordering::Relaxed), 0);
        give_back(own3.memory());

        // Busy range (`pending` / `card_owned`) skips reuse cleanly.
        shadow.card_owns(start + 1024, 64);
        assert!(shadow.card_range_busy(1024, 1024 + 8192, 0));
        STATS[0].store(0, Ordering::Relaxed);
        STATS[5].store(0, Ordering::Relaxed);
        let own4 =
            take_with_reuse(host, &dirty, 0, true).expect("busy range falls back to fresh copy");
        assert_eq!(STATS[0].load(Ordering::Relaxed), 8192);
        assert_eq!(STATS[5].load(Ordering::Relaxed), 0);
        give_back(own4.memory());
        trim(Some(0));
    }

    #[test]
    fn reuse_is_off_by_default_and_skips_hashing() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use std::ffi::OsStr;
        assert!(!parse_own_reuse(None));
        assert!(!parse_own_reuse(Some(OsStr::new("0"))));
        assert!(!parse_own_reuse(Some(OsStr::new(""))));
        assert!(parse_own_reuse(Some(OsStr::new("1"))));

        let Some(host) = host() else {
            return;
        };
        if pass(host).is_none() {
            return;
        }
        trim(Some(0));
        assert_eq!(CACHE_BACKING_BYTES.load(Ordering::Relaxed), 0);
        let (staging, staging_ptr) = host.shared_buffer(16384).unwrap();
        let (card, card_ptr) = host.shared_buffer(16384).unwrap();
        let gpu = unsafe { card.GetGPUVirtualAddress() };
        let shadow = std::sync::Arc::new(crate::shadow::Shadow::new_with_card_for_send_test(
            card.clone(),
            staging.clone(),
            gpu,
            0x6_0000_0000,
            16384,
        ));
        let (staging_bytes, card_bytes) = unsafe {
            (
                std::slice::from_raw_parts_mut(staging_ptr, 16384),
                std::slice::from_raw_parts_mut(card_ptr, 16384),
            )
        };
        staging_bytes[1024..1024 + 8192].fill(0x5A);
        let dirty = vec![(std::sync::Arc::clone(&shadow), vec![(1024, 1024 + 8192)])];
        for _ in 0..2 {
            card_bytes.fill(0x00);
            STATS[0].store(0, Ordering::Relaxed);
            STATS[5].store(0, Ordering::Relaxed);
            let own = take_with_reuse(host, &dirty, 0, false).expect("copy succeeds without reuse");
            assert_eq!(STATS[0].load(Ordering::Relaxed), 8192);
            assert_eq!(STATS[5].load(Ordering::Relaxed), 0);
            assert_eq!(CACHE_BACKING_BYTES.load(Ordering::Relaxed), 0);
            let list = host.new_list().unwrap();
            unsafe { own.record(host, &list.list, &dirty) };
            list.close();
            host.execute(&[&list]);
            assert!(card_bytes[1024..1024 + 8192].iter().all(|&b| b == 0x5A));
            give_back(own.memory());
        }
        trim(Some(0));
    }
}
