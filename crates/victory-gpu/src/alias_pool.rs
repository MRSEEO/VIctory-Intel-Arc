//! GPU-owned alias pool tracking (`VICTORY_ALIAS_POOL_OWNED=1`, off by default).
//!
//! Adapted from `cnf` (`larp-gpu::regions`): GTA VI reserves its pass-lifetime
//! alias pool via `XMemVirtualAlloc(0, size, MEM_RESERVE | PAGES_64K, 0x23, 0x2404)`.
//! No CPU code reads or writes buffer bytes in this pool; keeping buffer host
//! copies purely GPU-resident (`DEFAULT` UAV buffers, `Shadow::owned`) avoids
//! redundant page-guard refreshes, CPU snapshots, card compares, and copy-backs.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{OnceLock, RwLock};

/// Exact `(kind, flags, protect)` signature of `xmem_aliaspool_reserve_va`:
/// `MEM_RESERVE (0x2000) | PAGES_64K (0x2040_0000)`, flags `0x23`, protect `0x2404`.
pub(crate) const POOL_SIGNATURE: (u32, u64, u32) = (0x2040_2000, 0x23, 0x2404);

fn parse_enabled(raw: Option<&str>) -> bool {
    matches!(raw.map(str::trim), Some("1" | "on" | "true"))
}

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_enabled(
            std::env::var("VICTORY_ALIAS_POOL_OWNED")
                .ok()
                .as_deref(),
        )
    })
}

/// Active alias pool VA ranges `[base, end)`. Non-overlapping.
static POOL_RANGES: RwLock<BTreeMap<usize, usize>> = RwLock::new(BTreeMap::new());
static ANY_POOL: AtomicBool = AtomicBool::new(false);
static POOL_PLACEMENTS: AtomicU64 = AtomicU64::new(0);

/// Non-blocking query callback from `victory-hle` returning `(va, [section_id, page_index])`
/// for each mapped 64 KiB physical page in `[from, to)`, in address order.
pub type MappedPages = fn(from: usize, to: usize, out: &mut Vec<(usize, [usize; 2])>) -> bool;

static MAPPED_PAGES: OnceLock<MappedPages> = OnceLock::new();

pub fn mapped_pages_from(pages: MappedPages) {
    let _ = MAPPED_PAGES.set(pages);
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn pool_pages(from: usize, to: usize) -> Option<Vec<(usize, [usize; 2])>> {
    let mut pages = Vec::new();
    MAPPED_PAGES.get()?(from, to, &mut pages).then_some(pages)
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn pool_ranges() -> Vec<(usize, usize)> {
    if !ANY_POOL.load(Relaxed) {
        return Vec::new();
    }
    POOL_RANGES
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|(&s, &e)| (s, e))
        .collect()
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn pool_placements() -> u64 {
    POOL_PLACEMENTS.load(Relaxed)
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn pool_range_of(address: usize) -> Option<(usize, usize)> {
    if !ANY_POOL.load(Relaxed) {
        return None;
    }
    let map = POOL_RANGES.read().unwrap_or_else(|e| e.into_inner());
    map.range(..=address)
        .next_back()
        .filter(|&(_, &e)| address < e)
        .map(|(&s, &e)| (s, e))
}

// [0] live_owned_shadows, [1] live_owned_bytes,
// [2] refreshes_skipped, [3] refresh_bytes_skipped,
// [4] writes_skipped, [5] write_bytes_skipped,
// [6] on_card_copies, [7] owned_cbv_copies
static STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// Records an `XMemVirtualAlloc` reservation `(base, len, asked_kind, flags, asked_protect)`
/// for alias-pool ownership detection. Never mutates `wc::ranges()` (`VICTORY_WC_NO_BACK`).
pub fn title_memory_reservation(
    base: usize,
    len: usize,
    asked_kind: u32,
    flags: u64,
    asked_protect: u32,
    title_placed: bool,
) {
    if base == 0 || len == 0 {
        return;
    }
    let Some(end) = base.checked_add(len) else {
        return;
    };
    crate::heapfeed::note_reservation(base, len, flags, title_placed);
    let is_pool = (asked_kind, flags, asked_protect) == POOL_SIGNATURE;
    if (title_placed && !is_pool) || (!is_pool && !ANY_POOL.load(Relaxed)) {
        return;
    }
    let mut map = POOL_RANGES.write().unwrap_or_else(|e| e.into_inner());
    if is_pool {
        let already = map
            .range(..=base)
            .next_back()
            .is_some_and(|(_, &e)| end <= e);
        if !already {
            // The title frees the previous alias pool before reserving a new one.
            map.clear();
            map.insert(base, end);
            POOL_PLACEMENTS.fetch_add(1, Relaxed);
            tracing::info!(
                base = format_args!("{base:#x}"),
                size = format_args!("{len:#x}"),
                enabled = enabled(),
                "alias pool reservation tracked (VICTORY_ALIAS_POOL_OWNED)"
            );
        }
    } else {
        // Another reservation over an old pool address trims/removes the pool range.
        let cut: Vec<(usize, usize)> = map
            .range(..end)
            .rev()
            .take_while(|&(_, &e)| e > base)
            .map(|(&s, &e)| (s, e))
            .collect();
        for (s, e) in cut {
            map.remove(&s);
            if s < base {
                map.insert(s, base);
            }
            if end < e {
                map.insert(end, e);
            }
        }
    }
    ANY_POOL.store(!map.is_empty(), Relaxed);
}

/// Returns `true` when `VICTORY_ALIAS_POOL_OWNED=1` and all of `[at, at + len)`
/// lies inside the active alias pool reservation.
#[inline]
pub(crate) fn owned(at: usize, len: usize) -> bool {
    if !enabled() || !ANY_POOL.load(Relaxed) {
        return false;
    }
    in_pool_raw(at, len)
}

fn in_pool_raw(at: usize, len: usize) -> bool {
    let Some(end) = at.checked_add(len.max(1)) else {
        return false;
    };
    let map = POOL_RANGES.read().unwrap_or_else(|e| e.into_inner());
    map.range(..=at).next_back().is_some_and(|(_, &e)| end <= e)
}

pub(crate) fn note_shadow_created(bytes: u64) {
    STATS[0].fetch_add(1, Relaxed);
    STATS[1].fetch_add(bytes, Relaxed);
}

pub(crate) fn note_shadow_dropped(bytes: u64) {
    STATS[0].fetch_sub(1, Relaxed);
    STATS[1].fetch_sub(bytes, Relaxed);
}

pub(crate) fn note_refresh(bytes: u64) {
    STATS[2].fetch_add(1, Relaxed);
    STATS[3].fetch_add(bytes, Relaxed);
}

pub(crate) fn note_write(bytes: u64) {
    STATS[4].fetch_add(1, Relaxed);
    STATS[5].fetch_add(bytes, Relaxed);
}

pub(crate) fn note_on_card_copy() {
    STATS[6].fetch_add(1, Relaxed);
}

pub(crate) fn note_owned_cbv() {
    STATS[7].fetch_add(1, Relaxed);
}

pub(crate) fn log_telemetry(frames: f64) {
    if !enabled() {
        return;
    }
    let live_n = STATS[0].load(Relaxed);
    let live_b = STATS[1].load(Relaxed);
    let [ref_n, ref_b, wr_n, wr_b, copies, cbvs] =
        [2, 3, 4, 5, 6, 7].map(|i| STATS[i].swap(0, Relaxed));
    if live_n == 0 && ref_n == 0 && wr_n == 0 {
        return;
    }
    let f = frames.max(1.0);
    tracing::info!(
        "alias pool owned (VICTORY_ALIAS_POOL_OWNED=1): live={} ({:.1} MiB), \
         skipped {:.0}/f refreshes ({:.1} MB/f), {:.0}/f gpu_writes ({:.1} MB/f), \
         on_card_copies={:.1}/f, owned_cbv={:.1}/f",
        live_n,
        live_b as f64 / (1024.0 * 1024.0),
        ref_n as f64 / f,
        ref_b as f64 / 1e6 / f,
        wr_n as f64 / f,
        wr_b as f64 / 1e6 / f,
        copies as f64 / f,
        cbvs as f64 / f,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alias_pool_tracks_replaces_and_trims_overlapping_reservations() {
        assert!(!parse_enabled(None));
        assert!(!parse_enabled(Some("0")));
        assert!(parse_enabled(Some("1")));

        let base = 0x7000_0000usize;
        let len = 0x1000_0000usize;
        let p0 = pool_placements();
        title_memory_reservation(base, len, POOL_SIGNATURE.0, POOL_SIGNATURE.1, POOL_SIGNATURE.2, false);
        assert!(pool_placements() > p0);
        assert_eq!(pool_range_of(base + 0x1000), Some((base, base + len)));
        assert!(in_pool_raw(base, 4096));
        assert!(in_pool_raw(base + 0x10000, 0x20000));
        assert!(!in_pool_raw(base - 4096, 4096));
        assert!(!in_pool_raw(base + len - 4096, 8192));

        // Title-placed sub-reservation inside the pool must not trim it.
        title_memory_reservation(base + 0x400_0000, 0x200_0000, 0x3000, 0x283, 0x2404, true);
        assert!(in_pool_raw(base + 0x400_0000, 0x1000));

        // Non-pool host-chosen reservation trims middle slice cleanly.
        title_memory_reservation(base + 0x400_0000, 0x200_0000, 0x3000, 0x283, 0x2404, false);
        assert!(in_pool_raw(base, 0x1000));
        assert!(!in_pool_raw(base + 0x400_0000, 0x1000));
        assert!(in_pool_raw(base + 0x600_0000, 0x1000));

        // New pool reservation replaces old one cleanly.
        let base2 = 0x9000_0000usize;
        title_memory_reservation(base2, 0x400_0000, POOL_SIGNATURE.0, POOL_SIGNATURE.1, POOL_SIGNATURE.2, false);
        assert!(!in_pool_raw(base, 0x1000));
        assert!(in_pool_raw(base2, 0x1000));

        // Clean up global state for test isolation.
        title_memory_reservation(base2, 0x400_0000, 0x3000, 0x283, 0x2404, false);
        assert!(!in_pool_raw(base2, 0x1000));
    }
}
