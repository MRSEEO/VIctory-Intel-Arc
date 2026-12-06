//! Write-combined title memory tracking and opt-in copy-back suppression
//! (`VICTORY_WC_NO_BACK=1`, off by default; `VICTORY_WC_STATS=1`, off by default).
//!
//! XMem reports every console protection requested via [`title_memory_protection`].
//! When `VICTORY_WC_NO_BACK=1` is enabled, shader writes into write-combined
//! title memory ranges of at least `VICTORY_WC_NO_BACK_MIN_KB` KiB (64 KiB
//! default) on card-backed, write-watched copies stay in VRAM instead of being
//! read back into title memory (~30 MB/frame saved), while smaller CPU-read
//! ranges (culling, counters) still copy back normally.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock};

/// Kinds of title memory, by what the title asked for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(crate) enum Kind {
    Unknown = 0,
    Cached = 1,
    WriteCombined = 2,
    Uncached = 3,
}

const KINDS: usize = 4;
const NAMES: [&str; KINDS] = ["unknown", "cached", "write-combined", "uncached"];

/// Console protection bits for CPU cacheability and GPU access.
const UNCACHED: u32 = 0x200;
const WRITE_COMBINED: u32 = 0x400;
const GPU_EXECUTE_READ: u32 = 0x8000;

static HAS_EXECUTE_READ: AtomicBool = AtomicBool::new(false);
static TRACK_RANGES: AtomicBool = AtomicBool::new(false);

pub(crate) fn track_ranges() {
    TRACK_RANGES.store(true, Ordering::Relaxed);
}

fn execute_read_ranges() -> &'static RwLock<Vec<(usize, usize)>> {
    static RANGES: OnceLock<RwLock<Vec<(usize, usize)>>> = OnceLock::new();
    RANGES.get_or_init(|| RwLock::new(Vec::new()))
}

fn update_execute_read(from: usize, to: usize, add: bool) {
    if from >= to {
        return;
    }
    if !add && !HAS_EXECUTE_READ.load(Ordering::Acquire) {
        return;
    }
    let mut list = execute_read_ranges()
        .write()
        .unwrap_or_else(|e| e.into_inner());
    let mut next: Vec<(usize, usize)> = Vec::with_capacity(list.len() + 2);
    for &(lo, hi) in list.iter() {
        if hi <= from || lo >= to {
            next.push((lo, hi));
        } else {
            if lo < from {
                next.push((lo, from));
            }
            if hi > to {
                next.push((to, hi));
            }
        }
    }
    if add {
        tracing::info!(
            base = format_args!("{from:#x}"),
            size = format_args!("{:#x}", to - from),
            "title_memory_protection: registered GPU_EXECUTE_READ range"
        );
        next.push((from, to));
        next.sort_unstable_by_key(|&(lo, _)| lo);
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(next.len());
        for (lo, hi) in next {
            if let Some(last) = merged.last_mut()
                && lo <= last.1
            {
                last.1 = last.1.max(hi);
            } else {
                merged.push((lo, hi));
            }
        }
        *list = merged;
    } else {
        *list = next;
    }
    HAS_EXECUTE_READ.store(!list.is_empty(), Ordering::Release);
}

/// Returns `true` when `[at, at + len)` lies wholly inside a reservation
/// labelled `GPU_EXECUTE_READ` (`0x8000`, e.g. the title's transient CBV pool).
pub(crate) fn in_execute_read(at: usize, len: usize) -> bool {
    if len == 0 || !HAS_EXECUTE_READ.load(Ordering::Acquire) {
        return false;
    }
    let Some(end) = at.checked_add(len) else {
        return false;
    };
    let list = execute_read_ranges()
        .read()
        .unwrap_or_else(|e| e.into_inner());
    list.iter().any(|&(lo, hi)| lo <= at && end <= hi)
}

/// Whether title memory ranges are tracked (needed for stats or `no_back`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_WC_STATS").is_some_and(|v| v == "1") || no_back()
    })
}

/// `VICTORY_WC_NO_BACK=1` (off by default): keep shader writes to write-combined
/// title memory in VRAM instead of reading them back to CPU memory.
pub(crate) fn no_back() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WC_NO_BACK").is_some_and(|v| v == "1"))
}

fn no_back_min() -> usize {
    static MIN: OnceLock<usize> = OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("VICTORY_WC_NO_BACK_MIN_KB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(64)
            << 10
    })
}

/// Whether `VICTORY_WC_NO_BACK=1` also keeps shader writes on watched
/// host-memory (`!carded`) copies instead of snapshotting & reading them back
/// (`VICTORY_WC_NO_BACK_UNCARDED=0` restricts suppression to carded copies).
/// Default ON so `<1 MiB` or over-cap WC buffers incur zero CPU snapshot cost.
fn no_back_uncarded() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_WC_NO_BACK_UNCARDED").is_none_or(|v| v != "0")
    })
}

/// Counters for `VICTORY_WC_NO_BACK=1` diagnostics.
static SKIPPED: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

/// A refresh left out `bytes` the card keeps, the memory not being watched.
pub(crate) fn unwatched(bytes: u64) {
    SKIPPED[4].fetch_add(1, Ordering::Relaxed);
    SKIPPED[5].fetch_add(bytes, Ordering::Relaxed);
}

/// `bytes` were left to a copy in host memory.
pub(crate) fn uncarded(bytes: u64) {
    SKIPPED[6].fetch_add(bytes, Ordering::Relaxed);
}

fn collect_wc_runs(
    map: &BTreeMap<usize, (usize, Kind)>,
    address: usize,
    end: usize,
) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (&from, &(to, kind)) in map.range(..end).rev() {
        if to <= address {
            break;
        }
        if kind != Kind::WriteCombined || from >= to {
            continue;
        }
        let (from, to) = (from.max(address), to.min(end));
        if let Some(last) = runs.last_mut()
            && to == last.0
        {
            last.0 = from;
        } else {
            runs.push((from, to));
        }
    }
    runs
}

fn filter_skip_runs(
    mut runs: Vec<(usize, usize)>,
    min_bytes: usize,
    carded: bool,
    watched: bool,
    allow_uncarded: bool,
) -> Vec<(usize, usize)> {
    runs.retain(|&(from, to)| {
        let len = to - from;
        if len < min_bytes {
            SKIPPED[2].fetch_add(1, Ordering::Relaxed);
            SKIPPED[3].fetch_add(len as u64, Ordering::Relaxed);
            return false;
        }
        if !watched {
            SKIPPED[7].fetch_add(len as u64, Ordering::Relaxed);
            return false;
        }
        if !carded && !allow_uncarded {
            SKIPPED[8].fetch_add(len as u64, Ordering::Relaxed);
            return false;
        }
        SKIPPED[0].fetch_add(1, Ordering::Relaxed);
        SKIPPED[1].fetch_add(len as u64, Ordering::Relaxed);
        true
    });
    runs.reverse();
    runs
}

/// Contiguous write-combined runs whose shader writes stay on the card (or in
/// a watched shadow buffer without CPU snapshot / copy-back). Runs smaller than
/// `VICTORY_WC_NO_BACK_MIN_KB` (default 64 KiB) always copy back normally.
pub(crate) fn skip_back(
    address: usize,
    len: usize,
    carded: bool,
    watched: bool,
) -> Vec<(usize, usize)> {
    if !no_back() || len == 0 {
        return Vec::new();
    }
    let Some(end) = address.checked_add(len) else {
        return Vec::new();
    };
    let map = ranges().read().unwrap_or_else(|e| e.into_inner());
    let runs = collect_wc_runs(&map, address, end);
    drop(map);
    filter_skip_runs(runs, no_back_min(), carded, watched, no_back_uncarded())
}

/// A set of disjoint `[start, end)` ranges, joined where they touch.
#[derive(Default)]
pub(crate) struct Ranges(BTreeMap<usize, usize>);

impl Ranges {
    pub(crate) fn add(&mut self, from: usize, to: usize) {
        if from >= to {
            return;
        }
        let (mut from, mut to) = (from, to);
        if let Some((&s, &e)) = self.0.range(..=from).next_back()
            && e >= from
        {
            if e >= to {
                return;
            }
            from = s;
        }
        let inside: Vec<usize> = self.0.range(from..=to).map(|(&s, _)| s).collect();
        for s in inside {
            if let Some(e) = self.0.remove(&s) {
                to = to.max(e);
            }
        }
        self.0.insert(from, to);
    }

    pub(crate) fn overlapping(
        &self,
        from: usize,
        to: usize,
    ) -> impl Iterator<Item = (usize, usize)> + '_ {
        let first = self
            .0
            .range(..from)
            .next_back()
            .filter(|(_, e)| **e > from)
            .map(|(&s, &e)| (s, e));
        first
            .into_iter()
            .chain(self.0.range(from..to).map(|(&s, &e)| (s, e)))
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// Start of a range -> (end, kind); ranges never overlap.
fn ranges() -> &'static RwLock<BTreeMap<usize, (usize, Kind)>> {
    static RANGES: OnceLock<RwLock<BTreeMap<usize, (usize, Kind)>>> = OnceLock::new();
    RANGES.get_or_init(|| RwLock::new(BTreeMap::new()))
}

fn kind_of_protection(protect: u32) -> Kind {
    if protect & WRITE_COMBINED != 0 {
        Kind::WriteCombined
    } else if protect & UNCACHED != 0 {
        Kind::Uncached
    } else {
        Kind::Cached
    }
}

/// Records only the `GPU_EXECUTE_READ` (`0x8000`) protection bit for
/// split placeholder reservations (`MEM_REPLACE_PLACEHOLDER`) without altering
/// `wc::ranges()` / `VICTORY_WC_NO_BACK` classification.
pub fn title_execute_read(at: usize, len: usize, protect: u32) {
    if at == 0 || len == 0 {
        return;
    }
    let end = at.saturating_add(len);
    update_execute_read(at, end, protect & GPU_EXECUTE_READ != 0);
}

/// Records the console memory protection requested for `[at, at + len)`.
pub fn title_memory_protection(at: usize, len: usize, protect: u32) {
    if at == 0 || len == 0 {
        return;
    }
    let end = at.saturating_add(len);
    update_execute_read(at, end, protect & GPU_EXECUTE_READ != 0);
    if !on() && !TRACK_RANGES.load(Ordering::Relaxed) {
        return;
    }
    insert(
        &mut ranges().write().unwrap_or_else(|e| e.into_inner()),
        at,
        end,
        kind_of_protection(protect),
    );
}

fn insert(map: &mut BTreeMap<usize, (usize, Kind)>, from: usize, to: usize, kind: Kind) {
    if let Some((&start, &(end, k))) = map.range(..from).next_back()
        && end > from
    {
        map.insert(start, (from, k));
        if end > to {
            map.insert(to, (end, k));
        }
    }
    let inside: Vec<usize> = map.range(from..to).map(|(&s, _)| s).collect();
    for start in inside {
        if let Some((end, k)) = map.remove(&start)
            && end > to
        {
            map.insert(to, (end, k));
        }
    }
    map.insert(from, (to, kind));
}

pub(crate) fn kind(address: usize) -> Kind {
    let map = ranges().read().unwrap_or_else(|e| e.into_inner());
    match map.range(..=address).next_back() {
        Some((_, &(end, k))) if address < end => k,
        _ => Kind::Unknown,
    }
}

/// True when the entire `[at, at + len)` range lies in `Kind::WriteCombined` memory.
pub(crate) fn in_wc(at: usize, len: usize) -> bool {
    if len == 0 {
        return false;
    }
    let Some(end) = at.checked_add(len) else {
        return false;
    };
    let map = ranges().read().unwrap_or_else(|e| e.into_inner());
    let mut cur = at;
    if let Some((_, &(e, k))) = map.range(..=cur).next_back()
        && k == Kind::WriteCombined
        && e > cur
    {
        cur = e;
    }
    while cur < end {
        match map.get(&cur) {
            Some(&(e, Kind::WriteCombined)) if e > cur => cur = e,
            _ => return false,
        }
    }
    true
}

/// True when any byte of `[at, at + len)` intersects `Kind::WriteCombined` memory.
pub(crate) fn meets_wc(at: usize, len: usize) -> bool {
    if len == 0 {
        return false;
    }
    let Some(end) = at.checked_add(len) else {
        return false;
    };
    let map = ranges().read().unwrap_or_else(|e| e.into_inner());
    if let Some((_, &(e, k))) = map.range(..at).next_back()
        && e > at
        && k == Kind::WriteCombined
    {
        return true;
    }
    map.range(at..end).any(|(_, &(_, k))| k == Kind::WriteCombined)
}

static UP: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
static BACK: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];

/// `bytes` of title memory at `address` were copied up.
pub(crate) fn up(address: usize, bytes: u64) {
    if on() && bytes != 0 {
        UP[kind(address) as usize].fetch_add(bytes, Ordering::Relaxed);
    }
}

/// `bytes` were put back into title memory at `address`.
pub(crate) fn back(address: usize, bytes: u64) {
    if on() && bytes != 0 {
        BACK[kind(address) as usize].fetch_add(bytes, Ordering::Relaxed);
    }
}

pub(crate) type Sample = Option<([f64; KINDS], [f64; KINDS], [f64; 9])>;

pub(crate) fn take(frames: f64) -> Sample {
    if !on() {
        return None;
    }
    let take_arr = |a: &[AtomicU64; KINDS]| -> [f64; KINDS] {
        std::array::from_fn(|i| a[i].swap(0, Ordering::Relaxed) as f64 / 1e6 / frames.max(1.0))
    };
    let per_frame = |v: u64| v as f64 / frames.max(1.0);
    let skipped = std::array::from_fn(|i| per_frame(SKIPPED[i].swap(0, Ordering::Relaxed)));
    Some((take_arr(&UP), take_arr(&BACK), skipped))
}

pub(crate) fn log(sample: Sample) {
    let Some((up, back, skipped)) = sample else {
        return;
    };
    let mut noted = [0u64; KINDS];
    for (start, (end, k)) in ranges().read().unwrap_or_else(|e| e.into_inner()).iter() {
        noted[*k as usize] += (end - start) as u64;
    }
    let part = |v: &[f64; KINDS]| {
        (0..KINDS)
            .map(|i| format!("{} {:.1}", NAMES[i], v[i]))
            .collect::<Vec<_>>()
            .join(", ")
    };
    tracing::info!(
        "title memory by what the title asked for (VICTORY_WC_STATS), MB per frame: copied up {}; copied back {}; \
         noted so far: {}",
        part(&up),
        part(&back),
        (0..KINDS)
            .skip(1)
            .map(|i| format!("{} {} MB", NAMES[i], noted[i] >> 20))
            .collect::<Vec<_>>()
            .join(", ")
    );
    if no_back() {
        let [
            n,
            bytes,
            small,
            small_bytes,
            unwatched,
            unwatched_bytes,
            uncarded,
            kept_unwatched,
            kept_uncarded,
        ] = skipped;
        tracing::info!(
            "shaders' writes into write-combined title memory left on the card (VICTORY_WC_NO_BACK, under {} KiB kept), \
             per frame: {n:.0} declarations, {:.0} MB declared; \
             small ones kept: {small:.0}, {:.1} MB; \
             unwatched refreshes left out: {unwatched:.1}, {:.2} MB; \
             uncarded: {:.2} MB; kept unwatched: {:.1} MB, kept uncarded: {:.1} MB",
            no_back_min() >> 10,
            bytes / 1e6,
            small_bytes / 1e6,
            unwatched_bytes / 1e6,
            uncarded / 1e6,
            kept_unwatched / 1e6,
            kept_uncarded / 1e6
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn newest_protection_wins_and_cuts_older_ranges() {
        let mut map = BTreeMap::new();
        insert(&mut map, 0x1000, 0x9000, Kind::Cached);
        insert(&mut map, 0x3000, 0x5000, Kind::WriteCombined);
        let got: Vec<_> = map.iter().map(|(&s, &(e, k))| (s, e, k)).collect();
        assert_eq!(
            got,
            [
                (0x1000, 0x3000, Kind::Cached),
                (0x3000, 0x5000, Kind::WriteCombined),
                (0x5000, 0x9000, Kind::Cached),
            ]
        );
    }

    #[test]
    fn ranges_merge_and_overlap() {
        let mut r = Ranges::default();
        r.add(10, 20);
        r.add(20, 30);
        r.add(50, 60);
        r.add(25, 55);
        let got: Vec<_> = r.overlapping(0, 100).collect();
        assert_eq!(got, [(10, 60)]);
    }

    #[test]
    fn skip_back_allows_watched_uncarded_wc_while_keeping_small_and_unwatched() {
        let mut map = BTreeMap::new();
        // Adjacent WC ranges totaling 128 KiB, a Cached gap, and a 32 KiB small WC tail.
        insert(&mut map, 0x10_0000, 0x11_0000, Kind::WriteCombined);
        insert(&mut map, 0x11_0000, 0x12_0000, Kind::WriteCombined);
        insert(&mut map, 0x12_0000, 0x13_0000, Kind::Cached);
        insert(&mut map, 0x13_0000, 0x13_8000, Kind::WriteCombined);
        let min_bytes = 64 << 10;

        // Carded + watched: keeps >=64 KiB WC run, leaves Cached and <64 KiB small WC alone.
        let runs = collect_wc_runs(&map, 0x10_0000, 0x13_8000);
        assert_eq!(
            filter_skip_runs(runs, min_bytes, true, true, true),
            [(0x10_0000, 0x12_0000)]
        );

        // Uncarded + watched + allow_uncarded=true: skips CPU snapshot/copy-back on >=64 KiB WC,
        // while preserving <64 KiB small WC copy-back safety.
        let runs = collect_wc_runs(&map, 0x10_0000, 0x13_8000);
        assert_eq!(
            filter_skip_runs(runs, min_bytes, false, true, true),
            [(0x10_0000, 0x12_0000)]
        );

        // Uncarded + allow_uncarded=false: rejects uncarded WC.
        let runs = collect_wc_runs(&map, 0x10_0000, 0x13_8000);
        assert!(filter_skip_runs(runs, min_bytes, false, true, false).is_empty());

        // Unwatched: always rejected regardless of carded/allow_uncarded.
        let runs = collect_wc_runs(&map, 0x10_0000, 0x13_8000);
        assert!(filter_skip_runs(runs, min_bytes, true, false, true).is_empty());
        let runs = collect_wc_runs(&map, 0x10_0000, 0x13_8000);
        assert!(filter_skip_runs(runs, min_bytes, false, false, true).is_empty());
    }
}
