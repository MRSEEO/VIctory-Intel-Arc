use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::core::Interface;

use crate::shadow::Shadow;
use crate::staging::{Made, Piece, Staging, Want};

const GRAPHICS_HEAP_FLAGS: u64 = 0x27;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    WriteBack,
    Flip,
    TransientRelease,
    TransientKick,
    TransientRetired,
    Material,
    RecordPool,
    InstanceLists,
    Layer,
}

const EVENTS: usize = 9;

static HOOKED: AtomicBool = AtomicBool::new(false);
static NOT_FED: AtomicBool = AtomicBool::new(false);
static RANGE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static QUEUED: AtomicBool = AtomicBool::new(false);
static FED: OnceLock<Arc<Shadow>> = OnceLock::new();
static TRANSIENT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

static HEAP_RESERVATIONS: RwLock<BTreeMap<usize, usize>> = RwLock::new(BTreeMap::new());
static ANY_HEAP_RESERVATION: AtomicBool = AtomicBool::new(false);

pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_HEAPFEED")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "on" | "yes"))
    })
}

pub fn hooked() {
    HOOKED.store(true, Ordering::Release);
}

pub fn on() -> bool {
    HOOKED.load(Ordering::Acquire) && !NOT_FED.load(Ordering::Acquire)
}

pub(crate) fn note_reservation(base: usize, len: usize, flags: u64, title_placed: bool) {
    if base == 0 || len == 0 {
        return;
    }
    let Some(end) = base.checked_add(len) else {
        return;
    };
    let is_heap = flags == GRAPHICS_HEAP_FLAGS;
    if !is_heap && (title_placed || !ANY_HEAP_RESERVATION.load(Ordering::Relaxed)) {
        return;
    }
    let mut map = HEAP_RESERVATIONS.write().unwrap_or_else(|e| e.into_inner());
    let cut: Vec<(usize, usize)> = map
        .range(..end)
        .rev()
        .take_while(|&(_, &e)| e > base)
        .map(|(&s, &e)| (s, e))
        .collect();
    if is_heap {
        let mut s_new = base;
        let mut e_new = end;
        for (s, e) in cut {
            map.remove(&s);
            s_new = s_new.min(s);
            e_new = e_new.max(e);
        }
        // Merge adjacent reservations so contiguous 0x27 blocks form one span.
        if let Some((&prev_s, &prev_e)) = map.range(..=s_new).next_back()
            && prev_e == s_new
        {
            map.remove(&prev_s);
            s_new = prev_s;
        }
        if let Some(&next_e) = map.get(&e_new) {
            map.remove(&e_new);
            e_new = next_e;
        }
        map.insert(s_new, e_new);
    } else {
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
    ANY_HEAP_RESERVATION.store(!map.is_empty(), Ordering::Relaxed);
}

pub(crate) fn in_graphics_heap(at: usize, end: usize) -> bool {
    if at >= end || !ANY_HEAP_RESERVATION.load(Ordering::Relaxed) {
        return false;
    }
    let map = HEAP_RESERVATIONS.read().unwrap_or_else(|e| e.into_inner());
    map.range(..=at).next_back().is_some_and(|(_, &e)| end <= e)
}

pub(crate) fn feeding(start: u64, len: u64) -> bool {
    if NOT_FED.load(Ordering::Acquire) {
        return false;
    }
    if made() {
        return true;
    }
    if !HOOKED.load(Ordering::Acquire) {
        return false;
    }
    let _ = (start, len);
    true
}

pub(crate) fn refused(start: u64, len: u64, why: &str) {
    if !NOT_FED.swap(true, Ordering::AcqRel) {
        tracing::warn!(
            "heapfeed: graphics heap {start:#x}+{len:#x} not fed (falling back to mirrored copies): {why}"
        );
    }
}

pub(crate) fn made() -> bool {
    RANGE[1].load(Ordering::Acquire) != 0
}

pub(crate) fn beside(start: u64, len: u64) {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::warn!(
            "heapfeed: buffer {start:#x}+{len:#x} outside fed heap range uses its own copy (logged once)"
        )
    });
}

struct Queued {
    buffer: ID3D12Resource,
    offset: u64,
    arena: Option<usize>,
    at: u64,
    len: u64,
}

struct Heap {
    start: usize,
    end: usize,
    shadow: Arc<Shadow>,
}

struct Feed {
    heap: Option<Heap>,
    queued: Vec<Queued>,
    staging: Staging,
    cards_own: Vec<(usize, usize)>,
}

static FEED: Mutex<Feed> = Mutex::new(Feed {
    heap: None,
    queued: Vec::new(),
    staging: Staging::new("fed graphics heap upload arena", uploads_made),
    cards_own: Vec::new(),
});

fn feed() -> std::sync::MutexGuard<'static, Feed> {
    FEED.lock().unwrap_or_else(|e| e.into_inner())
}

// Per-event [count, bytes] + refused[2], dropped[2], held_us, cbv_inplace, sends, sent_copies, sent_bytes.
static COUNTS: [AtomicU64; 2 * EVENTS + 9] = [const { AtomicU64::new(0) }; 2 * EVENTS + 9];
const REFUSED: usize = 2 * EVENTS;
const DROPPED: usize = 2 * EVENTS + 2;
const HELD_US: usize = 2 * EVENTS + 4;
const CBV_IN_PLACE: usize = 2 * EVENTS + 5;
const SENDS: usize = 2 * EVENTS + 6;
const SENT_COPIES: usize = 2 * EVENTS + 7;
const SENT_BYTES: usize = 2 * EVENTS + 8;

static MADE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn count(at: usize, n: u64) {
    COUNTS[at].fetch_add(n, Ordering::Relaxed);
}

fn uploads_made(arena: bool, bytes: u64) {
    let i = usize::from(!arena);
    MADE[i].fetch_add(1, Ordering::Relaxed);
    MADE[2 + i].fetch_add(bytes, Ordering::Relaxed);
}

pub(crate) fn note_cbv_in_place() {
    count(CBV_IN_PLACE, 1);
}

pub fn transient_pool(range: (usize, usize)) {
    TRANSIENT[0].store(range.0 as u64, Ordering::Relaxed);
    TRANSIENT[1].store(range.1 as u64, Ordering::Relaxed);
}

pub fn flipped() {}

fn take(src: usize, dst: *mut u8, len: usize) {
    crate::host::copy_mapped(dst, src as *const u8, len, false);
}

impl Feed {
    fn queue(
        &mut self,
        start: usize,
        from: usize,
        to: usize,
        made: &mut Option<Made>,
    ) -> Result<(), Want> {
        let len = (to - from) as u64;
        let Piece {
            buffer,
            offset,
            data,
            arena,
        } = self.staging.cut_from(len, made)?;
        take(from, data, to - from);
        self.queued.push(Queued {
            buffer,
            offset,
            arena,
            at: (from - start) as u64,
            len,
        });
        QUEUED.store(true, Ordering::Release);
        Ok(())
    }
}

fn no_upload_memory() {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| tracing::warn!("heapfeed: no upload memory; a range was skipped (logged once)"));
}

pub(crate) fn fill(shadow: &Arc<Shadow>) -> bool {
    let (start, len) = shadow.span();
    let (start, end) = (start as usize, (start + len) as usize);
    let mut made: Option<Made> = None;
    loop {
        let mut feed = feed();
        if feed.heap.is_some() {
            drop(feed);
            drop(made);
            return false;
        }
        if let Err(want) = feed.queue(start, start, end, &mut made) {
            drop(feed);
            drop(made.take());
            match want.make() {
                Some(m) => {
                    made = Some(m);
                    continue;
                }
                None => {
                    no_upload_memory();
                    return false;
                }
            }
        }
        feed.heap = Some(Heap {
            start,
            end,
            shadow: shadow.clone(),
        });
        let _ = FED.set(shadow.clone());
        RANGE[0].store(start as u64, Ordering::Release);
        RANGE[1].store(end as u64, Ordering::Release);
        drop(feed);
        drop(made);
        tracing::info!(
            start = format_args!("{start:#x}"),
            len = format_args!("{len:#x}"),
            mb = len >> 20,
            "heapfeed: graphics heap active as one card-resident fed buffer (VICTORY_HEAPFEED=1)"
        );
        return true;
    }
}

pub(crate) fn holding(start: u64, len: u64) -> Option<Arc<Shadow>> {
    holds(start, len)
        .then(|| feed().heap.as_ref().map(|h| h.shadow.clone()))
        .flatten()
}

#[inline]
pub(crate) fn holds(at: u64, len: u64) -> bool {
    let end = RANGE[1].load(Ordering::Acquire);
    end != 0 && at >= RANGE[0].load(Ordering::Acquire) && at.saturating_add(len) <= end
}

#[inline]
pub(crate) fn copy_holding(at: u64, len: u64) -> Option<&'static Arc<Shadow>> {
    if !holds(at, len) {
        return None;
    }
    FED.get()
}

fn outside(from: usize, to: usize, skip: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut at = from;
    for &(a, b) in skip.iter().filter(|&&(a, b)| a < to && b > from) {
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
    }
    if at < to {
        out.push((at, to));
    }
    out
}

pub fn written(address: usize, len: usize, event: Event) {
    if len == 0 || !on() {
        return;
    }
    let end = address.saturating_add(len);
    let (start, stop) = (
        RANGE[0].load(Ordering::Acquire) as usize,
        RANGE[1].load(Ordering::Acquire) as usize,
    );
    if stop != 0 && (address >= stop || end <= start) {
        return;
    }
    let mut at = address;
    let mut made: Option<Made> = None;
    let mut refused_counted = false;
    loop {
        let mut feed = feed();
        let held = std::time::Instant::now();
        let Some(heap) = &feed.heap else {
            drop(feed);
            drop(made);
            count(DROPPED, 1);
            count(DROPPED + 1, len as u64);
            return;
        };
        let (start, from, to) = (heap.start, at.max(heap.start), end.min(heap.end));
        let mut wanted: Option<(Want, usize)> = None;
        if from < to {
            let pieces = outside(from, to, &feed.cards_own);
            let mut kept = 0;
            for (a, b) in pieces {
                match feed.queue(start, a, b, &mut made) {
                    Ok(()) => {
                        kept += b - a;
                        count(2 * event as usize, 1);
                        count(2 * event as usize + 1, (b - a) as u64);
                    }
                    Err(want) => {
                        wanted = Some((want, a));
                        break;
                    }
                }
            }
            let passed = wanted.as_ref().map_or(to, |w| w.1) - from;
            if kept < passed {
                if !refused_counted {
                    count(REFUSED, 1);
                    refused_counted = true;
                }
                count(REFUSED + 1, (passed - kept) as u64);
            }
        }
        drop(feed);
        count(HELD_US, held.elapsed().as_micros() as u64);
        drop(made.take());
        let Some((want, a)) = wanted else {
            return;
        };
        match want.make() {
            Some(m) => made = Some(m),
            None => {
                no_upload_memory();
                return;
            }
        }
        at = a;
    }
}

pub(crate) fn layer_wrote(at: usize, len: usize) {
    let (start, end) = (
        RANGE[0].load(Ordering::Acquire) as usize,
        RANGE[1].load(Ordering::Acquire) as usize,
    );
    if end != 0 && at < end && at.saturating_add(len) > start {
        written(at, len, Event::Layer);
    }
}

pub fn cards_own(ranges: &[(usize, usize)]) {
    let mut own: Vec<(usize, usize)> = ranges.iter().copied().filter(|&(a, b)| a < b).collect();
    own.sort_unstable();
    let mut joined: Vec<(usize, usize)> = Vec::with_capacity(own.len());
    for (a, b) in own {
        match joined.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => joined.push((a, b)),
        }
    }
    feed().cards_own = joined;
}

#[inline]
pub(crate) fn queued() -> bool {
    QUEUED.load(Ordering::Acquire)
}

#[derive(Default)]
struct Spans(Vec<(u64, u64)>);

impl Spans {
    fn covers(&self, a: u64, b: u64) -> bool {
        if a >= b {
            return true;
        }
        let i = self.0.partition_point(|&(s, _)| s <= a);
        i > 0 && self.0[i - 1].1 >= b
    }

    fn meets(&self, a: u64, b: u64) -> bool {
        if a >= b {
            return false;
        }
        let i = self.0.partition_point(|&(_, e)| e <= a);
        self.0.get(i).is_some_and(|&(s, _)| s < b)
    }

    fn add(&mut self, a: u64, b: u64) {
        if a >= b {
            return;
        }
        let mut i = self.0.partition_point(|&(_, e)| e < a);
        let mut s = a;
        let mut e = b;
        let mut end = i;
        while end < self.0.len() && self.0[end].0 <= e {
            s = s.min(self.0[end].0);
            e = e.max(self.0[end].1);
            end += 1;
        }
        if end == i {
            self.0.insert(i, (s, e));
        } else {
            self.0[i] = (s, e);
            if end > i + 1 {
                self.0.drain(i + 1..end);
            }
        }
        let _ = &mut i;
    }
}

/// Drops copies completely overwritten by later copies and splits overlapping
/// destination writes into ordered runs so every run writes disjoint bytes.
pub(crate) fn copy_runs(copies: &[(usize, u64, u64)]) -> Vec<Vec<usize>> {
    let mut later: HashMap<usize, Spans> = HashMap::new();
    let mut kept = vec![false; copies.len()];
    for (i, &(to, at, len)) in copies.iter().enumerate().rev() {
        let spans = later.entry(to).or_default();
        if !spans.covers(at, at + len) {
            kept[i] = true;
            spans.add(at, at + len);
        }
    }
    let mut runs: Vec<Vec<usize>> = Vec::new();
    let mut run: HashMap<usize, Spans> = HashMap::new();
    for (i, &(to, at, len)) in copies.iter().enumerate().filter(|(i, _)| kept[*i]) {
        if runs.is_empty() || run.get(&to).is_some_and(|s| s.meets(at, at + len)) {
            runs.push(Vec::new());
            run.clear();
        }
        run.entry(to).or_default().add(at, at + len);
        if let Some(last) = runs.last_mut() {
            last.push(i);
        }
    }
    runs
}

pub(crate) fn send(host: &crate::host::Host, number: u64) {
    let (queued, buffer) = {
        let mut feed = feed();
        QUEUED.store(false, Ordering::Release);
        let queued = std::mem::take(&mut feed.queued);
        for q in &queued {
            feed.staging.taken(q.arena, number);
        }
        let Some(heap) = &feed.heap else { return };
        (queued, heap.shadow.buffer.clone())
    };
    if queued.is_empty() {
        return;
    }
    let to_ptr = buffer.as_raw() as usize;
    let places: Vec<(usize, u64, u64)> = queued.iter().map(|q| (to_ptr, q.at, q.len)).collect();
    let runs = copy_runs(&places);
    let mut sent_copies = 0u64;
    let mut sent_bytes = 0u64;
    for run in &runs {
        let batch: Vec<(&ID3D12Resource, u64, &ID3D12Resource, u64, u64)> = run
            .iter()
            .map(|&i| {
                let q = &queued[i];
                sent_copies += 1;
                sent_bytes += q.len;
                (&buffer, q.at, &q.buffer, q.offset, q.len)
            })
            .collect();
        host.copy_send_regions(number, &batch);
    }
    count(SENDS, 1);
    count(SENT_COPIES, sent_copies);
    count(SENT_BYTES, sent_bytes);
    for q in queued {
        if q.arena.is_none() {
            crate::host::retire(q.buffer);
        }
    }
}

pub(crate) fn log_telemetry(frames: f64) {
    if !made() || frames <= 0.0 {
        return;
    }
    let c: [u64; 2 * EVENTS + 9] =
        std::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed));
    let n = |v: u64| v as f64 / frames;
    let mb = |v: u64| v as f64 / 1e6 / frames;
    let e = |ev: Event| (n(c[2 * ev as usize]), mb(c[2 * ev as usize + 1]));
    let [wb, fl, rel, kick, ret, mat, rec, inst, lay] = [
        Event::WriteBack,
        Event::Flip,
        Event::TransientRelease,
        Event::TransientKick,
        Event::TransientRetired,
        Event::Material,
        Event::RecordPool,
        Event::InstanceLists,
        Event::Layer,
    ]
    .map(e);
    tracing::info!(
        "heapfeed/f: sent={:.1} ({:.2} MB, {:.1} sends) cbv_inplace={:.1} | wb={:.1}({:.2}M) flip={:.1}({:.2}M) \
         rel={:.1}({:.2}M) kick={:.1}({:.2}M) ret={:.1}({:.2}M) mat={:.1}({:.2}M) rec={:.1}({:.2}M) \
         inst={:.1}({:.2}M) layer={:.1}({:.2}M) | refused={:.1}({:.2}M) lock={:.0}us arenas={}",
        n(c[SENT_COPIES]),
        mb(c[SENT_BYTES]),
        n(c[SENDS]),
        n(c[CBV_IN_PLACE]),
        wb.0,
        wb.1,
        fl.0,
        fl.1,
        rel.0,
        rel.1,
        kick.0,
        kick.1,
        ret.0,
        ret.1,
        mat.0,
        mat.1,
        rec.0,
        rec.1,
        inst.0,
        inst.1,
        lay.0,
        lay.1,
        n(c[REFUSED]),
        mb(c[REFUSED + 1]),
        n(c[HELD_US]),
        MADE[0].load(Ordering::Relaxed),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copy_runs_drops_overwritten_and_splits_overlap() {
        // 0: [0, 100), 1: [0, 100) overwrites 0 completely, 2: [50, 150) overlaps 1 -> next run,
        // 3: [200, 250) disjoint -> stays in run with 2.
        let runs = copy_runs(&[(1, 0, 100), (1, 0, 100), (1, 50, 100), (1, 200, 50)]);
        assert_eq!(runs, vec![vec![1], vec![2, 3]]);
    }

    #[test]
    fn outside_subtracts_cards_own_ranges() {
        assert_eq!(
            outside(100, 500, &[(0, 150), (200, 300), (450, 600)]),
            vec![(150, 200), (300, 450)]
        );
    }

    #[test]
    fn graphics_heap_reservations_merge_adjacent_and_trim() {
        let base = 0x5500_0000usize;
        note_reservation(base, 0x1000_0000, GRAPHICS_HEAP_FLAGS, true);
        note_reservation(base + 0x1000_0000, 0x0800_0000, GRAPHICS_HEAP_FLAGS, true);
        assert!(in_graphics_heap(base + 0x0800_0000, base + 0x1400_0000));
        // Title-placed commit/sub-split inside the 0x27 graphics heap must NOT trim it.
        note_reservation(base + 0x1000_0000, 0x0400_0000, 0, true);
        assert!(in_graphics_heap(base + 0x0800_0000, base + 0x1400_0000));
        // Host-chosen reuse of a freed VA trims cleanly.
        note_reservation(base + 0x1000_0000, 0x0400_0000, 0x283, false);
        assert!(!in_graphics_heap(base + 0x0800_0000, base + 0x1400_0000));
        assert!(in_graphics_heap(base, base + 0x1000_0000));
        assert!(in_graphics_heap(base + 0x1400_0000, base + 0x1800_0000));
    }
}
