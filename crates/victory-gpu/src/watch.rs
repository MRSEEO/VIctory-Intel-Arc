//! Which title memory the title wrote since a host copy took it (decision
//! 0007, "Copies of title memory"). The runtime reserves title GPU memory
//! with write watching (`victory-hle` xmem), so the kernel keeps a dirty bit
//! per 4 KiB page; asking for a range's written pages also clears them. Host
//! copies of the same memory can overlap (nested buffers, textures in
//! buffers), so what one asks is kept here for the others: a journal of
//! each page's last write, numbered by the asking.
//!
//! Physical-page views (xmem's sections) cannot be write-watched. There a
//! copy leaves each 64 KiB block it took read-only, and our vectored handler
//! takes the first write to it: it notes the block as written and gives the
//! write access back. The runtime tells us when it maps or unmaps views
//! ([`title_memory_remapped`]), which resets their protection. Blocks found
//! wholly uncommitted are skipped while they remain so; one query can
//! confirm a whole region, including ordinary reservations between views.
//!
//! shortcut: writes into physical pages through another view (xmem's
//! `write_physical`, DirectStorage's page destinations) are not seen at
//! the guarded addresses; they go to the texture pool, whose textures are
//! hashed, not guarded. A system call writing into a guarded block fails
//! (none is known to).

use std::collections::{BTreeMap, BTreeSet};
use std::ops::{Bound, RangeBounds};
use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, RwLock};

/// The unit tracked and copied: 64 KiB, the console's page (the kernel's
/// 4 KiB pages fold into it). Finer units made the checks of the world's
/// big buffers cost more than the copies they saved.
pub(crate) const PAGE: usize = 64 << 10;
/// The kernel's page, the unit of its answers.
const KERNEL_PAGE: usize = 4096;
/// The 4 KiB parts of a 64 KiB page.
const PARTS: usize = PAGE / KERNEL_PAGE;
/// All 16 parts of a 64 KiB page.
const WHOLE: u16 = u16::MAX;

/// Whether the 4 KiB parts of a 64 KiB page reported by `GetWriteWatch` are
/// tracked so refreshes copy only dirty 4 KiB sub-pages (`VICTORY_PAGE_PARTS=0`
/// falls back to copying whole 64 KiB pages). Default ON.
fn parts_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PAGE_PARTS").is_none_or(|v| v != "0"))
}

/// Whether `Tracked::take` slices dirty pages to 4 KiB sub-pages when known
/// (`VICTORY_TAKE_PARTS=0` disables slicing). Default ON.
fn take_parts_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TAKE_PARTS").is_none_or(|v| v != "0"))
}

/// Numbers the askings; 0 is "never". Always incremented while holding
/// [`JOURNAL`] (shared read lock suffices because writers hold exclusive write
/// lock, strictly ordering all journal notes relative to every reader).
static ASKED: AtomicU64 = AtomicU64::new(0);

fn next_asking() -> u64 {
    ASKED.fetch_add(1, Ordering::Relaxed) + 1
}

struct Journal {
    /// Page number → the asking that last found it written.
    written: BTreeMap<usize, u64>,
    /// Per-page timestamps for each of its 16 4 KiB parts ([`KERNEL_PAGE`])
    /// when [`parts_on`] is active; absent pages are treated as written whole.
    parts: crate::turbo::FastMap<usize, [u64; PARTS]>,
    /// Page ranges asked ahead for a submission's refreshes ([`ask_ahead`])
    /// and the asking that did: `writes` answers for a range inside one
    /// from the journal, without another kernel call.
    ahead: Vec<(usize, usize)>,
    ahead_asked: u64,
    /// The ahead asking stands for a whole submission ([`ask_once`]): no
    /// other ahead asking is made, and `ahead` stays, until
    /// [`ask_once_end`].
    kept: bool,
}

impl Journal {
    /// Records that `page` was found written at asking `now` in the 4 KiB
    /// sub-pages indicated by `parts`. Returns the previous asking (0: none).
    fn note(&mut self, page: usize, parts: u16, now: u64) -> u64 {
        let before = self.written.insert(page, now).unwrap_or(0);
        if parts == WHOLE || !parts_on() {
            self.parts.remove(&page);
            return before;
        }
        let all = self.parts.entry(page).or_insert([before; PARTS]);
        for (k, at) in all.iter_mut().enumerate() {
            if (parts >> k) & 1 != 0 {
                *at = now;
            }
        }
        before
    }

    /// Returns the 16-bit mask of 4 KiB parts of `page` written strictly after
    /// asking `taken`.
    fn parts_since(&self, page: usize, taken: u64) -> u16 {
        match self.parts.get(&page) {
            Some(all) => all
                .iter()
                .enumerate()
                .filter(|(_, at)| **at > taken)
                .fold(0u16, |mask, (k, _)| mask | (1u16 << k)),
            None => WHOLE,
        }
    }
}

/// Shared-read / short-write journal lock. Kernel `GetWriteWatch` and view
/// `guard()` syscalls NEVER run under this lock; overlapping queries are
/// serialized by [`ASKING`] instead.
static JOURNAL: RwLock<Journal> = RwLock::new(Journal {
    written: BTreeMap::new(),
    parts: std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new()),
    ahead: Vec::new(),
    ahead_asked: 0,
    kept: false,
});

fn journal() -> std::sync::RwLockReadGuard<'static, Journal> {
    JOURNAL.read().unwrap_or_else(|e| e.into_inner())
}

fn journal_mut() -> std::sync::RwLockWriteGuard<'static, Journal> {
    JOURNAL.write().unwrap_or_else(|e| e.into_inner())
}

/// For each `(page, taken)` written after `taken`, returns the 16-bit mask of
/// dirty 4 KiB parts in the same order.
pub(crate) fn parts_written(pages: &[(usize, u64)]) -> Vec<u16> {
    if pages.is_empty() {
        return Vec::new();
    }
    let j = journal();
    pages.iter().map(|&(page, taken)| j.parts_since(page, taken)).collect()
}

/// Page ranges currently being queried from the kernel or guards: asking
/// resets dirty state, so no two threads may query overlapping pages until
/// the first has recorded its answer in [`JOURNAL`]. Always acquired BEFORE
/// [`JOURNAL`] or [`GUARDS`], never while holding either.
static ASKING: (Mutex<Vec<(usize, usize)>>, Condvar) = (Mutex::new(Vec::new()), Condvar::new());

/// Pages `[first, last)` reserved in [`ASKING`] until dropped.
struct Asking(usize, usize);

impl Asking {
    fn hold(first: usize, last: usize) -> Asking {
        let mut held = ASKING.0.lock().unwrap_or_else(|e| e.into_inner());
        while held.iter().any(|&(a, b)| a < last && first < b) {
            held = ASKING.1.wait(held).unwrap_or_else(|e| e.into_inner());
        }
        held.push((first, last));
        Asking(first, last)
    }

    /// Reserves the entire page space for a submission-wide batch query.
    fn hold_all() -> Asking {
        Asking::hold(0, usize::MAX)
    }
}

impl Drop for Asking {
    fn drop(&mut self) {
        let mut held = ASKING.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = held.iter().position(|&r| r == (self.0, self.1)) {
            held.swap_remove(i);
        }
        drop(held);
        ASKING.1.notify_all();
    }
}

thread_local! {
    /// Per-thread scratch buffer for `GetWriteWatch` results so kernel queries
    /// run without holding [`JOURNAL`].
    static FOUND: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Successful queries in one asking share its journal epoch. Keeping their
/// union lets a later refresh use the journal across adjacent queries.
fn remember_ahead(ahead: &mut Vec<(usize, usize)>, first: usize, last: usize) {
    let i = ahead.partition_point(|&(_, end)| end < first);
    let mut j = i;
    let mut end = last;
    while j < ahead.len() && ahead[j].0 <= end {
        end = end.max(ahead[j].1);
        j += 1;
    }
    if i == j {
        ahead.insert(i, (first, end));
    } else {
        ahead[i] = (first.min(ahead[i].0), end);
        ahead.drain(i + 1..j);
    }
}

fn covered(ahead: &[(usize, usize)], first: usize, last: usize) -> bool {
    let i = ahead.partition_point(|&(_, end)| end <= first);
    ahead.get(i).is_some_and(|&(start, end)| start <= first && last <= end)
}

/// Ranges of one submission closer than this are asked about together:
/// walking the pages between them costs less than another kernel call (a
/// call that resets written pages costs 30-70 microseconds whatever the
/// range).
const AHEAD_GAP: usize = (8 << 20) / PAGE;
/// The most one asking covers (its answer needs 8 bytes per 4 KiB page).
const AHEAD_MAX: usize = (1 << 30) / PAGE;

/// Asks the kernel about many ranges `(start, end)` at once, before the
/// [`writes`] of each: ranges close together are one asking, and `writes`
/// then answers from the journal until [`ask_ahead_done`]. The world's
/// submissions refresh thousands of host copies (6,664 askings a frame,
/// 456 ms, in run 14). Ranges that are not write-watched, or lie alone, are
/// left to `writes`.
pub(crate) fn ask_ahead(ranges: &[(usize, usize)]) {
    let mut pieces: Vec<(usize, usize)> = ranges
        .iter()
        // Skip already-published guarded view memory: the kernel would refuse
        // `GetWriteWatch` on it (and on any coalesced run containing it).
        .filter(|r| r.0 < r.1 && !published(r.0, r.1))
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        .collect();
    if pieces.len() < 2 {
        return;
    }
    pieces.sort_unstable();
    // The submission's one asking stands ([`ask_once`]): what it does not
    // hold is left to `writes`.
    if journal().kept {
        return;
    }
    let _all = Asking::hold_all();
    if journal().kept {
        return;
    }
    let (mut asked, mut written) = (Vec::new(), Vec::new());
    let mut i = 0;
    while i < pieces.len() {
        let first = pieces[i].0;
        let mut last = pieces[i].1;
        let mut k = i + 1;
        while k < pieces.len()
            && pieces[k].0 <= last + AHEAD_GAP
            && last.max(pieces[k].1) - first <= AHEAD_MAX
        {
            last = last.max(pieces[k].1);
            k += 1;
        }
        ask_run(&pieces[i..k], &mut asked, &mut written);
        i = k;
    }
    let mut j = journal_mut();
    if j.kept {
        return;
    }
    let now = next_asking();
    j.ahead_asked = now;
    j.ahead = asked;
    for (page, parts) in written {
        j.note(page, parts, now);
    }
}

/// Since the last frame line: the kernel askings that took a millisecond
/// or more, their microseconds, and the longest asking's. An asking walks
/// page tables, some ten microseconds for most ranges; in run 75 the 2,644
/// askings of a frame took 219 ms in the lines where the pass over the
/// heap's views ran long, 25-50 ms in the others. These numbers say
/// whether a few askings wait for something or all of them are slow.
#[cfg(feature = "diagnostics")]
static SLOW: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

#[cfg(feature = "diagnostics")]
fn slow(us: u64) {
    if us >= 1000 {
        SLOW[0].fetch_add(1, Ordering::Relaxed);
        SLOW[1].fetch_add(us, Ordering::Relaxed);
    }
    SLOW[2].fetch_max(us, Ordering::Relaxed);
}

/// [`SLOW`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn slow_asks() -> [u64; 3] {
    [0, 1, 2].map(|i| SLOW[i].swap(0, Ordering::Relaxed))
}

/// The submission's refreshes are done: `writes` asks the kernel again.
pub(crate) fn ask_ahead_done() {
    let mut j = journal_mut();
    if !j.kept {
        j.ahead.clear();
    }
}

/// Whether a submission asks the kernel once, before its first refresh,
/// about every range its lists refresh (`VICTORY_ASK_ONCE=1`; off by
/// default).
///
/// A submission's refreshes are done in groups, between the title's own
/// buffer copies (each copy flushes the refreshes recorded before it), and
/// every group asked the kernel again: 2,644 askings a frame, 70 a
/// submission. With the switch the journal answers all of them from one
/// asking made when the submission starts.
///
/// What changes: memory the title's other threads write while the
/// submission is being prepared is seen by the next submission's asking,
/// not by this one's later groups. What this submission's lists read was
/// written before they were submitted, so before the asking. Our own
/// writes into title memory while preparing are told to the journal
/// ([`wrote`]) or end the asking ([`ask_once_end`]).
pub(crate) fn once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default since run 81 (with card buffers: 375-450 ms a frame
    // against 573-647, the picture unchanged over four minutes);
    // `VICTORY_ASK_ONCE=0` asks per range, as before.
    *ON.get_or_init(|| std::env::var_os("VICTORY_ASK_ONCE").is_none_or(|v| v != "0"))
}

/// With [`once`]: asks about `ranges` (everything a submission's lists
/// refresh) as [`ask_ahead`] does, and lets that asking stand until
/// [`ask_once_end`].
pub(crate) fn ask_once(ranges: &[(usize, usize)]) {
    if !once() {
        return;
    }
    ask_once_end();
    ask_ahead(ranges);
    ask_rest(ranges);
}

/// [`ask_once`] after its [`ask_ahead`]: queries singleton ranges left out by
/// `ask_ahead` without holding [`JOURNAL`] across syscalls, then marks the
/// asking as standing until [`ask_once_end`].
fn ask_rest(ranges: &[(usize, usize)]) {
    let _all = Asking::hold_all();
    let mut ahead = {
        let mut j = journal_mut();
        std::mem::take(&mut j.ahead)
    };
    let mut written = Vec::new();
    for &(start, end) in ranges {
        if start >= end || published(start, end) {
            continue;
        }
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        if !covered(&ahead, first, last) {
            match ask_kernel_range(first, last) {
                AheadQuery::Asked(pages) => {
                    written.extend(pages);
                    remember_ahead(&mut ahead, first, last);
                }
                AheadQuery::MappedView | AheadQuery::Failed => {}
            }
        }
    }
    let mut j = journal_mut();
    // A fresh asking number of its own: between `ask_ahead` and `ask_rest`
    // another thread could have refreshed a singleton range and the title
    // written it since.
    let now = next_asking();
    j.ahead_asked = now;
    for (page, parts) in written {
        j.note(page, parts, now);
    }
    j.kept = !ahead.is_empty();
    j.ahead = ahead;
}

/// The submission's one asking stands no longer: its refreshes are done,
/// or title memory was written in a way the journal was not told.
pub(crate) fn ask_once_end() {
    let mut j = journal_mut();
    if j.kept {
        j.kept = false;
        j.ahead.clear();
    }
}

/// We wrote title memory `[at, at + len)` while a submission's one asking
/// stands (the title's buffer copies, done at submission): its pages count
/// as written after that asking, so the refreshes that follow copy them.
pub(crate) fn wrote(at: usize, len: usize) {
    if len == 0 || !journal().kept {
        return;
    }
    let others = elsewhere(at, len);
    let mut j = journal_mut();
    if !j.kept {
        return;
    }
    let now = next_asking();
    // Advance `ahead_asked` so subsequent refreshes stamp pages at `now`
    // instead of the older batch epoch and do not re-copy repeatedly.
    j.ahead_asked = now;
    for page in at / PAGE..at.saturating_add(len).div_ceil(PAGE) {
        j.note(page, WHOLE, now);
    }
    for (_, alias_addrs) in others {
        for other in alias_addrs {
            j.note(other / PAGE, WHOLE, now);
        }
    }
}

/// The blocks of `[at, at + len)` whose physical pages are also mapped at other
/// virtual addresses, paired with those other addresses.
fn elsewhere(at: usize, len: usize) -> Vec<(usize, Vec<usize>)> {
    if !view_guard() || len == 0 {
        return Vec::new();
    }
    crate::inplace::shown_elsewhere(at / BLOCK * BLOCK, at.saturating_add(len))
}

/// One kernel asking for `pieces` (page ranges in order); by halves if it
/// fails, as a run across two reservations or into memory that is not
/// write-watched does. A piece alone is left to [`writes`].
fn ask_run(
    pieces: &[(usize, usize)],
    asked: &mut Vec<(usize, usize)>,
    written: &mut Vec<(usize, u16)>,
) {
    if pieces.len() < 2 {
        return;
    }
    let first = pieces[0].0;
    let last = pieces.iter().map(|p| p.1).max().unwrap_or(first);
    match ask_kernel_range(first, last) {
        AheadQuery::Asked(pages) => {
            written.extend(pages);
            remember_ahead(asked, first, last);
            return;
        }
        AheadQuery::MappedView => return,
        AheadQuery::Failed => {}
    }
    let (a, b) = pieces.split_at(pieces.len() / 2);
    ask_run(a, asked, written);
    ask_run(b, asked, written);
}

fn skip_mapped_watch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WATCH_VIEW_SKIP").is_some_and(|v| v == "1"))
}

/// The whole page-rounded range must be covered by physical views. Recheck
/// after pinning the mapping, since the census can change during a remap.
fn mapped_view_read(start: usize, end: usize) -> Option<Reading> {
    let len = end.checked_sub(start).filter(|&len| len != 0)?;
    let fully_mapped = || matches!(crate::inplace::cover(start, len), crate::inplace::Cover::Run(..) | crate::inplace::Cover::Scattered);
    if !fully_mapped() {
        return None;
    }
    let reading = title_memory_reading_now(start, len)?;
    fully_mapped().then_some(reading)
}

enum AheadQuery {
    Asked(Vec<(usize, u16)>),
    MappedView,
    Failed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WatchKind {
    Kernel,
    Guard,
}

fn known_guarded_any(first: usize, last: usize) -> bool {
    if first >= last {
        return false;
    }
    PROTECTED.any(first, last) || guards().absent.any(first, last)
}

/// Queries the kernel for written 4 KiB parts in `[first, last)` without
/// holding [`JOURNAL`]. Known mapped views are skipped fast.
fn ask_kernel_range(first: usize, last: usize) -> AheadQuery {
    if skip_mapped_watch() {
        if mapped_view_read(first * PAGE, last * PAGE).is_some() {
            crate::profiler::add(crate::profiler::Metric::WatchViewSkipped, 1);
            return AheadQuery::MappedView;
        }
        // Any range overlapping a guarded/absent or partially mapped physical-view
        // block cannot succeed in `GetWriteWatch`; fail fast so `ask_run` splits
        // cleanly without a doomed kernel syscall (`watch_failed`).
        if known_guarded_any(first, last)
            || crate::inplace::overlaps_view(first * PAGE, (last - first) * PAGE)
        {
            crate::profiler::add(crate::profiler::Metric::WatchViewSkipped, 1);
            return AheadQuery::Failed;
        }
    }
    match kernel_written(first, last) {
        Some(pages) => AheadQuery::Asked(pages),
        None => AheadQuery::Failed,
    }
}

/// Queries `GetWriteWatch` on `[first, last)` (64 KiB pages) without holding
/// [`JOURNAL`], returning each dirty 64 KiB page folded with its 16-bit 4 KiB
/// part mask. Caller holds [`Asking`] for `[first, last)`.
fn kernel_written(first: usize, last: usize) -> Option<Vec<(usize, u16)>> {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    if first >= last {
        return Some(Vec::new());
    }
    FOUND.with(|found| {
        let mut found = found.borrow_mut();
        let mut count = (last - first) * PAGE / KERNEL_PAGE;
        if found.len() < count {
            found.resize(count, 0);
        }
        let mut granularity = 0;
        let started = std::time::Instant::now();
        // SAFETY: the thread-local buffer holds `count` entries.
        let failed = unsafe {
            GetWriteWatch(
                WRITE_WATCH_FLAG_RESET,
                (first * PAGE) as *const _,
                (last - first) * PAGE,
                found.as_mut_ptr().cast(),
                &mut count,
                &mut granularity,
            )
        } != 0;
        let elapsed_us = started.elapsed().as_micros() as u64;
        crate::profiler::add(crate::profiler::Metric::WatchUs, elapsed_us);
        crate::profiler::add(crate::profiler::Metric::WatchCalls, 1);
        crate::profiler::add(crate::profiler::Metric::WatchFailed, u64::from(failed));
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::Watches, 1);
            add(C::WatchUs, elapsed_us);
            slow(elapsed_us);
        }
        if failed {
            return None;
        }
        let mut pages: Vec<(usize, u16)> = Vec::new();
        for &at in &found[..count] {
            let page = at / PAGE;
            let part = 1u16 << ((at % PAGE) / KERNEL_PAGE);
            match pages.last_mut() {
                Some((prev, parts)) if *prev == page => *parts |= part,
                _ => pages.push((page, part)),
            }
        }
        Some(pages)
    })
}

/// What [`writes`] would say of `[start, end)` from the journal alone, if
/// the range lies in one asked ahead ([`ask_ahead`], [`ask_once`]): the
/// pages written since tracking began and the asking that last found each
/// written, with the number of the asking that stands (as [`writes`] gives
/// it). `None` if the kernel would have to be asked.
pub(crate) fn asked(start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    if start >= end {
        return Some((journal().ahead_asked, Vec::new()));
    }
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let j = journal();
    covered(&j.ahead, first, last)
        .then(|| (j.ahead_asked, j.written.range(first..last).map(|(&p, &w)| (p, w)).collect()))
}

/// The pages of `[start, end)` (whole pages) as last written, for pages
/// written since tracking began: `(page number, asking)` in page order, and
/// this asking's number, which is higher than any in the list but those the
/// kernel just reported. `None` if the memory is not write-watched (nor,
/// with `guarded`, view memory, which is then guarded).
pub(crate) fn writes(start: usize, end: usize, guarded: bool) -> Option<(u64, Vec<(usize, u64)>)> {
    let (now, pages, _) = writes_kind(start, end, guarded)?;
    Some((now, pages))
}

/// As [`writes`], also reporting whether the range was served by kernel
/// `GetWriteWatch` (`WatchKind::Kernel`) or physical-view page guards (`WatchKind::Guard`).
///
/// Hot read paths (ranges covered by `ahead` or lock-free [`PUBLISHED`] bits)
/// take only a shared read lock on [`JOURNAL`]. Kernel and guard syscalls
/// ALWAYS run outside [`JOURNAL`] under per-range [`Asking`] serialization.
pub(crate) fn writes_kind(
    start: usize,
    end: usize,
    guarded: bool,
) -> Option<(u64, Vec<(usize, u64)>, WatchKind)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let of = |j: &Journal| -> Vec<(usize, u64)> {
        j.written.range(first..last).map(|(&p, &w)| (p, w)).collect()
    };
    let ahead = |j: &Journal| {
        covered(&j.ahead, first, last).then(|| (j.ahead_asked, of(j), WatchKind::Kernel))
    };
    // Asked ahead with the submission's other ranges: read-only journal lookup.
    if let Some(known) = ahead(&journal()) {
        crate::profiler::add(crate::profiler::Metric::WatchReused, 1);
        return Some(known);
    }
    // Read-only guarded view blocks published in atomic bits: lock-free check,
    // then shared journal read.
    if guarded && published(start, end) {
        crate::profiler::add(crate::profiler::Metric::WatchViewSkipped, 1);
        let j = journal();
        return Some((next_asking(), of(&j), WatchKind::Guard));
    }
    // Serialize overlapping kernel/guard resets without holding `JOURNAL`.
    let _range = Asking::hold(first, last);
    if let Some(known) = ahead(&journal()) {
        crate::profiler::add(crate::profiler::Metric::WatchReused, 1);
        return Some(known);
    }
    if guarded && published(start, end) {
        crate::profiler::add(crate::profiler::Metric::WatchViewSkipped, 1);
        let j = journal();
        return Some((next_asking(), of(&j), WatchKind::Guard));
    }
    let skip_kernel = (guarded && light() && PROTECTED.any(first, last))
        || (skip_mapped_watch()
            && (known_guarded_any(first, last)
                || mapped_view_read(first * PAGE, last * PAGE).is_some()));
    let kernel = if skip_kernel {
        crate::profiler::add(crate::profiler::Metric::WatchViewSkipped, 1);
        None
    } else {
        kernel_written(first, last)
    };
    let mut guards_asked = false;
    let (kind, pages) = match kernel {
        Some(pages) => (WatchKind::Kernel, pages),
        None => {
            if !guarded {
                return None;
            }
            guards_asked = true;
            #[cfg(feature = "diagnostics")]
            let guarding = std::time::Instant::now();
            let written = guard(first * PAGE, last * PAGE);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::GuardUs, guarding.elapsed().as_micros() as u64);
            let pages = written?
                .into_iter()
                .map(|page| (page, WHOLE))
                .collect::<Vec<_>>();
            (WatchKind::Guard, pages)
        }
    };
    if pages.is_empty() {
        // Nothing new to note: shared read lock only.
        let j = journal();
        return Some((next_asking(), of(&j), kind));
    }
    let answer = {
        let mut j = journal_mut();
        let now = next_asking();
        for &(page, parts) in &pages {
            j.note(page, parts, now);
        }
        (now, of(&j), kind)
    };
    // Publish clean guarded blocks AFTER recording them in `JOURNAL` while
    // `_range` is still held.
    if guards_asked && light() {
        let blocks: Vec<usize> = pages.iter().map(|&(page, _)| page).collect();
        publish(&blocks);
    }
    Some(answer)
}

/// Fast guard-only query for a shadow buffer already confirmed to live in
/// physical-view memory, skipping `GetWriteWatch` and never holding [`JOURNAL`]
/// across [`guard`].
pub(crate) fn writes_guarded_only(start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let of = |j: &Journal| -> Vec<(usize, u64)> {
        j.written.range(first..last).map(|(&p, &w)| (p, w)).collect()
    };
    if published(start, end) {
        crate::profiler::add(crate::profiler::Metric::WatchViewSkipped, 1);
        let j = journal();
        return Some((next_asking(), of(&j)));
    }
    let _range = Asking::hold(first, last);
    if published(start, end) {
        crate::profiler::add(crate::profiler::Metric::WatchViewSkipped, 1);
        let j = journal();
        return Some((next_asking(), of(&j)));
    }
    crate::profiler::add(crate::profiler::Metric::WatchViewSkipped, 1);
    #[cfg(feature = "diagnostics")]
    let guarding = std::time::Instant::now();
    let written = guard(first * PAGE, last * PAGE);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::GuardUs, guarding.elapsed().as_micros() as u64);
    let guarded = written?;
    if guarded.is_empty() {
        let j = journal();
        return Some((next_asking(), of(&j)));
    }
    let answer = {
        let mut j = journal_mut();
        let now = next_asking();
        for &page in &guarded {
            j.note(page, WHOLE, now);
        }
        (now, of(&j))
    };
    if light() {
        publish(&guarded);
    }
    Some(answer)
}

/// Zero-allocation fast-path: returns `true` if `[start, end)` is covered by
/// [`PUBLISHED`] bits or the current submission's `ahead` query and every page
/// in `[start, end)` is already up to date in `copied` / `ranged`. Returns
/// `false` if the kernel or guards must be queried or any page is stale.
pub(crate) fn nothing_new(
    start: usize,
    end: usize,
    base: usize,
    copied: &[u64],
    ranged: u64,
) -> bool {
    if start >= end {
        return true;
    }
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    // Check atomic bits before acquiring the shared journal lock, as in `writes_kind`.
    let known = published(start, end);
    let j = journal();
    if !known && !covered(&j.ahead, first, last) {
        return false;
    }
    let Some(taken) = first
        .checked_sub(base)
        .zip(last.checked_sub(base))
        .and_then(|(from, to)| copied.get(from..to))
    else {
        return false;
    };
    (ranged != 0 || taken.iter().all(|&at| at != 0))
        && j.written
            .range(first..last)
            .all(|(&page, &write)| write <= taken[page - first].max(ranged))
}

/// A title-memory range whose changed pages another subsystem needs to read
/// (e.g. raw CPU copies of descriptor records into placed shader-visible heaps).
pub(crate) struct Tracked {
    start: usize,
    end: usize,
    seen: Mutex<crate::turbo::FastMap<usize, u64>>,
}

/// Tracks a runtime GPU-memory range, including physical-page views when
/// `views` is true. Other process memory is not tracked.
pub(crate) fn track(start: usize, len: usize, views: bool) -> Option<Tracked> {
    let end = start.checked_add(len)?;
    if len == 0 || writes(start, end, views).is_none() {
        return None;
    }
    Some(Tracked {
        start,
        end,
        seen: Mutex::default(),
    })
}

impl Tracked {
    /// Takes changed pages of `[from, to)`, cut to the tracked range and
    /// narrowed to dirty 4 KiB sub-pages where known. A partial page stays
    /// changed so a later take can read its other bytes.
    pub(crate) fn take(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from >= to {
            return Vec::new();
        }
        let Some((_, pages)) = writes(from, to, true) else {
            return Vec::new();
        };
        let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        let mut new: Vec<(usize, u64)> = Vec::new();
        for (page, write) in pages {
            let last = seen.get(&page).copied();
            if last.is_some_and(|last| last >= write)
                || (page * PAGE).max(from) >= ((page + 1) * PAGE).min(to)
            {
                continue;
            }
            if (page * PAGE).max(self.start) >= from && ((page + 1) * PAGE).min(self.end) <= to {
                seen.insert(page, write);
            }
            new.push((page, last.unwrap_or(0)));
        }
        drop(seen);
        let parts = if take_parts_on() {
            parts_written(&new)
        } else {
            vec![WHOLE; new.len()]
        };
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for (&(page, last), &part_mask) in new.iter().zip(&parts) {
            let mut mask = if last == 0 { WHOLE } else { part_mask };
            while mask != 0 {
                let first = mask.trailing_zeros() as usize;
                let past = first + (!(mask >> first)).trailing_zeros() as usize;
                mask &= if past >= PARTS { 0 } else { u16::MAX << past };
                let start = (page * PAGE + first * KERNEL_PAGE).max(from);
                let end = (page * PAGE + past.min(PARTS) * KERNEL_PAGE).min(to);
                if start >= end {
                    continue;
                }
                match ranges.last_mut() {
                    Some((_, tail)) if *tail == start => *tail = end,
                    _ => ranges.push((start, end)),
                }
            }
        }
        ranges
    }
}

/// Guarded blocks of view memory.
const BLOCK: usize = PAGE;

/// Whether the light refresh path is active (`VICTORY_LIGHT_REFRESH=0` disables):
/// lock-free [`PUBLISHED`] atomic bitsets for clean guarded views, zero-alloc
/// [`nothing_new`], and `Shadow::ranged` boundary-page tracking. Default ON.
pub(crate) fn light() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIGHT_REFRESH").is_none_or(|v| v != "0"))
}

/// Lock-free atomic bitset over 64 KiB blocks of the 128 TiB user address space,
/// allocated lazily in 4 GiB pieces and never freed.
struct Bits([AtomicPtr<BitsPiece>; Bits::PIECES]);

/// Bits for 4 GiB (65,536 64 KiB blocks = 1,024 `u64` words).
type BitsPiece = [AtomicU64; Bits::WORDS];

impl Bits {
    const WORDS: usize = 1 << 10;
    /// 128 TiB user VA space.
    const PIECES: usize = 1 << 15;

    const fn new() -> Bits {
        Bits([const { AtomicPtr::new(std::ptr::null_mut()) }; Bits::PIECES])
    }

    fn piece(&self, word: usize) -> Option<&BitsPiece> {
        let piece = self.0.get(word / Bits::WORDS)?.load(Ordering::Acquire);
        // SAFETY: null or a lazily boxed piece from `set`, which is never freed.
        unsafe { piece.as_ref() }
    }

    fn set(&self, block: usize) {
        let word = block / 64;
        let Some(place) = self.0.get(word / Bits::WORDS) else {
            return;
        };
        if place.load(Ordering::Acquire).is_null() {
            let piece: Box<BitsPiece> = Box::new([const { AtomicU64::new(0) }; Bits::WORDS]);
            let piece = Box::into_raw(piece);
            if place
                .compare_exchange(std::ptr::null_mut(), piece, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
                // SAFETY: just allocated and lost the race to another thread.
                drop(unsafe { Box::from_raw(piece) });
            }
        }
        if let Some(piece) = self.piece(word) {
            piece[word % Bits::WORDS].fetch_or(1u64 << (block % 64), Ordering::SeqCst);
        }
    }

    fn clear(&self, block: usize) {
        let word = block / 64;
        if let Some(piece) = self.piece(word) {
            // Ahead of restoring write protection so no reader sees a stale bit.
            piece[word % Bits::WORDS].fetch_and(!(1u64 << (block % 64)), Ordering::SeqCst);
        }
    }

    /// Whether any bit in `[first, last)` is set.
    fn any(&self, first: usize, last: usize) -> bool {
        let mut block = first;
        while block < last {
            let word = block / 64;
            let until = (word + 1).saturating_mul(64).min(last);
            let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
            match self.piece(word) {
                Some(piece) => {
                    if piece[word % Bits::WORDS].load(Ordering::SeqCst) & mask != 0 {
                        return true;
                    }
                    block = until;
                }
                None => {
                    let next = (word / Bits::WORDS)
                        .saturating_add(1)
                        .saturating_mul(Bits::WORDS * 64);
                    if next <= block {
                        break;
                    }
                    block = next;
                }
            }
        }
        false
    }

    /// Whether all bits in `[first, last)` are set (`false` when empty).
    fn all(&self, first: usize, last: usize) -> bool {
        let mut block = first;
        while block < last {
            let word = block / 64;
            let until = (word + 1).saturating_mul(64).min(last);
            let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
            let Some(piece) = self.piece(word) else {
                return false;
            };
            if piece[word % Bits::WORDS].load(Ordering::Acquire) & mask != mask {
                return false;
            }
            block = until;
        }
        first < last
    }
}

/// Guarded read-only blocks that are clean and whose prior writes are already
/// recorded in [`JOURNAL`]. Set under [`GUARDS`] only AFTER [`JOURNAL`] notes
/// the asking; cleared under [`GUARDS`] BEFORE restoring `PAGE_READWRITE`.
static PUBLISHED: Bits = Bits::new();

/// Blocks that are (or are about to be) read-only by our hand. Set under
/// [`GUARDS`] before `VirtualProtect(PAGE_READONLY)`; cleared after restoring
/// `PAGE_READWRITE`.
static PROTECTED: Bits = Bits::new();

/// Publishes blocks from `pages` that remain clean under [`GUARDS`] after their
/// writes have been recorded in [`JOURNAL`].
fn publish(pages: &[usize]) {
    let g = guards();
    for &page in pages {
        if g.clean.contains(page) {
            PUBLISHED.set(page);
        }
    }
}

/// Whether all blocks of `[start, end)` are published clean guarded view blocks.
fn published(start: usize, end: usize) -> bool {
    if !light() || start >= end {
        return false;
    }
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    PUBLISHED.all(first, last)
}

/// Whether any block of `[start, end)` is currently guarded read-only view memory.
#[cfg(feature = "diagnostics")]
pub(crate) fn guarded(start: usize, end: usize) -> bool {
    if start >= end {
        return false;
    }
    PROTECTED.any(start / BLOCK, end.div_ceil(BLOCK))
}

/// Views of one physical page past which its views are not guarded together
/// (e.g. a dummy zero page mapped in hundreds of places).
pub(crate) const MANY_VIEWS: usize = 64;

/// Whether all virtual views of a guarded physical page are guarded together
/// (`VICTORY_VIEW_GUARD=0` disables cross-view guarding).
fn view_guard() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_GUARD").is_none_or(|v| v != "0"))
}

/// Compact 1-bit-per-block set grouped in 4 GiB (1024-word) chunks for O(words)
/// range queries over large view heaps under [`GUARDS`].
struct Blocks(BTreeMap<usize, Box<[u64; Blocks::WORDS]>>);

impl Blocks {
    const WORDS: usize = 1 << 10;
    const IN_PIECE: usize = Blocks::WORDS * 64;

    const fn new() -> Blocks {
        Blocks(BTreeMap::new())
    }

    fn word(&self, word: usize) -> u64 {
        self.0
            .get(&(word / Blocks::WORDS))
            .map_or(0, |piece| piece[word % Blocks::WORDS])
    }

    fn contains(&self, block: usize) -> bool {
        (self.word(block / 64) >> (block % 64)) & 1 != 0
    }

    fn insert(&mut self, block: usize) -> bool {
        let piece = self
            .0
            .entry(block / Blocks::IN_PIECE)
            .or_insert_with(|| Box::new([0; Blocks::WORDS]));
        let word = &mut piece[(block % Blocks::IN_PIECE) / 64];
        let was = *word;
        *word |= 1u64 << (block % 64);
        was != *word
    }

    fn remove(&mut self, block: usize) -> bool {
        let Some(piece) = self.0.get_mut(&(block / Blocks::IN_PIECE)) else {
            return false;
        };
        let word = &mut piece[(block % Blocks::IN_PIECE) / 64];
        let was = *word;
        *word &= !(1u64 << (block % 64));
        was != *word
    }

    fn insert_all(&mut self, blocks: std::ops::Range<usize>) {
        for block in blocks {
            self.insert(block);
        }
    }

    fn any(&self, first: usize, last: usize) -> bool {
        self.range(first..last).next().is_some()
    }

    fn all(&self, first: usize, last: usize) -> bool {
        if first >= last {
            return true;
        }
        for word in first / 64..last.div_ceil(64) {
            let mask = in_word(word * 64, first, last);
            if self.word(word) & mask != mask {
                return false;
            }
        }
        true
    }

    fn range(&self, range: impl RangeBounds<usize>) -> impl Iterator<Item = usize> + '_ {
        let first = match range.start_bound() {
            Bound::Included(&first) => first,
            Bound::Excluded(&before) => before.saturating_add(1),
            Bound::Unbounded => 0,
        };
        let last = match range.end_bound() {
            Bound::Included(&last) => last.saturating_add(1),
            Bound::Excluded(&last) => last,
            Bound::Unbounded => usize::MAX,
        }
        .max(first);
        self.0
            .range(first / Blocks::IN_PIECE..=last / Blocks::IN_PIECE)
            .flat_map(move |(&piece, words)| {
                let base = piece * Blocks::IN_PIECE;
                let end = base.saturating_add(Blocks::IN_PIECE);
                let from = first.max(base) - base;
                let to = last.min(end).saturating_sub(base);
                let slice = if from < to {
                    &words[from / 64..to.div_ceil(64)]
                } else {
                    &[][..]
                };
                slice.iter().enumerate().flat_map(move |(k, &bits)| {
                    let at = (from / 64 + k) * 64;
                    BitsOf(bits & in_word(at, from, to)).map(move |bit| base + at + bit)
                })
            })
    }
}

/// Mask of the 64 blocks starting at `at` that fall within `[from, to)`.
fn in_word(at: usize, from: usize, to: usize) -> u64 {
    let low = from.saturating_sub(at).min(64);
    let high = to.saturating_sub(at).min(64);
    if low >= high {
        return 0;
    }
    (u64::MAX >> (64 - (high - low))) << low
}

struct BitsOf(u64);

impl Iterator for BitsOf {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        if self.0 == 0 {
            return None;
        }
        let bit = self.0.trailing_zeros() as usize;
        self.0 &= self.0 - 1;
        Some(bit)
    }
}

struct Guards {
    /// Blocks we made read-only.
    protected: Blocks,
    /// Of those, the ones not written since a copy took them.
    clean: Blocks,
    /// Guarded blocks whose physical page has other virtual views guarded alongside.
    aliased: Blocks,
    /// Blocks already copied as zeros. While they remain wholly uncommitted,
    /// the copy can skip hundreds of MB of failing kernel reads per world frame.
    absent: Blocks,
    /// Formerly absent holes later filled by non-view memory (not ours to guard).
    foreign: BTreeSet<usize>,
}

static GUARDS: Mutex<Guards> = Mutex::new(Guards {
    protected: Blocks::new(),
    clean: Blocks::new(),
    aliased: Blocks::new(),
    absent: Blocks::new(),
    foreign: BTreeSet::new(),
});

fn guards() -> std::sync::MutexGuard<'static, Guards> {
    GUARDS.lock().unwrap_or_else(|e| e.into_inner())
}

/// For view memory: the pages of `[start, end)`'s blocks written since
/// they were last guarded (all of a block's pages), guarding them again
/// before the caller copies them. `None` if the memory is not a view.
fn guard(start: usize, end: usize) -> Option<Vec<usize>> {
    // A range whose first block the guards hold already (read-only by our
    // hand, or noted absent) is a view: no question to Windows.
    // `VICTORY_GUARD_ASK=1` asks every time, as before.
    static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let skip_ask =
        !*ASK.get_or_init(|| std::env::var_os("VICTORY_GUARD_ASK").is_some_and(|v| v == "1"));
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    if first >= last {
        return Some(Vec::new());
    }
    let known = skip_ask
        && (PROTECTED.any(first, first + 1) || {
            let g = guards();
            g.protected.contains(first) || g.absent.contains(first)
        });
    if !known && !is_view(start, end) {
        return None;
    }
    if !install() {
        return None;
    }
    // Probe absent blocks outside `GUARDS` (caller holds `Asking` for this range).
    let unsure: Vec<usize> = {
        let g = guards();
        if g.clean.all(first, last) {
            // Nothing written, mapped or new since the range was last taken (zero alloc).
            return Some(Vec::new());
        }
        g.absent.range(first..last).collect()
    };
    let mut came: Vec<(usize, bool)> = Vec::new();
    let mut uncommitted_until = first;
    for block in unsure {
        if block >= uncommitted_until {
            uncommitted_until = uncommitted_end(block);
        }
        if block >= uncommitted_until {
            came.push((block, is_view(block * BLOCK, (block + 1) * BLOCK)));
        }
    }
    let mut g = guards();
    for &(block, view) in &came {
        if g.absent.remove(block) && !view {
            g.foreign.insert(block);
        }
    }
    let mut written = Vec::new();
    for word in first / 64..last.div_ceil(64) {
        let known_mask = g.clean.word(word) | g.absent.word(word);
        written.extend(
            BitsOf(!known_mask & in_word(word * 64, first, last)).map(|bit| word * 64 + bit),
        );
    }
    let mut run: Option<(usize, usize)> = None;
    for &block in &written {
        if let Some((from, to)) = run
            && to != block
        {
            protect(&mut g, from, to);
            run = None;
            // Yield `GUARDS` between runs so faulting title threads do not wait.
            drop(g);
            g = guards();
        }
        if g.protected.contains(block) {
            if let Some((from, to)) = run.take() {
                protect(&mut g, from, to);
            }
            if g.clean.contains(block) {
                continue;
            }
            // Written through the runtime or another view, still read-only:
            // cover any newly mapped alias views before marking clean again.
            if cover(&mut g, block, block + 1) {
                g.clean.insert(block);
            }
        } else if !g.foreign.contains(&block) {
            run = Some((run.map_or(block, |r| r.0), block + 1));
        } else if let Some((from, to)) = run.take() {
            protect(&mut g, from, to);
        }
    }
    if let Some((from, to)) = run {
        protect(&mut g, from, to);
    }
    Some(written)
}

/// Whether `[start, end)` is view memory. The title's views lie in
/// placeholders, mapped and unmapped block by block as it streams, so a
/// range can begin in a block that is not mapped right now: the first
/// pages of the range that are there decide. A range with nothing there
/// counts as a view (its blocks are noted absent, and looked at again when
/// the runtime maps them).
///
/// Looking at the first address only took such a range for "not a view":
/// its copy was marked not watched for good and copied whole at every
/// refresh, around its unmapped pages (run 54: 300 such ranges, 570 MB
/// copied a frame for them, 255 copies a frame reading around holes).
/// `VICTORY_GUARD_HOLES=0` looks at the first address only, as before.
fn is_view(start: usize, end: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    static HOLES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let holes = *HOLES.get_or_init(|| std::env::var_os("VICTORY_GUARD_HOLES").is_none_or(|v| v != "0"));
    let mut at = start;
    loop {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        if n == 0 {
            return false;
        }
        if info.Type == MEM_MAPPED {
            return true;
        }
        // Committed memory that is no view (the title's heaps, ours), or
        // the answer as it was before.
        if info.State == MEM_COMMIT || !holes {
            return false;
        }
        // A hole (a placeholder, or free): on to what follows it.
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if next <= at || next >= end {
            return true;
        }
        at = next;
    }
}

/// Makes blocks `[from, to)` read-only and notes them guarded and clean;
/// also protects every other virtual view of the same physical pages so writes
/// through alias views fault and invalidate this copy (`VICTORY_VIEW_GUARD`).
fn protect(g: &mut Guards, from: usize, to: usize) {
    protect_here(g, from, to);
    cover(g, from, to);
}

/// Protects every other virtual view of the physical pages in `[from, to)`
/// read-only. If an alias cannot be protected, removes `block` from `g.clean`
/// so future refreshes always re-read it. Returns whether all aliases were covered.
fn cover(g: &mut Guards, from: usize, to: usize) -> bool {
    let mut all = true;
    for (page, others) in elsewhere(from * BLOCK, (to - from) * BLOCK) {
        let block = page / BLOCK;
        if !g.protected.contains(block) {
            continue;
        }
        g.aliased.insert(block);
        let mut covered = true;
        for other in others {
            covered &= protect_alias(g, other / BLOCK);
        }
        if !covered {
            all = false;
            g.clean.remove(block);
            PUBLISHED.clear(block);
        }
    }
    all
}

/// Makes an alias view `block` read-only (without marking it clean, since no
/// host copy has yet taken bytes through this virtual address).
fn protect_alias(g: &mut Guards, block: usize) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    g.aliased.insert(block);
    if g.protected.contains(block) {
        return true;
    }
    // Set `PROTECTED` ahead of changing protection.
    PROTECTED.set(block);
    let mut old = 0;
    // SAFETY: title view memory; only its page protection changes.
    let done =
        unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READONLY, &mut old) } != 0;
    if done && matches!(old, PAGE_READWRITE | PAGE_READONLY) {
        g.protected.insert(block);
        return true;
    }
    if done {
        // Not read-write title data (e.g. code or title-protected): restore.
        // SAFETY: restoring previous protection on the same block.
        unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, old, &mut old) };
    }
    PROTECTED.clear(block);
    false
}

/// [`protect`] for one range, without covering other virtual views of its pages.
fn protect_here(g: &mut Guards, from: usize, to: usize) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    let set = |from: usize, to: usize| {
        let mut old = 0;
        // SAFETY: title view memory; only its protection changes.
        let mut done = unsafe {
            VirtualProtect(
                (from * BLOCK) as *const _,
                (to - from) * BLOCK,
                PAGE_READONLY,
                &mut old,
            ) != 0
        };
        if done && !matches!(old, PAGE_READWRITE | PAGE_READONLY) {
            // SAFETY: restoring previous protection on non-data memory.
            unsafe { VirtualProtect((from * BLOCK) as *const _, (to - from) * BLOCK, old, &mut old) };
            done = false;
        }
        done
    };
    let note = |g: &mut Guards, from: usize, to: usize| {
        g.protected.insert_all(from..to);
        g.clean.insert_all(from..to);
    };
    // Set `PROTECTED` ahead of `VirtualProtect(PAGE_READONLY)`.
    for block in from..to {
        PROTECTED.set(block);
    }
    if set(from, to) {
        note(g, from, to);
        return;
    }
    let mut uncommitted_until = from;
    for block in from..to {
        if block >= uncommitted_until && set(block, block + 1) {
            note(g, block, block + 1);
            continue;
        }
        PROTECTED.clear(block);
        if block >= uncommitted_until {
            uncommitted_until = uncommitted_end(block);
        }
        if block < uncommitted_until {
            g.absent.insert(block);
        }
    }
}

/// The end (exclusive) of the whole uncommitted blocks starting at `block`.
fn uncommitted_end(block: usize) -> usize {
    use windows_sys::Win32::System::Memory::{
        MEM_FREE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery((block * BLOCK) as *const _, &mut info, size_of_val(&info)) };
    if n != 0 && matches!(info.State, MEM_RESERVE | MEM_FREE) {
        (info.BaseAddress as usize).saturating_add(info.RegionSize) / BLOCK
    } else {
        block
    }
}

/// Gives write access back to the guarded blocks of `[start, end)` and
/// every other virtual view of the same physical pages, noting them written;
/// returns true if any block in `[start, end)` was guarded.
fn open(g: &mut Guards, start: usize, end: usize) -> bool {
    if start >= end {
        return false;
    }
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    if first >= last {
        return false;
    }
    let mut blocks: Vec<usize> = g.protected.range(first..last).collect();
    let here = !blocks.is_empty();
    let aliased: Vec<usize> = g.aliased.range(first..last).collect();
    for block in aliased {
        g.aliased.remove(block);
        for other in crate::inplace::pages_of(block * BLOCK) {
            let other = other / BLOCK;
            g.aliased.remove(other);
            if !(first..last).contains(&other) && g.protected.contains(other) {
                blocks.push(other);
            }
        }
    }
    unguard(g, &blocks);
    here
}

/// Restores read-write access on `blocks` after clearing their guard state and
/// [`PUBLISHED`] bits so no alias stays marked clean once the first block
/// becomes writable.
fn unguard(g: &mut Guards, blocks: &[usize]) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    for &block in blocks {
        g.protected.remove(block);
        g.clean.remove(block);
        g.aliased.remove(block);
        PUBLISHED.clear(block);
    }
    for &block in blocks {
        let mut old = 0;
        // SAFETY: a block we made read-only.
        unsafe {
            if VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old) != 0
                && !matches!(old, PAGE_READONLY | PAGE_READWRITE)
            {
                VirtualProtect((block * BLOCK) as *const _, BLOCK, old, &mut old);
            }
        }
        PROTECTED.clear(block);
    }
}

/// The runtime mapped a new writable view of `[offset, offset + len)` of
/// `section`: unguard any read-only views of the same physical pages so the
/// next check refreshes them and re-guards the newly mapped view (`cover`).
pub(crate) fn views_mapped(section: usize, offset: u64, len: usize) {
    if !view_guard() {
        return;
    }
    let ranges = crate::inplace::views_of_section(section, offset, len);
    if ranges.is_empty() {
        return;
    }
    if !ranges
        .iter()
        .any(|&(at, n)| n != 0 && PROTECTED.any(at / BLOCK, at.saturating_add(n).div_ceil(BLOCK)))
    {
        return;
    }
    let mut g = guards();
    let blocks: Vec<usize> = ranges
        .iter()
        .filter(|&&(_, n)| n != 0)
        .flat_map(|&(at, n)| {
            g.protected
                .range(at / BLOCK..at.saturating_add(n).div_ceil(BLOCK))
                .collect::<Vec<_>>()
        })
        .collect();
    if !blocks.is_empty() {
        unguard(&mut g, &blocks);
    }
}

/// Before our own write into title memory `[at, at + len)` through the
/// kernel (which does not fault into our handler): opens its guarded blocks.
/// The runtime calls it (as `kernel_will_write`) before the title's kernel
/// reads into its own memory.
pub fn writing(at: usize, len: usize) {
    crate::finals::written(at, len, false);
    // The length is the title's (`fread`'s size times count, saturated).
    if len != 0 {
        let end = at.saturating_add(len);
        if !light() || PROTECTED.any(at / BLOCK, end.div_ceil(BLOCK)) {
            open(&mut guards(), at, end);
        }
    }
    // A placed texture there changes with no descriptor written.
    crate::descriptor::host::remapped(at, len);
}

/// Held shared by a read of title memory in place, and alone by the runtime
/// while it changes what title memory shows.
///
/// The runtime does not change a mapping in one step. To unmap one page of
/// a view it unmaps the whole view and maps what stays again
/// (`xmem.rs` `unmap`), and a view it maps is a reservation until the next
/// call commits it (`map`, then `commit`). For that moment pages the title
/// never gave up are "reserved, never committed", and a thread reading
/// them in place takes an access violation: run 71 in `Layout::detile`,
/// run 74 in the hash before it, both under `Staging::refresh_now`, which
/// had asked whether the texture was all mapped and been told yes. Asking
/// cannot help; not changing the mapping while such a read is under way
/// does.
///
/// Only with `VICTORY_MAPPING_RANGES=0` ([`by_range`]); otherwise reads and
/// changes hold the bytes they touch ([`SPANS`]).
static MAPPING: std::sync::RwLock<()> = std::sync::RwLock::new(());

/// Whether a read in place and a change of mapping keep apart only when
/// their bytes meet ([`SPANS`]), not whatever memory each touches
/// ([`MAPPING`]); `VICTORY_MAPPING_RANGES=0` holds all of title memory for
/// each, as before. On by default.
///
/// With one lock over all of title memory each texture refresh waited for
/// every change of mapping anywhere, and each change for the refresh under
/// way. While the world streams in the title changes mappings 650-1,100
/// times a frame, many a page at a time (`XMemMapPhysicalPagesScatter`
/// maps each page on its own). With the one lock the refreshes waited 203
/// ms of an 801 ms frame for title memory to hold still; holding only the
/// bytes touched, 0 ms of a 486 ms frame (medians, a pair of runs).
pub(crate) fn by_range() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MAPPING_RANGES").is_none_or(|v| v != "0"))
}

/// Reads of title memory in place under way, and changes of its mapping,
/// by the bytes they touch ([`by_range`]).
struct Spans {
    /// To tell them apart.
    next: u64,
    /// Reads under way: number, start and end.
    reads: Vec<(u64, usize, usize)>,
    /// Changes: number, start, end, and whether under way (else waiting for
    /// the reads over its bytes to end; no read begins over them meanwhile,
    /// so that one read after another cannot keep a change waiting).
    changes: Vec<(u64, usize, usize, bool)>,
    /// Threads waiting on [`SPANS_LEFT`].
    waiting: usize,
}

static SPANS: Mutex<Spans> = Mutex::new(Spans {
    next: 0,
    reads: Vec::new(),
    changes: Vec::new(),
    waiting: 0,
});

/// Told when a read or a change ends while a thread waits.
static SPANS_LEFT: std::sync::Condvar = std::sync::Condvar::new();

fn spans() -> std::sync::MutexGuard<'static, Spans> {
    SPANS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Waits until a read or a change ends.
fn spans_wait(mut s: std::sync::MutexGuard<'static, Spans>) -> std::sync::MutexGuard<'static, Spans> {
    s.waiting += 1;
    let mut s = SPANS_LEFT.wait(s).unwrap_or_else(|e| e.into_inner());
    s.waiting -= 1;
    s
}

/// Whether `[a, b)` and `[c, d)` share a byte.
fn meet(a: usize, b: usize, c: usize, d: usize) -> bool {
    a < d && c < b
}

impl Spans {
    fn read(&mut self, at: usize, end: usize) -> Span {
        self.next += 1;
        self.reads.push((self.next, at, end));
        Span(self.next, false)
    }
}

/// A read's or a change's place in [`SPANS`] (its number, and whether a
/// change), given up when dropped.
struct Span(u64, bool);

impl Drop for Span {
    fn drop(&mut self) {
        let mut s = spans();
        if self.1 {
            s.changes.retain(|c| c.0 != self.0);
            finish_remap();
        } else if let Some(i) = s.reads.iter().position(|r| r.0 == self.0) {
            s.reads.swap_remove(i);
        }
        if s.waiting > 0 {
            SPANS_LEFT.notify_all();
        }
    }
}

/// What a read or a change of mapping holds: its bytes ([`by_range`]) or
/// the lock over all of title memory.
enum Held<G> {
    All(#[allow(dead_code)] G),
    Bytes(#[allow(dead_code)] Span),
}

/// Since the last frame-rate line: changes of title memory's mapping, the
/// microseconds they waited for reads in place, and those they were under
/// way.
pub(crate) static REMAPS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

static REMAP_GENERATION: AtomicU64 = AtomicU64::new(0);
static ACTIVE_REMAPS: AtomicU64 = AtomicU64::new(0);

/// Faults of title/copy threads that met an active mapping change and resumed
/// once it finished (`came_back`).
static MET: AtomicU64 = AtomicU64::new(0);

static INSTALLED: AtomicPtr<std::ffi::c_void> = AtomicPtr::new(std::ptr::null_mut());

#[inline]
fn changes() -> u64 {
    REMAP_GENERATION.load(Ordering::SeqCst)
}

fn change_done(at: usize) -> Option<u64> {
    let mut tries = 0u32;
    let mut started = None;
    loop {
        if ACTIVE_REMAPS.load(Ordering::SeqCst) == 0 {
            return Some(changes());
        }
        if by_range() {
            let s = spans();
            if !s.changes.iter().any(|c| c.3 && c.1 <= at && at < c.2) {
                return Some(changes());
            }
        }
        tries += 1;
        if tries < 100 {
            std::hint::spin_loop();
            continue;
        }
        if started
            .get_or_insert_with(std::time::Instant::now)
            .elapsed()
            .as_secs()
            >= 1
        {
            return None;
        }
        // SAFETY: yields to allow the remapping thread to finish.
        unsafe { windows_sys::Win32::System::Threading::Sleep(u32::from(tries > 200)) };
    }
}

fn again_after_change(at: usize, since: u64, mut f: impl FnMut() -> bool) -> bool {
    let mut since = since;
    for _ in 0..4 {
        let Some(now) = change_done(at) else {
            return false;
        };
        if now == since {
            return false;
        }
        since = now;
        if f() {
            return true;
        }
    }
    false
}

fn readable_view(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, PAGE_READONLY, PAGE_READWRITE,
        VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0
        && info.State == MEM_COMMIT
        && info.Type == MEM_MAPPED
        && matches!(info.Protect, PAGE_READONLY | PAGE_READWRITE)
}

/// A thread's access to `at` (`write`: write fault) faulted. If a mapping
/// change is under way, wait for it to finish and check whether the page
/// became accessible (`klbf-lab b636af6`).
fn came_back(at: usize, write: bool) -> bool {
    let there = || {
        if !write {
            return readable_view(at);
        }
        let mut g = guards();
        if open(&mut g, at, at.saturating_add(1)) {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::GuardFaults, 1);
        }
        writable(at)
    };
    let before = changes();
    if there() || again_after_change(at, before, there) {
        MET.fetch_add(1, Ordering::Relaxed);
        return true;
    }
    false
}

/// What the runtime holds while it changes what title memory shows
/// ([`title_memory_remapping`]).
pub struct Remapping {
    _held: Held<std::sync::RwLockWriteGuard<'static, ()>>,
    since: std::time::Instant,
}

impl Drop for Remapping {
    fn drop(&mut self) {
        if matches!(&self._held, Held::All(_)) {
            finish_remap();
        }
        REMAPS[2].fetch_add(self.since.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

fn finish_remap() {
    REMAP_GENERATION.fetch_add(1, Ordering::SeqCst);
    ACTIVE_REMAPS.fetch_sub(1, Ordering::SeqCst);
}

/// The runtime is about to map, unmap or move physical pages of title
/// memory `[at, at + len)`: until what it returns is dropped, no read of
/// those bytes in place is under way and none begins
/// ([`title_memory_reading`]). Taken around the whole change, the unmapping
/// and the mapping again, over all the bytes whose mapping it changes.
pub fn title_memory_remapping(at: usize, len: usize) -> Remapping {
    // Port of `klbf-lab b636af6`: install the VEH fault handler on every
    // mapping call (not only in `guard()`), so threads touching other pages
    // during unmap/remap wait for the mapping change instead of crashing with 0xc0000005.
    let _ = install();
    let started = std::time::Instant::now();
    let held = if by_range() {
        let end = at.saturating_add(len);
        let mut s = spans();
        s.next += 1;
        let id = s.next;
        s.changes.push((id, at, end, false));
        while s.reads.iter().any(|r| meet(r.1, r.2, at, end))
            || s.changes.iter().any(|c| c.3 && meet(c.1, c.2, at, end))
        {
            s = spans_wait(s);
        }
        if let Some(c) = s.changes.iter_mut().find(|c| c.0 == id) {
            c.3 = true;
        }
        ACTIVE_REMAPS.fetch_add(1, Ordering::SeqCst);
        Held::Bytes(Span(id, true))
    } else {
        let held = MAPPING.write().unwrap_or_else(|e| e.into_inner());
        ACTIVE_REMAPS.fetch_add(1, Ordering::SeqCst);
        Held::All(held)
    };
    REMAPS[0].fetch_add(1, Ordering::Relaxed);
    REMAPS[1].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
    Remapping {
        _held: held,
        since: std::time::Instant::now(),
    }
}

/// What a read of title memory in place holds ([`title_memory_reading`]).
pub struct Reading(#[allow(dead_code)] Held<std::sync::RwLockReadGuard<'static, ()>>);

/// For reading title memory `[at, at + len)` in place: until what it
/// returns is dropped, the runtime changes no mapping of those bytes, so
/// memory found mapped stays mapped. Not to be taken twice by one thread,
/// nor held across anything that maps title memory.
pub fn title_memory_reading(at: usize, len: usize) -> Reading {
    if !by_range() {
        return Reading(Held::All(MAPPING.read().unwrap_or_else(|e| e.into_inner())));
    }
    let end = at.saturating_add(len);
    let mut s = spans();
    while s.changes.iter().any(|c| meet(c.1, c.2, at, end)) {
        s = spans_wait(s);
    }
    Reading(Held::Bytes(s.read(at, end)))
}

/// [`title_memory_reading`] if it can be had at once: `None` while the
/// runtime changes a mapping of those bytes (or waits to), for a caller
/// that has another way to read and would rather not wait.
pub fn title_memory_reading_now(at: usize, len: usize) -> Option<Reading> {
    if !by_range() {
        return match MAPPING.try_read() {
            Ok(guard) => Some(Reading(Held::All(guard))),
            Err(std::sync::TryLockError::Poisoned(e)) => Some(Reading(Held::All(e.into_inner()))),
            Err(std::sync::TryLockError::WouldBlock) => None,
        };
    }
    let end = at.saturating_add(len);
    let mut s = spans();
    if s.changes.iter().any(|c| meet(c.1, c.2, at, end)) {
        return None;
    }
    Some(Reading(Held::Bytes(s.read(at, end))))
}

/// The runtime mapped or unmapped title memory `[at, at + len)`: what it
/// shows is new and read-write, so it is no longer guarded (nor known
/// unmapped).
pub fn title_memory_remapped(at: usize, len: usize) {
    crate::texback::remapped(at, len);
    // A placed texture there arrives, goes or changes with no descriptor
    // written.
    crate::descriptor::host::remapped(at, len);
    // The views the runtime told us of there are no longer what it shows.
    crate::inplace::views_gone(at, len);
    // And nothing stays in place over it.
    crate::inplace::title_memory_freeing(at, len);
    if len == 0 {
        return;
    }
    let mut g = guards();
    let end = at.saturating_add(len);
    let range = at / BLOCK..end.div_ceil(BLOCK);
    let absent: Vec<usize> = g.absent.range(range.clone()).collect();
    for block in absent {
        g.absent.remove(block);
    }
    let foreign: Vec<usize> = g.foreign.range(range.clone()).copied().collect();
    for block in foreign {
        g.foreign.remove(&block);
    }
    let aliased: Vec<usize> = g.aliased.range(range).collect();
    for block in aliased {
        g.aliased.remove(block);
    }
    // Restores read-write access if a concurrent refresh guarded a newly
    // mapped view ahead of this notification, and clears `PUBLISHED`/`PROTECTED`.
    open(&mut g, at, end);
}

/// What `VICTORY_PAGE_WRITES` asks to be done with a write the guards do not
/// see once its bytes are there ([`title_memory_written`]), as bits:
/// 1: guarded blocks under it are opened and count as written;
/// 2: placed textures picked by index that lie under it are made due again.
/// Default (`guards` / unset): bit 1 alone. `0`: count only. `1`: bits 1 & 2.
/// `slots`: bit 2 alone. `all`: everything.
pub(crate) fn page_writes() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_PAGE_WRITES").as_deref().map(str::trim) {
        Ok("0") => 0,
        Ok("1") => 3,
        Ok("slots") => 2,
        Ok("all") => 7,
        _ => 1,
    })
}

/// Since the start: writes into physical pages through the runtime's own views
/// that landed at addresses the title has mapped (runs, bytes, guarded blocks).
#[allow(dead_code)]
pub(crate) static WRITTEN: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The bytes of a write the guards do not see are in title memory `[at, at + len)`
/// (e.g. DirectStorage wrote into physical pages through an alias view, and `at`
/// is an address where the title has those pages mapped). Opens guarded blocks
/// under `[at, at + len)` and notifies `descriptor::host::page_written`.
pub fn title_memory_written(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    crate::finals::written(at, len, false);
    let mode = page_writes();
    let end = at.saturating_add(len);
    WRITTEN[0].fetch_add(1, Ordering::Relaxed);
    WRITTEN[1].fetch_add(len as u64, Ordering::Relaxed);
    {
        let mut g = guards();
        let guarded = g.protected.range(at / BLOCK..end.div_ceil(BLOCK)).count() as u64;
        WRITTEN[2].fetch_add(guarded, Ordering::Relaxed);
        if mode & 1 != 0 && guarded != 0 {
            open(&mut g, at, end);
        }
    }
    // A placed texture there changed with no descriptor written.
    crate::descriptor::host::page_written(at, len);
}

/// Registers the handler that takes writes to guarded blocks and waits out
/// transient remap gaps, once, ahead of `victory-loader`'s crash handler.
pub(crate) fn install() -> bool {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_write(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        const READ: usize = 0;
        const WRITE: usize = 1;
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || r.NumberParameters < 2 {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let kind = r.ExceptionInformation[0];
        let at = r.ExceptionInformation[1];
        if matches!(kind, READ | WRITE) && came_back(at, kind == WRITE) {
            EXCEPTION_CONTINUE_EXECUTION
        } else {
            EXCEPTION_CONTINUE_SEARCH
        }
    }
    static REGISTER: Mutex<()> = Mutex::new(());
    if !INSTALLED.load(Ordering::Acquire).is_null() {
        return true;
    }
    let _register = REGISTER.lock().unwrap_or_else(|e| e.into_inner());
    if !INSTALLED.load(Ordering::Acquire).is_null() {
        return true;
    }
    // SAFETY: the handler only touches our guard state and protections.
    let handle = unsafe { AddVectoredExceptionHandler(1, Some(on_write)) };
    if handle.is_null() {
        return false;
    }
    INSTALLED.store(handle, Ordering::Release);
    true
}

/// Whether `at` is committed read-write memory now.
fn writable(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READWRITE
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    #[test]
    fn written_pages_are_reported_to_every_asker() {
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(p, 0);
        let (start, end) = (p, p + 4 * PAGE);
        {
            let mut j = journal_mut();
            for pg in (start / PAGE)..end.div_ceil(PAGE) {
                j.written.remove(&pg);
                j.parts.remove(&pg);
            }
        }
        let (_, before) = writes(start, end, false).expect("watched");
        assert!(before.is_empty());
        // SAFETY: committed pages of ours.
        unsafe { ((p + PAGE + 8) as *mut u8).write(1) };
        let (now, after) = writes(start, end, false).expect("watched");
        assert_eq!(after, [(p / PAGE + 1, now)]);
        // Another asker after the kernel's bit was cleared still sees it.
        let (later, again) = writes(p + PAGE, p + 2 * PAGE, false).expect("watched");
        assert!(later > now);
        assert_eq!(again, [(p / PAGE + 1, now)]);
        let mut plain = vec![0u8; PAGE];
        assert!(
            writes(
                plain.as_mut_ptr() as usize,
                plain.as_ptr() as usize + PAGE,
                true
            )
            .is_none()
        );
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
        let mut j = journal_mut();
        for pg in (start / PAGE)..end.div_ceil(PAGE) {
            j.written.remove(&pg);
            j.parts.remove(&pg);
        }
    }

    /// A kernel read into a guarded view block fails; opened first, it
    /// lands and the block counts as written.
    #[test]
    fn kernel_reads_into_guarded_blocks_after_opening() {
        use std::io::{Read, Seek, Write};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK).Value as usize
        };
        assert_ne!(view, 0);
        assert!(guard(view, view + 2 * BLOCK).is_some()); // now read-only
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        // `ReadFile` inside: the kernel writes the view.
        let read = |file: &mut std::fs::File| {
            file.rewind().unwrap();
            // SAFETY: 13 bytes of our view, nothing else refers to them.
            let into = unsafe { std::slice::from_raw_parts_mut((view + 100) as *mut u8, 13) };
            file.read(into).is_ok_and(|n| n == 13)
        };
        assert!(
            !read(&mut file),
            "the kernel does not fault into our handler"
        );
        writing(view + 100, 13);
        assert!(read(&mut file));
        // SAFETY: the bytes just read.
        let landed = unsafe { std::slice::from_raw_parts((view + 100) as *const u8, 13) };
        assert_eq!(landed, b"from the disk");
        assert_eq!(
            guard(view, view + 2 * BLOCK),
            Some((view / PAGE..view / PAGE + 1).collect())
        );
        // SAFETY: our view.
        unsafe {
            UnmapViewOfFile(
                windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                },
            )
        };
        title_memory_remapped(view, 2 * BLOCK);
    }

    #[test]
    fn writes_in_partly_committed_view_blocks_are_reported() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
            SEC_RESERVE, UnmapViewOfFile,
        };

        const SIZE: usize = 3 * BLOCK;
        struct View(MEMORY_MAPPED_VIEW_ADDRESS);
        impl Drop for View {
            fn drop(&mut self) {
                title_memory_remapped(self.0.Value as usize, SIZE);
                // SAFETY: our view is still mapped.
                unsafe { UnmapViewOfFile(self.0) };
            }
        }
        // SAFETY: a new reserved pagefile section. The view holds its own
        // reference after we close the handle, including on assertion failure.
        let view = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_RESERVE,
                0,
                SIZE as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE);
            CloseHandle(section);
            assert!(!view.Value.is_null());
            View(view)
        };
        let start = view.0.Value as usize;
        let commit = |at: usize, len| {
            // SAFETY: these pages belong to our reserved view.
            let committed = unsafe { VirtualAlloc(at as _, len, MEM_COMMIT, PAGE_READWRITE) };
            assert_eq!(committed as usize, at);
        };
        let early = start + BLOCK + 3 * KERNEL_PAGE;
        let late = start + 2 * BLOCK + 3 * KERNEL_PAGE;
        commit(start, BLOCK);
        commit(early, KERNEL_PAGE);
        let refresh = || guard(start, start + SIZE).unwrap();
        assert_eq!(refresh(), [start / PAGE, early / PAGE, late / PAGE]);
        // The last block is still entirely reserved.
        assert!(!refresh().contains(&(late / PAGE)));

        commit(late, KERNEL_PAGE); // Ordinary commit, without a runtime mapping notification.
        for at in [early, late] {
            assert!(writable(at));
            // SAFETY: each address is inside its committed read-write page.
            unsafe { (at as *mut u8).write_volatile(1) };
        }
        assert_eq!(refresh(), [early / PAGE, late / PAGE]);
    }

    /// A range of view memory whose first block is not mapped is a view
    /// all the same: its blocks are reported once, then the ones written
    /// or mapped since.
    #[test]
    fn a_range_that_begins_in_an_unmapped_block_is_guarded() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of three; the middle block is mapped first.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (3 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        // Nothing mapped at all: a view with every block absent.
        assert!(is_view(p, p + 3 * BLOCK));
        let middle = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        // The range begins in the placeholder, its middle block is a view.
        assert!(is_view(p, p + 3 * BLOCK));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()), "nothing written since");
        // SAFETY: inside the mapped middle block.
        unsafe { ((p + BLOCK + 8) as *mut u8).write_volatile(1) };
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        let first = map(0);
        title_memory_remapped(p, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(0).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        // Memory of ours that is no view stays none.
        let mut local = [0u8; 16];
        let at = local.as_mut_ptr() as usize;
        assert!(!is_view(at, at + local.len()));
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), middle, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
        title_memory_remapped(p, 3 * BLOCK);
    }

    /// Blocks of a placeholder between views are reported once, then not
    /// again (they cannot be guarded) until the runtime maps them.
    #[test]
    fn unmapped_blocks_are_reported_once_until_mapped() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of two; block 0 shows the section's first block, as the
        // runtime maps physical pages.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let first = map(0);
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(
            guard(p, p + 3 * BLOCK),
            Some(Vec::new()),
            "nothing written since"
        );
        let second = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), second, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
        title_memory_remapped(p, 3 * BLOCK);
    }

    /// A write or mapping that runs past the end of the address space (a
    /// title's `fread` with a huge count) covers up to the end; the sum used
    /// to overflow. Up there no test has guarded blocks.
    #[test]
    fn ranges_past_the_address_space_end_do_not_overflow() {
        let top = usize::MAX - 16;
        writing(top, PAGE);
        title_memory_remapped(top, usize::MAX);
    }
}

#[cfg(test)]
mod mapping_tests {
    use super::{PAGE, by_range, covered, mapped_view_read, remember_ahead, title_memory_reading, title_memory_remapping};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, mpsc};
    use std::time::Duration;

    /// Addresses only these tests hold (nothing is read there).
    const HERE: usize = 0x7e00_0000_0000;

    #[test]
    fn ahead_queries_cover_adjacent_pages_but_leave_holes() {
        let mut ahead = Vec::new();
        remember_ahead(&mut ahead, 14, 18);
        remember_ahead(&mut ahead, 10, 12);
        assert!(!covered(&ahead, 11, 15));
        remember_ahead(&mut ahead, 12, 16);
        assert_eq!(ahead, [(10, 18)]);
        assert!(covered(&ahead, 11, 18));
        assert!(!covered(&ahead, 9, 12));
        assert!(!covered(&ahead, 17, 19));
    }

    #[test]
    fn watch_bypass_requires_complete_stable_view_coverage() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, PAGE_READWRITE, UnmapViewOfFile};

        // SAFETY: own a pagefile section and a view covering a single page.
        unsafe {
            let section = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, 0, PAGE as u32, std::ptr::null());
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGE);
            assert!(!view.Value.is_null());
            let start = view.Value as usize;
            crate::inplace::title_memory_view(start, PAGE, section as usize, 0);
            assert!(mapped_view_read(start, start + PAGE).is_some());
            assert!(mapped_view_read(start, start + 2 * PAGE).is_none());
            {
                let _remap = title_memory_remapping(start, PAGE);
                assert!(mapped_view_read(start, start + PAGE).is_none());
                super::title_memory_remapped(start, PAGE);
                assert_ne!(UnmapViewOfFile(view), 0);
            }
            assert!(mapped_view_read(start, start + PAGE).is_none());
            CloseHandle(section);
        }
    }

    /// A change of mapping waits for a read in place of its bytes that is
    /// under way, and such a read waits for the change.
    #[test]
    fn reads_in_place_and_remappings_wait_for_each_other() {
        // A reader holds; the change does not begin until it lets go.
        let changed = Arc::new(AtomicBool::new(false));
        let reading = title_memory_reading(HERE + PAGE / 2, PAGE);
        let (began, wait) = mpsc::channel();
        let change = {
            let changed = changed.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _changing = title_memory_remapping(HERE + PAGE, PAGE);
                changed.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!changed.load(Ordering::SeqCst), "the mapping changed under a read in place");
        drop(reading);
        change.join().unwrap();
        assert!(changed.load(Ordering::SeqCst));
        // A change holds; the read does not begin until it is done.
        let read = Arc::new(AtomicBool::new(false));
        let changing = title_memory_remapping(HERE, 2 * PAGE);
        let (began, wait) = mpsc::channel();
        let reader = {
            let read = read.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _reading = title_memory_reading(HERE + PAGE + 16, 16);
                read.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!read.load(Ordering::SeqCst), "a read in place began during a change of mapping");
        drop(changing);
        reader.join().unwrap();
        assert!(read.load(Ordering::SeqCst));
    }

    /// Reads and changes whose bytes do not meet do not wait for each other,
    /// and a change waiting for a read keeps new reads of its bytes out (but
    /// not of others).
    #[test]
    fn reads_and_remappings_of_other_bytes_go_on() {
        if !by_range() {
            return; // VICTORY_MAPPING_RANGES=0: one lock over all of it
        }
        let at = HERE + 16 * PAGE;
        let reading = title_memory_reading(at, PAGE);
        // Another page changes while the read is under way, and another
        // read goes on while that change is.
        let (done, finished) = mpsc::channel();
        std::thread::spawn(move || {
            let changing = title_memory_remapping(at + PAGE, PAGE);
            let (read, was_read) = mpsc::channel();
            std::thread::spawn(move || {
                let _reading = title_memory_reading(at + 2 * PAGE, PAGE);
                read.send(()).unwrap();
            });
            let other = was_read.recv_timeout(Duration::from_secs(10)).is_ok();
            drop(changing);
            done.send(other).unwrap();
        });
        assert_eq!(finished.recv_timeout(Duration::from_secs(10)), Ok(true), "kept apart though their bytes do not meet");
        // A change of the read's page waits, and keeps a new read of its
        // bytes out meanwhile; a read elsewhere is not kept out.
        let changed = Arc::new(AtomicBool::new(false));
        let change = {
            let changed = changed.clone();
            std::thread::spawn(move || {
                let _changing = title_memory_remapping(at, PAGE);
                changed.store(true, Ordering::SeqCst);
            })
        };
        while !super::spans().changes.iter().any(|c| c.1 == at) {
            std::thread::yield_now();
        }
        assert!(super::title_memory_reading_now(at + 8, 8).is_none(), "a read began over a change that waits");
        assert!(super::title_memory_reading_now(at + 3 * PAGE, 8).is_some());
        std::thread::sleep(Duration::from_millis(50));
        assert!(!changed.load(Ordering::SeqCst), "the mapping changed under a read in place");
        drop(reading);
        change.join().unwrap();
        assert!(changed.load(Ordering::SeqCst));
    }

    #[test]
    fn remapping_installs_veh_idempotently_and_survives_concurrent_remap_gap() {
        use std::sync::atomic::Ordering;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE,
            MapViewOfFile, PAGE_NOACCESS, PAGE_READWRITE, UnmapViewOfFile, VirtualAlloc,
            VirtualFree, VirtualProtect,
        };

        // `title_memory_remapping` must install the VEH handler idempotently.
        let _r0 = title_memory_remapping(HERE + 32 * PAGE, PAGE);
        assert!(!super::INSTALLED.load(Ordering::Acquire).is_null());
        drop(_r0);
        let _r1 = title_memory_remapping(HERE + 32 * PAGE, PAGE);
        assert!(!super::INSTALLED.load(Ordering::Acquire).is_null());
        drop(_r1);

        // Concurrent remap gap on a mapped view: a reader thread faults while
        // `PAGE_NOACCESS` is briefly set under `Remapping`, waits out `came_back`,
        // and succeeds once the mapping is restored.
        let section = unsafe {
            CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                PAGE as u32,
                std::ptr::null(),
            )
        };
        assert!(!section.is_null());
        let view = unsafe { MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGE) };
        let at = view.Value as usize;
        assert_ne!(at, 0);
        unsafe { (at as *mut u32).write_volatile(0x1234_5678) };

        let unrelated = by_range().then(|| title_memory_remapping(HERE + 64 * PAGE, PAGE));
        let mut old = 0u32;
        let remapping = title_memory_remapping(at, PAGE);
        // Simulate unmap/remap gap where the view is temporarily unreadable.
        assert_ne!(
            unsafe { VirtualProtect(at as *const _, PAGE, PAGE_NOACCESS, &mut old) },
            0
        );
        let (tx, rx) = mpsc::channel();
        let reader = std::thread::spawn(move || {
            tx.send(()).unwrap();
            // SAFETY: VEH `came_back` waits for `remapping` to finish and restores access.
            unsafe { (at as *const u32).read_volatile() }
        });
        rx.recv().unwrap();
        std::thread::sleep(Duration::from_millis(30));
        assert_ne!(
            unsafe { VirtualProtect(at as *const _, PAGE, PAGE_READWRITE, &mut old) },
            0
        );
        drop(remapping);
        assert_eq!(reader.join().unwrap(), 0x1234_5678);
        drop(unrelated);

        unsafe {
            UnmapViewOfFile(view);
            windows_sys::Win32::Foundation::CloseHandle(section);
        }

        // Also ensure private allocation write faults under `Remapping` wait cleanly.
        let priv_ptr = unsafe {
            VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_NOACCESS)
        } as usize;
        assert_ne!(priv_ptr, 0);
        let remapping = title_memory_remapping(priv_ptr, PAGE);
        let (tx, rx) = mpsc::channel();
        let writer = std::thread::spawn(move || {
            tx.send(()).unwrap();
            unsafe { (priv_ptr as *mut u32).write_volatile(0xCAFE_BABE) };
            unsafe { (priv_ptr as *const u32).read_volatile() }
        });
        rx.recv().unwrap();
        std::thread::sleep(Duration::from_millis(30));
        assert_ne!(
            unsafe { VirtualProtect(priv_ptr as *const _, PAGE, PAGE_READWRITE, &mut old) },
            0
        );
        drop(remapping);
        assert_eq!(writer.join().unwrap(), 0xCAFE_BABE);
        unsafe { VirtualFree(priv_ptr as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn view_guard_aliased_and_protect_alias_remain_intact_under_veh() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, PAGE_READWRITE, UnmapViewOfFile,
        };

        super::install();
        let section = unsafe {
            CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                PAGE as u32,
                std::ptr::null(),
            )
        };
        assert!(!section.is_null());
        let view_a = unsafe { MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGE) };
        let view_b = unsafe { MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGE) };
        let a = view_a.Value as usize;
        let b = view_b.Value as usize;
        assert_ne!(a, 0);
        assert_ne!(b, 0);
        let block_a = a / super::BLOCK;
        let block_b = b / super::BLOCK;
        assert_ne!(block_a, block_b);

        // Guard block A and explicitly mark+protect alias block B via `protect_alias`.
        assert!(super::guard(a, a + PAGE).is_some());
        {
            let mut g = super::guards();
            g.aliased.insert(block_a);
            assert!(super::protect_alias(&mut g, block_b));
            assert!(g.protected.contains(block_a));
            assert!(g.protected.contains(block_b));
            assert!(g.aliased.contains(block_a));
            assert!(g.aliased.contains(block_b));
        }

        // Writing to alias B faults into VEH `on_write` -> `open(&mut g, b, b + 1)`
        // must unguard block B and keep `Guards` consistent without deadlocking or crashing.
        unsafe { (b as *mut u32).write_volatile(0xDEAD_BEEF) };
        assert_eq!(unsafe { (a as *const u32).read_volatile() }, 0xDEAD_BEEF);
        {
            let g = super::guards();
            assert!(!g.protected.contains(block_b));
            assert!(!g.aliased.contains(block_b));
        }

        // Cleanup any remaining guard state on block A.
        super::title_memory_remapped(a, PAGE);
        super::title_memory_remapped(b, PAGE);
        unsafe {
            UnmapViewOfFile(view_a);
            UnmapViewOfFile(view_b);
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }

    #[test]
    fn page_parts_track_4kib_subpages_and_tracked_take_slices_4kib() {
        use super::{Journal, KERNEL_PAGE, PARTS, WHOLE, parts_written, track, writes};
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;

        // Pure Journal::note / parts_since state machine including bit-15 boundary & WHOLE reset.
        let mut j = Journal {
            written: std::collections::BTreeMap::new(),
            parts: std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new()),
            ahead: Vec::new(),
            ahead_asked: 0,
            kept: false,
        };
        assert_eq!(j.note(7, 1u16 << 1, 10), 0);
        assert_eq!(j.note(7, 1u16 << 15, 20), 10);
        assert_eq!(j.parts_since(7, 0), (1u16 << 1) | (1u16 << 15));
        assert_eq!(j.parts_since(7, 10), 1u16 << 15);
        assert_eq!(j.parts_since(7, 20), 0);
        assert_eq!(j.note(7, WHOLE, 30), 20);
        assert_eq!(j.parts_since(7, 20), WHOLE);
        assert_eq!(j.note(7, 1u16 << 3, 40), 30);
        assert_eq!(j.parts_since(7, 30), 1u16 << 3);
        assert_eq!(j.parts_since(7, 25), WHOLE);
        assert_eq!(PARTS, 16);

        // Live kernel GetWriteWatch 4 KiB tracking + Tracked::take 4 KiB slicing.
        // SAFETY: own a write-watched 64 KiB page for this test.
        let ptr = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(ptr, 0);
        let page = ptr / PAGE;
        let tracked = track(ptr, PAGE, false).expect("write-watched page should track");
        // First write & take seeds `tracked.seen` with the initial full-page baseline.
        // SAFETY: offset 0 lies within the allocated 64 KiB page.
        unsafe { (ptr as *mut u8).write_volatile(0x01) };
        assert_eq!(tracked.take(ptr, ptr + PAGE), [(ptr, ptr + PAGE)]);
        let (t0, _) = writes(ptr, ptr + PAGE, false).unwrap();

        // Write 4 KiB part 2 and part 15 only.
        // SAFETY: offsets lie within the allocated 64 KiB page.
        unsafe {
            ((ptr + 2 * KERNEL_PAGE + 16) as *mut u8).write_volatile(0xA1);
            ((ptr + 15 * KERNEL_PAGE + 32) as *mut u8).write_volatile(0xB2);
        }
        let (t1, found) = writes(ptr, ptr + PAGE, false).unwrap();
        assert!(t1 > t0);
        assert!(found.iter().any(|&(p, w)| p == page && w == t1));
        assert_eq!(parts_written(&[(page, t0)]), [(1u16 << 2) | (1u16 << 15)]);

        // `Tracked::take` returns only the two dirty 4 KiB slices, not all 64 KiB.
        assert_eq!(
            tracked.take(ptr, ptr + PAGE),
            [
                (ptr + 2 * KERNEL_PAGE, ptr + 3 * KERNEL_PAGE),
                (ptr + 15 * KERNEL_PAGE, ptr + 16 * KERNEL_PAGE),
            ]
        );

        // Write part 7 only: `parts_written` since `t1` reports only bit 7.
        // SAFETY: offset lies within the allocated 64 KiB page.
        unsafe { ((ptr + 7 * KERNEL_PAGE) as *mut u8).write_volatile(0xC3) };
        let (t2, _) = writes(ptr, ptr + PAGE, false).unwrap();
        assert!(t2 > t1);
        assert_eq!(parts_written(&[(page, t1)]), [1u16 << 7]);
        assert_eq!(
            tracked.take(ptr, ptr + PAGE),
            [(ptr + 7 * KERNEL_PAGE, ptr + 8 * KERNEL_PAGE)]
        );

        // SAFETY: releasing the allocation owned by this test.
        unsafe { VirtualFree(ptr as *mut _, 0, MEM_RELEASE) };
        let mut j = crate::watch::journal_mut();
        for pg in (ptr / PAGE)..(ptr + PAGE).div_ceil(PAGE) {
            j.written.remove(&pg);
            j.parts.remove(&pg);
        }
    }

    #[test]
    fn bits_published_nothing_new_and_title_memory_written_stay_coherent() {
        use super::{
            BLOCK, Bits, Blocks, nothing_new, published, title_memory_written, writes_guarded_only,
            writes_kind,
        };
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, PAGE_READWRITE, UnmapViewOfFile,
        };

        // Bits & Blocks boundary and overflow safety.
        let bits = Bits::new();
        assert!(!bits.any(0, 0));
        assert!(!bits.all(0, 0));
        assert!(!bits.any(usize::MAX - 2, usize::MAX));
        assert!(!bits.all(usize::MAX - 2, usize::MAX));
        for b in [63usize, 64, 65, 65535, 65536] {
            bits.set(b);
        }
        assert!(bits.all(63, 66));
        assert!(!bits.all(62, 66));
        assert!(bits.all(65535, 65537));
        bits.clear(64);
        assert!(!bits.all(63, 66));
        assert!(bits.any(63, 66));

        let mut blocks = Blocks::new();
        blocks.insert_all(62..66);
        assert!(blocks.all(62, 66));
        assert!(!blocks.all(61, 66));
        blocks.remove(64);
        assert_eq!(blocks.range(60..70).collect::<Vec<_>>(), [62, 63, 65]);

        // Live mapped view: publish -> lock-free nothing_new -> title_memory_written invalidates.
        // SAFETY: own a 2-block pagefile view for this test.
        let section = unsafe {
            CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            )
        };
        assert!(!section.is_null());
        let view = unsafe { MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK) };
        let at = view.Value as usize;
        assert_ne!(at, 0);

        let (t0, _, kind) = writes_kind(at, at + 2 * BLOCK, true).unwrap();
        assert_eq!(kind, super::WatchKind::Guard);
        assert!(published(at, at + 2 * BLOCK));
        assert!(nothing_new(at, at + 2 * BLOCK, at / PAGE, &[t0, t0], 0));
        assert!(!nothing_new(at, at + 2 * BLOCK, at / PAGE, &[t0, 0], 0));
        assert!(nothing_new(at, at + 2 * BLOCK, at / PAGE, &[0, 0], t0));

        // Batch 1 `title_memory_written` opens guarded blocks and clears PUBLISHED.
        title_memory_written(at, BLOCK);
        assert!(!published(at, at + BLOCK));
        assert!(published(at + BLOCK, at + 2 * BLOCK));
        assert!(!nothing_new(at, at + BLOCK, at / PAGE, &[t0, t0], 0));

        // Next guarded-only query observes the write and re-publishes.
        let (t1, pages) = writes_guarded_only(at, at + 2 * BLOCK).unwrap();
        assert!(t1 > t0);
        assert!(pages.iter().any(|&(p, w)| p == at / PAGE && w == t1));
        assert!(published(at, at + 2 * BLOCK));

        super::title_memory_remapped(at, 2 * BLOCK);
        assert!(!published(at, at + 2 * BLOCK));
        // SAFETY: releasing the test's own mapping and section.
        unsafe {
            UnmapViewOfFile(view);
            CloseHandle(section);
        }
    }
}
