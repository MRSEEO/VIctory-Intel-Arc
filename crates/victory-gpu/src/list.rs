//! Command allocators and command lists.
//!
//! The title's inlined code writes packets into a list only while its put
//! pointer is below a limit, and calls the list's method otherwise. Our
//! lists keep the pointer and every limit at zero, so every command reaches
//! the table as a call.
//!
//! Each list records onto a host command list as its methods are called
//! (decision 0007); draw state lives in `crate::draw`. Methods not
//! written yet log once with their caller, so a run lists what to do next.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::mem::offset_of;

use crate::object::{
    self, ALLOCATOR, E_INVALIDARG, HRESULT, Iid, LIST, Object, S_OK, Table, This, guid,
};
use crate::queue::Written;
use crate::resource::PAGEABLE_IIDS;

const ALLOCATOR_IIDS: [Iid; 4] = [
    guid(
        0x6102dee4,
        0xaf59,
        0x4b09,
        [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// The list interfaces up to `ID3D12GraphicsCommandList6` (the table has
/// all their slots): those whose ids are the same as on PC, the console's
/// own List5 and List6 (the title asks for List6), then the
/// device child's.
const LIST_IIDS: [Iid; 10] = [
    guid(
        0x7116d91c,
        0xe7e4,
        0x47ce,
        [0xb8, 0xc6, 0xec, 0x81, 0x68, 0xf4, 0x37, 0xe5],
    ),
    guid(
        0x5b160d0f,
        0xac1b,
        0x4185,
        [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
    ),
    guid(
        0x553103fb,
        0x1fe7,
        0x4557,
        [0xbb, 0x38, 0x94, 0x6d, 0x7d, 0x0e, 0x7c, 0xa7],
    ),
    guid(
        0x38c3e585,
        0xff17,
        0x412c,
        [0x91, 0x50, 0x4f, 0xc6, 0xf9, 0xd7, 0x2a, 0x28],
    ),
    guid(
        0x6fda83a7,
        0xb84c,
        0x4e38,
        [0x9a, 0xc8, 0xc7, 0xbd, 0x22, 0x01, 0x6b, 0x3d],
    ),
    guid(
        0x8754318e,
        0xd3a9,
        0x4541,
        [0x98, 0xcf, 0x64, 0x5b, 0x50, 0xdc, 0x48, 0x74],
    ),
    guid(
        0x55050859,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    guid(
        0xc3827890,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Allocator {
    object: Object,
    kind: u32,
}

/// The layout the title's inlined code reads.
#[repr(C)]
struct List {
    object: Object,
    kind: u32,
    /// The put pointer, then the plain, draw, API and unbiased API limits:
    /// all zero, so every inline check fails.
    put: [u64; 5],
    reserved: [u32; 64],
    /// State the inline code keeps for building packets; unused by us.
    graphics_root_headers: [u32; 128],
    compute_root_headers: [u32; 128],
    pipeline_shadow: [u32; 8],
    /// Newer titles' lists are larger: the title's state flush
    /// (title+0x32786) copies a pipeline's 32 bytes to +0x544..+0x564 and
    /// tests +0x548, so its layout runs past 0x560. Its size is unknown;
    /// this keeps our fields clear of whatever the title writes there.
    newer: [u32; 256],
    /// Ours, after the console layout: memory handed out by
    /// [`allocate_upload`], kept until the list is reset; the host list the
    /// calls record into (decision 0007), and the draw state the title set.
    uploads: std::sync::Mutex<Vec<Vec<u8>>>,
    #[cfg(windows)]
    host: Option<crate::host::HostList>,
    #[cfg(windows)]
    state: std::sync::Mutex<crate::draw::State>,
    /// The parts of the recording before `host`, in order, each closed: the
    /// list is cut at its waits for memory values ([`cut`]).
    #[cfg(windows)]
    earlier: Vec<Part>,
    /// The waits recorded before the first work of `host`: the queue stands
    /// at them before it runs `host`.
    #[cfg(windows)]
    gate: Vec<ValueWait>,
    /// D3D12 open/closed & fresh-reset state of `host`, ensuring recycled
    /// `IDLE` lists reset ONCE on the reaper instead of `Close()` + second
    /// `Reset()` on the title recording thread.
    #[cfg(windows)]
    host_state: HostState,
}

/// D3D12 command-list lifecycle state for `List::host`.
#[cfg(windows)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HostState {
    /// `host` is closed (or `None`): the next `reset()` must call `host.reset()`.
    Closed,
    /// `host` is already open and freshly reset (popped from `IDLE` where
    /// `keep_idle` already called `host.reset()`, or newly created by
    /// `Host::new_list()`). The next `reset()` skips `host.reset()`, and any
    /// submit/close before `reset()` closes it first so D3D12 never sees an
    /// open submitted list.
    OpenFresh,
    /// `host` is open and recording commands (`CreateCommandList` or after
    /// `reset()`). The next `close()` calls `host.close()`.
    OpenRecording,
}

#[cfg(windows)]
fn reset_host_action(state: HostState) -> (bool, bool, HostState) {
    match state {
        HostState::OpenFresh => (false, false, HostState::OpenRecording),
        HostState::Closed => (false, true, HostState::OpenRecording),
        HostState::OpenRecording => (true, true, HostState::OpenRecording),
    }
}

/// One part of a title list cut at its waits: the waits the queue stands
/// at, then the host list that runs once they are met.
#[cfg(windows)]
struct Part {
    waits: Vec<ValueWait>,
    host: crate::host::HostList,
}
const _: () = assert!(offset_of!(List, put) == 0x18);
const _: () = assert!(offset_of!(List, pipeline_shadow) + 32 == 0x560);

/// Runs `f` with the host list and draw state of a title list, if there
/// is a host GPU.
#[cfg(windows)]
fn with_state(this: This, f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State)) {
    let Some(list) = host_list(this) else { return };
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: the title passes one of our lists.
    let state = unsafe { &(*this.cast::<List>()).state };
    f(list, &mut state.lock().unwrap_or_else(|e| e.into_inner()));
    #[cfg(feature = "diagnostics")]
    crate::copystat::recorded(started);
}

/// The submission of `lists` has run: each gives its descriptor tables'
/// slots back ([`crate::draw::State::tables_done`]). A list cut at waits
/// keeps them: its state goes with its last part.
#[cfg(windows)]
pub(crate) fn tables_done(lists: &[This]) {
    for &this in lists {
        if this.is_null() {
            continue;
        }
        // SAFETY: the title passes our lists.
        let list = unsafe { &*this.cast::<List>() };
        if list.earlier.is_empty() {
            list.state.lock().unwrap_or_else(|e| e.into_inner()).tables_done();
        }
    }
}

/// After host work that binds its own heaps, root signatures and pipeline
/// on a title list's host list (an upscaler): the next draw or dispatch
/// binds the title's again.
#[cfg(windows)]
pub(crate) fn forget_host_bindings(this: This) {
    with_state(this, |_, state| state.forget_host());
}

/// The host list behind a title list, if there is a host GPU.
#[cfg(windows)]
pub(crate) fn host_list<'a>(this: This) -> Option<&'a crate::host::HostList> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our lists.
    unsafe { (*this.cast::<List>()).host.as_ref() }
}

/// Like [`host_list`], ensuring the host list is closed before synchronous
/// `ExecuteCommandLists` submission (defensive guard if a title re-submits a
/// list whose replacement host list is parked in [`HostState::OpenFresh`]).
#[cfg(windows)]
pub(crate) fn host_list_for_execute<'a>(this: This) -> Option<&'a crate::host::HostList> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our closed, submitted lists (single-threaded at submit).
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    let host = list.host.as_ref()?;
    if list.host_state != HostState::Closed {
        host.close();
        list.host_state = HostState::Closed;
    }
    Some(host)
}

/// The host side of a submitted list, taken from it: a queue that waits
/// for a fence runs it later, and the title may reset the list meanwhile.
/// With it go the upload memory and the dynamic descriptor slots its
/// commands name, kept until it has run.
#[cfg(windows)]
pub(crate) struct Detached {
    host: crate::host::HostList,
    _uploads: Vec<Vec<u8>>,
    _state: crate::draw::State,
}

#[cfg(windows)]
impl Detached {
    pub(crate) fn host(&self) -> &crate::host::HostList {
        &self.host
    }

    /// Releases dynamic descriptor slots and their retained COM references
    /// immediately once the GPU flight completes.
    pub(crate) fn release_tables(&mut self) {
        self._state.tables_done();
    }
}

/// A host list that has run and waits to be used again, and the bytes of
/// upload memory it keeps.
#[cfg(windows)]
struct Idle(crate::host::HostList, u64);

// SAFETY: D3D12 objects are free-threaded, and an idle list is touched by
// nobody until it is taken out again.
#[cfg(windows)]
unsafe impl Send for Idle {}

/// Host lists that have run, reset and ready to record: the host side of
/// a list a queue held, or of a part of a list cut at a wait, is taken
/// from the title's list at its submission, and the title's list needs
/// another. Each was made new and thrown away after its run: a hundred a
/// frame in gameplay, each two command allocators and two lists, and for
/// four in ten a budget and an argument buffer (run 61: "104 host lists
/// made 21.2 ms" a frame, and the graphics kernel's time to free them).
#[cfg(windows)]
static IDLE: std::sync::Mutex<(Vec<Idle>, u64)> = std::sync::Mutex::new((Vec::new(), 0));

/// The most host lists kept idle, and the most upload memory they may keep
/// between them (a list keeps scratch chunks over a reset only while lists
/// do not share them, `VICTORY_SCRATCH_POOL=0`). Raised to 512 so ~217+
/// lists/frame never thrash `new_list()` allocator creation.
#[cfg(windows)]
const IDLE_MOST: (usize, u64) = (512, 512 << 20);

/// Maximum warm `draw::State` objects kept in [`IDLE_STATES`] to eliminate
/// per-frame `HashMap`/`Vec` heap alloc/free cycles on `detach` / `recycle`.
#[cfg(windows)]
const IDLE_STATES_MAX: usize = 128;

#[cfg(windows)]
static IDLE_STATES: std::sync::Mutex<Vec<crate::draw::State>> = std::sync::Mutex::new(Vec::new());

#[cfg(windows)]
fn idle_max_count() -> usize {
    if crate::residency::vram_critical() {
        256
    } else {
        IDLE_MOST.0
    }
}

#[cfg(windows)]
fn take_idle_state() -> crate::draw::State {
    IDLE_STATES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .pop()
        .unwrap_or_default()
}

#[cfg(windows)]
fn return_idle_state(mut state: crate::draw::State) -> bool {
    state.recycle_clear();
    let mut idle = IDLE_STATES.lock().unwrap_or_else(|e| e.into_inner());
    if idle.len() < IDLE_STATES_MAX {
        idle.push(state);
        true
    } else {
        drop(idle);
        drop(state);
        false
    }
}

/// Whether host lists that have run are used again (on by default;
/// `VICTORY_LIST_POOL=0`: each is made new and thrown away, as before).
#[cfg(windows)]
fn pools() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIST_POOL").is_none_or(|v| v != "0"))
}

/// A host list open for recording: one that has run, as a title's list is
/// after its reset, or a new one.
#[cfg(windows)]
fn fresh_list() -> Option<crate::host::HostList> {
    let idle = {
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        let taken = idle.0.pop();
        if let Some(Idle(_, bytes)) = &taken {
            idle.1 -= bytes;
        }
        taken
    };
    match idle {
        Some(Idle(list, _)) => {
            list.reopen_if_needed();
            Some(list)
        }
        None => crate::host::host().and_then(|h| h.new_list().ok()),
    }
}

/// Opt-in (`KLBF_LIST_LAZY=1`, off by default): title lists hold a host list
/// only while recording. A submission takes the host list and leaves `None`,
/// and the next `Reset` acquires an idle (or new) host list instead of keeping
/// hundreds of command allocators parked on idle title lists.
#[cfg(windows)]
fn lazy() -> bool {
    *LAZY.get_or_init(|| {
        let on = std::env::var_os("KLBF_LIST_LAZY").is_some_and(|v| v == "1");
        if on {
            tracing::info!("title lists hold a host list only while recording (KLBF_LIST_LAZY=1)");
        }
        on
    })
}

#[cfg(windows)]
static LAZY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// With [`lazy`]: `[taken_at_reset, made_new_at_reset, failed_at_reset]`.
#[cfg(windows)]
static TAKEN: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// For housekeeping: [`TAKEN`] and whether [`lazy`] was enabled.
#[cfg(windows)]
pub(crate) fn taken_at_reset() -> ([u64; 3], bool) {
    let taken = std::array::from_fn(|i| TAKEN[i].load(std::sync::atomic::Ordering::Relaxed));
    (taken, LAZY.get() == Some(&true))
}

/// Acquires an already-open, cleanly reset host list for `reset()` when
/// [`lazy`] left `list.host == None`. Both `IDLE` lists (reset once by
/// `keep_idle` on the reaper) and newly created `new_list()` lists are
/// already open, so neither `close()` nor a second `reset()` is needed.
#[cfg(windows)]
fn host_for_recording() -> Option<crate::host::HostList> {
    use std::sync::atomic::Ordering::Relaxed;
    let idle = {
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        let taken = idle.0.pop();
        if let Some(Idle(_, bytes)) = &taken {
            idle.1 -= bytes;
        }
        taken
    };
    let (host, made) = match idle {
        Some(Idle(list, _)) => {
            list.reopen_if_needed();
            (list, false)
        }
        None => match crate::host::host().map(|h| h.new_list()) {
            Some(Ok(list)) => (list, true),
            failed => {
                TAKEN[2].fetch_add(1, Relaxed);
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    let error = match failed {
                        Some(Err(e)) => e.to_string(),
                        _ => "no host GPU".to_string(),
                    };
                    tracing::warn!(%error, "no host list for reset (KLBF_LIST_LAZY=1)");
                });
                return None;
            }
        },
    };
    TAKEN[0].fetch_add(1, Relaxed);
    TAKEN[1].fetch_add(u64::from(made), Relaxed);
    Some(host)
}

/// Takes a submitted list's host list (closing it first if it was parked open),
/// leaving either `None` (`KLBF_LIST_LAZY=1`) or a fresh already-open host list
/// (`HostState::OpenFresh`) so the next `reset()` skips a redundant reset.
#[cfg(windows)]
fn take_host(list: &mut List, is_lazy: bool) -> Option<crate::host::HostList> {
    if list.host_state != HostState::Closed {
        if let Some(host) = list.host.as_ref() {
            host.close();
        }
        list.host_state = HostState::Closed;
    }
    if is_lazy {
        return list.host.take();
    }
    let fresh = fresh_list()?;
    let old = list.host.replace(fresh);
    list.host_state = HostState::OpenFresh;
    old
}

/// Recycles completed detached lists (`landed == true` for async flights whose
/// GPU fence has completed). Returns `(reset_us, drop_us, dropped_batches)`
/// cleanly separating `HostList::reset` from object/state disposal.
///
/// When `!bury_lag && pool_on && was_ran`, leaves `Deferred` inside `HostList`
/// so `HostList::reset()` drains it in place (`Deferred::clear_in_place`)
/// instead of `std::mem::take` heap-allocating/freeing per frame.
#[cfg(windows)]
pub(crate) fn recycle_tagged(items: Vec<(Detached, bool)>, landed: bool) -> (u64, u64, u64) {
    let bury_lag = landed && crate::host::bury_lag_active();
    let pool_on = pools();
    let mut to_keep = Vec::new();
    let mut drop_us = 0u64;
    let mut dropped = 0u64;
    for (Detached { mut host, _uploads, _state }, was_ran) in items {
        let d_started = std::time::Instant::now();
        let mut did_drop = !_uploads.is_empty();
        drop(_uploads);
        if pool_on {
            if !return_idle_state(_state) {
                did_drop = true;
            }
        } else {
            drop(_state);
            did_drop = true;
        }
        let keep = pool_on && was_ran;
        if bury_lag {
            crate::host::retire(host.take_held());
        } else if !keep {
            if crate::indirect::coalesce_enabled() {
                host.recycle_indirect_landed();
            }
            drop(host.take_held());
            did_drop = true;
        }
        if keep {
            to_keep.push(host);
        } else if bury_lag {
            crate::host::retire(host);
        } else {
            drop(host);
            did_drop = true;
        }
        drop_us += d_started.elapsed().as_micros() as u64;
        if did_drop {
            dropped += 1;
        }
    }
    let reset_us = if !to_keep.is_empty() {
        let (keep_reset_us, keep_drop_us) = keep_idle_all(to_keep);
        drop_us += keep_drop_us;
        keep_reset_us
    } else {
        0
    };
    (reset_us, drop_us, dropped)
}

/// [`recycle_tagged`] test helper for landed async flights.
#[cfg(all(windows, test))]
fn recycle_landed(lists: Vec<Detached>, ran: &[usize]) {
    let tagged = lists
        .into_iter()
        .enumerate()
        .map(|(i, d)| (d, ran.contains(&i)))
        .collect();
    let _ = recycle_tagged(tagged, true);
}

#[cfg(windows)]
fn keep_idle_all(hosts: Vec<crate::host::HostList>) -> (u64, u64) {
    const IDLE_PUSH_BATCH: usize = 4;
    let total_started = std::time::Instant::now();
    let vram_tight = crate::residency::vram_pressured() || crate::residency::vram_critical();
    let max_count = idle_max_count();
    let mut d3d_reset_us = 0u64;
    let mut clear_held_us = 0u64;
    let mut overflow_hosts = Vec::new();
    let mut overflow_idle = Vec::new();
    let mut iter = hosts.into_iter();
    loop {
        let room = {
            let idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
            max_count.saturating_sub(idle.0.len())
        };
        if room == 0 {
            overflow_hosts.extend(iter);
            break;
        }
        let take = room.min(IDLE_PUSH_BATCH);
        let mut ready = Vec::with_capacity(take);
        let coalesce = crate::indirect::coalesce_enabled();
        for mut host in iter.by_ref().take(take) {
            if coalesce {
                host.recycle_indirect_scratch();
            } else {
                host.recycle_indirect_landed();
            }
            if vram_tight {
                host.trim_indirect_scratch();
            }
            // Reset ONCE here on the reaper: under per-list allocators leaves the
            // D3D12 list OPEN; under `VICTORY_SHARED_ALLOCATORS=1` releases the
            // old lease and leaves the list closed until the recording thread opens
            // it onto its own frame-local allocator (`reopen_if_needed`).
            host.reset_for_idle();
            let (d3d_us, clear_us) = crate::host::HostList::take_last_reset_phases();
            d3d_reset_us += d3d_us;
            clear_held_us += clear_us;
            let bytes = host.scratch_kept();
            ready.push(Idle(host, bytes));
        }
        if ready.is_empty() {
            break;
        }
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        for entry in ready {
            if idle.0.len() < max_count && idle.1 + entry.1 <= IDLE_MOST.1 {
                idle.1 += entry.1;
                idle.0.push(entry);
            } else {
                overflow_idle.push(entry);
            }
        }
    }
    crate::reaper::add_d3d_reset_us(d3d_reset_us);
    crate::reaper::add_clear_held_us(clear_held_us);
    if !overflow_hosts.is_empty() || !overflow_idle.is_empty() {
        for host in &mut overflow_hosts {
            host.recycle_indirect_landed();
        }
        if crate::indirect::coalesce_enabled() {
            for Idle(host, _) in &mut overflow_idle {
                host.recycle_indirect_landed();
            }
        }
        crate::reaper::dispose_overflow((overflow_hosts, overflow_idle));
    }
    let total_us = total_started.elapsed().as_micros() as u64;
    (total_us.saturating_sub(clear_held_us), clear_held_us)
}

#[cfg(windows)]
pub(crate) fn trim_idle(max_count: usize, max_bytes: u64) {
    let mut dropped: Vec<Idle> = {
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        while idle.0.len() > max_count || idle.1 > max_bytes {
            let Some(entry) = idle.0.pop() else {
                idle.1 = 0;
                break;
            };
            idle.1 = idle.1.saturating_sub(entry.1);
            out.push(entry);
        }
        out
    };
    if crate::indirect::coalesce_enabled() {
        for Idle(host, _) in &mut dropped {
            host.recycle_indirect_landed();
        }
        if crate::residency::vram_critical() {
            crate::indirect::drain_uav_pool();
        }
    }
    drop(dropped);
    if max_count < IDLE_STATES_MAX {
        let trimmed: Vec<crate::draw::State> = {
            let mut states = IDLE_STATES.lock().unwrap_or_else(|e| e.into_inner());
            if states.len() > max_count {
                states.drain(max_count..).collect()
            } else {
                Vec::new()
            }
        };
        drop(trimmed);
    }
}

/// A wait for a memory value recorded into list `this`, with waits cut
/// into lists (`crate::queue::cuts`). On the console the queue runs the
/// list up to the wait, stands there until the value is in memory, and
/// runs on; the list's bottom-of-pipe writes before the wait are done by
/// then, and other queues may be waiting for exactly those. So the
/// recording is cut here: the host list so far is closed and kept as a
/// part of its own ([`Part`]), the title's calls record into a new host
/// list from here on, and the wait stands before that one. A submission
/// then gives the queue the parts in order ([`detach_parts`]).
///
/// A wait before any work (the first call after a reset, or a wait right
/// after another) cuts nothing: it joins the waits before the current
/// host list.
/// shortcut: a bottom-of-pipe write is done when its part has run, not at
/// its place in the part: a queue waiting for it starts later than on the
/// console, never earlier, and nothing can wait for itself that way (a
/// part has no wait after its first work).
#[cfg(windows)]
fn cut(this: This, wait: ValueWait) {
    if this.is_null() {
        return;
    }
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time and is not submitted while it records.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    let Some(current) = list.host.as_ref() else {
        return;
    };
    if current.untouched() {
        list.gate.push(wait);
        return;
    }
    let Some(fresh) = fresh_list() else {
        // shortcut: without a new host list the wait stands before the part
        // it was recorded in.
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!("no host list for the part after a wait: the wait moves to the part's start"));
        list.gate.push(wait);
        return;
    };
    if list.host_state != HostState::Closed {
        current.close();
        list.host_state = HostState::Closed;
    }
    static CUTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if CUTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
        tracing::info!(parts = list.earlier.len() + 2, "a list is cut at a wait for a memory value");
    }
    if let Some(done) = list.host.replace(fresh) {
        list.host_state = HostState::OpenRecording;
        let waits = std::mem::replace(&mut list.gate, vec![wait]);
        list.earlier.push(Part { waits, host: done });
    }
    // What the title set so far, on the new host list.
    if let Some(host) = list.host.as_ref() {
        list.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .replay(host);
    }
}

/// Whether list `this` recorded a wait for a memory value (with waits cut
/// into lists).
#[cfg(windows)]
pub(crate) fn cut_list(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    // SAFETY: one of our lists, closed and submitted: nothing records
    // into it.
    let list = unsafe { &*this.cast::<List>() };
    !list.earlier.is_empty() || !list.gate.is_empty()
}

/// What a queue is given for submitted lists that were cut at their waits:
/// the waits it stands at, the host lists it runs once they are met, and
/// the order those run in.
#[cfg(windows)]
pub(crate) type Parts = Vec<(Vec<ValueWait>, Vec<Detached>, Vec<usize>)>;

/// Takes the host sides of the submitted `lists`, part by part ([`cut`]),
/// and leaves each list a new, closed host list for its next reset, as
/// [`detach`] does. What comes back is in the order the queue runs it: a
/// new entry starts at every part that has waits; host lists without
/// waits join the entry before them. The list's upload memory and draw
/// state (its dynamic descriptor slots) go with its last part, which runs
/// last.
/// shortcut: a list the submission names a second time runs again only if
/// it has one part and that part is in the entry being filled; otherwise
/// the second naming is dropped (logged once).
#[cfg(windows)]
pub(crate) fn detach_parts(lists: &[This]) -> Parts {
    let mut parts: Parts = vec![(Vec::new(), Vec::new(), Vec::new())];
    // The lists taken: where its one host list is (entry, place), or none
    // for a list of several parts.
    let mut seen: Vec<(This, Option<(usize, usize)>)> = Vec::new();
    for &this in lists {
        if this.is_null() {
            continue;
        }
        if let Some(&(_, at)) = seen.iter().find(|(t, _)| *t == this) {
            match at {
                Some((entry, place)) if entry + 1 == parts.len() => parts[entry].2.push(place),
                _ => {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        tracing::warn!("a list named twice by a submission that waits for memory values runs once")
                    });
                }
            }
            continue;
        }
        // SAFETY: one of our lists, closed and submitted: nothing records
        // into it until the title resets it.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        let Some(host) = take_host(list, lazy()) else {
            continue;
        };
        let earlier = std::mem::take(&mut list.earlier);
        let gate = std::mem::take(&mut list.gate);
        let uploads = std::mem::take(&mut *list.uploads.lock().unwrap_or_else(|e| e.into_inner()));
        let state = std::mem::replace(
            &mut *list.state.lock().unwrap_or_else(|e| e.into_inner()),
            take_idle_state(),
        );
        let single = earlier.is_empty() && gate.is_empty();
        let mut pieces: Vec<(Vec<ValueWait>, Detached)> = earlier
            .into_iter()
            .map(|part| {
                (
                    part.waits,
                    Detached {
                        host: part.host,
                        _uploads: Vec::new(),
                        _state: Default::default(),
                    },
                )
            })
            .collect();
        pieces.push((
            gate,
            Detached {
                host,
                _uploads: uploads,
                _state: state,
            },
        ));
        let mut last = None;
        for (waits, detached) in pieces {
            if !waits.is_empty() {
                parts.push((waits, Vec::new(), Vec::new()));
            }
            let entry = parts.len() - 1;
            let (_, taken, order) = &mut parts[entry];
            let place = taken.len();
            order.push(place);
            taken.push(detached);
            last = Some((entry, place));
        }
        seen.push((this, if single { last } else { None }));
    }
    // (The first entry is empty if the first list begins with a wait.)
    parts.retain(|(_, taken, _)| !taken.is_empty());
    parts
}

/// Takes the host sides of submitted lists (each once, however often the
/// submission names it) and leaves each list a new, closed host list for
/// its next reset: what was taken, and which of them run in what order.
#[cfg(windows)]
pub(crate) fn detach(lists: &[This]) -> (Vec<Detached>, Vec<usize>) {
    let mut taken: Vec<(This, Detached)> = Vec::new();
    let mut order = Vec::new();
    for &this in lists {
        if this.is_null() {
            continue;
        }
        if let Some(i) = taken.iter().position(|(t, _)| *t == this) {
            order.push(i);
            continue;
        }
        let list = this.cast_mut().cast::<List>();
        // SAFETY: one of our lists, closed and submitted: nothing records
        // into it until the title resets it.
        let (host, uploads, state) = unsafe {
            let Some(host) = take_host(&mut *list, lazy()) else {
                continue;
            };
            let uploads =
                std::mem::take(&mut *(*list).uploads.lock().unwrap_or_else(|e| e.into_inner()));
            let state = std::mem::replace(
                &mut *(*list).state.lock().unwrap_or_else(|e| e.into_inner()),
                take_idle_state(),
            );
            (host, uploads, state)
        };
        order.push(taken.len());
        taken.push((
            this,
            Detached {
                host,
                _uploads: uploads,
                _state: state,
            },
        ));
    }
    (taken.into_iter().map(|(_, d)| d).collect(), order)
}

pub(crate) extern "system" fn create_allocator(
    _: This,
    kind: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let allocator = Box::new(Allocator {
        object: Object::new(&ALLOCATOR_FUNCTIONS),
        kind,
    });
    object::hand_out(ALLOCATOR, allocator, iid, &ALLOCATOR_IIDS, out)
}

/// Lists start open, as in D3D12.
pub(crate) extern "system" fn create_list(
    _: This,
    _nodes: u32,
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    new_list(kind, allocator, pipeline, iid, out)
}

/// The console's list creation: type, flags, node mask and barrier batch
/// size in a description.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct ListDesc {
    kind: u32,
    flags: u32,
    nodes: u32,
    barrier_batch: u32,
}

pub(crate) extern "system" fn create_list_x(
    _: This,
    desc: *const ListDesc,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "console command list");
    new_list(desc.kind, allocator, pipeline, iid, out)
}

/// `pipeline` is the list's initial pipeline (null: none), bound until the
/// title sets another, as after a reset.
fn new_list(
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    tracing::debug!(kind, "command list");
    #[cfg(windows)]
    let host = crate::host::host().and_then(|h| match h.new_list() {
        Ok(list) => Some(list),
        Err(e) => {
            tracing::warn!(error = %e, "no host command list");
            None
        }
    });
    #[cfg(windows)]
    let host_state = if host.is_some() {
        HostState::OpenRecording
    } else {
        HostState::Closed
    };
    let list = Box::new(List {
        object: if crate::device::newer() {
            Object::new(&NEWER_LIST_FUNCTIONS)
        } else {
            Object::new(&LIST_FUNCTIONS)
        },
        kind,
        put: [0; 5],
        reserved: [0; 64],
        graphics_root_headers: [0; 128],
        compute_root_headers: [0; 128],
        pipeline_shadow: [0; 8],
        newer: [0; 256],
        uploads: Default::default(),
        #[cfg(windows)]
        host,
        #[cfg(windows)]
        state: {
            let mut state = take_idle_state();
            state.set_pipeline(pipeline);
            std::sync::Mutex::new(state)
        },
        #[cfg(windows)]
        earlier: Vec::new(),
        #[cfg(windows)]
        gate: Vec::new(),
        #[cfg(windows)]
        host_state,
    });
    #[cfg(not(windows))]
    let _ = pipeline;
    object::hand_out(LIST, list, iid, &LIST_IIDS, out)
}

extern "system" fn allocator_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &ALLOCATOR_IIDS).then_some(this);
    object::answer(ALLOCATOR, iid, found, out)
}
extern "system" fn allocator_release(this: This) -> u32 {
    object::release_boxed::<Allocator>(this)
}
/// Nothing is recorded, so there is nothing to free.
extern "system" fn allocator_reset(_: This) -> HRESULT {
    S_OK
}

extern "system" fn list_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(LIST, iid, object::is(iid, &LIST_IIDS).then_some(this), out)
}
extern "system" fn list_release(this: This) -> u32 {
    object::release_boxed::<List>(this)
}
extern "system" fn list_type(this: This) -> u32 {
    // SAFETY: `this` is one of our lists.
    unsafe { (*this.cast::<List>()).kind }
}
extern "system" fn close(this: This) -> HRESULT {
    #[cfg(windows)]
    if !this.is_null() {
        // SAFETY: the title passes one of our lists (recorded single-threaded).
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        if let Some(host) = list.host.as_ref() {
            #[cfg(feature = "diagnostics")]
            let started = std::time::Instant::now();
            list.state.lock().unwrap_or_else(|e| e.into_inner()).close();
            if list.host_state != HostState::Closed {
                host.close();
                list.host_state = HostState::Closed;
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::recorded(started);
        }
    }
    #[cfg(not(windows))]
    let _ = this;
    S_OK
}
extern "system" fn reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    // A wait recorded and never submitted goes with the recording.
    VALUE_WAITS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|&(list, _)| list != this as usize);
    // Every submission of the list has run (submissions are waited for).
    // SAFETY: the title passes one of our lists.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    uploads.lock().unwrap_or_else(|e| e.into_inner()).clear();
    // The parts of a recording that was cut and never submitted go with it
    // (a submission takes the parts it runs).
    #[cfg(windows)]
    {
        // SAFETY: the title passes one of our lists, and neither records
        // into it nor submits it during its reset.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        list.earlier.clear();
        list.gate.clear();
        if lazy() && list.host.is_none()
            && let Some(host) = host_for_recording()
        {
            list.host = Some(host);
            list.host_state = HostState::OpenFresh;
        }
        if let Some(host) = list.host.as_ref() {
            #[cfg(feature = "diagnostics")]
            let started = std::time::Instant::now();
            let (do_close, do_reset, next_state) = reset_host_action(list.host_state);
            if do_close {
                host.close();
            }
            if do_reset {
                host.reset();
            }
            list.host_state = next_state;
            list.state.lock().unwrap_or_else(|e| e.into_inner()).reset(pipeline);
            #[cfg(feature = "diagnostics")]
            crate::copystat::recorded(started);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, pipeline);
    S_OK
}

/// A resource barrier as titles pass it: type, flags, then a resource and
/// either a subresource and two states (transition) or a second resource
/// (aliasing). The same layout as the host's.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Barrier {
    kind: u32,
    flags: u32,
    first: This,
    second: u64,
    last: u64,
}

/// The barrier on host resources, or `None` if it names a resource the host
/// GPU does not have (buffers so far).
#[cfg(windows)]
fn host_barrier(list: &crate::host::HostList, b: &Barrier) -> Option<Barrier> {
    use windows::core::Interface;
    let host = |r: This| {
        let texture = crate::resource::host_resource(r)?;
        list.keep(&texture);
        Some(texture.as_raw().cast_const().cast())
    };
    match b.kind {
        0 => {
            // A split barrier's first half: its second half transitions.
            const BEGIN_ONLY: u32 = 1;
            if b.flags & BEGIN_ONLY != 0 {
                return None;
            }
            // shortcut: whole resources, from the state the list tracked
            // (`HostList::transition`); subresources are not told apart.
            let wanted = crate::host::texture_state(b.last as u32);
            // ULC preservation: elide parasitic texture transitions to `COMMON` (0).
            // Keeping the texture in its current optimal state lets the next real
            // use transition directly (`old -> new`) without decompressing to COMMON.
            if wanted == 0 && crate::resource::ulc_opt_enabled() {
                return None;
            }
            let (texture, before) = list.transition(b.first, wanted)?;
            Some(Barrier {
                kind: 0,
                flags: 0,
                first: texture.as_raw().cast_const().cast(),
                second: 0xffff_ffff | (u64::from(before) << 32),
                last: u64::from(crate::host::legal_state(&texture, wanted)),
            })
        }
        1 => {
            if b.second != 0 {
                crate::resource::mark_needs_init(b.second as This);
            }
            Some(Barrier {
                first: if b.first.is_null() {
                    b.first
                } else {
                    host(b.first)?
                },
                second: if b.second == 0 {
                    0
                } else {
                    host(b.second as This)? as u64
                },
                ..*b
            })
        }
        2 => Some(Barrier {
            first: if b.first.is_null() {
                b.first
            } else {
                // A depth texture's unordered access is its colour twin's
                // (the host gives the depth texture none): the barrier is
                // on the texture shaders write.
                match crate::resource::twin_resource(b.first) {
                    Some(twin) => twin.as_raw().cast_const().cast(),
                    None => host(b.first)?,
                }
            },
            ..*b
        }),
        _ => None,
    }
}

/// An unordered access barrier on every resource: earlier shader writes
/// finish before later work reads or writes.
const UAV_BARRIER: Barrier = Barrier {
    kind: 2,
    flags: 0,
    first: std::ptr::null(),
    second: 0,
    last: 0,
};

/// Whether `barrier()` must notify `draw::State::synced()` (invalidating
/// `memo_epoch`/`targets_ready` and closing any open `VICTORY_INDIRECT_BATCH=2`
/// batch). Returns `true` if any host barrier ran OR if the title passed an
/// aliasing barrier (which can call `mark_needs_init` even when `b.first` is a
/// buffer), a UAV barrier, or a non-`BEGIN_ONLY` transition that either targets
/// `COMMON` (ULC-elided) or leaves a writable state.
fn barrier_needs_sync(host_empty: bool, barriers: &[Barrier]) -> bool {
    if !host_empty {
        return true;
    }
    const BEGIN_ONLY: u32 = 1;
    const WRITE_STATES: u32 = 0x4 | 0x8 | 0x10 | 0x100 | 0x400 | 0x1000;
    barriers.iter().any(|b| match b.kind {
        1 | 2 => true,
        0 if b.flags & BEGIN_ONLY == 0 => {
            let before = crate::host::texture_state((b.second >> 32) as u32);
            let wanted = crate::host::texture_state(b.last as u32);
            before == 0 || wanted == 0 || (before & WRITE_STATES) != 0
        }
        _ => false,
    })
}

/// Scoped barrier classification `(tex, buf, static_tex)` matching [`barrier_needs_sync`].
#[cfg(windows)]
fn barrier_sync_kinds(host_empty: bool, barriers: &[Barrier]) -> (bool, bool, bool) {
    const BEGIN_ONLY: u32 = 1;
    const WRITE_STATES: u32 = 0x4 | 0x8 | 0x10 | 0x100 | 0x400 | 0x1000;
    let (mut tex, mut buf, mut static_tex) = (false, false, false);
    for b in barriers {
        match b.kind {
            2 => {
                if b.first.is_null() {
                    tex = true;
                    buf = true;
                } else if crate::resource::buffer_bytes(b.first).is_some() {
                    buf = true;
                } else {
                    tex = true;
                }
            }
            1 => {
                let first_buf = !b.first.is_null() && crate::resource::buffer_bytes(b.first).is_some();
                let second_buf = b.second != 0 && crate::resource::buffer_bytes(b.second as This).is_some();
                if first_buf || second_buf {
                    buf = true;
                }
                let first_tex = !b.first.is_null() && crate::resource::host_resource(b.first).is_some();
                let second_tex = b.second != 0 && crate::resource::host_resource(b.second as This).is_some();
                if first_tex || second_tex || (!first_buf && !second_buf) {
                    tex = true;
                    static_tex = true;
                }
            }
            0 if b.flags & BEGIN_ONLY == 0 && !b.first.is_null() => {
                if crate::resource::buffer_bytes(b.first).is_some() {
                    buf = true;
                } else if crate::resource::host_resource(b.first).is_some() {
                    let before = crate::host::texture_state((b.second >> 32) as u32);
                    let wanted = crate::host::texture_state(b.last as u32);
                    if !host_empty || before == 0 || wanted == 0 || (before & WRITE_STATES) != 0 {
                        tex = true;
                        if crate::resource::title_fills(b.first) {
                            static_tex = true;
                        }
                    }
                }
            }
            _ => {}
        }
    }
    if !host_empty && !tex && !buf {
        tex = true;
    }
    (tex, buf, static_tex)
}

/// Returns the console's barrier "actions" (none).
extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && !barriers.is_null()
    {
        // SAFETY: the title passes `count` barriers.
        let barriers = unsafe { std::slice::from_raw_parts(barriers, count as usize) };
        if !barriers.is_empty() && !barriers.iter().all(|b| b.kind == 0 && b.flags & 1 != 0) {
            list.end_render_pass();
            list.flush_pending_clears();
            list.flush_buffer_barriers();
        }
        let mut host: Vec<Barrier> = barriers
            .iter()
            .filter_map(|b| host_barrier(list, b))
            .collect();
        // Buffers have host copies, not resources the barrier can name:
        // a barrier on one waits for every shader write before it.
        if barriers.iter().any(|b| {
            b.kind != 1 && !b.first.is_null() && crate::resource::buffer_bytes(b.first).is_some()
        }) {
            host.push(UAV_BARRIER);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::WaitsForBuffers, 1);
        }
        let host_empty = host.is_empty();
        if !host_empty {
            list.end_render_pass();
            list.flush_pending_clears();
            list.flush_buffer_barriers();
            use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
            const _: () = assert!(size_of::<Barrier>() == size_of::<D3D12_RESOURCE_BARRIER>());
            // SAFETY: the same layout; borrowed resource pointers, never
            // released through this slice.
            let host = unsafe {
                std::slice::from_raw_parts(
                    host.as_ptr().cast::<D3D12_RESOURCE_BARRIER>(),
                    host.len(),
                )
            };
            // SAFETY: an open list and live resources.
            unsafe { list.list.ResourceBarrier(host) };
        }
        if barrier_needs_sync(host_empty, barriers) {
            let (tex, buf, static_tex) = barrier_sync_kinds(host_empty, barriers);
            with_state(this, |_, s| s.synced_kind(tex, buf, static_tex));
        }
    }
    0
}

/// Moves a title texture's host copy to `state` in the list, if needed.
#[cfg(windows)]
pub(crate) fn ensure_state(list: &crate::host::HostList, resource: This, state: u32) {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES as State;
    list.end_render_pass();
    list.flush_pending_clears_for_resource(resource, state);
    list.flush_buffer_barriers();
    if let Some((texture, before)) = list.transition(resource, state) {
        let state = crate::host::legal_state(&texture, state);
        let barrier = crate::host::transition(&texture, State(before as i32), State(state as i32));
        // SAFETY: an open list and a live texture.
        unsafe { list.list.ResourceBarrier(&[barrier]) };
    }
}

#[cfg(windows)]
const COPY_DEST: u32 = 0x400;
#[cfg(windows)]
const COPY_SOURCE: u32 = 0x800;

/// `len` bytes at `offset` of a title buffer, if they are inside it.
#[cfg(windows)]
fn buffer_range(buffer: This, offset: u64, len: u64) -> Option<*mut u8> {
    let (data, size) = crate::resource::buffer_bytes(buffer)?;
    let end = offset.checked_add(len)?;
    if end > size {
        tracing::warn!(offset, len, size, "copy outside its buffer");
        return None;
    }
    // SAFETY: inside the buffer, checked above.
    Some(unsafe { data.add(offset as usize) })
}

/// Performs a GPU-side copy when either side lies inside the fed graphics heap.
#[cfg(windows)]
fn copy_fed(list: &crate::host::HostList, dst: u64, src: u64, len: u64) -> bool {
    if len == 0 || !(crate::heapfeed::holds(dst, len) || crate::heapfeed::holds(src, len)) {
        return false;
    }
    let (Some(from), Some(to), Some(host)) = (
        crate::shadow::find(src, len),
        crate::shadow::find(dst, len),
        crate::host::host(),
    ) else {
        return false;
    };
    if from.left(src) < len || to.left(dst) < len {
        return false;
    }
    from.refresh(list, src, len);
    to.refresh(list, dst, len);
    to.gpu_writes(list, dst, len, crate::host::WriteOrigin::PlacedCopy);
    let (at, into) = (from.offset(src), to.offset(dst));
    list.end_render_pass();
    if std::sync::Arc::ptr_eq(&from, &to) {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
        };
        let Some(through) = host.uav_buffer(len) else {
            return false;
        };
        list.buffer_state(&from.buffer, crate::host::BUFFER_READ);
        list.flush_buffer_barriers();
        // SAFETY: open list, live buffers retained until submission finishes.
        unsafe {
            list.list.CopyBufferRegion(&through, 0, &from.buffer, at, len);
            list.list.ResourceBarrier(&[crate::host::transition(
                &through,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
        }
        list.buffer_state(&to.buffer, COPY_DEST);
        list.flush_buffer_barriers();
        // SAFETY: open list, non-overlapping transition completed above.
        unsafe {
            list.list.CopyBufferRegion(&to.buffer, into, &through, 0, len);
        }
        list.buffer_state(&to.buffer, crate::host::BUFFER_READ);
        list.keep(&through);
    } else {
        list.buffer_state(&from.buffer, crate::host::BUFFER_READ);
        list.buffer_state(&to.buffer, COPY_DEST);
        list.flush_buffer_barriers();
        // SAFETY: open list, distinct live buffers retained by refresh/gpu_writes.
        unsafe {
            list.list.CopyBufferRegion(&to.buffer, into, &from.buffer, at, len);
        }
        list.buffer_state(&to.buffer, crate::host::BUFFER_READ);
    }
    true
}

/// A copy of title buffer memory recorded on `list`: executed on the GPU at
/// its place in the list ([`crate::host::HostList::place_copy`]) when backed
/// by a host copy, otherwise deferred to submission-time CPU `Step::Copy`.
#[cfg(windows)]
fn buffer_copy(this: This, list: &crate::host::HostList, to: *mut u8, from: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    if !copy_fed(list, to as u64, from as u64, len as u64)
        && !list.place_copy(to as usize, from as usize, len)
    {
        list.defer_copy(to, from, len);
    }
    with_state(this, |_, s| s.copied());
}

/// Buffer to buffer: on the card at its place in the list, or at submission.
extern "system" fn copy_buffer_region(
    this: This,
    dst: This,
    dst_offset: u64,
    src: This,
    src_offset: u64,
    len: u64,
) {
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && let Some(to) = buffer_range(dst, dst_offset, len)
        && let Some(from) = buffer_range(src, src_offset, len)
    {
        buffer_copy(this, list, to, from, len as usize);
    }
    #[cfg(not(windows))]
    let _ = (this, dst, dst_offset, src, src_offset, len);
}

/// Whether one of two resources is a target in a stand-in format and the
/// other is not ([`crate::resource::target_format`]): their texels differ
/// in size, so the host cannot copy between them (logged once).
#[cfg(windows)]
fn unlike(dst: This, src: This) -> bool {
    let unlike = crate::resource::stands_in(dst) != crate::resource::stands_in(src);
    if unlike {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(?dst, ?src, "copy between a stand-in target and title-format texels skipped")
        });
    }
    unlike
}

/// Whether two DXGI formats belong to the same D3D12 copy-compatible typeless
/// family (`R32_TYPELESS` 39..=43 is distinct from `R32G8X24_TYPELESS` 19..=22
/// and `R24G8_TYPELESS` 44..=47).
#[cfg(windows)]
fn copy_format_compatible(a: u32, b: u32) -> bool {
    a == b || crate::resource::family(a) == crate::resource::family(b)
}

/// Number of D3D12 subresource planes for `format` (2 for depth+stencil, else 1).
#[cfg(windows)]
fn format_plane_count(format: u32) -> u32 {
    if matches!(format, 19..=22 | 44..=47) { 2 } else { 1 }
}

/// Whether `format` is a depth or depth-stencil (typed or typeless) format.
#[cfg(windows)]
fn is_depth_stencil_format(format: u32) -> bool {
    matches!(format, 19..=22 | 39 | 40 | 44..=47 | 53 | 55)
}

/// Total valid subresource indices for `desc` (`planes * array * mips`).
#[cfg(windows)]
fn subresource_count(desc: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC) -> u32 {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let planes = format_plane_count(desc.Format.0 as u32);
    let array = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        1
    } else {
        u32::from(desc.DepthOrArraySize).max(1)
    };
    let mips = u32::from(desc.MipLevels).max(1);
    planes.saturating_mul(array).saturating_mul(mips)
}

/// Strict D3D12 `CopyResource` compatibility check on live host resource
/// descriptions (catches `VICTORY_DEPTH_DROP_STENCIL` plane-count mismatches,
/// `VICTORY_TEXTURE_DROP_MIPS` dimension/mip mismatches, and promoted formats).
#[cfg(windows)]
fn copy_resource_compatible(
    to: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
    from: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
) -> bool {
    to.Dimension == from.Dimension
        && to.Width == from.Width
        && to.Height == from.Height
        && to.DepthOrArraySize == from.DepthOrArraySize
        && to.MipLevels == from.MipLevels
        && to.SampleDesc.Count == from.SampleDesc.Count
        && to.SampleDesc.Quality == from.SampleDesc.Quality
        && copy_format_compatible(to.Format.0 as u32, from.Format.0 as u32)
}

/// Texture-to-texture `CopyTextureRegion` compatibility check: preserves valid
/// non-depth BC/uncompressed casts while blocking depth-stencil plane mismatches
/// and out-of-bounds subresource indices.
#[cfg(windows)]
fn copy_texture_region_compatible(
    to: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
    to_sub: u32,
    from: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
    from_sub: u32,
) -> bool {
    let to_fmt = to.Format.0 as u32;
    let from_fmt = from.Format.0 as u32;
    let depth_ok = if is_depth_stencil_format(to_fmt) || is_depth_stencil_format(from_fmt) {
        copy_format_compatible(to_fmt, from_fmt)
    } else {
        true
    };
    depth_ok
        && to.SampleDesc.Count == from.SampleDesc.Count
        && to_sub < subresource_count(to)
        && from_sub < subresource_count(from)
}

/// `ResolveSubresource` / `ResolveSubresourceRegion` host compatibility check.
#[cfg(windows)]
fn resolve_subresource_compatible(
    to: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
    dst_sub: u32,
    from: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
    src_sub: u32,
) -> bool {
    copy_format_compatible(to.Format.0 as u32, from.Format.0 as u32)
        && dst_sub < subresource_count(to)
        && src_sub < subresource_count(from)
}

/// Aligns `VICTORY_DEPTH_DROP_STENCIL` demotion state between two materialized
/// host textures (`dst` and `src`) before a copy or resolve.
///
/// Under `Auto`, promoting `dst` is lossless (it is about to be overwritten),
/// so the caller re-fetches `host_resource(dst)` and proceeds. Promoting a live
/// `src` retires its old 1-plane copy safely (earlier `HostList::states` entries
/// keep their own `Arc<HostTexture>` keyed by `Arc::as_ptr`, leaving no dangling
/// state) and returns `false` so this single transition-frame copy is skipped
/// rather than copying an unwritten 2-plane texture over `dst`.
#[cfg(windows)]
fn align_demoted_d32_for_copy(dst: This, src: This, op: &'static str) -> bool {
    let dst_demoted = crate::resource::is_demoted_d32(dst);
    let src_demoted = crate::resource::is_demoted_d32(src);
    if dst_demoted == src_demoted {
        return true;
    }
    if dst_demoted {
        let _ = crate::resource::mark_stencil_used(dst);
        return true;
    }
    if crate::resource::mark_stencil_used(src) {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::info!(
                op,
                ?dst,
                ?src,
                "promoted demoted D32 copy source to full depth-stencil; skipping transition-frame copy"
            );
        });
        return false;
    }
    true
}

extern "system" fn copy_resource(this: This, dst: This, src: This) {
    #[cfg(windows)]
    {
        let Some(list) = host_list(this) else {
            return;
        };
        if let (Some(mut to), Some(from)) = (
            crate::resource::host_resource(dst),
            crate::resource::host_resource(src),
        ) {
            if unlike(dst, src) {
                return;
            }
            let dst_was_demoted = crate::resource::is_demoted_d32(dst);
            if !align_demoted_d32_for_copy(dst, src, "CopyResource") {
                return;
            }
            if dst_was_demoted && !crate::resource::is_demoted_d32(dst) {
                let Some(refreshed) = crate::resource::host_resource(dst) else {
                    return;
                };
                to = refreshed;
            }
            // SAFETY: live host resources.
            let (to_desc, from_desc) = unsafe { (to.GetDesc(), from.GetDesc()) };
            if !copy_resource_compatible(&to_desc, &from_desc) {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    tracing::warn!(
                        ?dst,
                        ?src,
                        dst_dim = to_desc.Dimension.0,
                        dst_size = format_args!("{}x{}x{}", to_desc.Width, to_desc.Height, to_desc.DepthOrArraySize),
                        dst_mips = to_desc.MipLevels,
                        dst_fmt = to_desc.Format.0,
                        dst_samples = to_desc.SampleDesc.Count,
                        src_dim = from_desc.Dimension.0,
                        src_size = format_args!("{}x{}x{}", from_desc.Width, from_desc.Height, from_desc.DepthOrArraySize),
                        src_mips = from_desc.MipLevels,
                        src_fmt = from_desc.Format.0,
                        src_samples = from_desc.SampleDesc.Count,
                        "CopyResource skipped: incompatible host resource descriptions"
                    );
                });
                return;
            }
            list.end_render_pass();
            list.flush_pending_clears();
            list.flush_buffer_barriers();
            if let Some(copy) = crate::resource::made_copy(src) {
                copy.note_read();
            }
            // A source the title fills itself is uploaded first (upstream
            // PR #671): a copy read whatever the host texture held.
            if crate::texture::title_written(&from) {
                crate::texture::upload(list, src, &from);
            }
            // Depth textures shaders also write: what they wrote, first.
            list.twin_use(dst, false, true);
            list.twin_use(src, false, false);
            crate::texture::card_writes(list, dst, &to, None);
            ensure_state(list, dst, COPY_DEST);
            ensure_state(list, src, COPY_SOURCE);
            list.mark_initialized(dst);
            crate::texture::host_written_on(list, dst);
            list.record_op(crate::host::ListOp::CopyRes {
                dst_fmt: to_desc.Format.0 as u32,
                src_fmt: from_desc.Format.0 as u32,
                w: to_desc.Width as u32,
                h: to_desc.Height,
            });
            #[cfg(feature = "diagnostics")]
            list.note_op(|| format!("copy resource {src:?} to {dst:?}"));
            // SAFETY: an open list and live compatible textures.
            unsafe { list.list.CopyResource(&to, &from) };
            with_state(this, |_, s| s.copied_texture());
        } else if let (Some((to, a)), Some((from, b))) = (
            crate::resource::buffer_bytes(dst),
            crate::resource::buffer_bytes(src),
        ) {
            buffer_copy(this, list, to, from, a.min(b) as usize);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, dst, src);
}

extern "system" fn copy_resource_x(this: This, dst: This, src: This, _flags: u32) {
    copy_resource(this, dst, src);
}

/// A copy location as titles pass it, laid out as the host's: a resource,
/// then a subresource index (type 0) or a placed footprint (type 1).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CopyLocation {
    resource: This,
    kind: u32,
    footprint: crate::resource::PlacedFootprint,
}

/// Texture to texture on the GPU; buffer to texture through an upload
/// buffer filled at submission. Texture to buffer (read back) is not done
/// yet.
extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::{D3D12_BOX, D3D12_TEXTURE_COPY_LOCATION};
        use windows::core::Interface;
        const FOOTPRINT: u32 = 1;
        // SAFETY: the title passes both locations (null is tolerated).
        let (Some(list), Some(&dst), Some(&src)) =
            (host_list(this), unsafe { dst.as_ref() }, unsafe {
                src.as_ref()
            })
        else {
            return;
        };
        let Some(mut to) = crate::resource::host_resource(dst.resource) else {
            // Only read-backs (live texture -> placed footprint buffer) proceed when
            // `dst` has no host resource. If `dst` is itself a texture whose host
            // allocation returned `None` (OOM or budget gate), return cleanly.
            if dst.kind != FOOTPRINT || src.kind == FOOTPRINT {
                return;
            }
            // Texture to buffer: a read back. The list copies the texels
            // into a host buffer of ours; once it has run they go to the
            // title's buffer (`HostList::defer_read_back`).
            // The title reads two tiny float targets back every frame (5x1
            // and 1x1 RGBA32F, 80 and 16 bytes: run 90), and read a buffer
            // nobody wrote. `VICTORY_READ_BACK=0` leaves them unmade, as
            // before.
            static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            let made = read_back(list, dst, x, y, z, src, source_box);
            if made.is_ok() {
                with_state(this, |_, s| {
                    s.copied();
                    s.copied_texture();
                });
            }
            if n <= 16 || n.is_multiple_of(4096) || made.is_err() {
                static REFUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if made.is_err() && REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 16 {
                    return;
                }
                let source = crate::resource::host_resource(src.resource).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    format!("{}x{} f{} mips {}", d.Width, d.Height, d.Format.0, d.MipLevels)
                });
                tracing::info!(
                    copies = n,
                    made = ?made,
                    source = ?source,
                    source_kind = src.kind,
                    destination_kind = dst.kind,
                    destination_offset = dst.footprint.offset,
                    destination_bytes = ?dst.footprint.bytes(),
                    "a texture to buffer copy (a read back)"
                );
            }
            return;
        };
        if unlike(dst.resource, src.resource) {
            return;
        }
        let mut from = src;
        let mut to_location = dst;
        let _upload; // keeps the source alive while this call records it
        #[cfg(feature = "diagnostics")]
        let mut read = None;
        let mut host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
        if to_location.kind == FOOTPRINT {
            return;
        }
        let src_tex = if src.kind == FOOTPRINT {
            None
        } else {
            let Some(texture) = crate::resource::host_resource(src.resource) else {
                return;
            };
            let dst_was_demoted = crate::resource::is_demoted_d32(dst.resource);
            if !align_demoted_d32_for_copy(dst.resource, src.resource, "CopyTextureRegion") {
                return;
            }
            if dst_was_demoted && !crate::resource::is_demoted_d32(dst.resource) {
                let Some(refreshed) = crate::resource::host_resource(dst.resource) else {
                    return;
                };
                to = refreshed;
            }
            Some(texture)
        };
        // Adjust subresource indices when `VICTORY_TEXTURE_DROP_MIPS` dropped
        // top mips from either texture.
        let dst_base = crate::resource::made_copy(dst.resource).map_or(0, |c| c.base);
        if dst_base > 0 {
            let sub = to_location.footprint.offset as u32;
            let Some(shifted) = sub.checked_sub(dst_base) else {
                return;
            };
            to_location.footprint.offset = u64::from(shifted);
        }
        if src_tex.is_some() {
            let src_base = crate::resource::made_copy(src.resource).map_or(0, |c| c.base);
            if src_base > 0 {
                let sub = from.footprint.offset as u32;
                let Some(shifted) = sub.checked_sub(src_base) else {
                    return;
                };
                from.footprint.offset = u64::from(shifted);
            }
        }
        // SAFETY: live host destination texture.
        let dst_desc = unsafe { to.GetDesc() };
        if dst_desc.SampleDesc.Count > 1 {
            return;
        }
        let dst_fmt = dst_desc.Format.0 as u32;
        let dst_is_depth = (dst_desc.Flags.0 & 2) != 0
            || matches!(dst_fmt, 19..=22 | 40 | 44..=47 | 55);
        let dst_planes: u32 = if matches!(dst_fmt, 19..=22 | 44..=47) { 2 } else { 1 };
        let dst_mips = u32::from(dst_desc.MipLevels).max(1);
        let dst_layers = if dst_desc.Dimension
            == windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_TEXTURE3D
        {
            1
        } else {
            u32::from(dst_desc.DepthOrArraySize).max(1)
        };
        let dst_sub = to_location.footprint.offset as u32;
        if dst_sub >= dst_mips * dst_layers * dst_planes {
            return;
        }
        let dst_mip = dst_sub % dst_mips;
        let dst_plane = dst_sub / (dst_mips * dst_layers);
        let dst_mw = ((dst_desc.Width >> dst_mip).max(1)) as u32;
        let dst_mh = (dst_desc.Height >> dst_mip).max(1);
        let dst_md = if dst_desc.Dimension
            == windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_TEXTURE3D
        {
            (u32::from(dst_desc.DepthOrArraySize) >> dst_mip).max(1)
        } else {
            1
        };
        let (_, dst_blk) = crate::resource::element(dst_fmt).unwrap_or((1, 1));
        let dst_blk_u = dst_blk.max(1) as u32;
        let dst_mw_a = dst_mw.div_ceil(dst_blk_u) * dst_blk_u;
        let dst_mh_a = dst_mh.div_ceil(dst_blk_u) * dst_blk_u;

        let op_src_fmt;
        let (op_w, op_h);
        if let Some(src_res) = src_tex.as_ref() {
            // SAFETY: live host source texture.
            let src_desc = unsafe { src_res.GetDesc() };
            if src_desc.SampleDesc.Count > 1 {
                return;
            }
            let src_fmt = src_desc.Format.0 as u32;
            let src_is_depth = (src_desc.Flags.0 & 2) != 0
                || matches!(src_fmt, 19..=22 | 40 | 44..=47 | 55);
            let src_planes: u32 = if matches!(src_fmt, 19..=22 | 44..=47) { 2 } else { 1 };
            let src_mips = u32::from(src_desc.MipLevels).max(1);
            let src_layers = if src_desc.Dimension
                == windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_TEXTURE3D
            {
                1
            } else {
                u32::from(src_desc.DepthOrArraySize).max(1)
            };
            let src_sub = from.footprint.offset as u32;
            if src_sub >= src_mips * src_layers * src_planes {
                return;
            }
            if !copy_texture_region_compatible(&dst_desc, dst_sub, &src_desc, src_sub) {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    tracing::warn!(
                        dst = ?dst.resource,
                        src = ?src.resource,
                        dst_fmt,
                        dst_sub,
                        dst_mips = dst_desc.MipLevels,
                        src_fmt,
                        src_sub,
                        src_mips = src_desc.MipLevels,
                        "CopyTextureRegion skipped: incompatible host texture descriptions or subresource"
                    );
                });
                return;
            }
            let src_mip = src_sub % src_mips;
            let src_mw = ((src_desc.Width >> src_mip).max(1)) as u32;
            let src_mh = (src_desc.Height >> src_mip).max(1);
            let src_md = if src_desc.Dimension
                == windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_TEXTURE3D
            {
                (u32::from(src_desc.DepthOrArraySize) >> src_mip).max(1)
            } else {
                1
            };
            let (_, src_blk) = crate::resource::element(src_fmt).unwrap_or((1, 1));
            let src_blk_u = src_blk.max(1) as u32;
            let src_mw_a = src_mw.div_ceil(src_blk_u) * src_blk_u;
            let src_mh_a = src_mh.div_ceil(src_blk_u) * src_blk_u;
            if let Some(b) = host_box {
                // SAFETY: title-supplied box.
                let b = unsafe { *b };
                if b.right <= b.left
                    || b.bottom <= b.top
                    || b.back <= b.front
                    || b.right > src_mw_a
                    || b.bottom > src_mh_a
                    || b.back > src_md
                    || b.left % src_blk_u != 0
                    || b.top % src_blk_u != 0
                    || (b.right % src_blk_u != 0 && b.right != src_mw)
                    || (b.bottom % src_blk_u != 0 && b.bottom != src_mh)
                {
                    return;
                }
            }
            // PC D3D12 forbids non-NULL `pSrcBox` and non-zero offsets on any
            // depth-stencil resource (even when the box covers the whole mip).
            if dst_is_depth || src_is_depth {
                if (x, y, z) != (0, 0, 0)
                    || (src_mw, src_mh, src_md) != (dst_mw, dst_mh, dst_md)
                    || crate::resource::family(src_fmt) != crate::resource::family(dst_fmt)
                    || src_res.as_raw() == to.as_raw()
                {
                    return;
                }
                if let Some(b) = host_box {
                    // SAFETY: validated above.
                    let b = unsafe { *b };
                    if (b.left, b.top, b.front, b.right, b.bottom, b.back)
                        != (0, 0, 0, src_mw, src_mh, src_md)
                    {
                        return;
                    }
                    host_box = None;
                }
            }
            let same_host_res = src_res.as_raw() == to.as_raw();
            if same_host_res && src_sub == dst_sub {
                return;
            }
            if same_host_res || crate::resource::family(src_fmt) != crate::resource::family(dst_fmt) {
                use windows::Win32::Graphics::Direct3D12::*;
                if dst_is_depth || src_is_depth {
                    return;
                }
                let (Some((src_bpe, src_blk)), Some((dst_bpe, dst_blk))) = (
                    crate::resource::element(src_fmt),
                    crate::resource::element(dst_fmt),
                ) else {
                    return;
                };
                if src_bpe != dst_bpe {
                    return;
                }
                let (bw, bh, bd) = match host_box {
                    Some(b) => {
                        // SAFETY: validated above.
                        let b = unsafe { *b };
                        (b.right - b.left, b.bottom - b.top, b.back - b.front)
                    }
                    None => (src_mw, src_mh, src_md),
                };
                let src_blk_u = src_blk.max(1) as u32;
                let dst_blk_u = dst_blk.max(1) as u32;
                let elems_x = bw.div_ceil(src_blk_u);
                let elems_y = bh.div_ceil(src_blk_u);
                let dst_copy_w = elems_x.saturating_mul(dst_blk_u);
                let dst_copy_h = elems_y.saturating_mul(dst_blk_u);
                if x.saturating_add(dst_copy_w) > dst_mw_a
                    || y.saturating_add(dst_copy_h) > dst_mh_a
                    || z.saturating_add(bd) > dst_md
                {
                    return;
                }
                let row_pitch = ((u64::from(elems_x) * src_bpe + 255) & !255) as u32;
                let total_bytes = (u64::from(row_pitch) * u64::from(elems_y) * u64::from(bd)).max(512);
                let Some(host) = crate::host::host() else {
                    return;
                };
                let Some(buf) = host.uav_buffer(total_bytes) else {
                    return;
                };
                static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                    tracing::info!(
                        same_host_res,
                        src_fmt,
                        dst_fmt,
                        bw,
                        bh,
                        dst_copy_w,
                        dst_copy_h,
                        x,
                        y,
                        src_sub,
                        dst_sub,
                        "CopyTextureRegion routed through intermediate buffer"
                    );
                }
                list.end_render_pass();
                list.flush_pending_clears();
                list.flush_buffer_barriers();
                if let Some(copy) = crate::resource::made_copy(src.resource) {
                    copy.note_read();
                }
                list.twin_use(src.resource, false, false);
                if crate::texture::title_written(src_res) {
                    crate::texture::upload(list, src.resource, src_res);
                }
                list.twin_use(dst.resource, false, true);
                crate::texture::card_writes(list, dst.resource, &to, Some(dst.footprint.offset as u32));
                ensure_state(list, src.resource, COPY_SOURCE);
                if !same_host_res {
                    ensure_state(list, dst.resource, COPY_DEST);
                }
                crate::texture::host_written_on(list, dst.resource);
                from.resource = src_res.as_raw().cast_const().cast();
                to_location.resource = to.as_raw().cast_const().cast();
                let partial = x != 0 || y != 0 || z != 0 || host_box.is_some();
                if partial {
                    list.init_placed_for_upload(dst.resource, true);
                } else {
                    list.mark_initialized(dst.resource);
                }
                let to_buf = D3D12_TEXTURE_COPY_LOCATION {
                    // SAFETY: borrowed pointer kept alive via `list.keep(&buf)`.
                    pResource: unsafe { std::mem::transmute_copy(&buf) },
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: src_desc.Format,
                                Width: bw,
                                Height: bh,
                                Depth: bd,
                                RowPitch: row_pitch,
                            },
                        },
                    },
                };
                let from_buf = D3D12_TEXTURE_COPY_LOCATION {
                    // SAFETY: borrowed pointer kept alive via `list.keep(&buf)`.
                    pResource: unsafe { std::mem::transmute_copy(&buf) },
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: dst_desc.Format,
                                Width: dst_copy_w,
                                Height: dst_copy_h,
                                Depth: bd,
                                RowPitch: row_pitch,
                            },
                        },
                    },
                };
                let (common, copy_src, copy_dst) = (
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                );
                list.record_op(crate::host::ListOp::CopyTex {
                    dst_fmt,
                    src_fmt,
                    x,
                    y,
                    w: dst_copy_w,
                    h: dst_copy_h,
                    buffered: true,
                    footprint: false,
                });
                #[cfg(feature = "diagnostics")]
                list.note_op(|| {
                    format!(
                        "buffered copy same={same_host_res} f{src_fmt} ({bw}x{bh} sub {src_sub}) -> f{dst_fmt} ({dst_copy_w}x{dst_copy_h} sub {dst_sub}) at {x},{y},{z}"
                    )
                });
                // SAFETY: open list, live resources, valid placed footprints.
                unsafe {
                    list.list
                        .ResourceBarrier(&[crate::host::transition(&buf, common, copy_dst)]);
                    list.list.CopyTextureRegion(
                        &to_buf,
                        0,
                        0,
                        0,
                        (&raw const from).cast(),
                        host_box,
                    );
                    if same_host_res {
                        ensure_state(list, dst.resource, COPY_DEST);
                    }
                    list.list
                        .ResourceBarrier(&[crate::host::transition(&buf, copy_dst, copy_src)]);
                    list.list.CopyTextureRegion(
                        (&raw const to_location).cast(),
                        x,
                        y,
                        z,
                        &from_buf,
                        None,
                    );
                    list.list
                        .ResourceBarrier(&[crate::host::transition(&buf, copy_src, common)]);
                }
                list.keep(&buf);
                with_state(this, |_, s| s.copied_texture());
                return;
            }
            // Same-family copy: verify coordinates fit inside host destination mip.
            let (cw, ch, cd) = match host_box {
                Some(b) => {
                    // SAFETY: validated above.
                    let b = unsafe { *b };
                    (b.right - b.left, b.bottom - b.top, b.back - b.front)
                }
                None => (src_mw, src_mh, src_md),
            };
            if x.saturating_add(cw) > dst_mw_a
                || y.saturating_add(ch) > dst_mh_a
                || z.saturating_add(cd) > dst_md
            {
                return;
            }
            list.end_render_pass();
            list.flush_pending_clears();
            list.flush_buffer_barriers();
            if let Some(copy) = crate::resource::made_copy(src.resource) {
                copy.note_read();
            }
            list.twin_use(src.resource, false, false);
            if crate::texture::title_written(src_res) {
                crate::texture::upload(list, src.resource, src_res);
            }
            ensure_state(list, src.resource, COPY_SOURCE);
            from.resource = src_res.as_raw().cast_const().cast();
            op_src_fmt = src_fmt;
            (op_w, op_h) = (cw, ch);
        } else {
            // Buffer (placed footprint) to texture upload: validate footprint
            // alignment, depth constraints, and destination bounds.
            let fp = from.footprint;
            let min_pitch = if dst_is_depth { 512 } else { 256 };
            if fp.row_pitch == 0 || !fp.row_pitch.is_multiple_of(min_pitch) {
                return;
            }
            if dst_is_depth {
                if host_box.is_some()
                    || fp.width != dst_mw
                    || fp.height != dst_mh
                    || fp.depth != dst_md
                {
                    return;
                }
                let plane_fmt = match (dst_planes == 2, dst_plane) {
                    (true, 0) => if dst_fmt == 19 { 41 } else { 46 },
                    (true, 1) => 62,
                    _ => dst_fmt,
                };
                if crate::resource::family(fp.format) != crate::resource::family(plane_fmt)
                    && crate::resource::family(fp.format) != crate::resource::family(dst_fmt)
                {
                    return;
                }
                if dst_planes == 2 {
                    from.footprint.format = if dst_plane == 1 { 62 } else { 41 };
                } else {
                    from.footprint.format = dst_fmt;
                }
            } else {
                if crate::resource::family(fp.format) != crate::resource::family(dst_fmt) {
                    return;
                }
                from.footprint.format = dst_fmt;
            }
            let fp_w_a = fp.width.div_ceil(dst_blk_u) * dst_blk_u;
            let fp_h_a = fp.height.div_ceil(dst_blk_u) * dst_blk_u;
            let (cw, ch, cd) = match host_box {
                Some(b) => {
                    // SAFETY: title-supplied box.
                    let b = unsafe { *b };
                    if b.right <= b.left
                        || b.bottom <= b.top
                        || b.back <= b.front
                        || b.right > fp_w_a
                        || b.bottom > fp_h_a
                        || b.back > fp.depth.max(1)
                        || b.left % dst_blk_u != 0
                        || b.top % dst_blk_u != 0
                    {
                        return;
                    }
                    (b.right - b.left, b.bottom - b.top, b.back - b.front)
                }
                None => (fp_w_a, fp_h_a, fp.depth.max(1)),
            };
            if x.saturating_add(cw) > dst_mw_a
                || y.saturating_add(ch) > dst_mh_a
                || z.saturating_add(cd) > dst_md
            {
                return;
            }
            let (Some(host), Some(bytes)) = (crate::host::host(), src.footprint.bytes()) else {
                return;
            };
            let Some(data) = buffer_range(src.resource, src.footprint.offset, bytes) else {
                return;
            };
            let buffer = match list.place_source(data as usize, bytes as usize) {
                Some(buffer) => buffer,
                None => {
                    let Some((buffer, staging)) = list.upload(host, bytes) else {
                        return;
                    };
                    // The list owns this mapped D3D12 upload buffer. Wine can report
                    // its address as MEM_FREE, so use the host-upload path.
                    list.defer_fill(staging, data, bytes as usize);
                    buffer
                }
            };
            from.resource = buffer.as_raw().cast_const().cast();
            from.footprint.offset = 0;
            #[cfg(feature = "diagnostics")]
            {
                // SAFETY: a live buffer.
                read = Some((unsafe { buffer.GetGPUVirtualAddress() }, bytes));
            }
            _upload = buffer;
            op_src_fmt = from.footprint.format;
            (op_w, op_h) = (cw, ch);
        }
        list.end_render_pass();
        list.flush_pending_clears();
        list.flush_buffer_barriers();
        // A depth texture shaders also write: what they wrote, first (the
        // source above too).
        list.twin_use(dst.resource, false, true);
        crate::texture::card_writes(list, dst.resource, &to, Some(dst.footprint.offset as u32));
        ensure_state(list, dst.resource, COPY_DEST);
        crate::texture::host_written_on(list, dst.resource);
        to_location.resource = to.as_raw().cast_const().cast();
        let partial = x != 0 || y != 0 || z != 0 || host_box.is_some();
        if partial {
            list.init_placed_for_upload(dst.resource, true);
        } else {
            list.mark_initialized(dst.resource);
        }
        list.record_op(crate::host::ListOp::CopyTex {
            dst_fmt,
            src_fmt: op_src_fmt,
            x,
            y,
            w: op_w,
            h: op_h,
            buffered: false,
            footprint: src.kind == FOOTPRINT,
        });
        #[cfg(feature = "diagnostics")]
        {
            let text = || {
                // SAFETY: a live texture; the box is the title's or null.
                let (d, b) = unsafe { (to.GetDesc(), host_box.map(|b| *b)) };
                format!(
                    "copy to {:?} {}x{} f{} sub/kind {} at {x},{y},{z} from {:?} kind {} footprint {:?} box {b:?}",
                    dst.resource,
                    d.Width,
                    d.Height,
                    d.Format.0,
                    dst.kind,
                    src.resource,
                    src.kind,
                    (src.kind == FOOTPRINT).then_some(src.footprint)
                )
            };
            match read {
                Some(range) => list.note_read(text, range),
                None => list.note_op(text),
            }
        }
        const _: () =
            assert!(size_of::<CopyLocation>() == size_of::<D3D12_TEXTURE_COPY_LOCATION>());
        // SAFETY: an open list; both locations in the host's layout, naming
        // live resources; the box is the title's (same layout).
        unsafe {
            list.list.CopyTextureRegion(
                (&raw const to_location).cast(),
                x,
                y,
                z,
                (&raw const from).cast(),
                host_box,
            )
        };
        with_state(this, |_, s| s.copied_texture());
    }
    #[cfg(not(windows))]
    let _ = (this, dst, x, y, z, src, source_box);
}

/// Records a texture to buffer copy (a read back) of [`copy_texture_region`]
/// into `list`, or says why not.
#[cfg(windows)]
#[allow(clippy::too_many_arguments)] // the method's own arguments
fn read_back(
    list: &crate::host::HostList,
    dst: CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: CopyLocation,
    source_box: *const [u32; 6],
) -> Result<(), &'static str> {
    use windows::Win32::Graphics::Direct3D12::D3D12_BOX;
    use windows::core::Interface;
    const FOOTPRINT: u32 = 1;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_READ_BACK").is_none_or(|v| v != "0")) {
        return Err("switched off");
    }
    if dst.kind != FOOTPRINT || src.kind == FOOTPRINT {
        return Err("not a texture subresource into a placed footprint");
    }
    if (x, y, z) != (0, 0, 0) {
        return Err("a destination corner other than the footprint's");
    }
    let host = crate::host::host().ok_or("no host")?;
    let (footprint, [size, row, rows, pitch]) = dst.footprint.host_rows().ok_or("an unknown format")?;
    // The title's buffer holds every row at its own pitch.
    let bytes = pitch * (rows - 1) + row;
    let data = buffer_range(dst.resource, dst.footprint.offset, bytes).ok_or("a destination outside its buffer")?;
    let texture = crate::resource::host_resource(src.resource).ok_or("no host texture")?;
    if crate::alias_pool::owned(data as usize, bytes as usize) {
        use windows::Win32::Graphics::Direct3D12::D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT;
        let copy = crate::shadow::find(data as u64, bytes)
            .filter(|s| s.owned() && s.left(data as u64) >= bytes);
        let mut title = dst.footprint;
        title.offset = 0;
        let Some(copy) = copy.filter(|c| {
            title == footprint
                && c.offset(data as u64)
                    .is_multiple_of(u64::from(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT))
        }) else {
            return Err("alias-pool GPU-owned read_back incompatible footprint/alignment");
        };
        list.end_render_pass();
        list.flush_pending_clears();
        if let Some(src_copy) = crate::resource::made_copy(src.resource) {
            src_copy.note_read();
        }
        list.twin_use(src.resource, false, false);
        if crate::texture::title_written(&texture) {
            crate::texture::upload(list, src.resource, &texture);
        }
        ensure_state(list, src.resource, COPY_SOURCE);
        list.keep(&copy.buffer);
        list.buffer_state(&copy.buffer, COPY_DEST);
        list.flush_buffer_barriers();
        let mut from = src;
        from.resource = texture.as_raw().cast_const().cast();
        let mut to = dst;
        to.resource = copy.buffer.as_raw().cast_const().cast();
        title.offset = copy.offset(data as u64);
        to.footprint = title;
        let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
        // SAFETY: open list, live texture in COPY_SOURCE, live owned GPU buffer in COPY_DEST.
        unsafe {
            list.list.CopyTextureRegion(
                (&raw const to).cast(),
                0,
                0,
                0,
                (&raw const from).cast(),
                host_box,
            );
        }
        list.buffer_state(&copy.buffer, crate::host::BUFFER_READ);
        crate::alias_pool::note_on_card_copy();
        return Ok(());
    }
    let buffer = host.read_back_buffer(size).ok_or("no read-back buffer")?;
    list.end_render_pass();
    list.flush_pending_clears();
    list.flush_buffer_barriers();
    if let Some(copy) = crate::resource::made_copy(src.resource) {
        copy.note_read();
    }
    // As a texture source of any copy: what shaders wrote to a depth twin
    // and what the title wrote itself first, then the state.
    list.twin_use(src.resource, false, false);
    if crate::texture::title_written(&texture) {
        crate::texture::upload(list, src.resource, &texture);
    }
    ensure_state(list, src.resource, COPY_SOURCE);
    let mut from = src;
    from.resource = texture.as_raw().cast_const().cast();
    let mut to = dst;
    to.resource = buffer.as_raw().cast_const().cast();
    to.footprint = footprint;
    let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
    #[cfg(feature = "diagnostics")]
    list.note_op(|| {
        format!(
            "read back of {:?} sub {} into buffer {:?}+{:#x}: {rows} rows of {row} bytes",
            src.resource, src.footprint.offset as u32, dst.resource, dst.footprint.offset
        )
    });
    // SAFETY: an open list; both locations in the host's layout (asserted
    // in `copy_texture_region`), naming a live texture and our buffer, which
    // the list keeps until it is reset; the box is the title's.
    unsafe {
        list.list
            .CopyTextureRegion((&raw const to).cast(), 0, 0, 0, (&raw const from).cast(), host_box)
    };
    list.defer_read_back(buffer, data, [row as usize, rows as usize, pitch as usize]);
    Ok(())
}

#[allow(clippy::too_many_arguments)] // the method's own arguments
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

extern "system" fn resolve(
    this: This,
    dst: This,
    dst_sub: u32,
    src: This,
    src_sub: u32,
    format: u32,
) {
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && let (Some(mut to), Some(from)) = (
            crate::resource::host_resource(dst),
            crate::resource::host_resource(src),
        )
    {
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOLVE_MODE_AVERAGE,
        };
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
        const RESOLVE_DEST: u32 = 0x1000;
        const RESOLVE_SOURCE: u32 = 0x2000;
        if unlike(dst, src) {
            return;
        }
        let dst_was_demoted = crate::resource::is_demoted_d32(dst);
        if !align_demoted_d32_for_copy(dst, src, "ResolveSubresource") {
            return;
        }
        if dst_was_demoted && !crate::resource::is_demoted_d32(dst) {
            let Some(refreshed) = crate::resource::host_resource(dst) else {
                return;
            };
            to = refreshed;
        }
        // SAFETY: live host textures.
        let (a, b) = unsafe { (to.GetDesc(), from.GetDesc()) };
        if !resolve_subresource_compatible(&a, dst_sub, &b, src_sub) {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(
                    ?dst,
                    ?src,
                    dst_fmt = a.Format.0,
                    dst_sub,
                    src_fmt = b.Format.0,
                    src_sub,
                    "ResolveSubresource skipped: incompatible host texture descriptions"
                );
            });
            return;
        }
        list.end_render_pass();
        list.flush_pending_clears();
        list.flush_buffer_barriers();
        if let Some(copy) = crate::resource::made_copy(src) {
            copy.note_read();
        }
        // Depth textures shaders also write: what they wrote, first.
        list.twin_use(dst, false, true);
        list.twin_use(src, false, false);
        crate::texture::card_writes(list, dst, &to, Some(dst_sub));
        ensure_state(list, dst, RESOLVE_DEST);
        ensure_state(list, src, RESOLVE_SOURCE);
        crate::texture::host_written_on(list, dst);
        list.record_op(crate::host::ListOp::Resolve {
            dst_fmt: a.Format.0 as u32,
            src_fmt: b.Format.0 as u32,
            fmt: format,
            w: a.Width as u32,
            h: a.Height,
        });
        #[cfg(feature = "diagnostics")]
        list.note_op(|| format!("resolve {src:?} to {dst:?} format {format}"));
        // SAFETY: an open list and live textures; the region is inside both.
        unsafe {
            let format = if crate::resource::stands_in(dst) { a.Format } else { DXGI_FORMAT(format as i32) };
            if (a.Width, a.Height) == (b.Width, b.Height) {
                list.list
                    .ResolveSubresource(&to, dst_sub, &from, src_sub, format);
            } else if let Some(list1) = list.list1.as_ref() {
                // The console clips a larger source to the destination.
                let rect = RECT {
                    left: 0,
                    top: 0,
                    right: a.Width.min(b.Width) as i32,
                    bottom: a.Height.min(b.Height) as i32,
                };
                list1.ResolveSubresourceRegion(
                    &to,
                    dst_sub,
                    0,
                    0,
                    &from,
                    src_sub,
                    Some(&rect),
                    format,
                    D3D12_RESOLVE_MODE_AVERAGE,
                );
            }
        }
        with_state(this, |_, s| s.copied_texture());
    }
    #[cfg(not(windows))]
    let _ = (this, dst, dst_sub, src, src_sub, format);
}

#[repr(C)]
pub(crate) struct Rect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

extern "system" fn clear_rtv(
    this: This,
    handle: u64,
    color: *const [f32; 4],
    count: u32,
    rects: *const Rect,
) {
    #[cfg(windows)]
    {
        let (Some(list), Some(record)) = (host_list(this), crate::descriptor::rtv_record(handle))
        else {
            return;
        };
        let (Some(texture), Some(host)) = (
            crate::resource::host_resource(record.resource),
            crate::host::host(),
        ) else {
            return;
        };
        // SAFETY: the title passes four floats (null is tolerated).
        let Some(color) = (unsafe { color.as_ref() }) else {
            return;
        };
        let rects = (count > 0 && !rects.is_null()).then(|| {
            // SAFETY: the title passes `count` rectangles, laid out as the host's.
            unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
        });
        const RENDER_TARGET: u32 = 0x4;
        if crate::host::legal_state(&texture, RENDER_TARGET) != RENDER_TARGET {
            static REPORTED: std::sync::Once = std::sync::Once::new();
            REPORTED.call_once(|| tracing::warn!(resource = ?record.resource, "title render target clear has no writable host view"));
            return;
        }
        list.end_render_pass();
        list.flush_buffer_barriers();
        let desc = record.desc();
        // SAFETY: an open list, a fresh view of a live texture.
        unsafe {
            if let Some((transitioned, before)) = list.transition(record.resource, RENDER_TARGET) {
                use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES as State;
                list.list.ResourceBarrier(&[crate::host::transition(
                    &transitioned,
                    State(before as i32),
                    State(RENDER_TARGET as i32),
                )]);
            }
            let folded = rects.is_none()
                && list.queue_full_clear_rtv(record.resource, desc.as_ref(), *color);
            if !folded {
                list.flush_pending_clears_for_resource(record.resource, 0);
                let rtv = host.rtv(Some(&texture), desc.as_ref());
                list.list.ClearRenderTargetView(rtv, color, rects);
                if rects.is_none() {
                    list.mark_initialized(record.resource);
                }
            }
        }
        list.record_op(crate::host::ListOp::ClearRtv { rects: count });
        with_state(this, |_, s| s.copied_texture());
    }
    #[cfg(not(windows))]
    let _ = (this, handle, color, count, rects);
}

/// `ClearDepthStencilView(handle, flags, depth, stencil, count, rects)`;
/// flags: 1 depth, 2 stencil.
extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::D3D12_CLEAR_FLAGS;
        let (Some(list), Some(record)) = (host_list(this), crate::descriptor::dsv_record(handle))
        else {
            return;
        };
        if flags & 2 != 0 {
            crate::resource::mark_stencil_used(record.resource);
        }
        let clear_flags = if crate::resource::is_demoted_d32(record.resource) {
            flags & 1
        } else {
            flags & 3
        };
        if clear_flags == 0 {
            return;
        }
        let (Some(texture), Some(host)) = (
            crate::resource::host_resource(record.resource),
            crate::host::host(),
        ) else {
            return;
        };
        let rects = (count > 0 && !rects.is_null()).then(|| {
            // SAFETY: the title passes `count` rectangles, laid out as the host's.
            unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
        });
        const DEPTH_WRITE: u32 = 0x10;
        list.end_render_pass();
        list.flush_buffer_barriers();
        // A depth texture shaders also write: what they wrote, first (the
        // clear may be of one slice or of some rectangles).
        list.twin_use(record.resource, false, true);
        if let Some((transitioned, before)) = list.transition(record.resource, DEPTH_WRITE) {
            use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES as State;
            // SAFETY: an open list and a live texture.
            unsafe {
                list.list.ResourceBarrier(&[crate::host::transition(
                    &transitioned,
                    State(before as i32),
                    State(DEPTH_WRITE as i32),
                )]);
            }
        }
        if crate::resource::depth_and_unordered(record.resource) {
            crate::resource::DEPTH_UNORDERED[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let desc = record.depth_desc();
        let folded = rects.is_none()
            && list.queue_full_clear_dsv(record.resource, desc.as_ref(), clear_flags, depth, stencil);
        if !folded {
            list.flush_pending_clears_for_resource(record.resource, 0);
            let dsv = host.dsv(&texture, desc.as_ref());
            // SAFETY: an open list, a fresh view of a live texture.
            unsafe {
                list.list
                    .ClearDepthStencilView(dsv, D3D12_CLEAR_FLAGS(clear_flags as i32), depth, stencil, rects)
            };
            if rects.is_none() {
                list.mark_initialized(record.resource);
            }
        }
        list.record_op(crate::host::ListOp::ClearDsv {
            flags: clear_flags,
            rects: count,
        });
        with_state(this, |_, s| s.copied_texture());
    }
    #[cfg(not(windows))]
    let _ = (this, handle, flags, depth, stencil, count, rects);
}

/// `CopyMemoryToMemoryX(destination, source, size, flags)`: GPU addresses
/// are title memory, copied at submission like buffer copies (if mapped).
extern "system" fn copy_memory(this: This, dst: u64, src: u64, len: u64, _flags: u32) {
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && dst != 0
        && src != 0
    {
        let len = len as usize;
        if len > 0
            && !copy_fed(list, dst, src, len as u64)
            && !list.place_copy(dst as usize, src as usize, len)
        {
            list.defer(move || {
                if crate::texture::committed(src as *const u8, len)
                    && crate::texture::committed(dst as *const u8, len)
                {
                    // SAFETY: both ranges are committed title memory.
                    unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len) };
                    crate::heapfeed::layer_wrote(dst as usize, len);
                }
            });
        }
        with_state(this, |_, s| s.copied());
    }
    #[cfg(not(windows))]
    let _ = (this, dst, src, len);
}

/// `DriverHintX(feature, value)`: no hints for the host.
extern "system" fn driver_hint(_: This, _feature: u64, _value: u64) -> u64 {
    0
}

/// `DispatchX(x, y, z, flags)`: a dispatch with console flags, which the
/// host has no use for (the ray-tracing builder dispatches this way).
extern "system" fn dispatch_x(this: This, x: u32, y: u32, z: u32, _flags: u32) {
    #[cfg(windows)]
    state::dispatch(this, x, y, z);
    #[cfg(not(windows))]
    {
        let _ = (this, x, y, z);
        count_dispatch();
    }
}

/// `BeginQuery`/`EndQuery(heap, type, index)`: queries are answered when
/// resolved.
extern "system" fn query_mark(_: This, _heap: This, _kind: u32, _index: u32) {}

/// `ResolveQueryData(heap, type, first, count, buffer, offset)`: writes
/// each query's result into the buffer once the list has run. Timestamps
/// (type 2) are the GPU clock then; occlusion counts (0) say a million
/// samples passed and binary occlusion (1) visible, so nothing is culled
/// by a query.
/// shortcut: no query runs on the host GPU; results are plausible values,
/// not measured ones (time spans come out as the submission's length).
extern "system" fn resolve_queries(
    this: This,
    _heap: This,
    kind: u32,
    _first: u32,
    count: u32,
    buffer: This,
    offset: u64,
) {
    const OCCLUSION: u32 = 0;
    const BINARY: u32 = 1;
    const TIMESTAMP: u32 = 2;
    const PIPELINE_STATISTICS: u32 = 3;
    let Some((data, size)) = crate::resource::buffer_bytes(buffer) else {
        return;
    };
    let (what, bytes) = match kind {
        OCCLUSION => (Written::Value(1 << 20), 8),
        BINARY => (Written::Value(1), 8),
        TIMESTAMP => (Written::GpuTimestamp, 8),
        PIPELINE_STATISTICS => (Written::Value(0), 88),
        _ => (Written::Value(0), 16),
    };
    if offset + u64::from(count) * bytes > size {
        return;
    }
    for i in 0..u64::from(count) {
        // Wider results are written as 8-byte pieces.
        for piece in 0..bytes / 8 {
            // SAFETY: inside the buffer, checked above.
            let at = unsafe { data.add((offset + i * bytes + piece * 8) as usize) };
            let what = if piece == 0 { what } else { Written::Value(0) };
            defer_write(this, at as u64, what, 8);
        }
    }
}

/// IUnknown 3, object 4, device child 1, allocator 2.
static ALLOCATOR_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<ALLOCATOR, 24>());
    f[0] = allocator_query as *const ();
    f[2] = allocator_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = allocator_reset as *const (); // 0x40
    f[9] = object::ignore as *const (); // 0x48 allocation callback
    Table(f)
};

extern "system" fn set_pipeline(this: This, pipeline: This) {
    crate::pipeline::bound(pipeline);
    #[cfg(windows)]
    with_state(this, |_, state| state.set_pipeline(pipeline));
    #[cfg(not(windows))]
    let _ = this;
}

/// Pipeline syncs: waits for earlier work and cache flushes, at the top or
/// bottom of the pipe `(flags, control, address, size)`. Host lists order
/// their own work and every submission is waited for, so there is nothing
/// to do.
extern "system" fn sync(this: This, _flags: u32, _control: u32, _address: u64, _size: u64) {
    #[cfg(windows)]
    with_state(this, |_, s| s.synced());
    #[cfg(not(windows))]
    let _ = this;
}

/// Reset with console flags `(allocator, pipeline, flags)`; the flags only
/// tune the console's command memory.
extern "system" fn reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    reset(this, allocator, pipeline)
}

/// Newer lists' 0x4a0 `(size, alignment) -> pointer`: memory the list
/// owns until it is reset, which the CPU writes and the GPU reads at the
/// same address; null on failure. The title's BVH builder puts
/// its instance descriptions there (and wrote through our old
/// `E_NOTIMPL` as a pointer).
extern "system" fn allocate_upload(this: This, size: u64, alignment: u64) -> *mut u8 {
    let Ok(raw_align) = usize::try_from(alignment) else {
        return std::ptr::null_mut();
    };
    if this.is_null() || (raw_align != 0 && !raw_align.is_power_of_two()) {
        return std::ptr::null_mut();
    }
    let align = raw_align.max(16);
    let Some(len) = usize::try_from(size).ok().and_then(|s| s.checked_add(align)) else {
        return std::ptr::null_mut();
    };
    let mut block = vec![0u8; len];
    let start = block.as_mut_ptr();
    let offset = start.align_offset(align);
    if offset >= align {
        return std::ptr::null_mut();
    }
    // SAFETY: `offset < align` and `len == size + align`, so `size` bytes fit after `at`.
    let at = unsafe { start.add(offset) };
    // SAFETY: the title passes one of our lists.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    // Moving the vector keeps its heap block where it is.
    uploads.lock().unwrap_or_else(|e| e.into_inner()).push(block);
    at
}

/// Draw state the host has no use for (root signatures: ours come with
/// the pipeline; depth order and shading rate hints): any arguments,
/// nothing returned.
extern "system" fn ignored_state(_: This) {}

/// The title's draw state (decision 0007, step 3), kept for its draws or
/// set on the host list at once. Without a host GPU these do nothing.
#[cfg(windows)]
mod state {
    use super::{This, with_state};
    use crate::draw::{IndexView, VertexView};
    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

    /// `count` items at `items`, or none.
    fn items<'a, T>(items: *const T, count: u32) -> &'a [T] {
        if items.is_null() || count == 0 {
            return &[];
        }
        // SAFETY: the title passes `count` items.
        unsafe { std::slice::from_raw_parts(items, count as usize) }
    }

    pub(super) extern "system" fn topology(this: This, topology: u32) {
        with_state(this, |list, s| s.set_topology(list, topology));
    }
    pub(super) extern "system" fn viewports(
        this: This,
        count: u32,
        viewports: *const D3D12_VIEWPORT,
    ) {
        // (Through the draw state, which keeps them for the host list
        // that continues this one after a cut: `State::replay`.)
        with_state(this, |list, s| s.set_viewports(list, items(viewports, count)));
    }
    pub(super) extern "system" fn scissors(this: This, count: u32, rects: *const RECT) {
        with_state(this, |list, s| s.set_scissors(list, items(rects, count)));
    }
    pub(super) extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
        with_state(this, |list, s| {
            // SAFETY: the title passes four floats or null.
            s.set_blend_factor(list, unsafe { factor.as_ref() })
        });
    }
    pub(super) extern "system" fn stencil_ref(this: This, reference: u32) {
        with_state(this, |list, s| s.set_stencil_ref(list, reference));
    }
    pub(super) extern "system" fn depth_bounds(this: This, min: f32, max: f32) {
        with_state(this, |list, s| s.set_depth_bounds(list, min, max));
    }
    pub(super) extern "system" fn heaps(this: This, count: u32, heaps: *const This) {
        with_state(this, |_, s| s.set_heaps(items(heaps, count)));
    }
    pub(super) extern "system" fn compute_table(this: This, slot: u32, handle: u64) {
        with_state(this, |_, s| s.set_table(true, slot, handle));
    }
    pub(super) extern "system" fn graphics_table(this: This, slot: u32, handle: u64) {
        with_state(this, |_, s| s.set_table(false, slot, handle));
    }
    pub(super) extern "system" fn compute_constant(this: This, slot: u32, value: u32, offset: u32) {
        with_state(this, |_, s| s.set_constants(true, slot, &[value], offset));
    }
    pub(super) extern "system" fn graphics_constant(
        this: This,
        slot: u32,
        value: u32,
        offset: u32,
    ) {
        with_state(this, |_, s| s.set_constants(false, slot, &[value], offset));
    }
    pub(super) extern "system" fn compute_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        with_state(this, |_, s| {
            s.set_constants(true, slot, items(values, count), offset)
        });
    }
    pub(super) extern "system" fn graphics_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        with_state(this, |_, s| {
            s.set_constants(false, slot, items(values, count), offset)
        });
    }
    /// Root constant buffer, shader resource and unordered access views.
    pub(super) extern "system" fn compute_view(this: This, slot: u32, address: u64) {
        with_state(this, |_, s| s.set_view(true, slot, address));
    }
    pub(super) extern "system" fn graphics_view(this: This, slot: u32, address: u64) {
        with_state(this, |_, s| s.set_view(false, slot, address));
    }
    pub(super) extern "system" fn index_buffer(this: This, view: *const IndexView) {
        // SAFETY: the title passes a view or null.
        with_state(this, |_, s| s.set_index_buffer(unsafe { view.as_ref() }));
    }
    pub(super) extern "system" fn vertex_buffers(
        this: This,
        start: u32,
        count: u32,
        views: *const VertexView,
    ) {
        with_state(this, |_, s| {
            if views.is_null() {
                s.clear_vertex_buffers(start, count);
            } else {
                s.set_vertex_buffers(start, items(views, count));
            }
        });
    }
    /// `(count, handles, one range, depth)`: with one range, the handles
    /// follow the first at the render target view size (128 bytes).
    pub(super) extern "system" fn targets(
        this: This,
        count: u32,
        handles: *const u64,
        one_range: i32,
        depth: *const u64,
    ) {
        let handles: Vec<u64> = if one_range != 0 && !handles.is_null() {
            // SAFETY: the title passes the first handle.
            let first = unsafe { *handles };
            (0..u64::from(count)).map(|i| first + 128 * i).collect()
        } else {
            items(handles, count).to_vec()
        };
        // SAFETY: the title passes a handle or null.
        let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
        with_state(this, |list, s| s.set_targets(list, &handles, depth));
    }
    pub(super) extern "system" fn draw(
        this: This,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        super::count_draw();
        with_state(this, |list, s| {
            s.draw(list, vertices, instances, first, first_instance)
        });
    }
    pub(super) extern "system" fn dispatch(this: This, x: u32, y: u32, z: u32) {
        super::count_dispatch();
        with_state(this, |list, s| s.dispatch(list, x, y, z));
    }
    /// `DispatchMesh(x, y, z)` (the PC method of List6); the title's mesh
    /// programs take `x` groups only.
    pub(super) extern "system" fn dispatch_mesh(this: This, x: u32, y: u32, z: u32) {
        super::count_draw();
        if y * z != 1 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(x, y, z, "a mesh dispatch with y or z groups"));
        }
        with_state(this, |list, s| s.dispatch_mesh(list, x));
    }
    /// `DispatchMeshX(x, flags, indirect arguments, payload)`.
    /// shortcut: dispatches whose group count is in GPU memory (indirect)
    /// are dropped; make them ExecuteIndirect when the title uses them.
    pub(super) extern "system" fn dispatch_mesh_x(
        this: This,
        x: u32,
        _flags: u64,
        indirect: u64,
        _payload: u64,
    ) {
        super::count_draw();
        if indirect != 0 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("indirect mesh dispatches dropped"));
            return;
        }
        with_state(this, |list, s| s.dispatch_mesh(list, x));
    }
    pub(super) extern "system" fn draw_indexed(
        this: This,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        super::count_draw();
        with_state(this, |list, s| {
            s.draw_indexed(list, indices, instances, first, base, first_instance)
        });
    }
}

/// Without a host GPU every draw state call is ignored.
#[cfg(not(windows))]
mod state {
    pub(super) use super::dispatch;
    pub(super) use super::draw;
    pub(super) use super::draw as draw_indexed;
    pub(super) use super::draw as dispatch_mesh;
    pub(super) use super::draw as dispatch_mesh_x;
    pub(super) use super::ignored_state as blend_factor;
    pub(super) use super::ignored_state as compute_constant;
    pub(super) use super::ignored_state as compute_constants;
    pub(super) use super::ignored_state as compute_table;
    pub(super) use super::ignored_state as compute_view;
    pub(super) use super::ignored_state as graphics_constant;
    pub(super) use super::ignored_state as graphics_constants;
    pub(super) use super::ignored_state as graphics_table;
    pub(super) use super::ignored_state as graphics_view;
    pub(super) use super::ignored_state as heaps;
    pub(super) use super::ignored_state as index_buffer;
    pub(super) use super::ignored_state as scissors;
    pub(super) use super::ignored_state as stencil_ref;
    pub(super) use super::ignored_state as depth_bounds;
    pub(super) use super::ignored_state as targets;
    pub(super) use super::ignored_state as topology;
    pub(super) use super::ignored_state as vertex_buffers;
    pub(super) use super::ignored_state as viewports;
}

fn count_draw() {
    DRAWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Draws of the kinds the host does not run yet (indirect, mesh), and
/// dispatches, counted per frame for the log.
/// shortcut: dropped until their shaders translate (decision 0007).
#[cfg(not(windows))]
extern "system" fn draw(_: This) {
    count_draw();
}

/// `ExecuteIndirect(signature, max count, arguments, offset, count buffer,
/// offset)`. The title's signatures (title+0x2479466, 2026-11-24)
/// hold one argument each: draw (stride 16), indexed draw (20), dispatch
/// (12), mesh dispatch (12), and the console's single-pass dispatch, type
/// 105 (stride 12: the three group counts; its flags live in the
/// signature, the title passes none), run as a plain dispatch. They run
/// through the host's indirect execution (`State::execute_indirect`).
/// shortcut: signatures that change root arguments are dropped (logged
/// once per signature).
extern "system" fn execute_indirect(
    this: This,
    signature: This,
    max: u32,
    arguments: This,
    offset: u64,
    count: This,
    count_offset: u64,
) {
    count_draw();
    let Some((stride, args)) = crate::signature::layout(signature) else {
        return;
    };
    let address = crate::resource::buffer_bytes(arguments).map(|(p, _)| p as u64 + offset);
    let counter = crate::resource::buffer_bytes(count).map(|(p, _)| p as u64 + count_offset);
    let mut ran = false;
    #[cfg(windows)]
    if let ([[kind, ..]], Some(address)) = (args, address)
        && (count.is_null() || counter.is_some())
    {
        const DISPATCH: u32 = 2;
        const DISPATCH_SINGLE: u32 = 105;
        let kind = if *kind == DISPATCH_SINGLE { DISPATCH } else { *kind };
        with_state(this, |list, s| {
            ran = s.execute_indirect(list, (kind, stride, max), address, counter);
        });
    } else {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::pipeline::note_why(format!(
            "indirect signature {args:?}: arguments in a buffer {}, count in a buffer {}",
            address.is_some(),
            count.is_null() || counter.is_some()
        ));
    }
    if ran {
        return;
    }
    INDIRECT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    #[cfg(windows)]
    crate::profiler::add(crate::profiler::Metric::IndirectCalls, 1);
    static SEEN: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&(signature as usize)) {
        seen.push(signature as usize);
        tracing::info!(
            stride,
            ?args,
            max,
            address = ?address.map(|a| format!("{a:#x}")),
            counted = !count.is_null(),
            "indirect execution dropped (first time for this signature)"
        );
    }
}

/// Indirect executions dropped since the last call.
pub(crate) fn take_indirect() -> u64 {
    INDIRECT.swap(0, std::sync::atomic::Ordering::Relaxed)
}
static INDIRECT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn count_dispatch() {
    DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}
#[cfg(not(windows))]
extern "system" fn dispatch(_: This) {
    count_dispatch();
}
static DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DISPATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Draws (any kind, mesh and indirect included) and compute dispatches
/// recorded since the last call.
pub(crate) fn take_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (DRAWS.swap(0, Relaxed), DISPATCHES.swap(0, Relaxed))
}

/// A GPU wait for a memory value: the list's commands after it run when
/// the 32 or 64 bits at `address` compare as asked with `reference`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ValueWait {
    address: u64,
    comparison: u32,
    reference: u64,
    wide: bool,
}

impl ValueWait {
    /// Whether the memory holds what is waited for now.
    /// shortcut: the comparison codes are taken to be the comparison
    /// functions' (1 never .. 8 always, value against reference); one not
    /// known counts as met, and so does memory that is not mapped.
    ///
    /// The value is read through the kernel, which reports memory that is
    /// not there instead of faulting (as the copies of title memory are
    /// read, `crate::host::copy_mapped`). Asking Windows first whether the
    /// memory is committed (`VirtualQuery`) walks the page tables to the
    /// end of the region: the title keeps these values in a 1.1 GB
    /// allocation (0xd00000000), where one question took about 8 ms, and a
    /// queue asks at every submission and every signal, for each queue that
    /// stands at a wait (the title has five queues). That was
    /// 1.0-2.2 s of every cutscene frame on the thread that submits (runs
    /// 36-49: "between its submissions ... kernel"; 47 of 110 looks at
    /// that thread in run 49 found it in this question).
    /// `VICTORY_WAIT_ASK=1` asks first, as before.
    pub(crate) fn met(&self) -> bool {
        #[cfg(all(windows, feature = "diagnostics"))]
        let started = std::time::Instant::now();
        let met = self.holds();
        #[cfg(all(windows, feature = "diagnostics"))]
        {
            use crate::copystat::{C, add};
            add(C::WaitChecks, 1);
            add(C::WaitCheckNs, started.elapsed().as_nanos() as u64);
        }
        met
    }

    fn holds(&self) -> bool {
        let bytes = if self.wide { 8 } else { 4 };
        if self.address == 0 {
            return true;
        }
        static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *ASK.get_or_init(|| std::env::var_os("VICTORY_WAIT_ASK").is_some_and(|v| v == "1"))
            && !crate::texture::committed(self.address as *const u8, bytes)
        {
            return true;
        }
        // The low `bytes` bytes; the rest stays zero.
        let mut raw = [0u8; 8];
        if !crate::host::read_into(self.address as *const u8, &mut raw[..bytes]) {
            return true;
        }
        self.holds_for(u64::from_le_bytes(raw))
    }

    /// Where the value waited for is: address and bytes.
    #[cfg(windows)]
    pub(crate) fn place(&self) -> (usize, usize) {
        (self.address as usize, if self.wide { 8 } else { 4 })
    }

    /// Whether the wait is met with `value` at its address (its low half
    /// for a 32-bit wait).
    pub(crate) fn holds_for(&self, value: u64) -> bool {
        let (value, reference) = if self.wide {
            (value, self.reference)
        } else {
            (value & 0xFFFF_FFFF, self.reference & 0xFFFF_FFFF)
        };
        match self.comparison {
            1 => false,
            2 => value < reference,
            3 => value == reference,
            4 => value <= reference,
            5 => value > reference,
            6 => value != reference,
            7 => value >= reference,
            _ => true,
        }
    }
}

/// The waits lists recorded since their last reset, by list.
static VALUE_WAITS: std::sync::Mutex<Vec<(usize, ValueWait)>> = std::sync::Mutex::new(Vec::new());

/// The waits of the submitted `lists` that are not met yet (taken from
/// them): what the console's GPU would stop at. The title orders work
/// between its queues this way (the title: the compute queue's
/// lighting passes wait for a value the graphics queue's depth pass writes
/// at the bottom of the pipe; run at once, they read a cleared depth
/// buffer and nothing was lit).
/// shortcut: a wait holds its whole list (and submission) back, not only
/// the commands after it.
pub(crate) fn unmet_waits(lists: &[This]) -> Vec<ValueWait> {
    let mut waits = VALUE_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    let mut unmet = Vec::new();
    waits.retain(|&(list, wait)| {
        if !lists.iter().any(|&l| l as usize == list) {
            return true;
        }
        if !wait.met() {
            unmet.push(wait);
        }
        false
    });
    unmet
}

/// The waits each of the submitted `lists` recorded (taken from them),
/// met or not, at the list's first place in the submission.
#[cfg(windows)]
pub(crate) fn waits_by_list(lists: &[This]) -> Vec<Vec<ValueWait>> {
    let mut waits = VALUE_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    let mut by = vec![Vec::new(); lists.len()];
    waits.retain(|&(list, wait)| {
        match lists.iter().position(|&l| l as usize == list) {
            Some(i) => {
                by[i].push(wait);
                false
            }
            None => true,
        }
    });
    by
}

fn wait_for(this: This, address: u64, comparison: u32, reference: u64, wide: bool) {
    let wait = ValueWait {
        address,
        comparison,
        reference,
        wide,
    };
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 12 {
        tracing::info!(
            address = format_args!("{address:#x}"),
            comparison,
            reference,
            wide,
            met = wait.met(),
            "a list waits for a memory value"
        );
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    if let Some(host) = host_list(this) {
        crate::capture::op(std::ptr::from_ref(host) as usize, || {
            format!(
                "WAIT VALUE at {address:#x} comparison {comparison} reference {reference:#x} wide {wide} met {}",
                wait.met()
            )
        });
    }
    // The list is cut here, and the wait stands before what follows.
    #[cfg(windows)]
    if crate::queue::cuts() {
        cut(this, wait);
        return;
    }
    VALUE_WAITS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((this as usize, wait));
}
extern "system" fn wait_value(this: This, address: u64, comparison: u32, reference: u64) {
    wait_for(this, address, comparison, reference, false);
}
extern "system" fn wait_value64(this: This, address: u64, comparison: u32, reference: u64) {
    wait_for(this, address, comparison, reference, true);
}

/// Whether `barrier_groups` translates whole-resource `GROUP_TEXTURE` layout
/// transitions into legacy `HostList::transition` barriers (`VICTORY_BARRIER_TEX=0`
/// disables for A/B). Required when `async compute off` (`subrender`) merges
/// compute/graphics passes that sample UAV/RTV outputs bindlessly.
#[cfg(windows)]
fn barrier_tex_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BARRIER_TEX").is_none_or(|v| v != "0"))
}

/// Maps a DX12 Enhanced Barrier `D3D12_BARRIER_LAYOUT` (+ target access bits)
/// to a non-`COMMON` legacy `D3D12_RESOURCE_STATES` mask. Returns `None` for
/// `UNDEFINED` / `DISPLAYED` or `COMMON` without explicit access so ULC
/// compression is preserved.
#[cfg(windows)]
fn barrier_layout_state(layout: u32, access: u32) -> Option<u32> {
    const ACCESS_UNORDERED_ACCESS: u32 = 0x10;
    const ACCESS_DEPTH_READ: u32 = 0x40;
    const ACCESS_SHADER_RESOURCE: u32 = 0x80;
    const ACCESS_COPY_DEST: u32 = 0x400;
    const ACCESS_COPY_SOURCE: u32 = 0x800;
    const ACCESS_NO_ACCESS: u32 = 0x8000_0000;
    const SHADER_RESOURCE: u32 = 0x40 | 0x80;
    let read_mask = |acc: u32| -> u32 {
        let mut s = 0u32;
        if acc & ACCESS_DEPTH_READ != 0 {
            s |= 0x20;
        }
        if acc & ACCESS_SHADER_RESOURCE != 0 {
            s |= SHADER_RESOURCE;
        }
        if acc & ACCESS_COPY_SOURCE != 0 {
            s |= 0x800;
        }
        s
    };
    match layout {
        // COMMON / DIRECT_QUEUE_COMMON / COMPUTE_QUEUE_COMMON: only translate
        // explicit non-COMMON target accesses so ULC decompression is never forced.
        0 | 18 | 24 => {
            if access == 0 || access == ACCESS_NO_ACCESS {
                None
            } else if access & ACCESS_UNORDERED_ACCESS != 0 {
                Some(0x8)
            } else if access & ACCESS_COPY_DEST != 0 {
                Some(0x400)
            } else {
                let s = read_mask(access);
                (s != 0).then_some(s)
            }
        }
        // GENERIC_READ / DIRECT_QUEUE_GENERIC_READ / COMPUTE_QUEUE_GENERIC_READ
        1 | 19 | 25 => {
            let s = read_mask(access);
            Some(if s != 0 { s } else { SHADER_RESOURCE })
        }
        2 => Some(0x4),            // RENDER_TARGET
        3 | 20 | 26 => Some(0x8),  // UNORDERED_ACCESS (any/direct/compute)
        4 => Some(0x10),           // DEPTH_STENCIL_WRITE
        5 => Some(if access & ACCESS_SHADER_RESOURCE != 0 {
            0x20 | SHADER_RESOURCE
        } else {
            0x20
        }), // DEPTH_STENCIL_READ
        6 | 21 | 27 => Some(SHADER_RESOURCE), // SHADER_RESOURCE (any/direct/compute)
        7 | 22 | 28 => Some(0x800),           // COPY_SOURCE
        8 | 23 | 29 => Some(0x400),           // COPY_DEST
        9 => Some(0x2000),                    // RESOLVE_SOURCE
        10 => Some(0x1000),                   // RESOLVE_DEST
        _ => None,
    }
}

#[cfg(windows)]
fn is_whole_subresource_range(
    sub: [u32; 6],
    copy: Option<&crate::resource::HostTexture>,
) -> bool {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    };
    const ALL_SUBRESOURCES: u32 = u32::MAX;
    if sub[1] == 0 {
        if sub[0] == ALL_SUBRESOURCES {
            return true;
        }
        if sub[0] == 0
            && let Some(copy) = copy
        {
            // SAFETY: live host texture.
            let d = unsafe { copy.texture.GetDesc() };
            let non_ds = (d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0) == 0;
            let one_slice = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D
                || d.DepthOrArraySize <= 1;
            return non_ds && d.MipLevels <= 1 && one_slice;
        }
        return false;
    }
    if sub[0] == 0
        && sub[2] == 0
        && sub[4] == 0
        && let Some(copy) = copy
    {
        // SAFETY: live host texture.
        let d = unsafe { copy.texture.GetDesc() };
        let non_ds = (d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0) == 0;
        let all_slices = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D
            || sub[3] >= u32::from(d.DepthOrArraySize);
        let all_planes = non_ds || sub[5] >= 2;
        return sub[1] >= u32::from(d.MipLevels) && all_slices && all_planes;
    }
    false
}

/// The enhanced barriers `(group count, groups)`: buffer, texture and
/// global barriers with layouts instead of states.
extern "system" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    // Diagnostics: counted, and left out under `VICTORY_BARRIER_TEST=groups`.
    #[cfg(all(windows, feature = "diagnostics"))]
    if count > 0 {
        crate::copystat::add(crate::copystat::C::WaitsForGroups, 1);
        if crate::copystat::barrier_test() & 1 != 0 {
            return;
        }
    }
    #[cfg(windows)]
    if count > 0
        && let Some(list) = host_list(this)
    {
        list.end_render_pass();
        list.flush_pending_clears();
        list.flush_buffer_barriers();
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_ALIASING_BARRIER, D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_BARRIER_0,
            D3D12_RESOURCE_BARRIER_FLAG_NONE, D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
            D3D12_RESOURCE_STATES, ID3D12Resource,
        };
        use windows::core::Interface;
        let pool_on = crate::poolheap::enabled();
        let tex_on = barrier_tex_enabled();
        let mut need_aliasing = false;
        let mut discard_targets: Vec<(This, u32)> = Vec::new();
        let mut tex_moves: Vec<(This, u32)> = Vec::new();
        let mut twin_ops: Vec<(This, bool)> = Vec::new();
        if (pool_on || tex_on) && !groups.is_null() {
            const MOST_GROUPS: usize = 256;
            const MOST_RECORDS: usize = 1024;
            const GROUP_TEXTURE: u32 = 1;
            const GROUP_BUFFER: u32 = 2;
            const LAYOUT_UNDEFINED: u32 = u32::MAX;
            const FLAG_DISCARD: u32 = 1;
            #[repr(C)]
            struct Group {
                kind: u32,
                count: u32,
                records: *const u8,
            }
            #[repr(C)]
            struct BufferRecord {
                sync: [u32; 2],
                access: [u32; 2],
                resource: usize,
                offset: u64,
                size: u64,
            }
            #[repr(C)]
            struct TextureRecord {
                sync: [u32; 2],
                access: [u32; 2],
                layout: [u32; 2],
                resource: usize,
                sub: [u32; 6],
                flags: u32,
                _pad: u32,
            }
            const _: () = assert!(size_of::<Group>() == 16);
            const _: () = assert!(size_of::<BufferRecord>() == 40);
            const _: () = assert!(size_of::<TextureRecord>() == 64);
            let n_groups = (count as usize).min(MOST_GROUPS);
            // SAFETY: title passes `count` contiguous `D3D12_BARRIER_GROUP` structs.
            let slice = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), n_groups) };
            for g in slice {
                if g.count == 0 || g.records.is_null() {
                    continue;
                }
                let n = (g.count as usize).min(MOST_RECORDS);
                match g.kind {
                    GROUP_TEXTURE => {
                        // SAFETY: title passes `g.count` `D3D12_TEXTURE_BARRIER` records.
                        let recs = unsafe {
                            std::slice::from_raw_parts(g.records.cast::<TextureRecord>(), n)
                        };
                        for rec in recs {
                            if rec.resource == 0 {
                                continue;
                            }
                            let res = rec.resource as This;
                            let is_undef = rec.layout[0] == LAYOUT_UNDEFINED;
                            let made = crate::resource::made_copy(res);
                            let is_whole = is_whole_subresource_range(rec.sub, made.as_deref());
                            if pool_on && is_undef {
                                if let Some(copy) = made.as_ref() {
                                    if copy.pool_heap {
                                        need_aliasing = true;
                                        if rec.flags & FLAG_DISCARD != 0 && is_whole {
                                            let writable = match rec.layout[1] {
                                                2 => Some(0x4u32),
                                                3 | 20 | 26 => Some(0x8u32),
                                                4 => Some(0x10u32),
                                                _ => None,
                                            };
                                            if let Some(state) = writable {
                                                discard_targets.push((res, state));
                                            }
                                        }
                                    }
                                } else if crate::resource::resource_address(res)
                                    .is_some_and(|a| crate::alias_pool::pool_range_of(a).is_some())
                                {
                                    need_aliasing = true;
                                }
                            }
                            if tex_on && is_whole && rec.layout[0] != rec.layout[1] {
                                const ACCESS_UAV: u32 = 0x10;
                                let is_uav = |layout: u32, access: u32| {
                                    matches!(layout, 3 | 20 | 26)
                                        || (matches!(layout, 0 | 18 | 24)
                                            && access != 0x8000_0000
                                            && access & ACCESS_UAV != 0)
                                };
                                let into_uav = is_uav(rec.layout[1], rec.access[1]);
                                let from_uav = is_uav(rec.layout[0], rec.access[0]);
                                if crate::resource::twin(res).is_some() {
                                    if into_uav {
                                        twin_ops.push((res, true));
                                        continue;
                                    }
                                    if from_uav {
                                        twin_ops.push((res, false));
                                    }
                                }
                                if let (Some(state), Some(copy)) =
                                    (barrier_layout_state(rec.layout[1], rec.access[1]), made)
                                {
                                    let legal = crate::host::legal_state(&copy.texture, state);
                                    if legal != 0 {
                                        tex_moves.push((res, legal));
                                    }
                                }
                            }
                        }
                    }
                    GROUP_BUFFER if pool_on => {
                        // SAFETY: title passes `g.count` `D3D12_BUFFER_BARRIER` records.
                        let recs = unsafe {
                            std::slice::from_raw_parts(g.records.cast::<BufferRecord>(), n)
                        };
                        for rec in recs {
                            if rec.resource != 0
                                && crate::resource::buffer_bytes(rec.resource as This)
                                    .is_some_and(|(p, _)| {
                                        crate::alias_pool::pool_range_of(p as usize).is_some()
                                    })
                            {
                                need_aliasing = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        for (res, colour) in twin_ops {
            list.twin_use(res, colour, colour);
        }
        // SAFETY: the same layout; no resource named.
        let uav = unsafe { std::mem::transmute::<Barrier, D3D12_RESOURCE_BARRIER>(UAV_BARRIER) };
        let mut host_barriers: Vec<D3D12_RESOURCE_BARRIER> =
            Vec::with_capacity(2 + tex_moves.len() + discard_targets.len());
        let mut keep_tex: Vec<ID3D12Resource> = Vec::with_capacity(tex_moves.len());
        let mut seen_raw: Vec<usize> = Vec::with_capacity(tex_moves.len());
        host_barriers.push(uav);
        if need_aliasing {
            crate::poolheap::note_aliasing_barrier();
            host_barriers.push(D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                        pResourceBefore: std::mem::ManuallyDrop::new(None),
                        pResourceAfter: std::mem::ManuallyDrop::new(None),
                    }),
                },
            });
        }
        let mut push_tr = |texture: ID3D12Resource, before: u32, after: u32| {
            let raw = texture.as_raw() as usize;
            if seen_raw.contains(&raw) {
                // SAFETY: open list and live retained resources in `keep_tex`.
                unsafe { list.list.ResourceBarrier(&host_barriers) };
                host_barriers.clear();
                keep_tex.clear();
                seen_raw.clear();
            }
            seen_raw.push(raw);
            host_barriers.push(crate::host::transition(
                &texture,
                D3D12_RESOURCE_STATES(before as i32),
                D3D12_RESOURCE_STATES(after as i32),
            ));
            keep_tex.push(texture);
        };
        for (res, state) in tex_moves {
            if let Some((texture, before)) = list.transition(res, state)
                && before != state
            {
                push_tr(texture, before, state);
            }
        }
        let mut ready_discards: Vec<std::sync::Arc<crate::resource::HostTexture>> = Vec::new();
        for (res, state) in discard_targets {
            if let Some(copy) = crate::resource::made_copy(res) {
                let legal = crate::host::legal_state(&copy.texture, state);
                if !matches!(legal, 0x4 | 0x8 | 0x10) {
                    continue;
                }
                if let Some((texture, before)) = list.transition(res, legal)
                    && before != legal
                {
                    push_tr(texture, before, legal);
                }
                ready_discards.push(copy);
            }
        }
        if !host_barriers.is_empty() {
            // SAFETY: open list; live textures retained by `keep_tex` and `ready_discards`.
            unsafe { list.list.ResourceBarrier(&host_barriers) };
        }
        drop(keep_tex);
        for copy in ready_discards {
            // SAFETY: open list outside render pass; texture is in writable state.
            unsafe { list.list.DiscardResource(&copy.texture, None) };
            copy.needs_init
                .store(false, std::sync::atomic::Ordering::Release);
        }
        with_state(this, |_, s| s.synced());
    }
    #[cfg(not(windows))]
    let _ = (this, count, groups);
}

/// The bottom-of-pipe value writes `(address, value, flush, flags)`, 32 and
/// 64 bits: done when the list has run, as the GPU would. Flag 1 writes the
/// GPU timestamp instead (64-bit form), flag 2 the system timestamp.
extern "system" fn write32(this: This, address: u64, value: u32, _flush: u32, _flags: u32) {
    defer_write(this, address, Written::Value(u64::from(value)), 4);
    value_written(this, address, u64::from(value));
}
extern "system" fn write64(this: This, address: u64, value: u64, _flush: u32, flags: u32) {
    const GPU_TIMESTAMP: u32 = 1;
    const SYSTEM_TIMESTAMP: u32 = 2;
    let what = match flags {
        GPU_TIMESTAMP => Written::GpuTimestamp,
        SYSTEM_TIMESTAMP => Written::SystemTimestamp,
        _ => Written::Value(value),
    };
    defer_write(this, address, what, 8);
    if let Written::Value(value) = what {
        value_written(this, address, value);
    }
}

/// The title wrote a value at the bottom of the pipe (not a timestamp, not
/// a query result): listed (diagnostics), and with `VICTORY_CUT_WRITES=1`
/// the host list is cut right behind it, so that the value is stored when
/// the card has run the list up to there, as on the console, and not when
/// the whole list has run. Lists of other queues wait for these values
/// (the title: the compute list that builds the depth pyramid
/// waits for one, and the meshlet culling of the same frame reads that
/// pyramid). Off by default: every such write then ends a host list, and
/// each part is a submission of its own.
fn value_written(this: This, address: u64, value: u64) {
    #[cfg(windows)]
    {
        if address == 0 || this.is_null() {
            return;
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = value;
        #[cfg(feature = "diagnostics")]
        if let Some(host) = host_list(this) {
            crate::capture::op(std::ptr::from_ref(host) as usize, || {
                format!("WRITE VALUE at {address:#x} value {value:#x}")
            });
        }
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_CUT_WRITES").is_some_and(|v| v == "1"))
            || !crate::queue::cuts()
        {
            return;
        }
        // SAFETY: the title passes one of our lists; a list is recorded by
        // one thread at a time and is not submitted while it records.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        let Some(current) = list.host.as_ref() else {
            return;
        };
        let Some(fresh) = fresh_list() else {
            return;
        };
        if list.host_state != HostState::Closed {
            current.close();
            list.host_state = HostState::Closed;
        }
        if let Some(done) = list.host.replace(fresh) {
            list.host_state = HostState::OpenRecording;
            // The part so far keeps its waits; nothing stands before the
            // next one but this part itself.
            let waits = std::mem::take(&mut list.gate);
            list.earlier.push(Part { waits, host: done });
        }
        if let Some(host) = list.host.as_ref() {
            list.state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .replay(host);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, address, value);
}

fn defer_write(this: This, address: u64, what: Written, bytes: usize) {
    if address == 0 {
        return;
    }
    #[cfg(windows)]
    if let Some(list) = host_list(this) {
        list.defer_write(address as *mut u8, what, bytes);
        with_state(this, |_, s| s.copied());
        return;
    }
    let _ = this;
    // Without a host GPU nothing runs later: write now.
    what.write(address as *mut u8, bytes);
}

/// The list methods by their slot in older titles' lists (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, list 1, graphics list 96
/// (59 as on PC, then console ones), then versions 1-6 (6 + 1 + 1 + 11 + 3
/// + 13): 140 slots.
const METHODS: [(usize, *const ()); 52] = [
    (0, list_query as *const ()),
    (2, list_release as *const ()),
    (7, object::parent_device as *const ()),      // 0x38
    (8, list_type as *const ()),                  // 0x40
    (9, close as *const ()),                      // 0x48
    (10, reset as *const ()),                     // 0x50
    (12, state::draw as *const ()),               // 0x60 instanced
    (13, state::draw_indexed as *const ()),       // 0x68 indexed
    (14, state::dispatch as *const ()),           // 0x70
    (15, copy_buffer_region as *const ()),        // 0x78
    (16, copy_texture_region as *const ()),       // 0x80
    (17, copy_resource as *const ()),             // 0x88
    (19, resolve as *const ()),                   // 0x98
    (20, state::topology as *const ()),           // 0xa0
    (21, state::viewports as *const ()),          // 0xa8
    (22, state::scissors as *const ()),           // 0xb0
    (23, state::blend_factor as *const ()),       // 0xb8
    (24, state::stencil_ref as *const ()),        // 0xc0
    (25, set_pipeline as *const ()),              // 0xc8
    (26, barrier as *const ()),                   // 0xd0
    (32, state::heaps as *const ()),              // 0x100
    (33, ignored_state as *const ()),             // 0x108 compute root signature
    (34, ignored_state as *const ()),             // 0x110 graphics root signature
    (35, state::compute_table as *const ()),      // 0x118
    (36, state::graphics_table as *const ()),     // 0x120
    (37, state::compute_constant as *const ()),   // 0x128
    (38, state::graphics_constant as *const ()),  // 0x130
    (39, state::compute_constants as *const ()),  // 0x138
    (40, state::graphics_constants as *const ()), // 0x140
    (41, state::compute_view as *const ()),       // 0x148 CBV
    (42, state::graphics_view as *const ()),      // 0x150 CBV
    (43, state::compute_view as *const ()),       // 0x158 SRV
    (44, state::graphics_view as *const ()),      // 0x160 SRV
    (45, state::compute_view as *const ()),       // 0x168 UAV
    (46, state::graphics_view as *const ()),      // 0x170 UAV
    (47, state::index_buffer as *const ()),       // 0x178
    (48, state::vertex_buffers as *const ()),     // 0x180
    (50, state::targets as *const ()),            // 0x190
    (51, clear_dsv as *const ()),                 // 0x198
    (52, clear_rtv as *const ()),                 // 0x1a0
    (59, execute_indirect as *const ()),          // 0x1d8 indirect
    (60, copy_memory as *const ()),               // 0x1e0
    (68, state::depth_bounds as *const ()),       // 0x220 depth bounds
    (69, write32 as *const ()),                   // 0x228
    (70, write64 as *const ()),                   // 0x230
    (71, wait_value as *const ()),                // 0x238, 32 bits
    (72, wait_value64 as *const ()),              // 0x240, 64 bits
    (73, ignored_state as *const ()),             // 0x248 pixel shader depth order
    (83, copy_texture_region_x as *const ()),     // 0x298
    (84, copy_resource_x as *const ()),           // 0x2a0
    (124, ignored_state as *const ()),            // 0x3e0 shading rate
    (127, state::dispatch_mesh as *const ()),     // 0x3f8 mesh dispatch
];
/// The rest of [`METHODS`], kept apart only to stay readable.
const MORE_METHODS: [(usize, *const ()); 9] = [
    (28, query_mark as *const ()),             // 0xe0 BeginQuery
    (29, query_mark as *const ()),             // 0xe8 EndQuery
    (30, resolve_queries as *const ()),        // 0xf0
    (78, dispatch_x as *const ()),             // 0x270
    (98, state::dispatch_mesh_x as *const ()), // 0x310
    (99, driver_hint as *const ()),            // 0x318
    // Pipeline syncs at the top and bottom of the pipe, 0x408 and 0x410.
    (129, sync as *const ()),
    (130, sync as *const ()),
    (137, reset_x as *const ()), // 0x448
];

/// Newer titles' lists have two more methods in the console part of the
/// base list, after the clears (0x198/0x1a0 as before) and before
/// ExecuteIndirect, which moved from 0x1d8 to 0x1e8: every slot from 0x1d8
/// on is two later (taken here as starting exactly at 0x1d8). Inferred from
/// The title's call shapes: ExecuteIndirect 0x1e8, bottom-of-pipe
/// writes 0x238/0x240, waits 0x248/0x250, depth bounds 0x230, shading rate
/// 0x3f0/0x400, syncs 0x418/0x420, ResetX 0x458 (asserts on failure).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 59 { slot + 2 } else { slot }
}

/// Methods only newer titles' lists have. 0x490: the enhanced barrier
/// `(group count, groups)`, with 16-byte groups `(type, count, barriers)`
/// and 40-byte buffer barriers (title+0x95e0 builds them). 0x470 `(u64)`,
/// called from the title's state flush with its result unused.
/// shortcut: 0x470's purpose is unknown; ignored until a title shows it
/// matters.
const NEWER_METHODS: [(usize, *const ()); 3] = [
    (142, ignored_state as *const ()),
    (146, barrier_groups as *const ()),
    (148, allocate_upload as *const ()),
];

const fn list_table(newer: bool) -> [*const (); 160] {
    let mut f = object::d3d12_object(object::missing_table::<LIST, 160>());
    let mut i = 0;
    while i < METHODS.len() + MORE_METHODS.len() {
        let (slot, method) = if i < METHODS.len() {
            METHODS[i]
        } else {
            MORE_METHODS[i - METHODS.len()]
        };
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    let mut i = 0;
    while newer && i < NEWER_METHODS.len() {
        f[NEWER_METHODS[i].0] = NEWER_METHODS[i].1;
        i += 1;
    }
    f
}

/// Every slot up to the limit exists and logs, for the methods newer
/// titles add.
static LIST_FUNCTIONS: Table<160> = Table(list_table(false));
static NEWER_LIST_FUNCTIONS: Table<160> = Table(list_table(true));

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    #[test]
    fn every_inline_command_falls_back_to_the_table() {
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        let hr = create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list);
        assert_eq!(hr, S_OK);
        // What the title's inline draw checks: put < draw limit.
        // SAFETY: the list is 0x560 bytes.
        let (put, draw_limit, api_limit) = unsafe {
            let at = |o: usize| list.cast::<u8>().add(o).cast::<u64>().read();
            (at(0x18), at(0x28), at(0x30))
        };
        assert!(put >= draw_limit && put >= api_limit);
        // The console's ID3D12GraphicsCommandList6, as the title asks.
        let mut same = null;
        assert_eq!(list_query(list, &LIST_IIDS[7], &mut same), S_OK);
        assert_eq!(same, list);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x10)(list), 1);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x40)(list), 0);
        assert_eq!(
            slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list),
            S_OK
        );
        // List-owned upload memory: aligned, writable, gone at reset.
        let p = allocate_upload(list, 40, 0x100);
        assert!(!p.is_null() && (p as usize).is_multiple_of(0x100));
        // SAFETY: 40 bytes were handed out.
        unsafe { p.write_bytes(0xab, 40) };
        let p0 = allocate_upload(list, 16, 0);
        assert!(!p0.is_null() && (p0 as usize).is_multiple_of(16));
        let p4 = allocate_upload(list, 16, 4);
        assert!(!p4.is_null() && (p4 as usize).is_multiple_of(16));
        let p4k = allocate_upload(list, 32, 4096);
        assert!(!p4k.is_null() && (p4k as usize).is_multiple_of(4096));
        assert!(allocate_upload(list, 8, 12).is_null(), "sub-16 non-power-of-two rejected");
        assert!(allocate_upload(list, 8, 0x30).is_null(), "not a power of two");
        assert!(allocate_upload(list, 8, u64::MAX).is_null(), "overflow alignment rejected");
        assert_eq!(reset(list, allocator, null), S_OK);
        // SAFETY: the list is ours.
        assert!(unsafe { &(*list.cast::<List>()).uploads }.lock().unwrap().is_empty());
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
    }

    #[cfg(windows)]
    #[test]
    fn copy_resource_and_region_compatibility_guards_planes_mips_and_families() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        };
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};

        let tex2d = |w: u64, h: u32, mips: u16, fmt: i32, samples: u32| D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: w,
            Height: h,
            DepthOrArraySize: 1,
            MipLevels: mips,
            Format: DXGI_FORMAT(fmt),
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: samples,
                Quality: 0,
            },
            ..Default::default()
        };

        let d32s8_typeless = tex2d(1280, 720, 1, 19, 1); // R32G8X24_TYPELESS (2 planes)
        let d32s8_typed = tex2d(1280, 720, 1, 20, 1); // D32_FLOAT_S8X24_UINT (2 planes)
        let d32_typeless = tex2d(1280, 720, 1, 39, 1); // R32_TYPELESS (1 plane)
        let d32_typed = tex2d(1280, 720, 1, 40, 1); // D32_FLOAT (1 plane)
        let d24s8_typeless = tex2d(1280, 720, 1, 44, 1); // R24G8_TYPELESS (2 planes)

        // Same family pairs are compatible.
        assert!(copy_resource_compatible(&d32s8_typeless, &d32s8_typeless));
        assert!(copy_resource_compatible(&d32s8_typeless, &d32s8_typed));
        assert!(copy_resource_compatible(&d32_typeless, &d32_typed));

        // 2-plane depth-stencil vs 1-plane demoted D32 MUST be rejected (fixes igd12um64xeh.dll+0x1dbfe0).
        assert!(!copy_resource_compatible(&d32s8_typeless, &d32_typeless));
        assert!(!copy_resource_compatible(&d32_typeless, &d32s8_typeless));
        assert!(!copy_resource_compatible(&d24s8_typeless, &d32_typeless));
        assert!(!copy_texture_region_compatible(&d32s8_typeless, 0, &d32_typeless, 0));
        assert!(!resolve_subresource_compatible(&d32s8_typeless, 0, &d32_typeless, 0));

        // Subresource plane bounds: stencil plane (sub=1) valid on D32S8, invalid on 1-plane D32.
        assert!(copy_texture_region_compatible(&d32s8_typeless, 1, &d32s8_typeless, 1));
        assert!(!copy_texture_region_compatible(&d32_typeless, 1, &d32_typeless, 1));

        // Stand-in / promoted format family mismatches and drop-mips / sample mismatches.
        let rgba8_unorm = tex2d(1024, 1024, 10, 28, 1);
        let rgba8_typeless = tex2d(1024, 1024, 10, 27, 1);
        let rgba8_dropped = tex2d(256, 256, 8, 28, 1);
        let rgba8_msaa4 = tex2d(1024, 1024, 1, 28, 4);
        let rgba16f = tex2d(1024, 1024, 1, 10, 1);
        let rgb9e5 = tex2d(1024, 1024, 1, 67, 1);
        let bgra8_typeless = tex2d(1024, 1024, 1, 90, 1);
        let bgrx8_srgb = tex2d(1024, 1024, 1, 93, 1);

        assert!(copy_resource_compatible(&rgba8_unorm, &rgba8_typeless));
        assert!(!copy_resource_compatible(&rgba8_unorm, &rgba8_dropped));
        assert!(!copy_resource_compatible(&rgba8_unorm, &rgba8_msaa4));
        assert!(!copy_resource_compatible(&rgba16f, &rgb9e5));
        assert!(!copy_resource_compatible(&bgra8_typeless, &bgrx8_srgb));

        // Non-depth block-compressed <-> same-block-width uncompressed CopyTextureRegion stays allowed.
        let r32g32b32a32 = tex2d(64, 64, 1, 3, 1);
        let bc3 = tex2d(256, 256, 1, 77, 1);
        assert!(copy_texture_region_compatible(&bc3, 0, &r32g32b32a32, 0));
    }

    #[cfg(windows)]
    #[test]
    fn texture_state_mutating_commands_invalidate_memo_epoch() {
        if crate::host::host().is_none() {
            return;
        }
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator), S_OK);
        let mut list = null;
        assert_eq!(create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list), S_OK);

        let rtv_a = crate::resource::test_texture_2d(64, 64, 28, 1, 1);
        let rtv_b = crate::resource::test_texture_2d(64, 64, 28, 1, 1);
        let msaa = crate::resource::test_texture_2d(64, 64, 28, 4, 1);
        let dsv = crate::resource::test_texture_2d(64, 64, 40, 1, 2);

        let mut rtv_slot = [0u64; 16];
        let mut dsv_slot = [0u64; 16];
        let rtv_handle = rtv_slot.as_mut_ptr() as u64;
        let dsv_handle = dsv_slot.as_mut_ptr() as u64;
        crate::descriptor::create_rtv(null, rtv_a, null.cast(), rtv_handle);
        crate::descriptor::create_dsv(null, dsv, null.cast(), dsv_handle);

        let epoch = || {
            let mut e = 0;
            with_state(list, |_, s| e = s.memo_epoch());
            e
        };

        let e0 = epoch();
        let color = [0.0f32; 4];
        clear_rtv(list, rtv_handle, &color, 0, null.cast());
        let e1 = epoch();
        assert_ne!(e1, e0, "clear_rtv must bump memo_epoch");

        clear_dsv(list, dsv_handle, 1, 1.0, 0, 0, null.cast());
        let e2 = epoch();
        assert_ne!(e2, e1, "clear_dsv must bump memo_epoch");

        copy_resource(list, rtv_b, rtv_a);
        let e3 = epoch();
        assert_ne!(e3, e2, "texture copy_resource must bump memo_epoch");

        let dst_loc = CopyLocation {
            resource: rtv_b,
            kind: 0,
            footprint: crate::resource::PlacedFootprint {
                offset: 0,
                format: 0,
                width: 0,
                height: 0,
                depth: 0,
                row_pitch: 0,
            },
        };
        let src_loc = CopyLocation {
            resource: rtv_a,
            ..dst_loc
        };
        copy_texture_region(list, &dst_loc, 0, 0, 0, &src_loc, null.cast());
        let e4 = epoch();
        assert_ne!(e4, e3, "copy_texture_region must bump memo_epoch");

        resolve(list, rtv_b, 0, msaa, 0, 28);
        let e5 = epoch();
        assert_ne!(e5, e4, "resolve must bump memo_epoch");

        let hl = host_list(list).expect("host list");
        assert!(!hl.ensure_states_batched(&[]));
        assert!(hl.ensure_states_batched(&[(rtv_b, 0x4)]));
        assert!(!hl.ensure_states_batched(&[(rtv_b, 0x4)]));
        assert!(hl.ensure_states_batched(&[(rtv_b, 0x40 | 0x80)]));

        assert_eq!(close(list), S_OK);
        assert_eq!(reset(list, allocator, null), S_OK);
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        for obj in [dsv, msaa, rtv_b, rtv_a, list, allocator] {
            let _ = release(obj);
        }
    }

    #[cfg(windows)]
    static IDLE_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[cfg(windows)]
    #[test]
    fn idle_pool_and_single_reset_lifecycle_prevent_double_reset() {
        let _guard = IDLE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert!(IDLE_MOST.0 >= 384, "IDLE_MOST count must be >= 384");
        assert!(IDLE_MOST.1 >= (384 << 20), "IDLE_MOST bytes must be >= 384 MiB");
        assert_eq!(
            reset_host_action(HostState::OpenFresh),
            (false, false, HostState::OpenRecording)
        );
        assert_eq!(
            reset_host_action(HostState::Closed),
            (false, true, HostState::OpenRecording)
        );
        assert_eq!(
            reset_host_action(HostState::OpenRecording),
            (true, true, HostState::OpenRecording)
        );

        let Some(host) = crate::host::host() else {
            return;
        };
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator), S_OK);
        let mut list = null;
        assert_eq!(create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list), S_OK);

        // Close and detach (lazy=false): fresh host list is parked OpenFresh,
        // so `reset()` MUST NOT invoke a second D3D12 `HostList::reset()`.
        assert_eq!(close(list), S_OK);
        // SAFETY: `list` is one of our live `List` instances.
        let list_ref = unsafe { &mut *list.cast_mut().cast::<List>() };
        let old = take_host(list_ref, false).expect("detached host");
        assert_eq!(list_ref.host_state, HostState::OpenFresh);
        let before = list_ref.host.as_ref().unwrap().reset_count();
        assert_eq!(reset(list, allocator, null), S_OK);
        assert_eq!(list_ref.host_state, HostState::OpenRecording);
        assert_eq!(
            list_ref.host.as_ref().unwrap().reset_count(),
            before,
            "eager recycled list must NOT reset a second time on title reset()"
        );

        // Recycle the detached list once: resets ONCE on keep_idle, then lazy
        // acquisition on `reset()` must also avoid a second reset.
        let detached = Detached {
            host: old,
            _uploads: Vec::new(),
            _state: Default::default(),
        };
        let detached_before = detached.host().reset_count();
        // Clear IDLE first so we deterministically pop this recycled list.
        {
            let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
            idle.0.clear();
            idle.1 = 0;
        }
        recycle_landed(vec![detached], &[0]);
        assert_eq!(close(list), S_OK);
        let old2 = take_host(list_ref, true).expect("lazy detach");
        assert!(list_ref.host.is_none());
        let recycled = host_for_recording().expect("popped from IDLE");
        assert_eq!(
            recycled.reset_count(),
            detached_before + 1,
            "keep_idle must reset a recycled list exactly once"
        );
        list_ref.host = Some(recycled);
        list_ref.host_state = HostState::OpenFresh;
        assert_eq!(reset(list, allocator, null), S_OK);
        assert_eq!(
            list_ref.host.as_ref().unwrap().reset_count(),
            detached_before + 1,
            "lazy reset() must NOT call host.reset() a second time"
        );
        drop(old2);
        assert_eq!(host.log_messages(), None);

        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
    }

    #[test]
    fn barrier_needs_sync_catches_aliasing_uav_ulc_common_and_write_leaves() {
        let mk = |kind: u32, flags: u32, before: u32, after: u32| Barrier {
            kind,
            flags,
            first: std::ptr::null(),
            second: 0xffff_ffff | (u64::from(before) << 32),
            last: u64::from(after),
        };
        // Non-empty host barriers always sync.
        assert!(barrier_needs_sync(false, &[]));
        // Empty / pure read-to-read transition or BEGIN_ONLY split barrier skips sync.
        assert!(!barrier_needs_sync(true, &[]));
        assert!(!barrier_needs_sync(true, &[mk(0, 0, 0x80, 0x40)]));
        assert!(!barrier_needs_sync(true, &[mk(0, 1, 0x8, 0x80)]));
        // Aliasing (kind=1) and UAV (kind=2) MUST sync even when host is empty.
        assert!(barrier_needs_sync(true, &[mk(1, 0, 0, 0)]));
        assert!(barrier_needs_sync(true, &[mk(2, 0, 0, 0)]));
        // ULC-elided `-> COMMON` (after=0) and `COMMON ->` (before=0) MUST sync.
        assert!(barrier_needs_sync(true, &[mk(0, 0, 0x80, 0)]));
        assert!(barrier_needs_sync(true, &[mk(0, 0, 0, 0x200)]));
        // Leaving a writable state (UAV=0x8, RTV=0x4, DEPTH_WRITE=0x10, COPY_DEST=0x400) MUST sync.
        assert!(barrier_needs_sync(true, &[mk(0, 0, 0x8, 0x80)]));
        assert!(barrier_needs_sync(true, &[mk(0, 0, 0x4, 0x80)]));
        assert!(barrier_needs_sync(true, &[mk(0, 0, 0x10, 0x20)]));
        assert!(barrier_needs_sync(true, &[mk(0, 0, 0x400, 0x80)]));
    }

    #[cfg(windows)]
    #[test]
    fn barrier_groups_syncs_state_and_closes_dirty_indirect_batch() {
        let Some(_host) = crate::host::host() else {
            return;
        };
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        assert_eq!(
            create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list),
            S_OK
        );
        let epoch_before = {
            // SAFETY: `list` is one of our live `List` instances.
            let state = unsafe { &(*list.cast::<List>()).state };
            state.lock().unwrap().memo_epoch()
        };
        barrier_groups(list, 0, std::ptr::null());
        let epoch_zero = {
            let state = unsafe { &(*list.cast::<List>()).state };
            state.lock().unwrap().memo_epoch()
        };
        assert_eq!(epoch_zero, epoch_before, "count=0 barrier_groups must not sync");

        barrier_groups(list, 1, std::ptr::null());
        let epoch_after = {
            let state = unsafe { &(*list.cast::<List>()).state };
            state.lock().unwrap().memo_epoch()
        };
        assert_ne!(
            epoch_after, epoch_before,
            "count>0 barrier_groups must call State::synced()"
        );

        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
    }

    #[cfg(windows)]
    #[test]
    fn idle_state_pool_and_host_list_reset_reuse_cleanly() {
        let _guard = IDLE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // 1. `IDLE_STATES` pool recycles and clears `draw::State` in place.
        let mut st = crate::draw::State::default();
        st.set_pipeline(0x1234 as This);
        st.forget_host();
        assert_ne!(st.memo_epoch(), 0);
        assert!(return_idle_state(st));
        let reused = take_idle_state();
        assert_eq!(reused.memo_epoch(), 0);

        // 2. `HostList::reset` clears held COM/deferred state in place (`clear_in_place`),
        //    and `recycle_tagged` separates reset vs drop work while reusing `IDLE_STATES`.
        let Some(host) = crate::host::host() else {
            return;
        };
        let _ = host.log_messages();
        let host_list = host.new_list().expect("host list");
        let buf = host.uav_buffer(256).expect("uav buffer");
        host_list.keep(&buf);
        host_list.close();
        host_list.reset();
        let _ = crate::host::HostList::take_last_reset_phases();
        assert_eq!(host_list.reset_count(), 1);
        host_list.close();

        let detached = Detached {
            host: host_list,
            _uploads: vec![vec![1, 2, 3, 4]],
            _state: reused,
        };
        let (_reset_us, _drop_us, dropped) = recycle_tagged(vec![(detached, true)], true);
        assert!(dropped <= 1);
        if dropped == 0 {
            drop(host_for_recording());
        }
        assert_eq!(host.log_messages(), None);
    }

    #[cfg(windows)]
    #[test]
    fn barrier_layout_state_maps_known_layouts_and_preserves_ulc_common() {
        assert_eq!(barrier_layout_state(0, 0), None);
        assert_eq!(barrier_layout_state(18, 0), None);
        assert_eq!(barrier_layout_state(24, 0x8000_0000), None);
        assert_eq!(barrier_layout_state(18, 0x80), Some(0xC0));
        assert_eq!(barrier_layout_state(0, 0x10), Some(0x8));
        assert_eq!(barrier_layout_state(u32::MAX, 0), None);
        assert_eq!(barrier_layout_state(31, 0), None);
        assert_eq!(barrier_layout_state(2, 0), Some(0x4));
        assert_eq!(barrier_layout_state(3, 0), Some(0x8));
        assert_eq!(barrier_layout_state(20, 0), Some(0x8));
        assert_eq!(barrier_layout_state(26, 0), Some(0x8));
        assert_eq!(barrier_layout_state(6, 0x80), Some(0xC0));
        assert_eq!(barrier_layout_state(19, 0x40 | 0x80), Some(0xE0));
        assert_eq!(barrier_layout_state(5, 0x80), Some(0xE0));
        assert_eq!(barrier_layout_state(5, 0x40), Some(0x20));
        assert!(is_whole_subresource_range([u32::MAX, 0, 0, 0, 0, 0], None));
        assert!(!is_whole_subresource_range([0, 0, 0, 0, 0, 0], None));
    }
}
