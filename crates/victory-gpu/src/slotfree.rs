//! Deferred view-slot freeing (`VICTORY_HOOK_VIEW_FREE=1`): holds slots freed via
//! `desc_view_pool_free` until 3 frames and all in-flight submissions referencing
//! them have completed, then nulls the host descriptor (dropping stale VRAM
//! immediately) before returning the slot to the title's free list.

use std::collections::VecDeque;
use std::sync::{LazyLock, Mutex, RwLock};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

const FRAMES: u64 = 3;
const LIMIT: usize = 65_536;

struct Waiting {
    slot: u64,
    frame: u64,
    stamp: u64,
}

static QUEUE: Mutex<VecDeque<Waiting>> = Mutex::new(VecDeque::new());
static WAITING: LazyLock<RwLock<crate::turbo::FastSet<u64>>> =
    LazyLock::new(|| RwLock::new(crate::turbo::FastSet::default()));
static WAITING_COUNT: AtomicUsize = AtomicUsize::new(0);
static PUSH: AtomicUsize = AtomicUsize::new(0);
// [0]=deferred, [1]=pushed, [2]=early, [3]=most_waiting
static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

#[inline]
pub(crate) fn is_waiting(handle: u64) -> bool {
    if WAITING_COUNT.load(Relaxed) == 0 {
        return false;
    }
    WAITING.read().unwrap_or_else(|e| e.into_inner()).contains(&handle)
}

pub fn placed(push: usize) {
    PUSH.store(push, Relaxed);
}

pub fn defer(slot: u64) {
    if slot == 0 {
        return;
    }
    // Register in `WAITING` before clearing the title tag so concurrent
    // `sync_heaps` / `mirror` / `classify_bindless_slot` keep the live host
    // descriptor intact for in-flight submissions until `send()` returns it.
    {
        let mut w = WAITING.write().unwrap_or_else(|e| e.into_inner());
        w.insert(slot);
        WAITING_COUNT.store(w.len(), Relaxed);
    }
    // SAFETY: title freed this slot and cannot reallocate it until `push_fn(slot)`.
    // Zeroing the tag now stops `heap_textures` from uploading dead unmapped textures.
    unsafe { (slot as *mut u32).write_unaligned(0) };
    crate::descriptor::view_slot_freed(slot);
    STATS[0].fetch_add(1, Relaxed);
    let frame = crate::frame::current();
    {
        let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        q.push_back(Waiting {
            slot,
            frame,
            stamp: 0,
        });
        STATS[3].fetch_max(q.len() as u64, Relaxed);
    }
    send();
}

pub(crate) fn send() {
    let push = PUSH.load(Relaxed);
    if push == 0 {
        return;
    }
    let frame = crate::frame::current();
    let (started, finished) = (crate::host::started_count(), crate::host::finished_count());
    let mut ready = Vec::new();
    let mut early = 0u64;
    {
        let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        if q.is_empty() {
            return;
        }
        for w in q.iter_mut() {
            if w.stamp != 0 {
                continue;
            }
            if frame < w.frame + FRAMES {
                break;
            }
            w.stamp = started.max(1);
        }
        while let Some(w) = q.front() {
            let over = q.len() > LIMIT;
            if !over && (w.stamp == 0 || finished < w.stamp) {
                break;
            }
            early += u64::from(over && (w.stamp == 0 || finished < w.stamp));
            ready.push(w.slot);
            q.pop_front();
        }
    }
    if early > 0 {
        STATS[2].fetch_add(early, Relaxed);
    }
    if ready.is_empty() {
        return;
    }
    STATS[1].fetch_add(ready.len() as u64, Relaxed);
    {
        let mut w = WAITING.write().unwrap_or_else(|e| e.into_inner());
        for &slot in &ready {
            w.remove(&slot);
        }
        WAITING_COUNT.store(w.len(), Relaxed);
    }
    // SAFETY: original `desc_view_pool_free` trampoline; slots were freed by the
    // title and held exclusively in our queue until all in-flight lists landed.
    let push_fn: extern "system" fn(u64) -> u64 = unsafe { std::mem::transmute(push) };
    crate::descriptor::view_slots_returning(&ready);
    for slot in ready {
        push_fn(slot);
    }
}

pub(crate) fn log_telemetry(frames: f64) {
    if PUSH.load(Relaxed) == 0 {
        return;
    }
    let f = frames.max(1.0);
    let deferred = STATS[0].swap(0, Relaxed) as f64 / f;
    let pushed = STATS[1].swap(0, Relaxed) as f64 / f;
    let early = STATS[2].load(Relaxed);
    let waiting = QUEUE.lock().unwrap_or_else(|e| e.into_inner()).len();
    let peak = STATS[3].load(Relaxed);
    tracing::info!(
        "slotfree (VICTORY_HOOK_VIEW_FREE=1): deferred={deferred:.1}/f pushed={pushed:.1}/f waiting={waiting} (peak={peak}) early={early}"
    );
}
