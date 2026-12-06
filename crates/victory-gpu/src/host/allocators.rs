//! Per-thread shared direct command allocators (`VICTORY_SHARED_ALLOCATORS=1`,
//! off by default).
//!
//! Adapted from `cnf` (`larp-gpu::allocators`): each recording thread claims one
//! `ID3D12CommandAllocator` for the current frame and records multiple
//! `HostList`s sequentially into it. Each open/in-flight list holds a [`Lease`];
//! [`Lease::closed`] releases the allocator for the thread's next list at
//! `Close()`, while dropping the `Lease` after the GPU fence lands resets the
//! allocator once its frame moves on (or after [`MAX_LISTS_PER_RESET`]) and all
//! leases have returned.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

const MAX_LISTS_PER_RESET: u32 = 64;
const MAX_FREE_ALLOCATORS: usize = 64;

fn parse_enabled(raw: Option<&str>) -> bool {
    matches!(raw.map(str::trim), Some("1" | "on" | "true"))
}

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_enabled(std::env::var("VICTORY_SHARED_ALLOCATORS").ok().as_deref()))
}

pub(crate) fn preludes_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_enabled(std::env::var("VICTORY_SHARED_PRELUDES").ok().as_deref()))
}

struct Pooled {
    allocator: ID3D12CommandAllocator,
    state: Mutex<State>,
}

// SAFETY: `state` serializes every `Reset` and concurrent recording claim on `allocator`.
unsafe impl Send for Pooled {}
// SAFETY: as above.
unsafe impl Sync for Pooled {}

#[derive(Default)]
struct State {
    leases: u32,
    uses: u32,
    recording: bool,
    taken: bool,
    frame: u64,
}

impl Drop for Pooled {
    fn drop(&mut self) {
        COUNTS[ALIVE].fetch_sub(1, Relaxed);
    }
}

pub(crate) struct Lease {
    pooled: Arc<Pooled>,
    recording: AtomicBool,
}

impl Lease {
    pub(crate) fn closed(&self) {
        if self.recording.swap(false, Relaxed) {
            lock(&self.pooled).recording = false;
        }
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut state = lock(&self.pooled);
        if *self.recording.get_mut() {
            state.recording = false;
        }
        state.leases = state.leases.saturating_sub(1);
        if state.leases == 0 && !state.taken {
            drop(state);
            free(self.pooled.clone());
        }
    }
}

fn lock(pooled: &Pooled) -> std::sync::MutexGuard<'_, State> {
    pooled.state.lock().unwrap_or_else(|e| e.into_inner())
}

static FREE: Mutex<Vec<Arc<Pooled>>> = Mutex::new(Vec::new());

fn free(pooled: Arc<Pooled>) {
    // SAFETY: zero live leases and not held by any thread's `Taken`.
    if let Err(e) = unsafe { pooled.allocator.Reset() } {
        super::fail(format_args!("a shared command allocator did not reset ({e})"));
    }
    lock(&pooled).uses = 0;
    COUNTS[RESET].fetch_add(1, Relaxed);
    let mut pool = FREE.lock().unwrap_or_else(|e| e.into_inner());
    if pool.len() < MAX_FREE_ALLOCATORS {
        pool.push(pooled);
    }
}

struct Taken {
    frame: u64,
    allocators: Vec<Arc<Pooled>>,
}

impl Taken {
    fn let_go(&mut self) {
        for pooled in std::mem::take(&mut self.allocators) {
            release_taken(pooled);
        }
    }
}

impl Drop for Taken {
    fn drop(&mut self) {
        self.let_go();
    }
}

fn release_taken(pooled: Arc<Pooled>) {
    let mut state = lock(&pooled);
    state.taken = false;
    if state.leases == 0 {
        drop(state);
        free(pooled);
    }
}

thread_local! {
    static TAKEN: RefCell<Taken> = const { RefCell::new(Taken { frame: 0, allocators: Vec::new() }) };
}

fn claim(pooled: &Pooled, frame: u64) -> Option<bool> {
    let mut state = lock(pooled);
    if state.recording || state.uses >= MAX_LISTS_PER_RESET {
        return None;
    }
    state.recording = true;
    state.leases += 1;
    state.uses += 1;
    let saturated = state.uses >= MAX_LISTS_PER_RESET;
    if state.frame != frame {
        state.frame = frame;
        COUNTS[USED].fetch_add(1, Relaxed);
    }
    Some(saturated)
}

fn take(taken: bool) -> windows::core::Result<Arc<Pooled>> {
    let kept = FREE.lock().unwrap_or_else(|e| e.into_inner()).pop();
    let pooled = match kept {
        Some(p) => p,
        None => {
            let Some(host) = super::host() else {
                return Err(windows::core::Error::empty());
            };
            // SAFETY: plain D3D12 direct command allocator creation.
            let allocator: ID3D12CommandAllocator =
                unsafe { host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }?;
            COUNTS[ALIVE].fetch_add(1, Relaxed);
            Arc::new(Pooled {
                allocator,
                state: Mutex::default(),
            })
        }
    };
    lock(&pooled).taken = taken;
    Ok(pooled)
}

fn open_with<T>(
    with: impl FnOnce(&ID3D12CommandAllocator) -> windows::core::Result<T>,
) -> windows::core::Result<(Lease, T)> {
    let frame = crate::frame::current();
    let pooled = TAKEN
        .try_with(|cell| -> windows::core::Result<Arc<Pooled>> {
            let mut taken = cell.borrow_mut();
            if taken.frame != frame {
                taken.let_go();
                taken.frame = frame;
            }
            let mut found_idx = None;
            let mut saturated = false;
            for (i, p) in taken.allocators.iter().enumerate() {
                if let Some(sat) = claim(p, frame) {
                    found_idx = Some(i);
                    saturated = sat;
                    break;
                }
            }
            if let Some(i) = found_idx {
                let p = if saturated {
                    let p = taken.allocators.swap_remove(i);
                    lock(&p).taken = false;
                    p
                } else {
                    taken.allocators[i].clone()
                };
                return Ok(p);
            }
            let p = take(true)?;
            let _ = claim(&p, frame);
            taken.allocators.push(p.clone());
            Ok(p)
        })
        .unwrap_or_else(|_| {
            let p = take(false)?;
            let _ = claim(&p, frame);
            Ok(p)
        })?;
    let lease = Lease {
        pooled,
        recording: AtomicBool::new(true),
    };
    COUNTS[LISTS].fetch_add(1, Relaxed);
    let made = with(&lease.pooled.allocator)?;
    Ok((lease, made))
}

pub(crate) fn open(list: &ID3D12GraphicsCommandList) -> windows::core::Result<Lease> {
    // SAFETY: `list` is closed; `allocator` is claimed exclusively for recording.
    open_with(|allocator| unsafe { list.Reset(allocator, None) }).map(|(lease, ())| lease)
}

pub(crate) fn create(
    device: &ID3D12Device,
) -> windows::core::Result<(Lease, ID3D12GraphicsCommandList)> {
    // SAFETY: plain command list creation on exclusively claimed direct allocator.
    open_with(|allocator| unsafe {
        device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator, None)
    })
}

pub(crate) fn closed_list(device: &ID3D12Device) -> windows::core::Result<ID3D12GraphicsCommandList> {
    if let Ok(device4) = device.cast::<ID3D12Device4>() {
        // SAFETY: CreateCommandList1 creates an initially closed command list with no allocator.
        if let Ok(list) = unsafe {
            device4.CreateCommandList1(
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                D3D12_COMMAND_LIST_FLAG_NONE,
            )
        } {
            return Ok(list);
        }
    }
    let (lease, list) = create(device)?;
    // SAFETY: close newly created list immediately and release its temporary lease.
    unsafe { list.Close()? };
    lease.closed();
    drop(lease);
    Ok(list)
}

const USED: usize = 0;
const RESET: usize = 1;
const LISTS: usize = 2;
const ALIVE: usize = 3;
static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

pub(crate) fn log_telemetry(frames: f64) {
    if !enabled() && !preludes_enabled() {
        return;
    }
    let [used, reset, lists] = [USED, RESET, LISTS].map(|i| COUNTS[i].swap(0, Relaxed));
    if lists == 0 && used == 0 {
        return;
    }
    let f = frames.max(1.0);
    let free_n = FREE.lock().unwrap_or_else(|e| e.into_inner()).len();
    tracing::info!(
        "shared allocators (VICTORY_SHARED_ALLOCATORS=1): {:.1}/f used, {:.1} lists/f ({:.1}/alloc), \
         {:.1} resets/f, alive={}, free={free_n}",
        used as f64 / f,
        lists as f64 / f,
        lists as f64 / used.max(1) as f64,
        reset as f64 / f,
        COUNTS[ALIVE].load(Relaxed),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_allocator_reuses_one_allocator_across_sequential_lists() {
        assert!(!parse_enabled(None));
        assert!(!parse_enabled(Some("0")));
        assert!(parse_enabled(Some("1")));
        let Some(host) = super::super::host() else {
            return;
        };
        let (lease1, list1) = create(&host.device).expect("create list1");
        let alloc1 = lease1.pooled.allocator.clone();
        unsafe { list1.Close() }.expect("close list1");
        lease1.closed();

        // Second list on same thread in same frame reuses the exact same allocator.
        let (lease2, list2) = create(&host.device).expect("create list2");
        assert!(Arc::ptr_eq(&lease1.pooled, &lease2.pooled));
        unsafe { list2.Close() }.expect("close list2");
        lease2.closed();

        // Shared prelude closed_list opens onto the same thread-local frame allocator.
        let closed = closed_list(&host.device).expect("closed_list");
        let lease3 = open(&closed).expect("open closed_list");
        assert!(Arc::ptr_eq(&lease1.pooled, &lease3.pooled));
        unsafe { closed.Close() }.expect("close closed_list");
        lease3.closed();

        // Dropping leases and letting go resets the shared allocator cleanly.
        drop(list1);
        drop(list2);
        drop(closed);
        drop(lease1);
        drop(lease2);
        drop(lease3);
        TAKEN.with(|c| c.borrow_mut().let_go());
        let _ = alloc1;
        assert!(!FREE.lock().unwrap_or_else(|e| e.into_inner()).is_empty());
    }
}
