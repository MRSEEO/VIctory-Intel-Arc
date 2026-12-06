//! First uploads of title-filled textures on a shared D3D12 COPY queue
//! (`VICTORY_UPLOAD_AHEAD`): detiled on background worker threads as soon as
//! the bindless pass encounters them, and published into live descriptor slots
//! only once the COPY fence is confirmed complete on the GPU.
//!
//! Only fresh (`!needs_init`), non-aliased, title-filled, non-tiled textures in
//! `D3D12_RESOURCE_STATE_COMMON` (`0`) are eligible; reused placed textures
//! fall back to the DIRECT queue so its full `ALIASING` barrier runs before use.
//! COPY queue executions implicitly promote `COMMON -> COPY_DEST` and decay
//! back to `COMMON`, from which bindless shaders implicitly promote to SRV.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_FAILED, WAIT_OBJECT_0, WAIT_TIMEOUT};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::DXGI_ERROR_DEVICE_REMOVED;
use windows::Win32::System::Threading::{CreateEventW, ResetEvent, WaitForSingleObject};
use windows::core::Interface;

use super::Staging;
use crate::object::This;
use crate::resource::HostTexture;

/// [`HostTexture::ahead`]: no upload asked yet; claimed while staging;
/// queued/running on COPY queue; finished cleanly; taken by a DIRECT list.
pub(crate) const NONE: u8 = 0;
const PENDING: u8 = 1;
const DONE: u8 = 2;
pub(crate) const LISTED: u8 = 3;
const CLAIMING: u8 = 4;

/// Bytes and textures of one COPY-queue submission at most.
const BATCH: (u64, usize) = (16 << 20, 64);
/// Poll interval while waiting for a COPY fence so TDR/device removal wakes cleanly.
const FENCE_WAIT_SLICE_MS: u32 = 5_000;
/// Maximum time `drain()` or `listed()` waits for an in-flight COPY job.
const WAIT_TIMEOUT_MS: u128 = 2_000;

/// Whether `VICTORY_UPLOAD_AHEAD` is enabled (default ON; `=0` disables for A/B).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_UPLOAD_AHEAD").is_none_or(|v| v != "0"))
}

fn configured_cap_bytes() -> u64 {
    static CAP: OnceLock<u64> = OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("VICTORY_UPLOAD_AHEAD_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(64)
            .clamp(8, 128)
            << 20
    })
}

fn budget_cap_for(base: u64, limited_ram: bool, pressured: bool, critical: bool) -> u64 {
    if critical {
        0
    } else if limited_ram || pressured {
        base.min(32 << 20)
    } else {
        base
    }
}

fn budget_cap() -> u64 {
    budget_cap_for(
        configured_cap_bytes(),
        crate::residency::limited_host_ram(),
        crate::residency::vram_pressured(),
        crate::residency::vram_critical() || crate::residency::critical_commit(),
    )
}

/// Metadata returned to `draw::heap_textures` when a bindless upload was
/// accepted onto the COPY queue.
pub(crate) struct Enqueued {
    pub(crate) bytes: u64,
    pub(crate) staged_mem: Option<(usize, usize)>,
    pub(crate) pool_block: Option<u32>,
    pub(crate) whole: bool,
}

/// An upload on its way on the COPY queue.
pub(crate) struct Job {
    staging: Arc<Staging>,
    copy: Arc<HostTexture>,
    first_mip: u32,
    staged_bytes: u64,
    in_flight_bytes: u64,
    asked: std::time::Instant,
    /// `0` = pending, `1` = completed `Ok`, `2` = failed/cancelled (`false`).
    outcome: AtomicU8,
    /// Completion callbacks (`Some` while pending; `None` once invoked).
    then: Mutex<Option<Vec<Box<dyn FnOnce(bool) + Send>>>>,
}

impl Job {
    fn new(
        staging: Arc<Staging>,
        copy: Arc<HostTexture>,
        first_mip: u32,
        staged_bytes: u64,
        in_flight_bytes: u64,
        on_complete: impl FnOnce(bool) + Send + 'static,
    ) -> Arc<Self> {
        Arc::new(Self {
            staging,
            copy,
            first_mip,
            staged_bytes,
            in_flight_bytes,
            asked: std::time::Instant::now(),
            outcome: AtomicU8::new(0),
            then: Mutex::new(Some(vec![Box::new(on_complete)])),
        })
    }

    /// Registers `f` to run when the job finishes (or immediately if it already did).
    fn then(&self, f: impl FnOnce(bool) + Send + 'static) {
        let mut guard = self.then.lock().unwrap_or_else(|e| e.into_inner());
        match guard.as_mut() {
            Some(callbacks) => callbacks.push(Box::new(f)),
            None => {
                let ok = self.outcome.load(Acquire) == 1;
                drop(guard);
                f(ok);
            }
        }
    }

    fn enqueued_info(&self) -> Enqueued {
        let (at, size) = self.staging.memory();
        Enqueued {
            bytes: self.staged_bytes,
            staged_mem: Some((at, size)),
            pool_block: self.copy.pool_block,
            whole: super::committed(at as *const u8, size),
        }
    }
}

struct RetainedErrorBatch {
    _uploads: Vec<super::TextureUpload>,
    _jobs: Vec<Arc<Job>>,
    _cmd: Option<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)>,
}

// SAFETY: `ID3D12CommandAllocator`, `ID3D12GraphicsCommandList`, `StagingVersion`,
// and `HostTexture` are thread-safe COM/Arc handles retained only until process exit.
unsafe impl Send for RetainedErrorBatch {}

static QUEUE: (Mutex<VecDeque<Arc<Job>>>, Condvar) = (Mutex::new(VecDeque::new()), Condvar::new());
/// In-flight jobs indexed by [`HostTexture::serial`].
static ON_THEIR_WAY: Mutex<Vec<(u64, Arc<Job>)>> = Mutex::new(Vec::new());
static IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);
static QUEUED: AtomicUsize = AtomicUsize::new(0);
static LANDED: Condvar = Condvar::new();
static BYTES: AtomicU64 = AtomicU64::new(0);
static DISABLED_AFTER_ERROR: AtomicBool = AtomicBool::new(false);
static RETAINED_ON_ERROR: Mutex<Vec<RetainedErrorBatch>> = Mutex::new(Vec::new());

/// Cumulative stats since start:
/// `[0]` count, `[1]` bytes, `[2]` sum_us, `[3]` max_us,
/// `[4]` turned_down, `[5]` list_waits, `[6]` failed_pre, `[7]` failed_post.
static STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

#[repr(usize)]
#[derive(Clone, Copy)]
enum TurnDownReason {
    CapZero = 0,
    BytesFull = 1,
    NotFilled = 2,
    Tiled = 3,
    StateNonzero = 4,
    NeedsInit = 5,
    HostWrote = 6,
    Aliased = 7,
    Residency = 8,
    StagingIneligible = 9,
    MipUpgrade = 10,
    AlreadyDoneOrListed = 11,
    Workers = 12,
}

const TURN_DOWN_NAMES: [&str; 13] = [
    "cap_zero",
    "bytes_full",
    "not_filled",
    "tiled",
    "state_nonzero",
    "needs_init",
    "host_wrote",
    "aliased",
    "residency",
    "staging_ineligible",
    "mip_upgrade",
    "already_done_or_listed",
    "workers",
];

static TURNED_DOWN_BY_REASON: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];

#[cfg(test)]
static PAUSE_WORKERS: AtomicBool = AtomicBool::new(false);

fn device_removed() -> bool {
    crate::host::host()
        // SAFETY: plain device removal query.
        .is_some_and(|h| unsafe { h.device.GetDeviceRemovedReason() }.is_err())
}

struct SpeculativeGuard(bool);

impl SpeculativeGuard {
    fn enter() -> Self {
        let prev = super::SPECULATIVE.with(|s| s.replace(true));
        Self(prev)
    }
}

impl Drop for SpeculativeGuard {
    fn drop(&mut self) {
        let prev = self.0;
        super::SPECULATIVE.with(|s| s.set(prev));
    }
}

struct ClaimGuard<'a> {
    copy: &'a HostTexture,
    armed: bool,
}

impl<'a> ClaimGuard<'a> {
    fn new(copy: &'a HostTexture) -> Self {
        Self { copy, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for ClaimGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
            self.copy.ahead.store(NONE, Release);
            LANDED.notify_all();
        }
    }
}

fn turned_down(reason: TurnDownReason) -> Option<Enqueued> {
    STATS[4].fetch_add(1, Relaxed);
    TURNED_DOWN_BY_REASON[reason as usize].fetch_add(1, Relaxed);
    None
}

/// Atomically claims or shares a COPY-queue first upload for `resource` starting
/// at `first` and registers `on_complete(ok)`.
///
/// Guarantees that a `PENDING` job always has `on_complete` registered and is
/// queued for execution before returning `Some(Enqueued)`.
pub(crate) fn enqueue(
    resource: This,
    first: u32,
    on_complete: impl FnOnce(bool) + Send + 'static,
) -> Option<Enqueued> {
    if !on() || DISABLED_AFTER_ERROR.load(Acquire) {
        return None;
    }
    let host = crate::host::host()?;
    host.copy_queue()?;
    let copy = crate::resource::host_copy(resource)?;
    let wanted = first.max(copy.base);

    match copy.ahead.load(Acquire) {
        PENDING => {
            let existing = {
                let way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
                way.iter()
                    .find(|(serial, _)| *serial == copy.serial)
                    .map(|(_, job)| job.clone())
            };
            let job = existing?;
            if job.first_mip <= wanted {
                let info = job.enqueued_info();
                job.then(on_complete);
                return Some(info);
            }
            return turned_down(TurnDownReason::MipUpgrade);
        }
        NONE => {}
        DONE | LISTED => return turned_down(TurnDownReason::AlreadyDoneOrListed),
        _ => return None,
    }

    let cap = budget_cap();
    if cap == 0 {
        return turned_down(TurnDownReason::CapZero);
    }
    if BYTES.load(Relaxed) >= cap {
        return turned_down(TurnDownReason::BytesFull);
    }
    if !copy.is_filled() {
        return turned_down(TurnDownReason::NotFilled);
    }
    if copy.tiled.is_some() {
        return turned_down(TurnDownReason::Tiled);
    }
    if copy.state.load(Acquire) != 0 {
        return turned_down(TurnDownReason::StateNonzero);
    }
    if copy.needs_init.load(Acquire) {
        return turned_down(TurnDownReason::NeedsInit);
    }
    if super::host_wrote(resource as usize) {
        return turned_down(TurnDownReason::HostWrote);
    }
    if crate::resource::alias_of(resource).is_some() {
        return turned_down(TurnDownReason::Aliased);
    }
    if !crate::residency::admit_texture_pass(false)
        || !crate::residency::allow_staging_growth(false)
    {
        return turned_down(TurnDownReason::Residency);
    }

    if !workers(&host.device) {
        return turned_down(TurnDownReason::Workers);
    }

    if copy
        .ahead
        .compare_exchange(NONE, CLAIMING, AcqRel, Acquire)
        .is_err()
    {
        return None;
    }

    let mut claim_guard = ClaimGuard::new(&copy);
    let staging = {
        let _spec = SpeculativeGuard::enter();
        super::staging(resource, &copy.texture, first)
    };
    let Some(staging) = staging.filter(|s| s.is_ahead_eligible(wanted)) else {
        return turned_down(TurnDownReason::StagingIneligible);
    };

    let first_mip = staging.first_mip();
    let staged_bytes = staging.title_bytes();
    let in_flight_bytes = staging.in_flight_bytes();
    let job = Job::new(
        staging,
        copy.clone(),
        first_mip,
        staged_bytes,
        in_flight_bytes,
        on_complete,
    );

    let info = job.enqueued_info();
    BYTES.fetch_add(job.in_flight_bytes, Relaxed);
    {
        let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
        claim_guard.disarm();
        way.push((job.copy.serial, job.clone()));
        IN_FLIGHT.store(way.len(), Release);
        job.copy.ahead.store(PENDING, Release);
        LANDED.notify_all();
    }
    send(&job);
    Some(info)
}

fn send(job: &Arc<Job>) {
    let mut queue = QUEUE.0.lock().unwrap_or_else(|e| e.into_inner());
    queue.push_back(job.clone());
    QUEUED.store(queue.len(), Release);
    QUEUE.1.notify_one();
}

/// Waits until every upload currently on its way here has finished copying
/// and run its completion callbacks. Returns how many jobs were waited for.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn drain() -> usize {
    if IN_FLIGHT.load(Acquire) == 0 {
        return 0;
    }
    let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
    let waiting = way.len();
    let started = std::time::Instant::now();
    while !way.is_empty() && started.elapsed().as_millis() < WAIT_TIMEOUT_MS && !device_removed() {
        way = LANDED
            .wait_timeout(way, std::time::Duration::from_millis(50))
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
    waiting
}

/// Marks `copy` as claimed by a DIRECT command list and blocks if a COPY-queue
/// upload for `copy.serial` is currently `CLAIMING` or `PENDING`, ensuring
/// COPY and DIRECT never write the same host texture simultaneously.
pub(crate) fn listed(copy: &HostTexture) {
    let mut counted = false;
    let started = std::time::Instant::now();
    loop {
        match copy.ahead.compare_exchange(NONE, LISTED, AcqRel, Acquire) {
            Ok(_) | Err(DONE) | Err(LISTED) => return,
            Err(CLAIMING) | Err(PENDING) => {
                if !counted {
                    STATS[5].fetch_add(1, Relaxed);
                    counted = true;
                }
                let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
                while (copy.ahead.load(Acquire) == CLAIMING
                    || way.iter().any(|(serial, _)| *serial == copy.serial))
                    && started.elapsed().as_millis() < WAIT_TIMEOUT_MS
                    && !device_removed()
                {
                    way = LANDED
                        .wait_timeout(way, std::time::Duration::from_millis(50))
                        .unwrap_or_else(|e| e.into_inner())
                        .0;
                }
                if started.elapsed().as_millis() >= WAIT_TIMEOUT_MS || device_removed() {
                    return;
                }
            }
            Err(_) => return,
        }
    }
}

/// Whether `resource`'s host copy was filled on the COPY queue (`DONE`).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn there(resource: This) -> bool {
    crate::resource::made_copy(resource).is_some_and(|copy| copy.ahead.load(Acquire) == DONE)
}

/// Initial [`HostTexture::ahead`] state for a newly created host texture.
pub(crate) fn fresh() -> AtomicU8 {
    AtomicU8::new(NONE)
}

/// Logs cumulative COPY-queue upload telemetry in `Meter::frame`.
pub(crate) fn log_telemetry() {
    let count = STATS[0].load(Relaxed);
    let bytes = STATS[1].load(Relaxed);
    let sum_us = STATS[2].load(Relaxed);
    let max_us = STATS[3].load(Relaxed);
    let turned_down = STATS[4].load(Relaxed);
    let list_waits = STATS[5].load(Relaxed);
    let failed_pre = STATS[6].load(Relaxed);
    let failed_post = STATS[7].load(Relaxed);
    let queue_depth = QUEUED.load(Acquire);
    let in_flight_bytes = BYTES.load(Relaxed);
    let (ahead_ok, direct_fallback, rechecked, sweep_reclaim_us) =
        crate::draw::take_heap_textures_breakdown();
    if count == 0
        && turned_down == 0
        && list_waits == 0
        && failed_pre == 0
        && failed_post == 0
        && queue_depth == 0
        && in_flight_bytes == 0
        && ahead_ok == 0
        && direct_fallback == 0
        && rechecked == 0
        && sweep_reclaim_us == 0
    {
        return;
    }
    let avg_ms = if count > 0 { sum_us as f64 / count as f64 / 1e3 } else { 0.0 };
    let mut reasons = String::new();
    for (name, counter) in TURN_DOWN_NAMES.iter().zip(TURNED_DOWN_BY_REASON.iter()) {
        let n = counter.load(Relaxed);
        if n > 0 {
            if !reasons.is_empty() {
                reasons.push_str(", ");
            }
            use std::fmt::Write;
            let _ = write!(&mut reasons, "{name}={n}");
        }
    }
    if reasons.is_empty() {
        reasons.push_str("none");
    }
    tracing::info!(
        "textures uploaded ahead on COPY queue (VICTORY_UPLOAD_AHEAD={}): count={count}, {} MiB, avg={avg_ms:.2} ms, max={:.2} ms, failed_pre={failed_pre}, failed_post={failed_post}, turned_down={turned_down} [{reasons}], list_waits={list_waits}, queue_depth={queue_depth}, in_flight={} MiB; heap_textures: ahead_ok={ahead_ok}, direct_fallback={direct_fallback}, rechecked={rechecked}, sweep_reclaim={:.2} ms",
        u8::from(on()),
        bytes >> 20,
        max_us as f64 / 1e3,
        in_flight_bytes >> 20,
        sweep_reclaim_us as f64 / 1e3,
    );
}

fn workers(device: &ID3D12Device) -> bool {
    static WORKERS: OnceLock<bool> = OnceLock::new();
    *WORKERS.get_or_init(|| {
        for n in 0..2 {
            let Ok(worker) = Worker::new(device) else {
                return false;
            };
            if std::thread::Builder::new()
                .name(format!("uploads ahead {n}"))
                .spawn(move || worker.work())
                .is_err()
            {
                return false;
            }
        }
        true
    })
}

fn create_copy_commands(
    device: &ID3D12Device,
) -> windows::core::Result<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)> {
    // SAFETY: plain D3D12 COPY command allocator/list creation.
    unsafe {
        let allocator: ID3D12CommandAllocator =
            device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
        let list: ID3D12GraphicsCommandList =
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
        list.Close()?;
        Ok((allocator, list))
    }
}

struct Worker {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    event: HANDLE,
}

// SAFETY: each worker exclusively owns its allocator, list, fence, and Win32 event.
unsafe impl Send for Worker {}

impl Drop for Worker {
    fn drop(&mut self) {
        if !self.event.is_invalid() {
            // SAFETY: `self.event` was created by `CreateEventW` and belongs solely to `self`.
            unsafe {
                let _ = CloseHandle(self.event);
            }
        }
    }
}

enum CopyOutcome {
    Ok,
    PreSubmitErr(windows::core::Error),
    PostSubmitErr {
        error: windows::core::Error,
        uploads: Vec<super::TextureUpload>,
        recreate_cmd: bool,
    },
}

impl Worker {
    fn new(device: &ID3D12Device) -> windows::core::Result<Worker> {
        let (allocator, list) = create_copy_commands(device)?;
        // SAFETY: plain fence + auto-reset event creation.
        unsafe {
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let event = CreateEventW(None, false, false, None)?;
            Ok(Worker {
                allocator,
                list,
                fence,
                event,
            })
        }
    }

    fn work(mut self) {
        let mut value = 0u64;
        loop {
            let mut jobs = Vec::new();
            {
                let mut queue = QUEUE.0.lock().unwrap_or_else(|e| e.into_inner());
                while queue.is_empty() {
                    queue = QUEUE.1.wait(queue).unwrap_or_else(|e| e.into_inner());
                }
                #[cfg(test)]
                while PAUSE_WORKERS.load(Acquire) {
                    queue = QUEUE.1.wait(queue).unwrap_or_else(|e| e.into_inner());
                }
                let mut bytes = 0u64;
                while bytes < BATCH.0
                    && jobs.len() < BATCH.1
                    && let Some(job) = queue.pop_front()
                {
                    bytes += job.in_flight_bytes;
                    jobs.push(job);
                }
                QUEUED.store(queue.len(), Release);
            }
            if DISABLED_AFTER_ERROR.load(Acquire) {
                settle_batch(
                    jobs,
                    CopyOutcome::PreSubmitErr(windows::core::Error::from_hresult(
                        DXGI_ERROR_DEVICE_REMOVED,
                    )),
                    None,
                );
                continue;
            }
            value += 1;
            let outcome = self.copy(&jobs, value);
            let mut retired_cmd = None;
            if let CopyOutcome::PostSubmitErr { recreate_cmd: true, .. } = &outcome {
                if let Some(host) = crate::host::host()
                    && let Ok((new_alloc, new_list)) = create_copy_commands(&host.device)
                {
                    let old_alloc = std::mem::replace(&mut self.allocator, new_alloc);
                    let old_list = std::mem::replace(&mut self.list, new_list);
                    retired_cmd = Some((old_alloc, old_list));
                } else {
                    DISABLED_AFTER_ERROR.store(true, Release);
                }
            }
            settle_batch(jobs, outcome, retired_cmd);
        }
    }

    fn copy(&self, jobs: &[Arc<Job>], value: u64) -> CopyOutcome {
        let Some(host) = crate::host::host() else {
            return CopyOutcome::PreSubmitErr(windows::core::Error::from_hresult(
                windows::Win32::Foundation::E_FAIL,
            ));
        };
        if host.copy_queue().is_none() {
            return CopyOutcome::PreSubmitErr(windows::core::Error::from_hresult(
                windows::Win32::Foundation::E_FAIL,
            ));
        }
        for job in jobs {
            job.staging.refresh();
        }
        // SAFETY: this worker's allocator and list whose previous GPU work completed.
        if let Err(e) = unsafe {
            self.allocator
                .Reset()
                .and_then(|()| self.list.Reset(&self.allocator, None))
        } {
            return CopyOutcome::PreSubmitErr(e);
        }
        let mut uploads = Vec::with_capacity(jobs.len());
        for job in jobs {
            if let Some(upload) = job.staging.take_upload(&job.copy) {
                uploads.push(upload);
            }
        }
        if uploads.is_empty() {
            // SAFETY: close cleanly before returning pre-submit fallback.
            let _ = unsafe { self.list.Close() };
            return CopyOutcome::PreSubmitErr(windows::core::Error::from_hresult(
                windows::Win32::Foundation::E_FAIL,
            ));
        }
        for upload in &uploads {
            upload.record(&self.list);
        }
        // SAFETY: open command list being closed and cast before submission.
        let cmd: ID3D12CommandList = match unsafe { self.list.Close() }.and_then(|()| self.list.cast())
        {
            Ok(cmd) => cmd,
            Err(e) => return CopyOutcome::PreSubmitErr(e),
        };
        if let Err(error) = host.submit_copy_list(&cmd, &self.fence, value) {
            return CopyOutcome::PostSubmitErr {
                error,
                uploads,
                recreate_cmd: true,
            };
        }
        // SAFETY: `self.fence`, `self.event`, and `host.device` are live;
        // `uploads` keeps staging/textures alive until wait completes.
        unsafe {
            if let Err(error) = host.device.GetDeviceRemovedReason() {
                return CopyOutcome::PostSubmitErr {
                    error,
                    uploads,
                    recreate_cmd: true,
                };
            }
            let done = self.fence.GetCompletedValue();
            if done == u64::MAX {
                return CopyOutcome::PostSubmitErr {
                    error: windows::core::Error::from_hresult(DXGI_ERROR_DEVICE_REMOVED),
                    uploads,
                    recreate_cmd: true,
                };
            }
            if done >= value {
                return CopyOutcome::Ok;
            }
            let _ = ResetEvent(self.event);
            if let Err(error) = self.fence.SetEventOnCompletion(value, self.event) {
                return CopyOutcome::PostSubmitErr {
                    error,
                    uploads,
                    recreate_cmd: true,
                };
            }
            let mut warned = false;
            loop {
                let status = WaitForSingleObject(self.event, FENCE_WAIT_SLICE_MS);
                if let Err(error) = host.device.GetDeviceRemovedReason() {
                    return CopyOutcome::PostSubmitErr {
                        error,
                        uploads,
                        recreate_cmd: true,
                    };
                }
                let done = self.fence.GetCompletedValue();
                if done == u64::MAX {
                    return CopyOutcome::PostSubmitErr {
                        error: windows::core::Error::from_hresult(DXGI_ERROR_DEVICE_REMOVED),
                        uploads,
                        recreate_cmd: true,
                    };
                }
                if status == WAIT_OBJECT_0 {
                    if done >= value {
                        return CopyOutcome::Ok;
                    }
                    return CopyOutcome::PostSubmitErr {
                        error: windows::core::Error::from_hresult(
                            windows::Win32::Foundation::E_FAIL,
                        ),
                        uploads,
                        recreate_cmd: true,
                    };
                }
                if status == WAIT_TIMEOUT {
                    if done >= value {
                        return CopyOutcome::Ok;
                    }
                    if !warned {
                        warned = true;
                        tracing::warn!(
                            target = value,
                            completed = done,
                            "COPY queue upload fence wait exceeded 5000 ms; polling until completion or device removal"
                        );
                    }
                    continue;
                }
                let error = if status == WAIT_FAILED {
                    windows::core::Error::from_thread()
                } else {
                    windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL)
                };
                return CopyOutcome::PostSubmitErr {
                    error,
                    uploads,
                    recreate_cmd: true,
                };
            }
        }
    }
}

fn run_callbacks(jobs: &[Arc<Job>], ok: bool) {
    for job in jobs {
        let callbacks = job.then.lock().unwrap_or_else(|e| e.into_inner()).take();
        for f in callbacks.into_iter().flatten() {
            f(ok);
        }
    }
}

fn remove_from_in_flight(jobs: &[Arc<Job>]) {
    let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
    way.retain(|(serial, _)| !jobs.iter().any(|job| job.copy.serial == *serial));
    IN_FLIGHT.store(way.len(), Release);
    LANDED.notify_all();
}

fn settle_batch(
    jobs: Vec<Arc<Job>>,
    outcome: CopyOutcome,
    retired_cmd: Option<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)>,
) {
    match outcome {
        CopyOutcome::Ok => {
            for job in &jobs {
                let prev = job.copy.note_gpu_uploaded(job.first_mip);
                if job.first_mip < prev && job.copy.title_resource != 0 {
                    crate::descriptor::texture_made(job.copy.title_resource, Some(&job.copy));
                }
                job.copy.ahead.store(DONE, Release);
                job.outcome.store(1, Release);
                BYTES.fetch_sub(job.in_flight_bytes, Relaxed);
                let us = job.asked.elapsed().as_micros() as u64;
                let n = STATS[0].fetch_add(1, Relaxed) + 1;
                let bytes = STATS[1].fetch_add(job.staged_bytes, Relaxed) + job.staged_bytes;
                let all = STATS[2].fetch_add(us, Relaxed) + us;
                let most = STATS[3].fetch_max(us, Relaxed).max(us);
                if n == 1 || n.is_multiple_of(5000) {
                    tracing::info!(
                        "textures uploaded ahead on COPY queue (VICTORY_UPLOAD_AHEAD=1): {n}, {} MiB, avg {:.2} ms, max {:.2} ms; {} turned down, {} list waits",
                        bytes >> 20,
                        all as f64 / n as f64 / 1e3,
                        most as f64 / 1e3,
                        STATS[4].load(Relaxed),
                        STATS[5].load(Relaxed),
                    );
                }
            }
            run_callbacks(&jobs, true);
            remove_from_in_flight(&jobs);
        }
        CopyOutcome::PreSubmitErr(error) => {
            tracing::warn!(
                %error,
                jobs = jobs.len(),
                "COPY queue upload failed before submit; falling back to DIRECT"
            );
            STATS[6].fetch_add(1, Relaxed);
            for job in &jobs {
                job.copy.ahead.store(LISTED, Release);
                job.staging.clear_uploaded(true);
                job.outcome.store(2, Release);
                BYTES.fetch_sub(job.in_flight_bytes, Relaxed);
            }
            run_callbacks(&jobs, false);
            remove_from_in_flight(&jobs);
        }
        CopyOutcome::PostSubmitErr { error, uploads, .. } => {
            tracing::warn!(
                %error,
                jobs = jobs.len(),
                "COPY queue upload failed after submit; retaining buffers and falling back to DIRECT"
            );
            STATS[7].fetch_add(1, Relaxed);
            if device_removed() {
                DISABLED_AFTER_ERROR.store(true, Release);
            }
            for job in &jobs {
                job.copy.ahead.store(LISTED, Release);
                job.staging.clear_uploaded(false);
                job.outcome.store(2, Release);
                BYTES.fetch_sub(job.in_flight_bytes, Relaxed);
            }
            RETAINED_ON_ERROR
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(RetainedErrorBatch {
                    _uploads: uploads,
                    _jobs: jobs.clone(),
                    _cmd: retired_cmd,
                });
            run_callbacks(&jobs, false);
            remove_from_in_flight(&jobs);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    fn make_placed_bc7(width: u32, height: u32, mips: u16, fill_pattern: bool) -> (This, *mut u8, usize) {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        let desc = [
            3u32,
            0,
            0,
            0,
            width,
            0,
            height,
            (u32::from(mips) << 16) | 1,
            98,
            1,
            0,
            0x105,
            0,
            0,
        ];
        let whole = crate::resource::placed_bytes(&desc).unwrap() as usize;
        // SAFETY: private allocation kept for test verification.
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }
            .cast::<u8>();
        assert!(!at.is_null());
        if fill_pattern {
            // SAFETY: `whole` committed bytes starting at `at`.
            unsafe { (0..whole).for_each(|i| at.add(i).write((i * 13 + i / 509) as u8)) };
        }
        let texture = crate::resource::texture_at(at as u64, &desc).unwrap();
        (texture, at, whole)
    }

    #[test]
    fn budget_cap_scales_under_memory_and_vram_pressure() {
        let base = 64 << 20;
        assert_eq!(budget_cap_for(base, false, false, false), 64 << 20);
        assert_eq!(budget_cap_for(base, true, false, false), 32 << 20);
        assert_eq!(budget_cap_for(base, false, true, false), 32 << 20);
        assert_eq!(budget_cap_for(base, false, false, true), 0);
        assert_eq!(budget_cap_for(16 << 20, true, false, false), 16 << 20);
    }

    #[test]
    fn error_state_machine_never_publishes_done_and_retains_on_post_submit() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(_host) = crate::host::host() else { return };

        // Case 1: PreSubmitErr
        let (tex1, _, _) = make_placed_bc7(64, 64, 7, false);
        let copy1 = crate::resource::host_copy(tex1).unwrap();
        let staging1 = crate::texture::staging(tex1, &copy1.texture, 0).unwrap();
        let in_flight1 = staging1.in_flight_bytes();
        let (tx1, rx1) = std::sync::mpsc::channel();
        let job1 = Job::new(
            staging1,
            copy1.clone(),
            0,
            in_flight1,
            in_flight1,
            move |ok| tx1.send(ok).unwrap(),
        );
        BYTES.fetch_add(in_flight1, Relaxed);
        {
            let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
            way.push((copy1.serial, job1.clone()));
            IN_FLIGHT.store(way.len(), Release);
            copy1.ahead.store(PENDING, Release);
        }
        let retained_before = RETAINED_ON_ERROR.lock().unwrap_or_else(|e| e.into_inner()).len();
        settle_batch(
            vec![job1],
            CopyOutcome::PreSubmitErr(windows::core::Error::from_hresult(
                windows::Win32::Foundation::E_FAIL,
            )),
            None,
        );
        assert_ne!(copy1.ahead.load(Acquire), DONE);
        assert!(!copy1.mips_ready(0));
        assert_eq!(rx1.try_recv(), Ok(false));
        assert_eq!(BYTES.load(Relaxed), 0);
        assert_eq!(IN_FLIGHT.load(Acquire), 0);
        assert_eq!(
            RETAINED_ON_ERROR.lock().unwrap_or_else(|e| e.into_inner()).len(),
            retained_before
        );
        crate::texture::unstage(tex1);

        // Case 2: PostSubmitErr
        let (tex2, _, _) = make_placed_bc7(64, 64, 7, false);
        let copy2 = crate::resource::host_copy(tex2).unwrap();
        let staging2 = crate::texture::staging(tex2, &copy2.texture, 0).unwrap();
        let upload2 = staging2.take_upload(&copy2).unwrap();
        let in_flight2 = staging2.in_flight_bytes();
        let (tx2, rx2) = std::sync::mpsc::channel();
        let job2 = Job::new(
            staging2,
            copy2.clone(),
            0,
            in_flight2,
            in_flight2,
            move |ok| tx2.send(ok).unwrap(),
        );
        BYTES.fetch_add(in_flight2, Relaxed);
        {
            let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
            way.push((copy2.serial, job2.clone()));
            IN_FLIGHT.store(way.len(), Release);
            copy2.ahead.store(PENDING, Release);
        }
        settle_batch(
            vec![job2],
            CopyOutcome::PostSubmitErr {
                error: windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL),
                uploads: vec![upload2],
                recreate_cmd: false,
            },
            None,
        );
        assert_ne!(copy2.ahead.load(Acquire), DONE);
        assert!(!copy2.mips_ready(0));
        assert_eq!(rx2.try_recv(), Ok(false));
        assert_eq!(BYTES.load(Relaxed), 0);
        assert_eq!(IN_FLIGHT.load(Acquire), 0);
        assert_eq!(
            RETAINED_ON_ERROR.lock().unwrap_or_else(|e| e.into_inner()).len(),
            retained_before + 1
        );
        crate::texture::unstage(tex2);
    }

    #[test]
    fn a_placed_texture_is_filled_ahead_of_the_lists() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(host) = crate::host::host() else { return };
        if host.copy_queue().is_none() {
            return;
        }
        let _ = host.log_messages();
        let (texture, at, whole) = make_placed_bc7(256, 256, 9, true);
        let copy = crate::resource::host_copy(texture).unwrap();
        assert_eq!(copy.state.load(Acquire), 0, "filled host texture must start in COMMON for COPY queue");
        assert!(!there(texture));

        let (tx, rx) = std::sync::mpsc::channel();
        let enq = enqueue(texture, 0, move |ok| tx.send(ok).unwrap()).expect("must enqueue on COPY queue");
        assert!(enq.bytes > 0);
        let wait = std::time::Duration::from_secs(20);
        assert_eq!(rx.recv_timeout(wait), Ok(true));
        let _ = drain();
        assert!(there(texture));
        assert!(copy.mips_ready(0));
        assert!(enqueue(texture, 0, |_| {}).is_none());
        assert_eq!(BYTES.load(Relaxed), 0);
        assert_eq!(IN_FLIGHT.load(Acquire), 0);
        crate::texture::unstage(texture);

        let layout = crate::resource::texture_memory(texture)
            .and_then(|(_, d)| crate::resource::texture_layout(&d).map(|t| t.planes[0].layout.clone()))
            .unwrap();
        let (pitch, rows) = (1024usize, 64usize);
        let mut expected = vec![0u8; pitch * rows];
        // SAFETY: `whole` committed bytes starting at `at`.
        let tiled = unsafe { std::slice::from_raw_parts(at, whole) };
        layout.detile(tiled, 0, 0, &mut expected, pitch, pitch * rows).unwrap();
        let back = host.read_back_buffer((pitch * rows) as u64).unwrap();
        let list = host.new_list().unwrap();
        list.close();
        list.reset();
        let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(98),
                Width: 256,
                Height: 256,
                Depth: 1,
                RowPitch: pitch as u32,
            },
        };
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(&back) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(&copy.texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        // SAFETY: open list, live resources, mapped readback buffer.
        unsafe {
            list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            list.close();
            host.execute(&[&list]);
            let mut data = std::ptr::null_mut();
            back.Map(0, None, Some(&mut data)).unwrap();
            let seen = std::slice::from_raw_parts(data.cast::<u8>(), pitch * rows);
            assert!(seen == expected.as_slice(), "level 0 texels must match");
            back.Unmap(0, None);
        }
        assert_eq!(host.log_messages(), None, "D3D12 Debug Layer reported messages");
    }

    #[test]
    fn pending_job_shares_same_or_coarser_mip_and_rejects_finer_mip() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(host) = crate::host::host() else { return };
        if host.copy_queue().is_none() {
            return;
        }
        let (texture, _, _) = make_placed_bc7(256, 256, 9, true);
        let copy = crate::resource::host_copy(texture).unwrap();
        assert!(workers(&host.device));

        PAUSE_WORKERS.store(true, Release);
        let (tx, rx) = std::sync::mpsc::channel();
        let tx_same = tx.clone();
        let tx_coarser = tx.clone();
        let finer_called = Arc::new(AtomicBool::new(false));
        let finer_flag = finer_called.clone();

        let enq1 = enqueue(texture, 3, move |ok| tx.send((1, ok)).unwrap());
        assert!(enq1.is_some());
        let enq_same = enqueue(texture, 3, move |ok| tx_same.send((2, ok)).unwrap());
        assert!(enq_same.is_some());
        let enq_coarser = enqueue(texture, 5, move |ok| tx_coarser.send((3, ok)).unwrap());
        assert!(enq_coarser.is_some());
        let enq_finer = enqueue(texture, 1, move |_| {
            finer_flag.store(true, Release);
        });
        assert!(enq_finer.is_none(), "finer mip request must not reuse coarse in-flight job");
        assert_eq!(IN_FLIGHT.load(Acquire), 1);

        PAUSE_WORKERS.store(false, Release);
        QUEUE.1.notify_all();

        let wait = std::time::Duration::from_secs(20);
        let mut got = [
            rx.recv_timeout(wait).unwrap(),
            rx.recv_timeout(wait).unwrap(),
            rx.recv_timeout(wait).unwrap(),
        ];
        got.sort_unstable();
        assert_eq!(got, [(1, true), (2, true), (3, true)]);
        assert!(!finer_called.load(Acquire));
        assert!(copy.mips_ready(3));
        assert!(!copy.mips_ready(1));
        let _ = drain();
        assert_eq!(drain(), 0);
        assert_eq!(BYTES.load(Relaxed), 0);
        assert_eq!(IN_FLIGHT.load(Acquire), 0);
        crate::texture::unstage(texture);
    }

    #[test]
    fn listed_waits_for_pending_copy_before_claiming_for_direct() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(host) = crate::host::host() else { return };
        if host.copy_queue().is_none() {
            return;
        }
        let (texture, _, _) = make_placed_bc7(128, 128, 8, true);
        let copy = crate::resource::host_copy(texture).unwrap();
        copy.needs_init.store(false, Release);
        assert!(workers(&host.device));

        PAUSE_WORKERS.store(true, Release);
        let (tx, rx) = std::sync::mpsc::channel();
        assert!(enqueue(texture, 0, move |ok| tx.send(ok).unwrap()).is_some());
        assert_eq!(copy.ahead.load(Acquire), PENDING);

        let copy_for_wait = copy.clone();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let waiter = std::thread::spawn(move || {
            listed(&copy_for_wait);
            done_tx.send(copy_for_wait.ahead.load(Acquire)).unwrap();
        });
        // Wait briefly while paused so `waiter` enters `listed` while `PENDING`.
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(done_rx.try_recv().is_err(), "listed must block while COPY job is PENDING");

        PAUSE_WORKERS.store(false, Release);
        QUEUE.1.notify_all();

        let wait = std::time::Duration::from_secs(20);
        assert_eq!(rx.recv_timeout(wait), Ok(true));
        assert_eq!(done_rx.recv_timeout(wait), Ok(DONE));
        waiter.join().unwrap();
        assert_eq!(BYTES.load(Relaxed), 0);
        assert_eq!(IN_FLIGHT.load(Acquire), 0);
        crate::texture::unstage(texture);
    }

    #[test]
    fn needs_init_placed_texture_is_rejected_for_copy_and_preserves_flag() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(host) = crate::host::host() else { return };
        if host.copy_queue().is_none() {
            return;
        }
        let _ = host.log_messages();

        // 1. Reused placed texture with `needs_init == true` is turned down with
        //    `NeedsInit` and keeps `needs_init == true` for DIRECT aliasing barrier.
        let (texture, _, _) = make_placed_bc7(256, 256, 9, true);
        let copy = crate::resource::host_copy(texture).unwrap();
        copy.needs_init.store(true, Release);
        assert!(copy.is_filled());
        assert_eq!(copy.state.load(Acquire), 0);
        let total_before = STATS[4].load(Relaxed);
        let needs_init_before = TURNED_DOWN_BY_REASON[TurnDownReason::NeedsInit as usize].load(Relaxed);
        let called = Arc::new(AtomicBool::new(false));
        let called_flag = called.clone();
        assert!(
            enqueue(texture, 0, move |_| {
                called_flag.store(true, Release);
            })
            .is_none(),
            "needs_init texture must be rejected from COPY queue"
        );
        assert!(!called.load(Acquire));
        assert!(
            copy.needs_init.load(Acquire),
            "rejected needs_init texture must preserve needs_init == true for DIRECT queue"
        );
        assert_eq!(copy.ahead.load(Acquire), NONE);
        assert!(!copy.mips_ready(0));
        assert_eq!(STATS[4].load(Relaxed), total_before + 1);
        assert_eq!(
            TURNED_DOWN_BY_REASON[TurnDownReason::NeedsInit as usize].load(Relaxed),
            needs_init_before + 1
        );

        // 2. `PreSubmitErr` must preserve `needs_init == true` for safe DIRECT fallback.
        let (tex_err, _, _) = make_placed_bc7(64, 64, 7, false);
        let copy_err = crate::resource::host_copy(tex_err).unwrap();
        copy_err.needs_init.store(true, Release);
        let staging_err = crate::texture::staging(tex_err, &copy_err.texture, 0).unwrap();
        let in_flight_err = staging_err.in_flight_bytes();
        let (tx_err, rx_err) = std::sync::mpsc::channel();
        let job_err = Job::new(
            staging_err,
            copy_err.clone(),
            0,
            in_flight_err,
            in_flight_err,
            move |ok| tx_err.send(ok).unwrap(),
        );
        BYTES.fetch_add(in_flight_err, Relaxed);
        {
            let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
            way.push((copy_err.serial, job_err.clone()));
            IN_FLIGHT.store(way.len(), Release);
            copy_err.ahead.store(PENDING, Release);
        }
        settle_batch(
            vec![job_err],
            CopyOutcome::PreSubmitErr(windows::core::Error::from_hresult(
                windows::Win32::Foundation::E_FAIL,
            )),
            None,
        );
        assert!(
            copy_err.needs_init.load(Acquire),
            "PreSubmitErr must keep needs_init == true so DIRECT fallback runs aliasing barrier"
        );
        assert_eq!(copy_err.ahead.load(Acquire), LISTED);
        assert!(!copy_err.mips_ready(0));
        assert_eq!(rx_err.try_recv(), Ok(false));
        crate::texture::unstage(tex_err);

        // 3. `TURNED_DOWN_BY_REASON` matches `STATS[4]` on turned-down reasons.
        let (tex_td, _, _) = make_placed_bc7(64, 64, 7, false);
        let copy_td = crate::resource::host_copy(tex_td).unwrap();
        copy_td.state.store(1, Release);
        let total_before = STATS[4].load(Relaxed);
        let reason_before = TURNED_DOWN_BY_REASON[TurnDownReason::StateNonzero as usize].load(Relaxed);
        assert!(enqueue(tex_td, 0, |_| {}).is_none());
        assert_eq!(STATS[4].load(Relaxed), total_before + 1);
        assert_eq!(
            TURNED_DOWN_BY_REASON[TurnDownReason::StateNonzero as usize].load(Relaxed),
            reason_before + 1
        );
    }
}
