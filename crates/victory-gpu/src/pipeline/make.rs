//! Host pipelines are made by workers, not by the title thread that first
//! records a draw with them. Translating a shader and the host driver's
//! compile take from milliseconds to seconds each (structurisation of the
//! biggest compute programs ~0.4 s, some driver compiles 3.4 s), and
//! the title's first world frame wants over 1,200 new pipelines: made
//! on its recording threads, that frame took more than 30 s and the
//! title's GPU watchdog ended the run (decision 0007, "Pipelines made off
//! the title's threads").
//!
//! A first use queues the pipeline and waits for it within a budget per
//! frame, so the cheap ones (menus, one-off passes such as a colour-grading
//! bake) are there at once as before; past the budget a draw or dispatch
//! whose pipeline is not ready is dropped, as an untranslated one is.
//!
//! The default budget is half a second per title frame. A pass the title
//! runs only once and whose pipeline takes longer is lost.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Shader;
use super::host::{GraphicsState, HostPipeline};

/// What a host pipeline is made from, and the host pipeline once made.
pub(crate) struct Pending {
    shaders: Vec<Arc<Shader>>,
    pub(crate) graphics: Option<Box<GraphicsState>>,
    queue_state: AtomicU8,
    made: OnceLock<Option<HostPipeline>>,
    /// What identifies it across runs (shader containers and state), and
    /// whether a draw or dispatch has requested it yet.
    pub(crate) key: String,
    used: AtomicBool,
    /// When a worker began it ([`slow`]).
    begun: OnceLock<Instant>,
}

// SAFETY: D3D12 objects are free-threaded; the graphics state (whose input
// elements point into its own names) is only read after creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

/// What identifies a title pipeline across runs (and the pre-build).
pub(crate) fn key(shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>) -> String {
    let mut key = blake3::Hasher::new();
    for s in shaders {
        key.update(s.stage.as_bytes());
        key.update(s.hash.as_bytes());
    }
    key.update(graphics.map(|g| g.describe()).unwrap_or_default().as_bytes());
    key.finalize().to_hex()[..32].to_owned()
}

/// Non-blocking result of [`try_igc_lock`] for background Stage-2 blob
/// harvesting so it never stalls urgent pipeline loads/compiles.
pub(crate) enum IgcTryGuard {
    NotNeeded,
    Acquired(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>),
    Busy,
}

static IGC_LOCK: Mutex<()> = Mutex::new(());
static SKIPPED_TILED_SHADOWS: AtomicU64 = AtomicU64::new(0);
static SKIPPED_RT_NO_BVH: AtomicU64 = AtomicU64::new(0);

fn named_compute(shaders: &[Arc<Shader>], needle: &[u8]) -> bool {
    shaders
        .iter()
        .any(|s| s.stage == "compute" && s.container.windows(needle.len()).any(|w| w == needle))
}

fn env_flag_override(name: &str) -> Option<bool> {
    std::env::var(name).ok().map(|v| {
        !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false"
        )
    })
}

fn eval_bool_policy(override_val: Option<bool>, default_val: bool) -> bool {
    override_val.unwrap_or(default_val)
}

fn igc_lock_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let is_intel = crate::host::host().is_some_and(|h| h.is_intel());
        eval_bool_policy(env_flag_override("VICTORY_IGC_LOCK"), is_intel)
    })
}

/// Serializes in-process D3D12 PSO compilation on Intel GPUs so concurrent
/// worker threads do not contend or crash inside `igc-default64.dll`.
pub(crate) fn igc_lock() -> Option<std::sync::MutexGuard<'static, ()>> {
    igc_lock_enabled().then(|| IGC_LOCK.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Non-blocking variant of [`igc_lock`] for low-priority Stage-2 blob
/// harvesting (`VICTORY_INTEL_BLOB_STAGE2=async`): returns [`IgcTryGuard::Busy`]
/// immediately whenever a pipeline worker holds the IGC lock.
pub(crate) fn try_igc_lock() -> IgcTryGuard {
    if !igc_lock_enabled() {
        return IgcTryGuard::NotNeeded;
    }
    match IGC_LOCK.try_lock() {
        Ok(guard) => IgcTryGuard::Acquired(guard),
        Err(std::sync::TryLockError::Poisoned(e)) => IgcTryGuard::Acquired(e.into_inner()),
        Err(std::sync::TryLockError::WouldBlock) => IgcTryGuard::Busy,
    }
}

fn skip_tiled_shadows_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let is_intel = crate::host::host().is_some_and(|h| h.is_intel());
        let on = eval_bool_policy(env_flag_override("VICTORY_SKIP_TILED_SHADOWS"), is_intel);
        if on {
            tracing::info!(
                is_intel,
                "heavy CS_ShadowRenderTiled (>24 KB compute) skipped (VICTORY_SKIP_TILED_SHADOWS=1)"
            );
        }
        on
    })
}

/// Separate policy for skipping RT shaders when BVH building is inactive
/// (`VICTORY_SKIP_RT_WITHOUT_BVH`, default ON on Intel unless `VICTORY_BVH_BUILDER=1`).
/// Also honors `_ref_cgbj`-compatible opt-ins (`VICTORY_RT_RESOLVE=1`,
/// `VICTORY_ACTIVATE_RAYS=1`, `VICTORY_RT_SHADERS=1`).
fn skip_rt_without_bvh_policy() -> (bool, bool, bool) {
    static POLICY: OnceLock<(bool, bool, bool)> = OnceLock::new();
    *POLICY.get_or_init(|| {
        let bvh_builder = env_flag_override("VICTORY_BVH_BUILDER").unwrap_or(false);
        let is_intel = crate::host::host().is_some_and(|h| h.is_intel());
        let base_skip = if bvh_builder {
            env_flag_override("VICTORY_SKIP_RT_WITHOUT_BVH").unwrap_or(false)
        } else {
            eval_bool_policy(env_flag_override("VICTORY_SKIP_RT_WITHOUT_BVH"), is_intel)
        };
        let skip_resolve = base_skip && !env_flag_override("VICTORY_RT_RESOLVE").unwrap_or(false);
        let skip_activate = base_skip && !env_flag_override("VICTORY_ACTIVATE_RAYS").unwrap_or(false);
        let skip_other_rt =
            skip_resolve && !env_flag_override("VICTORY_RT_SHADERS").unwrap_or(false);
        if skip_resolve || skip_activate || skip_other_rt {
            tracing::info!(
                is_intel,
                skip_resolve,
                skip_activate,
                skip_other_rt,
                "RT compute shaders without BVH skipped (VICTORY_SKIP_RT_WITHOUT_BVH=1)"
            );
        }
        (skip_resolve, skip_activate, skip_other_rt)
    })
}

fn match_left_out(
    shaders: &[Arc<Shader>],
    skip_tiled: bool,
    (skip_resolve, skip_activate, skip_other_rt): (bool, bool, bool),
) -> Option<(&'static str, bool)> {
    if skip_tiled
        && shaders.iter().any(|s| {
            s.stage == "compute"
                && s.container.len() > 24_000
                && s.container
                    .windows(20)
                    .any(|w| w == b"CS_ShadowRenderTiled")
        })
    {
        return Some(("heavy CS_ShadowRenderTiled skipped on Intel IGC", true));
    }
    if skip_resolve && named_compute(shaders, b"CS_RaytracingResolve") {
        return Some(("shades ray-tracing hits without BVH, left out", false));
    }
    if skip_activate && named_compute(shaders, b"CS_ScreenProbes_ActivateRays") {
        return Some(("ray activation shader without BVH, left out", false));
    }
    if skip_other_rt
        && (named_compute(shaders, b"CS_IrradianceCache_")
            || named_compute(shaders, b"CS_ScreenProbe_RayMiss")
            || named_compute(shaders, b"CS_Primary_ShadeVerify")
            || named_compute(shaders, b"CS_Raytrace")
            || named_compute(shaders, b"CS_RayMiss")
            || named_compute(shaders, b"CS_RayPrePass")
            || named_compute(shaders, b"image_bvh"))
    {
        return Some(("BVH/irradiance ray shader without BVH, left out", false));
    }
    None
}

/// Reason to skip compiling `shaders` under the active Intel IGC / no-BVH policy.
pub(crate) fn left_out_reason(shaders: &[Arc<Shader>]) -> Option<&'static str> {
    match_left_out(shaders, skip_tiled_shadows_enabled(), skip_rt_without_bvh_policy()).map(|(reason, _)| reason)
}

impl Pending {
    /// Whether it is a compute pipeline.
    fn computes(&self) -> bool {
        matches!(self.shaders.as_slice(), [only] if only.stage == "compute")
    }

    pub(crate) fn new(shaders: Vec<Arc<Shader>>, graphics: Option<Box<GraphicsState>>) -> Pending {
        Pending {
            key: key(&shaders, graphics.as_deref()),
            shaders,
            graphics,
            queue_state: AtomicU8::new(NOT_QUEUED),
            made: OnceLock::new(),
            used: AtomicBool::new(false),
            begun: OnceLock::new(),
        }
    }

    fn make(&self) {
        let _ = self.begun.set(Instant::now());
        self.made.get_or_init(|| {
            if crate::descriptor::host::device_removed().is_some() {
                return None;
            }
            if super::library::bad(&self.key) {
                tracing::warn!(
                    key = %self.key,
                    shaders = ?self.shaders,
                    "pipeline listed in warm-bad.txt skipped at runtime"
                );
                return None;
            }
            if let Some((reason, is_tiled)) = match_left_out(
                &self.shaders,
                skip_tiled_shadows_enabled(),
                skip_rt_without_bvh_policy(),
            ) {
                let count = if is_tiled {
                    SKIPPED_TILED_SHADOWS.fetch_add(1, Ordering::Relaxed) + 1
                } else {
                    SKIPPED_RT_NO_BVH.fetch_add(1, Ordering::Relaxed) + 1
                };
                if count <= 4 {
                    tracing::info!(
                        shaders = ?self.shaders,
                        reason,
                        skipped = count,
                        "pipeline skipped by Intel IGC / no-BVH guard"
                    );
                }
                return None;
            }
            // Translate shaders in parallel BEFORE taking the serialized IGC lock.
            for s in &self.shaders {
                let _ = s.translated();
            }
            let _igc = igc_lock();
            HostPipeline::new(&self.shaders, self.graphics.as_deref())
        });
        let (lock, done) = &DONE;
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        done.notify_all();
    }
}

/// Why a pipeline has no host pipeline (diagnostics): its shaders that do
/// not translate, else "refused" or "being made"; `None` if it has one.
#[cfg(feature = "diagnostics")]
pub(crate) fn missing(p: &Pending) -> Option<String> {
    match p.made.get() {
        Some(Some(_)) => None,
        None => Some("being made".into()),
        Some(None) => {
            let failed: Vec<String> = p
                .shaders
                .iter()
                .filter(|s| matches!(s.translated.get(), Some(None)))
                .map(|s| format!("{} {}", s.stage, s.hash))
                .collect();
            Some(if failed.is_empty() {
                format!("refused {:?}", p.shaders)
            } else {
                failed.join(" + ")
            })
        }
    }
}

/// Signalled whenever a worker has made a pipeline.
static DONE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// Waiting allowed per title frame, over all threads.
fn wait_budget() -> Duration {
    static BUDGET: OnceLock<Duration> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let millis = std::env::var("VICTORY_PIPELINE_WAIT_MS")
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .unwrap_or(500);
        tracing::info!(millis, "host pipeline wait budget per frame");
        Duration::from_millis(millis)
    })
}

/// Whether the host's driver has been at `p` for longer than most take
/// (one of the title's takes 85 s): no frame waits for it.
fn slow(p: &Pending) -> bool {
    // A pass a title runs once (it unpacks a model, say) is lost if its
    // pipeline is not there; a draw comes again in the next frame.
    let most = if p.computes() { 10 } else { 3 };
    p.begun.get().is_some_and(|at| at.elapsed() > Duration::from_secs(most))
}

/// What a frame may wait while a world loads: pipelines are asked for by
/// the hundred then, and a pass the title runs once is lost if its
/// pipeline is not there. All such waits of a run together are bounded;
/// the title's GPU watchdog bounds one frame's (30 s).
const LOADING_FRAME: Duration = Duration::from_secs(4);
/// The same for compute pipelines, waited for apart: the passes that unpack
/// a world's models are dispatched once, and in a run whose pipelines were
/// all still to be loaded 130 of them were dropped, and with them walls,
/// floor, ceiling and faces (they never came back).
const LOADING_FRAME_COMPUTE: Duration = Duration::from_secs(12);

/// `VICTORY_PIPELINE_GATE_S`: the bound on all of them (0: none of them).
fn loading_left(spent: Duration) -> Duration {
    static TOTAL: OnceLock<Duration> = OnceLock::new();
    let total = *TOTAL.get_or_init(|| {
        let seconds = std::env::var("VICTORY_PIPELINE_GATE_S")
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .unwrap_or(120);
        Duration::from_secs(seconds)
    });
    total.saturating_sub(spent)
}

/// Pipelines queued and not made yet.
static WAITING: AtomicU64 = AtomicU64::new(0);
/// Timestamp (`crate::host::now_ms`) of the most recent driver PSO compilation.
static LAST_COMPILED_MS: AtomicU64 = AtomicU64::new(0);

/// Pipelines queued and not made yet (for the frame line).
pub(crate) fn waiting() -> u64 {
    WAITING.load(Ordering::Relaxed)
}

/// Records that a host PSO was freshly compiled by the driver (used by the
/// world-entry single-submit guard to detect shader warm bursts).
pub(crate) fn note_pso_compiled() {
    LAST_COMPILED_MS.store(crate::host::now_ms(), Ordering::Relaxed);
}

/// True when workers are actively compiling PSOs or compiled one within `cooldown_ms`.
pub(crate) fn warming_recently(cooldown_ms: u64) -> bool {
    if WAITING.load(Ordering::Relaxed) > 0 {
        return true;
    }
    let last = LAST_COMPILED_MS.load(Ordering::Relaxed);
    last != 0 && crate::host::now_ms().saturating_sub(last) <= cooldown_ms
}

/// The host pipeline if it is made (or is made within the frame's budget);
/// queues it on first use.
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    // A still-pending pipeline was requested by the title too. Prewarm it
    // on the next launch, even if this run never got to use it.
    if !p.used.load(Ordering::Relaxed) && !p.used.swap(true, Ordering::Relaxed) {
        super::library::note_used(&p.key);
    }
    if p.made.get().is_none() {
        start(p, REQUESTED);
        wait(p, crate::frame::current());
    }
    p.made.get()?.as_ref()
}

/// Makes `p` on this thread if it is not made yet (waiting for a worker
/// that is making it); whether it has a host pipeline.
pub(crate) fn now(p: &Arc<Pending>) -> bool {
    p.make();
    p.made.get().is_some_and(|made| made.is_some())
}

/// At the title's creation of a pipeline: starts it at once if an earlier
/// run drew with it (during loading, so the world's first frames find it).
pub(crate) fn early(p: &Arc<Pending>) {
    if !p.shaders.is_empty() && super::library::wanted_early(&p.key) {
        super::library::EARLY.fetch_add(1, Ordering::Relaxed);
        start(p, EARLY);
    }
}

/// Whether the frame's budget is one for all threads together: a thread
/// that waits takes what is left of it and gives back what it did not
/// use. Counted only when a wait had ended, the budget was one per thread:
/// each of the title's five recording threads began its first wait of a
/// frame with nothing counted yet and waited the whole half second, 2.5 s
/// of waiting in every frame in which pipelines were being made (runs
/// 34-49: "2504 ms waiting for pipelines" in each such frame).
/// On by default; `VICTORY_PIPELINE_WAIT_SHARED=0` counts as before.
fn shared_budget() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_WAIT_SHARED").is_none_or(|v| v != "0"))
}

/// Waits for `p` while frame `frame` has budget left.
fn wait(p: &Pending, frame: u64) {
    let budget = wait_budget();
    if budget.is_zero() || slow(p) {
        return;
    }
    // What was waited past the budget since the start, in milliseconds; the
    // second of each is the compute pipelines'.
    static LOADINGS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    let compute = p.computes();
    let past_total = &LOADINGS[usize::from(compute)];
    let loading = loading_left(Duration::from_millis(past_total.load(Ordering::Relaxed)));
    let budget = budget.max((if compute { LOADING_FRAME_COMPUTE } else { LOADING_FRAME }).min(loading));
    // The frame the budget belongs to, and what was waited of it (or is
    // taken by a thread waiting now).
    static SPENTS: [Mutex<(u64, Duration)>; 2] = [const { Mutex::new((u64::MAX, Duration::ZERO)) }; 2];
    let frame_spent = &SPENTS[usize::from(compute)];
    let shared = shared_budget();
    let left = {
        let mut spent = frame_spent.lock().unwrap_or_else(|e| e.into_inner());
        if spent.0 != frame {
            *spent = (frame, Duration::ZERO);
        }
        let left = budget.saturating_sub(spent.1);
        if shared {
            spent.1 += left;
        }
        left
    };
    if left.is_zero() {
        return;
    }
    let started = Instant::now();
    let (lock, done) = &DONE;
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    while p.made.get().is_none() && !slow(p) {
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        // Woken now and then to see whether it has become a slow one.
        let rest = rest.min(Duration::from_millis(250));
        held = done.wait_timeout(held, rest).unwrap_or_else(|e| e.into_inner()).0;
    }
    drop(held);
    let waited = started.elapsed().min(left);
    let past = waited.saturating_sub(wait_budget());
    past_total.fetch_add(past.as_millis() as u64, Ordering::Relaxed);
    {
        let mut spent = frame_spent.lock().unwrap_or_else(|e| e.into_inner());
        // A frame that began meanwhile has its own budget.
        if spent.0 == frame {
            if shared {
                spent.1 = spent.1.saturating_sub(left - waited);
            } else {
                spent.1 += waited;
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        crate::copystat::C::PipelineWaitUs,
        started.elapsed().as_micros() as u64,
    );
}

const NOT_QUEUED: u8 = 0;
const EARLY: u8 = 1;
const REQUESTED: u8 = 2;
const MAKING: u8 = 3;

struct Queue {
    early: VecDeque<Arc<Pending>>,
    requested: VecDeque<Arc<Pending>>,
}

impl Queue {
    const fn new() -> Self {
        Self {
            early: VecDeque::new(),
            requested: VecDeque::new(),
        }
    }

    /// Queues an unrequested pipeline or promotes one queued at creation.
    /// Returns whether it is new to the queue, or `None` if nothing changed.
    fn push(&mut self, p: &Arc<Pending>, priority: u8) -> Option<bool> {
        let prev = p.queue_state.load(Ordering::Relaxed);
        if prev >= priority {
            return None;
        }
        p.queue_state.store(priority, Ordering::Relaxed);
        if priority == REQUESTED {
            self.requested.push_back(p.clone());
        } else {
            self.early.push_back(p.clone());
        }
        Some(prev == NOT_QUEUED)
    }

    fn pop(&mut self) -> Option<Arc<Pending>> {
        let p = self.requested.pop_front().or_else(|| {
            // An early entry can have been promoted and claimed already.
            std::iter::from_fn(|| self.early.pop_front())
                .find(|p| p.queue_state.load(Ordering::Relaxed) == EARLY)
        })?;
        p.queue_state.store(MAKING, Ordering::Relaxed);
        Some(p)
    }
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue::new());
static AVAILABLE: Condvar = Condvar::new();

/// Start or promote work for a draw without waiting behind the entire early
/// list. Queue changes and worker claims happen under the same lock.
fn start(p: &Arc<Pending>, priority: u8) {
    if p.queue_state.load(Ordering::Relaxed) >= priority {
        return;
    }
    if !workers() {
        if p.queue_state.swap(MAKING, Ordering::Relaxed) == NOT_QUEUED {
            p.make();
        }
        return;
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(new) = queue.push(p, priority) {
        if new {
            PEAK.fetch_max(WAITING.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Relaxed);
        }
        AVAILABLE.notify_one();
    }
}

fn next() -> Arc<Pending> {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if let Some(p) = queue.pop() {
            return p;
        }
        queue = AVAILABLE.wait(queue).unwrap_or_else(|e| e.into_inner());
    }
}

/// Starts the workers (half the logical processors, 2 to 8) on first use.
fn workers() -> bool {
    static RUNNING: OnceLock<bool> = OnceLock::new();
    *RUNNING.get_or_init(|| {
        let mut running = false;
        let workers = std::thread::available_parallelism().map_or(2, |n| (n.get() / 2).clamp(2, 8));
        for i in 0..workers {
            let spawned = std::thread::Builder::new()
                .name(format!("victory-pipelines-{i}"))
                .spawn(|| {
                    // Below the title's own threads (loading, recording).
                    // SAFETY: a plain call on our own thread.
                    unsafe {
                        use windows::Win32::System::Threading::*;
                        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
                    }
                    loop {
                        next().make();
                        if WAITING.fetch_sub(1, Ordering::Relaxed) == 1 {
                            drained();
                        } else {
                            super::library::save(false);
                        }
                    }
                });
            if let Err(e) = spawned {
                tracing::warn!(error = %e, "no pipeline worker");
            } else {
                running = true;
            }
        }
        running
    })
}

/// The most pipelines waiting at once since the workers last ran out.
static PEAK: AtomicU64 = AtomicU64::new(0);

/// The workers ran out of work: logged after a batch of 10 or more, and
/// the cache saved (at most every 20 s).
fn drained() {
    use super::library::{EARLY, LOADED, MADE};
    if PEAK.swap(0, Ordering::Relaxed) >= 10 {
        let [hits, misses, s1, s2, rej, bytes] = super::blob_cache::stats();
        tracing::info!(
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            started_early = EARLY.load(Ordering::Relaxed),
            skipped_tiled_shadows = SKIPPED_TILED_SHADOWS.load(Ordering::Relaxed),
            skipped_rt_no_bvh = SKIPPED_RT_NO_BVH.load(Ordering::Relaxed),
            intel_blob_hits = hits,
            intel_blob_misses = misses,
            intel_blob_s1 = s1,
            intel_blob_s2 = s2,
            intel_blob_rejected = rej,
            intel_blob_mb = bytes >> 20,
            "host pipelines all made"
        );
    }
    super::library::save(false);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A first use queues the pipeline and, within the budget, gets the
    /// worker's answer (here: no host pipeline for no shaders).
    #[test]
    fn first_use_is_made_by_a_worker() {
        let p = Arc::new(Pending::new(Vec::new(), None));
        assert!(ready(&p).is_none());
        assert_ne!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        let started = Instant::now();
        while p.made.get().is_none() && started.elapsed() < Duration::from_secs(10) {
            std::thread::yield_now();
        }
        assert!(matches!(p.made.get(), Some(None)));
    }

    #[test]
    fn pending_pipeline_is_recorded_for_the_next_launch() {
        let mut p = Pending::new(Vec::new(), None);
        p.key = "pending-pipeline-test".to_owned();
        // Simulate a worker that has taken the job but cannot finish it yet.
        p.queue_state.store(MAKING, Ordering::Relaxed);
        let p = Arc::new(p);

        assert!(!super::super::library::wanted_early(&p.key));
        assert!(ready(&p).is_none());
        assert!(p.made.get().is_none());
        assert!(super::super::library::wanted_early(&p.key));
    }

    #[test]
    fn draws_promote_early_pipelines_without_claiming_them_twice() {
        let earlier = Arc::new(Pending::new(Vec::new(), None));
        let promoted = Arc::new(Pending::new(Vec::new(), None));
        let requested = Arc::new(Pending::new(Vec::new(), None));
        let mut queue = Queue::new();

        assert_eq!(queue.push(&earlier, EARLY), Some(true));
        assert_eq!(queue.push(&promoted, EARLY), Some(true));
        assert_eq!(queue.push(&requested, REQUESTED), Some(true));
        assert_eq!(queue.push(&promoted, REQUESTED), Some(false));
        assert_eq!(queue.push(&promoted, REQUESTED), None);

        assert!(Arc::ptr_eq(&queue.pop().unwrap(), &requested));
        assert!(Arc::ptr_eq(&queue.pop().unwrap(), &promoted));
        assert_eq!(queue.push(&promoted, REQUESTED), None);
        assert!(Arc::ptr_eq(&queue.pop().unwrap(), &earlier));
        assert!(queue.pop().is_none());
    }

    #[test]
    fn intel_skip_policies_match_tiled_shadows_and_rt_without_bvh() {
        let make_cs = |payload: Vec<u8>| vec![Arc::new(Shader::new("compute", &payload))];
        let mut big_tiled = vec![0u8; 25_000];
        big_tiled[128..148].copy_from_slice(b"CS_ShadowRenderTiled");
        let small_tiled = b"CS_ShadowRenderTiled".to_vec();
        let rt_resolve = b"prefix_CS_RaytracingResolve_suffix".to_vec();
        let rt_activate = b"CS_ScreenProbes_ActivateRays".to_vec();
        let rt_trace = b"CS_RaytraceDirect".to_vec();
        let normal = b"CS_Tonemap".to_vec();

        let big_cs = make_cs(big_tiled);
        let small_cs = make_cs(small_tiled);
        let resolve_cs = make_cs(rt_resolve);
        let activate_cs = make_cs(rt_activate);
        let trace_cs = make_cs(rt_trace);
        let normal_cs = make_cs(normal);

        assert!(match_left_out(&big_cs, true, (true, true, true)).is_some());
        assert!(match_left_out(&big_cs, false, (true, true, true)).is_none());
        assert!(match_left_out(&small_cs, true, (true, true, true)).is_none());
        assert!(match_left_out(&resolve_cs, false, (true, false, false)).is_some());
        assert!(match_left_out(&activate_cs, false, (false, true, false)).is_some());
        assert!(match_left_out(&trace_cs, false, (false, false, true)).is_some());
        assert!(match_left_out(&trace_cs, false, (true, true, false)).is_none());
        assert!(match_left_out(&normal_cs, true, (true, true, true)).is_none());
    }

    #[test]
    fn igc_try_lock_is_non_blocking_when_mutex_is_held() {
        let held = IGC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert!(matches!(IGC_LOCK.try_lock(), Err(std::sync::TryLockError::WouldBlock)));
        drop(held);
        assert!(IGC_LOCK.try_lock().is_ok());
    }
}
