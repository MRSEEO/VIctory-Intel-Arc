//! Submissions prepared and sent by a dedicated `victory-submit` thread, in
//! order, instead of blocking the title's render thread (`VICTORY_ASYNC_SUBMIT`,
//! on by default when `late_free_present()` and `cuts()` are active; `=0`
//! disables for A/B testing).
//!
//! Ported from `_ref_cgbj/crates/victory-gpu/src/queue/behind.rs` with clean
//! shutdown drain and full multi-layer `PresentX` support.
//!
//! All queues share one ordered [`Lane`]; within each queue the title's exact
//! order of submissions, waits, signals, and presents is preserved, while
//! adjacent queued submissions on the same queue coalesce via
//! [`Work::take_along`] into fewer `Host::submit` passes (`VICTORY_JOIN_PARTS`).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use super::This;

/// One thing in the line: what it stands at, if it does, and what it does.
pub(super) trait Work: Send {
    /// What has to be met before it goes.
    type Ask;
    fn ask(&self) -> Option<Self::Ask>;
    fn met(ask: &Self::Ask) -> bool;
    /// Whether it is a present: everything before it goes first, met or not.
    fn shows(&self) -> bool;
    /// Whether it is a submission.
    fn runs(&self) -> bool;
    /// Takes `next`, what its queue was given behind it, along to be done with
    /// it; or gives it back. Returns `Ok(true)` if `next` was a submission.
    fn take_along(&mut self, next: Self) -> Result<bool, Self>
    where
        Self: Sized,
    {
        Err(next)
    }
    /// Settles any in-flight host submissions whose completion could satisfy an
    /// unmet wait before forcing it at a present. Returns `true` if work landed.
    fn settle_in_flight() -> bool {
        false
    }
    /// Does it. `forced`: its wait was not met.
    fn go(self, forced: bool);
}

struct Entry<W> {
    number: u64,
    queue: usize,
    what: W,
}

struct State<W> {
    /// In the order of the title's calls, whatever queue they were made on.
    items: VecDeque<Entry<W>>,
    /// The number the next entry gets.
    next: u64,
    /// The queue whose entry is being done now (no longer in `items`; what
    /// that queue is given stays behind it all the same).
    running: Option<usize>,
    /// Times a look at the line was asked for, and the last of them that a
    /// whole look has followed.
    asked: u64,
    served: u64,
    /// Presents and submissions in the line or being done.
    presents: usize,
    runs: usize,
    /// Shutdown requested; `exited` becomes true once the worker loop exits.
    closed: bool,
    exited: bool,
}

/// Ordered multi-queue submission lane served by one worker thread.
pub(super) struct Lane<W: Work> {
    state: Mutex<State<W>>,
    /// Something to look at (or shutdown).
    work: Condvar,
    /// Something was done, a look ended, or the worker exited.
    moved: Condvar,
}

impl<W: Work> Lane<W> {
    pub(super) const fn new() -> Self {
        Lane {
            state: Mutex::new(State {
                items: VecDeque::new(),
                next: 0,
                running: None,
                asked: 0,
                served: 0,
                presents: 0,
                runs: 0,
                closed: false,
                exited: false,
            }),
            work: Condvar::new(),
            moved: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State<W>> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn put(state: &mut State<W>, queue: usize, what: W) {
        state.presents += usize::from(what.shows());
        state.runs += usize::from(what.runs());
        let number = state.next;
        state.next += 1;
        state.items.push_back(Entry { number, queue, what });
    }

    /// Adds to the end of the line, and has it looked at.
    pub(super) fn push(&self, queue: usize, what: impl IntoIterator<Item = W>) {
        let mut state = self.lock();
        for what in what {
            Self::put(&mut state, queue, what);
        }
        state.asked += 1;
        drop(state);
        self.work.notify_one();
    }

    /// Adds `what` if `queue` has anything in the line or being done (or
    /// `always`); else does `now`, with nothing of the queue's able to come
    /// in between.
    pub(super) fn push_behind(&self, queue: usize, always: bool, what: W, now: impl FnOnce()) {
        let mut state = self.lock();
        if always || state.running == Some(queue) || state.items.iter().any(|e| e.queue == queue) {
            Self::put(&mut state, queue, what);
        } else {
            now();
        }
        state.asked += 1;
        drop(state);
        self.work.notify_one();
    }

    /// Has the line looked at: something an entry stands at may have moved.
    pub(super) fn wake(&self) {
        let mut state = self.lock();
        if state.items.is_empty() {
            return;
        }
        state.asked += 1;
        drop(state);
        self.work.notify_one();
    }

    /// Waits until everything in the line that is free to run has been done
    /// (what comes in after this call may not be).
    pub(super) fn drain(&self) {
        let mut state = self.lock();
        if (state.items.is_empty() && state.running.is_none()) || state.exited {
            return;
        }
        state.asked += 1;
        let ticket = state.asked;
        self.work.notify_one();
        while state.served < ticket && !state.exited {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Signals the worker to finish all runnable work and exit cleanly.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn shutdown(&self) {
        let mut state = self.lock();
        state.closed = true;
        state.asked += 1;
        self.work.notify_all();
        while !state.exited {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Waits until at most `most` presents are in the line.
    pub(super) fn wait_presents(&self, most: usize) {
        let mut state = self.lock();
        while state.presents > most && !state.exited {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Waits until at most `most` submissions are in the line, or what is
    /// left of it stands at something.
    pub(super) fn wait_runs(&self, most: usize) {
        let mut state = self.lock();
        while state.runs > most && state.served < state.asked && !state.exited {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Serves the line until [`shutdown`] drains all runnable entries.
    pub(super) fn serve(&self) {
        loop {
            let (asked, limit, closing) = {
                let mut state = self.lock();
                while state.asked == state.served {
                    if state.closed {
                        state.exited = true;
                        drop(state);
                        self.moved.notify_all();
                        return;
                    }
                    if state.items.is_empty() {
                        state = self.work.wait(state).unwrap_or_else(|e| e.into_inner());
                    } else {
                        // Stands at something the CPU may write without a call of ours.
                        let (back, out) = self
                            .work
                            .wait_timeout(state, Duration::from_millis(1))
                            .unwrap_or_else(|e| e.into_inner());
                        state = back;
                        if out.timed_out() {
                            break;
                        }
                    }
                }
                (state.asked, state.next, state.closed)
            };
            self.look(limit);
            let mut state = self.lock();
            state.served = state.served.max(asked);
            if closing && state.asked == state.served {
                state.exited = true;
                drop(state);
                self.moved.notify_all();
                return;
            }
            drop(state);
            self.moved.notify_all();
        }
    }

    /// Does what is free to run of the entries before number `limit`.
    pub(super) fn look(&self, limit: u64) {
        while self.step(limit) {}
    }

    /// Does one entry: the oldest that is the first of its queue and free to
    /// run. Returns whether there was one. Only one thread calls this.
    fn step(&self, limit: u64) -> bool {
        // Each queue's first entry, oldest first.
        let mut heads: Vec<(u64, usize, Option<W::Ask>, bool)> = Vec::new();
        {
            let state = self.lock();
            for e in state.items.iter().take_while(|e| e.number < limit) {
                if !heads.iter().any(|h| h.1 == e.queue) {
                    heads.push((e.number, e.queue, e.what.ask(), e.what.shows()));
                }
            }
        }
        let Some(&(first, ..)) = heads.first() else {
            return false;
        };
        let ready = heads.iter().find(|(number, _, ask, shows)| match ask {
            Some(ask) => W::met(ask),
            // A present comes behind everything given before it.
            None => !shows || *number == first || !super::forces(),
        });
        let (number, forced) = match ready {
            Some(head) => (head.0, false),
            None => {
                // Nothing is free to run. With a present in the line, settle any
                // in-flight GPU work first so pending bottom-of-pipe writes and
                // late fence signals can satisfy the wait before forcing it.
                let has_present = super::forces()
                    && self
                        .lock()
                        .items
                        .iter()
                        .any(|e| e.number < limit && e.what.shows());
                if !has_present {
                    return false;
                }
                if W::settle_in_flight()
                    && let Some(head) = heads.iter().find(|(number, _, ask, shows)| match ask {
                        Some(ask) => W::met(ask),
                        None => !shows || *number == first || !super::forces(),
                    })
                {
                    (head.0, false)
                } else {
                    (first, true)
                }
            }
        };
        let mut entry = {
            let mut state = self.lock();
            let Some(at) = state.items.iter().position(|e| e.number == number) else {
                return false;
            };
            let Some(entry) = state.items.remove(at) else {
                return false;
            };
            state.running = Some(entry.queue);
            entry
        };
        let (shows, mut runs) = (entry.what.shows(), usize::from(entry.what.runs()));
        // Coalesce subsequent ready entries on the same queue into one submit.
        while runs > 0 && !forced {
            let next = {
                let mut state = self.lock();
                let at = state
                    .items
                    .iter()
                    .position(|e| e.queue == entry.queue && e.number < limit);
                at.and_then(|at| Some((at, state.items.remove(at)?)))
            };
            let Some((at, next)) = next else {
                break;
            };
            let Entry { number, queue, what } = next;
            match entry.what.take_along(what) {
                Ok(run) => runs += usize::from(run),
                Err(what) => {
                    self.lock()
                        .items
                        .insert(at, Entry { number, queue, what });
                    break;
                }
            }
        }
        entry.what.go(forced);
        {
            let mut state = self.lock();
            state.running = None;
            state.presents -= usize::from(shows);
            state.runs -= runs;
        }
        self.moved.notify_all();
        true
    }
}

/// One presented layer captured on the title thread before returning from `PresentX`.
pub(super) struct QueuedLayer {
    pub(super) copy: std::sync::Arc<crate::resource::HostTexture>,
    pub(super) resource: usize,
    pub(super) source: Option<[i32; 4]>,
    pub(super) place: Option<[f32; 4]>,
}

// SAFETY: `HostTexture` holds free-threaded D3D12 resources + atomics; `resource`
// is an opaque diagnostics tag never dereferenced on the submit thread.
unsafe impl Send for QueuedLayer {}

/// What the title's queues put in the line.
enum Job {
    /// The queue waits for the fence (its address) to reach the value.
    Wait(usize, u64),
    /// A part of a submission waits for a memory value.
    Value(crate::list::ValueWait),
    /// A submission, or a part of one: the lists' host sides and the order
    /// they run in.
    Run(usize, Vec<crate::list::Detached>, Vec<usize>),
    /// Parts taken along with a submission ([`crate::host::joins`]): where they
    /// begin in the order, and the signals given behind them.
    Joined(
        usize,
        Vec<crate::list::Detached>,
        Vec<usize>,
        Vec<usize>,
        Vec<(usize, u64)>,
    ),
    /// A signal of the queue's.
    Signal(usize, u64),
    /// A frame is shown: frame number and captured layers whose states are read
    /// from each `HostTexture::state` once all prior submissions have run.
    Present(u64, Vec<QueuedLayer>),
}

// SAFETY: D3D12 objects are free-threaded; a job is touched by whoever puts it
// in the line and then, once taken out, by the submit thread alone.
unsafe impl Send for Job {}

enum Ask {
    Wait(usize, u64),
    Value(crate::list::ValueWait),
}

impl Work for Job {
    type Ask = Ask;

    fn ask(&self) -> Option<Ask> {
        match self {
            &Job::Wait(fence, value) => Some(Ask::Wait(fence, value)),
            Job::Value(wait) => Some(Ask::Value(*wait)),
            _ => None,
        }
    }

    fn met(ask: &Ask) -> bool {
        match ask {
            &Ask::Wait(fence, value) => crate::fence::completed(fence as This) >= value,
            Ask::Value(wait) => super::value_met(wait),
        }
    }

    fn shows(&self) -> bool {
        matches!(self, Job::Present(..))
    }

    fn runs(&self) -> bool {
        matches!(self, Job::Run(..) | Job::Joined(..))
    }

    fn take_along(&mut self, next: Job) -> Result<bool, Job> {
        let (most, most_lists) = crate::host::joins();
        if most < 2 {
            return Err(next);
        }
        let (count, lists, signals) = match self {
            Job::Run(_, lists, order) => (1, (&*lists, &*order), &[][..]),
            Job::Joined(_, lists, order, parts, signals) => {
                (1 + parts.len(), (&*lists, &*order), &signals[..])
            }
            _ => return Err(next),
        };
        // Never coalesce during world-entry single-list anti-TDR bursts.
        if crate::host::world_single_submit_active(lists.1.len()) {
            return Err(next);
        }
        let hosts = || lists.1.iter().map(|&i| lists.0[i].host());
        match &next {
            Job::Value(wait) => {
                let met = wait.met()
                    || crate::host::late_met_known(wait) == Some(true)
                    || hosts().any(|list| crate::host::will_meet(list, wait));
                if !met {
                    return Err(next);
                }
            }
            &Job::Wait(fence, value) => {
                if crate::fence::completed(fence as This) < value
                    && !signals.iter().any(|&(f, v)| f == fence && v >= value)
                {
                    return Err(next);
                }
            }
            Job::Signal(..) => {}
            Job::Run(_, more, order) => {
                let runs: Vec<&crate::host::HostList> =
                    order.iter().map(|&i| more[i].host()).collect();
                let combined = lists.1.len() + runs.len();
                if count >= most
                    || combined > most_lists
                    || crate::host::world_single_submit_active(combined)
                    || !crate::host::joinable(hosts(), &runs)
                {
                    return Err(next);
                }
            }
            Job::Joined(..) | Job::Present(..) => return Err(next),
        }
        let taken = std::mem::replace(self, Job::Wait(0, 0));
        let (queue, mut lists, mut order, mut parts, mut signals) = match taken {
            Job::Run(queue, lists, order) => (queue, lists, order, Vec::new(), Vec::new()),
            Job::Joined(queue, lists, order, parts, signals) => {
                (queue, lists, order, parts, signals)
            }
            other => {
                *self = other;
                return Err(next);
            }
        };
        let run = matches!(next, Job::Run(..));
        match next {
            Job::Run(_, more, then) => {
                parts.push(order.len());
                order.extend(then.into_iter().map(|i| i + lists.len()));
                lists.extend(more);
                STATS[JOINED].fetch_add(1, Ordering::Relaxed);
            }
            Job::Signal(fence, value) => signals.push((fence, value)),
            _ => {}
        }
        *self = Job::Joined(queue, lists, order, parts, signals);
        Ok(run)
    }

    fn settle_in_flight() -> bool {
        crate::host::host().is_some_and(crate::host::Host::settle_in_flight_for_wait)
    }

    fn go(self, forced: bool) {
        let began = Instant::now();
        if forced {
            STATS[FORCED].fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::Forced, 1);
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!("a queue still stood at a wait at a present: it was not met")
            });
        }
        match self {
            Job::Wait(..) | Job::Value(..) => {}
            Job::Run(queue, lists, order) => {
                let _ = queue;
                #[cfg(feature = "diagnostics")]
                crate::capture::op(queue, || {
                    format!("RUN submission of {} lists (its thread's)", order.len())
                });
                match crate::host::host() {
                    Some(host) => host.execute_late(lists, order),
                    None => drop(lists),
                }
                QUEUED.fetch_sub(1, Ordering::Release);
            }
            Job::Joined(queue, lists, order, parts, signals) => {
                let _ = queue;
                #[cfg(feature = "diagnostics")]
                crate::capture::op(queue, || {
                    format!(
                        "RUN {} parts of submissions in one, {} lists (its thread's)",
                        1 + parts.len(),
                        order.len()
                    )
                });
                match crate::host::host() {
                    Some(host) => host.execute_parts(lists, order, &parts),
                    None => drop(lists),
                }
                QUEUED.fetch_sub(1 + parts.len() as u64, Ordering::Release);
                for (fence, value) in signals {
                    if !crate::host::late_signal(fence, value) {
                        crate::fence::set(fence as This, value);
                    }
                }
            }
            Job::Signal(fence, value) => {
                if !crate::host::late_signal(fence, value) {
                    crate::fence::set(fence as This, value);
                }
            }
            Job::Present(frame, queued_layers) => {
                if !queued_layers.is_empty()
                    && let Some(host) = crate::host::host()
                {
                    let layers: Vec<crate::host::Layer> = queued_layers
                        .iter()
                        .map(|q| crate::host::Layer {
                            texture: q.copy.texture.clone(),
                            state: q.copy.state.load(Ordering::Relaxed),
                            source: q.source,
                            place: q.place,
                        })
                        .collect();
                    let shown = host.present(&layers, frame);
                    #[cfg(feature = "diagnostics")]
                    if let (Some(first), Some(first_layer)) =
                        (queued_layers.first(), layers.first())
                    {
                        super::blinks(frame, first.resource as This, first_layer.state, shown);
                    }
                    #[cfg(not(feature = "diagnostics"))]
                    let _ = (shown, queued_layers.first().map(|q| q.resource));
                }
                QUEUED.fetch_sub(1, Ordering::Release);
            }
        }
        STATS[BUSY].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

static LANE: Lane<Job> = Lane::new();

/// Submissions and presents in the line that have not been given to the host
/// yet (`Acquire`/`Release` paired with `host::STARTED` in `retire_counted`).
static QUEUED: AtomicU64 = AtomicU64::new(0);

static STATS: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];
const RUNS: usize = 0;
const PRESENTS: usize = 1;
const DEPTH: usize = 2;
const DEEPEST: usize = 3;
const ROOM: usize = 4;
const AT_PRESENT: usize = 5;
const DRAINING: usize = 6;
const DRAINS: usize = 7;
const BUSY: usize = 8;
const FORCED: usize = 9;
const JOINED: usize = 10;

/// How many submissions may be in the line when a submit call returns
/// (`VICTORY_SUBMIT_DEPTH`, default `64`).
fn runs_most() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| number("VICTORY_SUBMIT_DEPTH").unwrap_or(64).max(1))
}

/// How many presents may be in the line when a present call returns
/// (`VICTORY_SUBMIT_FRAMES`, default `1`).
fn frames_most() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| number("VICTORY_SUBMIT_FRAMES").unwrap_or(1))
}

fn number(name: &str) -> Option<usize> {
    std::env::var(name).ok()?.trim().parse().ok()
}

thread_local! {
    /// True on the dedicated `victory-submit` thread so `drain()` never self-deadlocks.
    static OURS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether submissions are prepared by the dedicated `victory-submit` thread
/// (`VICTORY_ASYNC_SUBMIT`, default ON = `1`, `=0` disables). Requires
/// `late_free_present()` (`VICTORY_LATE_WAIT=3` or `VICTORY_RELAY>=1`) and
/// `cuts()` (`VICTORY_CUT_WAITS!=0`).
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let env = std::env::var("VICTORY_ASYNC_SUBMIT").ok();
        let wanted = env.as_deref().is_none_or(|v| v.trim() != "0");
        wanted && started(env.as_deref() == Some("1"))
    })
}

fn started(explicit: bool) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if !crate::host::late_free_present() || !super::cuts() {
            if explicit {
                tracing::warn!(
                    "VICTORY_ASYNC_SUBMIT=1 needs VICTORY_LATE_WAIT=3 (or VICTORY_RELAY) and VICTORY_CUT_WAITS!=0: \
                     submissions run on the calling thread"
                );
            }
            return false;
        }
        let worker = || {
            use windows_sys::Win32::System::Threading::THREAD_PRIORITY_ABOVE_NORMAL;
            crate::cores::keep_on_fast_cores("victory-submit");
            crate::cores::priority_if_asked("victory-submit", THREAD_PRIORITY_ABOVE_NORMAL);
            OURS.set(true);
            let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| LANE.serve()));
            if ended.is_err() {
                crate::host::fail(format_args!(
                    "the victory-submit thread that prepares and sends submissions panicked"
                ));
            }
        };
        match std::thread::Builder::new()
            .name("victory-submit".into())
            .spawn(worker)
        {
            Ok(_) => {
                let (join_parts, join_lists) = crate::host::joins();
                tracing::info!(
                    frames = frames_most(),
                    runs = runs_most(),
                    join_parts,
                    join_lists,
                    "VICTORY_ASYNC_SUBMIT=1: submissions prepared and coalesced on dedicated victory-submit thread"
                );
                true
            }
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    "no victory-submit thread: submissions run on the calling thread"
                );
                false
            }
        }
    })
}

/// Submissions in the line that the host has not begun (`crate::host::retire`
/// waits for them too).
pub(super) fn queued() -> u64 {
    QUEUED.load(Ordering::Acquire)
}

/// Something a queue may stand at moved.
pub(super) fn wake() {
    LANE.wake();
}

/// Before something that has to see earlier submissions sent: drains all
/// runnable entries in the line. No-op on `victory-submit` itself.
pub(super) fn drain() {
    if OURS.get() {
        return;
    }
    let began = Instant::now();
    LANE.drain();
    STATS[DRAINING].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    STATS[DRAINS].fetch_add(1, Ordering::Relaxed);
}

/// A submission of `lists` to queue `this`.
pub(super) fn submit(this: This, lists: &[This]) {
    let queue = this as usize;
    let jobs = jobs_of(this, lists);
    let runs = jobs.iter().filter(|j| j.runs()).count() as u64;
    if runs == 0 && jobs.is_empty() {
        return;
    }
    let before = QUEUED.fetch_add(runs, Ordering::Release);
    STATS[RUNS].fetch_add(runs, Ordering::Relaxed);
    STATS[DEPTH].fetch_add(before, Ordering::Relaxed);
    STATS[DEEPEST].fetch_max(before + runs, Ordering::Relaxed);
    LANE.push(queue, jobs);
    room(before + runs);
}

fn room(queued: u64) {
    if queued > runs_most() as u64 {
        let began = Instant::now();
        LANE.wait_runs(runs_most());
        STATS[ROOM].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

fn jobs_of(this: This, lists: &[This]) -> Vec<Job> {
    let queue = this as usize;
    let first = lists
        .iter()
        .position(|&l| crate::list::cut_list(l))
        .unwrap_or(lists.len());
    #[cfg(feature = "diagnostics")]
    crate::capture::op(queue, || {
        let named: Vec<String> = lists
            .iter()
            .map(|&l| match crate::list::host_list(l) {
                Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                None => format!("title {l:?}"),
            })
            .collect();
        format!(
            "SUBMIT queue kind {} lists {named:?} to the line (the first {first} in one piece)",
            super::queue(this).kind
        )
    });
    let mut jobs: Vec<Job> = Vec::new();
    if first > 0 {
        let (taken, order) = crate::list::detach(&lists[..first]);
        jobs.push(Job::Run(queue, taken, order));
    }
    if first < lists.len() {
        for (waits, taken, order) in crate::list::detach_parts(&lists[first..]) {
            jobs.extend(waits.into_iter().map(Job::Value));
            jobs.push(Job::Run(queue, taken, order));
        }
    }
    jobs
}

/// A signal of queue `this`: behind what it has in the line; if none, behind
/// flights in the air, or immediately.
pub(super) fn signal(this: This, fence: This, value: u64) {
    let fence = fence as usize;
    LANE.push_behind(this as usize, false, Job::Signal(fence, value), || {
        if !crate::host::late_signal(fence, value) {
            crate::fence::set(fence as This, value);
        }
    });
}

/// Queue `this` waits for `fence`: skipped if queue is empty and fence is
/// already reached.
pub(super) fn wait(this: This, fence: This, value: u64) {
    let always = crate::fence::completed(fence) < value;
    LANE.push_behind(this as usize, always, Job::Wait(fence as usize, value), || {});
}

/// Enqueues a present on queue `this` with captured layers and bounds presents
/// in flight to [`frames_most`].
pub(super) fn present(this: This, frame: u64, layers: Vec<QueuedLayer>) {
    QUEUED.fetch_add(1, Ordering::Release);
    STATS[PRESENTS].fetch_add(1, Ordering::Relaxed);
    LANE.push(this as usize, [Job::Present(frame, layers)]);
    let began = Instant::now();
    LANE.wait_presents(frames_most());
    STATS[AT_PRESENT].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// Per-frame telemetry line for `VICTORY_ASYNC_SUBMIT`.
pub(super) fn line(frames: f64) {
    let frames = frames.max(1.0);
    let s: Vec<f64> = STATS
        .iter()
        .map(|s| s.swap(0, Ordering::Relaxed) as f64)
        .collect();
    if s[RUNS] == 0.0 && s[PRESENTS] == 0.0 && s[BUSY] == 0.0 {
        return;
    }
    let ms = |i: usize| s[i] / 1000.0 / frames;
    tracing::info!(
        "async submit per frame (VICTORY_ASYNC_SUBMIT=1): {:.1} runs, {:.1} presents, \
         avg depth {:.1} (max {:.0}); worker {:.1} ms; title waits: room {:.1} ms, \
         present {:.1} ms, {:.1} drains {:.1} ms; forced waits {:.2}; coalesced {:.1} parts \
         (VICTORY_JOIN_PARTS)",
        s[RUNS] / frames,
        s[PRESENTS] / frames,
        s[DEPTH] / s[RUNS].max(1.0),
        s[DEEPEST],
        ms(BUSY),
        ms(ROOM),
        ms(AT_PRESENT),
        s[DRAINS] / frames,
        ms(DRAINING),
        s[FORCED] / frames,
        s[JOINED] / frames
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    type Log = Arc<Mutex<Vec<String>>>;

    enum T {
        Wait(usize, u64),
        Run(&'static str, Log),
        Slow(&'static str, Log, Arc<(Mutex<bool>, Condvar)>),
        Signal(usize, u64, Log),
        Present(&'static str, Log),
        Group(Vec<&'static str>, Log, Vec<(usize, u64)>),
    }

    impl Work for T {
        type Ask = (usize, u64);
        fn ask(&self) -> Option<(usize, u64)> {
            match self {
                &T::Wait(fence, value) => Some((fence, value)),
                _ => None,
            }
        }
        fn met(ask: &(usize, u64)) -> bool {
            crate::fence::completed(ask.0 as This) >= ask.1
        }
        fn shows(&self) -> bool {
            matches!(self, T::Present(..))
        }
        fn runs(&self) -> bool {
            matches!(self, T::Run(..) | T::Slow(..) | T::Group(..))
        }
        fn take_along(&mut self, next: T) -> Result<bool, T> {
            let T::Group(names, _, signals) = self else {
                return Err(next);
            };
            match next {
                T::Group(more, ..) if names.len() < 3 => {
                    names.extend(more);
                    Ok(true)
                }
                T::Wait(f, v)
                    if crate::fence::completed(f as This) >= v || signals.contains(&(f, v)) =>
                {
                    Ok(false)
                }
                T::Signal(f, v, _) => {
                    signals.push((f, v));
                    Ok(false)
                }
                other => Err(other),
            }
        }
        fn go(self, forced: bool) {
            match self {
                T::Wait(..) => {
                    if forced {
                        FORCED_HERE.with(|f| f.set(f.get() + 1));
                    }
                }
                T::Run(name, log) | T::Present(name, log) => {
                    log.lock().unwrap().push(name.into())
                }
                T::Slow(name, log, gate) => {
                    let mut open = gate.0.lock().unwrap();
                    while !*open {
                        open = gate.1.wait(open).unwrap();
                    }
                    log.lock().unwrap().push(name.into());
                }
                T::Signal(fence, value, log) => {
                    log.lock().unwrap().push(format!("signal {value}"));
                    crate::fence::set(fence as This, value);
                }
                T::Group(names, log, signals) => {
                    log.lock().unwrap().push(names.join("+"));
                    for (fence, value) in signals {
                        crate::fence::set(fence as This, value);
                    }
                }
            }
        }
    }

    thread_local! {
        static FORCED_HERE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }

    fn fence() -> usize {
        let mut f = std::ptr::null();
        assert_eq!(
            crate::fence::create(
                std::ptr::null(),
                0,
                0,
                &crate::fence::FENCE_IIDS[0],
                &mut f
            ),
            super::super::S_OK
        );
        f as usize
    }

    fn value(f: usize) -> u64 {
        crate::fence::completed(f as This)
    }

    fn look(lane: &Lane<T>) {
        let limit = lane.lock().next;
        lane.look(limit);
    }

    #[test]
    fn queues_keep_order_and_wait_for_each_others_fences() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let run = |name| T::Run(name, log.clone());
        lane.push(2, [T::Wait(f, 1), run("compute")]);
        lane.push(1, [run("draw 1")]);
        lane.push_behind(1, false, T::Signal(f, 1, log.clone()), || {
            panic!("the queue is not empty")
        });
        lane.push(1, [run("draw 2")]);
        look(&lane);
        assert_eq!(
            *log.lock().unwrap(),
            ["draw 1", "signal 1", "compute", "draw 2"]
        );
        assert_eq!(value(f), 1);
        let mut done = false;
        lane.push_behind(1, false, T::Signal(f, 2, log.clone()), || done = true);
        assert!(done);
    }

    #[test]
    fn submissions_coalesce_along_same_queue_and_balance_counts() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let part = |name| T::Group(vec![name], log.clone(), Vec::new());
        lane.push(1, [part("a"), T::Wait(f, 0), part("b")]);
        lane.push(
            2,
            [
                part("other queue"),
                T::Wait(f, 1),
                part("behind a's signal"),
            ],
        );
        lane.push(
            1,
            [T::Signal(f, 1, log.clone()), T::Wait(f, 1), part("c"), part("d")],
        );
        lane.push(
            1,
            [
                T::Wait(f, 9),
                part("held"),
                T::Present("present", log.clone()),
                part("next frame"),
            ],
        );
        let limit = lane.lock().next;
        lane.push(1, [part("later")]);
        lane.look(limit);
        assert_eq!(
            *log.lock().unwrap(),
            [
                "a+b+c",
                "other queue+behind a's signal",
                "d",
                "held",
                "present",
                "next frame"
            ]
        );
        look(&lane);
        assert_eq!(log.lock().unwrap().last().unwrap(), "later");
        let state = lane.lock();
        assert_eq!((state.presents, state.runs, state.items.len()), (0, 0, 0));
    }

    #[test]
    fn present_drains_prior_work_and_shutdown_is_deadlock_free() {
        let lane = Arc::new(Lane::<T>::new());
        let worker_lane = lane.clone();
        let handle = std::thread::spawn(move || worker_lane.serve());
        let log: Log = Default::default();
        let f = fence();
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        lane.push(1, [T::Slow("slow", log.clone(), gate.clone())]);
        lane.push_behind(1, false, T::Signal(f, 1, log.clone()), || {
            panic!("behind the submission")
        });
        lane.push(1, [T::Present("present 1", log.clone())]);
        lane.wait_presents(1);
        assert_eq!(value(f), 0);
        assert!(log.lock().unwrap().is_empty());
        while lane.lock().running.is_none() {
            std::thread::yield_now();
        }
        lane.push(1, [T::Run("second", log.clone())]);
        lane.push(1, [T::Present("present 2", log.clone())]);
        let opener = {
            let gate = gate.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(15));
                *gate.0.lock().unwrap() = true;
                gate.1.notify_all();
            })
        };
        lane.wait_presents(1);
        assert_eq!(value(f), 1, "first frame must complete before second present releases");
        lane.drain();
        assert_eq!(
            *log.lock().unwrap(),
            ["slow", "signal 1", "present 1", "second", "present 2"]
        );
        opener.join().unwrap();
        // Unmet wait at shutdown must NOT deadlock `drain` or `shutdown`.
        lane.push(1, [T::Wait(f, 99), T::Run("never", log.clone())]);
        lane.drain();
        assert_eq!(log.lock().unwrap().len(), 5);
        lane.shutdown();
        handle.join().unwrap();
    }
}
