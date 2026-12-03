//! Background heap buffer descriptor sweep (`VICTORY_HEAP_PASS_ASIDE`, on by
//! default; `=0` runs inline on the recording thread) and first-submitted-list
//! refresh routing (`VICTORY_SWEEP_FIRST`, on by default; `=0` places refreshes
//! on whichever list began the pass).
//!
//! Lists are recorded across multiple threads in arbitrary order and submitted
//! later. When `sweep_first()` is enabled, whichever list is **submitted** first
//! in a frame that picks views from a view heap receives the refreshes for that
//! frame's pass ([`HostList::take_given`]), preventing frame-late culling hazards
//! when list #2 is recorded first or list #1 is submitted after list #2.

use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use super::*;

/// A host buffer copy and the `[from, to)` title byte range to refresh.
pub(crate) type Refresh = (std::sync::Arc<crate::shadow::Shadow>, u64, u64);

/// Asynchronous result of a heap buffer pass running on `victory-aside`.
pub(crate) struct Coming(Mutex<Option<Arc<Vec<Refresh>>>>, std::sync::Condvar);

/// Microseconds lists waited for an aside pass since the last frame log line.
pub(crate) static WAITED: AtomicU64 = AtomicU64::new(0);

impl Coming {
    /// Returns the discovered refreshes, blocking until the pass finishes if needed.
    pub(crate) fn wait(&self) -> Arc<Vec<Refresh>> {
        let began = std::time::Instant::now();
        let mut found = self.0.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(found) = found.as_ref() {
                WAITED.fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
                return found.clone();
            }
            found = self.1.wait(found).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn found(&self, what: Vec<Refresh>) {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(what));
        self.1.notify_all();
    }

    /// Returns the refreshes immediately if the pass has already finished.
    fn now(&self) -> Option<Arc<Vec<Refresh>>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

/// Whether `heap_buffer_pass` runs off the recording thread (`VICTORY_HEAP_PASS_ASIDE`,
/// default ON; `=0` runs inline).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_PASS_ASIDE").is_none_or(|v| v != "0"))
}

/// Whether a frame's heap buffer refreshes go to the first list **submitted** in
/// the frame that picks views from the heap (`VICTORY_SWEEP_FIRST`, default ON;
/// `=0` disables).
pub(crate) fn sweep_first() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SWEEP_FIRST").is_none_or(|v| v != "0"))
}

type Key = (u64, u64, u64);

fn key(r: &Refresh) -> Key {
    (r.0.id(), r.1, r.2)
}

/// Per-`HostHeap` pass history and deduplicated refresh set for the current frame.
#[derive(Default)]
struct Sweeps {
    heap: u64,
    newest: Option<Arc<Coming>>,
    before: Option<Arc<Coming>>,
    frame: Option<u64>,
    placed: crate::turbo::FastSet<Key>,
}

impl Sweeps {
    fn new(heap: u64) -> Self {
        Self {
            heap,
            ..Default::default()
        }
    }

    /// Records that a pass over `heap` has begun.
    fn begun(&mut self, heap: u64, coming: &Arc<Coming>) {
        if self.heap != heap {
            *self = Sweeps::new(heap);
        }
        self.before = self.newest.replace(coming.clone());
    }

    /// Selects the pass a frame's first submitted list takes: the newest if it
    /// has already finished, else the list's own pass, else an earlier finished
    /// pass, else the newest pass (which will be waited on).
    fn pass(&self, own: Option<&Arc<Coming>>) -> Option<Arc<Coming>> {
        let ended = |c: &&Arc<Coming>| c.now().is_some();
        let newest = self.newest.as_ref().filter(ended);
        newest
            .or(own)
            .or(self.before.as_ref().filter(ended))
            .or(self.newest.as_ref())
            .cloned()
    }

    /// Resolves which pass a list submitted in `frame` for `heap` should wait
    /// on, and whether this list is the first submitted list of `frame`.
    fn turn(
        &mut self,
        frame: u64,
        heap: u64,
        own: Option<&Arc<Coming>>,
    ) -> Option<(Arc<Coming>, bool)> {
        if self.heap != heap {
            return own.map(|own| (own.clone(), true));
        }
        if self.frame != Some(frame) {
            self.frame = Some(frame);
            self.placed.clear();
            return self.pass(own).map(|pass| (pass, true));
        }
        own.map(|own| (own.clone(), false))
    }

    /// Filters `found` to ranges not yet given to any list in the current frame.
    fn rest(&mut self, found: &[Refresh]) -> Vec<Refresh> {
        self.rest_by(found, key)
    }

    fn rest_by<T: Clone>(&mut self, found: &[T], mut make_key: impl FnMut(&T) -> Key) -> Vec<T> {
        found
            .iter()
            .filter(|r| self.placed.insert(make_key(r)))
            .cloned()
            .collect()
    }
}

const MAX_TRACKED_HEAPS: usize = 16;

static SWEEPS: Mutex<Vec<Sweeps>> = Mutex::new(Vec::new());
/// Presents completed so far; submissions after a present belong to the next frame.
static SHOWN: AtomicU64 = AtomicU64::new(0);
/// Telemetry counters since the last log line:
/// `[0]`: first-in-frame submissions given refreshes,
/// `[1]`: of those, submissions that did not begin the pass themselves,
/// `[2]`: refreshes placed on first-in-frame submissions,
/// `[3]`: additional refreshes placed on later lists in the same frame.
static GIVEN: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn sweeps_for(list: &mut Vec<Sweeps>, host_id: u64) -> &mut Sweeps {
    if let Some(pos) = list.iter().position(|s| s.heap == host_id) {
        return &mut list[pos];
    }
    if list.len() >= MAX_TRACKED_HEAPS {
        list.remove(0);
    }
    list.push(Sweeps::new(host_id));
    list.last_mut().expect("pushed Sweeps entry")
}

/// Advances the submission frame boundary after a frame is presented.
pub(crate) fn shown() {
    SHOWN.fetch_add(1, Ordering::Relaxed);
}

/// Begins a pass over the buffer views of `host_id` on `victory-aside`.
pub(crate) fn sweep(
    host_id: u64,
    work: impl FnOnce() -> Vec<Refresh> + Send + 'static,
) -> Arc<Coming> {
    let mut sweeps = SWEEPS.lock().unwrap_or_else(|e| e.into_inner());
    let coming = begin(work);
    sweeps_for(&mut sweeps, host_id).begun(host_id, &coming);
    coming
}

/// Returns the deduplicated refreshes a list picking views of `host_id` receives
/// when it is submitted. `own` is the pass that this list began, if any.
pub(crate) fn given(host_id: u64, own: Option<&Arc<Coming>>) -> Vec<Refresh> {
    let frame = SHOWN.load(Ordering::Relaxed);
    let turn = {
        let mut sweeps = SWEEPS.lock().unwrap_or_else(|e| e.into_inner());
        sweeps
            .iter_mut()
            .find(|s| s.heap == host_id)
            .and_then(|s| s.turn(frame, host_id, own))
            .or_else(|| own.map(|o| (o.clone(), true)))
    };
    let Some((pass, first)) = turn else {
        return Vec::new();
    };
    // Wait outside `SWEEPS` so concurrent recording threads calling `sweep()` do not block.
    let found = pass.wait();
    let out = {
        let mut sweeps = SWEEPS.lock().unwrap_or_else(|e| e.into_inner());
        sweeps_for(&mut sweeps, host_id).rest(&found)
    };
    if first {
        GIVEN[0].fetch_add(1, Ordering::Relaxed);
        GIVEN[1].fetch_add(u64::from(own.is_none()), Ordering::Relaxed);
        GIVEN[2].fetch_add(out.len() as u64, Ordering::Relaxed);
    } else {
        GIVEN[3].fetch_add(out.len() as u64, Ordering::Relaxed);
    }
    out
}

/// Logs per-frame `VICTORY_SWEEP_FIRST` statistics in `Meter::frame`.
pub(super) fn log(frames: f64) {
    let frames = frames.max(1.0);
    let [first, moved, refreshes, more] =
        GIVEN.each_ref().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames);
    let waited_ms = WAITED.swap(0, Ordering::Relaxed) as f64 / 1e3 / frames;
    if first > 0.0 || waited_ms > 0.0 {
        tracing::info!(
            "the heap's buffers, per frame (VICTORY_SWEEP_FIRST): brought up to date with the first list submitted that picks from it \
             {first:.2} times, {refreshes:.0} of them ({moved:.2} where another list had begun the pass); {more:.1} more with later lists; waited {waited_ms:.2} ms"
        );
    }
}

type Job = Box<dyn FnOnce() + Send>;

/// Executes `work` sequentially on the dedicated `"victory-aside"` thread (or
/// inline if spawning/sending fails). Catches panics so waiters never wedge.
pub(crate) fn begin(work: impl FnOnce() -> Vec<Refresh> + Send + 'static) -> Arc<Coming> {
    static THREAD: OnceLock<Option<Mutex<std::sync::mpsc::Sender<Job>>>> = OnceLock::new();
    let coming = Arc::new(Coming(Mutex::new(None), std::sync::Condvar::new()));
    let told = coming.clone();
    let job: Job = Box::new(move || {
        let found = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).unwrap_or_default();
        told.found(found);
    });
    let thread = THREAD.get_or_init(|| {
        let (send, jobs) = std::sync::mpsc::channel::<Job>();
        std::thread::Builder::new()
            .name("victory-aside".into())
            .spawn(move || {
                crate::cores::keep_on_fast_cores("victory-aside");
                for job in jobs {
                    job();
                }
            })
            .ok()
            .map(|_| Mutex::new(send))
    });
    match thread {
        Some(send) => {
            if let Err(job) = send.lock().unwrap_or_else(|e| e.into_inner()).send(job) {
                (job.0)();
            }
        }
        None => job(),
    }
    coming
}

#[cfg(test)]
mod tests {
    use super::*;

    fn finished_coming(items: Vec<Refresh>) -> Arc<Coming> {
        let c = Arc::new(Coming(Mutex::new(None), std::sync::Condvar::new()));
        c.found(items);
        c
    }

    #[test]
    fn sweeps_turn_out_of_order_frame_boundary_and_discarded_list() {
        let heap = 42u64;
        let mut s = Sweeps::new(heap);

        // List A (recorded first) begins pass1; List B (recorded second, own=None) is submitted first.
        let pass1 = Arc::new(Coming(Mutex::new(None), std::sync::Condvar::new()));
        s.begun(heap, &pass1);
        let (picked, first) = s.turn(10, heap, None).expect("second list takes pass1");
        assert!(first);
        assert!(Arc::ptr_eq(&picked, &pass1));

        // Same frame: List A is submitted second with its own pass1.
        let (picked2, first2) = s.turn(10, heap, Some(&pass1)).expect("own pass on later list");
        assert!(!first2);
        assert!(Arc::ptr_eq(&picked2, &pass1));

        // Duplicate ranges within the same frame are deduplicated via `placed`.
        let r1 = (1u64, 0x1000u64, 0x2000u64);
        let r2 = (2u64, 0x3000u64, 0x4000u64);
        let key_fn = |r: &(u64, u64, u64)| *r;
        assert_eq!(s.rest_by(&[r1, r2, r1], key_fn), vec![r1, r2]);
        assert!(s.rest_by(&[r1, r2], key_fn).is_empty());

        // Frame boundary clears `placed` and gives first list of frame 11 refreshes again.
        pass1.found(Vec::new());
        let (_picked3, first3) = s.turn(11, heap, None).expect("next frame resets first");
        assert!(first3);
        assert_eq!(s.rest_by(&[r1], key_fn), vec![r1]);

        // Discarded pass: List C begins pass2 and is dropped without submission;
        // List D submitted in frame 12 still picks pass2 (never wedges) and if pass2
        // already finished, it prefers newest finished pass over older pass1.
        let pass2 = finished_coming(Vec::new());
        s.begun(heap, &pass2);
        let (picked4, first4) = s.turn(12, heap, None).expect("discarded pass still delivered");
        assert!(first4);
        assert!(Arc::ptr_eq(&picked4, &pass2));
    }

    #[test]
    fn begin_catches_panic_without_wedging_waiters() {
        let coming = begin(|| -> Vec<Refresh> { panic!("boom in aside worker") });
        let out = coming.wait();
        assert!(out.is_empty());
    }

    #[test]
    fn sweeps_dedup_real_refreshes_across_lists_and_put_among_shifts_placed_writes() {
        let Some(_host) = host() else {
            return;
        };
        let mut mem_a = vec![0u8; 64 << 10];
        let mut mem_b = vec![0u8; 64 << 10];
        let addr_a = mem_a.as_mut_ptr() as u64;
        let addr_b = mem_b.as_mut_ptr() as u64;
        let tag_a = 0xA51D_E001usize;
        let tag_b = 0xA51D_E002usize;
        crate::shadow::register(tag_a, addr_a, 64 << 10);
        crate::shadow::register(tag_b, addr_b, 64 << 10);
        let sa = crate::shadow::find(addr_a, 4096).expect("shadow a");
        let sb = crate::shadow::find(addr_b, 4096).expect("shadow b");

        // Test `Sweeps::rest` + `shown()` deduplicating across two lists in the same frame,
        // and resetting after `shown()` for the next frame.
        let host_id = 9001u64;
        let frame0 = SHOWN.load(Ordering::Relaxed);
        let sa_c = sa.clone();
        let sb_c = sb.clone();
        let pass_a = sweep(host_id, move || {
            vec![
                (sa_c.clone(), addr_a, addr_a + 4096),
                (sa_c, addr_a, addr_a + 4096),
                (sb_c, addr_b, addr_b + 8192),
            ]
        });
        // Second list (own = None) submitted first gets all unique refreshes.
        let first_given = given(host_id, None);
        assert_eq!(first_given.len(), 2);
        assert!(Arc::ptr_eq(&first_given[0].0, &sa));
        assert!(Arc::ptr_eq(&first_given[1].0, &sb));
        // Later list in the same frame gets nothing extra for identical ranges.
        let second_given = given(host_id, Some(&pass_a));
        assert!(second_given.is_empty());
        // After `shown()`, a new frame receives refreshes again.
        shown();
        assert_eq!(SHOWN.load(Ordering::Relaxed), frame0 + 1);
        let next_frame_given = given(host_id, None);
        assert_eq!(next_frame_given.len(), 2);

        // Test `put_among` updating `placed_writes` `after_step` when splicing ahead of them.
        let mut deferred = Deferred::default();
        deferred
            .copies
            .push(Step::Fill(0x1000, 0x2000, 64, None));
        deferred.copies.push(Step::GpuWrite(
            sa.clone(),
            addr_a as usize,
            256,
            WriteOrigin::PlacedCopy,
        ));
        deferred
            .placed_writes
            .push((addr_a as usize, addr_a as usize + 256, vec![sa.clone()], 2));
        deferred
            .placed_writes
            .push((addr_b as usize, addr_b as usize + 256, vec![sb.clone()], 0));

        let found = vec![
            (sa.clone(), addr_a, addr_a + 1024),
            (sb.clone(), addr_b, addr_b + 1024),
        ];
        put_among(&mut deferred, 1, &found);
        assert_eq!(deferred.copies.len(), 4);
        assert!(matches!(deferred.copies[1], Step::Refresh(..)));
        assert!(matches!(deferred.copies[2], Step::Refresh(..)));
        assert!(matches!(deferred.copies[3], Step::GpuWrite(..)));
        assert_eq!(
            deferred.placed_writes[0].3, 4,
            "after_step >= at must shift by inserted count"
        );
        assert_eq!(
            deferred.placed_writes[1].3, 0,
            "after_step < at must remain unchanged"
        );

        crate::shadow::unregister(tag_b, addr_b);
        crate::shadow::unregister(tag_a, addr_a);
    }

    #[test]
    fn host_list_out_of_order_take_given_close_and_reset_discard() {
        let Some(host) = host() else {
            return;
        };
        let mut mem = vec![0u8; 64 << 10];
        let addr = mem.as_mut_ptr() as u64;
        let tag = 0xA51D_E003usize;
        crate::shadow::register(tag, addr, 64 << 10);
        let shadow = crate::shadow::find(addr, 4096).expect("shadow");

        let host_id = 9002u64;
        shown();
        let list_a = host.new_list().expect("list_a");
        let list_b = host.new_list().expect("list_b");
        list_a.picks_from(host_id);
        let s1 = shadow.clone();
        list_a.refreshes_coming(host_id, move || vec![(s1, addr, addr + 2048)]);
        list_b.picks_from(host_id);

        // `close()` leaves `coming` for submission-order `take_given()` when `sweep_first()` is true.
        list_a.close();
        list_b.close();

        // Submit list_b BEFORE list_a (out-of-order submission).
        list_b.take_given();
        list_b.take_coming();
        list_a.take_given();
        list_a.take_coming();
        assert_eq!(
            list_b.deferred().copies.len(),
            1,
            "first-submitted list_b receives the pass's refresh"
        );
        assert!(
            list_a.deferred().copies.is_empty(),
            "second-submitted list_a gets zero duplicate refreshes"
        );

        // Discarded list: `reset()` drops `coming`/`picks` without blocking or wedging next frame.
        list_a.reset();
        list_b.reset();
        let gate = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
        let gate_c = gate.clone();
        let s2 = shadow.clone();
        list_a.picks_from(host_id);
        list_a.refreshes_coming(host_id, move || {
            let mut open = gate_c.0.lock().unwrap();
            while !*open {
                open = gate_c.1.wait(open).unwrap();
            }
            vec![(s2, addr, addr + 1024)]
        });
        list_a.close(); // must return immediately without stalling on blocked `coming`
        list_a.reset(); // must drop `coming` and `picks` without waiting
        {
            *gate.0.lock().unwrap() = true;
            gate.1.notify_all();
        }
        shown();
        list_b.picks_from(host_id);
        list_b.close();
        list_b.take_given();
        list_b.take_coming();
        assert_eq!(list_b.deferred().copies.len(), 1);

        list_b.reset();
        crate::shadow::unregister(tag, addr);
        place::prune_dead();
    }
}
