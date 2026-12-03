//! Unified background disposal and host-list recycle contour (`VICTORY_REAPER=1`,
//! off by default).
//!
//! When enabled (`VICTORY_REAPER=1`), landed host-list resets (`recycle` /
//! `recycle_landed`) and retired D3D12 COM drops (`dispose`) fan out in parallel
//! across all `THREAD_PRIORITY_NORMAL` reaper workers (`VICTORY_REAPER_THREADS`,
//! default `clamp(cores / 4, 2, 6)`). When off (default) or under critical
//! commit pressure, work runs inline with zero background threads.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::Sender;

const SUBMIT: usize = 0;
const LATE: usize = 1;
const RELAY: usize = 2;
const REAPER: usize = 3;
const OTHER: usize = 4;
const NAMES: [&str; 5] = ["submit", "late-wait", "relay", "reaper", "other"];

static LISTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static LIST_US: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static DROPS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static DROP_US: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static PHASE_D3D_RESET_US: AtomicU64 = AtomicU64::new(0);
static PHASE_CLEAR_HELD_US: AtomicU64 = AtomicU64::new(0);
static PHASE_OVERFLOW_DROP_US: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(crate) fn add_d3d_reset_us(us: u64) {
    if us > 0 {
        PHASE_D3D_RESET_US.fetch_add(us, Relaxed);
    }
}

#[inline]
pub(crate) fn add_clear_held_us(us: u64) {
    if us > 0 {
        PHASE_CLEAR_HELD_US.fetch_add(us, Relaxed);
    }
}

#[inline]
pub(crate) fn add_overflow_drop_us(us: u64) {
    if us > 0 {
        PHASE_OVERFLOW_DROP_US.fetch_add(us, Relaxed);
    }
}

/// Whether disposal and host-list recycling run on the background reaper pool.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REAPER").is_some_and(|v| v == "1"))
}

fn class() -> usize {
    thread_local! {
        static CLASS: usize = match std::thread::current().name() {
            Some("victory-submit") => SUBMIT,
            Some("victory-late-wait") => LATE,
            Some("victory-relay") => RELAY,
            Some(n) if n.starts_with("victory-reaper") => REAPER,
            _ => OTHER,
        };
    }
    CLASS.with(|c| *c)
}

struct Job(Box<dyn FnOnce() + Send>);

struct Reapers {
    txs: Vec<Sender<Job>>,
    next: AtomicU64,
}

fn worker_count() -> usize {
    static WORKERS: OnceLock<usize> = OnceLock::new();
    *WORKERS.get_or_init(|| {
        std::env::var("VICTORY_REAPER_THREADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or_else(|| {
                std::thread::available_parallelism().map_or(2, |n| (n.get() / 4).clamp(2, 6))
            })
            .clamp(1, 16)
    })
}

fn reapers() -> Option<&'static Reapers> {
    if !on() {
        return None;
    }
    static REAPERS: OnceLock<Option<Reapers>> = OnceLock::new();
    REAPERS
        .get_or_init(|| {
            let count = worker_count();
            let mut txs = Vec::with_capacity(count);
            for i in 0..count {
                let (tx, rx) = std::sync::mpsc::channel::<Job>();
                let thread_name = if i == 0 {
                    "victory-reaper".to_owned()
                } else {
                    format!("victory-reaper-{i}")
                };
                match std::thread::Builder::new().name(thread_name.clone()).spawn(move || {
                    use windows_sys::Win32::System::Threading::THREAD_PRIORITY_NORMAL;
                    crate::cores::priority_if_asked(&thread_name, THREAD_PRIORITY_NORMAL);
                    for Job(work) in rx {
                        work();
                    }
                }) {
                    Ok(_) => txs.push(tx),
                    Err(e) if i == 0 => {
                        tracing::warn!(
                            error = %e,
                            "no reaper thread: host lists are reset where they land"
                        );
                        return None;
                    }
                    Err(_) => {}
                }
            }
            tracing::info!(
                workers = txs.len(),
                "VICTORY_REAPER=1: landed host lists reset and retired objects dropped on background reaper threads"
            );
            Some(Reapers {
                txs,
                next: AtomicU64::new(0),
            })
        })
        .as_ref()
}

fn worker_index(ordered: bool, next: u64, count: usize) -> usize {
    if ordered || count <= 1 {
        0
    } else {
        (next as usize) % count
    }
}

fn run(ordered: bool, work: impl FnOnce() + Send + 'static) {
    if crate::residency::critical_commit() {
        work();
        return;
    }
    match reapers() {
        Some(r) => {
            let idx = worker_index(ordered, r.next.fetch_add(1, Relaxed), r.txs.len());
            if let Err(std::sync::mpsc::SendError(Job(work))) = r.txs[idx].send(Job(Box::new(work)))
            {
                work();
            }
        }
        None => work(),
    }
}

fn run_recycle(lists: Vec<crate::list::Detached>, ran: Vec<usize>, landed: bool) {
    if lists.is_empty() {
        return;
    }
    let tagged: Vec<(crate::list::Detached, bool)> = lists
        .into_iter()
        .enumerate()
        .map(|(i, d)| (d, ran.contains(&i)))
        .collect();
    let workers = if crate::residency::critical_commit() {
        1
    } else {
        reapers().map_or(1, |r| r.txs.len())
    };
    if workers > 1 && tagged.len() >= 4 {
        let chunk = tagged.len().div_ceil(workers).max(2);
        let mut iter = tagged.into_iter();
        loop {
            let part: Vec<(crate::list::Detached, bool)> = iter.by_ref().take(chunk).collect();
            if part.is_empty() {
                break;
            }
            run(false, move || {
                let n = part.len() as u64;
                let (reset_us, drop_us, dropped) = crate::list::recycle_tagged(part, landed);
                crate::profiler::add(crate::profiler::Metric::ReaperResetUs, reset_us);
                if drop_us > 0 {
                    crate::profiler::add(crate::profiler::Metric::ReaperDropUs, drop_us);
                }
                let c = class();
                LISTS[c].fetch_add(n, Relaxed);
                LIST_US[c].fetch_add(reset_us, Relaxed);
                if dropped > 0 || drop_us > 0 {
                    DROPS[c].fetch_add(dropped.max(1), Relaxed);
                    DROP_US[c].fetch_add(drop_us, Relaxed);
                }
            });
        }
        return;
    }
    run(false, move || {
        let n = tagged.len() as u64;
        let (reset_us, drop_us, dropped) = crate::list::recycle_tagged(tagged, landed);
        crate::profiler::add(crate::profiler::Metric::ReaperResetUs, reset_us);
        if drop_us > 0 {
            crate::profiler::add(crate::profiler::Metric::ReaperDropUs, drop_us);
        }
        let c = class();
        LISTS[c].fetch_add(n, Relaxed);
        LIST_US[c].fetch_add(reset_us, Relaxed);
        if dropped > 0 || drop_us > 0 {
            DROPS[c].fetch_add(dropped.max(1), Relaxed);
            DROP_US[c].fetch_add(drop_us, Relaxed);
        }
    });
}

/// Recycles synchronously completed lists (`crate::list::recycle_tagged`),
/// fanning out across reaper workers when `VICTORY_REAPER=1` or inline when off.
pub(crate) fn recycle(lists: Vec<crate::list::Detached>, ran: Vec<usize>) {
    run_recycle(lists, ran, false);
}

/// Recycles landed async flight lists immediately in parallel across reaper
/// workers, dropping already-landed CPU state/uploads directly and only
/// deferring `host.take_held()` through `bury_lag` when `VICTORY_BURY_LAG > 0`.
pub(crate) fn recycle_landed(lists: Vec<crate::list::Detached>, ran: Vec<usize>) {
    run_recycle(lists, ran, true);
}

/// Drops retired objects whose GPU submissions + `bury_lag` have finished,
/// across all reaper workers when `VICTORY_REAPER=1` or inline when off.
pub(crate) fn dispose<T: Send + 'static>(objects: T) {
    run(false, move || {
        let started = std::time::Instant::now();
        drop(objects);
        let us = started.elapsed().as_micros() as u64;
        crate::profiler::add(crate::profiler::Metric::ReaperDropUs, us);
        let c = class();
        DROPS[c].fetch_add(1, Relaxed);
        DROP_US[c].fetch_add(us, Relaxed);
    });
}

/// Drops overflow idle host lists asynchronously (off the `recycle` reset path)
/// and records their duration under `overflow_drop` and `ReaperDropUs`.
pub(crate) fn dispose_overflow<T: Send + 'static>(objects: T) {
    run(false, move || {
        let started = std::time::Instant::now();
        drop(objects);
        let us = started.elapsed().as_micros() as u64;
        add_overflow_drop_us(us);
        crate::profiler::add(crate::profiler::Metric::ReaperDropUs, us);
        let c = class();
        DROPS[c].fetch_add(1, Relaxed);
        DROP_US[c].fetch_add(us, Relaxed);
    });
}

/// Drops a batch of retired objects, fanning large vectors across all reaper
/// workers in parallel when `VICTORY_REAPER=1` so thousands of COM releases do
/// not serialize onto a single background thread.
pub(crate) fn dispose_vec<T: Send + 'static>(items: Vec<T>) {
    if items.is_empty() {
        return;
    }
    let workers = if crate::residency::critical_commit() {
        1
    } else {
        reapers().map_or(1, |r| r.txs.len())
    };
    if workers > 1 && items.len() >= 64 {
        let chunk = items.len().div_ceil(workers).max(32);
        let mut iter = items.into_iter();
        loop {
            let part: Vec<T> = iter.by_ref().take(chunk).collect();
            if part.is_empty() {
                break;
            }
            dispose(part);
        }
        return;
    }
    dispose(items);
}

/// Per-frame telemetry line summarizing reaper resets and object drops.
pub(crate) fn summary(frames: f64) -> String {
    let frames = frames.max(1.0);
    let mut out = format!("reaper {}:", if on() { "on" } else { "off" });
    let mut any_work = false;
    for (c, name) in NAMES.iter().enumerate() {
        let lists = LISTS[c].swap(0, Relaxed);
        let list_us = LIST_US[c].swap(0, Relaxed);
        let drops = DROPS[c].swap(0, Relaxed);
        let drop_us = DROP_US[c].swap(0, Relaxed);
        if lists == 0 && drops == 0 {
            continue;
        }
        any_work = true;
        out += &format!(
            " {name} {:.1} lists {:.2} ms resetting + {:.2} ms dropping objects per frame;",
            lists as f64 / frames,
            list_us as f64 / 1e3 / frames,
            drop_us as f64 / 1e3 / frames
        );
    }
    let d3d_reset_us = PHASE_D3D_RESET_US.swap(0, Relaxed);
    let clear_held_us = PHASE_CLEAR_HELD_US.swap(0, Relaxed);
    let overflow_drop_us = PHASE_OVERFLOW_DROP_US.swap(0, Relaxed);
    if any_work || d3d_reset_us > 0 || clear_held_us > 0 || overflow_drop_us > 0 {
        out += &format!(
            " [phases/frame: d3d_reset={:.2} ms, clear_held={:.2} ms, overflow_drop={:.2} ms]",
            d3d_reset_us as f64 / 1e3 / frames,
            clear_held_us as f64 / 1e3 / frames,
            overflow_drop_us as f64 / 1e3 / frames,
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unordered_work_fans_out_across_all_workers() {
        assert_eq!(worker_index(true, 0, 4), 0);
        assert_eq!(worker_index(true, 3, 4), 0);
        assert_eq!(worker_index(false, 0, 1), 0);
        let seen: Vec<usize> = (0..8).map(|n| worker_index(false, n, 4)).collect();
        assert_eq!(seen, vec![0, 1, 2, 3, 0, 1, 2, 3]);
    }

    #[test]
    fn dispose_vec_drops_large_batches_completely() {
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };
        struct Item(Arc<AtomicUsize>);
        impl Drop for Item {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::AcqRel);
            }
        }
        let dropped = Arc::new(AtomicUsize::new(0));
        let batch: Vec<Item> = (0..160).map(|_| Item(dropped.clone())).collect();
        dispose_vec(batch);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while dropped.load(Ordering::Acquire) < 160 && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert_eq!(dropped.load(Ordering::Acquire), 160);
    }

    #[test]
    fn summary_reports_split_reset_drop_and_phase_timings() {
        let _ = summary(1.0);
        LISTS[0].fetch_add(10, Relaxed);
        LIST_US[0].fetch_add(4_000, Relaxed);
        DROPS[0].fetch_add(6, Relaxed);
        DROP_US[0].fetch_add(12_000, Relaxed);
        add_d3d_reset_us(1_500);
        add_clear_held_us(2_500);
        add_overflow_drop_us(6_000);

        let line = summary(2.0);
        assert!(line.contains("lists 2.00 ms resetting + 6.00 ms dropping objects per frame"));
        assert!(line.contains("[phases/frame: d3d_reset=0.75 ms, clear_held=1.25 ms, overflow_drop=3.00 ms]"));
        assert!(summary(1.0).ends_with("reaper on:") || summary(1.0).ends_with("reaper off:"));
    }
}
