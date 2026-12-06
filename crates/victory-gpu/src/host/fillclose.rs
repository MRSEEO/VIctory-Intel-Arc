//! Transient CBV fills (`Step::Fill` from `GPU_EXECUTE_READ` memory) executed
//! at [`super::HostList::close`] on the parallel recording threads instead of
//! on the single-threaded submit worker (`VICTORY_FILL_CLOSE=1|verify`, off by
//! default).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    On,
    Verify,
}

fn parse_mode(raw: Option<&str>) -> Mode {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "on" | "true") => Mode::On,
        Some("2" | "verify") => Mode::Verify,
        _ => Mode::Off,
    }
}

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| parse_mode(std::env::var("VICTORY_FILL_CLOSE").ok().as_deref()))
}

#[inline]
pub(crate) fn enabled() -> bool {
    mode() != Mode::Off
}

// [0] done_fills, [1] done_bytes, [2] done_us, [3] closes,
// [4] left_elsewhere, [5] left_bytes, [6] unclosed,
// [7] verify_compared, [8] verify_diff, [9] verify_diff_bytes
static STATS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

#[derive(Default)]
pub(crate) struct AtClose {
    fills: Vec<(usize, usize, usize)>,
    verify_kept: Vec<u8>,
    verify_spans: Vec<(usize, usize, usize, usize)>,
}

impl AtClose {
    pub(crate) fn hold(&mut self, dst: usize, src: usize, len: usize) -> bool {
        if !enabled() || len == 0 {
            return false;
        }
        if !crate::wc::in_execute_read(src, len) {
            STATS[4].fetch_add(1, Relaxed);
            STATS[5].fetch_add(len as u64, Relaxed);
            return false;
        }
        self.fills.push((dst, src, len));
        true
    }

    pub(crate) fn take_pending(&mut self) -> Vec<(usize, usize, usize)> {
        if self.fills.is_empty() {
            Vec::new()
        } else {
            std::mem::take(&mut self.fills)
        }
    }

    pub(crate) fn run_taken(&mut self, fills: Vec<(usize, usize, usize)>, closed: bool) {
        if fills.is_empty() {
            return;
        }
        let verify = closed && mode() == Mode::Verify;
        let started = std::time::Instant::now();
        let mut bytes = 0u64;
        for &(dst, src, len) in &fills {
            if verify {
                let off = self.verify_kept.len();
                self.verify_kept.resize(off + len, 0);
                super::copy_mapped(self.verify_kept[off..].as_mut_ptr(), src as *const u8, len, false);
                // SAFETY: `dst` is `len` bytes of the list's mapped upload scratch.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        self.verify_kept[off..].as_ptr(),
                        dst as *mut u8,
                        len,
                    );
                }
                self.verify_spans.push((dst, src, len, off));
            } else {
                super::copy_mapped(dst as *mut u8, src as *const u8, len, false);
            }
            crate::wc::up(src, len as u64);
            bytes = bytes.saturating_add(len as u64);
        }
        let us = started.elapsed().as_micros() as u64;
        if closed {
            STATS[0].fetch_add(fills.len() as u64, Relaxed);
            STATS[1].fetch_add(bytes, Relaxed);
            STATS[2].fetch_add(us, Relaxed);
            STATS[3].fetch_add(1, Relaxed);
        } else {
            STATS[6].fetch_add(fills.len() as u64, Relaxed);
            STATS[5].fetch_add(bytes, Relaxed);
        }
        // Keep allocation capacity on `self.fills` for steady-state reuse.
        if self.fills.is_empty() && fills.capacity() <= super::DEFERRED_BURST_CAP {
            let mut reused = fills;
            reused.clear();
            self.fills = reused;
        }
    }

    pub(crate) fn verify_at_submit(&mut self) {
        if self.verify_spans.is_empty() {
            return;
        }
        static WARNED: AtomicU64 = AtomicU64::new(0);
        let mut now = Vec::new();
        for &(dst, src, len, off) in &self.verify_spans {
            now.clear();
            now.resize(len, 0);
            super::copy_mapped(now.as_mut_ptr(), src as *const u8, len, false);
            STATS[7].fetch_add(1, Relaxed);
            let then = &self.verify_kept[off..off + len];
            if then != now.as_slice() {
                let diff = then.iter().zip(&now).filter(|(a, b)| a != b).count();
                STATS[8].fetch_add(1, Relaxed);
                STATS[9].fetch_add(diff as u64, Relaxed);
                // Self-heal destination with submit-time bytes so verify mode cannot corrupt/TDR.
                // SAFETY: `dst` is `len` bytes of the list's mapped upload scratch.
                unsafe {
                    std::ptr::copy_nonoverlapping(now.as_ptr(), dst as *mut u8, len);
                }
                if WARNED.fetch_add(1, Relaxed) < 16 {
                    tracing::warn!(
                        src = format_args!("{src:#x}"),
                        len,
                        diff,
                        "VICTORY_FILL_CLOSE=verify mismatch between close() and submit() (self-healed)"
                    );
                }
            }
        }
        self.verify_kept.clear();
        self.verify_spans.clear();
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.fills.is_empty()
    }

    pub(crate) fn clear_in_place(&mut self) {
        super::clear_vec_keep_cap(&mut self.fills);
        super::clear_vec_keep_cap(&mut self.verify_kept);
        super::clear_vec_keep_cap(&mut self.verify_spans);
    }
}

pub(crate) fn log_telemetry(frames: f64) {
    if !enabled() {
        return;
    }
    let f = frames.max(1.0);
    let c: [f64; 10] = std::array::from_fn(|i| STATS[i].swap(0, Relaxed) as f64 / f);
    if c[0] + c[4] + c[6] == 0.0 {
        return;
    }
    if mode() == Mode::Verify {
        tracing::info!(
            "fill_close (VICTORY_FILL_CLOSE=verify): {:.0}/f done at close ({:.2} MB, {:.2} ms/thr across {:.0} closes), \
             {:.0}/f left ({:.2} MB, unclosed={:.1}); verify: {:.0} compared, {:.1} diff ({:.0} B)",
            c[0],
            c[1] / 1e6,
            c[2] / 1e3,
            c[3],
            c[4],
            c[5] / 1e6,
            c[6],
            c[7],
            c[8],
            c[9],
        );
    } else {
        tracing::info!(
            "fill_close (VICTORY_FILL_CLOSE=1): {:.0}/f done at close ({:.2} MB, {:.2} ms/thr across {:.0} closes), \
             {:.0}/f left outside execute-read ({:.2} MB, unclosed={:.1})",
            c[0],
            c[1] / 1e6,
            c[2] / 1e3,
            c[3],
            c[4],
            c[5] / 1e6,
            c[6],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fill_close_parses_modes_and_executes_execute_read_fills() {
        assert_eq!(parse_mode(None), Mode::Off);
        assert_eq!(parse_mode(Some("0")), Mode::Off);
        assert_eq!(parse_mode(Some("1")), Mode::On);
        assert_eq!(parse_mode(Some("verify")), Mode::Verify);
        assert_eq!(parse_mode(Some("2")), Mode::Verify);

        let src = vec![0x5Au8; 256];
        let mut dst = vec![0u8; 256];
        crate::wc::title_memory_protection(src.as_ptr() as usize, src.len(), 0x8404);
        assert!(crate::wc::in_execute_read(src.as_ptr() as usize, src.len()));
        assert!(!crate::wc::in_execute_read(dst.as_ptr() as usize, dst.len()));

        let mut close = AtClose::default();
        close.fills.push((dst.as_mut_ptr() as usize, src.as_ptr() as usize, src.len()));
        let taken = close.take_pending();
        close.run_taken(taken, true);
        assert_eq!(dst, src);
        assert!(close.is_empty());

        // Overwriting protection without GPU_EXECUTE_READ clears the execute-read range.
        crate::wc::title_memory_protection(src.as_ptr() as usize, src.len(), 0x2404);
        assert!(!crate::wc::in_execute_read(src.as_ptr() as usize, src.len()));
    }
}
