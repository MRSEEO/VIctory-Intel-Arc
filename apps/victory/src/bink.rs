//! Minimal opt-in IAT hook on `Bink2Scarlett.dll` for `VICTORY_SKIP_INTRO=1`.
//!
//! Only intercepts 5 imports (`BinkOpenWithOptions`, `BinkSetWillLoop`,
//! `BinkWait`, `BinkNextFrame`, `BinkClose`) while delegating the remaining
//! imports directly to the loaded `Bink2Scarlett.dll`.
//!
//! Strictly opt-in (default OFF) and strictly gated to pre-3D-world startup
//! videos (`!victory_gpu::in_world()`): once the first 3D world frame has been
//! presented — or if a video is marked looping via `BinkSetWillLoop(..., 1)` —
//! all calls pass straight through to `Bink2Scarlett.dll` unmodified.

use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicU32, Ordering};

use victory_loader::{ImportResolver, LoadedImage, Provenance, Resolution};
use victory_pe::ImportSymbol;

type BinkOpenWithOptionsFn =
    unsafe extern "system" fn(*const c_void, *const c_void, u32) -> *mut c_void;
type BinkSetWillLoopFn = unsafe extern "system" fn(*mut c_void, i32);
type BinkWaitFn = unsafe extern "system" fn(*mut c_void) -> i32;
type BinkNextFrameFn = unsafe extern "system" fn(*mut c_void);
type BinkCloseFn = unsafe extern "system" fn(*mut c_void);

/// Verified `Bink2Scarlett.dll` `struct BINK` field offsets:
/// - `+0x00`: `Width: u32`
/// - `+0x04`: `Height: u32`
/// - `+0x08`: `Frames: u32`
/// - `+0x0C`: `FrameNum: u32`
/// - `+0x10`: `LastFrameNum: u32`
const OFF_WIDTH: usize = 0x00;
const OFF_HEIGHT: usize = 0x04;
const OFF_FRAMES: usize = 0x08;
const OFF_FRAME_NUM: usize = 0x0C;
const OFF_LAST_FRAME_NUM: usize = 0x10;

struct RealExports {
    open_with_options: BinkOpenWithOptionsFn,
    set_will_loop: BinkSetWillLoopFn,
    wait: BinkWaitFn,
    next_frame: BinkNextFrameFn,
    close: BinkCloseFn,
}

static REAL: OnceLock<RealExports> = OnceLock::new();
static MAX_SKIPS: AtomicU32 = AtomicU32::new(0);
static OPENED_PRE_WORLD: AtomicU32 = AtomicU32::new(0);
static REACHED_EOF: AtomicU32 = AtomicU32::new(0);
struct IntroHandle {
    address: usize,
    video: u32,
    reached_eof: bool,
}

static INTRO_HANDLES: Mutex<Vec<IntroHandle>> = Mutex::new(Vec::new());

fn intro_handles() -> std::sync::MutexGuard<'static, Vec<IntroHandle>> {
    INTRO_HANDLES.lock().unwrap_or_else(|err| err.into_inner())
}

/// Parses `VICTORY_SKIP_INTRO`:
/// - unset / `""` / `"0"` / `"off"` / `"false"` -> `0` (disabled)
/// - `"1"` / `"on"` / `"true"` -> `1` (skip the first startup Bink video)
/// - positive integer `N` (clamped `1..=4`) -> skip up to `N` startup non-looping videos
fn parse_limit(raw: &str) -> u32 {
    let trimmed = raw.trim().to_ascii_lowercase();
    if trimmed.is_empty() || matches!(trimmed.as_str(), "0" | "off" | "false") {
        return 0;
    }
    if matches!(trimmed.as_str(), "on" | "true") {
        return 1;
    }
    trimmed
        .parse::<u32>()
        .ok()
        .map_or(0, |n| n.min(4))
}

fn configured_limit() -> u32 {
    std::env::var("VICTORY_SKIP_INTRO")
        .ok()
        .map_or(0, |v| parse_limit(&v))
}

/// Optional IAT wrapper that intercepts only the 5 Bink playback control imports
/// when `VICTORY_SKIP_INTRO` is enabled and `Bink2Scarlett.dll` is loaded.
pub struct IntroResolver<'a> {
    inner: &'a dyn ImportResolver,
    active: bool,
}

impl<'a> IntroResolver<'a> {
    pub fn new(inner: &'a dyn ImportResolver, dlls: &[(String, LoadedImage)]) -> Self {
        let limit = configured_limit();
        if limit == 0 {
            return Self {
                inner,
                active: false,
            };
        }
        let Some((_, bink_dll)) = dlls
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case("bink2scarlett.dll"))
        else {
            tracing::warn!("VICTORY_SKIP_INTRO enabled, but bink2scarlett.dll is not loaded");
            return Self {
                inner,
                active: false,
            };
        };
        let resolve_fn = |name: &str| bink_dll.export(name);
        let (Some(open), Some(will_loop), Some(wait), Some(next), Some(close)) = (
            resolve_fn("BinkOpenWithOptions"),
            resolve_fn("BinkSetWillLoop"),
            resolve_fn("BinkWait"),
            resolve_fn("BinkNextFrame"),
            resolve_fn("BinkClose"),
        ) else {
            tracing::warn!("VICTORY_SKIP_INTRO: expected Bink2Scarlett.dll exports missing; hook disabled");
            return Self {
                inner,
                active: false,
            };
        };
        // SAFETY: addresses came directly from `GetProcAddress` on the loaded `Bink2Scarlett.dll`
        // matching the exact Win64 C signatures used by Xbox Series X|S titles.
        let exports = unsafe {
            RealExports {
                open_with_options: std::mem::transmute::<usize, BinkOpenWithOptionsFn>(open),
                set_will_loop: std::mem::transmute::<usize, BinkSetWillLoopFn>(will_loop),
                wait: std::mem::transmute::<usize, BinkWaitFn>(wait),
                next_frame: std::mem::transmute::<usize, BinkNextFrameFn>(next),
                close: std::mem::transmute::<usize, BinkCloseFn>(close),
            }
        };
        let _ = REAL.set(exports);
        MAX_SKIPS.store(limit, Ordering::Relaxed);
        tracing::info!(
            max_skips = limit,
            "VICTORY_SKIP_INTRO active: hooked 5 Bink2Scarlett.dll IAT imports (pre-world only)"
        );
        Self {
            inner,
            active: true,
        }
    }
}

impl ImportResolver for IntroResolver<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        if self.active && dll.eq_ignore_ascii_case("bink2scarlett.dll") {
            let hooked = match symbol {
                ImportSymbol::Name { name, .. } => match name.as_str() {
                    "BinkOpenWithOptions" => Some(hook_bink_open_with_options as *const () as usize),
                    "BinkSetWillLoop" => Some(hook_bink_set_will_loop as *const () as usize),
                    "BinkWait" => Some(hook_bink_wait as *const () as usize),
                    "BinkNextFrame" => Some(hook_bink_next_frame as *const () as usize),
                    "BinkClose" => Some(hook_bink_close as *const () as usize),
                    _ => None,
                },
                ImportSymbol::Ordinal(_) => None,
            };
            if let Some(address) = hooked {
                return Resolution::Found {
                    address,
                    provenance: Provenance::Hle,
                };
            }
        }
        self.inner.resolve(dll, symbol)
    }
}

/// Reads a `u32` field from a live `BINK` handle at byte offset `off`.
///
/// # Safety
/// `bink` must be a valid non-null `BINK` struct returned by `BinkOpenWithOptions`.
unsafe fn read_u32(bink: *const c_void, off: usize) -> u32 {
    unsafe { bink.cast::<u8>().add(off).cast::<u32>().read_unaligned() }
}

/// Writes a `u32` field in a live `BINK` handle at byte offset `off`.
///
/// # Safety
/// `bink` must be a valid non-null mutable `BINK` struct returned by `BinkOpenWithOptions`.
unsafe fn write_u32(bink: *mut c_void, off: usize, value: u32) {
    unsafe { bink.cast::<u8>().add(off).cast::<u32>().write_unaligned(value) }
}

/// Advances a live `BINK` handle's `FrameNum` and `LastFrameNum` to `Frames`
/// so the title's movie loop detects clean EOF and calls `BinkClose`.
///
/// # Safety
/// `bink` must be a valid non-null `BINK` handle.
unsafe fn mark_clean_eof(bink: *mut c_void) -> u32 {
    unsafe {
        let frames = read_u32(bink, OFF_FRAMES);
        if frames > 0 {
            write_u32(bink, OFF_FRAME_NUM, frames);
            write_u32(bink, OFF_LAST_FRAME_NUM, frames);
        }
        frames
    }
}

unsafe extern "system" fn hook_bink_open_with_options(
    name: *const c_void,
    options: *const c_void,
    flags: u32,
) -> *mut c_void {
    let Some(real) = REAL.get() else {
        return std::ptr::null_mut();
    };
    // SAFETY: forwarding original arguments to the real `Bink2Scarlett.dll`.
    let bink = unsafe { (real.open_with_options)(name, options, flags) };
    if bink.is_null() || victory_gpu::in_world() {
        return bink;
    }
    let limit = MAX_SKIPS.load(Ordering::Relaxed);
    if REACHED_EOF.load(Ordering::Relaxed) < limit {
        // SAFETY: `bink` is a freshly opened valid `BINK` handle.
        let (width, height, frames) = unsafe {
            (
                read_u32(bink, OFF_WIDTH),
                read_u32(bink, OFF_HEIGHT),
                read_u32(bink, OFF_FRAMES),
            )
        };
        if frames > 1 {
            let video = OPENED_PRE_WORLD.fetch_add(1, Ordering::Relaxed) + 1;
            intro_handles().push(IntroHandle { address: bink as usize, video, reached_eof: false });
            tracing::debug!(video, width, height, frames, "VICTORY_SKIP_INTRO: tracking startup Bink handle");
        }
    }
    bink
}

unsafe extern "system" fn hook_bink_set_will_loop(bink: *mut c_void, onoff: i32) {
    if !bink.is_null() && onoff != 0 {
        let mut handles = intro_handles();
        if let Some(index) = handles.iter().position(|handle| handle.address == bink as usize) {
            let video = handles.swap_remove(index).video;
            tracing::info!(video, "VICTORY_SKIP_INTRO: Bink handle is looping; letting it play normally");
        }
    }
    if let Some(real) = REAL.get() {
        // SAFETY: forwarding to the real `Bink2Scarlett.dll`.
        unsafe { (real.set_will_loop)(bink, onoff) };
    }
}

unsafe extern "system" fn hook_bink_wait(bink: *mut c_void) -> i32 {
    if !bink.is_null()
        && intro_handles().iter().any(|handle| {
            handle.address == bink as usize
                && (handle.reached_eof || REACHED_EOF.load(Ordering::Relaxed) < MAX_SKIPS.load(Ordering::Relaxed))
        })
    {
        return 0;
    }
    match REAL.get() {
        // SAFETY: forwarding to the real `Bink2Scarlett.dll`.
        Some(real) => unsafe { (real.wait)(bink) },
        None => 0,
    }
}

unsafe extern "system" fn hook_bink_next_frame(bink: *mut c_void) {
    if !bink.is_null()
        && let Some(handle) = intro_handles().iter_mut().find(|handle| {
            handle.address == bink as usize
                && (handle.reached_eof || REACHED_EOF.load(Ordering::Relaxed) < MAX_SKIPS.load(Ordering::Relaxed))
        })
    {
        // SAFETY: `bink` is our tracked open `BINK` handle.
        let frames = unsafe { mark_clean_eof(bink) };
        if !handle.reached_eof {
            handle.reached_eof = true;
            let skipped = REACHED_EOF.fetch_add(1, Ordering::Relaxed) + 1;
            tracing::info!(video = handle.video, frames, skipped, "VICTORY_SKIP_INTRO: wrote EOF on BinkNextFrame");
        }
        return;
    }
    if let Some(real) = REAL.get() {
        // SAFETY: forwarding to the real `Bink2Scarlett.dll`.
        unsafe { (real.next_frame)(bink) };
    }
}

unsafe extern "system" fn hook_bink_close(bink: *mut c_void) {
    if !bink.is_null() {
        let mut handles = intro_handles();
        if let Some(index) = handles.iter().position(|handle| handle.address == bink as usize) {
            let handle = handles.swap_remove(index);
            if handle.reached_eof {
                tracing::info!(video = handle.video, "VICTORY_SKIP_INTRO: Bink handle closed after EOF");
            }
        }
    }
    if let Some(real) = REAL.get() {
        // SAFETY: forwarding to the real `Bink2Scarlett.dll`.
        unsafe { (real.close)(bink) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_limit_is_strictly_opt_in() {
        assert_eq!(parse_limit(""), 0);
        assert_eq!(parse_limit("0"), 0);
        assert_eq!(parse_limit("off"), 0);
        assert_eq!(parse_limit("false"), 0);
        assert_eq!(parse_limit("1"), 1);
        assert_eq!(parse_limit("true"), 1);
        assert_eq!(parse_limit("on"), 1);
        assert_eq!(parse_limit("2"), 2);
        assert_eq!(parse_limit("99"), 4);
    }

    #[test]
    fn clean_eof_updates_frame_num_and_last_frame_num() {
        let mut fake_bink = [1920u32, 1080, 750, 1, 0, 0];
        let ptr = fake_bink.as_mut_ptr().cast::<c_void>();
        // SAFETY: `fake_bink` has the 5 u32 header fields at offsets 0x00..=0x10.
        let frames = unsafe { mark_clean_eof(ptr) };
        assert_eq!(frames, 750);
        assert_eq!(fake_bink[3], 750, "FrameNum (+0x0C) must reach Frames");
        assert_eq!(fake_bink[4], 750, "LastFrameNum (+0x10) must reach Frames");
    }
}
