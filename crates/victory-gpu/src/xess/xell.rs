//! Intel Xe Low Latency (XeLL) integration (`libxell.dll`):
//! - Calls `xellSleep(ctx, frame_id)` at frame origin (`frame.rs::wait`) to keep CPU
//!   frame submission tightly paced just ahead of GPU execution.
//! - Emits all 6 mandatory XeLL markers (`SIMULATION_START`, `SIMULATION_END`,
//!   `RENDERSUBMIT_START`, `RENDERSUBMIT_END`, `PRESENT_START`, `PRESENT_END`) plus
//!   `INPUT_SAMPLE` across `frame.rs` -> `host.rs::submit` -> `host.rs::present`.
//! - Works independently with XeSS-SR even when `VICTORY_XESS_FG=0`, and is
//!   automatically activated whenever `VICTORY_XESS_FG=1`.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::core::Interface;

use super::abi::{
    XELL_RESULT_SUCCESS, XeLLLib, XellContextHandle, XellFrameReport, XellLatencyMarkerType, XellResult,
    XellSleepParams, load_xell,
};

struct XeLLRuntime {
    lib: &'static XeLLLib,
    ctx: XellContextHandle,
    sleep_mode_result: XellResult,
    sim_frame: u32,
    render_frame: u32,
    sim_open: bool,
    submit_open: bool,
}

// SAFETY: guarded exclusively by `Mutex<XeLLRuntime>`.
unsafe impl Send for XeLLRuntime {}

impl Drop for XeLLRuntime {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            // SAFETY: valid XeLL context handle (XeSS-FG is always destroyed before XeLL).
            let _ = unsafe { (self.lib.destroy_context)(self.ctx) };
            self.ctx = std::ptr::null_mut();
        }
    }
}

static RUNTIME: OnceLock<Option<Mutex<XeLLRuntime>>> = OnceLock::new();
static CURRENT_FRAME_ID: AtomicU32 = AtomicU32::new(1);

fn configured_min_interval_us() -> u32 {
    static US: OnceLock<u32> = OnceLock::new();
    *US.get_or_init(|| {
        std::env::var("VICTORY_XESS_FPS_CAP")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|fps| (10.0..=1000.0).contains(fps))
            .map_or(0, |fps| (1_000_000.0 / fps).round() as u32)
    })
}

fn runtime() -> Option<&'static Mutex<XeLLRuntime>> {
    if !super::xell_enabled() {
        return None;
    }
    RUNTIME
        .get_or_init(|| {
            let lib = load_xell()?;
            let host = crate::host::host()?;
            let mut ctx: XellContextHandle = std::ptr::null_mut();
            // SAFETY: live `ID3D12Device` pointer and valid output handle.
            let res = unsafe { (lib.d3d12_create_context)(host.device.as_raw(), &mut ctx) };
            if res != XELL_RESULT_SUCCESS || ctx.is_null() {
                tracing::warn!(result = res, "xell: xellD3D12CreateContext failed");
                return None;
            }
            let min_interval_us = configured_min_interval_us();
            let params = XellSleepParams::new(min_interval_us, true);
            // SAFETY: live XeLL context and valid sleep params.
            let sleep_mode_result = unsafe { (lib.set_sleep_mode)(ctx, &params) };
            if sleep_mode_result == XELL_RESULT_SUCCESS {
                tracing::info!(min_interval_us, fg_enabled = super::fg_enabled(), "xell: sleep mode enabled");
            } else {
                tracing::warn!(result = sleep_mode_result, "xell: xellSetSleepMode refused; latency markers remain active");
            }
            Some(Mutex::new(XeLLRuntime {
                lib,
                ctx,
                sleep_mode_result,
                sim_frame: 0,
                render_frame: 0,
                sim_open: false,
                submit_open: false,
            }))
        })
        .as_ref()
}

/// Returns the raw `xell_context_handle_t` for `xefgSwapChainSetLatencyReduction`.
pub(crate) fn raw_context() -> Option<*mut c_void> {
    let rt = runtime()?.lock().unwrap_or_else(|e| e.into_inner());
    (!rt.ctx.is_null()).then_some(rt.ctx)
}

/// Current monotonic XeLL / XeSS-FG `presentId`.
pub(crate) fn current_frame_id() -> u32 {
    CURRENT_FRAME_ID.load(Ordering::Relaxed).max(1)
}

fn sleep_in_menu_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_XELL_MENU").is_some_and(|v| v == "1"))
}

/// Called at frame origin (`frame.rs::wait(ORIGIN)`): paces CPU start with `xellSleep`
/// when 3D rendering (or XeSS-FG) is active and emits `XELL_SIMULATION_START` + `XELL_INPUT_SAMPLE`.
///
/// During 30 FPS intro/video/menu playback (`draws < 100` without XeSS-FG), `frame.rs`
/// already paces the title tightly on its 33.33 ms console clock; skipping `xellSleep`
/// there prevents double-sleep pacing beats and duplicated frames.
pub(crate) fn on_frame_start(frame_token: u64) {
    let frame_id = (frame_token as u32).max(1);
    CURRENT_FRAME_ID.store(frame_id, Ordering::Relaxed);
    let Some(lock) = runtime() else {
        return;
    };
    let mut rt = lock.lock().unwrap_or_else(|e| e.into_inner());
    let should_sleep = rt.sleep_mode_result == XELL_RESULT_SUCCESS
        && (super::fg_enabled() || sleep_in_menu_enabled() || crate::host::last_frame_draws() >= 100);
    if rt.sim_open && rt.sim_frame != 0 {
        // SAFETY: live XeLL context.
        unsafe {
            let _ = (rt.lib.add_marker_data)(
                rt.ctx,
                rt.sim_frame,
                XellLatencyMarkerType::SimulationEnd as u32,
            );
        }
        rt.sim_open = false;
    }
    let ctx = rt.ctx;
    let lib = rt.lib;
    rt.sim_frame = frame_id;
    // Release lock during `xellSleep` so concurrent submit/present threads never deadlock.
    drop(rt);
    // SAFETY: live XeLL context.
    unsafe {
        if should_sleep {
            let _ = (lib.sleep)(ctx, frame_id);
        }
        let _ = (lib.add_marker_data)(
            ctx,
            frame_id,
            XellLatencyMarkerType::SimulationStart as u32,
        );
        let _ = (lib.add_marker_data)(ctx, frame_id, XellLatencyMarkerType::InputSample as u32);
    }
    let mut rt = lock.lock().unwrap_or_else(|e| e.into_inner());
    if rt.sim_frame == frame_id {
        rt.sim_open = true;
    }
}

/// Called on GPU command list submission (`host.rs::submit`): closes `SIMULATION_END`
/// and opens `RENDERSUBMIT_START` once per render frame without being clobbered by the
/// simulation thread advancing `sim_frame` ahead of `Present`.
pub(crate) fn on_render_submit_begin() {
    let Some(lock) = runtime() else {
        return;
    };
    let mut rt = lock.lock().unwrap_or_else(|e| e.into_inner());
    if rt.submit_open {
        return;
    }
    let fid = if rt.sim_frame != 0 {
        rt.sim_frame
    } else {
        current_frame_id()
    };
    rt.render_frame = fid;
    if rt.sim_open && rt.sim_frame == fid {
        // SAFETY: live XeLL context.
        unsafe {
            let _ = (rt.lib.add_marker_data)(
                rt.ctx,
                fid,
                XellLatencyMarkerType::SimulationEnd as u32,
            );
        }
        rt.sim_open = false;
    }
    // SAFETY: live XeLL context.
    unsafe {
        let _ = (rt.lib.add_marker_data)(
            rt.ctx,
            fid,
            XellLatencyMarkerType::RenderSubmitStart as u32,
        );
    }
    rt.submit_open = true;
}

/// Called immediately before `IDXGISwapChain::Present` (`host.rs::present`).
pub(crate) fn on_present_begin() {
    let Some(lock) = runtime() else {
        return;
    };
    let mut rt = lock.lock().unwrap_or_else(|e| e.into_inner());
    let fid = if rt.render_frame != 0 {
        rt.render_frame
    } else if rt.sim_frame != 0 {
        rt.sim_frame
    } else {
        current_frame_id()
    };
    rt.render_frame = fid;
    // SAFETY: live XeLL context.
    unsafe {
        if rt.sim_open && rt.sim_frame == fid {
            let _ = (rt.lib.add_marker_data)(
                rt.ctx,
                fid,
                XellLatencyMarkerType::SimulationEnd as u32,
            );
            rt.sim_open = false;
        }
        if rt.submit_open {
            let _ = (rt.lib.add_marker_data)(
                rt.ctx,
                fid,
                XellLatencyMarkerType::RenderSubmitEnd as u32,
            );
            rt.submit_open = false;
        }
        let _ = (rt.lib.add_marker_data)(
            rt.ctx,
            fid,
            XellLatencyMarkerType::PresentStart as u32,
        );
    }
}

/// Called immediately after `IDXGISwapChain::Present` (`host.rs::present`).
pub(crate) fn on_present_end() {
    let Some(lock) = runtime() else {
        return;
    };
    let mut rt = lock.lock().unwrap_or_else(|e| e.into_inner());
    let fid = if rt.render_frame != 0 {
        rt.render_frame
    } else {
        current_frame_id()
    };
    // SAFETY: live XeLL context.
    unsafe {
        let _ = (rt.lib.add_marker_data)(
            rt.ctx,
            fid,
            XellLatencyMarkerType::PresentEnd as u32,
        );
    }
    rt.render_frame = 0;
}

/// Logs recent XeLL frame latency breakdown every 5 seconds in `Meter::frame`.
pub(crate) fn log_telemetry() {
    let Some(lock) = runtime() else {
        return;
    };
    let rt = lock.lock().unwrap_or_else(|e| e.into_inner());
    let Some(get_reports) = rt.lib.get_frames_reports else {
        return;
    };
    // `xellGetFramesReports` fills an array of 64 `xell_frame_report_t` records.
    let mut reports = [XellFrameReport::default(); 64];
    // SAFETY: live context and 64-element output buffer per `xell.h`.
    let res = unsafe { get_reports(rt.ctx, reports.as_mut_ptr()) };
    if res != XELL_RESULT_SUCCESS {
        return;
    }
    let (mut sim_ns, mut sub_ns, mut pres_ns, mut total_ns, mut count) = (0u64, 0u64, 0u64, 0u64, 0u64);
    for r in &reports {
        if r.frame_id == 0 || r.sim_start_ts == 0 || r.present_end_ts <= r.sim_start_ts {
            continue;
        }
        sim_ns = sim_ns.saturating_add(r.sim_end_ts.saturating_sub(r.sim_start_ts));
        sub_ns = sub_ns.saturating_add(r.render_submit_end_ts.saturating_sub(r.render_submit_start_ts));
        pres_ns = pres_ns.saturating_add(r.present_end_ts.saturating_sub(r.present_start_ts));
        total_ns = total_ns.saturating_add(r.present_end_ts.saturating_sub(r.sim_start_ts));
        count += 1;
    }
    if count > 0 {
        let n = count as f64;
        tracing::info!(
            "xell latency ({count} frames): sim {:.2} ms, render_submit {:.2} ms, present {:.2} ms, total {:.2} ms",
            sim_ns as f64 / 1e6 / n,
            sub_ns as f64 / 1e6 / n,
            pres_ns as f64 / 1e6 / n,
            total_ns as f64 / 1e6 / n,
        );
    }
}
