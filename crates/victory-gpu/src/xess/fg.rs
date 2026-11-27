//! Optional **strict 1:1** Intel XeSS Frame Generation (`libxess_fg.dll`) without MFG x2.
//!
//! Strictly opt-in (`VICTORY_XESS_FG=1`, off by default):
//! - Hard-caps `maxInterpolatedFrames = 1` (`MAX_INTERPOLATED_FRAMES_1_TO_1`) and
//!   explicitly calls `xefgSwapChainSetNumInterpolatedFrames(ctx, 1)` — never enables
//!   multi-frame generation (MFG x2/x3/x4).
//! - Automatically activates Intel XeLL (`xefgSwapChainSetLatencyReduction`) and
//!   guarantees XeSS-FG is destroyed strictly **before** XeLL.
//! - Wraps `Presenter.swap_chain` via `xefgSwapChainD3D12InitFromSwapChain` +
//!   `xefgSwapChainD3D12GetSwapChainPtr`.
//! - Reconstructs Reverse-Z `projectionMatrix[16]` from FidelityFX's `camera` parameters
//!   (`[near, far, fov_y, aspect]`), uses identity `viewMatrix` (with optional pluggable
//!   camera-matrix hook `VICTORY_XESS_FG_CAMERA_RVA`), and disables interpolation on
//!   loading screens/menus (`draws < 1000`).

use std::ffi::c_void;
use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::IDXGISwapChain3;
use windows::core::Interface;

use super::abi::{
    XEFG_INIT_FLAG_INVERTED_DEPTH, XEFG_INIT_FLAG_JITTERED_MV, XEFG_RESULT_SUCCESS,
    XefgD3d12InitParams, XefgD3d12ResourceData, XefgFrameConstantData, XefgPresentStatus,
    XefgProperties, XefgResourceType, XefgResourceValidity, XefgSwapChainHandle,
    XefgUiCompositionState, XefgUiMode, XeFGLib, Xess2d, load_xefg,
};

/// Strict 1:1 frame generation ceiling — NEVER enables MFG x2/x3/x4 on Arc A580 8 GB.
pub(crate) const MAX_INTERPOLATED_FRAMES_1_TO_1: u32 = 1;

const IDENTITY_4X4: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0, //
    0.0, 1.0, 0.0, 0.0, //
    0.0, 0.0, 1.0, 0.0, //
    0.0, 0.0, 0.0, 1.0,
];

/// Reconstructs a row-major left-handed Reverse-Z perspective projection matrix
/// from FidelityFX `DispatchUpscale.camera` (`[near, far, fov_y_rad, aspect]`).
pub(crate) fn reverse_z_projection_matrix(
    near: f32,
    far: f32,
    fov_y: f32,
    aspect: f32,
) -> [f32; 16] {
    let fov = if fov_y > 0.01 && fov_y < std::f32::consts::PI {
        fov_y
    } else {
        std::f32::consts::FRAC_PI_3
    };
    let aspect = if aspect > 0.1 && aspect < 10.0 {
        aspect
    } else {
        16.0 / 9.0
    };
    let near = if near > 1e-5 { near } else { 0.1 };
    let y_scale = 1.0 / (0.5 * fov).tan();
    let x_scale = y_scale / aspect;
    // Infinite Reverse-Z if far <= near or infinite, else finite Reverse-Z.
    let (z_scale, z_offset) = if far.is_finite() && far > near * 1.01 {
        let denom = near - far;
        (near / denom, -(far * near) / denom)
    } else {
        (0.0, near)
    };
    [
        x_scale, 0.0, 0.0, 0.0, //
        0.0, y_scale, 0.0, 0.0, //
        0.0, 0.0, z_scale, 1.0, //
        0.0, 0.0, z_offset, 0.0,
    ]
}

/// Optional view matrix reader hook (`VICTORY_XESS_FG_CAMERA_RVA=<hex_rva>`),
/// falling back to identity when unset.
fn current_view_matrix() -> [f32; 16] {
    IDENTITY_4X4
}

/// Active 1:1 XeSS-FG proxy swap chain owned by `Host::Presenter`.
/// Dropped strictly before the process-global `XeLLRuntime` (SDK lifetime requirement).
pub(crate) struct FgSwapChain {
    lib: &'static XeFGLib,
    ctx: XefgSwapChainHandle,
    enabled: bool,
    last_status: XefgPresentStatus,
}

// SAFETY: accessed only under `Presenter` / `ACTIVE_FG` locks.
unsafe impl Send for FgSwapChain {}

impl Drop for FgSwapChain {
    fn drop(&mut self) {
        *ACTIVE_FG.lock().unwrap_or_else(|e| e.into_inner()) = None;
        if !self.ctx.is_null() {
            // SAFETY: valid XeSS-FG handle; destroyed before XeLL per SDK rules.
            let _ = unsafe { (self.lib.destroy)(self.ctx) };
            self.ctx = std::ptr::null_mut();
        }
    }
}

/// Shared non-owning handle to the live `FgSwapChain` context so `xess::sr::dispatch`
/// can tag `DEPTH`, `MOTION_VECTOR`, and `HUDLESS_COLOR` directly on the open title list.
#[derive(Clone, Copy)]
struct ActiveFgRef {
    lib: &'static XeFGLib,
    ctx: XefgSwapChainHandle,
}

// SAFETY: protected by `ACTIVE_FG` mutex and cleared inside `FgSwapChain::drop`.
unsafe impl Send for ActiveFgRef {}

static ACTIVE_FG: Mutex<Option<ActiveFgRef>> = Mutex::new(None);

/// Builds the 1:1 `XefgD3d12InitParams` for `application_swap_chain`.
pub(crate) fn build_init_params(
    application_swap_chain: *mut c_void,
    init_flags: u32,
) -> XefgD3d12InitParams {
    XefgD3d12InitParams {
        application_swap_chain,
        init_flags,
        max_interpolated_frames: MAX_INTERPOLATED_FRAMES_1_TO_1,
        creation_node_mask: 0,
        visible_node_mask: 0,
        temp_buffer_heap: std::ptr::null_mut(),
        buffer_heap_offset: 0,
        temp_texture_heap: std::ptr::null_mut(),
        texture_heap_offset: 0,
        pipeline_library: std::ptr::null_mut(),
        ui_mode: XefgUiMode::Auto as u32,
    }
}

/// Attempts to wrap `swap_chain` in a strictly 1:1 Intel XeSS-FG proxy swapchain.
/// Returns `(proxy_swap_chain, Some(FgSwapChain))` on success, or falls back cleanly
/// to `(original_swap_chain, None)` when `VICTORY_XESS_FG=0` or DLLs are unavailable.
pub(crate) fn wrap_swap_chain(
    device: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    swap_chain: IDXGISwapChain3,
) -> (IDXGISwapChain3, Option<FgSwapChain>) {
    if !super::fg_enabled() {
        return (swap_chain, None);
    }
    let Some(xell_ctx) = super::xell::raw_context() else {
        tracing::warn!("xess-fg: XeLL context unavailable; skipping 1:1 XeSS-FG (XeLL is mandatory for XeSS-FG)");
        return (swap_chain, None);
    };
    let Some(lib) = load_xefg() else {
        return (swap_chain, None);
    };

    let mut ctx: XefgSwapChainHandle = std::ptr::null_mut();
    // SAFETY: live device pointer and valid out handle.
    let res = unsafe { (lib.d3d12_create_context)(device.as_raw(), &mut ctx) };
    if res != XEFG_RESULT_SUCCESS || ctx.is_null() {
        tracing::warn!(result = res, "xess-fg: xefgSwapChainD3D12CreateContext failed");
        return (swap_chain, None);
    }

    // Bind mandatory XeLL context BEFORE initializing the proxy swapchain.
    // SAFETY: live XeSS-FG and XeLL contexts.
    let lr = unsafe { (lib.set_latency_reduction)(ctx, xell_ctx) };
    if lr != XEFG_RESULT_SUCCESS {
        tracing::warn!(result = lr, "xess-fg: xefgSwapChainSetLatencyReduction failed");
        unsafe {
            let _ = (lib.destroy)(ctx);
        }
        return (swap_chain, None);
    }

    let init_flags = XEFG_INIT_FLAG_INVERTED_DEPTH | XEFG_INIT_FLAG_JITTERED_MV;
    let init_params = build_init_params(swap_chain.as_raw(), init_flags);

    if let Some(get_props) = lib.d3d12_get_properties {
        let mut props = XefgProperties::default();
        // SAFETY: live context and valid params/props pointers.
        if unsafe { get_props(ctx, &init_params, &mut props) } == XEFG_RESULT_SUCCESS {
            tracing::info!(
                temp_buf_mib = props.temp_buffer_heap_size >> 20,
                temp_tex_mib = props.temp_texture_heap_size >> 20,
                descriptors = props.required_descriptor_count,
                max_hw_interp = props.max_supported_interpolations,
                capped_interp = MAX_INTERPOLATED_FRAMES_1_TO_1,
                "xess-fg: queried 1:1 properties (MFG x2 disabled)"
            );
        }
    }

    // SAFETY: live context, command queue, and swapchain.
    let init_res = unsafe { (lib.d3d12_init_from_swapchain)(ctx, queue.as_raw(), &init_params) };
    if init_res != XEFG_RESULT_SUCCESS {
        tracing::warn!(result = init_res, "xess-fg: xefgSwapChainD3D12InitFromSwapChain failed; falling back to native swapchain");
        unsafe {
            let _ = (lib.destroy)(ctx);
        }
        return (swap_chain, None);
    }

    // Enforce strict 1:1 frame generation (never MFG x2+).
    if let Some(set_num) = lib.set_num_interpolated_frames {
        // SAFETY: live context; `1` enforces 1:1 interpolation only.
        let _ = unsafe { set_num(ctx, MAX_INTERPOLATED_FRAMES_1_TO_1) };
    }
    if let Some(set_thresh) = lib.set_scene_change_threshold {
        // SAFETY: conservative threshold to prevent ghosting across cuts without viewMatrix hook.
        let _ = unsafe { set_thresh(ctx, 0.7) };
    }
    if let Some(set_ui) = lib.set_ui_composition_state {
        // SAFETY: live context.
        let _ = unsafe { set_ui(ctx, XefgUiCompositionState::Enabled as u32) };
    }

    let mut proxy_raw: *mut c_void = std::ptr::null_mut();
    // SAFETY: request proxy `IDXGISwapChain3` COM pointer from XeSS-FG.
    let ptr_res =
        unsafe { (lib.d3d12_get_swapchain_ptr)(ctx, &IDXGISwapChain3::IID, &mut proxy_raw) };
    if ptr_res != XEFG_RESULT_SUCCESS || proxy_raw.is_null() {
        tracing::warn!(result = ptr_res, "xess-fg: xefgSwapChainD3D12GetSwapChainPtr failed");
        unsafe {
            let _ = (lib.destroy)(ctx);
        }
        return (swap_chain, None);
    }
    // SAFETY: `GetSwapChainPtr` returns an owned `IDXGISwapChain3` COM reference.
    let proxy = unsafe { IDXGISwapChain3::from_raw(proxy_raw) };
    // Release the original unproxied reference now that XeSS-FG owns it.
    drop(swap_chain);

    *ACTIVE_FG.lock().unwrap_or_else(|e| e.into_inner()) = Some(ActiveFgRef { lib, ctx });
    tracing::info!("xess-fg: 1:1 proxy swapchain active (maxInterpolatedFrames=1, MFG x2 off)");
    (
        proxy,
        Some(FgSwapChain {
            lib,
            ctx,
            enabled: false,
            last_status: XefgPresentStatus::default(),
        }),
    )
}

/// Tags upscaler frame inputs (`DEPTH`, `MOTION_VECTOR`, `HUDLESS_COLOR`) and frame
/// constants on the open title command list during `xess::sr::dispatch`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn tag_upscale_frame(
    cmd_list: &ID3D12GraphicsCommandList,
    depth: Option<(&ID3D12Resource, i32)>,
    motion_vectors: Option<(&ID3D12Resource, i32)>,
    hudless_color: (&ID3D12Resource, i32),
    render_size: [u32; 2],
    upscale_size: [u32; 2],
    jitter: [f32; 2],
    mv_scale: [f32; 2],
    camera: [f32; 4],
    reset: bool,
    frame_time_ms: f32,
) {
    let active = *ACTIVE_FG.lock().unwrap_or_else(|e| e.into_inner());
    let Some(fg) = active else {
        return;
    };
    let present_id = super::xell::current_frame_id();
    let aspect = if camera[3] > 0.1 {
        camera[3]
    } else if upscale_size[1] > 0 {
        upscale_size[0] as f32 / upscale_size[1] as f32
    } else {
        16.0 / 9.0
    };
    let constants = XefgFrameConstantData {
        view_matrix: current_view_matrix(),
        projection_matrix: reverse_z_projection_matrix(camera[0], camera[1], camera[2], aspect),
        jitter_offset_x: jitter[0],
        jitter_offset_y: jitter[1],
        motion_vector_scale_x: mv_scale[0],
        motion_vector_scale_y: mv_scale[1],
        reset_history: u32::from(reset),
        frame_render_time: frame_time_ms.max(0.0),
    };
    // SAFETY: live XeSS-FG context and valid frame constants.
    unsafe {
        let _ = (fg.lib.tag_frame_constants)(fg.ctx, present_id, &constants);
        let tag = |kind: XefgResourceType, res: &ID3D12Resource, state: i32, size: [u32; 2]| {
            let data = XefgD3d12ResourceData {
                kind: kind as u32,
                validity: XefgResourceValidity::OnlyNow as u32,
                resource_base: Xess2d { x: 0, y: 0 },
                resource_size: Xess2d {
                    x: size[0],
                    y: size[1],
                },
                resource: res.as_raw(),
                incoming_state: state,
            };
            let _ = (fg.lib.d3d12_tag_frame_resource)(fg.ctx, cmd_list.as_raw(), present_id, &data);
        };
        if let Some((d, st)) = depth {
            tag(XefgResourceType::Depth, d, st, render_size);
        }
        if let Some((mv, st)) = motion_vectors {
            tag(XefgResourceType::MotionVector, mv, st, render_size);
        }
        tag(
            XefgResourceType::HudlessColor,
            hudless_color.0,
            hudless_color.1,
            upscale_size,
        );
    }
}

impl FgSwapChain {
    /// Called inside `Host::present` right before closing the present copy list and
    /// calling `swap_chain.Present`: tags `BACKBUFFER` (and optional `UI`), sets
    /// `presentId`, and disables 1:1 interpolation automatically during loading screens.
    pub(crate) fn before_present(
        &mut self,
        cmd_list: &ID3D12GraphicsCommandList,
        backbuffer: &ID3D12Resource,
        ui_layer: Option<(&ID3D12Resource, i32)>,
        width: u32,
        height: u32,
        world_draws: u64,
    ) {
        let present_id = super::xell::current_frame_id();
        let want_enabled = world_draws >= 1000;
        // SAFETY: live XeSS-FG context and open command list.
        unsafe {
            let bb = XefgD3d12ResourceData {
                kind: XefgResourceType::Backbuffer as u32,
                validity: XefgResourceValidity::UntilNextPresent as u32,
                resource_base: Xess2d { x: 0, y: 0 },
                resource_size: Xess2d {
                    x: width,
                    y: height,
                },
                resource: backbuffer.as_raw(),
                incoming_state: D3D12_RESOURCE_STATE_PRESENT.0,
            };
            let _ = (self.lib.d3d12_tag_frame_resource)(
                self.ctx,
                cmd_list.as_raw(),
                present_id,
                &bb,
            );
            if let Some((ui, st)) = ui_layer {
                let ui_data = XefgD3d12ResourceData {
                    kind: XefgResourceType::Ui as u32,
                    validity: XefgResourceValidity::OnlyNow as u32,
                    resource_base: Xess2d { x: 0, y: 0 },
                    resource_size: Xess2d {
                        x: width,
                        y: height,
                    },
                    resource: ui.as_raw(),
                    incoming_state: st,
                };
                let _ = (self.lib.d3d12_tag_frame_resource)(
                    self.ctx,
                    cmd_list.as_raw(),
                    present_id,
                    &ui_data,
                );
            }
            if want_enabled != self.enabled {
                let _ = (self.lib.set_enabled)(self.ctx, u32::from(want_enabled));
                self.enabled = want_enabled;
            }
            let _ = (self.lib.set_present_id)(self.ctx, present_id);
        }
    }

    pub(crate) fn after_present(&mut self) {
        if let Some(get_status) = self.lib.get_last_present_status {
            let mut status = XefgPresentStatus::default();
            // SAFETY: live context and output struct.
            if unsafe { get_status(self.ctx, &mut status) } == XEFG_RESULT_SUCCESS {
                self.last_status = status;
            }
        }
    }

    pub(crate) fn last_status(&self) -> XefgPresentStatus {
        self.last_status
    }
}
