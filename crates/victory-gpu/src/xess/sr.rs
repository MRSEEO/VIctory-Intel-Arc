//! Intel XeSS-SR (XMX) upscaler backend intercepting console FidelityFX calls
//! (`amd_fidelityfx_upscaler_xbox.dll` / `amd_fidelityfx_loader_xbox.dll`).

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::core::Interface;

use crate::ffx::{CreateUpscale, DispatchUpscale, Header, rgb9e5};
use crate::object::This;

use super::abi::{
    XESS_INIT_FLAG_ENABLE_AUTOEXPOSURE, XESS_INIT_FLAG_EXPOSURE_SCALE_TEXTURE,
    XESS_INIT_FLAG_HIGH_RES_MV, XESS_INIT_FLAG_INVERTED_DEPTH, XESS_INIT_FLAG_JITTERED_MV,
    XESS_INIT_FLAG_LDR_INPUT_COLOR, XESS_INIT_FLAG_NONE, XESS_INIT_FLAG_RESPONSIVE_PIXEL_MASK,
    XESS_RESULT_SUCCESS, XESS_RESULT_WARNING_OLD_DRIVER, XeSSLib, Xess2d, XessContextHandle,
    XessD3d12ExecuteParams, XessD3d12InitParams, XessProperties, XessQualitySetting, XessVersion,
    load_xess,
};

const OK: u32 = 0;
const ERROR: u32 = 1;
const ERROR_PARAMETER: u32 = 6;

/// High tag bits distinguishing an opaque XeSS context handle from AMD FFX or `SIMPLE_CONTEXT`.
const XESS_CONTEXT_TAG: usize = 0x58E5_0000_0000_0000;

/// Console FidelityFX `FfxApiCreateContextUpscaleFlagBits`.
const FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE: u32 = 1 << 0;
const FFX_UPSCALE_ENABLE_DISPLAY_RESOLUTION_MOTION_VECTORS: u32 = 1 << 1;
const FFX_UPSCALE_ENABLE_DEPTH_INVERTED: u32 = 1 << 2;
const FFX_UPSCALE_ENABLE_MOTION_VECTORS_JITTER_CANCELLATION: u32 = 1 << 4;
const FFX_UPSCALE_ENABLE_AUTO_EXPOSURE: u32 = 1 << 5;

const HOST_UNORDERED_ACCESS: u32 = 0x8;
const HOST_NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;

const QUERY_GET_VERSIONS: u64 = 4;
const QUERY_PROVIDER_VERSION: u64 = 6;
const QUERY_JITTER_PHASE_COUNT: u64 = 0x0001_0004;
const QUERY_JITTER_OFFSET: u64 = 0x0001_0005;

static SYNTHETIC_VERSION_NAME: &[u8] = b"Intel XeSS-SR (XMX)\0";

struct XeSSInstance {
    lib: &'static XeSSLib,
    ctx: XessContextHandle,
    max_render: [u32; 2],
    max_upscale: [u32; 2],
    ffx_flags: u32,
    init_flags: u32,
    quality: XessQualitySetting,
    initialized: bool,
    last_mv_scale: Option<[f32; 2]>,
}

// SAFETY: accessed under `CONTEXTS` mutex; XeSS D3D12 context is bound to the free-threaded device.
unsafe impl Send for XeSSInstance {}

impl Drop for XeSSInstance {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            // SAFETY: live XeSS context handle.
            let _ = unsafe { (self.lib.destroy_context)(self.ctx) };
            self.ctx = std::ptr::null_mut();
        }
    }
}

static NEXT_ID: AtomicUsize = AtomicUsize::new(1);
static CONTEXTS: Mutex<Option<HashMap<usize, XeSSInstance>>> = Mutex::new(None);

fn contexts() -> std::sync::MutexGuard<'static, Option<HashMap<usize, XeSSInstance>>> {
    CONTEXTS.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn is_xess_handle(raw: *mut c_void) -> bool {
    let v = raw as usize;
    (v & 0xFFFF_0000_0000_0000) == XESS_CONTEXT_TAG
}

/// Maps console FidelityFX `CreateUpscale.flags` + optional reactive/exposure presence
/// into Intel `xess_init_flags_t`.
pub(crate) fn map_ffx_flags_to_xess(
    ffx_flags: u32,
    has_exposure_tex: bool,
    has_reactive_tex: bool,
) -> u32 {
    let mut flags = XESS_INIT_FLAG_NONE;
    if (ffx_flags & FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE) == 0 {
        flags |= XESS_INIT_FLAG_LDR_INPUT_COLOR;
    }
    if (ffx_flags & FFX_UPSCALE_ENABLE_DISPLAY_RESOLUTION_MOTION_VECTORS) != 0 {
        flags |= XESS_INIT_FLAG_HIGH_RES_MV;
    }
    if (ffx_flags & FFX_UPSCALE_ENABLE_DEPTH_INVERTED) != 0 {
        flags |= XESS_INIT_FLAG_INVERTED_DEPTH;
    }
    if (ffx_flags & FFX_UPSCALE_ENABLE_MOTION_VECTORS_JITTER_CANCELLATION) != 0 {
        flags |= XESS_INIT_FLAG_JITTERED_MV;
    }
    if (ffx_flags & FFX_UPSCALE_ENABLE_AUTO_EXPOSURE) != 0 {
        flags |= XESS_INIT_FLAG_ENABLE_AUTOEXPOSURE;
    } else if has_exposure_tex {
        flags |= XESS_INIT_FLAG_EXPOSURE_SCALE_TEXTURE;
    }
    if has_reactive_tex {
        flags |= XESS_INIT_FLAG_RESPONSIVE_PIXEL_MASK;
    }
    flags
}

/// Picks `XessQualitySetting` from explicit `VICTORY_XESS_QUALITY` or infers it
/// cleanly from the title's `(max_render, max_upscale)` ratio.
pub(crate) fn pick_quality(render: [u32; 2], upscale: [u32; 2]) -> XessQualitySetting {
    if let Some(q) = super::configured_quality() {
        return q;
    }
    let ratio = if upscale[0] > 0 {
        render[0] as f32 / upscale[0] as f32
    } else {
        0.6667
    };
    if ratio >= 0.95 {
        XessQualitySetting::Aa
    } else if ratio >= 0.74 {
        XessQualitySetting::UltraQuality
    } else if ratio >= 0.63 {
        XessQualitySetting::Quality
    } else if ratio >= 0.55 {
        XessQualitySetting::Balanced
    } else if ratio >= 0.43 {
        XessQualitySetting::Performance
    } else {
        XessQualitySetting::UltraPerformance
    }
}

/// Recommended Halton jitter phase count for temporal convergence at `(render_w -> display_w)`.
pub(crate) fn jitter_phase_count(render_w: u32, display_w: u32) -> i32 {
    if render_w == 0 || display_w == 0 {
        return 8;
    }
    let scale = display_w as f32 / render_w as f32;
    ((8.0 * scale * scale).ceil() as i32).clamp(8, 64)
}

/// Halton radical-inverse value in `[0, 1)` shifted to `[-0.5, 0.5]`.
pub(crate) fn halton_jitter(index: i32, phase_count: i32) -> (f32, f32) {
    let phase = phase_count.max(1);
    let i = ((index.rem_euclid(phase)) + 1) as u32;
    let radical = |mut n: u32, base: u32| -> f32 {
        let mut f = 1.0f32;
        let mut r = 0.0f32;
        while n > 0 {
            f /= base as f32;
            r += f * (n % base) as f32;
            n /= base;
        }
        r - 0.5
    };
    (radical(i, 2), radical(i, 3))
}

fn mv_scale_sign() -> f32 {
    static SIGN: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *SIGN.get_or_init(|| {
        std::env::var("VICTORY_XESS_MV_SCALE_SIGN")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|&s| s == 1.0 || s == -1.0)
            .unwrap_or(1.0)
    })
}

fn init_instance(inst: &mut XeSSInstance, init_flags: u32) -> bool {
    let out_res = Xess2d {
        x: inst.max_upscale[0],
        y: inst.max_upscale[1],
    };
    if let Some(get_props) = inst.lib.get_properties {
        let mut props = XessProperties::default();
        // SAFETY: live context and valid output pointers.
        if unsafe { get_props(inst.ctx, &out_res, &mut props) } == XESS_RESULT_SUCCESS {
            tracing::info!(
                output = ?inst.max_upscale,
                quality = ?inst.quality,
                temp_buf_mib = props.temp_buffer_heap_size >> 20,
                temp_tex_mib = props.temp_texture_heap_size >> 20,
                descriptors = props.required_descriptor_count,
                "xess-sr: queried internal resource footprint"
            );
        }
    }
    if let Some(build) = inst.lib.d3d12_build_pipelines {
        // SAFETY: live context before `xessD3D12Init`.
        let _ = unsafe { build(inst.ctx, std::ptr::null_mut(), false, init_flags) };
    }
    let params = XessD3d12InitParams {
        output_resolution: out_res,
        quality_setting: inst.quality as u32,
        init_flags,
        ..Default::default()
    };
    // SAFETY: live XeSS context and valid init params.
    let res = unsafe { (inst.lib.d3d12_init)(inst.ctx, &params) };
    if res != XESS_RESULT_SUCCESS {
        tracing::error!(
            result = res,
            output = ?inst.max_upscale,
            quality = ?inst.quality,
            init_flags = format_args!("{init_flags:#x}"),
            "xess-sr: xessD3D12Init failed"
        );
        return false;
    }
    inst.init_flags = init_flags;
    inst.initialized = true;
    inst.last_mv_scale = None;
    true
}

/// Handles intercepted `ffxCreateContext` for Intel XeSS-SR (XMX).
/// Returns `Some(ReturnCode)` if handled by XeSS, or `None` to fall back cleanly.
pub(crate) fn create_context(context_out: *mut *mut c_void, upscale: &CreateUpscale) -> Option<u32> {
    let lib = load_xess()?;
    let host = crate::host::host()?;
    let mut ctx: XessContextHandle = std::ptr::null_mut();
    // SAFETY: live `ID3D12Device` pointer and valid output handle.
    let res = unsafe { (lib.d3d12_create_context)(host.device.as_raw(), &mut ctx) };
    if res != XESS_RESULT_SUCCESS || ctx.is_null() {
        tracing::warn!(
            result = res,
            "xess-sr: xessD3D12CreateContext failed; falling back to default upscaler"
        );
        return None;
    }

    let optimal = lib
        .is_optimal_driver
        .map(|f| unsafe { f(ctx) })
        .unwrap_or(XESS_RESULT_SUCCESS);
    let mut xefx_ver = XessVersion::default();
    if let Some(gx) = lib.get_xefx_version {
        // SAFETY: live context.
        let _ = unsafe { gx(ctx, &mut xefx_ver) };
    }
    let xmx = host.intel_ext().is_some_and(|e| e.xmx_enabled());

    let quality = pick_quality(upscale.max_render, upscale.max_upscale);
    let init_flags = map_ffx_flags_to_xess(upscale.flags, false, false);
    let mut inst = XeSSInstance {
        lib,
        ctx,
        max_render: upscale.max_render,
        max_upscale: upscale.max_upscale,
        ffx_flags: upscale.flags,
        init_flags,
        quality,
        initialized: false,
        last_mv_scale: None,
    };

    if !init_instance(&mut inst, init_flags) {
        return None;
    }

    let handle = XESS_CONTEXT_TAG | NEXT_ID.fetch_add(1, Ordering::Relaxed);
    contexts()
        .get_or_insert_with(HashMap::new)
        .insert(handle, inst);
    // SAFETY: caller validated `context_out` non-null.
    unsafe { *context_out = handle as *mut c_void };

    tracing::info!(
        render = ?upscale.max_render,
        upscale = ?upscale.max_upscale,
        ?quality,
        ffx_flags = format_args!("{:#x}", upscale.flags),
        xess_flags = format_args!("{:#x}", init_flags),
        xmx_hw = xmx,
        optimal_driver = (optimal == XESS_RESULT_SUCCESS),
        old_driver_warn = (optimal == XESS_RESULT_WARNING_OLD_DRIVER),
        xefx = format_args!("{}.{}.{}", xefx_ver.major, xefx_ver.minor, xefx_ver.patch),
        xell_enabled = super::xell_enabled(),
        fg_enabled = super::fg_enabled(),
        "xess-sr: Intel XeSS-SR (XMX) context created in place of console FSR 4.1"
    );
    Some(OK)
}

pub(crate) fn destroy_context(context: *mut *mut c_void) -> u32 {
    if context.is_null() {
        return ERROR_PARAMETER;
    }
    // SAFETY: caller's context slot.
    let raw = unsafe { *context };
    if let Some(map) = contexts().as_mut() {
        map.remove(&(raw as usize));
    }
    // SAFETY: clear handle after removal.
    unsafe { *context = std::ptr::null_mut() };
    OK
}

pub(crate) fn configure(_context: *mut *mut c_void, _desc: *const Header) -> u32 {
    OK
}

/// Answers FidelityFX `ffxQuery` descriptors when XeSS-SR is active.
pub(crate) fn query(desc: *mut Header) -> u32 {
    if desc.is_null() {
        return ERROR_PARAMETER;
    }
    // SAFETY: caller's descriptor header.
    let kind = unsafe { (*desc).kind };
    match kind {
        QUERY_GET_VERSIONS => {
            #[repr(C)]
            struct GetVersions {
                kind: u64,
                next: *mut Header,
                create_kind: u64,
                device: *mut c_void,
                count: *mut u64,
                ids: *mut u64,
                names: *mut *const i8,
            }
            // SAFETY: descriptor layout matches `ffxQueryDescGetVersions`.
            let q = unsafe { &mut *desc.cast::<GetVersions>() };
            if !q.count.is_null() {
                unsafe { *q.count = 1 };
            }
            if !q.ids.is_null() {
                unsafe { *q.ids = 0x0002_0000_0001 };
            }
            if !q.names.is_null() {
                unsafe { *q.names = SYNTHETIC_VERSION_NAME.as_ptr().cast() };
            }
            OK
        }
        QUERY_PROVIDER_VERSION => {
            #[repr(C)]
            struct ProviderVersion {
                kind: u64,
                next: *mut Header,
                id: u64,
                name: *const i8,
            }
            // SAFETY: descriptor layout matches `ffxQueryDescGetProviderVersion`.
            let q = unsafe { &mut *desc.cast::<ProviderVersion>() };
            q.id = 0x0002_0000_0001;
            q.name = SYNTHETIC_VERSION_NAME.as_ptr().cast();
            OK
        }
        QUERY_JITTER_PHASE_COUNT => {
            #[repr(C)]
            struct JitterPhaseCount {
                kind: u64,
                next: *mut Header,
                render_width: u32,
                display_width: u32,
                out: *mut i32,
            }
            // SAFETY: descriptor layout matches `ffxQueryDescUpscaleGetJitterPhaseCount`.
            let q = unsafe { &*desc.cast::<JitterPhaseCount>() };
            if !q.out.is_null() {
                let count = jitter_phase_count(q.render_width, q.display_width);
                unsafe { *q.out = count };
            }
            OK
        }
        QUERY_JITTER_OFFSET => {
            #[repr(C)]
            struct JitterOffset {
                kind: u64,
                next: *mut Header,
                index: i32,
                phase_count: i32,
                out_x: *mut f32,
                out_y: *mut f32,
            }
            // SAFETY: descriptor layout matches `ffxQueryDescUpscaleGetJitterOffset`.
            let q = unsafe { &*desc.cast::<JitterOffset>() };
            let (jx, jy) = halton_jitter(q.index, q.phase_count);
            if !q.out_x.is_null() {
                unsafe { *q.out_x = jx };
            }
            if !q.out_y.is_null() {
                unsafe { *q.out_y = jy };
            }
            OK
        }
        _ => OK,
    }
}

/// Executes Intel XeSS-SR (XMX) on the open host command list, transparently supporting
/// RGB9E5 output conversion and tagging inputs for optional 1:1 XeSS-FG.
pub(crate) fn dispatch(
    handle_raw: *mut c_void,
    list: &crate::host::HostList,
    title_list: This,
    d: &DispatchUpscale,
    output_title: This,
    destination: &ID3D12Resource,
    packed_output: Option<&'static rgb9e5::Output>,
) -> u32 {
    let mut map_guard = contexts();
    let Some(inst) = map_guard
        .as_mut()
        .and_then(|m| m.get_mut(&(handle_raw as usize)))
    else {
        return ERROR_PARAMETER;
    };

    let resolve_in = |slot: usize| -> Option<&'static ID3D12Resource> {
        let raw = d.resources[slot].resource;
        if raw.is_null() {
            return None;
        }
        let title = raw as This;
        let tex = crate::resource::host_resource(title)?;
        crate::list::ensure_state(list, title, HOST_NON_PIXEL_SHADER_RESOURCE);
        Some(tex)
    };

    let Some(color_tex) = resolve_in(0) else {
        return ERROR_PARAMETER;
    };
    let depth_tex = resolve_in(1);
    let Some(mv_tex) = resolve_in(2) else {
        return ERROR_PARAMETER;
    };
    let exposure_tex = resolve_in(3);
    let reactive_tex = resolve_in(4);

    let out_tex = match packed_output {
        Some(p) => p.float(list),
        None => {
            crate::list::ensure_state(list, output_title, HOST_UNORDERED_ACCESS);
            destination
        }
    };

    // Re-init lazily if the title starts supplying exposure/reactive masks or changes output resolution.
    let desired_flags = map_ffx_flags_to_xess(
        inst.ffx_flags,
        exposure_tex.is_some(),
        reactive_tex.is_some(),
    );
    if !inst.initialized
        || desired_flags != inst.init_flags
        || d.upscale_size != inst.max_upscale
    {
        inst.max_upscale = d.upscale_size;
        inst.max_render = d.render_size;
        if !init_instance(inst, desired_flags) {
            return ERROR;
        }
    }

    // Propagate FidelityFX `motion_vector_scale` to XeSS velocity scale.
    let sign = mv_scale_sign();
    let mv_scale = [
        d.motion_vector_scale[0] * sign,
        d.motion_vector_scale[1] * sign,
    ];
    if inst.last_mv_scale != Some(mv_scale) {
        if let Some(set_vel) = inst.lib.set_velocity_scale {
            // SAFETY: live XeSS context.
            let _ = unsafe { set_vel(inst.ctx, mv_scale[0], mv_scale[1]) };
        }
        inst.last_mv_scale = Some(mv_scale);
    }

    if let Some(ext) = crate::host::host().and_then(|h| h.intel_ext())
        && ext.breadcrumbs_enabled()
    {
        ext.set_event_marker(&list.list, crate::igdext::INTC_EVENT_MARKER_BEGIN, "xess-sr-dispatch");
    }

    let exec_params = XessD3d12ExecuteParams {
        color_texture: color_tex.as_raw(),
        velocity_texture: mv_tex.as_raw(),
        depth_texture: depth_tex.map_or(std::ptr::null_mut(), |t| t.as_raw()),
        exposure_scale_texture: if (inst.init_flags & XESS_INIT_FLAG_EXPOSURE_SCALE_TEXTURE) != 0 {
            exposure_tex.map_or(std::ptr::null_mut(), |t| t.as_raw())
        } else {
            std::ptr::null_mut()
        },
        responsive_pixel_mask_texture: if (inst.init_flags & XESS_INIT_FLAG_RESPONSIVE_PIXEL_MASK)
            != 0
        {
            reactive_tex.map_or(std::ptr::null_mut(), |t| t.as_raw())
        } else {
            std::ptr::null_mut()
        },
        output_texture: out_tex.as_raw(),
        jitter_offset_x: d.jitter[0],
        jitter_offset_y: d.jitter[1],
        exposure_scale: if d.pre_exposure > 0.0 {
            d.pre_exposure
        } else {
            1.0
        },
        reset_history: u32::from(d.reset),
        input_width: d.render_size[0],
        input_height: d.render_size[1],
        ..Default::default()
    };

    // SAFETY: live XeSS context, open host command list, live textures in SRV/UAV states.
    let res = unsafe { (inst.lib.d3d12_execute)(inst.ctx, list.list.as_raw(), &exec_params) };

    if let Some(ext) = crate::host::host().and_then(|h| h.intel_ext())
        && ext.breadcrumbs_enabled()
    {
        ext.set_event_marker(&list.list, crate::igdext::INTC_EVENT_MARKER_END, "xess-sr-dispatch");
    }

    if res == XESS_RESULT_SUCCESS {
        // Feed hudless color + depth + motion vectors to optional 1:1 XeSS-FG before RGB9E5 packing.
        super::fg::tag_upscale_frame(
            &list.list,
            depth_tex.map(|t| (t, HOST_NON_PIXEL_SHADER_RESOURCE as i32)),
            Some((mv_tex, HOST_NON_PIXEL_SHADER_RESOURCE as i32)),
            (out_tex, HOST_UNORDERED_ACCESS as i32),
            d.render_size,
            d.upscale_size,
            d.jitter,
            mv_scale,
            d.camera,
            d.reset,
            d.frame_time_delta,
        );
        if let Some(packed) = packed_output {
            packed.copy_to(list, output_title, destination);
        }
        crate::texture::host_written(output_title);
        #[cfg(feature = "diagnostics")]
        {
            crate::capture::note_target(d.resources[0].resource as This);
            crate::capture::note_target(output_title);
        }
    } else {
        tracing::warn!(
            result = res,
            render = ?d.render_size,
            upscale = ?d.upscale_size,
            "xess-sr: xessD3D12Execute failed"
        );
    }

    // XeSS binds its own descriptor heaps, root signature, and compute pipelines.
    crate::list::forget_host_bindings(title_list);

    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| {
        tracing::info!(
            render = ?d.render_size,
            upscale = ?d.upscale_size,
            result = res,
            packed_rgb9e5 = packed_output.is_some(),
            mv_scale = ?mv_scale,
            "xess-sr: first Intel XeSS-SR (XMX) upscale recorded on host GPU"
        );
    });

    if res == XESS_RESULT_SUCCESS { OK } else { ERROR }
}
