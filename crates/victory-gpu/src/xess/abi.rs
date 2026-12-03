//! Exact `#[repr(C)]` ABI bindings and dynamic DLL loaders for Intel XeSS 2 SDK:
//! - `libxess.dll` (XeSS-SR XMX / DP4a upscaler)
//! - `libxell.dll` (Intel Xe Low Latency)
//! - `libxess_fg.dll` (Intel XeSS Frame Generation proxy swapchain)
//!
//! Never bundles or redistributes vendor DLLs. Uses `LoadLibraryExW` with
//! `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS` (plus
//! `AddDllDirectory`) on normalized absolute paths so transitive dependencies
//! between `libxess_fg.dll`, `libxell.dll`, and `libxess.dll` always resolve
//! cleanly inside `VICTORY_XESS_DIR` / `<exe_dir>\xess\` on Windows 10.

#![allow(dead_code)]

use std::ffi::{CStr, c_void};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use windows::core::GUID;
use windows_sys::Win32::Foundation::{GetLastError, HMODULE};
use windows_sys::Win32::System::LibraryLoader::{
    AddDllDirectory, GetProcAddress, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
    LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW, LoadLibraryW,
};

// ---------------------------------------------------------------------------
// Intel XeSS-SR (`xess.h`, `xess_d3d12.h`) — `#pragma pack(push, 8)`
// ---------------------------------------------------------------------------

pub(crate) type XessContextHandle = *mut c_void;
pub(crate) type XessResult = i32;

pub(crate) const XESS_RESULT_SUCCESS: XessResult = 0;
pub(crate) const XESS_RESULT_WARNING_OLD_DRIVER: XessResult = 2;

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct XessVersion {
    pub(crate) major: u16,
    pub(crate) minor: u16,
    pub(crate) patch: u16,
    pub(crate) reserved: u16,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Xess2d {
    pub(crate) x: u32,
    pub(crate) y: u32,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum XessQualitySetting {
    UltraPerformance = 100,
    Performance = 101,
    Balanced = 102,
    Quality = 103,
    UltraQuality = 104,
    UltraQualityPlus = 105,
    Aa = 106,
}

pub(crate) const XESS_INIT_FLAG_NONE: u32 = 0;
pub(crate) const XESS_INIT_FLAG_HIGH_RES_MV: u32 = 1 << 0;
pub(crate) const XESS_INIT_FLAG_INVERTED_DEPTH: u32 = 1 << 1;
pub(crate) const XESS_INIT_FLAG_EXPOSURE_SCALE_TEXTURE: u32 = 1 << 2;
pub(crate) const XESS_INIT_FLAG_RESPONSIVE_PIXEL_MASK: u32 = 1 << 3;
pub(crate) const XESS_INIT_FLAG_USE_NDC_VELOCITY: u32 = 1 << 4;
pub(crate) const XESS_INIT_FLAG_EXTERNAL_DESCRIPTOR_HEAP: u32 = 1 << 5;
pub(crate) const XESS_INIT_FLAG_LDR_INPUT_COLOR: u32 = 1 << 6;
pub(crate) const XESS_INIT_FLAG_JITTERED_MV: u32 = 1 << 7;
pub(crate) const XESS_INIT_FLAG_ENABLE_AUTOEXPOSURE: u32 = 1 << 8;

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct XessProperties {
    pub(crate) required_descriptor_count: u32,
    pub(crate) temp_buffer_heap_size: u64,
    pub(crate) temp_texture_heap_size: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct XessD3d12InitParams {
    pub(crate) output_resolution: Xess2d,
    pub(crate) quality_setting: u32,
    pub(crate) init_flags: u32,
    pub(crate) creation_node_mask: u32,
    pub(crate) visible_node_mask: u32,
    pub(crate) temp_buffer_heap: *mut c_void,
    pub(crate) buffer_heap_offset: u64,
    pub(crate) temp_texture_heap: *mut c_void,
    pub(crate) texture_heap_offset: u64,
    pub(crate) pipeline_library: *mut c_void,
}

impl Default for XessD3d12InitParams {
    fn default() -> Self {
        // SAFETY: plain integers and null pointers.
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct XessD3d12ExecuteParams {
    pub(crate) color_texture: *mut c_void,
    pub(crate) velocity_texture: *mut c_void,
    pub(crate) depth_texture: *mut c_void,
    pub(crate) exposure_scale_texture: *mut c_void,
    pub(crate) responsive_pixel_mask_texture: *mut c_void,
    pub(crate) output_texture: *mut c_void,
    pub(crate) jitter_offset_x: f32,
    pub(crate) jitter_offset_y: f32,
    pub(crate) exposure_scale: f32,
    pub(crate) reset_history: u32,
    pub(crate) input_width: u32,
    pub(crate) input_height: u32,
    pub(crate) input_color_base: Xess2d,
    pub(crate) input_motion_vector_base: Xess2d,
    pub(crate) input_depth_base: Xess2d,
    pub(crate) input_responsive_mask_base: Xess2d,
    pub(crate) reserved0: Xess2d,
    pub(crate) output_color_base: Xess2d,
    pub(crate) descriptor_heap: *mut c_void,
    pub(crate) descriptor_heap_offset: u32,
}

impl Default for XessD3d12ExecuteParams {
    fn default() -> Self {
        // SAFETY: plain integers, floats, and null pointers.
        unsafe { std::mem::zeroed() }
    }
}

// ---------------------------------------------------------------------------
// Intel XeLL (`xell.h`, `xell_d3d12.h`) — `#pragma pack(push, 8)`
// ---------------------------------------------------------------------------

pub(crate) type XellContextHandle = *mut c_void;
pub(crate) type XellResult = i32;

pub(crate) const XELL_RESULT_SUCCESS: XellResult = 0;

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum XellLatencyMarkerType {
    SimulationStart = 0,
    SimulationEnd = 1,
    RenderSubmitStart = 2,
    RenderSubmitEnd = 3,
    PresentStart = 4,
    PresentEnd = 5,
    InputSample = 6,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct XellSleepParams {
    pub(crate) minimum_interval_us: u32,
    /// Bit 0 = `bLowLatencyMode`, bit 1 = `bLowLatencyBoost`, bits 2..32 = reserved.
    pub(crate) mode_bits: u32,
}

impl XellSleepParams {
    pub(crate) fn new(minimum_interval_us: u32, low_latency_mode: bool) -> Self {
        Self {
            minimum_interval_us,
            mode_bits: u32::from(low_latency_mode),
        }
    }
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct XellFrameReport {
    pub(crate) frame_id: u32,
    pub(crate) sim_start_ts: u64,
    pub(crate) sim_end_ts: u64,
    pub(crate) render_submit_start_ts: u64,
    pub(crate) render_submit_end_ts: u64,
    pub(crate) present_start_ts: u64,
    pub(crate) present_end_ts: u64,
    pub(crate) reserved1: u64,
    pub(crate) reserved2: u64,
    pub(crate) reserved3: u64,
    pub(crate) reserved4: u64,
    pub(crate) reserved5: u64,
}

// ---------------------------------------------------------------------------
// Intel XeSS-FG (`xefg_swapchain.h`, `xefg_swapchain_d3d12.h`)
// ---------------------------------------------------------------------------

pub(crate) type XefgSwapChainHandle = *mut c_void;
pub(crate) type XefgResult = i32;

pub(crate) const XEFG_RESULT_SUCCESS: XefgResult = 0;

pub(crate) const XEFG_INIT_FLAG_NONE: u32 = 0;
pub(crate) const XEFG_INIT_FLAG_INVERTED_DEPTH: u32 = 1 << 0;
pub(crate) const XEFG_INIT_FLAG_HIGH_RES_MV: u32 = 1 << 2;
pub(crate) const XEFG_INIT_FLAG_USE_NDC_VELOCITY: u32 = 1 << 3;
pub(crate) const XEFG_INIT_FLAG_JITTERED_MV: u32 = 1 << 4;

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum XefgResourceType {
    HudlessColor = 0,
    Depth = 1,
    MotionVector = 2,
    Ui = 3,
    Backbuffer = 4,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum XefgResourceValidity {
    UntilNextPresent = 0,
    OnlyNow = 1,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum XefgUiMode {
    Auto = 0,
    None = 1,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum XefgUiCompositionState {
    Disabled = 0,
    Enabled = 1,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct XefgD3d12InitParams {
    pub(crate) application_swap_chain: *mut c_void,
    pub(crate) init_flags: u32,
    pub(crate) max_interpolated_frames: u32,
    pub(crate) creation_node_mask: u32,
    pub(crate) visible_node_mask: u32,
    pub(crate) temp_buffer_heap: *mut c_void,
    pub(crate) buffer_heap_offset: u64,
    pub(crate) temp_texture_heap: *mut c_void,
    pub(crate) texture_heap_offset: u64,
    pub(crate) pipeline_library: *mut c_void,
    pub(crate) ui_mode: u32,
}

impl Default for XefgD3d12InitParams {
    fn default() -> Self {
        // SAFETY: plain integers and null pointers.
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct XefgD3d12ResourceData {
    pub(crate) kind: u32,
    pub(crate) validity: u32,
    pub(crate) resource_base: Xess2d,
    pub(crate) resource_size: Xess2d,
    pub(crate) resource: *mut c_void,
    pub(crate) incoming_state: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct XefgFrameConstantData {
    pub(crate) view_matrix: [f32; 16],
    pub(crate) projection_matrix: [f32; 16],
    pub(crate) jitter_offset_x: f32,
    pub(crate) jitter_offset_y: f32,
    pub(crate) motion_vector_scale_x: f32,
    pub(crate) motion_vector_scale_y: f32,
    pub(crate) reset_history: u32,
    pub(crate) frame_render_time: f32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct XefgProperties {
    pub(crate) required_descriptor_count: u32,
    pub(crate) temp_buffer_heap_size: u64,
    pub(crate) temp_texture_heap_size: u64,
    pub(crate) constant_buffer_size: u64,
    pub(crate) max_supported_interpolations: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct XefgPresentStatus {
    pub(crate) frames_presented: u32,
    pub(crate) frame_gen_result: XefgResult,
    pub(crate) is_frame_gen_enabled: u32,
}

// Compile-time ABI layout verification against `intel/xess` headers (x64 Windows, pack(8)).
const _: () = assert!(size_of::<XessVersion>() == 8);
const _: () = assert!(size_of::<Xess2d>() == 8);
const _: () = assert!(size_of::<XessProperties>() == 24);
const _: () = assert!(size_of::<XessD3d12InitParams>() == 64);
const _: () = assert!(size_of::<XessD3d12ExecuteParams>() == 136);
const _: () = assert!(size_of::<XellSleepParams>() == 8);
const _: () = assert!(size_of::<XellFrameReport>() == 96);
const _: () = assert!(size_of::<XefgD3d12InitParams>() == 72);
const _: () = assert!(size_of::<XefgD3d12ResourceData>() == 40);
const _: () = assert!(size_of::<XefgFrameConstantData>() == 152);
const _: () = assert!(size_of::<XefgProperties>() == 40);
const _: () = assert!(size_of::<XefgPresentStatus>() == 12);

// ---------------------------------------------------------------------------
// Dynamic DLL function pointer tables
// ---------------------------------------------------------------------------

pub(crate) struct XeSSLib {
    _module: usize,
    pub(crate) path: PathBuf,
    pub(crate) get_version: Option<unsafe extern "C" fn(*mut XessVersion) -> XessResult>,
    pub(crate) get_xefx_version:
        Option<unsafe extern "C" fn(XessContextHandle, *mut XessVersion) -> XessResult>,
    pub(crate) is_optimal_driver: Option<unsafe extern "C" fn(XessContextHandle) -> XessResult>,
    pub(crate) get_properties: Option<
        unsafe extern "C" fn(XessContextHandle, *const Xess2d, *mut XessProperties) -> XessResult,
    >,
    pub(crate) get_optimal_input_resolution: Option<
        unsafe extern "C" fn(
            XessContextHandle,
            *const Xess2d,
            u32,
            *mut Xess2d,
            *mut Xess2d,
            *mut Xess2d,
        ) -> XessResult,
    >,
    pub(crate) set_velocity_scale:
        Option<unsafe extern "C" fn(XessContextHandle, f32, f32) -> XessResult>,
    pub(crate) set_jitter_scale:
        Option<unsafe extern "C" fn(XessContextHandle, f32, f32) -> XessResult>,
    pub(crate) destroy_context: unsafe extern "C" fn(XessContextHandle) -> XessResult,
    pub(crate) d3d12_create_context:
        unsafe extern "C" fn(*mut c_void, *mut XessContextHandle) -> XessResult,
    pub(crate) d3d12_build_pipelines:
        Option<unsafe extern "C" fn(XessContextHandle, *mut c_void, bool, u32) -> XessResult>,
    pub(crate) d3d12_init:
        unsafe extern "C" fn(XessContextHandle, *const XessD3d12InitParams) -> XessResult,
    pub(crate) d3d12_execute: unsafe extern "C" fn(
        XessContextHandle,
        *mut c_void,
        *const XessD3d12ExecuteParams,
    ) -> XessResult,
}

#[cfg(test)]
impl XeSSLib {
    pub(super) const fn mock(destroy_context: unsafe extern "C" fn(XessContextHandle) -> XessResult) -> Self {
        unsafe extern "C" fn create(_: *mut c_void, out: *mut XessContextHandle) -> XessResult {
            use std::sync::atomic::{AtomicUsize, Ordering};
            static NEXT: AtomicUsize = AtomicUsize::new(1);
            unsafe { *out = NEXT.fetch_add(1, Ordering::Relaxed) as XessContextHandle };
            XESS_RESULT_SUCCESS
        }
        unsafe extern "C" fn properties(
            _: XessContextHandle, _: *const Xess2d, out: *mut XessProperties,
        ) -> XessResult {
            unsafe { (*out).required_descriptor_count = 23 };
            XESS_RESULT_SUCCESS
        }
        unsafe extern "C" fn init(_: XessContextHandle, _: *const XessD3d12InitParams) -> XessResult {
            XESS_RESULT_SUCCESS
        }
        unsafe extern "C" fn execute(
            _: XessContextHandle, _: *mut c_void, _: *const XessD3d12ExecuteParams,
        ) -> XessResult {
            XESS_RESULT_SUCCESS
        }
        Self {
            _module: 0,
            path: PathBuf::new(),
            get_version: None,
            get_xefx_version: None,
            is_optimal_driver: None,
            get_properties: Some(properties),
            get_optimal_input_resolution: None,
            set_velocity_scale: None,
            set_jitter_scale: None,
            destroy_context,
            d3d12_create_context: create,
            d3d12_build_pipelines: None,
            d3d12_init: init,
            d3d12_execute: execute,
        }
    }
}

// SAFETY: loaded DLL stays resident for process lifetime and exports are process-global.
unsafe impl Send for XeSSLib {}
unsafe impl Sync for XeSSLib {}

pub(crate) struct XeLLLib {
    _module: usize,
    pub(crate) path: PathBuf,
    pub(crate) get_version: Option<unsafe extern "C" fn(*mut XessVersion) -> XellResult>,
    pub(crate) d3d12_create_context:
        unsafe extern "C" fn(*mut c_void, *mut XellContextHandle) -> XellResult,
    pub(crate) destroy_context: unsafe extern "C" fn(XellContextHandle) -> XellResult,
    pub(crate) set_sleep_mode:
        unsafe extern "C" fn(XellContextHandle, *const XellSleepParams) -> XellResult,
    pub(crate) sleep: unsafe extern "C" fn(XellContextHandle, u32) -> XellResult,
    pub(crate) add_marker_data: unsafe extern "C" fn(XellContextHandle, u32, u32) -> XellResult,
    pub(crate) get_frames_reports:
        Option<unsafe extern "C" fn(XellContextHandle, *mut XellFrameReport) -> XellResult>,
}

// SAFETY: process-global loaded DLL function table.
unsafe impl Send for XeLLLib {}
unsafe impl Sync for XeLLLib {}

pub(crate) struct XeFGLib {
    _module: usize,
    pub(crate) path: PathBuf,
    pub(crate) d3d12_create_context:
        unsafe extern "C" fn(*mut c_void, *mut XefgSwapChainHandle) -> XefgResult,
    pub(crate) destroy: unsafe extern "C" fn(XefgSwapChainHandle) -> XefgResult,
    pub(crate) d3d12_get_properties: Option<
        unsafe extern "C" fn(
            XefgSwapChainHandle,
            *const XefgD3d12InitParams,
            *mut XefgProperties,
        ) -> XefgResult,
    >,
    pub(crate) d3d12_init_from_swapchain: unsafe extern "C" fn(
        XefgSwapChainHandle,
        *mut c_void,
        *const XefgD3d12InitParams,
    ) -> XefgResult,
    pub(crate) d3d12_get_swapchain_ptr:
        unsafe extern "C" fn(XefgSwapChainHandle, *const GUID, *mut *mut c_void) -> XefgResult,
    pub(crate) d3d12_tag_frame_resource: unsafe extern "C" fn(
        XefgSwapChainHandle,
        *mut c_void,
        u32,
        *const XefgD3d12ResourceData,
    ) -> XefgResult,
    pub(crate) tag_frame_constants:
        unsafe extern "C" fn(XefgSwapChainHandle, u32, *const XefgFrameConstantData) -> XefgResult,
    pub(crate) set_enabled: unsafe extern "C" fn(XefgSwapChainHandle, u32) -> XefgResult,
    pub(crate) set_present_id: unsafe extern "C" fn(XefgSwapChainHandle, u32) -> XefgResult,
    pub(crate) set_latency_reduction:
        unsafe extern "C" fn(XefgSwapChainHandle, *mut c_void) -> XefgResult,
    pub(crate) set_num_interpolated_frames:
        Option<unsafe extern "C" fn(XefgSwapChainHandle, u32) -> XefgResult>,
    pub(crate) set_scene_change_threshold:
        Option<unsafe extern "C" fn(XefgSwapChainHandle, f32) -> XefgResult>,
    pub(crate) set_ui_composition_state:
        Option<unsafe extern "C" fn(XefgSwapChainHandle, u32) -> XefgResult>,
    pub(crate) get_last_present_status:
        Option<unsafe extern "C" fn(XefgSwapChainHandle, *mut XefgPresentStatus) -> XefgResult>,
}

// SAFETY: process-global loaded DLL function table.
unsafe impl Send for XeFGLib {}
unsafe impl Sync for XeFGLib {}

// ---------------------------------------------------------------------------
// Robust Windows 10 DLL directory discovery & transitive dependency loading
// ---------------------------------------------------------------------------

fn wide_z(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Canonicalizes `p` and strips `\\?\` verbatim prefixes so `LoadLibraryExW` with
/// `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR` and `AddDllDirectory` accept it on Windows 10.
fn normalize_win_path(p: &Path) -> PathBuf {
    let abs = std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    let s = abs.to_string_lossy();
    if let Some(unc) = s.strip_prefix(r"\\?\UNC\") {
        PathBuf::from(format!(r"\\{unc}"))
    } else if let Some(stripped) = s.strip_prefix(r"\\?\") {
        PathBuf::from(stripped)
    } else {
        abs
    }
}

fn wide_path(p: &Path) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    p.as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect()
}

/// Candidate search directories for Intel XeSS 2 SDK DLLs:
/// 1. `VICTORY_XESS_DIR`
/// 2. `<exe_dir>\xess` and `<exe_dir>`
/// 3. Ancestors of `<exe_dir>` up to 3 levels (`..\xess`, `..\..\xess`, ...)
/// 4. `<cwd>\xess`
pub(crate) fn discover_xess_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut push_unique = |p: PathBuf| {
        if p.is_dir() {
            let norm = normalize_win_path(&p);
            if !dirs.contains(&norm) {
                dirs.push(norm);
            }
        }
    };

    if let Some(raw) = std::env::var_os("VICTORY_XESS_DIR") {
        let p = PathBuf::from(raw);
        if p.is_file() {
            if let Some(parent) = p.parent() {
                push_unique(parent.to_path_buf());
            }
        } else {
            push_unique(p);
        }
    }

    if let Ok(exe) = std::env::current_exe()
        && let Some(exe_dir) = exe.parent()
    {
        push_unique(exe_dir.join("xess"));
        push_unique(exe_dir.to_path_buf());
        let mut ancestor = exe_dir.parent();
        for _ in 0..3 {
            let Some(a) = ancestor else { break };
            push_unique(a.join("xess"));
            ancestor = a.parent();
        }
    }

    if let Ok(cwd) = std::env::current_dir() {
        push_unique(cwd.join("xess"));
    }

    dirs
}

fn register_dll_directory(dir: &Path) {
    static REGISTERED: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());
    let norm = normalize_win_path(dir);
    let mut seen = REGISTERED.lock().unwrap_or_else(|e| e.into_inner());
    if seen.contains(&norm) {
        return;
    }
    let w = wide_path(&norm);
    // SAFETY: valid NUL-terminated absolute directory path.
    let cookie = unsafe { AddDllDirectory(w.as_ptr()) };
    if !cookie.is_null() {
        tracing::debug!(dir = %norm.display(), "registered XeSS DLL search directory via AddDllDirectory");
    }
    seen.push(norm);
}

/// Loads `dll_name` from `VICTORY_XESS_DIR` / `<exe_dir>\xess\` using `LoadLibraryExW`
/// with `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS` (plus
/// `AddDllDirectory`) so transitive dependencies between `libxess_fg.dll`, `libxell.dll`,
/// and `libxess.dll` resolve reliably in the same folder on Windows 10.
fn load_xess_dll(dll_name: &str) -> Option<(HMODULE, PathBuf)> {
    const SEARCH_FLAGS: u32 = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS;
    for dir in discover_xess_dirs() {
        let candidate = dir.join(dll_name);
        if !candidate.is_file() {
            continue;
        }
        register_dll_directory(&dir);
        let norm_dll = normalize_win_path(&candidate);
        let w = wide_path(&norm_dll);
        // SAFETY: valid absolute path with LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | DEFAULT_DIRS.
        let mut h = unsafe { LoadLibraryExW(w.as_ptr(), std::ptr::null_mut(), SEARCH_FLAGS) };
        if h.is_null() {
            // Fallback for systems where SetDefaultDllDirectories was not called by host process.
            h = unsafe {
                LoadLibraryExW(
                    w.as_ptr(),
                    std::ptr::null_mut(),
                    LOAD_WITH_ALTERED_SEARCH_PATH,
                )
            };
        }
        if !h.is_null() {
            return Some((h, norm_dll));
        }
        // SAFETY: thread-local Win32 error code.
        let err = unsafe { GetLastError() };
        tracing::warn!(
            dll = %norm_dll.display(),
            win32_error = err,
            "failed to load XeSS SDK DLL from discovered directory"
        );
    }

    // Standard loader fallback (e.g. PATH or side-by-side exe folder).
    let w = wide_z(dll_name);
    // SAFETY: valid NUL-terminated DLL filename.
    let h = unsafe { LoadLibraryW(w.as_ptr()) };
    if !h.is_null() {
        return Some((h, PathBuf::from(dll_name)));
    }
    None
}

unsafe fn proc_addr<T>(module: HMODULE, symbol: &'static CStr) -> Option<T> {
    // SAFETY: live module and valid C symbol string; `T` is a pointer-sized fn pointer.
    let raw = unsafe { GetProcAddress(module, symbol.as_ptr().cast()) }?;
    Some(unsafe { std::mem::transmute_copy::<_, T>(&raw) })
}

pub(crate) fn load_xess() -> Option<&'static XeSSLib> {
    static LIB: OnceLock<Option<XeSSLib>> = OnceLock::new();
    LIB.get_or_init(|| {
        let Some((h, path)) = load_xess_dll("libxess.dll") else {
            tracing::warn!(
                dirs = ?discover_xess_dirs(),
                "xess: libxess.dll not found (place Intel XeSS 2 SDK DLLs in xess\\ or set VICTORY_XESS_DIR)"
            );
            return None;
        };
        // SAFETY: loaded `libxess.dll` exporting Intel XeSS C API symbols.
        unsafe {
            let Some(d3d12_create_context) = proc_addr(h, c"xessD3D12CreateContext") else {
                tracing::warn!(path = %path.display(), "libxess.dll missing xessD3D12CreateContext");
                return None;
            };
            let Some(d3d12_init) = proc_addr(h, c"xessD3D12Init") else {
                tracing::warn!(path = %path.display(), "libxess.dll missing xessD3D12Init");
                return None;
            };
            let Some(d3d12_execute) = proc_addr(h, c"xessD3D12Execute") else {
                tracing::warn!(path = %path.display(), "libxess.dll missing xessD3D12Execute");
                return None;
            };
            let Some(destroy_context) = proc_addr(h, c"xessDestroyContext") else {
                tracing::warn!(path = %path.display(), "libxess.dll missing xessDestroyContext");
                return None;
            };
            let get_version =
                proc_addr::<unsafe extern "C" fn(*mut XessVersion) -> XessResult>(h, c"xessGetVersion");
            let mut ver = XessVersion::default();
            if let Some(gv) = get_version {
                let _ = gv(&mut ver);
            }
            tracing::info!(
                path = %path.display(),
                version = format_args!("{}.{}.{}", ver.major, ver.minor, ver.patch),
                "loaded Intel libxess.dll dynamically"
            );
            Some(XeSSLib {
                _module: h as usize,
                path,
                get_version,
                get_xefx_version: proc_addr(h, c"xessGetIntelXeFXVersion"),
                is_optimal_driver: proc_addr(h, c"xessIsOptimalDriver"),
                get_properties: proc_addr(h, c"xessGetProperties"),
                get_optimal_input_resolution: proc_addr(h, c"xessGetOptimalInputResolution"),
                set_velocity_scale: proc_addr(h, c"xessSetVelocityScale"),
                set_jitter_scale: proc_addr(h, c"xessSetJitterScale"),
                destroy_context,
                d3d12_create_context,
                d3d12_build_pipelines: proc_addr(h, c"xessD3D12BuildPipelines"),
                d3d12_init,
                d3d12_execute,
            })
        }
    })
    .as_ref()
}

pub(crate) fn load_xell() -> Option<&'static XeLLLib> {
    static LIB: OnceLock<Option<XeLLLib>> = OnceLock::new();
    LIB.get_or_init(|| {
        let Some((h, path)) = load_xess_dll("libxell.dll") else {
            tracing::warn!(
                dirs = ?discover_xess_dirs(),
                "xell: libxell.dll not found (place Intel XeSS 2 SDK DLLs in xess\\ or set VICTORY_XESS_DIR)"
            );
            return None;
        };
        // SAFETY: loaded `libxell.dll` exporting Intel XeLL C API symbols.
        unsafe {
            let Some(d3d12_create_context) = proc_addr(h, c"xellD3D12CreateContext") else {
                tracing::warn!(path = %path.display(), "libxell.dll missing xellD3D12CreateContext");
                return None;
            };
            let destroy_context = proc_addr(h, c"xellDestroyContext")?;
            let set_sleep_mode = proc_addr(h, c"xellSetSleepMode")?;
            let sleep = proc_addr(h, c"xellSleep")?;
            let add_marker_data = proc_addr(h, c"xellAddMarkerData")?;
            let get_version =
                proc_addr::<unsafe extern "C" fn(*mut XessVersion) -> XellResult>(h, c"xellGetVersion");
            let mut ver = XessVersion::default();
            if let Some(gv) = get_version {
                let _ = gv(&mut ver);
            }
            tracing::info!(
                path = %path.display(),
                version = format_args!("{}.{}.{}", ver.major, ver.minor, ver.patch),
                "loaded Intel libxell.dll dynamically"
            );
            Some(XeLLLib {
                _module: h as usize,
                path,
                get_version,
                d3d12_create_context,
                destroy_context,
                set_sleep_mode,
                sleep,
                add_marker_data,
                get_frames_reports: proc_addr(h, c"xellGetFramesReports"),
            })
        }
    })
    .as_ref()
}

pub(crate) fn load_xefg() -> Option<&'static XeFGLib> {
    static LIB: OnceLock<Option<XeFGLib>> = OnceLock::new();
    LIB.get_or_init(|| {
        // Preload sibling `libxell.dll` / `libxess.dll` first so transitive imports resolve immediately.
        let _ = load_xell();
        let Some((h, path)) = load_xess_dll("libxess_fg.dll") else {
            tracing::warn!(
                dirs = ?discover_xess_dirs(),
                "xess-fg: libxess_fg.dll not found (place Intel XeSS 2 SDK DLLs in xess\\ or set VICTORY_XESS_DIR)"
            );
            return None;
        };
        // SAFETY: loaded `libxess_fg.dll` exporting Intel XeSS-FG SwapChain C API symbols.
        unsafe {
            let Some(d3d12_create_context) = proc_addr(h, c"xefgSwapChainD3D12CreateContext") else {
                tracing::warn!(path = %path.display(), "libxess_fg.dll missing xefgSwapChainD3D12CreateContext");
                return None;
            };
            let destroy = proc_addr(h, c"xefgSwapChainDestroy")?;
            let d3d12_init_from_swapchain =
                proc_addr(h, c"xefgSwapChainD3D12InitFromSwapChain")?;
            let d3d12_get_swapchain_ptr = proc_addr(h, c"xefgSwapChainD3D12GetSwapChainPtr")?;
            let d3d12_tag_frame_resource = proc_addr(h, c"xefgSwapChainD3D12TagFrameResource")?;
            let tag_frame_constants = proc_addr(h, c"xefgSwapChainTagFrameConstants")?;
            let set_enabled = proc_addr(h, c"xefgSwapChainSetEnabled")?;
            let set_present_id = proc_addr(h, c"xefgSwapChainSetPresentId")?;
            let set_latency_reduction = proc_addr(h, c"xefgSwapChainSetLatencyReduction")?;
            tracing::info!(
                path = %path.display(),
                "loaded Intel libxess_fg.dll dynamically (strict 1:1 FG mode)"
            );
            Some(XeFGLib {
                _module: h as usize,
                path,
                d3d12_create_context,
                destroy,
                d3d12_get_properties: proc_addr(h, c"xefgSwapChainD3D12GetProperties"),
                d3d12_init_from_swapchain,
                d3d12_get_swapchain_ptr,
                d3d12_tag_frame_resource,
                tag_frame_constants,
                set_enabled,
                set_present_id,
                set_latency_reduction,
                set_num_interpolated_frames: proc_addr(h, c"xefgSwapChainSetNumInterpolatedFrames"),
                set_scene_change_threshold: proc_addr(h, c"xefgSwapChainSetSceneChangeThreshold"),
                set_ui_composition_state: proc_addr(h, c"xefgSwapChainSetUiCompositionState"),
                get_last_present_status: proc_addr(h, c"xefgSwapChainGetLastPresentStatus"),
            })
        }
    })
    .as_ref()
}
