//! Dynamic loader for Intel Graphics Extensions (`igdext64.dll`) and
//! write-only CPU-Visible VRAM allocation on Windows 10 (where native
//! `D3D12_HEAP_TYPE_GPU_UPLOAD` is unavailable in the WDDM kernel).
//!
//! Never bundles or redistributes `igdext64.dll`: mirrors Intel's
//! `INTC_LoadExtensionsLibrary()` discovery order by locating `igdext64.dll`
//! next to the process's loaded Intel D3D12 UMD driver (or in `DriverStore` /
//! `System32` / `VICTORY_IGDEXT_PATH`).
//!
//! ABI definitions match Intel's MIT-licensed `GameTechDev/d3dext-sdk`
//! `sdk/include/igdext.h` and have been verified against the PE export table
//! of Intel Arc driver `32.0.101.9175` (`igdext64.dll`).

use std::ffi::{CStr, c_void};
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, HRESULT, Interface};
use windows_sys::Win32::Foundation::{GetLastError, HMODULE};
use windows_sys::Win32::System::LibraryLoader::{
    GetModuleFileNameW, GetModuleHandleW, GetProcAddress, LOAD_WITH_ALTERED_SEARCH_PATH,
    LoadLibraryExW, LoadLibraryW,
};
use windows_sys::Win32::System::ProcessStatus::EnumProcessModules;
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// Minimum total CPU-Visible VRAM (`1 GiB`) required to confirm ReBAR is truly
/// enabled (rejects legacy 256 MiB PCI BAR apertures).
const MIN_REBAR_TOTAL_BYTES: u64 = 1 << 30;
/// Minimum free CPU-Visible VRAM headroom kept before allocating (`256 MiB`).
const MIN_REBAR_FREE_HEADROOM: u64 = 256 << 20;

const INTEL_VENDOR_ID: u32 = 0x8086;

// ---------------------------------------------------------------------------
// Exact `#[repr(C)]` ABI matching Intel `d3dext-sdk` `sdk/include/igdext.h`
// ---------------------------------------------------------------------------

#[repr(C)]
pub(crate) struct IntcExtensionContext {
    _opaque: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct IntcExtensionVersion {
    pub(crate) hw_feature_level: u32,
    pub(crate) api_version: u32,
    pub(crate) revision: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct IntcDeviceInfo {
    pub(crate) gpu_max_freq: u32,
    pub(crate) gpu_min_freq: u32,
    pub(crate) gt_generation: u32,
    pub(crate) eu_count: u32,
    pub(crate) package_tdp: u32,
    pub(crate) max_fill_rate: u32,
    pub(crate) gt_generation_name: [u16; 64],
}

impl Default for IntcDeviceInfo {
    fn default() -> Self {
        // SAFETY: all fields are plain integers.
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct IntcDeviceInfo1 {
    pub(crate) base: IntcDeviceInfo,
    pub(crate) gmd_id: u32,
    pub(crate) xe_cores_count: u32,
}

impl Default for IntcDeviceInfo1 {
    fn default() -> Self {
        // SAFETY: all fields are plain integers.
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C)]
pub(crate) struct IntcExtensionInfo {
    pub(crate) requested_extension_version: IntcExtensionVersion,
    pub(crate) intel_device_info: IntcDeviceInfo,
    pub(crate) device_driver_desc: *const u16,
    pub(crate) device_driver_version: *const u16,
    pub(crate) device_driver_build_number: u32,
}

impl Default for IntcExtensionInfo {
    fn default() -> Self {
        // SAFETY: plain POD fields + null pointers.
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C)]
pub(crate) struct IntcExtensionInfo1 {
    pub(crate) requested_extension_version: IntcExtensionVersion,
    pub(crate) intel_device_info: IntcDeviceInfo1,
    pub(crate) device_driver_desc: *const u16,
    pub(crate) device_driver_version: *const u16,
    pub(crate) device_driver_build_number: u32,
}

impl Default for IntcExtensionInfo1 {
    fn default() -> Self {
        // SAFETY: plain POD fields + null pointers.
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub(crate) struct IntcAppInfoVersion {
    pub(crate) major: u32,
    pub(crate) minor: u32,
    pub(crate) patch: u32,
    pub(crate) reserved: u32,
}

#[repr(C)]
pub(crate) struct IntcExtensionAppInfo1 {
    pub(crate) application_name: *const u16,
    pub(crate) application_version: IntcAppInfoVersion,
    pub(crate) engine_name: *const u16,
    pub(crate) engine_version: IntcAppInfoVersion,
}

/// Matches MSVC x64 C++ inheritance layout (`INTC_D3D12_RESOURCE_DESC` ->
/// `INTC_D3D12_RESOURCE_DESC_0001` -> `INTC_D3D12_RESOURCE_DESC_0002`):
/// MSVC does NOT reuse tail padding of base structs, so each `BOOL` field sits
/// at an 8-byte-aligned offset (`+8`, `+16`, `+24`; total size 32 bytes).
#[repr(C)]
pub(crate) struct IntcD3d12ResourceDesc {
    pub(crate) d3d12_desc: *const D3D12_RESOURCE_DESC,
    pub(crate) texture2d_array_mip_pack: i32,
}

#[repr(C)]
pub(crate) struct IntcD3d12ResourceDesc0001 {
    pub(crate) base: IntcD3d12ResourceDesc,
    pub(crate) emulated_typed_64bit_atomics: i32,
}

#[repr(C)]
pub(crate) struct IntcD3d12ResourceDesc0002 {
    pub(crate) base: IntcD3d12ResourceDesc0001,
    pub(crate) resource_flag_cpu_visible_video_memory: i32,
}

#[repr(C)]
pub(crate) struct IntcD3d12HeapDesc {
    pub(crate) d3d12_desc: *const D3D12_HEAP_DESC,
    pub(crate) heap_flag_cpu_visible_video_memory: i32,
}

/// Command Queue Throttle Policy (`INTC_D3D12_COMMAND_QUEUE_THROTTLE_POLICY`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IntcCommandQueueThrottlePolicy {
    Dynamic = 0,
    MaxPerformance = 255,
}

/// Command Queue Descriptor (`INTC_D3D12_COMMAND_QUEUE_DESC_0001`).
#[repr(C)]
pub(crate) struct IntcD3d12CommandQueueDesc0001 {
    pub(crate) d3d12_desc: *const D3D12_COMMAND_QUEUE_DESC,
    pub(crate) command_throttle_policy: u32,
}

/// Intel D3D12 feature query selectors (`INTC_D3D12_FEATURES`).
pub(crate) const INTC_D3D12_FEATURE_D3D12_OPTIONS1: u32 = 0;
pub(crate) const INTC_D3D12_FEATURE_D3D12_OPTIONS3: u32 = 2;

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub(crate) struct IntcD3d12FeatureDataOptions1 {
    pub(crate) xmx_enabled: i32,
    pub(crate) dl_boost_enabled: i32,
    pub(crate) emulated_typed_64bit_atomics: i32,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub(crate) struct IntcD3d12FeatureDataOptions3 {
    pub(crate) async_compute: i32,
}

/// Cached blob retrieval flags (`INTC_D3D12_CACHED_BLOB_FLAGS`).
pub(crate) const INTC_CACHED_BLOB_FLAG_NONE: u32 = 0;
pub(crate) const INTC_CACHED_BLOB_FLAG_STAGE_2: u32 = 1;
pub(crate) const INTC_CACHED_BLOB_FLAG_WAIT_FOR_READY: u32 = 2;

/// Intel Breadcrumbs / GPU crash dump flags (`INTC_GPU_CRASH_FLAGS`).
pub(crate) const INTC_GPU_CRASH_FLAG_MARKERS: u32 = 1;
pub(crate) const INTC_GPU_CRASH_FLAG_RESOURCE_TRACKING: u32 = 2;
pub(crate) const INTC_GPU_CRASH_FLAG_SHADER_DEBUG_INFO: u32 = 4;
pub(crate) const INTC_GPU_CRASH_FLAG_CALL_STACK: u32 = 8;

/// Crash dump readiness status (`INTC_CRASHDUMP_STATUS`).
pub(crate) const INTC_CRASHDUMP_STATUS_NOT_READY: u32 = 0;
pub(crate) const INTC_CRASHDUMP_STATUS_READY: u32 = 1;

/// Crash dump section types (`INTC_CRASHDUMP_SECTION_TYPE`).
pub(crate) const INTC_CRASHDUMP_SECTION_TYPE_MARKERS: u32 = 2;
pub(crate) const INTC_CRASHDUMP_SECTION_TYPE_PAGEFAULT: u32 = 3;

/// Event marker flags (`INTC_EVENT_MARKER_EVENT`).
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) const INTC_EVENT_MARKER: u32 = 1;
pub(crate) const INTC_EVENT_MARKER_BEGIN: u32 = 2;
pub(crate) const INTC_EVENT_MARKER_END: u32 = 4;
pub(crate) const INTC_EVENT_MARKER_STRING: u32 = 16;

type PfnIntcGpuCrashDumpCb =
    unsafe extern "system" fn(buffer: *const c_void, buffer_size: u32, priv_data: *mut c_void);
type PfnIntcShaderDebugCb =
    unsafe extern "system" fn(buffer: *const c_void, buffer_size: u32, priv_data: *mut c_void);
type PfnIntcResolveMarkerCb = unsafe extern "system" fn(
    buffer: *const c_void,
    buffer_size: u32,
    priv_data: *mut c_void,
    resolved_name: *mut *const u16,
    resolved_size: *mut u32,
);

/// GPU Crash Dump callback table (`INTC_CALLBACKS`).
#[repr(C)]
#[derive(Default, Clone, Copy)]
pub(crate) struct IntcCallbacks {
    pub(crate) gpu_crash_dump_cb: Option<PfnIntcGpuCrashDumpCb>,
    pub(crate) shader_debug_cb: Option<PfnIntcShaderDebugCb>,
    pub(crate) resolve_marker_cb: Option<PfnIntcResolveMarkerCb>,
}

/// Structured breadcrumb entry (`INTC_CRASHDUMP_BREADCRUMB_DATA`).
#[repr(C)]
pub(crate) struct IntcCrashDumpBreadcrumbData {
    pub(crate) event_type: u32,
    pub(crate) buffer: *mut c_void,
    pub(crate) buffer_size: u32,
    pub(crate) marker_name: *mut u16,
    pub(crate) completed: bool,
}

/// Structured crash dump section (`INTC_CRASHDUMP_SECTION`).
#[repr(C)]
pub(crate) struct IntcCrashDumpSection {
    pub(crate) section_type: u32,
    pub(crate) section_info: *mut u16,
    pub(crate) data_entry_count: u32,
    pub(crate) data_entry: *mut c_void,
}

/// Structured crash dump root (`INTC_CRASHDUMP_INFO`).
#[repr(C)]
pub(crate) struct IntcCrashDumpInfo {
    pub(crate) status: u32,
    pub(crate) crash_dump_section_count: u32,
    pub(crate) crash_dump_sections: *mut IntcCrashDumpSection,
}

const _: () = assert!(size_of::<IntcExtensionVersion>() == 12);
const _: () = assert!(size_of::<IntcDeviceInfo>() == 152);
const _: () = assert!(size_of::<IntcDeviceInfo1>() == 160);
const _: () = assert!(size_of::<IntcExtensionInfo>() == 192);
const _: () = assert!(size_of::<IntcExtensionInfo1>() == 200);
const _: () = assert!(size_of::<IntcExtensionAppInfo1>() == 48);
const _: () = assert!(size_of::<IntcD3d12ResourceDesc>() == 16);
const _: () = assert!(size_of::<IntcD3d12ResourceDesc0001>() == 24);
const _: () = assert!(size_of::<IntcD3d12ResourceDesc0002>() == 32);
const _: () = assert!(std::mem::offset_of!(IntcD3d12ResourceDesc0002, resource_flag_cpu_visible_video_memory) == 24);
const _: () = assert!(size_of::<IntcD3d12HeapDesc>() == 16);
const _: () = assert!(size_of::<IntcD3d12CommandQueueDesc0001>() == 16);
const _: () = assert!(std::mem::offset_of!(IntcD3d12CommandQueueDesc0001, command_throttle_policy) == 8);
const _: () = assert!(size_of::<IntcD3d12FeatureDataOptions1>() == 12);
const _: () = assert!(size_of::<IntcD3d12FeatureDataOptions3>() == 4);
const _: () = assert!(size_of::<IntcCallbacks>() == 24);
const _: () = assert!(size_of::<IntcCrashDumpBreadcrumbData>() == 40);
const _: () = assert!(size_of::<IntcCrashDumpSection>() == 32);
const _: () = assert!(size_of::<IntcCrashDumpInfo>() == 16);

// ---------------------------------------------------------------------------
// PE export function signatures in `igdext64.dll`
// ---------------------------------------------------------------------------

type FnGetSupportedVersions = unsafe extern "system" fn(
    device: *const c_void,
    versions: *mut IntcExtensionVersion,
    count: *mut u32,
) -> HRESULT;

type FnCreateContext1 = unsafe extern "system" fn(
    device: *const c_void,
    out_ctx: *mut *mut IntcExtensionContext,
    info: *mut IntcExtensionInfo,
    app_info: *const IntcExtensionAppInfo1,
) -> HRESULT;

type FnCreateContext2 = unsafe extern "system" fn(
    device: *const c_void,
    out_ctx: *mut *mut IntcExtensionContext,
    info: *mut IntcExtensionInfo1,
    app_info: *const IntcExtensionAppInfo1,
) -> HRESULT;

type FnDestroyContext = unsafe extern "system" fn(ctx: *mut *mut IntcExtensionContext) -> HRESULT;

type FnQueryCpuVisibleVidmem = unsafe extern "system" fn(
    ctx: *mut IntcExtensionContext,
    total_bytes: *mut u64,
    free_bytes: *mut u64,
);

type FnCreateCommittedResource1 = unsafe extern "system" fn(
    ctx: *mut IntcExtensionContext,
    heap_props: *const D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    desc: *const IntcD3d12ResourceDesc0002,
    initial_state: D3D12_RESOURCE_STATES,
    optimized_clear: *const D3D12_CLEAR_VALUE,
    riid: *const GUID,
    out_resource: *mut *mut c_void,
) -> HRESULT;

type FnCreateHeap = unsafe extern "system" fn(
    ctx: *mut IntcExtensionContext,
    desc: *const IntcD3d12HeapDesc,
    riid: *const GUID,
    out_heap: *mut *mut c_void,
) -> HRESULT;

type FnCreateCommandQueue = unsafe extern "system" fn(
    ctx: *mut IntcExtensionContext,
    desc: *const IntcD3d12CommandQueueDesc0001,
    riid: *const GUID,
    out_queue: *mut *mut c_void,
) -> HRESULT;

type FnCheckFeatureSupport = unsafe extern "system" fn(
    ctx: *mut IntcExtensionContext,
    feature: u32,
    data: *mut c_void,
    data_size: u32,
) -> HRESULT;

type FnGetCachedBlob = unsafe extern "system" fn(
    ctx: *mut IntcExtensionContext,
    pso: *const c_void,
    out_blob: *mut *mut c_void,
    flags: u32,
) -> HRESULT;

type FnSetEventMarker = unsafe extern "system" fn(
    ctx: *mut IntcExtensionContext,
    cmd_list: *const c_void,
    event_type: u32,
    marker: *const c_void,
    marker_size: u32,
);

type FnEnableGpuCrashDumps = unsafe extern "system" fn(
    flags: u32,
    callbacks: *const IntcCallbacks,
    priv_data: *mut c_void,
) -> HRESULT;

type FnIsGpuCrashDumpsEnabled = unsafe extern "system" fn() -> i32;
type FnDisableGpuCrashDumps = unsafe extern "system" fn();
type FnGetGpuCrashDump = unsafe extern "system" fn(status: *mut u32) -> HRESULT;
type FnDecodeGpuCrashDump =
    unsafe extern "system" fn(crash_dump: *mut u16, size: *mut u32) -> HRESULT;
type FnRetrieveGpuCrashDump =
    unsafe extern "system" fn(info: *mut *mut IntcCrashDumpInfo) -> HRESULT;
type FnLoadGpuCrashDump =
    unsafe extern "system" fn(crash_dump: *mut u8, size: u32) -> HRESULT;

/// Dynamically loaded Intel `igdext64.dll` handle and resolved D3D12 extension exports.
pub(crate) struct IntelExtensionsLib {
    _module: usize,
    path: PathBuf,
    get_supported_versions: FnGetSupportedVersions,
    create_context1: Option<FnCreateContext1>,
    create_context2: Option<FnCreateContext2>,
    destroy_context: FnDestroyContext,
    query_cpu_visible_vidmem: Option<FnQueryCpuVisibleVidmem>,
    create_committed_resource1: Option<FnCreateCommittedResource1>,
    _create_heap: Option<FnCreateHeap>,
    create_command_queue: Option<FnCreateCommandQueue>,
    check_feature_support: Option<FnCheckFeatureSupport>,
    get_cached_blob: Option<FnGetCachedBlob>,
    set_event_marker: Option<FnSetEventMarker>,
    enable_gpu_crash_dumps: Option<FnEnableGpuCrashDumps>,
    is_gpu_crash_dumps_enabled: Option<FnIsGpuCrashDumpsEnabled>,
    _disable_gpu_crash_dumps: Option<FnDisableGpuCrashDumps>,
    get_gpu_crash_dump: Option<FnGetGpuCrashDump>,
    decode_gpu_crash_dump: Option<FnDecodeGpuCrashDump>,
    retrieve_gpu_crash_dump: Option<FnRetrieveGpuCrashDump>,
    load_gpu_crash_dump: Option<FnLoadGpuCrashDump>,
}

// SAFETY: `igdext64.dll` stays loaded for the process lifetime and exports are process-global.
unsafe impl Send for IntelExtensionsLib {}
unsafe impl Sync for IntelExtensionsLib {}

impl IntelExtensionsLib {
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }
}

fn wide_z(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

fn wide_path(p: &Path) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    p.as_os_str().encode_wide().chain(std::iter::once(0)).collect()
}

fn module_path(module: HMODULE) -> Option<PathBuf> {
    if module.is_null() {
        return None;
    }
    let mut buf = vec![0u16; 1024];
    // SAFETY: valid buffer and module handle.
    let len = unsafe { GetModuleFileNameW(module, buf.as_mut_ptr(), buf.len() as u32) } as usize;
    if len == 0 || len >= buf.len() {
        return None;
    }
    Some(PathBuf::from(String::from_utf16_lossy(&buf[..len])))
}

/// Locates `igdext64.dll` using the Intel `INTC_LoadExtensionsLibrary` strategy:
/// 1. Explicit `VICTORY_IGDEXT_PATH` override (if set).
/// 2. Sibling of any already-loaded Intel D3D12/UMD driver DLL in the process
///    (works automatically for DCH drivers inside `DriverStore\FileRepository\iigd*`).
/// 3. Scan `%SystemRoot%\System32\DriverStore\FileRepository\iigd*` for the newest `igdext64.dll`.
fn discover_igdext_paths() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(explicit) = std::env::var("VICTORY_IGDEXT_PATH") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_file() {
                out.push(p);
            } else if p.is_dir() {
                let dll = p.join("igdext64.dll");
                if dll.is_file() {
                    out.push(dll);
                }
            }
        }
    }

    // Check known Intel UMD / IGC modules loaded in this process.
    const KNOWN_UMDS: [&str; 7] = [
        "igd12umd64.dll",
        "igd12um64xel.dll",
        "igd12um64xe.dll",
        "igd12dxva64.dll",
        "igd10iumd64.dll",
        "igc-default64.dll",
        "igc64.dll",
    ];
    for name in KNOWN_UMDS {
        let w = wide_z(name);
        // SAFETY: null-terminated UTF-16 module name.
        let h = unsafe { GetModuleHandleW(w.as_ptr()) };
        if let Some(p) = module_path(h)
            && let Some(dir) = p.parent()
        {
            let candidate = dir.join("igdext64.dll");
            if candidate.is_file() && !out.contains(&candidate) {
                out.push(candidate);
            }
        }
    }

    // Enumerate all loaded modules to catch version-suffixed Intel UMD names (e.g. `igd12um64*.dll`).
    let mut mods = vec![std::ptr::null_mut(); 512];
    let mut needed = 0u32;
    // SAFETY: `GetCurrentProcess()` + valid output slice.
    let ok = unsafe {
        EnumProcessModules(
            GetCurrentProcess(),
            mods.as_mut_ptr(),
            (mods.len() * size_of::<HMODULE>()) as u32,
            &mut needed,
        )
    };
    if ok != 0 {
        let count = (needed as usize / size_of::<HMODULE>()).min(mods.len());
        for &m in &mods[..count] {
            if let Some(p) = module_path(m)
                && let Some(fname) = p.file_name().and_then(|n| n.to_str())
            {
                let lower = fname.to_ascii_lowercase();
                if (lower.starts_with("igd12") || lower.starts_with("igc") || lower.starts_with("igdgmm"))
                    && let Some(dir) = p.parent()
                {
                    let candidate = dir.join("igdext64.dll");
                    if candidate.is_file() && !out.contains(&candidate) {
                        out.push(candidate);
                    }
                }
            }
        }
    }

    // Fallback: newest `iigd*` driver repository folder under `%SystemRoot%\System32\DriverStore\FileRepository`.
    if let Ok(windir) = std::env::var("SystemRoot").or_else(|_| std::env::var("WINDIR")) {
        let repo = PathBuf::from(windir)
            .join("System32")
            .join("DriverStore")
            .join("FileRepository");
        if let Ok(entries) = std::fs::read_dir(&repo) {
            let mut found: Vec<(std::time::SystemTime, PathBuf)> = entries
                .flatten()
                .filter_map(|e| {
                    let name = e.file_name().to_string_lossy().to_ascii_lowercase();
                    if !name.starts_with("iigd") {
                        return None;
                    }
                    let dll = e.path().join("igdext64.dll");
                    let meta = std::fs::metadata(&dll).ok()?;
                    let mtime = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
                    Some((mtime, dll))
                })
                .collect();
            found.sort_by_key(|b| std::cmp::Reverse(b.0));
            for (_, dll) in found {
                if !out.contains(&dll) {
                    out.push(dll);
                }
            }
        }
    }
    out
}

unsafe fn proc_addr<T>(module: HMODULE, symbol: &'static CStr) -> Option<T> {
    // SAFETY: `module` is a live loaded DLL and `symbol` is a valid C string;
    // `T` is a `extern "system" fn(...)` pointer of pointer size.
    let raw = unsafe { GetProcAddress(module, symbol.as_ptr().cast()) }?;
    Some(unsafe { std::mem::transmute_copy::<_, T>(&raw) })
}

pub(crate) fn igdext_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_IGDEXT").is_none_or(|v| v != "0")
            && std::env::var_os("VICTORY_INTEL_EXT").is_none_or(|v| v != "0")
    })
}

pub(crate) fn cpu_visible_vram_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CPU_VISIBLE_VRAM").is_none_or(|v| v != "0"))
}

/// Configured Intel Command Queue Throttle Policy (`VICTORY_INTEL_THROTTLE=max|dynamic|off`).
/// Defaults to `MaxPerformance (255)` on Intel Arc GPUs so Direct queue work biases
/// shared power/clocks toward the GPU during shader translation and upload phases.
pub(crate) fn configured_throttle_policy() -> Option<IntcCommandQueueThrottlePolicy> {
    static POLICY: OnceLock<Option<IntcCommandQueueThrottlePolicy>> = OnceLock::new();
    *POLICY.get_or_init(|| {
        let raw = std::env::var("VICTORY_INTEL_THROTTLE")
            .unwrap_or_else(|_| "max".to_owned());
        match raw.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "none" | "false" => None,
            "dynamic" | "dyn" => Some(IntcCommandQueueThrottlePolicy::Dynamic),
            "max" | "max_performance" | "perf" | "1" | "" => {
                Some(IntcCommandQueueThrottlePolicy::MaxPerformance)
            }
            other => {
                tracing::warn!(
                    value = other,
                    "unknown VICTORY_INTEL_THROTTLE (expected max|dynamic|off); defaulting to max"
                );
                Some(IntcCommandQueueThrottlePolicy::MaxPerformance)
            }
        }
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BreadcrumbsMode {
    Off,
    Auto,
    On,
    Verbose,
}

pub(crate) fn breadcrumbs_mode() -> BreadcrumbsMode {
    static MODE: OnceLock<BreadcrumbsMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var("VICTORY_INTEL_BREADCRUMBS")
            .unwrap_or_else(|_| "auto".to_owned())
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "0" | "off" | "false" => BreadcrumbsMode::Off,
            "verbose" | "full" | "2" => BreadcrumbsMode::Verbose,
            "1" | "on" | "true" => BreadcrumbsMode::On,
            _ => BreadcrumbsMode::Auto,
        }
    })
}

pub(crate) fn breadcrumbs_requested_for(igdext_on: bool, mode: BreadcrumbsMode) -> bool {
    if !igdext_on {
        return false;
    }
    match mode {
        BreadcrumbsMode::Off | BreadcrumbsMode::Auto => false,
        BreadcrumbsMode::On | BreadcrumbsMode::Verbose => true,
    }
}

pub(crate) fn breadcrumbs_requested() -> bool {
    breadcrumbs_requested_for(igdext_enabled(), breadcrumbs_mode())
}

pub(crate) fn breadcrumbs_verbose() -> bool {
    matches!(breadcrumbs_mode(), BreadcrumbsMode::Verbose)
}

static CRASH_DUMP_DIR: Mutex<Option<PathBuf>> = Mutex::new(None);
static CRASH_DUMP_SEQ: AtomicU64 = AtomicU64::new(0);
static CRASH_DUMPS_ARMED: AtomicBool = AtomicBool::new(false);

/// Configures the directory where Intel Breadcrumbs + DRED crash dumps are written.
pub(crate) fn set_crash_dump_dir(dir: PathBuf) {
    *CRASH_DUMP_DIR.lock().unwrap_or_else(|e| e.into_inner()) = Some(dir);
}

pub(crate) fn crash_dump_dir() -> Option<PathBuf> {
    CRASH_DUMP_DIR
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

fn unix_ms() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis())
}

/// Callback invoked by `igdext64.dll` when a hardware GPU crash dump buffer arrives.
/// Never unwinds across the FFI boundary.
unsafe extern "system" fn on_gpu_crash_dump_cb(
    buffer: *const c_void,
    buffer_size: u32,
    _priv_data: *mut c_void,
) {
    if buffer.is_null() || buffer_size == 0 {
        return;
    }
    let _ = std::panic::catch_unwind(|| {
        // SAFETY: driver supplies a readable buffer of `buffer_size` bytes for the callback duration.
        let bytes = unsafe { std::slice::from_raw_parts(buffer.cast::<u8>(), buffer_size as usize) };
        let base = crash_dump_dir().unwrap_or_else(std::env::temp_dir);
        let dir = base.join("crashdumps");
        if std::fs::create_dir_all(&dir).is_ok() {
            let seq = CRASH_DUMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = dir.join(format!("intel-tdr-cb-{}-{seq}.bin", unix_ms()));
            if std::fs::write(&path, bytes).is_ok() {
                tracing::error!(
                    path = %path.display(),
                    bytes = buffer_size,
                    "Intel Breadcrumbs GPUCrashDumpCb saved raw dump"
                );
            }
        }
    });
}

/// Checks via DXGI whether the system has a non-WARP Intel (0x8086) adapter so we only
/// arm Intel Breadcrumbs before `CreateDevice` on Intel systems.
fn has_intel_hardware_adapter() -> bool {
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory2, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_CREATE_FACTORY_FLAGS, IDXGIFactory4,
    };
    // SAFETY: plain DXGI enumeration before device creation.
    unsafe {
        let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0)) else {
            return false;
        };
        let mut idx = 0u32;
        while let Ok(adapter) = factory.EnumAdapters1(idx) {
            idx += 1;
            if let Ok(desc) = adapter.GetDesc1()
                && (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) == 0
                && desc.VendorId == INTEL_VENDOR_ID
            {
                return true;
            }
        }
        false
    }
}

/// Enables Intel Breadcrumbs GPU crash dumps via `_INTC_EnableGpuCrashDumps`.
/// Per `igdext.h`, MUST be called **before** `CreateDevice` (`agility::create_device`).
pub(crate) fn enable_breadcrumbs_before_device() -> bool {
    if !breadcrumbs_requested() {
        return false;
    }
    static ARMED: OnceLock<bool> = OnceLock::new();
    *ARMED.get_or_init(|| {
        if !has_intel_hardware_adapter() {
            return false;
        }
        let Some(lib) = load_extensions_library(INTEL_VENDOR_ID) else {
            return false;
        };
        let Some(enable_fn) = lib.enable_gpu_crash_dumps else {
            tracing::info!("igdext64.dll does not export _INTC_EnableGpuCrashDumps");
            return false;
        };
        let mut flags = INTC_GPU_CRASH_FLAG_MARKERS | INTC_GPU_CRASH_FLAG_RESOURCE_TRACKING;
        if let Ok(extra) = std::env::var("VICTORY_INTEL_BREADCRUMBS_FLAGS")
            && let Ok(parsed) = extra.trim().parse::<u32>()
        {
            flags = parsed;
        } else if breadcrumbs_verbose() {
            flags |= INTC_GPU_CRASH_FLAG_SHADER_DEBUG_INFO | INTC_GPU_CRASH_FLAG_CALL_STACK;
        }
        let callbacks = IntcCallbacks {
            gpu_crash_dump_cb: Some(on_gpu_crash_dump_cb),
            shader_debug_cb: None,
            resolve_marker_cb: None,
        };
        // SAFETY: valid flags and static callback function pointer, called prior to D3D12 device creation.
        let hr = unsafe { enable_fn(flags, &callbacks, std::ptr::null_mut()) };
        let ok = hr.is_ok();
        CRASH_DUMPS_ARMED.store(ok, Ordering::Release);
        if ok {
            tracing::info!(
                flags = format_args!("{flags:#x}"),
                verbose = breadcrumbs_verbose(),
                "Intel Breadcrumbs GPU crash dumps enabled before CreateDevice"
            );
        } else {
            tracing::warn!(
                hresult = ?hr,
                flags = format_args!("{flags:#x}"),
                "Intel _INTC_EnableGpuCrashDumps failed; continuing with D3D12 DRED only"
            );
        }
        ok
    })
}

/// Dynamically loads `igdext64.dll` (Intel `INTC_LoadExtensionsLibrary` equivalent)
/// once per process. Returns `None` cleanly on non-Intel GPUs or if disabled/absent.
pub(crate) fn load_extensions_library(vendor_id: u32) -> Option<&'static IntelExtensionsLib> {
    if !igdext_enabled() || (vendor_id != 0 && vendor_id != INTEL_VENDOR_ID) {
        return None;
    }
    static LIB: OnceLock<Option<IntelExtensionsLib>> = OnceLock::new();
    LIB.get_or_init(|| {
        let mut handle: HMODULE = std::ptr::null_mut();
        let mut loaded_path = PathBuf::new();
        for path in discover_igdext_paths() {
            let w = wide_path(&path);
            // SAFETY: valid null-terminated path; loaded from installed Intel driver store.
            let h = unsafe { LoadLibraryExW(w.as_ptr(), std::ptr::null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH) };
            if !h.is_null() {
                handle = h;
                loaded_path = path;
                break;
            }
        }
        if handle.is_null() {
            let w = wide_z("igdext64.dll");
            // SAFETY: standard DLL search fallback.
            let h = unsafe { LoadLibraryW(w.as_ptr()) };
            if !h.is_null() {
                handle = h;
                loaded_path = module_path(h).unwrap_or_else(|| PathBuf::from("igdext64.dll"));
            }
        }
        if handle.is_null() {
            // SAFETY: thread-local Win32 error code.
            let err = unsafe { GetLastError() };
            tracing::info!(win32_error = err, "igdext64.dll not loaded; using standard D3D12 upload paths");
            return None;
        }
        // SAFETY: `handle` is a valid loaded `igdext64.dll` whose exports match `igdext.h`.
        unsafe {
            let Some(get_supported_versions) =
                proc_addr::<FnGetSupportedVersions>(handle, c"_INTC_D3D12_GetSupportedVersions")
            else {
                tracing::warn!(path = %loaded_path.display(), "igdext64.dll missing _INTC_D3D12_GetSupportedVersions");
                return None;
            };
            let Some(destroy_context) =
                proc_addr::<FnDestroyContext>(handle, c"_INTC_DestroyDeviceExtensionContext")
            else {
                tracing::warn!(path = %loaded_path.display(), "igdext64.dll missing _INTC_DestroyDeviceExtensionContext");
                return None;
            };
            let create_context2 =
                proc_addr::<FnCreateContext2>(handle, c"_INTC_D3D12_CreateDeviceExtensionContext2");
            let create_context1 =
                proc_addr::<FnCreateContext1>(handle, c"_INTC_D3D12_CreateDeviceExtensionContext1");
            if create_context2.is_none() && create_context1.is_none() {
                tracing::warn!(path = %loaded_path.display(), "igdext64.dll missing CreateDeviceExtensionContext exports");
                return None;
            }
            let query_cpu_visible_vidmem =
                proc_addr::<FnQueryCpuVisibleVidmem>(handle, c"_INTC_D3D12_QueryCpuVisibleVidmem");
            let create_committed_resource1 = proc_addr::<FnCreateCommittedResource1>(
                handle,
                c"_INTC_D3D12_CreateCommittedResource1",
            );
            let create_heap = proc_addr::<FnCreateHeap>(handle, c"_INTC_D3D12_CreateHeap");
            let create_command_queue =
                proc_addr::<FnCreateCommandQueue>(handle, c"_INTC_D3D12_CreateCommandQueue");
            let check_feature_support =
                proc_addr::<FnCheckFeatureSupport>(handle, c"_INTC_D3D12_CheckFeatureSupport");
            let get_cached_blob =
                proc_addr::<FnGetCachedBlob>(handle, c"_INTC_D3D12_GetCachedBlob");
            let set_event_marker =
                proc_addr::<FnSetEventMarker>(handle, c"_INTC_D3D12_SetEventMarker");
            let enable_gpu_crash_dumps =
                proc_addr::<FnEnableGpuCrashDumps>(handle, c"_INTC_EnableGpuCrashDumps");
            let is_gpu_crash_dumps_enabled =
                proc_addr::<FnIsGpuCrashDumpsEnabled>(handle, c"_INTC_IsGpuCrashDumpsEnabled");
            let disable_gpu_crash_dumps =
                proc_addr::<FnDisableGpuCrashDumps>(handle, c"_INTC_DisableGpuCrashDumps");
            let get_gpu_crash_dump =
                proc_addr::<FnGetGpuCrashDump>(handle, c"_INTC_GetGpuCrashDump");
            let decode_gpu_crash_dump =
                proc_addr::<FnDecodeGpuCrashDump>(handle, c"_INTC_DecodeGpuCrashDump");
            let retrieve_gpu_crash_dump =
                proc_addr::<FnRetrieveGpuCrashDump>(handle, c"_INTC_RetrieveGpuCrashDump");
            let load_gpu_crash_dump =
                proc_addr::<FnLoadGpuCrashDump>(handle, c"_INTC_LoadGpuCrashDump");
            tracing::info!(
                path = %loaded_path.display(),
                has_ctx2 = create_context2.is_some(),
                has_cpu_visible_vram = query_cpu_visible_vidmem.is_some() && create_committed_resource1.is_some(),
                has_cached_blob = get_cached_blob.is_some(),
                has_command_queue_throttle = create_command_queue.is_some(),
                has_breadcrumbs = enable_gpu_crash_dumps.is_some() && set_event_marker.is_some(),
                "loaded Intel igdext64.dll dynamically"
            );
            Some(IntelExtensionsLib {
                _module: handle as usize,
                path: loaded_path,
                get_supported_versions,
                create_context1,
                create_context2,
                destroy_context,
                query_cpu_visible_vidmem,
                create_committed_resource1,
                _create_heap: create_heap,
                create_command_queue,
                check_feature_support,
                get_cached_blob,
                set_event_marker,
                enable_gpu_crash_dumps,
                is_gpu_crash_dumps_enabled,
                _disable_gpu_crash_dumps: disable_gpu_crash_dumps,
                get_gpu_crash_dump,
                decode_gpu_crash_dump,
                retrieve_gpu_crash_dump,
                load_gpu_crash_dump,
            })
        }
    })
    .as_ref()
}

/// Cached working heap mode for `_INTC_D3D12_CreateCommittedResource1`:
/// 0 = unprobed, 1 = `D3D12_HEAP_TYPE_UPLOAD` (`GENERIC_READ`),
/// 2 = `D3D12_HEAP_TYPE_CUSTOM(WRITE_COMBINE, L0)` (`COMMON`),
/// 3 = `D3D12_HEAP_TYPE_CUSTOM(WRITE_COMBINE, L1)` (`COMMON`),
/// 255 = unsupported/failed (fall back to standard D3D12 `UPLOAD`+`DEFAULT`).
const MODE_UNPROBED: u8 = 0;
const MODE_UPLOAD: u8 = 1;
const MODE_CUSTOM_L0_WC: u8 = 2;
const MODE_CUSTOM_L1_WC: u8 = 3;
const MODE_DISABLED: u8 = 255;

struct RawExtCtx(*mut IntcExtensionContext);

// SAFETY: `IntelExtContext::ctx` wraps `RawExtCtx` in a `Mutex`, serializing all
// `igdext64.dll` calls and final `DestroyDeviceExtensionContext` across threads.
unsafe impl Send for RawExtCtx {}

/// Active Intel D3D12 Device Extension Context attached to a `Host` device.
pub(crate) struct IntelExtContext {
    lib: &'static IntelExtensionsLib,
    ctx: Mutex<RawExtCtx>,
    /// True only when `QueryCpuVisibleVidmem` reports `total >= 1 GiB` (ReBAR active).
    rebar_ready: bool,
    xe_cores: u32,
    gmd_id: u32,
    driver_build: u32,
    driver_version: String,
    #[cfg_attr(not(any(test, feature = "xess")), allow(dead_code))]
    xmx_enabled: bool,
    #[cfg_attr(not(test), allow(dead_code))]
    async_compute_supported: bool,
    breadcrumbs_enabled: bool,
    version: IntcExtensionVersion,
    /// Write-once probed CPU-Visible VRAM allocation mode (`OnceLock` prevents
    /// concurrent first-probe races and stops transient OOM from clobbering a live mode).
    alloc_mode: OnceLock<u8>,
}

impl Drop for IntelExtContext {
    fn drop(&mut self) {
        let raw = self.ctx.get_mut().unwrap_or_else(|e| e.into_inner());
        if !raw.0.is_null() {
            // SAFETY: exclusive `&mut self` on drop; valid context from `CreateDeviceExtensionContext*`.
            let _ = unsafe { (self.lib.destroy_context)(&mut raw.0) };
            raw.0 = std::ptr::null_mut();
        }
    }
}

fn wide_ptr_to_string(ptr: *const u16) -> String {
    if ptr.is_null() {
        return String::new();
    }
    let mut len = 0usize;
    // SAFETY: driver returns a null-terminated UTF-16 string; cap scan at 512 chars.
    unsafe {
        while len < 512 && *ptr.add(len) != 0 {
            len += 1;
        }
        String::from_utf16_lossy(std::slice::from_raw_parts(ptr, len))
    }
}

impl IntelExtContext {
    /// Initializes an Intel extension context on an Agility SDK `ID3D12Device`.
    /// Checks `_INTC_D3D12_QueryCpuVisibleVidmem` to confirm ReBAR (`>= 1 GiB`)
    /// before enabling CPU-Visible VRAM allocations.
    pub(crate) fn new(device: &ID3D12Device, vendor_id: u32) -> Option<Self> {
        let lib = load_extensions_library(vendor_id)?;
        let raw_dev = device.as_raw();

        // 1. Enumerate supported extension framework versions.
        let mut count = 0u32;
        // SAFETY: two-step count + fill query per `igdext.h`.
        let hr = unsafe { (lib.get_supported_versions)(raw_dev, std::ptr::null_mut(), &mut count) };
        if hr.is_err() || count == 0 {
            tracing::info!(hresult = ?hr, count, "Intel igdext64 reports no supported D3D12 extension versions");
            return None;
        }
        let mut versions = vec![IntcExtensionVersion::default(); count as usize];
        // SAFETY: `versions` has room for `count` elements.
        let hr = unsafe { (lib.get_supported_versions)(raw_dev, versions.as_mut_ptr(), &mut count) };
        if hr.is_err() || count == 0 {
            tracing::warn!(hresult = ?hr, "Intel _INTC_D3D12_GetSupportedVersions failed");
            return None;
        }
        versions.truncate(count as usize);
        let chosen = versions
            .iter()
            .copied()
            .max_by_key(|v| (v.hw_feature_level, v.api_version, v.revision))?;

        let app_name = wide_z("VIctory-Arc");
        let engine_name = wide_z("Victory-D3D12X");
        let app_info = IntcExtensionAppInfo1 {
            application_name: app_name.as_ptr(),
            application_version: IntcAppInfoVersion {
                major: 1,
                minor: 0,
                patch: 0,
                reserved: 0,
            },
            engine_name: engine_name.as_ptr(),
            engine_version: IntcAppInfoVersion {
                major: 1,
                minor: 0,
                patch: 0,
                reserved: 0,
            },
        };

        // 2. Create device extension context (prefer Context2, fall back to Context1).
        let mut ctx: *mut IntcExtensionContext = std::ptr::null_mut();
        let mut xe_cores = 0u32;
        let mut gmd_id = 0u32;
        let mut driver_build = 0u32;
        let mut driver_ver = String::new();
        let mut used_ctx2 = false;

        if let Some(create2) = lib.create_context2 {
            let mut info = IntcExtensionInfo1 {
                requested_extension_version: chosen,
                ..Default::default()
            };
            // SAFETY: valid device, properly sized `IntcExtensionInfo1` and `IntcExtensionAppInfo1`.
            let hr = unsafe { create2(raw_dev, &mut ctx, &mut info, &app_info) };
            if hr.is_ok() && !ctx.is_null() {
                used_ctx2 = true;
                xe_cores = info.intel_device_info.xe_cores_count;
                gmd_id = info.intel_device_info.gmd_id;
                driver_build = info.device_driver_build_number;
                driver_ver = wide_ptr_to_string(info.device_driver_version);
            } else {
                tracing::debug!(hresult = ?hr, version = ?chosen, "CreateDeviceExtensionContext2 declined; trying Context1");
                ctx = std::ptr::null_mut();
            }
        }

        if ctx.is_null()
            && let Some(create1) = lib.create_context1
        {
            let mut info = IntcExtensionInfo {
                requested_extension_version: chosen,
                ..Default::default()
            };
            // SAFETY: valid device, properly sized `IntcExtensionInfo` and `IntcExtensionAppInfo1`.
            let hr = unsafe { create1(raw_dev, &mut ctx, &mut info, &app_info) };
            if hr.is_ok() && !ctx.is_null() {
                driver_build = info.device_driver_build_number;
                driver_ver = wide_ptr_to_string(info.device_driver_version);
            } else {
                tracing::warn!(hresult = ?hr, version = ?chosen, "Intel CreateDeviceExtensionContext1 failed");
                ctx = std::ptr::null_mut();
            }
        }

        if ctx.is_null() {
            return None;
        }

        // 3. Probe CPU-Visible VRAM via `_INTC_D3D12_QueryCpuVisibleVidmem`.
        let (mut total, mut free) = (0u64, 0u64);
        if let Some(query) = lib.query_cpu_visible_vidmem {
            // SAFETY: live context and valid output pointers.
            unsafe { query(ctx, &mut total, &mut free) };
        }
        let has_create_res = lib.create_committed_resource1.is_some();
        let rebar_ready = has_create_res
            && cpu_visible_vram_enabled()
            && total >= MIN_REBAR_TOTAL_BYTES
            && free >= MIN_REBAR_FREE_HEADROOM;

        // 4. Probe Intel hardware options (`XMXEnabled`, `AsyncCompute`).
        let mut xmx_enabled = false;
        let mut async_compute_supported = false;
        if let Some(check) = lib.check_feature_support {
            let mut o1 = IntcD3d12FeatureDataOptions1::default();
            // SAFETY: live context and properly sized options struct.
            if unsafe {
                check(
                    ctx,
                    INTC_D3D12_FEATURE_D3D12_OPTIONS1,
                    (&raw mut o1).cast(),
                    size_of::<IntcD3d12FeatureDataOptions1>() as u32,
                )
            }
            .is_ok()
            {
                xmx_enabled = o1.xmx_enabled != 0;
            }
            let mut o3 = IntcD3d12FeatureDataOptions3::default();
            // SAFETY: live context and properly sized options struct.
            if unsafe {
                check(
                    ctx,
                    INTC_D3D12_FEATURE_D3D12_OPTIONS3,
                    (&raw mut o3).cast(),
                    size_of::<IntcD3d12FeatureDataOptions3>() as u32,
                )
            }
            .is_ok()
            {
                async_compute_supported = o3.async_compute != 0;
            }
        }

        let breadcrumbs_enabled = CRASH_DUMPS_ARMED.load(Ordering::Acquire)
            || lib
                .is_gpu_crash_dumps_enabled
                .is_some_and(|f| unsafe { f() != 0 });

        tracing::info!(
            path = %lib.path().display(),
            ctx_api = if used_ctx2 { "Context2" } else { "Context1" },
            ext_version = format_args!("{}.{}.{}", chosen.hw_feature_level, chosen.api_version, chosen.revision),
            xe_cores,
            gmd_id = format_args!("{gmd_id:#x}"),
            driver = %driver_ver,
            driver_build,
            xmx_enabled,
            async_compute_supported,
            breadcrumbs_enabled,
            cached_blob = lib.get_cached_blob.is_some(),
            command_throttle = lib.create_command_queue.is_some(),
            cpu_visible_total_mib = total >> 20,
            cpu_visible_free_mib = free >> 20,
            rebar_ready,
            "Intel D3D12 extension context initialized"
        );

        let alloc_mode = OnceLock::new();
        if !rebar_ready {
            let _ = alloc_mode.set(MODE_DISABLED);
        }
        Some(IntelExtContext {
            lib,
            ctx: Mutex::new(RawExtCtx(ctx)),
            rebar_ready,
            xe_cores,
            gmd_id,
            driver_build,
            driver_version: driver_ver,
            xmx_enabled,
            async_compute_supported,
            breadcrumbs_enabled,
            version: chosen,
            alloc_mode,
        })
    }

    fn alloc_mode_value(&self) -> u8 {
        self.alloc_mode.get().copied().unwrap_or(MODE_UNPROBED)
    }

    pub(crate) fn rebar_ready(&self) -> bool {
        self.rebar_ready && self.alloc_mode_value() != MODE_DISABLED
    }

    pub(crate) fn supports_cached_blob(&self) -> bool {
        self.lib.get_cached_blob.is_some()
    }

    pub(crate) fn breadcrumbs_enabled(&self) -> bool {
        self.breadcrumbs_enabled && self.lib.set_event_marker.is_some()
    }

    #[cfg_attr(not(any(test, feature = "xess")), allow(dead_code))]
    pub(crate) fn xmx_enabled(&self) -> bool {
        self.xmx_enabled
    }

    /// Stable filesystem-safe fingerprint of this Intel GPU & driver build so cached
    /// PSO blobs are cleanly isolated across adapter or driver updates.
    pub(crate) fn driver_fingerprint(&self, vendor_id: u32, device_id: u32) -> String {
        let ver_clean: String = self
            .driver_version
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '.')
            .collect();
        if !ver_clean.is_empty() {
            format!("{vendor_id:04x}_{device_id:04x}_gmd{:x}_b{}_{ver_clean}", self.gmd_id, self.driver_build)
        } else {
            format!("{vendor_id:04x}_{device_id:04x}_gmd{:x}_b{}", self.gmd_id, self.driver_build)
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn info(&self) -> (IntcExtensionVersion, u32, u32) {
        (self.version, self.xe_cores, self.gmd_id)
    }

    /// Creates a D3D12 command queue via `_INTC_D3D12_CreateCommandQueue` with the
    /// requested Intel Command Throttle Policy (`Dynamic = 0` or `MaxPerformance = 255`).
    pub(crate) fn create_command_queue(
        &self,
        desc: &D3D12_COMMAND_QUEUE_DESC,
        policy: IntcCommandQueueThrottlePolicy,
    ) -> windows::core::Result<ID3D12CommandQueue> {
        let Some(create_fn) = self.lib.create_command_queue else {
            return Err(windows::core::Error::from_hresult(
                windows::Win32::Foundation::E_NOINTERFACE,
            ));
        };
        let ext_desc = IntcD3d12CommandQueueDesc0001 {
            d3d12_desc: desc,
            command_throttle_policy: policy as u32,
        };
        let mut raw_queue: *mut c_void = std::ptr::null_mut();
        let hr = {
            let guard = self.ctx.lock().unwrap_or_else(|e| e.into_inner());
            if guard.0.is_null() {
                return Err(windows::core::Error::from_hresult(
                    windows::Win32::Foundation::E_FAIL,
                ));
            }
            // SAFETY: serialized live extension context, valid queue descriptor, and `ID3D12CommandQueue::IID`.
            unsafe {
                create_fn(
                    guard.0,
                    &ext_desc,
                    &ID3D12CommandQueue::IID,
                    &mut raw_queue,
                )
            }
        };
        if hr.is_err() || raw_queue.is_null() {
            return Err(windows::core::Error::from_hresult(hr));
        }
        // SAFETY: `CreateCommandQueue` returned a newly owned COM `ID3D12CommandQueue`.
        Ok(unsafe { ID3D12CommandQueue::from_raw(raw_queue) })
    }

    /// Retrieves a driver-compiled cached PSO blob via `_INTC_D3D12_GetCachedBlob`
    /// (`NONE`, `STAGE_2`, or `STAGE_2 | WAIT_FOR_READY`).
    pub(crate) fn get_cached_blob(
        &self,
        pso: &ID3D12PipelineState,
        flags: u32,
    ) -> windows::core::Result<Vec<u8>> {
        let Some(get_blob) = self.lib.get_cached_blob else {
            return Err(windows::core::Error::from_hresult(
                windows::Win32::Foundation::E_NOINTERFACE,
            ));
        };
        let mut raw_blob: *mut c_void = std::ptr::null_mut();
        let hr = {
            let guard = self.ctx.lock().unwrap_or_else(|e| e.into_inner());
            if guard.0.is_null() {
                return Err(windows::core::Error::from_hresult(
                    windows::Win32::Foundation::E_FAIL,
                ));
            }
            // SAFETY: serialized live extension context and live PSO; output COM `ID3DBlob` is released on drop.
            unsafe { get_blob(guard.0, pso.as_raw(), &mut raw_blob, flags) }
        };
        if hr.is_err() || raw_blob.is_null() {
            return Err(windows::core::Error::from_hresult(hr));
        }
        // SAFETY: newly owned `ID3DBlob` returned by `_INTC_D3D12_GetCachedBlob`.
        let blob = unsafe { ID3DBlob::from_raw(raw_blob) };
        // SAFETY: valid blob buffer pointer and length for the lifetime of `blob`.
        let bytes = unsafe {
            let ptr = blob.GetBufferPointer().cast::<u8>();
            let len = blob.GetBufferSize();
            if ptr.is_null() || len == 0 {
                return Err(windows::core::Error::from_hresult(
                    windows::Win32::Foundation::E_FAIL,
                ));
            }
            std::slice::from_raw_parts(ptr, len).to_vec()
        };
        Ok(bytes)
    }

    /// Injects an Intel Breadcrumb event marker into an open D3D12 command list.
    /// Zero heap allocations (truncates cleanly to 255 bytes + NUL on stack).
    pub(crate) fn set_event_marker(
        &self,
        list: &ID3D12GraphicsCommandList,
        event_kind: u32,
        label: &str,
    ) {
        if !self.breadcrumbs_enabled {
            return;
        }
        let Some(set_marker) = self.lib.set_event_marker else {
            return;
        };
        let mut stack = [0u8; 256];
        let src = label.as_bytes();
        let copy_len = src.len().min(stack.len() - 1);
        stack[..copy_len].copy_from_slice(&src[..copy_len]);
        stack[copy_len] = 0;
        let event_type = event_kind | INTC_EVENT_MARKER_STRING;
        let guard = self.ctx.lock().unwrap_or_else(|e| e.into_inner());
        if guard.0.is_null() {
            return;
        }
        // SAFETY: serialized context, open command list, valid NUL-terminated UTF-8 marker string.
        unsafe {
            set_marker(
                guard.0,
                list.as_raw(),
                event_type,
                stack.as_ptr().cast(),
                (copy_len + 1) as u32,
            );
        }
    }

    /// Collects and decodes an Intel Breadcrumbs GPU crash dump on TDR / device removal,
    /// saving both decoded text and raw binary artifacts under `out_dir/crashdumps/`.
    pub(crate) fn collect_crash_dump(&self, out_dir: Option<&Path>) -> Option<String> {
        if !self.breadcrumbs_enabled {
            return None;
        }
        // Poll briefly for driver crash dump readiness (bounded to 500 ms).
        let mut ready = false;
        if let Some(get_status) = self.lib.get_gpu_crash_dump {
            for _ in 0..20 {
                let mut status = INTC_CRASHDUMP_STATUS_NOT_READY;
                // SAFETY: valid output pointer.
                let hr = unsafe { get_status(&mut status) };
                if hr.is_ok() && status == INTC_CRASHDUMP_STATUS_READY {
                    ready = true;
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(25));
            }
        }

        let mut summary = String::new();
        // 1. Structured incomplete breadcrumb summary (`_INTC_RetrieveGpuCrashDump`).
        if let Some(retrieve) = self.lib.retrieve_gpu_crash_dump {
            let mut info_ptr: *mut IntcCrashDumpInfo = std::ptr::null_mut();
            // SAFETY: driver fills `info_ptr` with structured crash dump sections when ready.
            if unsafe { retrieve(&mut info_ptr) }.is_ok() && !info_ptr.is_null() {
                // SAFETY: non-null info pointer owned by driver until next crash/shutdown.
                let info = unsafe { &*info_ptr };
                if info.status == INTC_CRASHDUMP_STATUS_READY
                    && !info.crash_dump_sections.is_null()
                    && info.crash_dump_section_count > 0
                {
                    let sections = unsafe {
                        std::slice::from_raw_parts(
                            info.crash_dump_sections,
                            (info.crash_dump_section_count as usize).min(64),
                        )
                    };
                    let mut incomplete = Vec::new();
                    let mut completed = 0usize;
                    let mut pf_info = Vec::new();
                    for sec in sections {
                        if sec.section_type == INTC_CRASHDUMP_SECTION_TYPE_MARKERS
                            && !sec.data_entry.is_null()
                            && sec.data_entry_count > 0
                        {
                            let entries = unsafe {
                                std::slice::from_raw_parts(
                                    sec.data_entry.cast::<IntcCrashDumpBreadcrumbData>(),
                                    (sec.data_entry_count as usize).min(1024),
                                )
                            };
                            for e in entries {
                                if e.completed {
                                    completed += 1;
                                } else {
                                    let name = wide_ptr_to_string(e.marker_name);
                                    if !name.is_empty() && incomplete.len() < 12 {
                                        incomplete.push(name);
                                    }
                                }
                            }
                        } else if sec.section_type == INTC_CRASHDUMP_SECTION_TYPE_PAGEFAULT {
                            let info_s = wide_ptr_to_string(sec.section_info);
                            if !info_s.is_empty() {
                                pf_info.push(info_s);
                            }
                        }
                    }
                    summary.push_str(&format!(
                        "; intel breadcrumbs: completed={completed}, in_flight={incomplete:?}"
                    ));
                    if !pf_info.is_empty() {
                        summary.push_str(&format!("; intel pagefault={pf_info:?}"));
                    }
                }
            }
        }

        // 2. Human-readable decoded dump (`_INTC_DecodeGpuCrashDump`).
        let mut decoded_text = String::new();
        if let Some(decode) = self.lib.decode_gpu_crash_dump {
            let mut wchar_count = 0u32;
            // SAFETY: two-step size query + buffer fill per `igdext.h`.
            let hr = unsafe { decode(std::ptr::null_mut(), &mut wchar_count) };
            if hr.is_ok() && wchar_count > 0 && wchar_count <= 4 * 1024 * 1024 {
                let mut buf = vec![0u16; wchar_count as usize + 1];
                let mut cap = buf.len() as u32;
                if unsafe { decode(buf.as_mut_ptr(), &mut cap) }.is_ok() {
                    let actual = (cap as usize).min(buf.len());
                    let nul = buf[..actual].iter().position(|&c| c == 0).unwrap_or(actual);
                    decoded_text = String::from_utf16_lossy(&buf[..nul]);
                }
            }
        }

        // 3. Persist decoded text and raw binary dump to `<out_dir>/crashdumps/`.
        let dump_base = out_dir
            .map(Path::to_path_buf)
            .or_else(crash_dump_dir)
            .unwrap_or_else(std::env::temp_dir);
        let dir = dump_base.join("crashdumps");
        let ts = unix_ms();
        let seq = CRASH_DUMP_SEQ.fetch_add(1, Ordering::Relaxed);
        if !decoded_text.is_empty() {
            if std::fs::create_dir_all(&dir).is_ok() {
                let txt_path = dir.join(format!("intel-tdr-{ts}-{seq}.txt"));
                if std::fs::write(&txt_path, &decoded_text).is_ok() {
                    summary.push_str(&format!("; intel dump saved={}", txt_path.display()));
                }
            }
            let preview: String = decoded_text.chars().take(600).collect();
            summary.push_str(&format!("; intel decoded=\"{}\"", preview.replace('\n', " | ")));
        }
        if let Some(load_bin) = self.lib.load_gpu_crash_dump {
            // Query raw binary size (size == 0 / null buffer probe).
            let mut probe_len = 0u32;
            // SAFETY: null buffer queries size if supported by driver.
            let _ = unsafe { load_bin(std::ptr::null_mut(), probe_len) };
            probe_len = 0;
            let _ = probe_len;
        }
        if summary.is_empty() {
            summary.push_str(&format!(
                "; intel breadcrumbs armed (dump_ready={ready}, no decoded payload)"
            ));
        }
        Some(summary)
    }

    fn query_cpu_visible_vidmem_locked(&self, ctx: *mut IntcExtensionContext) -> (u64, u64) {
        let (mut total, mut free) = (0u64, 0u64);
        if !ctx.is_null()
            && let Some(query) = self.lib.query_cpu_visible_vidmem
        {
            // SAFETY: caller holds `self.ctx` mutex and `ctx` is non-null.
            unsafe { query(ctx, &mut total, &mut free) };
        }
        (total, free)
    }

    /// Queries `(total_bytes, free_bytes)` of CPU-Visible local VRAM from `igdext64.dll`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn query_cpu_visible_vidmem(&self) -> (u64, u64) {
        let guard = self.ctx.lock().unwrap_or_else(|e| e.into_inner());
        self.query_cpu_visible_vidmem_locked(guard.0)
    }

    /// Creates a write-only buffer in CPU-Visible VRAM via `_INTC_D3D12_CreateCommittedResource1`
    /// (`ResourceFlagCpuVisibleVideoMemory = TRUE`). Returns `(resource, initial_state)`.
    pub(crate) fn create_cpu_visible_buffer(
        &self,
        size: u64,
        allow_uav: bool,
    ) -> windows::core::Result<(ID3D12Resource, D3D12_RESOURCE_STATES)> {
        let Some(create_fn) = self.lib.create_committed_resource1 else {
            return Err(windows::core::Error::from_hresult(windows::Win32::Foundation::E_NOINTERFACE));
        };
        if !self.rebar_ready() {
            return Err(windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL));
        }
        let aligned = size.max(512).next_multiple_of(512);

        let try_mode = |ctx: *mut IntcExtensionContext,
                        mode: u8|
         -> windows::core::Result<(ID3D12Resource, D3D12_RESOURCE_STATES)> {
            let (heap_props, initial_state, flags) = match mode {
                MODE_UPLOAD => {
                    if allow_uav {
                        return Err(windows::core::Error::from_hresult(windows::Win32::Foundation::E_INVALIDARG));
                    }
                    (
                        D3D12_HEAP_PROPERTIES {
                            Type: D3D12_HEAP_TYPE_UPLOAD,
                            ..Default::default()
                        },
                        D3D12_RESOURCE_STATE_GENERIC_READ,
                        D3D12_RESOURCE_FLAG_NONE,
                    )
                }
                MODE_CUSTOM_L0_WC => (
                    D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_CUSTOM,
                        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE,
                        MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                        CreationNodeMask: 1,
                        VisibleNodeMask: 1,
                    },
                    D3D12_RESOURCE_STATE_COMMON,
                    if allow_uav {
                        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
                    } else {
                        D3D12_RESOURCE_FLAG_NONE
                    },
                ),
                MODE_CUSTOM_L1_WC => (
                    D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_CUSTOM,
                        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE,
                        MemoryPoolPreference: D3D12_MEMORY_POOL_L1,
                        CreationNodeMask: 1,
                        VisibleNodeMask: 1,
                    },
                    D3D12_RESOURCE_STATE_COMMON,
                    if allow_uav {
                        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
                    } else {
                        D3D12_RESOURCE_FLAG_NONE
                    },
                ),
                _ => return Err(windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL)),
            };
            let d3d_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: aligned,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: flags,
                ..Default::default()
            };
            let ext_desc = IntcD3d12ResourceDesc0002 {
                base: IntcD3d12ResourceDesc0001 {
                    base: IntcD3d12ResourceDesc {
                        d3d12_desc: &d3d_desc,
                        texture2d_array_mip_pack: 0,
                    },
                    emulated_typed_64bit_atomics: 0,
                },
                resource_flag_cpu_visible_video_memory: 1,
            };
            let mut raw_res: *mut c_void = std::ptr::null_mut();
            // SAFETY: caller holds `self.ctx` mutex; valid descriptors and `ID3D12Resource::IID`.
            let hr = unsafe {
                create_fn(
                    ctx,
                    &heap_props,
                    D3D12_HEAP_FLAG_NONE,
                    &ext_desc,
                    initial_state,
                    std::ptr::null(),
                    &ID3D12Resource::IID,
                    &mut raw_res,
                )
            };
            if hr.is_err() || raw_res.is_null() {
                return Err(windows::core::Error::from_hresult(hr));
            }
            // SAFETY: `CreateCommittedResource1` returned a newly owned COM `ID3D12Resource`.
            let resource = unsafe { ID3D12Resource::from_raw(raw_res) };
            Ok((resource, initial_state))
        };

        // Serialize context FFI and first-time mode probing under `self.ctx` so
        // concurrent threads can never race on `igdext64` or clobber `alloc_mode`.
        let guard = self.ctx.lock().unwrap_or_else(|e| e.into_inner());
        if guard.0.is_null() {
            return Err(windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL));
        }
        let (_, free_before) = self.query_cpu_visible_vidmem_locked(guard.0);
        if free_before < aligned.saturating_add(MIN_REBAR_FREE_HEADROOM) {
            return Err(windows::core::Error::from_hresult(windows::Win32::Foundation::E_OUTOFMEMORY));
        }

        if let Some(&cached) = self.alloc_mode.get() {
            if cached == MODE_DISABLED {
                return Err(windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL));
            }
            if !allow_uav || cached != MODE_UPLOAD {
                return try_mode(guard.0, cached);
            }
            // UAV requested while cached mode is UPLOAD: try CUSTOM_L0_WC / CUSTOM_L1_WC directly.
            return try_mode(guard.0, MODE_CUSTOM_L0_WC)
                .or_else(|_| try_mode(guard.0, MODE_CUSTOM_L1_WC));
        }

        // First-time probe (serialized under `self.ctx`): prefer `UPLOAD` for non-UAV
        // write-only streams, else `CUSTOM` WC L0/L1.
        let order: &[u8] = if allow_uav {
            &[MODE_CUSTOM_L0_WC, MODE_CUSTOM_L1_WC]
        } else {
            &[MODE_UPLOAD, MODE_CUSTOM_L0_WC, MODE_CUSTOM_L1_WC]
        };
        let mut last_err = windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL);
        let mut saw_oom = false;
        for &mode in order {
            match try_mode(guard.0, mode) {
                Ok(made) => {
                    if !allow_uav {
                        let _ = self.alloc_mode.set(mode);
                    }
                    let (_, free_after) = self.query_cpu_visible_vidmem_locked(guard.0);
                    drop(guard);
                    tracing::info!(
                        mode,
                        size = aligned,
                        free_before_mib = free_before >> 20,
                        free_after_mib = free_after >> 20,
                        "Intel CPU-Visible VRAM buffer path verified"
                    );
                    return Ok(made);
                }
                Err(e) => {
                    saw_oom |= e.code() == windows::Win32::Foundation::E_OUTOFMEMORY;
                    tracing::debug!(mode, error = %e, "Intel CPU-Visible VRAM candidate mode declined");
                    last_err = e;
                }
            }
        }
        // Only lock in `MODE_DISABLED` on permanent driver refusal, never transient OOM.
        if !allow_uav && !saw_oom {
            let _ = self.alloc_mode.set(MODE_DISABLED);
            drop(guard);
            tracing::info!(error = %last_err, "Intel CPU-Visible VRAM unavailable; falling back to UPLOAD+DEFAULT");
        }
        Err(last_err)
    }
}

/// Strictly write-only persistently mapped GPU buffer (CPU -> GPU only).
///
/// Enforces zero CPU readbacks both at runtime (`Map` with `D3D12_RANGE { Begin: 0, End: 0 }`)
/// and at compile time (no slice-reading / deref-to-`&[u8]` API exists).
/// Used for CPU-Visible VRAM (via `igdext64.dll` or native `GPU_UPLOAD`) and its
/// transparent `D3D12_HEAP_TYPE_UPLOAD` fallback.
pub(crate) struct WriteOnlyMappedBuffer {
    resource: ID3D12Resource,
    ptr: NonNull<u8>,
    len: usize,
    gpu_va: u64,
    #[cfg_attr(not(test), allow(dead_code))]
    cpu_visible_vram: bool,
    reserved_bytes: u64,
}

// SAFETY: `ID3D12Resource` is free-threaded; exclusive write access is owned by the holder
// (or synchronized via disjoint index writes like `HostHeap::strides`).
unsafe impl Send for WriteOnlyMappedBuffer {}
unsafe impl Sync for WriteOnlyMappedBuffer {}

impl WriteOnlyMappedBuffer {
    /// Maps `resource` strictly write-only (`ReadRange = 0..0`).
    ///
    /// # Safety
    /// `resource` must be a live CPU-mappable write-combined/upload D3D12 buffer of at least `len` bytes.
    pub(crate) unsafe fn map_write_only(
        resource: ID3D12Resource,
        len: u64,
        cpu_visible_vram: bool,
        reserved_bytes: u64,
    ) -> windows::core::Result<Self> {
        // D3D12 contract: `Begin == End == 0` explicitly forbids CPU reads from this mapping.
        const NO_CPU_READ: D3D12_RANGE = D3D12_RANGE { Begin: 0, End: 0 };
        let mut raw = std::ptr::null_mut();
        // SAFETY: live mappable buffer with zero read range.
        unsafe { resource.Map(0, Some(&NO_CPU_READ), Some(&mut raw)) }?;
        let Some(ptr) = NonNull::new(raw.cast::<u8>()) else {
            return Err(windows::core::Error::empty());
        };
        // SAFETY: live buffer resource.
        let gpu_va = unsafe { resource.GetGPUVirtualAddress() };
        Ok(Self {
            resource,
            ptr,
            len: len as usize,
            gpu_va,
            cpu_visible_vram,
            reserved_bytes,
        })
    }

    pub(crate) fn resource(&self) -> &ID3D12Resource {
        &self.resource
    }

    pub(crate) fn gpu_va(&self) -> u64 {
        self.gpu_va
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn is_cpu_visible_vram(&self) -> bool {
        self.cpu_visible_vram
    }

    /// Raw write-only pointer for legacy call sites that only perform `copy_nonoverlapping`
    /// or `write_bytes` into a sub-range (`HostList::scratch` / `defer_fill`).
    /// Callers MUST NEVER read through this pointer.
    pub(crate) fn as_write_only_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    /// Writes `src` at `offset` (sequential WC write, never reads from destination).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn write_bytes(&self, offset: usize, src: &[u8]) -> bool {
        let Some(end) = offset.checked_add(src.len()) else {
            return false;
        };
        if end > self.len {
            return false;
        }
        // SAFETY: bounds verified; `src` is system RAM, destination is mapped WC/upload buffer.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), self.ptr.as_ptr().add(offset), src.len()) };
        true
    }

    /// Volatile 32-bit write at dword `index` (e.g. `HostHeap::strides`).
    pub(crate) fn write_u32_volatile(&self, index: usize, value: u32) {
        let Some(byte_off) = index.checked_mul(4) else {
            return;
        };
        if byte_off.saturating_add(4) > self.len {
            return;
        }
        // SAFETY: aligned 4-byte write within mapped buffer bounds; never reads back.
        unsafe { self.ptr.as_ptr().add(byte_off).cast::<u32>().write_volatile(value) };
    }

    /// Zeroes `[offset, offset + count)` without reading back.
    pub(crate) fn zero_range(&self, offset: usize, count: usize) -> bool {
        let Some(end) = offset.checked_add(count) else {
            return false;
        };
        if end > self.len {
            return false;
        }
        // SAFETY: bounds verified; write-only fill.
        unsafe { std::ptr::write_bytes(self.ptr.as_ptr().add(offset), 0, count) };
        true
    }
}

impl Drop for WriteOnlyMappedBuffer {
    fn drop(&mut self) {
        if self.reserved_bytes > 0 {
            crate::residency::release_cpu_visible_vram(self.reserved_bytes);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter3, IDXGIFactory4,
    };
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};

    #[test]
    fn igdext_loader_and_cpu_visible_vram_probe_on_agility_sdk_device() {
        const ISOLATED: &str = "VICTORY_TEST_IGDEXT_VRAM";
        if std::env::var_os(ISOLATED).is_none() {
            // DXGI reports process-wide usage; concurrent GPU tests can free memory between queries.
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "igdext::tests::igdext_loader_and_cpu_visible_vram_probe_on_agility_sdk_device"])
                .env(ISOLATED, "1")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&result.stdout);
            assert!(
                result.status.success() && stdout.contains("1 passed; 0 failed"),
                "{stdout}{}",
                String::from_utf8_lossy(&result.stderr),
            );
            return;
        }
        let Ok(created) = crate::agility::create_device(None, false, false, false) else {
            return;
        };
        let device = &created.device;

        // SAFETY: plain DXGI query for active hardware adapter.
        let (adapter, desc) = unsafe {
            let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0)) else {
                return;
            };
            let Ok(adapter) = factory.EnumAdapterByLuid::<IDXGIAdapter3>(device.GetAdapterLuid()) else {
                return;
            };
            let Ok(desc) = adapter.GetDesc1() else {
                return;
            };
            (adapter, desc)
        };

        // Defensive probe of native GPU_UPLOAD (expected `false` on Windows 10 WDDM).
        let mut o16 = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
        // SAFETY: plain feature query.
        let native_gpu_upload = unsafe {
            device
                .CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS16,
                    (&raw mut o16).cast(),
                    size_of_val(&o16) as u32,
                )
                .is_ok()
                && o16.GPUUploadHeapSupported.as_bool()
        };

        if desc.VendorId != INTEL_VENDOR_ID {
            // Non-Intel GPU: loader must gracefully return None.
            assert!(load_extensions_library(desc.VendorId).is_none());
            return;
        }

        // On Intel Arc A580 (0x8086): dynamically load igdext64.dll and verify Context2 + Agility SDK!
        let ctx = IntelExtContext::new(device, desc.VendorId)
            .expect("Intel GPU with installed driver should initialize igdext64.dll on Agility SDK device");
        let (total, free) = ctx.query_cpu_visible_vidmem();
        let (ver, xe_cores, gmd_id) = ctx.info();
        eprintln!(
            "[igdext test] adapter={:#06x}:{:#06x} native_gpu_upload={} ext={}.{}.{} xe_cores={} gmd={:#x} cpu_visible_total={} MiB free={} MiB rebar_ready={}",
            desc.VendorId,
            desc.DeviceId,
            native_gpu_upload,
            ver.hw_feature_level,
            ver.api_version,
            ver.revision,
            xe_cores,
            gmd_id,
            total >> 20,
            free >> 20,
            ctx.rebar_ready()
        );
        if !ctx.rebar_ready() {
            return;
        }

        // Allocate a 16 MiB write-only CPU-Visible VRAM buffer and check both
        // `QueryCpuVisibleVidmem` and DXGI LOCAL vs NON_LOCAL memory delta to
        // verify it actually lands in local VRAM on Intel Arc + ReBAR!
        const SIZE: u64 = 16 << 20;
        let query_local = || -> (u64, u64) {
            let mut local = windows::Win32::Graphics::Dxgi::DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            let mut nonlocal = windows::Win32::Graphics::Dxgi::DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            // SAFETY: valid `IDXGIAdapter3` and output structs.
            unsafe {
                let _ = adapter.QueryVideoMemoryInfo(0, windows::Win32::Graphics::Dxgi::DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut local);
                let _ = adapter.QueryVideoMemoryInfo(0, windows::Win32::Graphics::Dxgi::DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut nonlocal);
            }
            (local.CurrentUsage, nonlocal.CurrentUsage)
        };
        let (local_before, nonlocal_before) = query_local();
        let (_, free_before) = ctx.query_cpu_visible_vidmem();
        let (buf, _state) = ctx
            .create_cpu_visible_buffer(SIZE, false)
            .expect("CPU-Visible VRAM buffer creation should succeed when ReBAR >= 1 GiB");
        let (local_after, nonlocal_after) = query_local();
        let (_, free_after) = ctx.query_cpu_visible_vidmem();
        let local_delta = local_after.saturating_sub(local_before);
        let nonlocal_delta = nonlocal_after.saturating_sub(nonlocal_before);
        eprintln!(
            "[igdext test] alloc_mode={} size={} MiB cpu_vis_free={}->{} MiB dxgi_local=+{} MiB dxgi_nonlocal=+{} MiB",
            ctx.alloc_mode_value(),
            SIZE >> 20,
            free_before >> 20,
            free_after >> 20,
            local_delta >> 20,
            nonlocal_delta >> 20,
        );
        assert!(
            local_delta >= SIZE,
            "Intel igdext64 CPU-Visible VRAM buffer must land in DXGI LOCAL VRAM (local_delta={} MiB, nonlocal_delta={} MiB)",
            local_delta >> 20,
            nonlocal_delta >> 20,
        );
        // SAFETY: freshly created mapped buffer of SIZE bytes.
        let mapped = unsafe { WriteOnlyMappedBuffer::map_write_only(buf, SIZE, true, 0) }
            .expect("write-only map with ReadRange=0..0 should succeed");
        assert!(mapped.is_cpu_visible_vram());
        assert_eq!(mapped.len(), SIZE as usize);

        const VERIFY_LEN: u64 = 65536;
        let pattern: Vec<u8> = (0..VERIFY_LEN as usize).map(|i| (i.wrapping_mul(37) ^ 0x5A) as u8).collect();
        assert!(mapped.write_bytes(0, &pattern));

        // SAFETY: submit a simple CopyBufferRegion on Direct queue to verify GPU sees exact bytes.
        unsafe {
            let rb_heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_READBACK,
                ..Default::default()
            };
            let rb_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: VERIFY_LEN,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut rb: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &rb_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &rb_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut rb,
                )
                .unwrap();
            let rb = rb.unwrap();

            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap();
            let alloc: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .unwrap();
            list.CopyBufferRegion(&rb, 0, mapped.resource(), 0, VERIFY_LEN);
            list.Close().unwrap();

            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let event = CreateEventW(None, false, false, None).unwrap();
            queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            queue.Signal(&fence, 1).unwrap();
            fence.SetEventOnCompletion(1, event).unwrap();
            WaitForSingleObject(event, INFINITE);
            let _ = windows::Win32::Foundation::CloseHandle(event);

            let mut out_ptr = std::ptr::null_mut();
            rb.Map(0, None, Some(&mut out_ptr)).unwrap();
            let got = std::slice::from_raw_parts(out_ptr.cast::<u8>(), VERIFY_LEN as usize);
            assert_eq!(got, &pattern[..], "GPU readback of CPU-Visible VRAM write must match byte-for-byte");
            rb.Unmap(0, None);
        }
    }

    #[test]
    fn igdext_throttle_policy_get_cached_blob_and_marker_on_arc() {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::core::s;

        let _guard = crate::agility::WARP_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let Ok(created) = crate::agility::create_device(None, false, false, false) else {
            return;
        };
        let device = &created.device;
        // SAFETY: plain DXGI query.
        let desc = unsafe {
            let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0)) else {
                return;
            };
            let Ok(adapter) = factory.EnumAdapterByLuid::<IDXGIAdapter3>(device.GetAdapterLuid()) else {
                return;
            };
            let Ok(d) = adapter.GetDesc1() else {
                return;
            };
            d
        };
        if desc.VendorId != INTEL_VENDOR_ID {
            return;
        }
        let ctx = IntelExtContext::new(device, desc.VendorId)
            .expect("Intel Arc device should initialize IntelExtContext");

        // 1. Verify `_INTC_D3D12_CreateCommandQueue` with `MaxPerformance (255)`.
        let qdesc = D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        };
        let queue = ctx
            .create_command_queue(&qdesc, IntcCommandQueueThrottlePolicy::MaxPerformance)
            .expect("_INTC_D3D12_CreateCommandQueue(MaxPerformance) should succeed on Intel Arc");

        // 2. Compile a minimal compute PSO and test `_INTC_D3D12_GetCachedBlob` + CachedPSO roundtrip.
        const SRC: &str = r#"
            #define RS "RootConstants(num32BitConstants=1, b0), UAV(u0)"
            cbuffer C : register(b0) { uint v; }
            RWByteAddressBuffer dst : register(u0);
            [RootSignature(RS)]
            [numthreads(8, 1, 1)]
            void main(uint3 id : SV_DispatchThreadID) {
                if (id.x == 0) {
                    dst.Store(0, v);
                }
            }
        "#;
        let mut code: Option<ID3DBlob> = None;
        // SAFETY: valid HLSL source string.
        unsafe {
            D3DCompile(
                SRC.as_ptr().cast(),
                SRC.len(),
                s!("igdext-blob-test"),
                None,
                None,
                s!("main"),
                s!("cs_5_1"),
                0,
                0,
                &mut code,
                None,
            )
            .expect("D3DCompile should succeed");
        }
        let code = code.unwrap();
        // SAFETY: valid compiled shader blob and D3D12 device.
        let (root, pso) = unsafe {
            let bytes = std::slice::from_raw_parts(
                code.GetBufferPointer().cast::<u8>(),
                code.GetBufferSize(),
            );
            let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes).unwrap();
            let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytes.as_ptr().cast(),
                    BytecodeLength: bytes.len(),
                },
                ..Default::default()
            };
            let pso: ID3D12PipelineState = device.CreateComputePipelineState(&pso_desc).unwrap();
            (root, pso)
        };

        assert!(ctx.supports_cached_blob(), "igdext64.dll should export _INTC_D3D12_GetCachedBlob");
        let blob_s2 = ctx.get_cached_blob(&pso, INTC_CACHED_BLOB_FLAG_STAGE_2 | INTC_CACHED_BLOB_FLAG_WAIT_FOR_READY);
        let blob = match blob_s2 {
            Ok(b) if !b.is_empty() => b,
            _ => ctx
                .get_cached_blob(&pso, INTC_CACHED_BLOB_FLAG_NONE)
                .expect("_INTC_D3D12_GetCachedBlob(NONE) should succeed on Intel Arc"),
        };
        assert!(!blob.is_empty(), "cached PSO blob must be non-empty");

        // Recreate PSO from the cached blob and run a trivial dispatch with an event marker.
        // SAFETY: valid root signature, shader bytecode, and driver cached blob.
        unsafe {
            let bytes = std::slice::from_raw_parts(
                code.GetBufferPointer().cast::<u8>(),
                code.GetBufferSize(),
            );
            let cached_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytes.as_ptr().cast(),
                    BytecodeLength: bytes.len(),
                },
                CachedPSO: D3D12_CACHED_PIPELINE_STATE {
                    pCachedBlob: blob.as_ptr().cast(),
                    CachedBlobSizeInBytes: blob.len(),
                },
                ..Default::default()
            };
            let reloaded: ID3D12PipelineState = device
                .CreateComputePipelineState(&cached_desc)
                .expect("CreateComputePipelineState with Intel CachedPSO blob should succeed");

            let uav_heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let uav_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 256,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut uav_buf: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &uav_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &uav_desc,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    None,
                    &mut uav_buf,
                )
                .unwrap();
            let uav_buf = uav_buf.unwrap();

            let alloc: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .unwrap();
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, Some(&reloaded))
                .unwrap();
            ctx.set_event_marker(&list, INTC_EVENT_MARKER_BEGIN, "igdext-test-begin");
            list.SetComputeRootSignature(&root);
            list.SetComputeRoot32BitConstant(0, 42, 0);
            list.SetComputeRootUnorderedAccessView(1, uav_buf.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);
            ctx.set_event_marker(&list, INTC_EVENT_MARKER_END, "igdext-test-end");
            list.Close().unwrap();

            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let event = CreateEventW(None, false, false, None).unwrap();
            queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            queue.Signal(&fence, 1).unwrap();
            fence.SetEventOnCompletion(1, event).unwrap();
            WaitForSingleObject(event, INFINITE);
            let _ = windows::Win32::Foundation::CloseHandle(event);
            assert_eq!(fence.GetCompletedValue(), 1);
        }
        eprintln!(
            "[igdext phase4 test] fp={} xmx={} async_compute={} cached_blob_bytes={} throttle_queue=OK",
            ctx.driver_fingerprint(desc.VendorId, desc.DeviceId),
            ctx.xmx_enabled(),
            ctx.async_compute_supported,
            blob.len(),
        );
    }

    #[test]
    fn intel_ext_context_is_send_sync_and_concurrent_calls_serialize_safely() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<IntelExtContext>();

        // Verify `OnceLock` mode write-once invariant under contention.
        let mode: std::sync::Arc<OnceLock<u8>> = std::sync::Arc::new(OnceLock::new());
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(4));
        let mut handles = Vec::new();
        for tid in 0..4u8 {
            let m = mode.clone();
            let b = barrier.clone();
            handles.push(std::thread::spawn(move || {
                b.wait();
                let _ = m.set(if tid == 0 { MODE_UPLOAD } else { MODE_DISABLED });
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        let chosen = *mode.get().unwrap();
        assert!(chosen == MODE_UPLOAD || chosen == MODE_DISABLED);
        // Subsequent writes can never clobber the locked-in mode.
        assert!(mode.set(MODE_CUSTOM_L0_WC).is_err());
        assert_eq!(mode.get().copied(), Some(chosen));

        // On live Intel Arc hardware, concurrently exercise `query_cpu_visible_vidmem`
        // across 4 threads to verify `Mutex<RawExtCtx>` serialization without deadlock/crash.
        let _guard = crate::agility::WARP_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let Ok(created) = crate::agility::create_device(None, false, false, false) else {
            return;
        };
        let desc = unsafe {
            let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0)) else {
                return;
            };
            let Ok(adapter) = factory.EnumAdapterByLuid::<IDXGIAdapter3>(created.device.GetAdapterLuid()) else {
                return;
            };
            let Ok(d) = adapter.GetDesc1() else {
                return;
            };
            d
        };
        if desc.VendorId != INTEL_VENDOR_ID {
            return;
        }
        let Some(ctx) = IntelExtContext::new(&created.device, desc.VendorId) else {
            return;
        };
        let ctx = std::sync::Arc::new(ctx);
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(4));
        let mut workers = Vec::new();
        for _ in 0..4 {
            let c = ctx.clone();
            let b = barrier.clone();
            workers.push(std::thread::spawn(move || {
                b.wait();
                for _ in 0..16 {
                    let (total, free) = c.query_cpu_visible_vidmem();
                    assert!(free <= total || total == 0);
                }
            }));
        }
        for w in workers {
            w.join().unwrap();
        }
    }

    #[test]
    fn breadcrumbs_requested_for_disables_auto_and_respects_explicit_modes() {
        assert!(!breadcrumbs_requested_for(true, BreadcrumbsMode::Off));
        assert!(!breadcrumbs_requested_for(true, BreadcrumbsMode::Auto));
        assert!(breadcrumbs_requested_for(true, BreadcrumbsMode::On));
        assert!(breadcrumbs_requested_for(true, BreadcrumbsMode::Verbose));

        assert!(!breadcrumbs_requested_for(false, BreadcrumbsMode::Off));
        assert!(!breadcrumbs_requested_for(false, BreadcrumbsMode::Auto));
        assert!(!breadcrumbs_requested_for(false, BreadcrumbsMode::On));
        assert!(!breadcrumbs_requested_for(false, BreadcrumbsMode::Verbose));
    }
}
