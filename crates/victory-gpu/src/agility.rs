//! DirectX 12 Agility SDK loader via `ID3D12SDKConfiguration1::CreateDeviceFactory`.
//!
//! Windows 10 (build 19045) ships an inbox `D3D12Core.dll` that rejects SM 6.6
//! directly-indexed descriptor heap root signatures (`flags 0xc01`, `E_INVALIDARG`).
//! Rather than relying on `D3D12SDKVersion` exports from a host executable (which
//! breaks injected proxy DLLs and `cargo test` binaries), we load a bundled
//! Agility SDK `D3D12Core.dll` (`1.614+` / `1.620`) explicitly through
//! `ID3D12SDKConfiguration1::CreateDeviceFactory` and route root signature
//! serialization through `ID3D12DeviceConfiguration::SerializeVersionedRootSignature`.

use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_12_0, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::IDXGIAdapter;
use windows::core::{Interface, PCSTR};
use windows_sys::Win32::Foundation::FreeLibrary;
use windows_sys::Win32::System::LibraryLoader::{
    DONT_RESOLVE_DLL_REFERENCES, GetProcAddress, LoadLibraryExW,
};

/// Minimum recommended Agility SDK version for Windows 10 + SM 6.6 + Intel Arc.
pub(crate) const MIN_SDK_VERSION: u32 = 614;
/// Default Agility SDK version when `D3D12SDKVersion` cannot be read from `D3D12Core.dll`.
pub(crate) const DEFAULT_SDK_VERSION: u32 = 620;

/// Serializes WARP device tests so concurrent software-adapter instances do not trip
/// WARP's internal access violation under parallel `cargo test`.
#[cfg(test)]
pub(crate) static WARP_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Process-wide Agility SDK factory so `D3D12Core.dll` is probed and initialized
/// once, never raced across threads, and never torn down while devices remain live.
struct SharedFactory {
    factory: ID3D12DeviceFactory,
    config: Option<ID3D12DeviceConfiguration>,
    sdk_version: u32,
    sdk_path: PathBuf,
}

fn shared_factory() -> Option<&'static SharedFactory> {
    static FACTORY: OnceLock<Option<SharedFactory>> = OnceLock::new();
    FACTORY
        .get_or_init(|| {
            let dir = match locate_sdk_dir() {
                Some(d) => d,
                None => {
                    tracing::info!(
                        "no bundled D3D12Core.dll found (set VICTORY_D3D12_SDK_PATH or place D3D12Core.dll in D3D12\\); using system D3D12"
                    );
                    return None;
                }
            };
            let version = read_sdk_version(&dir);
            if version < MIN_SDK_VERSION {
                tracing::warn!(
                    sdk_version = version,
                    min = MIN_SDK_VERSION,
                    path = %dir.display(),
                    "Agility SDK version is below recommended 1.614+"
                );
            }
            let cpath = match format_sdk_path(&dir) {
                Some(p) => p,
                None => return None,
            };
            // SAFETY: standard Agility SDK CreateDeviceFactory initialization sequence.
            let made: windows::core::Result<ID3D12DeviceFactory> = unsafe {
                let mut config: Option<ID3D12SDKConfiguration1> = None;
                D3D12GetInterface(&CLSID_D3D12SDKConfiguration, &mut config).and_then(|()| {
                    let config = config.ok_or_else(windows::core::Error::empty)?;
                    config.CreateDeviceFactory(version, PCSTR(cpath.as_ptr().cast()))
                })
            };
            match made {
                Ok(factory) => {
                    let config = factory.cast::<ID3D12DeviceConfiguration>().ok();
                    Some(SharedFactory {
                        factory,
                        config,
                        sdk_version: version,
                        sdk_path: dir,
                    })
                }
                Err(e) => {
                    tracing::warn!(
                        error = %e,
                        sdk_version = version,
                        path = %dir.display(),
                        "ID3D12SDKConfiguration1::CreateDeviceFactory failed; falling back to system D3D12"
                    );
                    None
                }
            }
        })
        .as_ref()
}

/// Returns the Agility SDK `ID3D12DeviceConfiguration` from the process-wide
/// `ID3D12DeviceFactory`, lazily initializing `SharedFactory` even if called
/// before any `ID3D12Device` is created.
pub(crate) fn device_configuration() -> Option<&'static ID3D12DeviceConfiguration> {
    shared_factory().and_then(|shared| shared.config.as_ref())
}

/// Returns the active Agility SDK `D3D12SDKVersion`, lazily initializing `SharedFactory`.
pub(crate) fn sdk_version() -> Option<u32> {
    shared_factory().map(|shared| shared.sdk_version)
}

/// Created D3D12 device along with the Agility SDK factory that keeps `D3D12Core.dll` alive.
pub(crate) struct AgilityDevice {
    pub(crate) device: ID3D12Device,
    pub(crate) factory: Option<ID3D12DeviceFactory>,
    pub(crate) sdk_version: Option<u32>,
    pub(crate) sdk_path: Option<PathBuf>,
}

/// Locates a directory containing `D3D12Core.dll`.
///
/// Search order:
/// 1. `VICTORY_D3D12_SDK_PATH` (directory or direct path to `D3D12Core.dll`)
/// 2. `<exe_dir>\D3D12` and `<exe_dir>`
/// 3. Ancestors of `<exe_dir>` up to 3 levels (`..\D3D12`, `..\..\D3D12` for `cargo test` in `deps\`)
/// 4. `<cwd>\D3D12`
pub(crate) fn locate_sdk_dir() -> Option<PathBuf> {
    if let Some(raw) = std::env::var_os("VICTORY_D3D12_SDK_PATH") {
        let p = PathBuf::from(raw);
        if let Some(dir) = dir_with_core(&p) {
            return Some(dir);
        }
        tracing::warn!(
            path = %p.display(),
            "VICTORY_D3D12_SDK_PATH does not contain D3D12Core.dll"
        );
    }

    if let Ok(exe) = std::env::current_exe()
        && let Some(exe_dir) = exe.parent()
    {
        for candidate in [exe_dir.join("D3D12"), exe_dir.to_path_buf()] {
            if let Some(dir) = dir_with_core(&candidate) {
                return Some(dir);
            }
        }
        let mut ancestor = exe_dir.parent();
        for _ in 0..3 {
            let Some(a) = ancestor else { break };
            if let Some(dir) = dir_with_core(&a.join("D3D12")) {
                return Some(dir);
            }
            ancestor = a.parent();
        }
    }

    if let Ok(cwd) = std::env::current_dir()
        && let Some(dir) = dir_with_core(&cwd.join("D3D12"))
    {
        return Some(dir);
    }

    None
}

fn dir_with_core(path: &Path) -> Option<PathBuf> {
    if path.is_file()
        && path
            .file_name()
            .is_some_and(|n| n.eq_ignore_ascii_case("D3D12Core.dll"))
    {
        return path.parent().map(Path::to_path_buf);
    }
    if path.join("D3D12Core.dll").is_file() {
        return Some(path.to_path_buf());
    }
    None
}

/// Formats `dir` as a null-terminated ANSI/UTF-8 directory path with a trailing `\`,
/// stripping any `\\?\` extended-path prefix that `CreateDeviceFactory` rejects.
pub(crate) fn format_sdk_path(dir: &Path) -> Option<CString> {
    let abs = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    let mut s = abs.to_string_lossy().into_owned();
    if let Some(stripped) = s.strip_prefix(r"\\?\UNC\") {
        s = format!(r"\\{stripped}");
    } else if let Some(stripped) = s.strip_prefix(r"\\?\") {
        s = stripped.to_owned();
    }
    if !s.ends_with('\\') && !s.ends_with('/') {
        s.push('\\');
    }
    CString::new(s).ok()
}

/// Reads the exported `D3D12SDKVersion` (`u32`) from `<dir>\D3D12Core.dll`,
/// respecting `VICTORY_D3D12_SDK_VERSION` if set.
pub(crate) fn read_sdk_version(dir: &Path) -> u32 {
    if let Some(v) = std::env::var("VICTORY_D3D12_SDK_VERSION")
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
        .filter(|&v| v > 0)
    {
        return v;
    }
    let dll = dir.join("D3D12Core.dll");
    let wide: Vec<u16> = dll
        .as_os_str()
        .to_string_lossy()
        .encode_utf16()
        .chain([0])
        .collect();
    // SAFETY: maps the DLL image without running DllMain to read its exported u32 constant.
    unsafe {
        let module = LoadLibraryExW(
            wide.as_ptr(),
            std::ptr::null_mut(),
            DONT_RESOLVE_DLL_REFERENCES,
        );
        if module.is_null() {
            return DEFAULT_SDK_VERSION;
        }
        let sym = GetProcAddress(module, c"D3D12SDKVersion".as_ptr().cast());
        let ver = sym
            .map(|p| *(p as *const u32))
            .filter(|&v| v > 0)
            .unwrap_or(DEFAULT_SDK_VERSION);
        FreeLibrary(module);
        ver
    }
}

fn enable_debug_layer(layer: &ID3D12Debug, gbv: bool) {
    // SAFETY: valid live ID3D12Debug interface.
    unsafe {
        layer.EnableDebugLayer();
        if gbv {
            if let Ok(d1) = layer.cast::<ID3D12Debug1>() {
                d1.SetEnableGPUBasedValidation(true);
            }
            if let Ok(d2) = layer.cast::<ID3D12Debug2>() {
                d2.SetGPUBasedValidationFlags(
                    D3D12_GPU_BASED_VALIDATION_FLAGS_DISABLE_STATE_TRACKING,
                );
            }
            tracing::info!("GPU-based validation on");
        }
    }
}

/// Creates a D3D12 device, preferring Agility SDK via `ID3D12SDKConfiguration1::CreateDeviceFactory`
/// whenever a bundled `D3D12Core.dll` is present, and falling back to global `D3D12CreateDevice`.
pub(crate) fn create_device(
    adapter: Option<&IDXGIAdapter>,
    debug: bool,
    gbv: bool,
    dred: bool,
) -> windows::core::Result<AgilityDevice> {
    if let Some(shared) = shared_factory() {
        match try_create_with_factory(shared, adapter, debug, gbv, dred) {
            Ok(dev) => return Ok(dev),
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    sdk_version = shared.sdk_version,
                    path = %shared.sdk_path.display(),
                    "ID3D12DeviceFactory::CreateDevice failed; falling back to system D3D12"
                );
            }
        }
    }

    create_with_system_d3d12(adapter, debug, gbv, dred)
}

fn try_create_with_factory(
    shared: &SharedFactory,
    adapter: Option<&IDXGIAdapter>,
    debug: bool,
    gbv: bool,
    dred: bool,
) -> windows::core::Result<AgilityDevice> {
    let factory = shared.factory.clone();
    // SAFETY: standard Agility SDK ID3D12DeviceFactory sequence.
    unsafe {
        if debug {
            match factory.GetConfigurationInterface::<ID3D12Debug>(&CLSID_D3D12Debug) {
                Ok(layer) => enable_debug_layer(&layer, gbv),
                Err(e) => tracing::warn!(error = %e, "no Agility D3D12 debug layer"),
            }
        }
        if dred {
            match factory.GetConfigurationInterface::<ID3D12DeviceRemovedExtendedDataSettings>(
                &CLSID_D3D12DeviceRemovedExtendedData,
            ) {
                Ok(settings) => {
                    settings.SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                    settings.SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                }
                Err(e) => tracing::warn!(error = %e, "no Agility DRED settings"),
            }
        }

        let mut device: Option<ID3D12Device> = None;
        match adapter {
            Some(a) => factory.CreateDevice(a, D3D_FEATURE_LEVEL_12_0, &mut device)?,
            None => factory.CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device)?,
        }
        let device = device.ok_or_else(windows::core::Error::empty)?;

        let actual_ver = device
            .cast::<ID3D12DeviceConfiguration>()
            .map(|cfg| cfg.GetDesc().SDKVersion)
            .unwrap_or(shared.sdk_version);
        tracing::info!(
            sdk_version = actual_ver,
            path = %shared.sdk_path.display(),
            "Agility SDK loaded via ID3D12SDKConfiguration1::CreateDeviceFactory"
        );
        Ok(AgilityDevice {
            device,
            factory: Some(factory),
            sdk_version: Some(actual_ver),
            sdk_path: Some(shared.sdk_path.clone()),
        })
    }
}

fn create_with_system_d3d12(
    adapter: Option<&IDXGIAdapter>,
    debug: bool,
    gbv: bool,
    dred: bool,
) -> windows::core::Result<AgilityDevice> {
    // SAFETY: plain global D3D12 initialization.
    unsafe {
        if debug {
            let mut layer: Option<ID3D12Debug> = None;
            match D3D12GetDebugInterface(&mut layer) {
                Ok(()) => {
                    if let Some(l) = &layer {
                        enable_debug_layer(l, gbv);
                    }
                }
                Err(e) => tracing::warn!(error = %e, "no D3D12 debug layer"),
            }
        }
        if dred {
            let mut settings: Option<ID3D12DeviceRemovedExtendedDataSettings> = None;
            if D3D12GetDebugInterface(&mut settings).is_ok()
                && let Some(settings) = settings
            {
                settings.SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                settings.SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
            }
        }
        let mut device: Option<ID3D12Device> = None;
        match adapter {
            Some(a) => D3D12CreateDevice(a, D3D_FEATURE_LEVEL_12_0, &mut device)?,
            None => D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device)?,
        }
        let device = device.ok_or_else(windows::core::Error::empty)?;
        Ok(AgilityDevice {
            device,
            factory: None,
            sdk_version: None,
            sdk_path: None,
        })
    }
}

/// Serializes a versioned root signature using the device's Agility SDK runtime
/// (`ID3D12DeviceConfiguration::SerializeVersionedRootSignature`) when available,
/// preventing Windows 10's inbox `d3d12.dll` from rejecting SM 6.6 flags (`0xc01`).
pub(crate) fn serialize_versioned_root_signature(
    device: &ID3D12Device,
    desc: &D3D12_VERSIONED_ROOT_SIGNATURE_DESC,
) -> windows::core::Result<ID3DBlob> {
    // SAFETY: `desc` points at live arrays; output blobs are checked before use.
    unsafe {
        let mut blob: Option<ID3DBlob> = None;
        let mut error: Option<ID3DBlob> = None;
        let res = if let Ok(cfg) = device.cast::<ID3D12DeviceConfiguration>() {
            cfg.SerializeVersionedRootSignature(desc, &mut blob, Some(&mut error))
        } else {
            D3D12SerializeVersionedRootSignature(desc, &mut blob, Some(&mut error))
        };
        if let Err(e) = res {
            if let Some(error) = error {
                let text = std::slice::from_raw_parts(
                    error.GetBufferPointer().cast::<u8>(),
                    error.GetBufferSize(),
                );
                tracing::warn!("root signature: {}", String::from_utf8_lossy(text));
            }
            return Err(e);
        }
        blob.ok_or_else(windows::core::Error::empty)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sdk_path_has_trailing_separator_and_no_verbatim_prefix() {
        let p = Path::new(r"\\?\C:\D3D12");
        let c = format_sdk_path(p).unwrap();
        let s = c.to_str().unwrap();
        assert!(!s.starts_with(r"\\?\"), "unexpected verbatim prefix: {s}");
        assert!(s.ends_with('\\'), "missing trailing slash: {s}");
    }

    #[test]
    fn agility_device_serializes_sm66_directly_indexed_root_signature() {
        let _guard = WARP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(shared) = shared_factory() else {
            eprintln!("no bundled D3D12Core.dll found; skipping Agility SDK SM 6.6 test");
            return;
        };
        assert!(
            shared.sdk_version >= MIN_SDK_VERSION,
            "bundled D3D12Core.dll version {} < {MIN_SDK_VERSION}",
            shared.sdk_version
        );
        let warp = crate::host::warp_adapter().ok();
        let created = create_device(warp.as_ref(), false, false, false)
            .expect("Agility SDK device creation failed");
        assert!(
            created.factory.is_some(),
            "expected ID3D12DeviceFactory to be active"
        );
        let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                    NumParameters: 0,
                    pParameters: std::ptr::null(),
                    NumStaticSamplers: 0,
                    pStaticSamplers: std::ptr::null(),
                    Flags: D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
                        | D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                        | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
                },
            },
        };
        let blob = serialize_versioned_root_signature(&created.device, &desc)
            .expect("SM 6.6 flags 0xc01 root signature must serialize under Agility SDK");
        // SAFETY: valid ID3DBlob.
        let bytes = unsafe {
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
        };
        // SAFETY: valid device and serialized root signature blob.
        let _root: ID3D12RootSignature = unsafe { created.device.CreateRootSignature(0, bytes) }
            .expect("CreateRootSignature(0xc01) must succeed under Agility SDK");
    }
}
