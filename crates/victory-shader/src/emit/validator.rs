//! The DXIL validator in `dxil.dll` (`IDxcValidator`), for tests and the
//! offline batch. Translated shaders do not need it: they carry the
//! container hash we compute (`container::hash`).
//!
//! The DLL is found at `VICTORY_DXIL` if set, else the newest Windows SDK's
//! `bin\<version>\x64\dxil.dll`, else wherever `LoadLibrary` finds it.

use std::ffi::c_void;
use std::path::{Path, PathBuf};

use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

type Hresult = i32;

/// Minimum required DXC version (`1.8` / `1.9`; Windows 10 SDK DXC `1.7` is disallowed).
pub const MIN_DXC_VERSION: (u32, u32) = (1, 8);

/// Returns whether `(major, minor)` satisfies DXC `1.8+` (`1.8` or `1.9`).
pub const fn is_modern_dxc(major: u32, minor: u32) -> bool {
    major > MIN_DXC_VERSION.0 || (major == MIN_DXC_VERSION.0 && minor >= MIN_DXC_VERSION.1)
}

#[repr(C)]
struct Guid(u32, u16, u16, [u8; 8]);

const CLSID_DXC_VALIDATOR: Guid = Guid(
    0x8ca3_e215,
    0xf728,
    0x4cf3,
    [0x8c, 0xdd, 0x88, 0xaf, 0x91, 0x75, 0x87, 0xa1],
);
const CLSID_DXC_COMPILER: Guid = Guid(
    0x73e2_2d93,
    0xe6ce,
    0x47f3,
    [0xb5, 0xbf, 0xf0, 0x66, 0x4f, 0x39, 0xc1, 0xb0],
);
const IID_IDXC_VALIDATOR: Guid = Guid(
    0xa6e8_2bd2,
    0x1fd7,
    0x4826,
    [0x98, 0x11, 0x28, 0x57, 0xe7, 0x97, 0xf4, 0x9a],
);
const IID_IDXC_VERSION_INFO: Guid = Guid(
    0xb04f_5b50,
    0x2059,
    0x4f12,
    [0xa8, 0xff, 0xa1, 0xe0, 0xcd, 0xe1, 0xcc, 0x7e],
);
/// `DxcValidatorFlags_InPlaceEdit`: sign the container we pass.
const IN_PLACE_EDIT: u32 = 1;

type CreateInstance =
    unsafe extern "system" fn(*const Guid, *const Guid, *mut *mut c_void) -> Hresult;

/// COM object: a pointer to a table of method pointers.
type Object = *mut *const usize;

unsafe fn method<F: Copy>(obj: Object, slot: usize) -> F {
    // SAFETY: the caller names a slot of the object's interface.
    unsafe { std::mem::transmute_copy(&*(*obj).add(slot)) }
}

unsafe fn release(obj: Object) {
    if !obj.is_null() {
        // SAFETY: slot 2 of every COM interface is Release.
        unsafe { method::<unsafe extern "system" fn(Object) -> u32>(obj, 2)(obj) };
    }
}

/// An `IDxcBlob` over our bytes: QueryInterface, AddRef, Release,
/// GetBufferPointer, GetBufferSize. Lives on the caller's stack.
#[repr(C)]
struct Blob {
    vtable: *const BlobVtable,
    data: *mut u8,
    len: usize,
}

/// IUnknown and IDxcBlob, as raw GUID bytes.
const IUNKNOWN: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 0xc0, 0, 0, 0, 0, 0, 0, 0x46];
const IDXC_BLOB: [u8; 16] = [
    0x08, 0xfb, 0xa5, 0x8b, 0x95, 0x51, 0xe2, 0x40, 0xac, 0x58, 0x0d, 0x98, 0x9c, 0x3a, 0x01, 0x02,
];

unsafe extern "system" fn blob_qi(
    this: *mut Blob,
    iid: *const [u8; 16],
    out: *mut *mut c_void,
) -> Hresult {
    // SAFETY: the validator passes valid pointers.
    unsafe {
        if *iid == IUNKNOWN || *iid == IDXC_BLOB {
            *out = this.cast();
            0
        } else {
            *out = std::ptr::null_mut();
            0x8000_4002_u32 as i32 // E_NOINTERFACE
        }
    }
}
unsafe extern "system" fn blob_ref(_: *mut Blob) -> u32 {
    1
}
unsafe extern "system" fn blob_ptr(this: *mut Blob) -> *mut u8 {
    // SAFETY: `this` is our blob.
    unsafe { (*this).data }
}
unsafe extern "system" fn blob_len(this: *mut Blob) -> usize {
    // SAFETY: `this` is our blob.
    unsafe { (*this).len }
}

#[repr(C)]
struct BlobVtable {
    qi: unsafe extern "system" fn(*mut Blob, *const [u8; 16], *mut *mut c_void) -> Hresult,
    add_ref: unsafe extern "system" fn(*mut Blob) -> u32,
    release: unsafe extern "system" fn(*mut Blob) -> u32,
    ptr: unsafe extern "system" fn(*mut Blob) -> *mut u8,
    len: unsafe extern "system" fn(*mut Blob) -> usize,
}

static BLOB_VTABLE: BlobVtable = BlobVtable {
    qi: blob_qi,
    add_ref: blob_ref,
    release: blob_ref,
    ptr: blob_ptr,
    len: blob_len,
};

/// Versions discovered in a DXC bundle (`dxil.dll` + optional sibling `dxcompiler.dll`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DxcBundleInfo {
    pub dxil_version: Option<(u32, u32)>,
    pub dxcompiler_version: Option<(u32, u32)>,
}

unsafe fn query_version_info(obj: Object) -> Option<(u32, u32)> {
    // SAFETY: slot 0 is IUnknown::QueryInterface, slot 3 on IDxcVersionInfo is GetVersion.
    unsafe {
        let qi: unsafe extern "system" fn(Object, *const Guid, *mut *mut c_void) -> Hresult =
            method(obj, 0);
        let mut raw = std::ptr::null_mut();
        if qi(obj, &IID_IDXC_VERSION_INFO, &mut raw) < 0 || raw.is_null() {
            return None;
        }
        let ver_obj: Object = raw.cast();
        let get_version: unsafe extern "system" fn(Object, *mut u32, *mut u32) -> Hresult =
            method(ver_obj, 3);
        let (mut major, mut minor) = (0u32, 0u32);
        let hr = get_version(ver_obj, &mut major, &mut minor);
        release(ver_obj);
        (hr >= 0).then_some((major, minor))
    }
}

fn load_dxc_object_version(dll_path: &Path, clsid: &Guid) -> Option<(u32, u32)> {
    let name: Vec<u16> = dll_path
        .as_os_str()
        .to_string_lossy()
        .encode_utf16()
        .chain([0])
        .collect();
    // SAFETY: standard LoadLibraryW + DxcCreateInstance(clsid, IID_IDxcVersionInfo).
    unsafe {
        let module = LoadLibraryW(name.as_ptr());
        if module.is_null() {
            return None;
        }
        let create = GetProcAddress(module, c"DxcCreateInstance".as_ptr().cast())?;
        let create: CreateInstance = std::mem::transmute(create);
        let mut obj = std::ptr::null_mut();
        let hr = create(clsid, &IID_IDXC_VERSION_INFO, &mut obj);
        if hr < 0 || obj.is_null() {
            return None;
        }
        let ver_obj: Object = obj.cast();
        let get_version: unsafe extern "system" fn(Object, *mut u32, *mut u32) -> Hresult =
            method(ver_obj, 3);
        let (mut major, mut minor) = (0u32, 0u32);
        let hr = get_version(ver_obj, &mut major, &mut minor);
        release(ver_obj);
        (hr >= 0).then_some((major, minor))
    }
}

/// Probes the DXC version of `dxil.dll` and any sibling `dxcompiler.dll` without rejecting DXC 1.7.
pub fn probe_dxc_bundle(dxil_path: Option<&Path>) -> DxcBundleInfo {
    let mut info = DxcBundleInfo::default();
    let Some(dxil) = dxil_path else {
        return info;
    };
    info.dxil_version = load_dxc_object_version(dxil, &CLSID_DXC_VALIDATOR);
    if let Some(dir) = dxil.parent() {
        let compiler = dir.join("dxcompiler.dll");
        if compiler.is_file() {
            info.dxcompiler_version = load_dxc_object_version(&compiler, &CLSID_DXC_COMPILER);
        }
    }
    info
}

pub struct Validator {
    object: Object,
    version: Option<(u32, u32)>,
}

// SAFETY: the validator object is free-threaded (DXC's validator has no
// thread affinity); calls are serialised by `&mut self`.
unsafe impl Send for Validator {}

impl Validator {
    /// Where `dxil.dll` is looked for:
    /// 1. `VICTORY_DXIL` (direct path to `dxil.dll`)
    /// 2. `VICTORY_DXC_DIR` (`<dir>\dxil.dll`)
    /// 3. Bundled beside the executable (`<exe_dir>\dxil.dll`, `<exe_dir>\D3D12\dxil.dll`,
    ///    and up to 3 ancestor dirs for `cargo test` in `target\<profile>\deps\`)
    /// 4. `<cwd>\dxil.dll` / `<cwd>\D3D12\dxil.dll`
    /// 5. Windows Kits fallback (`C:\Program Files (x86)\Windows Kits\10\bin\...\x64\dxil.dll`)
    pub fn default_path() -> Option<PathBuf> {
        if let Some(p) = std::env::var_os("VICTORY_DXIL") {
            return Some(p.into());
        }
        if let Some(dir) = std::env::var_os("VICTORY_DXC_DIR") {
            let p = PathBuf::from(dir).join("dxil.dll");
            if p.is_file() {
                return Some(p);
            }
        }
        if let Ok(exe) = std::env::current_exe()
            && let Some(exe_dir) = exe.parent()
        {
            for candidate in [exe_dir.join("dxil.dll"), exe_dir.join(r"D3D12\dxil.dll")] {
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
            let mut ancestor = exe_dir.parent();
            for _ in 0..3 {
                let Some(a) = ancestor else { break };
                for candidate in [a.join("dxil.dll"), a.join(r"D3D12\dxil.dll")] {
                    if candidate.is_file() {
                        return Some(candidate);
                    }
                }
                ancestor = a.parent();
            }
        }
        if let Ok(cwd) = std::env::current_dir() {
            for candidate in [cwd.join("dxil.dll"), cwd.join(r"D3D12\dxil.dll")] {
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
        let kits = PathBuf::from(r"C:\Program Files (x86)\Windows Kits\10\bin");
        let mut versions: Vec<PathBuf> = std::fs::read_dir(&kits)
            .ok()?
            .filter_map(Result::ok)
            .map(|e| e.path().join(r"x64\dxil.dll"))
            .filter(|p| p.exists())
            .collect();
        versions.sort();
        versions.pop()
    }

    /// The `(major, minor)` version reported by `IDxcVersionInfo::GetVersion()`.
    pub fn version(&self) -> Option<(u32, u32)> {
        self.version
    }

    /// Loads `path`'s validator (or `dxil.dll` from the DLL search path) and verifies
    /// it meets DXC `1.8+` (`1.8` / `1.9`; set `VICTORY_ALLOW_DXC_17=1` only as an override).
    pub fn load(path: Option<&std::path::Path>) -> Result<Self, String> {
        let name: Vec<u16> = path
            .map_or_else(|| "dxil.dll".into(), |p| p.as_os_str().to_owned())
            .to_string_lossy()
            .encode_utf16()
            .chain([0])
            .collect();
        // SAFETY: plain Win32 calls with a NUL-terminated name.
        unsafe {
            let module = LoadLibraryW(name.as_ptr());
            if module.is_null() {
                return Err(format!("cannot load {}", String::from_utf16_lossy(&name)));
            }
            let create = GetProcAddress(module, c"DxcCreateInstance".as_ptr().cast())
                .ok_or("dxil.dll lacks DxcCreateInstance")?;
            let create: CreateInstance = std::mem::transmute(create);
            let mut object = std::ptr::null_mut();
            let hr = create(&CLSID_DXC_VALIDATOR, &IID_IDXC_VALIDATOR, &mut object);
            if hr < 0 || object.is_null() {
                return Err(format!("DxcCreateInstance(validator) failed: {hr:#x}"));
            }
            let object: Object = object.cast();
            let version = query_version_info(object);
            let allow_old = std::env::var_os("VICTORY_ALLOW_DXC_17").is_some_and(|v| v == "1");
            if let Some((major, minor)) = version
                && !is_modern_dxc(major, minor)
                && !allow_old
            {
                release(object);
                return Err(format!(
                    "DXC validator version {major}.{minor} is below required 1.8 (Windows 10 SDK DXC 1.7 is disallowed); bundle DXC 1.8/1.9 dxil.dll + dxcompiler.dll beside the binary or set VICTORY_DXC_DIR / VICTORY_DXIL"
                ));
            }
            if let Some(dxil_path) = path
                && let Some(dir) = dxil_path.parent()
            {
                let compiler = dir.join("dxcompiler.dll");
                if compiler.is_file()
                    && let Some((cmaj, cmin)) =
                        load_dxc_object_version(&compiler, &CLSID_DXC_COMPILER)
                    && !is_modern_dxc(cmaj, cmin)
                    && !allow_old
                {
                    release(object);
                    return Err(format!(
                        "sibling dxcompiler.dll version {cmaj}.{cmin} is below required 1.8; bundle DXC 1.8/1.9 dxcompiler.dll alongside dxil.dll"
                    ));
                }
            }
            Ok(Validator { object, version })
        }
    }

    /// Validates `container` and signs it in place; the error text if it
    /// is rejected.
    pub fn validate(&mut self, container: &mut [u8]) -> Result<(), String> {
        let mut blob = Blob {
            vtable: &BLOB_VTABLE,
            data: container.as_mut_ptr(),
            len: container.len(),
        };
        // SAFETY: IDxcValidator::Validate (slot 3) with our blob; then
        // IDxcOperationResult GetStatus (3) and GetErrorBuffer (5), and
        // IDxcBlob GetBufferPointer (3) / GetBufferSize (4).
        unsafe {
            let mut result: Object = std::ptr::null_mut();
            let validate: unsafe extern "system" fn(
                Object,
                *mut Blob,
                u32,
                *mut Object,
            ) -> Hresult = method(self.object, 3);
            let hr = validate(self.object, &mut blob, IN_PLACE_EDIT, &mut result);
            if hr < 0 || result.is_null() {
                return Err(format!("Validate failed: {hr:#x}"));
            }
            let mut status = 0;
            let get_status: unsafe extern "system" fn(Object, *mut Hresult) -> Hresult =
                method(result, 3);
            get_status(result, &mut status);
            let mut text = String::new();
            if status < 0 {
                let mut errors: Object = std::ptr::null_mut();
                let get_errors: unsafe extern "system" fn(Object, *mut Object) -> Hresult =
                    method(result, 5);
                if get_errors(result, &mut errors) >= 0 && !errors.is_null() {
                    let ptr: unsafe extern "system" fn(Object) -> *const u8 = method(errors, 3);
                    let len: unsafe extern "system" fn(Object) -> usize = method(errors, 4);
                    let bytes = std::slice::from_raw_parts(ptr(errors), len(errors));
                    text = String::from_utf8_lossy(bytes)
                        .trim_end_matches('\0')
                        .trim()
                        .into();
                    release(errors);
                }
                if text.is_empty() {
                    text = format!("rejected ({status:#x})");
                }
            }
            release(result);
            if status < 0 { Err(text) } else { Ok(()) }
        }
    }
}

impl Drop for Validator {
    fn drop(&mut self) {
        // SAFETY: we own one reference.
        unsafe { release(self.object) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modern_dxc_version_gate() {
        assert!(!is_modern_dxc(1, 6));
        assert!(!is_modern_dxc(1, 7));
        assert!(is_modern_dxc(1, 8));
        assert!(is_modern_dxc(1, 9));
        assert!(is_modern_dxc(2, 0));
    }
}
