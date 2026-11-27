//! Root signatures.
//!
//! Serializing goes to the host's `D3D12SerializeRootSignature` (or its
//! versioned form): the description is laid out as on PC, and the blob it
//! returns works as the console's, whose two methods sit in the same slots.
//! The console's own flags (bit 24 and up) are dropped first.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{CStr, c_void};
use std::sync::OnceLock;

use crate::object::{
    self, E_INVALIDARG, E_NOTIMPL, HRESULT, Iid, Object, ROOT_SIGNATURE, Table, This, guid,
};
use crate::resource::PAGEABLE_IIDS;

const ROOT_SIGNATURE_IIDS: [Iid; 3] = [
    guid(
        0xc54a6b66,
        0x72df,
        0x4ee8,
        [0x8b, 0xe5, 0xa9, 0x46, 0xa1, 0x42, 0x92, 0x14],
    ),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

const CONSOLE_FLAGS: u32 = 0xff00_0000;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Desc {
    parameter_count: u32,
    parameters: *const c_void,
    sampler_count: u32,
    samplers: *const c_void,
    flags: u32,
}

/// Every version's description starts with the fields of [`Desc`].
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VersionedDesc {
    version: u32,
    desc: Desc,
}

type Serialize =
    unsafe extern "system" fn(*const Desc, u32, *mut *mut c_void, *mut *mut c_void) -> HRESULT;
type SerializeVersioned =
    unsafe extern "system" fn(*const VersionedDesc, *mut *mut c_void, *mut *mut c_void) -> HRESULT;

/// An export of the host's `d3d12.dll` in System32, looked up once.
fn host_export(cache: &OnceLock<Option<usize>>, name: &CStr) -> Option<usize> {
    *cache.get_or_init(|| {
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::LibraryLoader::{
                GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
            };
            let dll: Vec<u16> = "d3d12.dll".encode_utf16().chain([0]).collect();
            // SAFETY: a NUL-terminated name; System32 only.
            let module = unsafe {
                LoadLibraryExW(
                    dll.as_ptr(),
                    std::ptr::null_mut(),
                    LOAD_LIBRARY_SEARCH_SYSTEM32,
                )
            };
            if module.is_null() {
                return None;
            }
            // SAFETY: a loaded module and a NUL-terminated name.
            unsafe { GetProcAddress(module, name.as_ptr().cast()) }.map(|f| f as usize)
        }
        #[cfg(not(windows))]
        None
    })
}

fn without_console_flags(desc: Desc) -> Desc {
    if desc.flags & CONSOLE_FLAGS != 0 {
        tracing::debug!(
            flags = format_args!("{:#x}", desc.flags),
            "console root signature flags dropped"
        );
    }
    Desc {
        flags: desc.flags & !CONSOLE_FLAGS,
        ..desc
    }
}

/// Versioned root signature deserializer IID (`ID3D12VersionedRootSignatureDeserializer`).
#[cfg(windows)]
const VERSIONED_DESERIALIZER_IID: Iid = guid(
    0x7f91_ce67,
    0x090c,
    0x4bb7,
    [0xb7, 0x8e, 0xed, 0x8f, 0xf2, 0xe3, 0x1d, 0xa0],
);

/// Serializes `desc` via the Agility SDK's `ID3D12DeviceConfiguration` when a
/// bundled `D3D12Core.dll` is present, preventing Windows 10's inbox
/// `System32\d3d12.dll` from rejecting SM 6.6 directly-indexed heap flags
/// (`0x400` / `0x800` / `0xc00` / `0xc01`) with `E_INVALIDARG`.
#[cfg(windows)]
fn serialize_versioned_agility(
    desc: &VersionedDesc,
    blob: *mut *mut c_void,
    error: *mut *mut c_void,
) -> Option<HRESULT> {
    use windows::core::Interface;
    let cfg = crate::agility::device_configuration()?;
    // SAFETY: `VersionedDesc` matches the 48-byte C layout of
    // `D3D12_VERSIONED_ROOT_SIGNATURE_DESC`; `cfg` lives for `'static`;
    // `blob` and `error` are standard COM out-pointers forwarded as passed.
    let hr = unsafe {
        (Interface::vtable(cfg).SerializeVersionedRootSignature)(
            cfg.as_raw(),
            (desc as *const VersionedDesc).cast(),
            blob,
            error,
        )
        .0
    };
    if hr >= 0 {
        static LOGGED: std::sync::Once = std::sync::Once::new();
        LOGGED.call_once(|| {
            tracing::info!(
                sdk_version = crate::agility::sdk_version().unwrap_or(0),
                version = desc.version,
                flags = format_args!("{:#x}", desc.desc.flags),
                "title root signatures routed through Agility SDK ID3D12DeviceConfiguration"
            );
        });
    }
    Some(hr)
}

/// `d3d12_xs!D3D12SerializeRootSignature`.
pub extern "system" fn serialize(
    desc: *const Desc,
    version: u32,
    blob: *mut *mut c_void,
    error: *mut *mut c_void,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let desc = without_console_flags(desc);
    #[cfg(windows)]
    if version == 1 {
        let versioned = VersionedDesc { version, desc };
        if let Some(hr) = serialize_versioned_agility(&versioned, blob, error) {
            return hr;
        }
    }
    static FUNCTION: OnceLock<Option<usize>> = OnceLock::new();
    let Some(address) = host_export(&FUNCTION, c"D3D12SerializeRootSignature") else {
        tracing::warn!("no host d3d12.dll to serialize root signatures");
        return E_NOTIMPL;
    };
    // SAFETY: the export has this signature; it takes what the title passed.
    unsafe { std::mem::transmute::<usize, Serialize>(address)(&desc, version, blob, error) }
}

/// `d3d12_xs!D3D12SerializeVersionedRootSignature`.
pub extern "system" fn serialize_versioned(
    desc: *const VersionedDesc,
    blob: *mut *mut c_void,
    error: *mut *mut c_void,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let desc = VersionedDesc {
        desc: without_console_flags(desc.desc),
        ..desc
    };
    #[cfg(windows)]
    if let Some(hr) = serialize_versioned_agility(&desc, blob, error) {
        return hr;
    }
    static FUNCTION: OnceLock<Option<usize>> = OnceLock::new();
    let Some(address) = host_export(&FUNCTION, c"D3D12SerializeVersionedRootSignature") else {
        tracing::warn!("no host d3d12.dll to serialize root signatures");
        return E_NOTIMPL;
    };
    // SAFETY: the export has this signature; it takes what the title passed.
    unsafe { std::mem::transmute::<usize, SerializeVersioned>(address)(&desc, blob, error) }
}

type Deserialize =
    unsafe extern "system" fn(*const u8, usize, *const Iid, *mut *mut c_void) -> HRESULT;

/// `d3d12_xs!D3D12CreateRootSignatureDeserializer`: our blobs are the
/// host's serialization, so the host's deserializer reads them, and its
/// object (IUnknown, then the description getter) is laid out as the
/// console's. The title's upscaler asks with the PC interface id.
pub extern "system" fn create_deserializer(
    blob: *const u8,
    size: usize,
    iid: *const Iid,
    out: *mut *mut c_void,
) -> HRESULT {
    if blob.is_null() || size == 0 || iid.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    #[cfg(windows)]
    if object::is(iid, &[VERSIONED_DESERIALIZER_IID])
        && let Some(cfg) = crate::agility::device_configuration()
    {
        use windows::core::Interface;
        // SAFETY: `blob` has `size` readable bytes, `iid` and `out` are non-null.
        return unsafe {
            (Interface::vtable(cfg).CreateVersionedRootSignatureDeserializer)(
                cfg.as_raw(),
                blob.cast(),
                size,
                iid.cast(),
                out,
            )
            .0
        };
    }
    static FUNCTION: OnceLock<Option<usize>> = OnceLock::new();
    let Some(address) = host_export(&FUNCTION, c"D3D12CreateRootSignatureDeserializer") else {
        tracing::warn!("no host d3d12.dll to deserialize root signatures");
        return E_NOTIMPL;
    };
    // SAFETY: the export has this signature; it takes what the title passed.
    unsafe { std::mem::transmute::<usize, Deserialize>(address)(blob, size, iid, out) }
}

#[repr(C)]
struct RootSignature {
    object: Object,
    /// The serialized form, kept for translating pipelines later.
    blob: Vec<u8>,
}

/// Device method.
pub(crate) extern "system" fn create(
    _: This,
    _nodes: u32,
    blob: *const u8,
    size: usize,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if blob.is_null() || size == 0 {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes `size` bytes.
    let blob = unsafe { std::slice::from_raw_parts(blob, size) }.to_vec();
    tracing::debug!(size, "root signature");
    let root = Box::new(RootSignature {
        object: Object::new(&FUNCTIONS),
        blob,
    });
    object::hand_out(ROOT_SIGNATURE, root, iid, &ROOT_SIGNATURE_IIDS, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &ROOT_SIGNATURE_IIDS).then_some(this);
    object::answer(ROOT_SIGNATURE, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<RootSignature>(this)
}

/// IUnknown 3, object 4, device child 1.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<ROOT_SIGNATURE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{S_OK, slot};

    /// One 32-bit constant at b0, serialized by the host, then created.
    #[cfg(windows)]
    #[test]
    fn host_serialized_blobs_create_root_signatures() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_ROOT_CONSTANTS, D3D12_ROOT_PARAMETER, D3D12_ROOT_PARAMETER_0,
            D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS, D3D12_SHADER_VISIBILITY_ALL,
        };
        let parameter = D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Num32BitValues: 1,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let desc = Desc {
            parameter_count: 1,
            parameters: (&raw const parameter).cast(),
            sampler_count: 0,
            samplers: std::ptr::null(),
            flags: 0x0100_0001,
        };
        let (mut blob, mut error) = (std::ptr::null_mut(), std::ptr::null_mut());
        assert_eq!(serialize(&desc, 1, &mut blob, &mut error), S_OK);
        let blob = blob.cast_const().cast::<Object>();
        let data = slot::<extern "system" fn(This) -> *const u8>(blob, 0x18)(blob);
        let size = slot::<extern "system" fn(This) -> usize>(blob, 0x20)(blob);
        assert!(size > 0);
        let null = std::ptr::null();
        let mut root = null;
        assert_eq!(
            create(null, 0, data, size, &ROOT_SIGNATURE_IIDS[0], &mut root),
            S_OK
        );
        assert_eq!(slot::<extern "system" fn(This) -> u32>(root, 0x10)(root), 0);
        slot::<extern "system" fn(This) -> u32>(blob, 0x10)(blob);
    }

    /// The host's deserializer reads our blobs back (the upscaler's call).
    #[cfg(windows)]
    #[test]
    fn our_blobs_deserialize_on_the_host() {
        use windows::Win32::Graphics::Direct3D12::ID3D12RootSignatureDeserializer;
        use windows::core::Interface;
        let desc = VersionedDesc {
            version: 1,
            desc: Desc {
                parameter_count: 0,
                parameters: std::ptr::null(),
                sampler_count: 0,
                samplers: std::ptr::null(),
                flags: 1,
            },
        };
        let (mut blob, mut error) = (std::ptr::null_mut(), std::ptr::null_mut());
        assert_eq!(serialize_versioned(&desc, &mut blob, &mut error), S_OK);
        let blob = blob.cast_const().cast::<Object>();
        let data = slot::<extern "system" fn(This) -> *const u8>(blob, 0x18)(blob);
        let size = slot::<extern "system" fn(This) -> usize>(blob, 0x20)(blob);
        let iid: Iid = ID3D12RootSignatureDeserializer::IID.to_u128().to_be_bytes();
        let iid = guid(
            u32::from_be_bytes(iid[0..4].try_into().unwrap()),
            u16::from_be_bytes(iid[4..6].try_into().unwrap()),
            u16::from_be_bytes(iid[6..8].try_into().unwrap()),
            iid[8..16].try_into().unwrap(),
        );
        let mut out = std::ptr::null_mut();
        assert_eq!(create_deserializer(data, size, &iid, &mut out), S_OK);
        // SAFETY: the host handed out this interface.
        let deserializer = unsafe { ID3D12RootSignatureDeserializer::from_raw(out) };
        // SAFETY: valid while the deserializer lives.
        let read = unsafe { &*deserializer.GetRootSignatureDesc() };
        assert_eq!((read.NumParameters, read.Flags.0), (0, 1));
        slot::<extern "system" fn(This) -> u32>(blob, 0x10)(blob);
    }

    /// Version 1.0 through the versioned entry point, with a console flag.
    #[cfg(windows)]
    #[test]
    fn versioned_descriptions_serialize_on_the_host() {
        let desc = VersionedDesc {
            version: 1,
            desc: Desc {
                parameter_count: 0,
                parameters: std::ptr::null(),
                sampler_count: 0,
                samplers: std::ptr::null(),
                flags: 0x0200_0001,
            },
        };
        let (mut blob, mut error) = (std::ptr::null_mut(), std::ptr::null_mut());
        assert_eq!(serialize_versioned(&desc, &mut blob, &mut error), S_OK);
        let blob = blob.cast_const().cast::<Object>();
        assert!(slot::<extern "system" fn(This) -> usize>(blob, 0x20)(blob) > 0);
        slot::<extern "system" fn(This) -> u32>(blob, 0x10)(blob);
        assert_eq!(
            serialize_versioned(std::ptr::null(), &mut blob.cast_mut().cast(), &mut error),
            E_INVALIDARG
        );
    }

    /// SM 6.6 directly-indexed heap flags (`0x401`, `0xc00`, `0xc01`) must
    /// serialize on Windows 10 via Agility SDK `ID3D12DeviceConfiguration`
    /// even before any `ID3D12Device` is created.
    #[cfg(windows)]
    #[test]
    fn sm66_directly_indexed_flags_serialize_through_agility_sdk() {
        use windows::Win32::Graphics::Direct3D12::{
            ID3D12RootSignatureDeserializer, ID3D12VersionedRootSignatureDeserializer,
        };
        use windows::core::Interface;

        if crate::agility::device_configuration().is_none() {
            eprintln!("no bundled Agility SDK D3D12Core.dll; skipping SM 6.6 root sig test");
            return;
        }

        let to_iid = |g: windows::core::GUID| -> Iid {
            let b = g.to_u128().to_be_bytes();
            guid(
                u32::from_be_bytes(b[0..4].try_into().unwrap()),
                u16::from_be_bytes(b[4..6].try_into().unwrap()),
                u16::from_be_bytes(b[6..8].try_into().unwrap()),
                b[8..16].try_into().unwrap(),
            )
        };
        let iid_v10 = to_iid(ID3D12RootSignatureDeserializer::IID);
        let iid_ver = to_iid(ID3D12VersionedRootSignatureDeserializer::IID);

        for flags in [0x0401_u32, 0x0c00, 0x0c01] {
            let desc = VersionedDesc {
                version: 2,
                desc: Desc {
                    parameter_count: 0,
                    parameters: std::ptr::null(),
                    sampler_count: 0,
                    samplers: std::ptr::null(),
                    flags,
                },
            };
            let (mut blob, mut error) = (std::ptr::null_mut(), std::ptr::null_mut());
            assert_eq!(
                serialize_versioned(&desc, &mut blob, &mut error),
                S_OK,
                "serialize_versioned failed for SM 6.6 flags {flags:#x}"
            );
            assert!(!blob.is_null());
            let blob = blob.cast_const().cast::<Object>();
            let data = slot::<extern "system" fn(This) -> *const u8>(blob, 0x18)(blob);
            let size = slot::<extern "system" fn(This) -> usize>(blob, 0x20)(blob);
            assert!(size > 0);

            let mut d_v10 = std::ptr::null_mut();
            assert_eq!(create_deserializer(data, size, &iid_v10, &mut d_v10), S_OK);
            assert!(!d_v10.is_null());
            // SAFETY: COM interface returned by create_deserializer.
            let _v10 = unsafe { ID3D12RootSignatureDeserializer::from_raw(d_v10) };

            let mut d_ver = std::ptr::null_mut();
            assert_eq!(create_deserializer(data, size, &iid_ver, &mut d_ver), S_OK);
            assert!(!d_ver.is_null());
            // SAFETY: COM interface returned by create_deserializer.
            let ver = unsafe { ID3D12VersionedRootSignatureDeserializer::from_raw(d_ver) };
            // SAFETY: valid while `ver` lives.
            let read = unsafe { &*ver.GetUnconvertedRootSignatureDesc() };
            assert_eq!(read.Version.0, 2);
            // SAFETY: version 2 selects Desc_1_1.
            assert_eq!(unsafe { read.Anonymous.Desc_1_1.Flags.0 as u32 }, flags);

            slot::<extern "system" fn(This) -> u32>(blob, 0x10)(blob);
        }

        // V1.0 entry point (`D3D12SerializeRootSignature`) also routes through Agility.
        let v10_desc = Desc {
            parameter_count: 0,
            parameters: std::ptr::null(),
            sampler_count: 0,
            samplers: std::ptr::null(),
            flags: 0x0401,
        };
        let (mut blob, mut error) = (std::ptr::null_mut(), std::ptr::null_mut());
        assert_eq!(serialize(&v10_desc, 1, &mut blob, &mut error), S_OK);
        assert!(!blob.is_null());
        let blob = blob.cast_const().cast::<Object>();
        assert!(slot::<extern "system" fn(This) -> usize>(blob, 0x20)(blob) > 0);
        slot::<extern "system" fn(This) -> u32>(blob, 0x10)(blob);
    }
}
