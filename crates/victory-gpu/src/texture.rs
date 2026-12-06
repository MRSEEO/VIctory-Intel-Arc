//! Texture contents the title writes itself (decision 0007, "Texture
//! memory"): streamed pages, layout-library copies, movie frames, glyph
//! atlases. Such a texture lives in console memory in its tiled layout;
//! before a submission samples its host copy, the memory is detiled into a
//! staging buffer when its content changed, and the staging buffer is
//! copied into the host texture.
//!
//! "Changed" means a page of the memory was written since the last detiling
//! ([`crate::watch`]), in write-watched memory; in physical-page views,
//! which cannot be watched, a content hash of the whole memory at every
//! submission that samples it.
//!
//! shortcut: a change detiles the whole texture, not the pages written.
//! Only textures read through descriptor tables are brought up to date
//! (directly indexed views are not known per draw); plane 0 is uploaded
//! (every mip and array slice), depth and stencil planes are not.

use std::cell::Cell;
use std::sync::{Arc, Mutex, OnceLock};

use crate::turbo::{FastMap, FastSet};

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32_UINT};
use windows::core::{Error, Interface, Result, s};

use crate::host::{HostList, host};
use crate::object::This;

pub(crate) mod ahead;

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

thread_local! {
    /// Set by `draw::heap_textures` while staging speculative bindless textures
    /// so `pool::staging` defers fresh OS upload-block growth under commit pressure.
    pub(crate) static SPECULATIVE: Cell<bool> = const { Cell::new(false) };
    /// Set by [`alias`] when it records its compute read pass (`CS_AliasRead`),
    /// so [`crate::draw::State::bind`] invalidates cached host heap, root
    /// signature, and pipeline bindings before the calling draw or dispatch.
    static ALIAS_COMPUTE_USED: Cell<bool> = const { Cell::new(false) };
}

/// Returns whether [`alias`] ran its compute read pass on this thread since
/// the last check, clearing the flag.
pub(crate) fn take_compute_used() -> bool {
    ALIAS_COMPUTE_USED.with(|f| f.replace(false))
}

/// Whether [`alias`] reads eligible 32-bit 2D / 2DArray source textures into
/// the staging buffer via a bit-exact compute shader (`CS_AliasRead`) instead
/// of `CopyTextureRegion(buffer <- texture)` (`VICTORY_ALIAS_COMPUTE=0`
/// disables for A/B testing).
fn alias_compute_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ALIAS_COMPUTE").is_none_or(|v| v != "0"))
}

/// A texture's upload state: the staging buffer laid out as the host
/// texture's subresources, and what was last detiled.
pub(crate) struct Staging {
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    layout: victory_formats::texture::Layout,
    /// Title mips per array slice (`level0 + host.MipLevels`).
    mips: u32,
    /// First title mip present in the host texture (`copy.base` from `VICTORY_TEXTURE_DROP_MIPS`).
    level0: u32,
    /// The first of them that is uploaded (`>= level0`), and the bytes of title
    /// memory read for it and the smaller ones.
    first: u32,
    size: usize,
    /// The staging buffer's bytes (counted in `STAGED` while it lives).
    bytes: u64,
    memory: *const u8,
    last: Mutex<Last>,
    /// When a list last recorded a use of it (`crate::host::moment`).
    used: std::sync::atomic::AtomicU64,
    /// Backed by `crate::tiles` reserved resource (levels mapped on demand).
    on_demand: bool,
    /// Last `[first_viewed, next_start_limit]` used when detiling an `on_demand` texture.
    judged: [std::sync::atomic::AtomicU64; 2],
}

/// What a texture's staging buffer holds: the hash of the memory detiled
/// (memory not watched), or the write-watch asking it was detiled after.
struct Last {
    current: Arc<StagingVersion>,
    previous: Option<(Arc<StagingVersion>, VersionReserve)>,
    sealed: bool,
    ready: bool,
    uploaded: Option<std::sync::Weak<crate::resource::HostTexture>>,
    hash: Option<blake3::Hash>,
    asked: u64,
    /// The frame a partly mapped texture was last read in.
    partial: Option<u64>,
    /// Until this frame a guarded texture is hashed at every check: its first
    /// checks and after the hash found a change the guard did not see (`hot_textures`).
    hot_until: u64,
    /// Host mip bitmask held in `current` when `on_demand` is true (`u32::MAX` otherwise).
    held_host_mips: u32,
}

struct StagingVersion {
    buffer: ID3D12Resource,
    _piece: Option<crate::pool::StagingPiece>,
    offset: u64,
    data: usize,
    bytes: u64,
    fence: std::sync::atomic::AtomicU64,
    _live: VersionReserve,
}

static VERSION_RESERVE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

struct VersionReserve(&'static std::sync::atomic::AtomicU64, u64);

impl VersionReserve {
    fn take(counter: &'static std::sync::atomic::AtomicU64, bytes: u64, limit: u64) -> Option<Self> {
        use std::sync::atomic::Ordering::Relaxed;
        counter
            .fetch_update(Relaxed, Relaxed, |used| {
                used.checked_add(bytes).filter(|&total| total <= limit)
            })
            .ok()?;
        Some(Self(counter, bytes))
    }
}

impl Drop for VersionReserve {
    fn drop(&mut self) {
        self.0.fetch_sub(self.1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Frames a guarded texture is hashed at every check from its first check, and
/// after the hash found a change the guard did not see.
const HOT_FRAMES: u64 = 64;

/// Whether a guarded texture whose memory changed without triggering the write
/// guard (e.g. written through another physical-page view, such as boot logos or
/// animated loading rings) is hashed every frame for [`HOT_FRAMES`] frames instead
/// of every eighth frame (`VICTORY_TEXTURE_HOT=0` disables).
fn hot_textures() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_HOT").is_none_or(|v| v != "0"))
}

// SAFETY: the staging mapping is written only at submission, under
// `last`'s lock; the title memory is only read.
unsafe impl Send for Staging {}
// SAFETY: as above.
unsafe impl Sync for Staging {}

static STAGING: Mutex<Option<FastMap<usize, Arc<Staging>>>> = Mutex::new(None);

const ALIAS_READ_SOURCE: &str = r#"
#define RS "DescriptorTable(SRV(t0)), UAV(u0), RootConstants(num32BitConstants=6, b0)"
Texture2DArray<uint> src : register(t0);
RWByteAddressBuffer dst : register(u0);
cbuffer Part : register(b0) {
    uint width;
    uint height;
    uint pitch;
    uint base_offset;
    uint mip;
    uint slice;
}

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= width || id.y >= height) return;
    uint texel = src.Load(int4(int(id.x), int(id.y), int(slice), int(mip)));
    dst.Store(base_offset + id.y * pitch + id.x * 4u, texel);
}
"#;

struct AliasReader {
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
}

// SAFETY: immutable D3D12 root signature and compute PSO are free-threaded.
unsafe impl Send for AliasReader {}
// SAFETY: as above.
unsafe impl Sync for AliasReader {}

fn alias_reader() -> Option<&'static AliasReader> {
    static READER: OnceLock<Option<AliasReader>> = OnceLock::new();
    READER
        .get_or_init(|| match make_alias_reader() {
            Ok(reader) => Some(reader),
            Err(error) => {
                tracing::warn!(%error, "alias: could not create CS_AliasRead compute pipeline");
                None
            }
        })
        .as_ref()
}

fn make_alias_reader() -> Result<AliasReader> {
    let device = &host().ok_or_else(Error::empty)?.device;
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: source and entry/target strings live for the call; out pointers are ours.
    let result = unsafe {
        D3DCompile(
            ALIAS_READ_SOURCE.as_ptr().cast(),
            ALIAS_READ_SOURCE.len(),
            s!("alias-read"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(error) = result {
        if let Some(errors) = errors {
            // SAFETY: the compiler blob owns its bytes.
            let text = unsafe {
                std::slice::from_raw_parts(errors.GetBufferPointer().cast(), errors.GetBufferSize())
            };
            tracing::warn!(
                message = %String::from_utf8_lossy(text),
                "alias: CS_AliasRead shader compilation failed"
            );
        }
        return Err(error);
    }
    let code = code.ok_or_else(Error::empty)?;
    // SAFETY: compiled DXBC blob holds the shader and embedded root signature.
    unsafe {
        let bytes =
            std::slice::from_raw_parts(code.GetBufferPointer().cast(), code.GetBufferSize());
        let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
        let pipeline = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: bytes.as_ptr().cast(),
                BytecodeLength: bytes.len(),
            },
            ..Default::default()
        })?;
        crate::host::name(&root, || "CS_AliasRead root".to_owned());
        crate::host::name(&pipeline, || "CS_AliasRead pso".to_owned());
        Ok(AliasReader { root, pipeline })
    }
}

/// Creates a 1-descriptor shader-visible `Texture2DArray<uint>` SRV covering all
/// mips and array slices of `from` when `from` is eligible for `CS_AliasRead`.
fn make_alias_srv(
    device: &ID3D12Device,
    from: &ID3D12Resource,
    desc: &D3D12_RESOURCE_DESC,
) -> Option<ID3D12DescriptorHeap> {
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || desc.SampleDesc.Count > 1
        || desc.MipLevels == 0
        || desc.DepthOrArraySize == 0
        || desc.Flags.0 & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 != 0
        || !matches!(desc.Format, DXGI_FORMAT_R32_UINT | DXGI_FORMAT_R32_TYPELESS)
    {
        return None;
    }
    // SAFETY: `device` and `from` are live D3D12 objects.
    let heap: ID3D12DescriptorHeap = unsafe {
        device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 1,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            ..Default::default()
        })
    }
    .ok()?;
    let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                MostDetailedMip: 0,
                MipLevels: u32::from(desc.MipLevels),
                FirstArraySlice: 0,
                ArraySize: u32::from(desc.DepthOrArraySize),
                PlaneSlice: 0,
                ResourceMinLODClamp: 0.0,
            },
        },
    };
    // SAFETY: `heap` holds 1 CBV/SRV/UAV descriptor; `srv` matches `from`.
    unsafe {
        device.CreateShaderResourceView(
            from,
            Some(&srv),
            heap.GetCPUDescriptorHandleForHeapStart(),
        );
    }
    crate::host::name(&heap, || {
        format!(
            "alias srv {}x{} m{} a{}",
            desc.Width, desc.Height, desc.MipLevels, desc.DepthOrArraySize
        )
    });
    Some(heap)
}

/// The buffer a texture the host writes is copied through into the texture
/// of a view the title placed in its memory in another format
/// ([`alias`]): every level of every layer as each of the two formats lays
/// it out for a copy (the same bytes: the texels are as wide), the written
/// texture's layout first.
struct Through {
    buffer: ID3D12Resource,
    source_title: usize,
    source_raw: usize,
    mips: u32,
    compute_srv: Option<ID3D12DescriptorHeap>,
    parts: Vec<(
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    )>,
}

/// The most levels times layers [`alias`] copies (a cube of nine levels).
const ALIAS_PARTS: u32 = 54;

// SAFETY: device-local buffer and immutable 1-descriptor heap used on lists only.
unsafe impl Send for Through {}
// SAFETY: as above.
unsafe impl Sync for Through {}

/// The copy buffers of [`alias`], by the placed view's texture.
static THROUGH: Mutex<Option<FastMap<usize, Arc<Through>>>> = Mutex::new(None);

/// Brings `placed`, the texture of a view the title placed in the memory
/// of `source` in another format (`crate::resource::alias_of`), up to date
/// with what the host wrote to `source`: the texels of every level and
/// layer are copied as they are, through a buffer (the host copies between
/// two formats of one texel width in no other way). Recorded the first time
/// the list reads the view
/// and again whenever the list used `source` in another way since (wrote
/// it, or read it itself). Leaves `placed` in the copy destination state,
/// as [`upload`] does. False if the copy cannot be made: the caller fills
/// the texture from title memory, as before.
pub(crate) fn alias(list: &HostList, placed: This, source: This) -> bool {
    const TARGET_OR_UNORDERED: u32 = 0x4 | 0x8;
    const NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;
    const PIXEL_SHADER_RESOURCE: u32 = 0x80;
    const COPY_DEST: u32 = 0x400;
    const COPY_SOURCE: u32 = 0x800;
    let (Some(to), Some(from)) = (
        crate::resource::host_resource(placed),
        crate::resource::host_resource(source),
    ) else {
        return false;
    };
    let Some(host) = host() else { return false };
    let source_raw = from.as_raw() as usize;
    let through = {
        let mut map = THROUGH.lock().unwrap_or_else(|e| e.into_inner());
        let map = map.get_or_insert_with(FastMap::default);
        match map
            .get(&(placed as usize))
            .filter(|t| t.source_title == source as usize && t.source_raw == source_raw)
        {
            Some(through) => through.clone(),
            None => {
                // SAFETY: live textures.
                let (of_from, of_to) = unsafe { (from.GetDesc(), to.GetDesc()) };
                // Levels times layers (a volume's slices are one part).
                let count = |d: &D3D12_RESOURCE_DESC| {
                    let layers = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                        1
                    } else {
                        u32::from(d.DepthOrArraySize)
                    };
                    u32::from(d.MipLevels) * layers
                };
                let parts = count(&of_from);
                if parts == 0 || parts > ALIAS_PARTS || parts != count(&of_to) {
                    return false;
                }
                let mut rows = [(); 2]
                    .map(|()| vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); parts as usize]);
                let mut bytes = [0u64; 2];
                // SAFETY: plain queries; the out pointers are ours and
                // hold `parts` layouts each.
                unsafe {
                    host.device.GetCopyableFootprints(
                        &of_from,
                        0,
                        parts,
                        0,
                        Some(rows[0].as_mut_ptr()),
                        None,
                        None,
                        Some(&mut bytes[0]),
                    );
                    host.device.GetCopyableFootprints(
                        &of_to,
                        0,
                        parts,
                        0,
                        Some(rows[1].as_mut_ptr()),
                        None,
                        None,
                        Some(&mut bytes[1]),
                    );
                }
                let alike = rows[0].iter().zip(&rows[1]).all(|(a, b)| {
                    let (fa, fb) = (a.Footprint, b.Footprint);
                    a.Offset == b.Offset
                        && (fa.Width, fa.Height, fa.Depth, fa.RowPitch)
                            == (fb.Width, fb.Height, fb.Depth, fb.RowPitch)
                });
                if bytes[0] == 0 || bytes[0] != bytes[1] || !alike {
                    return false;
                }
                let Some(buffer) = host.uav_buffer(bytes[0]) else {
                    return false;
                };
                crate::host::name(&buffer, || {
                    format!(
                        "alias copy {}x{} f{} to f{}",
                        of_from.Width, of_from.Height, of_from.Format.0, of_to.Format.0
                    )
                });
                let compute_eligible = alias_compute_enabled()
                    && bytes[0] <= u64::from(u32::MAX)
                    && rows[0].iter().all(|r| {
                        r.Offset.is_multiple_of(4)
                            && r.Footprint.RowPitch.is_multiple_of(4)
                            && r.Footprint.Depth == 1
                    })
                    && alias_reader().is_some();
                let compute_srv = compute_eligible
                    .then(|| make_alias_srv(&host.device, &from, &of_from))
                    .flatten();
                tracing::info!(
                    view = ?placed,
                    texture = ?source,
                    width = of_from.Width,
                    height = of_from.Height,
                    parts,
                    written_as = of_from.Format.0,
                    read_as = of_to.Format.0,
                    compute_read = compute_srv.is_some(),
                    "a view placed in the memory of a texture the host writes, in another format: read from that texture by a copy on the host"
                );
                let [of_written, of_read] = rows;
                let through = Arc::new(Through {
                    buffer,
                    source_title: source as usize,
                    source_raw,
                    mips: u32::from(of_from.MipLevels).max(1),
                    compute_srv,
                    parts: of_written.into_iter().zip(of_read).collect(),
                });
                map.insert(placed as usize, through.clone());
                through
            }
        }
    };
    let reader = through
        .compute_srv
        .as_ref()
        .and_then(|srv| alias_reader().map(|r| (r, srv)));
    let src_state = if reader.is_some() {
        NON_PIXEL_SHADER_RESOURCE
    } else {
        COPY_SOURCE
    };
    let first = list.first_use(placed as usize);
    list.end_render_pass();
    list.flush_pending_clears();
    list.flush_buffer_barriers();
    // The source's first use in the list records nothing (its prelude
    // brings it to the state); a use in another way since the last copy
    // shows as a change of state.
    let before = list.transition(source, src_state).map(|(texture, before)| {
        let state = crate::host::legal_state(&texture, src_state);
        let barrier = crate::host::transition(
            &texture,
            D3D12_RESOURCE_STATES(before as i32),
            D3D12_RESOURCE_STATES(state as i32),
        );
        // SAFETY: an open list and a live texture.
        unsafe { list.list.ResourceBarrier(&[barrier]) };
        before
    });
    if !first && before.is_none() {
        return true;
    }
    card_writes(list, placed, &to, None);
    let to_before = list.transition(placed, COPY_DEST).map(|(texture, before)| {
        let state = crate::host::legal_state(&texture, COPY_DEST);
        let barrier = crate::host::transition(
            &texture,
            D3D12_RESOURCE_STATES(before as i32),
            D3D12_RESOURCE_STATES(state as i32),
        );
        // SAFETY: an open list and a live texture.
        unsafe { list.list.ResourceBarrier(&[barrier]) };
        before
    });
    let part = |texture: &ID3D12Resource, index: usize| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index as u32,
        },
    };
    let rows = |row: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(&through.buffer) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: *row,
        },
    };
    let (common, unordered, read, written) = (
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    #[cfg(feature = "diagnostics")]
    list.note_op(|| format!("alias copy of {source:?} into {placed:?}"));
    list.note_dred(|| {
        use std::sync::atomic::Ordering::Relaxed;
        // SAFETY: live D3D12 textures and staging buffer.
        let (fd, td, bd) = unsafe { (from.GetDesc(), to.GetDesc(), through.buffer.GetDesc()) };
        let (fk, fs, fni) = crate::resource::made_copy(source).map_or((0usize, u32::MAX, false), |c| {
            (
                Arc::as_ptr(&c) as usize,
                c.state.load(Relaxed),
                c.needs_init.load(Relaxed),
            )
        });
        let (tk, ts, tni) = crate::resource::made_copy(placed).map_or((0usize, u32::MAX, false), |c| {
            (
                Arc::as_ptr(&c) as usize,
                c.state.load(Relaxed),
                c.needs_init.load(Relaxed),
            )
        });
        format!(
            "tex_alias_src {source:?}->{placed:?} {}x{} f{}->f{} p={} cs={} ff={:#x} tf={:#x} fk={fk:#x} fb={before:?} fr={fs:#x} fni={fni} tk={tk:#x} tb={to_before:?} tr={ts:#x} tni={tni} first={first} bw={}",
            fd.Width,
            fd.Height,
            fd.Format.0,
            td.Format.0,
            through.parts.len(),
            reader.is_some(),
            fd.Flags.0,
            td.Flags.0,
            bd.Width
        )
    });
    if let Some((reader, srv)) = reader {
        ALIAS_COMPUTE_USED.with(|f| f.set(true));
        list.keep(srv);
        // SAFETY: an open list and live resources; `from` is in
        // `NON_PIXEL_SHADER_RESOURCE`, `through.buffer` rests in `COMMON`
        // between alias copies, and each subresource part writes a disjoint
        // byte range matching `GetCopyableFootprints`.
        unsafe {
            let dst_va = through.buffer.GetGPUVirtualAddress();
            list.list
                .ResourceBarrier(&[crate::host::transition(&through.buffer, common, unordered)]);
            list.list.SetDescriptorHeaps(&[Some(srv.clone())]);
            list.list.SetComputeRootSignature(&reader.root);
            list.list.SetPipelineState(&reader.pipeline);
            list.list
                .SetComputeRootDescriptorTable(0, srv.GetGPUDescriptorHandleForHeapStart());
            list.list.SetComputeRootUnorderedAccessView(1, dst_va);
            for (index, (of_written, _)) in through.parts.iter().enumerate() {
                let f = of_written.Footprint;
                if f.Width == 0 || f.Height == 0 {
                    continue;
                }
                let mip = (index as u32) % through.mips;
                let slice = (index as u32) / through.mips;
                let constants = [
                    f.Width,
                    f.Height,
                    f.RowPitch,
                    of_written.Offset as u32,
                    mip,
                    slice,
                ];
                list.list
                    .SetComputeRoot32BitConstants(2, 6, constants.as_ptr().cast(), 0);
                list.list
                    .Dispatch(f.Width.div_ceil(8), f.Height.div_ceil(8), 1);
            }
            list.list
                .ResourceBarrier(&[crate::host::transition(&through.buffer, unordered, read)]);
        }
    } else {
        // SAFETY: an open list and live resources; the buffer is as big as
        // the footprints and rests in the common state between copies.
        unsafe {
            list.list
                .ResourceBarrier(&[crate::host::transition(&through.buffer, common, written)]);
            for (index, (of_written, _)) in through.parts.iter().enumerate() {
                list.list
                    .CopyTextureRegion(&rows(of_written), 0, 0, 0, &part(&from, index), None);
            }
            list.list
                .ResourceBarrier(&[crate::host::transition(&through.buffer, written, read)]);
        }
    }
    list.note_dred(|| format!("tex_alias_dst {source:?}->{placed:?} p={}", through.parts.len()));
    // SAFETY: as above; `through.buffer` is now in `COPY_SOURCE` and `to` in `COPY_DEST`.
    unsafe {
        for (index, (_, of_read)) in through.parts.iter().enumerate() {
            list.list
                .CopyTextureRegion(&part(&to, index), 0, 0, 0, &rows(of_read), None);
        }
        list.list
            .ResourceBarrier(&[crate::host::transition(&through.buffer, read, common)]);
    }
    list.keep(&through.buffer);
    if let Some(copy) = crate::resource::made_copy(placed) {
        list.note_direct_texture_upload(copy, 0);
    }
    // A draw that also writes the source (or samples it in a pixel shader from
    // an earlier descriptor in the same draw) needs it in that state again;
    // after a write the next read of the alias then copies once more.
    if let Some(before) = before
        && before & (TARGET_OR_UNORDERED | PIXEL_SHADER_RESOURCE) != 0
    {
        crate::list::ensure_state(list, source, before);
    }
    list.note_dred_done();
    crate::formatviews::add(crate::formatviews::N::Copies, 1);
    true
}

/// Whether a texture refresh that finds the runtime remapping title memory
/// goes on without waiting for it (`VICTORY_TEXTURE_NO_WAIT=1`; off by
/// default).
///
/// A texture whose memory is all mapped is read in place, under a lock
/// the runtime takes alone while it changes a mapping
/// (`crate::watch::title_memory_reading`), so that no page goes away under
/// the read. While the world streams in the runtime remaps all the time,
/// and each of the frame's 150-360 refreshes waited for it: runs 99-101
/// have 4, 15 and 16 frame lines with over 300 ms of "textures", up to
/// 3,708 ms, and on every one of them the wait for this lock is the whole
/// of it (1,345 of 1,381 ms; 3,630 of 3,708; the write-watch askings 3-12
/// ms, the texture's own lock 0).
///
/// With the switch the refresh asks for the lock without waiting. If the
/// runtime has it, the texture is read through the kernel instead, which
/// needs no lock: it fails if a page is not there, and then the texture is
/// left as it is and read at its next refresh, a frame later. A read
/// through the kernel costs about 0.6 ms a megabyte against 0.3 in place.
///
/// What changes for the picture: a texture that arrives while the runtime
/// is remapping may show a frame later. It never shows partly read.
fn no_wait() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_NO_WAIT").is_some_and(|v| v == "1"))
}

/// Since the last frame-rate line, with [`no_wait`]: refreshes that read
/// through the kernel because title memory was being remapped, and those
/// left for the next refresh because a page was not there.
pub(crate) static UNLOCKED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Since the last frame-rate line, of texture refreshes on every thread, in
/// microseconds: waiting for the texture's own lock (another thread is
/// refreshing the same texture), asking the write watch and the guards,
/// waiting for title memory to hold still (the lock the runtime takes
/// alone while it remaps, `crate::watch::title_memory_reading`), and the
/// refreshes in all.
///
/// While the world streams in, the frame line's "textures" is seconds a
/// frame in some runs and tenths in others for the same megabytes (2,566
/// ms for 110 MB in run 93, 314 ms for 132 MB in run 91; before these
/// counters, runs 81, 83, 85 and 94 each had lines of 1.5-2.9 s), and the
/// submitting thread is not running while it lasts (run 93: 240-310 ms of
/// its own time a frame beside 1,100-1,800 ms of "textures"): it waits.
/// These say for what.
pub(crate) static REFRESH_WAITS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// `f`'s result, its time added to [`REFRESH_WAITS`]' place `slot`.
fn waited<T>(slot: usize, f: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let out = f();
    REFRESH_WAITS[slot].fetch_add(started.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    out
}

thread_local! {
    /// Room to read a texture's memory into: one buffer per submitting
    /// thread. Each texture kept its own, a second copy in memory of every
    /// write-watched or partly mapped texture ever sampled, for the run.
    static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Calls `f` with `size` bytes of this thread's read buffer (their
/// contents are whatever the last texture left).
fn with_read<R>(size: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
    READ.with(|read| {
        let mut read = read.borrow_mut();
        crate::kept::grow(&mut read, size);
        let out = f(&mut read[..size]);
        crate::kept::after_use(&mut read);
        out
    })
}

/// Whether a texture all of whose memory is mapped is read through the
/// kernel's copy instead of in place (`VICTORY_TEXTURE_COPY=1`; off by
/// default). Round 3 of the memory work read every such texture that way
/// to be safe from pages taken away under the read; it cost 0.6 ms per MB
/// against 0.3 in place (90-105 ms a frame while the world streams in, runs
/// 72 and 73, against 20-40), and both runs with it lost the graphics
/// device, for a reason not found. The read in place is safe now for
/// another reason (`crate::watch::title_memory_reading`); this switch is
/// left to tell whether the copy was what lost the device.
fn through_copy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_COPY").is_some_and(|v| v == "1"))
}

/// Calls `f` with the `size` bytes of title memory at `memory`, read
/// through the kernel into this thread's read buffer; pages that are not
/// there read as zeros. The bytes are those a read in place would see.
fn with_title<R>(memory: *const u8, size: usize, f: impl FnOnce(&[u8]) -> R) -> R {
    with_read(size, |read| {
        crate::host::copy_mapped(read.as_mut_ptr(), memory, size, false);
        f(read)
    })
}

/// Staging buffers alive (also those only a list still holds) and their
/// bytes.
static STAGED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

impl StagingVersion {
    fn new(host: &crate::host::Host, bytes: u64, speculative: bool) -> Option<Self> {
        use std::sync::atomic::Ordering::Relaxed;
        let limit = crate::pool::staging_limit();
        let Some(live) = VersionReserve::take(&STAGED[1], bytes, limit) else {
            crate::residency::note_staging_deferred();
            return None;
        };
        let (piece, buffer, offset, data) =
            if let Some((piece, buffer, offset, data)) = crate::pool::staging(host, bytes, speculative) {
                (Some(piece), buffer, offset, data)
            } else {
                if crate::residency::upload_refused()
                    || (speculative && !crate::residency::allow_staging_growth(false))
                {
                    crate::residency::note_staging_deferred();
                    return None;
                }
                let (buffer, data) = host.upload_buffer(bytes)?;
                crate::host::name(&buffer, || "standalone texture staging".into());
                (None, buffer, 0, data)
            };
        STAGED[0].fetch_add(1, Relaxed);
        Some(Self {
            buffer,
            _piece: piece,
            offset,
            data: data as usize,
            bytes,
            fence: std::sync::atomic::AtomicU64::new(0),
            _live: live,
        })
    }

    pub(crate) fn submitted(&self, fence: u64) {
        self.fence.fetch_max(fence, std::sync::atomic::Ordering::Release);
        if let Some(piece) = &self._piece {
            piece.submitted();
        }
    }

    fn reusable_after(version: &Arc<Self>) -> Option<u64> {
        (Arc::strong_count(version) == 1)
            .then(|| version.fence.load(std::sync::atomic::Ordering::Acquire))
    }
}

impl Drop for StagingVersion {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        STAGED[0].fetch_sub(1, Relaxed);
    }
}

/// For the memory line: staging buffers alive, their bytes, and how many
/// of them their texture still has (the others wait for a list's reset).
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 3] {
    use std::sync::atomic::Ordering::Relaxed;
    let kept = STAGING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or(0, |map| map.len() as u64);
    [STAGED[0].load(Relaxed), STAGED[1].load(Relaxed), kept]
}

/// Staging buffers let go as idle since the start, and their bytes.
static LET_GO: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// For the memory line: staging buffers let go as idle, and their bytes.
#[cfg(feature = "diagnostics")]
pub(crate) fn let_go() -> [u64; 2] {
    use std::sync::atomic::Ordering::Relaxed;
    [LET_GO[0].load(Relaxed), LET_GO[1].load(Relaxed)]
}

/// Total live bytes across all active texture staging buffers (for `residency`).
pub(crate) fn live_staging_bytes() -> u64 {
    STAGED[1].load(std::sync::atomic::Ordering::Relaxed)
}

/// Lets go of the staging buffers no list recorded a use of for `IDLE_MS`
/// and `IDLE_FRAMES` frames and no list holds: a staging buffer is system memory the size of its
/// texture, kept so that an unchanged texture is not uploaded again, and
/// those of textures no longer sampled were kept for the run (2,246 of
/// them, 2.1 GB, at the end of run 24). The next list that samples such a
/// texture makes a staging buffer anew, detiles and uploads once more.
/// Called before a submission starts, by the thread that submits.
pub(crate) fn let_go_idle() {
    use std::sync::atomic::Ordering::Relaxed;
    const IDLE_FRAMES: u64 = 4;
    let (mut went, mut bytes) = (0u64, 0u64);
    let mut dropped = Vec::new();
    {
        let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
        let Some(map) = map.as_mut() else {
            return;
        };
        if map.is_empty() {
            return;
        }
        let idle_ms = crate::residency::ram_idle_ms();
        // A list that recorded an upload or a check holds the staging until it
        // is reset: one only the table holds is named by no list, recorded or
        // running.
        let keys: Vec<usize> = map
            .iter()
            .filter(|(_, s)| {
                Arc::strong_count(s) == 1
                    && crate::host::long_ago(s.used.load(Relaxed), idle_ms, IDLE_FRAMES)
            })
            .map(|(&k, _)| k)
            .collect();
        for key in keys {
            if let Some(s) = map.remove(&key) {
                LET_GO[0].fetch_add(1, Relaxed);
                LET_GO[1].fetch_add(s.bytes, Relaxed);
                went += 1;
                bytes += s.bytes;
                dropped.push(s);
            }
        }
    }
    drop(dropped);
    if went > 0 {
        crate::host::trail(|| format!("sweep: {went} staging buffers of textures let go ({} KiB), held by no list", bytes >> 10));
    }
}

/// Textures the host GPU wrote by a copy or resolve: their contents are on
/// the host, not in title memory, which stays as it was.
static HOST_WRITTEN: Mutex<Option<FastSet<usize>>> = Mutex::new(None);

/// A host copy or resolve writes `resource`.
pub(crate) fn host_written(resource: This) {
    let mut set = HOST_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    set.get_or_insert_with(Default::default)
        .insert(resource as usize);
    if let Some(copy) = crate::resource::made_copy(resource) {
        copy.note_gpu_uploaded(0);
    }
}

/// As [`host_written`], marking `resource`'s host copy GPU-ready only once `list`
/// finishes executing on the GPU so bindless slots do not expose uncopied pixels.
pub(crate) fn host_written_on(list: &HostList, resource: This) {
    {
        let mut set = HOST_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
        set.get_or_insert_with(Default::default)
            .insert(resource as usize);
    }
    if let Some(copy) = crate::resource::made_copy(resource) {
        list.note_direct_texture_upload(copy, 0);
    }
}

/// Whether the host GPU wrote `resource` by a copy or resolve
/// ([`host_written`]): its host copy cannot be made again from title
/// memory.
pub(crate) fn host_wrote(resource: usize) -> bool {
    HOST_WRITTEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|set| set.contains(&resource))
}

/// The title released a resource.
pub(crate) fn forget(resource: usize) {
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = map.as_mut() {
        map.remove(&resource);
    }
    let mut set = HOST_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(set) = set.as_mut() {
        set.remove(&resource);
    }
    let mut through = THROUGH.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(through) = through.as_mut() {
        through.remove(&resource);
        through.retain(|_, t| t.source_title != resource);
    }
}

/// Whether `resource`'s host copy takes its contents from title memory:
/// a texture the host GPU does not render to or write.
pub(crate) fn title_written(texture: &ID3D12Resource) -> bool {
    const TARGET_DEPTH_UNORDERED: i32 = 0x7;
    // SAFETY: a live resource.
    unsafe { texture.GetDesc() }.Flags.0 & TARGET_DEPTH_UNORDERED == 0
}

/// Requests the upload of `resource` before this list consumes its host copy.
/// CPU-written movie planes keep their per-list upload.
pub(crate) fn upload(list: &HostList, resource: This, texture: &ID3D12Resource) {
    upload_from(list, resource, texture, 0);
}

/// [`upload`] of the mips from `first` on, the ones a view shows: of a
/// placed texture the title may have no memory for the larger ones, and
/// what lies there is another texture's.
pub(crate) fn upload_from(list: &HostList, resource: This, texture: &ID3D12Resource, first: u32) {
    let host_written = HOST_WRITTEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|set| set.contains(&(resource as usize)));
    // shortcut: a texture the host copied into keeps the host's contents
    // even if the title later writes its memory too.
    if host_written || !list.needs_texture_upload(texture, first) {
        return;
    }
    if let Some(copy) = crate::resource::made_copy(resource).filter(|copy| &copy.texture == texture) {
        ahead::listed(&copy);
    }
    let Some(staging) = staging(resource, texture, first) else {
        return;
    };
    use std::sync::atomic::Ordering::Relaxed;
    staging.used.store(crate::host::moment(), Relaxed);
    // The video decoder (Bink2) cycles CPU-written linear R8_UNORM plane buffers.
    // Give each list its own dedicated upload chunk through its GPU fence and always
    // record `CopyTextureRegion`, eliminating 1-frame-late ring skips and cross-frame
    // overwrites on the shared staging buffer.
    if staging.movie_plane() {
        let (at, len) = staging.memory();
        let footprint = staging.footprints[0].Footprint;
        let pitch = footprint.RowPitch as usize;
        let bytes = pitch * staging.rows[0] as usize;
        let plane = staging.clone();
        let Some(source) = list.plane_upload(bytes as u64, (at, len), move |dst| {
            fill_plane(&plane.layout, at, len, dst, bytes, pitch);
        }) else {
            once!("no upload buffer for a CPU-written movie plane");
            return;
        };
        list.note_texture_upload(texture, first);
        if let Some(copy) = crate::resource::made_copy(resource) {
            list.note_direct_texture_upload(copy, first);
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexUploads, 1);
        const COPY_DEST: u32 = 0x400;
        list.end_render_pass();
        list.flush_pending_clears();
        list.flush_buffer_barriers();
        crate::list::ensure_state(list, resource, COPY_DEST);
        list.init_placed_for_upload(resource, staging.first > staging.level0);
        list.note_dred(|| {
            format!(
                "tex_upload_movie {resource:?} {}x{} f{} m{}",
                footprint.Width, footprint.Height, footprint.Format.0, staging.first
            )
        });
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: staging.subresource(0),
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: borrowed pointer; `list` owns `source` in `plane_uploads` until reset.
            pResource: unsafe { std::mem::transmute_copy(&source) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    ..staging.footprints[0]
                },
            },
        };
        // SAFETY: open list; both locations name live resources.
        unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
        return;
    }
    let Some(copy) = crate::resource::made_copy(resource).filter(|copy| &copy.texture == texture) else {
        return;
    };
    list.note_texture_upload(texture, first);
    list.defer_texture(staging, copy);
}

pub(crate) struct TextureUpload {
    staging: Arc<Staging>,
    version: Arc<StagingVersion>,
    pub(crate) copy: Arc<crate::resource::HostTexture>,
    held_host_mips: u32,
}

impl TextureUpload {
    pub(crate) fn first_mip(&self) -> u32 {
        self.staging.first
    }

    pub(crate) fn held_host_mips(&self) -> u32 {
        self.held_host_mips
    }

    pub(crate) fn memory_start(&self) -> u64 {
        self.staging.memory as u64
    }

    pub(crate) fn partial(&self) -> bool {
        self.staging.first > self.staging.level0
    }

    pub(crate) fn submitted(&self, fence: u64) {
        self.version.submitted(fence);
    }

    pub(crate) fn record(&self, list: &ID3D12GraphicsCommandList) {
        let Self { staging, version, copy, held_host_mips } = self;
        let texture = &copy.texture;
        let copy_mask = copy.tiled.as_ref().map(|t| {
            let packed = t.packed_mask();
            if *held_host_mips & packed != 0 { *held_host_mips | packed } else { *held_host_mips }
        });
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexUploads, 1);
        for (i, footprint) in staging.footprints.iter().enumerate() {
            let subresource = staging.subresource(i);
            if let Some(mask) = copy_mask
                && subresource < 32
                && mask & (1u32 << subresource) == 0
            {
                continue;
            }
            let mut footprint = *footprint;
            footprint.Offset += version.offset;
            let to = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: a borrowed pointer the location never releases.
                pResource: unsafe { std::mem::transmute_copy(texture) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: subresource,
                },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(&version.buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: footprint,
                },
            };
            // SAFETY: an open list; both locations name live resources.
            unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
        }
    }
}

pub(crate) fn card_writes(list: &HostList, resource: This, texture: &ID3D12Resource, level: Option<u32>) {
    let Some(copy) = crate::resource::host_tiled(resource) else {
        return;
    };
    let Some(tiled) = copy.tiled.as_ref() else {
        return;
    };
    let levels = match level {
        Some(level) => tiled.with_level(level.saturating_sub(copy.base)),
        None => tiled.every_level(),
    };
    if levels == 0 {
        return;
    }
    let fresh = tiled.claim(levels);
    let mut unzeroed = if host().is_none() { fresh } else { 0 };
    if fresh != 0
        && let Some(host) = host()
    {
        const COPY_DEST: u32 = 0x400;
        list.end_render_pass();
        list.flush_pending_clears();
        list.flush_buffer_barriers();
        crate::list::ensure_state(list, resource, COPY_DEST);
        // SAFETY: a live resource.
        let d = unsafe { texture.GetDesc() };
        for lvl in (0..u32::from(d.MipLevels).min(32)).filter(|&l| fresh & (1u32 << l) != 0) {
            let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let mut bytes = 0u64;
            // SAFETY: outputs for one subresource.
            unsafe {
                host.device
                    .GetCopyableFootprints(&d, lvl, 1, 0, Some(&mut footprint), None, None, Some(&mut bytes));
            }
            let Some((buffer, data)) = list.upload(host, bytes) else {
                unzeroed |= tiled.with_level(lvl);
                continue;
            };
            // SAFETY: newly allocated upload buffer of `bytes` bytes.
            unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
            let to = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: borrowed pointer the location never releases.
                pResource: unsafe { std::mem::transmute_copy(texture) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: lvl },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: list owns `buffer` until reset.
                pResource: unsafe { std::mem::transmute_copy(&buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
            };
            // SAFETY: open list; both locations name live resources.
            unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
        }
    }
    unzeroed &= fresh;
    if unzeroed != 0 {
        tiled.unclaim(unzeroed);
    }
    let levels = levels & !unzeroed;
    if levels == 0 {
        return;
    }
    let memory = crate::resource::texture_memory(resource).map_or(0, |(m, _)| m as u64);
    list.defer_card_tile_write(copy, levels, fresh & !unzeroed, memory);
}

/// Pure mip-residency classifier for levels-on-demand: determines which console
/// mip levels are held given view floor `first`, neighbor distance `limit`, and
/// a committed-memory predicate. For `SWIZZLE_64KB` mip tails when a neighbor
/// starts `< alignment` away (`limit < alignment`), checks committed bytes up
/// to `limit.min(alignment).min(slice_size)` and marks every tail mip whose
/// byte span fits instead of rejecting the entire mip tail.
fn held_levels_for(
    layout: &victory_formats::texture::Layout,
    self_first: u32,
    first: u64,
    limit: u64,
    is_committed: impl Fn(u64, u64) -> bool,
) -> u32 {
    let mips = &layout.mips;
    if layout.slices != 1 || mips.is_empty() || mips.len() > 32 {
        return u32::MAX;
    }
    let min_level = (first as u32).max(self_first);
    let tail = (layout.first_tail_mip as usize).min(mips.len());
    let there = |from: u64, to: u64| to > from && to <= limit && is_committed(from, to);
    let mut held = 0u32;
    for (level, m) in mips.iter().enumerate().take(tail) {
        let end = if level == 0 { layout.slice_size } else { mips[level - 1].offset };
        if level as u32 >= min_level && there(m.offset, end) {
            held |= 1 << level;
        }
    }
    let tail_block_end = layout.alignment.min(layout.slice_size);
    let tail_end = limit.min(tail_block_end);
    if tail < mips.len() && there(0, tail_end) {
        let full_tail = tail_end >= tail_block_end;
        for level in tail..mips.len() {
            if level as u32 >= min_level {
                let fits = full_tail
                    || mips[level].tail.is_none_or(|t| {
                        let off = u64::from(t.offset);
                        let end = off + if off >= 0x800 { off } else { 256 };
                        end <= tail_end
                    });
                if fits {
                    held |= 1 << level;
                }
            }
        }
    }
    held
}

impl Staging {
    /// The title memory the texture is read from: address and bytes.
    pub(crate) fn memory(&self) -> (usize, usize) {
        (self.memory as usize, self.size)
    }

    pub(crate) fn first_mip(&self) -> u32 {
        self.first
    }

    pub(crate) fn title_bytes(&self) -> u64 {
        self.size as u64
    }

    pub(crate) fn in_flight_bytes(&self) -> u64 {
        self.bytes
    }

    pub(crate) fn is_ahead_eligible(&self, wanted_first: u32) -> bool {
        !self.on_demand && !self.movie_plane() && self.first <= wanted_first
    }

    pub(crate) fn clear_uploaded(&self, release_sealed: bool) {
        let mut last = self.last.lock().unwrap_or_else(|e| e.into_inner());
        last.uploaded = None;
        if release_sealed {
            last.sealed = false;
        }
    }

    /// The mip and the array slice of the `i`th part of the staging buffer.
    fn part(&self, i: usize) -> (u32, u32) {
        let mips = self.mips - self.first;
        (self.first + i as u32 % mips, i as u32 / mips)
    }

    /// The texture's subresource the `i`th part of the staging buffer is.
    fn subresource(&self, i: usize) -> u32 {
        let (mip, slice) = self.part(i);
        let host_mips = self.mips.saturating_sub(self.level0).max(1);
        slice * host_mips + mip.saturating_sub(self.level0)
    }

    /// Whether this staging describes a CPU-written linear 2D `R8_UNORM` video
    /// plane (Bink2 Y/U/V/A ring buffer) that should use a dedicated per-list
    /// upload chunk instead of shared hashed staging.
    fn movie_plane(&self) -> bool {
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8_UNORM;
        let desc = &self.layout.desc;
        desc.dimension == victory_formats::texture::Dimension::Tex2d
            && desc.swizzle.0 == 0
            && desc.depth == 1
            && desc.mips == 1
            && desc.samples == 1
            && self.footprints.len() == 1
            && self.footprints[0].Offset == 0
            && self.footprints[0].Footprint.Format == DXGI_FORMAT_R8_UNORM
    }

    pub(crate) fn take_upload(
        self: &Arc<Self>,
        copy: &Arc<crate::resource::HostTexture>,
    ) -> Option<TextureUpload> {
        let mut last = self.last.lock().unwrap_or_else(|e| e.into_inner());
        let destination = Arc::downgrade(copy);
        if last.uploaded.as_ref().is_some_and(|previous| previous.ptr_eq(&destination))
            && !copy.needs_init.load(std::sync::atomic::Ordering::Acquire)
        {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexSkipped, 1);
            return None;
        }
        if !last.ready {
            // SAFETY: the current range has not been sealed for GPU use.
            // A pooled range may still hold another texture's bytes.
            unsafe { std::ptr::write_bytes(last.current.data as *mut u8, 0, last.current.bytes as usize) };
            last.ready = true;
        }
        last.uploaded = Some(destination);
        last.sealed = true;
        Some(TextureUpload {
            staging: self.clone(),
            version: last.current.clone(),
            copy: copy.clone(),
            held_host_mips: last.held_host_mips,
        })
    }

    fn judgement(&self) -> [u64; 2] {
        let start = self.memory as u64;
        let first = crate::descriptor::host::first_viewed(start).map_or(0, u64::from);
        let limit = crate::descriptor::host::next_start(start, start.saturating_add(self.layout.size))
            .map_or(u64::MAX, |at| at - start);
        [first, limit]
    }

    fn judged(&self) -> [u64; 2] {
        use std::sync::atomic::Ordering::Relaxed;
        [self.judged[0].load(Relaxed), self.judged[1].load(Relaxed)]
    }

    fn held_levels(&self, [first, limit]: [u64; 2], all_committed: bool) -> u32 {
        let size = self.size as u64;
        held_levels_for(&self.layout, self.first, first, limit, |from, to| {
            (all_committed && to <= size)
                || committed(self.memory.wrapping_add(from as usize), (to - from) as usize)
        })
    }

    /// Detiles the texture memory into the staging buffer if it changed
    /// since the last time (and is mapped at all).
    pub(crate) fn refresh(&self) {
        self.refresh_with(true);
    }

    /// Parallel-safe texture refresh for worker threads: completes without waiting
    /// on fences or allocating new pool versions, returning `false` cleanly without
    /// mutating `last` cursors if main-thread work is required.
    pub(crate) fn refresh_parallel(&self) -> bool {
        self.refresh_with(false)
    }

    pub(crate) fn watch_span(&self) -> (usize, usize) {
        let start = self.memory as usize;
        (start, start.saturating_add(self.size))
    }

    pub(crate) fn byte_size(&self) -> usize {
        self.size
    }

    #[cfg(test)]
    pub(crate) fn test_staging(resource: This, texture: &ID3D12Resource, first: u32) -> Option<Arc<Self>> {
        staging(resource, texture, first)
    }

    #[cfg(test)]
    pub(crate) fn test_ready(&self) -> bool {
        self.last.lock().unwrap_or_else(|e| e.into_inner()).ready
    }

    #[cfg(test)]
    pub(crate) fn test_release_title(resource: This) {
        // SAFETY: COM vtable slot 0x10 = IUnknown::Release on a live title resource.
        unsafe {
            let vtbl = *(resource as *const *const *const ());
            let release: extern "system" fn(This) -> u32 =
                std::mem::transmute(*vtbl.byte_add(0x10));
            let _ = release(resource);
        }
    }

    fn refresh_with(&self, allow_wait: bool) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let started = std::time::Instant::now();
        let Some(read) = self.refresh_now_with(allow_wait) else {
            return false;
        };
        let preparing = &crate::host::PREPARING;
        preparing[2].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
        preparing[3].fetch_add(read as u64, Relaxed);
        true
    }

    /// Returns the bytes of title memory read (`None` when deferred to main thread).
    fn refresh_now_with(&self, allow_wait: bool) -> Option<usize> {
        let whole = std::time::Instant::now();
        let mut last = waited(0, || self.last.lock().unwrap_or_else(|e| e.into_inner()));
        let read = self.refresh_timed_with(&mut last, allow_wait)?;
        if last.previous.as_ref()
            .and_then(|(version, _)| StagingVersion::reusable_after(version))
            .is_some_and(|fence| host().is_some_and(|host| host.staging_fence_complete(fence)))
        {
            last.previous = None;
        }
        REFRESH_WAITS[3].fetch_add(whole.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        Some(read)
    }

    fn refresh_timed_with(&self, last: &mut Last, allow_wait: bool) -> Option<usize> {
        let (saved_asked, saved_partial, saved_hash) = (last.asked, last.partial, last.hash);
        if self.on_demand && self.judgement() != self.judged() {
            last.asked = 0;
            last.hash = None;
            last.partial = None;
        }
        let restore = |last: &mut Last| {
            last.asked = saved_asked;
            last.partial = saved_partial;
            last.hash = saved_hash;
        };
        let size = self.size;
        let start = self.memory as usize;
        if let Some((now, written)) = waited(1, || crate::watch::writes(start, start + size, false)) {
            if last.asked != 0 && written.iter().all(|&(_, w)| w <= last.asked) {
                return Some(0);
            }
            let mut outcome = Detile::Done;
            // Read through the copy, which stands unmapped pages: memory of
            // big pools is too slow to ask page by page.
            with_read(size, |read| {
                crate::host::copy_mapped(read.as_mut_ptr(), self.memory, size, false);
                outcome = self.detile_with(last, read, false, allow_wait);
                if outcome == Detile::Done {
                    last.asked = now;
                }
            });
            if outcome == Detile::NeedsMain {
                restore(last);
                return None;
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexWatched, size as u64);
            return Some(size);
        }
        // View memory has no write-watch, and a texture there was hashed
        // whole at every check: 229 MB and 51 ms a frame in a gameplay view
        // where two textures change (run 58). It is guarded now, as buffers
        // in view memory are: a write of the title's to it faults once and
        // is noted, a mapping is announced by the runtime. While neither
        // happened the texture is as it was. What the guard cannot see (a
        // write to the same pages through another view) is still found by
        // the hash, which is taken every eighth frame only, by the
        // texture's address, so the textures take turns.
        // `VICTORY_TEXTURE_GUARD=0` hashes at every check, as before.
        static GUARD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let mut blind = false;
        if *GUARD.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_GUARD").is_none_or(|v| v != "0"))
            && let Some((now, written)) = waited(1, || crate::watch::writes(start, start + size, true))
        {
            const HASH_EVERY: u64 = 8;
            let unwritten = last.asked != 0 && written.iter().all(|&(_, w)| w <= last.asked);
            last.asked = now;
            let frame = crate::frame::current();
            let turn = frame.wrapping_add((start >> 16) as u64).is_multiple_of(HASH_EVERY);
            if last.hot_until == 0 {
                last.hot_until = frame + HOT_FRAMES;
            }
            let hot = hot_textures() && frame < last.hot_until;
            if unwritten && !turn && !hot {
                return Some(0);
            }
            blind = unwritten;
        }
        let found_blind = |last: &mut Last| {
            if blind && hot_textures() {
                last.hot_until = crate::frame::current() + HOT_FRAMES;
            }
        };
        // From here on the texture's memory may be read in place. Held until
        // that read is done: the runtime changes what title memory shows
        // only with this taken alone, so what `committed` finds mapped
        // stays mapped (see `crate::watch::title_memory_reading`; without
        // it a page went between the asking and the read in runs 71 and
        // 74).
        let _mapped = if no_wait() {
            // Not waited for: while the runtime remaps title memory the
            // texture is read through the kernel instead, whole or not at
            // all (`no_wait`).
            let Some(mapped) = crate::watch::title_memory_reading_now(start, size) else {
                return self.refresh_unlocked_with(last, size, allow_wait, (saved_asked, saved_partial, saved_hash));
            };
            mapped
        } else {
            waited(2, || crate::watch::title_memory_reading(start, size))
        };
        if !committed(self.memory, size) {
            // Partly mapped: a streamed texture with only some mips' pages
            // there, the usual state while it streams in. Read through the
            // copy, which stands unmapped pages (zeros), and upload what
            // is there; nothing at all mapped changes nothing.
            // Throttle the expensive scan while the journal reports no writes or remaps.
            let frame = crate::frame::current();
            if blind && last.partial.is_some_and(|at| frame < at + 30) {
                return Some(0);
            }
            last.partial = Some(frame);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
            let mut needs_main = false;
            let changed = with_read(size, |read| {
                crate::host::copy_mapped(read.as_mut_ptr(), self.memory, size, false);
                let hash = blake3::hash(read);
                if last.hash == Some(hash) {
                    return false;
                }
                if crate::turbo::is_all_zero(read) {
                    last.hash = Some(hash);
                    return false;
                }
                match self.detile_with(last, read, false, allow_wait) {
                    Detile::Done => {
                        last.hash = Some(hash);
                        true
                    }
                    Detile::Failed => {
                        last.partial = None;
                        last.asked = 0;
                        false
                    }
                    Detile::NeedsMain => {
                        needs_main = true;
                        false
                    }
                }
            });
            if needs_main {
                restore(last);
                return None;
            }
            #[cfg(feature = "diagnostics")]
            if changed {
                crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
            }
            if changed {
                found_blind(last);
            }
            return Some(size);
        }
        let scan_full = |last: &mut Last, tiled: &[u8]| -> Option<bool> {
            let hash = blake3::hash(tiled);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
            if last.hash == Some(hash) {
                return Some(false);
            }
            match self.detile_with(last, tiled, true, allow_wait) {
                Detile::Done => {
                    last.hash = Some(hash);
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
                    Some(true)
                }
                Detile::Failed => {
                    last.asked = 0;
                    Some(false)
                }
                Detile::NeedsMain => None,
            }
        };
        let scanned = if through_copy() || !crate::watch::install() {
            with_title(self.memory, size, |tiled| scan_full(last, tiled))
        } else {
            // SAFETY: committed memory of the texture's layout size, and it
            // stays committed while `_mapped` is held.
            let tiled = unsafe { std::slice::from_raw_parts(self.memory, size) };
            scan_full(last, tiled)
        };
        let Some(changed) = scanned else {
            restore(last);
            return None;
        };
        if changed {
            found_blind(last);
        }
        Some(size)
    }

    /// A refresh while the runtime is remapping title memory ([`no_wait`]):
    /// the texture is read through the kernel, which fails if a page of it
    /// is not there at this moment. Then nothing is taken and the texture
    /// is looked at again at its next refresh (what was learnt about writes
    /// to it is forgotten, so that it is not passed over as unwritten).
    /// Returns the bytes read (`None` when deferred to main thread).
    fn refresh_unlocked_with(
        &self,
        last: &mut Last,
        size: usize,
        allow_wait: bool,
        saved: (u64, Option<u64>, Option<blake3::Hash>),
    ) -> Option<usize> {
        use std::sync::atomic::Ordering::Relaxed;
        let mut needs_main = false;
        let read = with_read(size, |read| {
            if !crate::host::read_into(self.memory, read) {
                return false;
            }
            let hash = blake3::hash(read);
            if last.hash != Some(hash) {
                match self.detile_with(last, read, true, allow_wait) {
                    Detile::Done => last.hash = Some(hash),
                    Detile::Failed => {
                        last.asked = 0;
                        return true;
                    }
                    Detile::NeedsMain => {
                        needs_main = true;
                        return false;
                    }
                }
            }
            true
        });
        if needs_main {
            last.asked = saved.0;
            last.partial = saved.1;
            last.hash = saved.2;
            return None;
        }
        if read {
            UNLOCKED[0].fetch_add(1, Relaxed);
            Some(size)
        } else {
            UNLOCKED[1].fetch_add(1, Relaxed);
            last.asked = 0;
            Some(0)
        }
    }

    fn make_writable_mode(&self, last: &mut Last, allow_wait: bool) -> Detile {
        // An unsealed range may be named by recorded lists, but no copy has been prepared yet.
        if !last.sealed {
            return Detile::Done;
        }
        let Some(host) = host() else {
            return Detile::Failed;
        };
        let current = StagingVersion::reusable_after(&last.current);
        if current.is_some_and(|fence| host.staging_fence_complete(fence)) {
            return Detile::Done;
        }
        let previous = last.previous.as_ref()
            .and_then(|(version, _)| StagingVersion::reusable_after(version));
        if previous.is_some_and(|fence| host.staging_fence_complete(fence)) {
            let (version, _) = last.previous.as_mut().unwrap();
            std::mem::swap(&mut last.current, version);
            return Detile::Done;
        }
        if !allow_wait {
            return Detile::NeedsMain;
        }
        if last.previous.is_none()
            && let Some(reserve) = VersionReserve::take(&VERSION_RESERVE, self.bytes, 128 << 20)
            && let Some(version) = StagingVersion::new(host, self.bytes, true)
        {
            let old = std::mem::replace(&mut last.current, Arc::new(version));
            last.previous = Some((old, reserve));
            return Detile::Done;
        }
        // Recorded lists without a fence must keep their range until they are submitted or reset.
        let Some((fence, reuse_previous)) = current.map(|f| (f, false))
            .into_iter().chain(previous.map(|f| (f, true))).min()
        else {
            return Detile::Failed;
        };
        if !host.wait_staging_fence(fence) {
            return Detile::Failed;
        }
        if reuse_previous {
            let (version, _) = last.previous.as_mut().unwrap();
            std::mem::swap(&mut last.current, version);
        }
        Detile::Done
    }

    #[cfg(test)]
    fn detile(&self, last: &mut Last, tiled: &[u8], all_committed: bool) -> bool {
        self.detile_with(last, tiled, all_committed, true) == Detile::Done
    }

    /// Detiles `tiled` into a range no submitted copy can still read.
    fn detile_with(&self, last: &mut Last, tiled: &[u8], all_committed: bool, allow_wait: bool) -> Detile {
        match self.make_writable_mode(last, allow_wait) {
            Detile::Done => {}
            other => return other,
        }
        last.asked = 0;
        last.sealed = false;
        last.ready = false;
        last.hash = None;
        let held_console = if self.on_demand {
            use std::sync::atomic::Ordering::Relaxed;
            let judged = self.judgement();
            self.judged[0].store(judged[0], Relaxed);
            self.judged[1].store(judged[1], Relaxed);
            self.held_levels(judged, all_committed)
        } else {
            u32::MAX
        };
        last.held_host_mips = if self.on_demand {
            held_console.checked_shr(self.level0).unwrap_or(0)
        } else {
            u32::MAX
        };
        #[cfg(feature = "diagnostics")]
        if crate::turbo::is_all_zero(tiled) {
            tracing::debug!(
                memory = ?self.memory,
                desc = ?self.layout.desc,
                "a sampled texture's memory is all zero (not streamed yet, or a failed BCPack read)"
            );
        }
        for (i, (footprint, &rows)) in self.footprints.iter().zip(&self.rows).enumerate() {
            let (mip, slice) = self.part(i);
            let f = footprint.Footprint;
            let pitch = f.RowPitch as usize;
            let len = pitch * rows as usize * f.Depth as usize;
            // SAFETY: relative footprint in the exclusive mapped range.
            let linear = unsafe {
                std::slice::from_raw_parts_mut(
                    (last.current.data as *mut u8).add(footprint.Offset as usize),
                    len,
                )
            };
            if self.on_demand && mip < 32 && held_console & (1u32 << mip) == 0 {
                linear.fill(0);
                continue;
            }
            if let Err(e) =
                self.layout
                    .detile(tiled, mip, slice, linear, pitch, pitch * rows as usize)
            {
                once!(?e, mip, slice, "texture not detiled");
                return Detile::Failed;
            }
        }
        last.ready = true;
        last.uploaded = None;
        Detile::Done
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Detile {
    Done,
    Failed,
    NeedsMain,
}

/// Copies a CPU-written linear video plane from title memory into the list's
/// dedicated upload chunk (`HostList::plane_upload`).
fn fill_plane(
    layout: &victory_formats::texture::Layout,
    at: usize,
    len: usize,
    dst: usize,
    bytes: usize,
    pitch: usize,
) {
    let _pin = crate::watch::title_memory_reading(at, len);
    // SAFETY: the list owns this full upload chunk until its GPU work completes.
    let out = unsafe { std::slice::from_raw_parts_mut(dst as *mut u8, bytes) };
    let mip = &layout.mips[0];
    if mip.offset == 0
        && mip.pitch as usize * layout.desc.element_bytes as usize == pitch
        && bytes <= len
        && crate::host::read_into(at as *const _, out)
    {
        return;
    }
    with_read(len, |read| {
        crate::host::copy_mapped(read.as_mut_ptr(), at as *const u8, len, false);
        if let Err(error) = layout.detile(read, 0, 0, out, pitch, bytes) {
            out.fill(0);
            once!("could not copy the linear plane into the list's upload buffer: {error:?}");
        }
    });
}

/// Lets go of a title texture's staging buffer (lists that recorded an
/// upload from it hold it until they have run); the next upload makes one
/// anew.
pub(crate) fn unstage(resource: This) {
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = map.as_mut() {
        map.remove(&(resource as usize));
    }
}

/// Where a staged title texture's memory is: address and bytes.
pub(crate) fn staged_memory(resource: This) -> Option<(u64, u64)> {
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let (at, len) = map.as_ref()?.get(&(resource as usize))?.memory();
    Some((at as u64, len as u64))
}

/// A fingerprint of the title memory `[at, at + len)`, never 0: of all of
/// it up to 48 KiB, else of 16 KiB at its start, its middle and its end
/// (a texture streams in whole mips; the small ones lie first). Read directly
/// under `title_memory_reading_now` when covered by mapped views, else through
/// the kernel so pages not there count as zeros.
pub(crate) fn fingerprint(at: u64, len: u64) -> u64 {
    const WINDOW: usize = 16 << 10;
    thread_local! {
        static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let len = len as usize;
    let start = at as usize;
    let mut hasher = blake3::Hasher::new();
    if len > 0
        && !through_copy()
        && let Some(_pin) = crate::watch::title_memory_reading_now(start, len)
        && covered_by_views(start, len)
    {
        // SAFETY: `_pin` holds off title memory remapping and `covered_by_views`
        // proves `[start, start + len)` lies in mapped readable physical-page views.
        let bytes = unsafe { std::slice::from_raw_parts(start as *const u8, len) };
        if len <= 3 * WINDOW {
            hasher.update(bytes);
        } else {
            let mid = (len / 2) & !0xfff;
            hasher.update(&bytes[..WINDOW]);
            hasher.update(&bytes[mid..mid + WINDOW]);
            hasher.update(&bytes[len - WINDOW..]);
        }
    } else {
        READ.with(|read| {
            let mut read = read.borrow_mut();
            read.resize(3 * WINDOW, 0);
            let mut take = |from: usize, bytes: usize| {
                read[..bytes].fill(0);
                crate::host::copy_mapped(read.as_mut_ptr(), (start + from) as *const u8, bytes, false);
                hasher.update(&read[..bytes]);
            };
            if len <= 3 * WINDOW {
                take(0, len);
            } else {
                take(0, WINDOW);
                take((len / 2) & !0xfff, WINDOW);
                take(len - WINDOW, WINDOW);
            }
        });
    }
    let hash = hasher.finalize();
    let mut first = [0u8; 8];
    first.copy_from_slice(&hash.as_bytes()[..8]);
    u64::from_le_bytes(first) | 1
}

/// Forces the next submission that uses this staging to upload it again.
pub(crate) fn upload_again(resource: This) {
    let staging = {
        let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
        map.as_ref().and_then(|map| map.get(&(resource as usize)).cloned())
    };
    if let Some(staging) = staging {
        let mut last = staging.last.lock().unwrap_or_else(|e| e.into_inner());
        last.uploaded = None;
        last.partial = None;
    }
}

/// Whether a title texture has a staging buffer: a list recorded its
/// upload, and the lists that sample it check it at submission.
pub(crate) fn is_staged(resource: This) -> bool {
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    map.as_ref().is_some_and(|map| map.contains_key(&(resource as usize)))
}

/// The bytes of a title texture's memory, and whether all of it is mapped,
/// if the texture has been staged for upload.
pub(crate) fn staged(resource: This) -> Option<(u64, bool)> {
    let s = {
        let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
        map.as_ref()?.get(&(resource as usize))?.clone()
    };
    Some((s.size as u64, committed(s.memory, s.size)))
}

/// Whether physical-page view tracking (`crate::inplace::cover`) is consulted
/// before issuing kernel working-set queries (`VICTORY_MAPPED_BY_VIEWS=0` disables).
fn mapped_by_views() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MAPPED_BY_VIEWS").is_none_or(|v| v != "0"))
}

#[inline]
fn covered_by_views(start: usize, len: usize) -> bool {
    mapped_by_views()
        && len > 0
        && start.checked_add(len).is_some()
        && matches!(
            crate::inplace::cover(start, len),
            crate::inplace::Cover::Run(..) | crate::inplace::Cover::Scattered
        )
}

/// Whether `[at, at + len)` is committed memory (streamed textures may be
/// unmapped until their pages arrive).
pub(crate) fn committed(at: *const u8, len: usize) -> bool {
    if by_query() {
        return committed_by_query(at, len);
    }
    if len == 0 {
        return true;
    }
    if covered_by_views(at as usize, len) {
        return true;
    }
    let (there, of) = readable(at as usize, len, true);
    there == of
}

/// Probes arbitrary addresses (rounded down to 4 KiB pages) in batches of up to
/// 256 per `K32QueryWorkingSetEx` syscall, falling back to 1-byte `read_into`
/// only for pages not currently in the working set.
fn probe_readable_pages(addrs: &[usize], out: &mut [bool]) {
    use windows_sys::Win32::System::ProcessStatus::{
        K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    const KERNEL_PAGE: usize = 4096;
    debug_assert_eq!(addrs.len(), out.len());
    // SAFETY: plain data.
    let mut info: [PSAPI_WORKING_SET_EX_INFORMATION; 256] = unsafe { std::mem::zeroed() };
    let mut offset = 0usize;
    while offset < addrs.len() {
        let n = (addrs.len() - offset).min(info.len());
        for i in 0..n {
            info[i].VirtualAddress = (addrs[offset + i] & !(KERNEL_PAGE - 1)) as *mut _;
        }
        // SAFETY: `n` entries of the size given; our own process.
        let asked = unsafe {
            K32QueryWorkingSetEx(
                GetCurrentProcess(),
                info.as_mut_ptr().cast(),
                (n * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32,
            )
        } != 0;
        for i in 0..n {
            // SAFETY: plain data filled in by `K32QueryWorkingSetEx`.
            let valid = asked && unsafe { info[i].VirtualAttributes.Flags } & 1 != 0;
            let mut byte = [0u8];
            out[offset + i] = valid
                || crate::host::read_into(
                    (addrs[offset + i] & !(KERNEL_PAGE - 1)) as *const u8,
                    &mut byte,
                );
        }
        offset += n;
    }
}

/// Whether the two questions above and below are put to `VirtualQuery`, as
/// they were (`VICTORY_COMMITTED_QUERY=1`). `VirtualQuery` answers with the
/// length of the run of pages in the same state, which it finds by walking
/// the page tables to the run's end: 8.8 ms for one question in the title's
/// 1.1 GB block (round 6). The pass over the heap's views asks three or
/// more of them for every texture slot that is due, 3,000 slots a frame
/// when the card has no room (run 75): that pass then ran 208-264 ms, and
/// while it ran the submitting thread's write-watch askings waited behind
/// the walks (run 76: 8-22 askings a frame of 6-21 ms each, 46-172 ms).
fn by_query() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COMMITTED_QUERY").is_some_and(|v| v == "1"))
}

/// Of the kernel's pages that hold `[at, at + len)` (`len > 0`): how many
/// can be read, and how many there are; with `all`, it stops at the first
/// that cannot. One question to the kernel for up to 256 pages at once
/// (`QueryWorkingSetEx`: the state of each page asked about, no walk); a
/// page not in the working set may still be there (never touched, or
/// trimmed), and a one-byte read through the kernel says.
/// A page that is committed and may not be read counts as not there, which
/// is what the callers ask for: they read or write the memory next.
fn readable(at: usize, len: usize, all: bool) -> (usize, usize) {
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    const KERNEL_PAGE: usize = 4096;
    let (first, last) = (at / KERNEL_PAGE, at.saturating_add(len - 1) / KERNEL_PAGE);
    let of = last - first + 1;
    let mut there = 0;
    // SAFETY: plain data.
    let mut info: [PSAPI_WORKING_SET_EX_INFORMATION; 256] = unsafe { std::mem::zeroed() };
    let mut page = first;
    while page <= last {
        let n = (last - page + 1).min(info.len());
        for (i, entry) in info[..n].iter_mut().enumerate() {
            entry.VirtualAddress = ((page + i) * KERNEL_PAGE) as *mut _;
        }
        // SAFETY: `n` entries of the size given; our own process.
        let asked = unsafe {
            K32QueryWorkingSetEx(
                GetCurrentProcess(),
                info.as_mut_ptr().cast(),
                (n * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32,
            )
        } != 0;
        for (i, entry) in info[..n].iter().enumerate() {
            // Bit 0 of the answer: the page is in the working set.
            // SAFETY: plain data the query filled in.
            let valid = asked && unsafe { entry.VirtualAttributes.Flags } & 1 != 0;
            let mut byte = [0u8];
            if valid || crate::host::read_into(((page + i) * KERNEL_PAGE) as *const u8, &mut byte) {
                there += 1;
            } else if all {
                return (there, of);
            }
        }
        page += n;
    }
    (there, of)
}

fn committed_by_query(at: *const u8, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut p = at as usize;
    let end = p + len;
    while p < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
        if n == 0 || info.State != MEM_COMMIT {
            return false;
        }
        p = info.BaseAddress as usize + info.RegionSize;
    }
    true
}

/// How many bytes of `[at, at + len)` are committed memory: all of a
/// texture that is there, some of one streaming in (its smaller mips lie
/// at the start of its memory, and their pages are mapped first), none of
/// one not there. With neither the first nor the last page committed the
/// answer is none without a look at the pages between (two queries for the
/// slots whose texture is away, which are asked again and again).
pub(crate) fn mapped_bytes(at: *const u8, len: usize) -> u64 {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    if len == 0 {
        return 0;
    }
    let start = at as usize;
    let end = start.saturating_add(len);
    if !by_query() {
        // Streamed textures live in physical-page views tracked by `inplace::VIEWS`:
        // an in-process RwLock lookup answers fully-mapped textures with zero syscalls
        // (eliminating tens of thousands of `K32QueryWorkingSetEx` calls per frame).
        if covered_by_views(start, len) {
            return len as u64;
        }
        static BY_PAGE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *BY_PAGE.get_or_init(|| std::env::var_os("VICTORY_MAPPED_BY_PAGE").is_some_and(|v| v == "1")) {
            let mut ends = [false; 2];
            probe_readable_pages(&[start, end - 1], &mut ends);
            if !ends[0] && !ends[1] {
                return 0;
            }
            let (there, _) = readable(start, len, false);
            return (there as u64 * 4096).min(len as u64);
        }
        // Batched 64 KiB block probe: checks endpoints in a single `K32QueryWorkingSetEx`
        // call, then batches up to 256 middle 64 KiB block starts (16 MiB) per syscall.
        const BLOCK: usize = 64 << 10;
        let first_block = start & !(BLOCK - 1);
        let last_block = (end - 1) & !(BLOCK - 1);
        if first_block == last_block {
            let mut ok = [false; 1];
            probe_readable_pages(&[start], &mut ok);
            return if ok[0] { len as u64 } else { 0 };
        }
        let mut edge_ok = [false; 3];
        probe_readable_pages(&[start, end - 1, last_block], &mut edge_ok);
        if !edge_ok[0] && !edge_ok[1] {
            return 0;
        }
        let mut there = 0u64;
        if edge_ok[0] {
            there += (first_block.saturating_add(BLOCK).min(end) - start) as u64;
        }
        if edge_ok[2] {
            there += (end - last_block) as u64;
        }
        let mut block = first_block.saturating_add(BLOCK);
        if block < last_block {
            let mut batch_addrs = [0usize; 256];
            let mut batch_ok = [false; 256];
            while block < last_block {
                let mut n = 0usize;
                while block < last_block && n < batch_addrs.len() {
                    batch_addrs[n] = block;
                    n += 1;
                    block = block.saturating_add(BLOCK);
                }
                probe_readable_pages(&batch_addrs[..n], &mut batch_ok[..n]);
                let hits = batch_ok[..n].iter().filter(|&&ok| ok).count() as u64;
                there += hits * BLOCK as u64;
            }
        }
        return there;
    }
    if !committed_by_query(at, 1) && !committed_by_query((end - 1) as *const u8, 1) {
        return 0;
    }
    let (mut p, mut there) = (start, 0u64);
    while p < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize).min(end);
        if n == 0 || next <= p {
            break;
        }
        if info.State == MEM_COMMIT {
            there += (next - p) as u64;
        }
        p = next;
    }
    there
}

/// The staging state of a title texture from mip `first` on, made on first
/// use (and made anew for larger mips than the one there holds).
fn staging(resource: This, texture: &ID3D12Resource, first: u32) -> Option<Arc<Staging>> {
    let level0 = crate::resource::made_copy(resource).map_or(0, |c| c.base);
    let wanted = first.max(level0);
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(FastMap::default);
    if let Some(s) = map.get(&(resource as usize))
        && s.level0 == level0
        && s.first <= wanted
    {
        return Some(s.clone());
    }
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    let Some(layout) = crate::resource::texture_layout(&desc).map(|t| t.planes[0].layout.clone())
    else {
        once!(
            ?desc,
            "texture contents without a console layout not uploaded"
        );
        return None;
    };
    if layout.desc.swizzle.xor() {
        once!(?desc, "texture contents in an XOR mode not uploaded");
        return None;
    }
    let host = host()?;
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let title_mips = level0 + u32::from(d.MipLevels);
    // Only where the title's layout can end behind the smaller mips.
    let first = if wanted < title_mips && layout.bytes_from(wanted) < layout.size {
        wanted
    } else {
        level0
    };
    let host_first = first.saturating_sub(level0);
    let size = layout.bytes_from(first) as usize;
    let count = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        u32::from(d.MipLevels)
    } else {
        u32::from(d.MipLevels) * u32::from(d.DepthOrArraySize) - host_first
    };
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
    let mut rows = vec![0u32; count as usize];
    let mut total = 0;
    // SAFETY: outputs for `count` subresources.
    unsafe {
        host.device.GetCopyableFootprints(
            &d,
            host_first,
            count,
            0,
            Some(footprints.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            None,
            Some(&mut total),
        );
    }
    for (fp, &rows) in footprints.iter().zip(&rows) {
        let f = fp.Footprint;
        let span = u64::from(f.RowPitch) * u64::from(rows) * u64::from(f.Depth);
        total = total.max(fp.Offset.checked_add(span)?);
    }
    let bytes = total.max(512).checked_next_multiple_of(512)?;
    let version = StagingVersion::new(host, bytes, SPECULATIVE.with(|s| s.get()))?;
    tracing::debug!(?desc, total, level0, first, pooled = version._piece.is_some(), "texture contents uploaded from title memory");
    let on_demand = crate::resource::host_tiled(resource).is_some();
    let s = Arc::new(Staging {
        footprints,
        rows,
        layout,
        mips: title_mips,
        level0,
        first,
        size,
        bytes,
        memory,
        last: Mutex::new(Last {
            current: Arc::new(version),
            previous: None,
            sealed: false,
            ready: false,
            uploaded: None,
            hash: None,
            asked: 0,
            partial: None,
            hot_until: 0,
            held_host_mips: if on_demand { 0 } else { u32::MAX },
        }),
        used: std::sync::atomic::AtomicU64::new(crate::host::moment()),
        on_demand,
        judged: [
            std::sync::atomic::AtomicU64::new(u64::MAX),
            std::sync::atomic::AtomicU64::new(u64::MAX),
        ],
    });
    map.insert(resource as usize, s.clone());
    Some(s)
}

#[cfg(test)]
mod title_memory_tests {
    use super::with_title;

    /// Title memory whose tail is reserved and not committed reads through
    /// the copy as its bytes and then zeros, without a fault; so does
    /// memory a page of which is taken away between two reads, and the
    /// zeros are zeros whatever the read buffer held before.
    #[test]
    fn an_uncommitted_tail_reads_as_zeros() {
        use windows_sys::Win32::System::Memory::*;
        const HEAD: usize = 0xb_0000;
        const SIZE: usize = 0x20_0000;
        // SAFETY: a private reservation of our own; only committed pages
        // are written in place, and nothing else reads them in place.
        unsafe {
            // The read buffer holds something else first.
            let other = vec![0x77u8; SIZE];
            with_title(other.as_ptr(), SIZE, |bytes| assert!(bytes.iter().all(|&b| b == 0x77)));
            let base = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            assert_eq!(VirtualAlloc(base.cast(), HEAD, MEM_COMMIT, PAGE_READWRITE), base.cast());
            base.write_bytes(0x5a, HEAD);
            with_title(base, SIZE, |bytes| {
                assert!(bytes[..HEAD].iter().all(|&b| b == 0x5a), "what is mapped");
                assert!(bytes[HEAD..].iter().all(|&b| b == 0), "what is not: zeros");
            });
            // The title takes a page in the middle away: zeros from then
            // on, the rest as before.
            assert_ne!(VirtualFree(base.add(0x4_0000).cast(), 0x1_0000, MEM_DECOMMIT), 0);
            with_title(base, SIZE, |bytes| {
                assert!(bytes[..0x4_0000].iter().all(|&b| b == 0x5a));
                assert!(bytes[0x4_0000..0x5_0000].iter().all(|&b| b == 0));
                assert!(bytes[0x5_0000..HEAD].iter().all(|&b| b == 0x5a));
                assert!(bytes[HEAD..].iter().all(|&b| b == 0));
            });
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }

    /// The texture both device-loss runs named last (16 texels wide, 4 or 8
    /// high, format 10, layout 0x100, console flags 0x300000; its memory
    /// began 0x300 into a page in run 73 and 0x700 in run 72, and here also
    /// 0xf00, so that a page line runs through it): what the detiling is
    /// given and what it writes are the same read in place and read through
    /// the copy, and the rows it writes end where the staging buffer the
    /// host sizes for it ends (896 bytes for 4 rows of 128 bytes 256 apart,
    /// 1,920 for 8).
    #[test]
    fn the_small_texture_of_runs_72_and_73_detiles_the_same_both_ways() {
        use windows_sys::Win32::System::Memory::*;
        for (height, within) in [(4u32, 0x300usize), (8, 0x700), (4, 0xf00), (8, 0xf00)] {
            // The description as the log printed it, word for word.
            let words: [u32; 14] = [3, 0, 0, 0, 16, 0, height, 65537, 10, 1, 0, 256, 3_145_728, 0];
            // SAFETY: fourteen words are a resource description (56 bytes,
            // plain numbers).
            let desc: crate::resource::ResourceDesc = unsafe { std::mem::transmute(words) };
            let layout = crate::resource::texture_layout(&desc)
                .expect("a console layout")
                .planes[0]
                .layout
                .clone();
            let size = layout.size as usize;
            let (row, pitch) = (16 * 8, 256usize);
            assert!(size >= row * height as usize, "the layout holds every texel");
            // Committed pages and a reserved one after them; the texture
            // begins `within` bytes into the first, as the title placed it.
            // SAFETY: our own reservation; the committed part is written
            // and read in place, by this thread alone.
            unsafe {
                let pages = size.div_ceil(4096) + 1;
                let base = VirtualAlloc(std::ptr::null(), (pages + 1) * 4096, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
                assert!(!base.is_null());
                assert_eq!(VirtualAlloc(base.cast(), pages * 4096, MEM_COMMIT, PAGE_READWRITE), base.cast());
                for i in 0..pages * 4096 {
                    base.add(i).write((i * 7 + i / 251) as u8);
                }
                let memory = base.add(within);
                let in_place = std::slice::from_raw_parts(memory, size);
                // The bytes: the same in place and through the copy.
                with_title(memory, size, |copied| assert_eq!(copied, in_place));
                // What the detiling writes: the same, and inside the bytes
                // the host's staging buffer for this texture has.
                let staged = (height as usize - 1) * pitch + row;
                assert_eq!(staged, if height == 4 { 896 } else { 1920 });
                let detile = |tiled: &[u8]| {
                    // The slice `Staging::detile` hands over: whole rows.
                    let mut linear = vec![0xeeu8; pitch * height as usize];
                    layout
                        .detile(tiled, 0, 0, &mut linear, pitch, pitch * height as usize)
                        .expect("detiled");
                    linear
                };
                let direct = detile(in_place);
                let through = with_title(memory, size, |copied| detile(copied));
                assert_eq!(direct, through);
                for y in 0..height as usize {
                    assert!(direct[y * pitch..][..row].iter().any(|&b| b != 0xee), "row {y} written");
                    assert!(direct[y * pitch + row..(y + 1) * pitch].iter().all(|&b| b == 0xee), "nothing past row {y}");
                }
                // A buffer of exactly the staged bytes is enough.
                let mut exact = vec![0u8; staged];
                layout
                    .detile(in_place, 0, 0, &mut exact, pitch, pitch * height as usize)
                    .expect("the staging buffer's bytes are enough");
                assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
            }
        }
    }

    const FILL_R32_UAV_HLSL: &str = r#"
#define RS "DescriptorTable(UAV(u0)), RootConstants(num32BitConstants=5, b0)"
RWTexture2DArray<uint> dst : register(u0);
cbuffer Args : register(b0) {
    uint width;
    uint height;
    uint mip;
    uint layers;
    uint salt;
}
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= width || id.y >= height || id.z >= layers) return;
    dst[uint3(id.x, id.y, id.z)] = ((id.z << 28) | (mip << 24) | (id.y << 12) | id.x) ^ salt;
}
"#;

    fn expected_texel(x: u32, y: u32, mip: u32, slice: u32, salt: u32) -> u32 {
        ((slice << 28) | (mip << 24) | (y << 12) | x) ^ salt
    }

    fn make_fill_r32_pipeline(
        device: &super::ID3D12Device,
    ) -> (super::ID3D12RootSignature, super::ID3D12PipelineState) {
        use super::*;
        let mut code: Option<ID3DBlob> = None;
        let mut errors: Option<ID3DBlob> = None;
        // SAFETY: static HLSL source and valid output pointers.
        unsafe {
            D3DCompile(
                FILL_R32_UAV_HLSL.as_ptr().cast(),
                FILL_R32_UAV_HLSL.len(),
                s!("test-fill-r32-uav"),
                None,
                None,
                s!("main"),
                s!("cs_5_1"),
                0,
                0,
                &mut code,
                Some(&mut errors),
            )
            .unwrap();
            let code = code.unwrap();
            let bytes =
                std::slice::from_raw_parts(code.GetBufferPointer().cast(), code.GetBufferSize());
            let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes).unwrap();
            let pipeline = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: bytes.as_ptr().cast(),
                        BytecodeLength: bytes.len(),
                    },
                    ..Default::default()
                })
                .unwrap();
            (root, pipeline)
        }
    }

    fn tex2d_words(width: u32, height: u32, mips: u16, layers: u16, format: u32, flags: u32) -> [u32; 14] {
        [
            3, // D3D12_RESOURCE_DIMENSION_TEXTURE2D
            0,
            0,
            0,
            width,
            0,
            height,
            (u32::from(mips) << 16) | u32::from(layers),
            format,
            1, // sample_count
            0, // sample_quality
            0, // layout = UNKNOWN
            flags,
            0,
        ]
    }

    fn create_title_r32_uav_and_rgb9e5_alias(
        width: u32,
        height: u32,
        mips: u16,
        layers: u16,
    ) -> (super::This, super::This) {
        use crate::object::{S_OK, This, guid};
        const IID_RESOURCE: [u8; 16] = guid(
            0x696442be,
            0xa72e,
            0x4059,
            [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
        );
        // SAFETY: plain POD layouts matching `HeapProperties` (20 bytes) and `ResourceDesc` (56 bytes).
        let heap: crate::resource::HeapProperties =
            unsafe { std::mem::transmute([1u32, 0, 0, 0, 0]) };
        let src_words = tex2d_words(width, height, mips, layers, 42 /* R32_UINT */, 4 /* UAV */);
        let src_desc: crate::resource::ResourceDesc = unsafe { std::mem::transmute(src_words) };
        let mut source: This = std::ptr::null();
        let hr = crate::resource::create_committed(
            std::ptr::null(),
            &heap,
            0,
            &src_desc,
            0,
            std::ptr::null(),
            &IID_RESOURCE,
            &mut source,
        );
        assert_eq!(hr, S_OK, "create_committed for R32_UINT UAV source failed");
        // COM vtable slot 0x58 = GetGPUVirtualAddress.
        let address = unsafe {
            let vtbl = *(source as *const *const *const ());
            let get_addr: extern "system" fn(This) -> u64 =
                std::mem::transmute(*vtbl.byte_add(0x58));
            get_addr(source)
        };
        let dst_words = tex2d_words(
            width,
            height,
            mips,
            layers,
            67, /* R9G9B9E5_SHAREDEXP */
            0,
        );
        let placed = crate::resource::texture_at(address, &dst_words)
            .expect("texture_at for R9G9B9E5 alias");
        assert_eq!(
            crate::resource::alias_of(placed),
            Some(source),
            "placed R9G9B9E5 view must alias committed R32_UINT UAV source"
        );
        (source, placed)
    }

    fn release_title_resource(res: super::This) {
        // SAFETY: COM vtable slot 0x10 = IUnknown::Release on a live title resource.
        unsafe {
            let vtbl = *(res as *const *const *const ());
            let release: extern "system" fn(super::This) -> u32 =
                std::mem::transmute(*vtbl.byte_add(0x10));
            let _ = release(res);
        }
    }

    #[test]
    fn failed_first_detile_cannot_upload_old_pool_bytes() {
        let Some(_) = super::host() else { return };
        let title_memory = vec![0u8; 4096];
        let words = tex2d_words(16, 4, 1, 1, 28, 0);
        let title = crate::resource::texture_at(title_memory.as_ptr() as u64, &words).unwrap();
        let copy = crate::resource::host_copy(title).unwrap();
        let staging = super::staging(title, &copy.texture, 0).unwrap();
        {
            let mut last = staging.last.lock().unwrap();
            // SAFETY: this test owns the unused upload range.
            unsafe {
                std::ptr::write_bytes(last.current.data as *mut u8, 0x5a, last.current.bytes as usize);
            }
            assert!(!staging.detile(&mut last, &[], false));
        }
        let upload = staging.take_upload(&copy).unwrap();
        // SAFETY: the upload range remains mapped and has no concurrent writer.
        let bytes = unsafe {
            std::slice::from_raw_parts(upload.version.data as *const u8, upload.version.bytes as usize)
        };
        assert!(bytes.iter().all(|&byte| byte == 0));
        release_title_resource(title);
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_fill_r32(
        device: &super::ID3D12Device,
        list: &super::HostList,
        source: super::This,
        root: &super::ID3D12RootSignature,
        pipeline: &super::ID3D12PipelineState,
        width: u32,
        height: u32,
        mips: u32,
        layers: u32,
        salt: u32,
    ) {
        use super::*;
        crate::list::ensure_state(list, source, 0x8 /* UNORDERED_ACCESS */);
        let from = crate::resource::host_resource(source).expect("host texture for source");
        // SAFETY: live device, texture, and open command list.
        unsafe {
            let uav_heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: mips,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    ..Default::default()
                })
                .unwrap();
            let step =
                device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            let cpu0 = uav_heap.GetCPUDescriptorHandleForHeapStart();
            let gpu0 = uav_heap.GetGPUDescriptorHandleForHeapStart();
            for mip in 0..mips {
                let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_UINT,
                    ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Texture2DArray: D3D12_TEX2D_ARRAY_UAV {
                            MipSlice: mip,
                            FirstArraySlice: 0,
                            ArraySize: layers,
                            PlaneSlice: 0,
                        },
                    },
                };
                device.CreateUnorderedAccessView(
                    &from,
                    None,
                    Some(&desc),
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: cpu0.ptr + (mip * step) as usize,
                    },
                );
            }
            list.keep(&uav_heap);
            list.list.SetDescriptorHeaps(&[Some(uav_heap)]);
            list.list.SetComputeRootSignature(root);
            list.list.SetPipelineState(pipeline);
            for mip in 0..mips {
                let w = (width >> mip).max(1);
                let h = (height >> mip).max(1);
                let args = [w, h, mip, layers, salt];
                list.list.SetComputeRootDescriptorTable(
                    0,
                    D3D12_GPU_DESCRIPTOR_HANDLE {
                        ptr: gpu0.ptr + u64::from(mip * step),
                    },
                );
                list.list
                    .SetComputeRoot32BitConstants(1, 5, args.as_ptr().cast(), 0);
                list.list.Dispatch(w.div_ceil(8), h.div_ceil(8), layers);
            }
        }
    }

    fn readback_all_parts(
        gpu: &crate::host::Host,
        list: &super::HostList,
        placed: super::This,
        parts: u32,
    ) -> (super::ID3D12Resource, Vec<super::D3D12_PLACED_SUBRESOURCE_FOOTPRINT>, u64) {
        use super::*;
        crate::list::ensure_state(list, placed, 0x800 /* COPY_SOURCE */);
        let to = crate::resource::host_resource(placed).expect("host texture for placed");
        let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); parts as usize];
        let mut total = 0u64;
        // SAFETY: live texture and open command list.
        unsafe {
            let desc = to.GetDesc();
            gpu.device.GetCopyableFootprints(
                &desc,
                0,
                parts,
                0,
                Some(footprints.as_mut_ptr()),
                None,
                None,
                Some(&mut total),
            );
            let readback = gpu.read_back_buffer(total).expect("readback buffer");
            for (index, fp) in footprints.iter().enumerate() {
                let dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&readback),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: *fp,
                    },
                };
                let src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&to),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        SubresourceIndex: index as u32,
                    },
                };
                list.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            }
            list.keep(&readback);
            (readback, footprints, total)
        }
    }

    fn verify_readback_parts(
        readback: &super::ID3D12Resource,
        footprints: &[super::D3D12_PLACED_SUBRESOURCE_FOOTPRINT],
        total: u64,
        mips: u32,
        salt: u32,
    ) {
        use super::*;
        let mut ptr = std::ptr::null_mut();
        // SAFETY: submission finished; readback covers `total` bytes.
        unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: total as usize,
                    }),
                    Some(&mut ptr),
                )
                .unwrap();
            let base = ptr.cast::<u8>();
            for (index, fp) in footprints.iter().enumerate() {
                let mip = (index as u32) % mips;
                let slice = (index as u32) / mips;
                let w = fp.Footprint.Width;
                let h = fp.Footprint.Height;
                let pitch = fp.Footprint.RowPitch as usize;
                let offset = fp.Offset as usize;
                for y in 0..h {
                    let row = base.add(offset + y as usize * pitch).cast::<u32>();
                    for x in 0..w {
                        let got = row.add(x as usize).read_unaligned();
                        let want = expected_texel(x, y, mip, slice, salt);
                        assert_eq!(
                            got, want,
                            "mismatch at subresource {index} (mip={mip} slice={slice}) ({x},{y})"
                        );
                    }
                }
            }
            readback.Unmap(0, None);
        }
    }

    /// Reproduces the exact Xbox Series X|S Intel Arc A580 hang geometry (`1024x1024`
    /// `R32_UINT` UAV source -> `R9G9B9E5_SHAREDEXP` placed alias, crossing a
    /// list boundary after a UAV write) and verifies bit-exact output both
    /// across command lists (`prelude` `UAV -> NON_PIXEL_SHADER_RESOURCE`) and
    /// on a repeated same-list `write -> alias -> write -> alias` cycle with
    /// zero D3D12 Debug Layer errors.
    #[test]
    fn alias_copy_1024x1024_r32_uint_to_rgb9e5_on_gpu() {
        let host = super::host().expect("D3D12 device for 1024x1024 alias GPU test");
        let _ = host.log_messages();
        let (root, fill_pso) = make_fill_r32_pipeline(&host.device);
        let (source, placed) = create_title_r32_uav_and_rgb9e5_alias(1024, 1024, 1, 1);

        // Pass 1 (cross-list): list1 writes source via compute UAV; list2 runs
        // `texture::alias` (prelude brings source UAV -> NON_PIXEL_SHADER_RESOURCE).
        let salt1 = 0xA55A_5AA5u32;
        let list1 = host.new_list().unwrap();
        dispatch_fill_r32(&host.device, &list1, source, &root, &fill_pso, 1024, 1024, 1, 1, salt1);
        list1.close();
        host.execute(&[&list1]);

        let list2 = host.new_list().unwrap();
        let _ = super::take_compute_used();
        assert!(super::alias(&list2, placed, source));
        assert!(
            super::take_compute_used(),
            "1024x1024 R32_UINT alias must use CS_AliasRead compute path"
        );
        let (rb1, fps1, total1) = readback_all_parts(host, &list2, placed, 1);
        list2.close();
        host.execute(&[&list2]);
        verify_readback_parts(&rb1, &fps1, total1, 1, salt1);

        // Pass 2 (same-list repeated cycle): write -> alias (restores UAV) ->
        // write -> alias -> readback, checking both state tracking and buffer
        // `COMMON -> UAV -> COPY_SOURCE -> COMMON` round-trips.
        let salt2 = 0x1357_9BDFu32;
        let salt3 = 0x2468_ACE0u32;
        let list3 = host.new_list().unwrap();
        dispatch_fill_r32(&host.device, &list3, source, &root, &fill_pso, 1024, 1024, 1, 1, salt2);
        let _ = super::take_compute_used();
        assert!(super::alias(&list3, placed, source));
        assert!(super::take_compute_used());
        // Source must be restored to UAV so a second same-list UAV write + alias
        // cleanly re-runs without redundant state desync.
        dispatch_fill_r32(&host.device, &list3, source, &root, &fill_pso, 1024, 1024, 1, 1, salt3);
        let _ = super::take_compute_used();
        assert!(super::alias(&list3, placed, source));
        assert!(super::take_compute_used());
        let (rb2, fps2, total2) = readback_all_parts(host, &list3, placed, 1);
        list3.close();
        host.execute(&[&list3]);
        verify_readback_parts(&rb2, &fps2, total2, 1, salt3);

        release_title_resource(source);
        assert!(
            super::THROUGH
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .is_none_or(|m| !m.contains_key(&(placed as usize))),
            "releasing alias source must evict its cached Through/SRV entry"
        );
        assert_eq!(host.log_messages(), None, "D3D12 Debug Layer reported messages");
    }

    /// Verifies `CS_AliasRead` across multiple mips and array slices
    /// (`32x32`, 3 mips x 2 layers = 6 subresources), ensuring every part uses
    /// its exact `Footprint.Offset` and `Footprint.RowPitch`.
    #[test]
    fn alias_copy_multimip_2d_array_on_gpu() {
        let host = super::host().expect("D3D12 device for multi-mip 2DArray alias GPU test");
        let _ = host.log_messages();
        let (root, fill_pso) = make_fill_r32_pipeline(&host.device);
        let (source, placed) = create_title_r32_uav_and_rgb9e5_alias(32, 32, 3, 2);

        let salt = 0xDEAD_BEEFu32;
        let list1 = host.new_list().unwrap();
        dispatch_fill_r32(&host.device, &list1, source, &root, &fill_pso, 32, 32, 3, 2, salt);
        list1.close();
        host.execute(&[&list1]);

        let list2 = host.new_list().unwrap();
        let _ = super::take_compute_used();
        assert!(super::alias(&list2, placed, source));
        assert!(
            super::take_compute_used(),
            "multi-mip 2DArray R32_UINT alias must use CS_AliasRead compute path"
        );
        let (rb, fps, total) = readback_all_parts(host, &list2, placed, 6);
        list2.close();
        host.execute(&[&list2]);
        verify_readback_parts(&rb, &fps, total, 3, salt);

        release_title_resource(source);
        assert_eq!(host.log_messages(), None, "D3D12 Debug Layer reported messages");
    }

    #[test]
    fn held_levels_keeps_swizzle_64kb_tail_mips_fitting_before_close_neighbor() {
        use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};
        // 512x512 BC7 (16 B/4x4 block), 10 mips, SWIZZLE_64KB (`alignment = 64 KiB`).
        // Standard mips 0..2, packed mip tail 2..10 inside `[0, 64 KiB)`.
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 512,
            height: 512,
            depth: 1,
            mips: 10,
            samples: 1,
            element_bytes: 16,
            block: 4,
            swizzle: Swizzle(9), // SW_64KB_S
        })
        .unwrap();
        assert_eq!(layout.alignment, 64 << 10);
        assert!(layout.first_tail_mip < 10);

        // Neighbor starting 8 KiB (`0x2000 < 64 KiB`) away: MUST NOT reject entire tail!
        // Tail mips whose spans end <= 0x2000 stay held; larger tail mips (>= 0x2000) are excluded.
        let held_8k = super::held_levels_for(&layout, 0, 0, 0x2000, |from, to| {
            assert_eq!(from, 0);
            assert_eq!(to, 0x2000);
            true
        });
        assert_ne!(held_8k, 0, "SWIZZLE_64KB tail mips fitting in <64 KiB neighbor must not be dropped");
        // Verify exact mip fit: tail mip at offset >= 0x2000 is excluded, offset < 0x2000 with end <= 0x2000 is included.
        for level in layout.first_tail_mip as usize..layout.mips.len() {
            let t = layout.mips[level].tail.unwrap();
            let off = u64::from(t.offset);
            let end = off + if off >= 0x800 { off } else { 256 };
            assert_eq!(held_8k & (1 << level) != 0, end <= 0x2000, "level {level} off={off:#x} end={end:#x}");
        }
        // Standard mips (outside 8 KiB) must not be held.
        for level in 0..layout.first_tail_mip {
            assert_eq!(held_8k & (1 << level), 0);
        }
        // Uncommitted tail yields 0.
        assert_eq!(super::held_levels_for(&layout, 0, 0, 0x2000, |_, _| false), 0);
        // Full 64 KiB tail committed yields every tail mip.
        let held_64k = super::held_levels_for(&layout, 0, 0, 64 << 10, |_, _| true);
        for level in layout.first_tail_mip..10 {
            assert_ne!(held_64k & (1 << level), 0);
        }
    }

    #[test]
    fn batched_mapped_bytes_and_view_fast_paths_match_kernel_state() {
        use windows_sys::Win32::System::Memory::*;
        const BLOCK: usize = 64 << 10;
        const TOTAL: usize = 6 * BLOCK; // 384 KiB (6 x 64 KiB blocks)
        // SAFETY: private allocation owned solely by this test.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), TOTAL, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            // Initially reserved-only: mapped_bytes == 0, committed == false.
            assert_eq!(super::mapped_bytes(base, TOTAL), 0);
            assert!(!super::committed(base, TOTAL));

            // Commit blocks 0, 1, 3, 5 (leave holes at blocks 2 and 4).
            for blk in [0usize, 1, 3, 5] {
                let p = base.add(blk * BLOCK);
                assert_eq!(VirtualAlloc(p.cast(), BLOCK, MEM_COMMIT, PAGE_READWRITE), p.cast());
                p.write_bytes((0x10 + blk) as u8, BLOCK);
            }
            // Partial multi-block span: 4 of 6 blocks mapped = 256 KiB.
            assert_eq!(super::mapped_bytes(base, TOTAL), (4 * BLOCK) as u64);
            // Sub-range within single committed block (start offset +0x300, len 0x1000).
            assert_eq!(super::mapped_bytes(base.add(0x300), 0x1000), 0x1000);
            // Sub-range spanning blocks 0..2 (adjacent committed blocks).
            assert_eq!(super::mapped_bytes(base.add(0x2000), 2 * BLOCK - 0x4000), (2 * BLOCK - 0x4000) as u64);
            // Sub-range inside uncommitted hole block 2.
            assert_eq!(super::mapped_bytes(base.add(2 * BLOCK), BLOCK), 0);

            // Commit remaining blocks 2 and 4 -> whole 384 KiB committed.
            for blk in [2usize, 4] {
                let p = base.add(blk * BLOCK);
                assert_eq!(VirtualAlloc(p.cast(), BLOCK, MEM_COMMIT, PAGE_READWRITE), p.cast());
                p.write_bytes((0x10 + blk) as u8, BLOCK);
            }
            assert_eq!(super::mapped_bytes(base, TOTAL), TOTAL as u64);
            assert!(super::committed(base, TOTAL));
            let fp_kernel = super::fingerprint(base as u64, TOTAL as u64);

            // Register as a mapped view in `inplace`: zero-syscall fast paths must match identically.
            crate::inplace::title_memory_view(base as usize, TOTAL, 0xfeed_beef, 0);
            assert_eq!(super::mapped_bytes(base, TOTAL), TOTAL as u64);
            assert!(super::committed(base, TOTAL));
            assert_eq!(super::fingerprint(base as u64, TOTAL as u64), fp_kernel);
            crate::watch::title_memory_remapped(base as usize, TOTAL);

            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn staging_refresh_parallel_defers_sealed_busy_version_without_corrupting_last() {
        let Some(_) = super::host() else { return };
        let title_memory = vec![0x33u8; 4096];
        let words = tex2d_words(16, 4, 1, 1, 28, 0);
        let title = crate::resource::texture_at(title_memory.as_ptr() as u64, &words).unwrap();
        let copy = crate::resource::host_copy(title).unwrap();
        let staging = super::Staging::test_staging(title, &copy.texture, 0).unwrap();
        assert!(staging.refresh_parallel(), "initial unsealed refresh succeeds in parallel");
        assert!(staging.test_ready());
        let first_hash = staging.last.lock().unwrap().hash;
        assert!(first_hash.is_some());
        // Sealed staging with non-reusable fence (`current` strong_count == 2 -> None)
        // must defer cleanly (`false`) on workers without clobbering `asked` / `hash` / `sealed`.
        let held_upload = staging.take_upload(&copy).unwrap();
        {
            let mut last = staging.last.lock().unwrap();
            last.asked = 77;
            last.partial = Some(9);
            last.hash = None;
        }
        assert!(!staging.refresh_parallel(), "busy sealed version must defer to main thread");
        {
            let last = staging.last.lock().unwrap();
            assert_eq!(last.asked, 77);
            assert_eq!(last.partial, Some(9));
            assert!(last.hash.is_none());
            assert!(last.sealed);
        }
        drop(held_upload);
        staging.refresh();
        assert!(staging.refresh_parallel(), "unwritten re-refresh after drop succeeds in parallel");
        release_title_resource(title);
    }
}
