//! Shared `ID3D12Heap` packing for the title's alias pool (`VICTORY_POOL_HEAP=1|split`, off by default).
//!
//! Adapted from `cnf` (`larp-gpu::poolheap`): alias-pool render targets, UAV textures,
//! and GPU-owned buffers are placed into shared `DEFAULT` heap(s), overlapping ONLY
//! where the title mapped the same 64 KiB physical page(s) under both resources.
//! Legacy `ResourceBarrier` coherence is preserved by `list::barrier_groups` (emitting
//! `D3D12_RESOURCE_BARRIER_TYPE_ALIASING` and marking `needs_init = true` on `UNDEFINED`
//! transitions) plus `Clear` / `DiscardResource` before first write.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_FEATURE_D3D12_OPTIONS, D3D12_FEATURE_DATA_D3D12_OPTIONS, D3D12_HEAP_DESC,
    D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
    D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_FLAGS,
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_HEAP_TIER_2, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12Heap, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

const PAGE: usize = 64 << 10;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Off,
    Auto,
    Split,
}

fn parse_mode(raw: Option<&str>) -> Mode {
    match raw.map(str::trim) {
        Some("1" | "on" | "true" | "auto") => Mode::Auto,
        Some("split" | "3") => Mode::Split,
        _ => Mode::Off,
    }
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| parse_mode(std::env::var("VICTORY_POOL_HEAP").ok().as_deref()))
}

#[inline]
pub(crate) fn enabled() -> bool {
    mode() != Mode::Off
}

struct Member {
    object: usize,
    end: usize,
    desc: D3D12_RESOURCE_DESC,
    casts: Box<[u32]>,
}

struct Place {
    heap: usize,
    offset: u64,
    desc: D3D12_RESOURCE_DESC,
}

struct Layout {
    range: (usize, usize),
    placement: u64,
    heaps: Vec<ID3D12Heap>,
    places: HashMap<usize, Place>,
}

#[derive(Default)]
struct State {
    members: BTreeMap<usize, Member>,
    layouts: Vec<Layout>,
    refused: Vec<(usize, usize, u64)>,
}

// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for State {}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

const LAID_OUT: usize = 0;
const PLACED_TEXTURES: usize = 1;
const PLACED_BUFFERS: usize = 2;
const LATE: usize = 3;
const UNLIKE: usize = 4;
const BUSY: usize = 5;
const NO_HEAP: usize = 6;
const REFUSED: usize = 7;
const ALIAS_BARRIERS: usize = 8;
const COUNTS: usize = 9;

static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
// [0] members laid out, [1] own bytes, [2] heap bytes
static LAST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

pub(crate) fn member(
    object: usize,
    address: usize,
    end: usize,
    desc: D3D12_RESOURCE_DESC,
    casts: Box<[u32]>,
) {
    if !enabled() || address == 0 || end <= address {
        return;
    }
    if crate::alias_pool::pool_range_of(address).is_none() {
        return;
    }
    state()
        .get_or_insert_with(State::default)
        .members
        .insert(address, Member { object, end, desc, casts });
}

pub(crate) fn gone(object: usize, address: usize) {
    if !enabled() || address == 0 {
        return;
    }
    let mut g = state();
    let Some(s) = g.as_mut() else {
        return;
    };
    if s.members.get(&address).is_some_and(|m| m.object == object) {
        s.members.remove(&address);
    }
}

pub(crate) fn texture(address: usize, desc: &D3D12_RESOURCE_DESC) -> Option<(ID3D12Heap, u64)> {
    if !enabled() {
        return None;
    }
    let found = place(address, desc);
    if found.is_some() {
        COUNT[PLACED_TEXTURES].fetch_add(1, Relaxed);
    }
    found
}

pub(crate) fn buffer(address: usize, size: u64) -> Option<(ID3D12Heap, u64)> {
    if !enabled() {
        return None;
    }
    let found = place(address, &buffer_desc(size));
    if found.is_some() {
        COUNT[PLACED_BUFFERS].fetch_add(1, Relaxed);
    }
    found
}

pub(crate) fn refused() {
    COUNT[REFUSED].fetch_add(1, Relaxed);
}

pub(crate) fn note_aliasing_barrier() {
    COUNT[ALIAS_BARRIERS].fetch_add(1, Relaxed);
}

pub(crate) fn hold(resource: &ID3D12Resource, heap: &ID3D12Heap) -> bool {
    // {8E0B2F64-6C1D-4E57-9A33-51D0C7A4E2B9}
    const KEY: windows::core::GUID =
        windows::core::GUID::from_u128(0x8e0b2f64_6c1d_4e57_9a33_51d0c7a4e2b9);
    // SAFETY: live D3D12 resource and heap; D3D12 holds an AddRef to `heap` until `resource` is destroyed.
    match unsafe { resource.SetPrivateDataInterface(&KEY, heap) } {
        Ok(()) => true,
        Err(e) => {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(
                    error = %e,
                    "poolheap: SetPrivateDataInterface failed; falling back to committed resource"
                );
            });
            false
        }
    }
}

pub(crate) fn buffer_desc(size: u64) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(PAGE as u64).next_multiple_of(PAGE as u64),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    }
}

fn same(a: &D3D12_RESOURCE_DESC, b: &D3D12_RESOURCE_DESC) -> bool {
    (
        a.Dimension,
        a.Width,
        a.Height,
        a.DepthOrArraySize,
        a.MipLevels,
        a.Format,
        a.SampleDesc.Count,
        a.SampleDesc.Quality,
        a.Flags,
    ) == (
        b.Dimension,
        b.Width,
        b.Height,
        b.DepthOrArraySize,
        b.MipLevels,
        b.Format,
        b.SampleDesc.Count,
        b.SampleDesc.Quality,
        b.Flags,
    )
}

fn place(address: usize, desc: &D3D12_RESOURCE_DESC) -> Option<(ID3D12Heap, u64)> {
    let range = crate::alias_pool::pool_range_of(address)?;
    let placement = crate::alias_pool::pool_placements();
    let mut g = state();
    let s = g.as_mut()?;
    if !s
        .layouts
        .iter()
        .any(|l| l.range == range && l.placement == placement)
    {
        let live = crate::alias_pool::pool_ranges();
        s.layouts
            .retain(|l| l.placement == placement && live.contains(&l.range));
        s.refused
            .retain(|r| r.2 == placement && live.contains(&(r.0, r.1)));
        if s.refused.contains(&(range.0, range.1, placement)) {
            return None;
        }
        match lay_out(&s.members, range, placement) {
            Ok(layout) => s.layouts.push(layout),
            Err(Why::Busy) => {
                COUNT[BUSY].fetch_add(1, Relaxed);
                return None;
            }
            Err(Why::NoHeap) => {
                COUNT[NO_HEAP].fetch_add(1, Relaxed);
                s.refused.push((range.0, range.1, placement));
                return None;
            }
        }
    }
    let layout = s
        .layouts
        .iter()
        .find(|l| l.range == range && l.placement == placement)?;
    let Some(place) = layout.places.get(&address) else {
        COUNT[LATE].fetch_add(1, Relaxed);
        return None;
    };
    if !same(&place.desc, desc) {
        COUNT[UNLIKE].fetch_add(1, Relaxed);
        return None;
    }
    Some((layout.heaps[place.heap].clone(), place.offset))
}

enum Why {
    Busy,
    NoHeap,
}

fn kind(desc: &D3D12_RESOURCE_DESC) -> usize {
    if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        2
    } else if (desc.Flags
        & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL))
        .0
        != 0
    {
        0
    } else {
        1
    }
}

struct PackItem {
    address: usize,
    size: u64,
    alignment: u64,
    heap: usize,
}

/// Pure greedy largest-first packer: places each item at the lowest aligned offset
/// where every overlapping already-placed item in the same heap shares a physical page.
fn pack_offsets(items: &[PackItem], shares: &[Vec<bool>], heaps_n: usize) -> (Vec<u64>, Vec<(u64, u64)>) {
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by_key(|&i| (std::cmp::Reverse(items[i].size), items[i].address));
    let mut placed: Vec<Vec<(u64, u64, usize)>> = vec![Vec::new(); heaps_n];
    let mut ends: Vec<Vec<u64>> = vec![vec![0]; heaps_n];
    let mut offsets = vec![0u64; items.len()];
    for &i in &order {
        let item = &items[i];
        let there = &mut placed[item.heap];
        let at = ends[item.heap]
            .iter()
            .map(|&end| end.next_multiple_of(item.alignment))
            .find(|&at| {
                there
                    .iter()
                    .all(|&(from, to, j)| to <= at || from >= at + item.size || shares[i][j])
            })
            .unwrap_or(0);
        offsets[i] = at;
        let end = at + item.size;
        there.push((at, end, i));
        let heap_ends = &mut ends[item.heap];
        if let Err(spot) = heap_ends.binary_search(&end) {
            heap_ends.insert(spot, end);
        }
    }
    let heap_dims = placed
        .iter()
        .map(|there| {
            let top = there
                .iter()
                .map(|p| p.1)
                .max()
                .unwrap_or(0)
                .max(PAGE as u64)
                .next_multiple_of(PAGE as u64);
            let align = there
                .iter()
                .map(|p| items[p.2].alignment)
                .max()
                .unwrap_or(PAGE as u64);
            (top.next_multiple_of(align), align)
        })
        .collect();
    (offsets, heap_dims)
}

fn lay_out(
    members: &BTreeMap<usize, Member>,
    range: (usize, usize),
    placement: u64,
) -> Result<Layout, Why> {
    let host = crate::host::host().ok_or(Why::NoHeap)?;
    let pages = crate::alias_pool::pool_pages(range.0, range.1).ok_or(Why::Busy)?;
    let under = |from: usize, to: usize| {
        let first = pages.partition_point(|p| p.0 < (from & !(PAGE - 1)));
        pages[first..]
            .iter()
            .take_while(move |p| p.0 < to)
            .map(|p| p.1)
    };
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: plain feature query on live D3D12 device.
    let tier2 = unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS,
            (&raw mut options).cast(),
            size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS>() as u32,
        )
    }
    .is_ok()
        && options.ResourceHeapTier.0 >= D3D12_RESOURCE_HEAP_TIER_2.0;
    let one_heap = tier2 && mode() != Mode::Split;
    let mut descs: Vec<D3D12_RESOURCE_DESC> = Vec::new();
    let mut items: Vec<PackItem> = Vec::new();
    let mut by_page: HashMap<[usize; 2], Vec<usize>> = HashMap::new();
    for (&address, m) in members.range(range.0..range.1) {
        let idx = items.len();
        let mut any = false;
        for page in under(address, m.end) {
            by_page.entry(page).or_default().push(idx);
            any = true;
        }
        if !any {
            continue;
        }
        let (size, alignment) = if m.desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
            (m.desc.Width.next_multiple_of(PAGE as u64), PAGE as u64)
        } else {
            // SAFETY: plain allocation info query on live device.
            let info = unsafe { host.device.GetResourceAllocationInfo(0, &[m.desc]) };
            if info.SizeInBytes == u64::MAX || info.Alignment == 0 {
                by_page.values_mut().for_each(|v| v.retain(|&i| i != idx));
                continue;
            }
            let castable = castable_info(host, &m.desc, &m.casts);
            (
                info.SizeInBytes.max(castable.map_or(0, |c| c.0)),
                info.Alignment
                    .max(castable.map_or(0, |c| c.1))
                    .max(PAGE as u64),
            )
        };
        descs.push(m.desc);
        items.push(PackItem {
            address,
            size,
            alignment,
            heap: if one_heap { 0 } else { kind(&m.desc) },
        });
    }
    if items.is_empty() {
        return Err(Why::Busy);
    }
    let mut shares: Vec<Vec<bool>> = vec![vec![false; items.len()]; items.len()];
    for there in by_page.values() {
        for &i in there {
            for &j in there {
                shares[i][j] = i != j;
            }
        }
    }
    let heaps_n = if one_heap { 1 } else { 3 };
    let (offsets, heap_dims) = pack_offsets(&items, &shares, heaps_n);
    let flags: [D3D12_HEAP_FLAGS; 3] = if one_heap {
        [D3D12_HEAP_FLAG_NONE; 3]
    } else {
        [
            D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES,
            D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
            D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        ]
    };
    let mut heaps: Vec<ID3D12Heap> = Vec::with_capacity(heaps_n);
    let mut held = 0u64;
    for (n, &(size_bytes, alignment)) in heap_dims.iter().enumerate() {
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: size_bytes,
            Properties: D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            Alignment: alignment,
            Flags: flags[n],
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain heap creation on live device.
        let made = unsafe { host.device.CreateHeap(&desc, &mut heap) };
        let Some(heap) = made.as_ref().ok().and(heap) else {
            tracing::warn!(
                error = ?made.err(),
                bytes = desc.SizeInBytes,
                "poolheap: CreateHeap failed; falling back to committed resources"
            );
            return Err(Why::NoHeap);
        };
        host.set_residency_priority(&heap, true);
        crate::host::name(&heap, || {
            format!("alias pool heap {:#x}+{:#x} #{n}", range.0, range.1 - range.0)
        });
        held += desc.SizeInBytes;
        heaps.push(heap);
    }
    let own: u64 = items.iter().map(|o| o.size).sum();
    COUNT[LAID_OUT].fetch_add(1, Relaxed);
    LAST[0].store(items.len() as u64, Relaxed);
    LAST[1].store(own, Relaxed);
    LAST[2].store(held, Relaxed);
    tracing::info!(
        "poolheap (VICTORY_POOL_HEAP={:?}): {:#x}+{:#x} laid out {} / {} members, {:.1} MiB own -> {:.1} MiB in {} heap(s) (saved {:.1} MiB)",
        mode(),
        range.0,
        range.1 - range.0,
        items.len(),
        members.range(range.0..range.1).count(),
        own as f64 / (1024.0 * 1024.0),
        held as f64 / (1024.0 * 1024.0),
        heaps.len(),
        own.saturating_sub(held) as f64 / (1024.0 * 1024.0),
    );
    let places = items
        .iter()
        .enumerate()
        .map(|(i, o)| {
            (
                o.address,
                Place {
                    heap: o.heap,
                    offset: offsets[i],
                    desc: descs[i],
                },
            )
        })
        .collect();
    Ok(Layout {
        range,
        placement,
        heaps,
        places,
    })
}

fn castable_info(
    host: &crate::host::Host,
    desc: &D3D12_RESOURCE_DESC,
    casts: &[u32],
) -> Option<(u64, u64)> {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_MIP_REGION, D3D12_RESOURCE_DESC1, ID3D12Device12,
    };
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    use windows::core::Interface;
    if casts.is_empty() {
        return None;
    }
    let device: ID3D12Device12 = host.device.cast().ok()?;
    let desc1 = D3D12_RESOURCE_DESC1 {
        Dimension: desc.Dimension,
        Alignment: desc.Alignment,
        Width: desc.Width,
        Height: desc.Height,
        DepthOrArraySize: desc.DepthOrArraySize,
        MipLevels: desc.MipLevels,
        Format: desc.Format,
        SampleDesc: desc.SampleDesc,
        Layout: desc.Layout,
        Flags: desc.Flags,
        SamplerFeedbackMipRegion: D3D12_MIP_REGION::default(),
    };
    let formats: Vec<DXGI_FORMAT> = casts.iter().map(|&f| DXGI_FORMAT(f as i32)).collect();
    let (count, list) = (formats.len() as u32, formats.as_ptr());
    // SAFETY: one description with its castable format slice on live device12.
    let info = unsafe {
        device.GetResourceAllocationInfo3(0, 1, &desc1, Some(&count), Some(&list), None)
    };
    (info.SizeInBytes != u64::MAX && info.Alignment != 0)
        .then_some((info.SizeInBytes, info.Alignment))
}

pub(crate) fn log_telemetry() {
    if !enabled() {
        return;
    }
    let laid = COUNT[LAID_OUT].load(Relaxed);
    let tex = COUNT[PLACED_TEXTURES].load(Relaxed);
    let buf = COUNT[PLACED_BUFFERS].load(Relaxed);
    let late = COUNT[LATE].load(Relaxed);
    let unlike = COUNT[UNLIKE].load(Relaxed);
    let busy = COUNT[BUSY].load(Relaxed);
    let no_heap = COUNT[NO_HEAP].load(Relaxed);
    let refused = COUNT[REFUSED].load(Relaxed);
    let alias_b = COUNT[ALIAS_BARRIERS].swap(0, Relaxed);
    if laid == 0 && tex == 0 && buf == 0 && busy == 0 {
        return;
    }
    let own = LAST[1].load(Relaxed);
    let held = LAST[2].load(Relaxed);
    tracing::info!(
        "poolheap: layouts={} members={} own={:.1}MiB heap={:.1}MiB saved={:.1}MiB placed(tex={} buf={}) miss(late={} unlike={} refused={} busy={} no_heap={}) alias_barriers={}",
        laid,
        LAST[0].load(Relaxed),
        own as f64 / (1024.0 * 1024.0),
        held as f64 / (1024.0 * 1024.0),
        own.saturating_sub(held) as f64 / (1024.0 * 1024.0),
        tex,
        buf,
        late,
        unlike,
        refused,
        busy,
        no_heap,
        alias_b,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_offsets_overlaps_only_when_physical_pages_shared() {
        assert_eq!(parse_mode(None), Mode::Off);
        assert_eq!(parse_mode(Some("0")), Mode::Off);
        assert_eq!(parse_mode(Some("1")), Mode::Auto);
        assert_eq!(parse_mode(Some("split")), Mode::Split);

        let p = PAGE as u64;
        // A (4p) and B (3p) share a page -> may overlap at 0.
        // C (2p) shares with neither -> must be placed past max(A, B) = 4p.
        let items = vec![
            PackItem { address: 0x10000, size: 4 * p, alignment: p, heap: 0 },
            PackItem { address: 0x50000, size: 3 * p, alignment: p, heap: 0 },
            PackItem { address: 0x90000, size: 2 * p, alignment: 2 * p, heap: 0 },
        ];
        let mut shares = vec![vec![false; 3]; 3];
        shares[0][1] = true;
        shares[1][0] = true;
        let (offsets, dims) = pack_offsets(&items, &shares, 1);
        assert_eq!(offsets[0], 0);
        assert_eq!(offsets[1], 0);
        assert_eq!(offsets[2], 4 * p);
        assert_eq!(offsets[2] % (2 * p), 0);
        assert_eq!(dims[0].0, 6 * p);
    }
}
