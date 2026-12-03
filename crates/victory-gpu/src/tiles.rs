//! Levels on demand (`VICTORY_LEVELS_ON_DEMAND=1`, `VICTORY_LEVELS_MIN_KB=64`):
//! backs placed 2D title textures via D3D12 Tier 2 `CreateReservedResource` +
//! `UpdateTileMappings` so only mapped mip levels consume Dedicated VRAM.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::host;

const TILE: u64 = 64 << 10;
const MAX_HEAP_TILES: u32 = 1024;
/// Default tile heap size on `<= 8.5 GiB` VRAM GPUs: `64` tiles = `4 MiB`
/// (4x finer granularity than `16 MiB` so long-lived 1-tile packed mip tails
/// cannot pin large amounts of dead tile VRAM).
const DEFAULT_8GB_HEAP_TILES: u32 = 64;
/// Small-class tile heap size on `<= 8.5 GiB` VRAM GPUs: `32` tiles = `2 MiB`
/// so long-lived packed mip tails pin at most `2 MiB` per heap instead of `4 MiB`.
const DEFAULT_8GB_SMALL_HEAP_TILES: u32 = 32;
/// Tile count threshold separating small/long-lived allocations (packed mip tails
/// and small mips `<= 4` tiles = `256 KiB`) from transient large mips (`> 4` tiles).
const SMALL_TILE_CLASS_MAX: u32 = 4;
/// Max free tile-heap headroom credit subtracted from DXGI `used` on 8 GB GPUs.
const TILE_FREE_8GB_CREDIT_CAP: u64 = 64 << 20;

/// Stats: [0] alive, [1] full bytes, [2] given bytes, [3] pool heap bytes,
/// [4] made total, [5] levels given, [6] UpdateTileMappings calls, [7] us,
/// [8] heaps returned, [9] uploads left waiting, [10] uploads retried.
pub(crate) static STATS: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];

fn default_heap_tiles_for(small: bool, is_8gb: bool) -> u32 {
    if is_8gb {
        if small {
            DEFAULT_8GB_SMALL_HEAP_TILES
        } else {
            DEFAULT_8GB_HEAP_TILES
        }
    } else {
        MAX_HEAP_TILES
    }
}

fn default_heap_tiles(small: bool) -> u32 {
    default_heap_tiles_for(small, crate::residency::is_8gb_class())
}

fn alloc_heap_capacity(count: u32, small: bool, is_8gb: bool) -> (u32, bool) {
    let default_cap = default_heap_tiles_for(small, is_8gb);
    if count > default_cap {
        (count.min(MAX_HEAP_TILES), true)
    } else {
        (default_cap, false)
    }
}

pub(crate) fn wanted() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        if !std::env::var_os("VICTORY_LEVELS_ON_DEMAND").is_some_and(|v| v == "1") {
            return false;
        }
        let Some(host) = host() else {
            return false;
        };
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        // SAFETY: plain feature query into a matching struct.
        let asked = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            )
        };
        let tier = options.TiledResourcesTier.0;
        let on = asked.is_ok() && tier >= 2;
        tracing::info!(
            tier,
            on,
            floor_kb = floor() >> 10,
            heap_mib = (u64::from(default_heap_tiles(false)) * TILE) >> 20,
            "levels on demand (VICTORY_LEVELS_ON_DEMAND=1)"
        );
        on
    })
}

fn parse_floor(value: Option<&str>) -> u64 {
    value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map_or(1 << 20, |kb| kb.max(64).saturating_mul(1024))
}

pub(crate) fn floor() -> u64 {
    static BYTES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| parse_floor(std::env::var("VICTORY_LEVELS_MIN_KB").ok().as_deref()))
}

pub(crate) fn given_total() -> u64 {
    STATS[2].load(Ordering::Relaxed)
}

pub(crate) fn pool_heap_bytes() -> u64 {
    STATS[3].load(Ordering::Relaxed)
}

/// Raw unallocated bytes inside already-allocated tile heaps.
pub(crate) fn raw_free_bytes() -> u64 {
    pool_heap_bytes().saturating_sub(given_total())
}

/// Immediately reusable free tiles inside already-allocated tile heaps
/// (parallels `pool::texture_room()` for residency accounting: zero under
/// `vram_critical()` and capped at `64 MiB` on 8 GB cards so fragmented tile
/// slack cannot hide DXGI VRAM overflow).
pub(crate) fn free_bytes() -> u64 {
    if crate::residency::vram_critical() {
        return 0;
    }
    let free = raw_free_bytes();
    if crate::residency::is_8gb_class() {
        free.min(TILE_FREE_8GB_CREDIT_CAP)
    } else {
        free
    }
}

struct Heap<H = ID3D12Heap> {
    heap: H,
    capacity: u32,
    small: bool,
    dedicated: bool,
    free_tiles: u32,
    free: Vec<(u32, u32)>,
}

// SAFETY: `ID3D12Heap` is free-threaded; `free` is guarded by `POOL`.
unsafe impl Send for Heap<ID3D12Heap> {}

struct TilePool<H = ID3D12Heap> {
    heaps: Vec<Option<Heap<H>>>,
}

impl<H: Clone> TilePool<H> {
    const fn new() -> Self {
        Self { heaps: Vec::new() }
    }

    /// Selects the densest existing non-dedicated heap matching `small` class with at least `count`
    /// free tiles (non-empty preferred over empty) so sparse heaps drain and collapse.
    fn pick_existing(&self, count: u32, small: bool) -> Option<usize> {
        let mut best: Option<(bool, u32, usize)> = None;
        for (i, slot) in self.heaps.iter().enumerate() {
            let Some(h) = slot else {
                continue;
            };
            if h.dedicated || h.small != small || h.free_tiles < count {
                continue;
            }
            let is_empty = h.free_tiles == h.capacity;
            let key = (is_empty, h.free_tiles, i);
            if best.is_none_or(|cur| key < cur) {
                best = Some(key);
            }
        }
        best.map(|(_, _, i)| i)
    }

    fn insert_heap(&mut self, heap: H, capacity: u32, small: bool, dedicated: bool) -> usize {
        let fresh = Heap {
            heap,
            capacity,
            small,
            dedicated,
            free_tiles: capacity,
            free: vec![(0, capacity)],
        };
        match self.heaps.iter().position(Option::is_none) {
            Some(index) => {
                self.heaps[index] = Some(fresh);
                index
            }
            None => {
                self.heaps.push(Some(fresh));
                self.heaps.len() - 1
            }
        }
    }

    fn take_from(&mut self, index: usize, count: u32) -> Option<(H, usize, Vec<(u32, u32)>)> {
        let h = self.heaps[index].as_mut()?;
        let mut runs = Vec::new();
        let mut left = count;
        while left > 0 {
            let &(start, tiles) = h.free.first()?;
            let part = tiles.min(left);
            runs.push((start, part));
            if part == tiles {
                h.free.remove(0);
            } else {
                h.free[0] = (start + part, tiles - part);
            }
            left -= part;
        }
        h.free_tiles -= count;
        Some((h.heap.clone(), index, runs))
    }

    /// Returns freed tile runs and evicts empty heaps beyond `keep_empty` (to be
    /// dropped by the caller strictly outside `POOL` mutex).
    /// Returns `(freed_heaps, freed_bytes, evicted_heaps)`.
    fn give_back(
        &mut self,
        index: usize,
        runs: &[(u32, u32)],
        keep_empty: usize,
    ) -> (u64, u64, Vec<Heap<H>>) {
        let Some(Some(h)) = self.heaps.get_mut(index) else {
            return (0, 0, Vec::new());
        };
        let returned: u32 = runs.iter().map(|r| r.1).sum();
        h.free.extend_from_slice(runs);
        h.free.sort_unstable();
        let mut joined: Vec<(u32, u32)> = Vec::with_capacity(h.free.len());
        for &(from, tiles) in &h.free {
            match joined.last_mut() {
                Some(last) if last.0 + last.1 == from => last.1 += tiles,
                _ => joined.push((from, tiles)),
            }
        }
        h.free = joined;
        h.free_tiles += returned;
        if h.free_tiles == h.capacity {
            self.trim_empty(keep_empty)
        } else {
            (0, 0, Vec::new())
        }
    }

    /// Reclaims all empty dedicated heaps unconditionally and all empty shared heaps
    /// beyond `keep_empty` (dropping largest first).
    /// Returns `(freed_heaps, freed_bytes, evicted_heaps)` so COM heaps drop outside `POOL` mutex.
    fn trim_empty(&mut self, keep_empty: usize) -> (u64, u64, Vec<Heap<H>>) {
        let mut empty_dedicated: Vec<usize> = Vec::new();
        let mut empty_shared: Vec<(u32, usize)> = Vec::new();
        for (i, slot) in self.heaps.iter().enumerate() {
            let Some(h) = slot.as_ref() else {
                continue;
            };
            if h.free_tiles == h.capacity {
                if h.dedicated {
                    empty_dedicated.push(i);
                } else {
                    empty_shared.push((h.capacity, i));
                }
            }
        }
        let mut freed_heaps = 0u64;
        let mut freed_bytes = 0u64;
        let mut evicted = Vec::new();
        for i in empty_dedicated {
            if let Some(heap) = self.heaps[i].take() {
                freed_heaps += 1;
                freed_bytes += u64::from(heap.capacity) * TILE;
                evicted.push(heap);
            }
        }
        if empty_shared.len() > keep_empty {
            // Keep the smallest empty shared heaps first; drop largest first.
            empty_shared.sort_unstable();
            for &(cap, i) in &empty_shared[keep_empty..] {
                if let Some(heap) = self.heaps[i].take() {
                    freed_heaps += 1;
                    freed_bytes += u64::from(cap) * TILE;
                    evicted.push(heap);
                }
            }
        }
        (freed_heaps, freed_bytes, evicted)
    }

    fn stats(&self) -> (usize, usize, usize, u64) {
        let mut total = 0usize;
        let mut sparse = 0usize;
        let mut dedicated = 0usize;
        let mut free_tiles = 0u64;
        for h in self.heaps.iter().flatten() {
            total += 1;
            let used = h.capacity.saturating_sub(h.free_tiles);
            if used > 0 && u64::from(used) * 2 < u64::from(h.capacity) {
                sparse += 1;
            }
            if h.dedicated {
                dedicated += 1;
            }
            free_tiles = free_tiles.saturating_add(u64::from(h.free_tiles));
        }
        (total, sparse, dedicated, free_tiles * TILE)
    }
}

static POOL: Mutex<TilePool<ID3D12Heap>> = Mutex::new(TilePool::new());

/// Returns `(total_heaps, sparse_under_50_pct_non_empty_heaps, dedicated_heaps, raw_free_bytes)`.
pub(crate) fn pool_stats() -> (usize, usize, usize, u64) {
    POOL.lock().unwrap_or_else(|e| e.into_inner()).stats()
}

/// Reclaims completely empty tile heaps (called periodically from `pool::room()`
/// and during VRAM pressure relief). Keeps 0 empty heaps under VRAM pressure, else 1.
pub(crate) fn trim(drop_all: bool) {
    let keep = if drop_all { 0 } else { 1 };
    let (freed_heaps, freed_bytes, evicted) = {
        let Ok(mut pool) = POOL.try_lock() else {
            return;
        };
        pool.trim_empty(keep)
    };
    drop(evicted);
    if freed_heaps > 0 {
        STATS[3].fetch_sub(freed_bytes, Ordering::Relaxed);
        STATS[8].fetch_add(freed_heaps, Ordering::Relaxed);
    }
}

fn take(
    device: &ID3D12Device,
    count: u32,
    allow_gate: bool,
) -> Option<(ID3D12Heap, usize, Vec<(u32, u32)>)> {
    if count == 0 || count > MAX_HEAP_TILES {
        return None;
    }
    let small = count <= SMALL_TILE_CLASS_MAX;
    let is_8gb = crate::residency::is_8gb_class();
    {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(index) = pool.pick_existing(count, small) {
            return pool.take_from(index, count);
        }
    }
    let (cap, dedicated) = alloc_heap_capacity(count, small, is_8gb);
    let bytes = u64::from(cap) * TILE;
    if allow_gate && crate::pool::gate() {
        let host_mem = host().and_then(|h| h.video_memory());
        if !crate::resource::block_room_for(host_mem, 0, bytes) {
            return None;
        }
    }
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: bytes,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
    };
    let mut made: Option<ID3D12Heap> = None;
    // SAFETY: plain heap creation; out pointer is owned.
    if let Err(e) = unsafe { device.CreateHeap::<ID3D12Heap>(&raw const desc, &raw mut made) } {
        crate::residency::allocation_error(&e);
        tracing::warn!(error = %e, heap_mib = bytes >> 20, "no tile heap for levels on demand");
        return None;
    }
    let heap = made?;
    if let Some(h) = host() {
        h.set_residency_priority(&heap, false);
    }
    STATS[3].fetch_add(bytes, Ordering::Relaxed);
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let index = pool.insert_heap(heap, cap, small, dedicated);
    pool.take_from(index, count)
}

fn give_back(index: usize, runs: &[(u32, u32)]) {
    let keep = if crate::residency::vram_pressured() || crate::residency::vram_critical() {
        0
    } else {
        1
    };
    let (freed_heaps, freed_bytes, evicted) = {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        pool.give_back(index, runs, keep)
    };
    drop(evicted);
    if freed_heaps > 0 {
        STATS[3].fetch_sub(freed_bytes, Ordering::Relaxed);
        STATS[8].fetch_add(freed_heaps, Ordering::Relaxed);
    }
}

struct Given {
    levels: Vec<bool>,
    packed: bool,
    runs: Vec<(usize, u32, u32)>,
}

pub(crate) struct Tiled {
    standard: Vec<u32>,
    packed: u32,
    levels: u32,
    pub(crate) full: u64,
    given: Mutex<Given>,
    given_bytes: AtomicU64,
    /// Finest host mip backed and queued for upload/write (`u32::MAX`: none).
    shown: AtomicU32,
    /// Finest host mip whose GPU copy/write has finished on the queue (read by views).
    gpu_shown: AtomicU32,
    held: AtomicU32,
    card: AtomicU32,
    claimed: AtomicU32,
}

impl Tiled {
    pub(crate) fn make(device: &ID3D12Device, texture: &ID3D12Resource, levels: u32) -> Option<Tiled> {
        if levels == 0 || levels > 16 {
            return None;
        }
        let mut total = 0u32;
        let mut packed = D3D12_PACKED_MIP_INFO::default();
        let mut shape = D3D12_TILE_SHAPE::default();
        let mut count = levels;
        let mut tilings = vec![D3D12_SUBRESOURCE_TILING::default(); levels as usize];
        // SAFETY: owned output buffers sized for `levels` subresources.
        unsafe {
            device.GetResourceTiling(
                texture,
                Some(&raw mut total),
                Some(&raw mut packed),
                Some(&raw mut shape),
                Some(&raw mut count),
                0,
                tilings.as_mut_ptr(),
            );
        }
        let standard_levels = u32::from(packed.NumStandardMips);
        if total == 0 || standard_levels + u32::from(packed.NumPackedMips) != levels || standard_levels > count {
            return None;
        }
        let mut standard = Vec::with_capacity(standard_levels as usize);
        for tiling in &tilings[..standard_levels as usize] {
            let tiles = tiling
                .WidthInTiles
                .checked_mul(u32::from(tiling.HeightInTiles))
                .and_then(|n| n.checked_mul(u32::from(tiling.DepthInTiles)))
                .unwrap_or(0);
            if tiles == 0 || tiles > MAX_HEAP_TILES || tiling.StartTileIndexInOverallResource == D3D12_PACKED_TILE {
                return None;
            }
            standard.push(tiles);
        }
        let packed_tiles = if packed.NumPackedMips > 0 { packed.NumTilesForPackedMips } else { 0 };
        if (packed.NumPackedMips > 0 && packed_tiles == 0) || packed_tiles > MAX_HEAP_TILES {
            return None;
        }
        let full = u64::from(total) * TILE;
        STATS[0].fetch_add(1, Ordering::Relaxed);
        STATS[1].fetch_add(full, Ordering::Relaxed);
        STATS[4].fetch_add(1, Ordering::Relaxed);
        Some(Tiled {
            given: Mutex::new(Given {
                levels: vec![false; standard.len()],
                packed: false,
                runs: Vec::new(),
            }),
            standard,
            packed: packed_tiles,
            levels,
            full,
            given_bytes: AtomicU64::new(0),
            shown: AtomicU32::new(u32::MAX),
            gpu_shown: AtomicU32::new(u32::MAX),
            held: AtomicU32::new(0),
            card: AtomicU32::new(0),
            claimed: AtomicU32::new(0),
        })
    }

    /// Maps tiles on `queue` for held host levels before the upload submission executes.
    /// Returns `(changed, new_shown, waiting)` where `new_shown` must be committed via
    /// [`Self::commit_shown`] once the submission finishes on the GPU.
    pub(crate) fn uploaded_on(
        &self,
        queue: &ID3D12CommandQueue,
        device: &ID3D12Device,
        texture: &ID3D12Resource,
        held: u32,
        room: bool,
    ) -> (bool, u32, bool) {
        let held = held & self.every_level();
        let mut given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        self.held.store(held, Ordering::Relaxed);
        let card = self.card.load(Ordering::Relaxed);
        let named = held | card;
        let (changed, shown) = self.give_locked(
            &mut given,
            queue,
            device,
            texture,
            named,
            if room { named } else { card },
            true,
        );
        let missing = self.without_locked(&given, named) != 0;
        (changed, shown, missing)
    }

    /// Maps tiles on `queue` for GPU-written host levels before the command list executes.
    /// Returns `(changed, new_shown)`.
    pub(crate) fn card_wrote_on(
        &self,
        queue: &ID3D12CommandQueue,
        device: &ID3D12Device,
        texture: &ID3D12Resource,
        levels: u32,
    ) -> (bool, u32) {
        let levels = levels & self.every_level();
        let mut given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        let prev = self.card.load(Ordering::Relaxed);
        let (changed, shown) = self.give_locked(
            &mut given,
            queue,
            device,
            texture,
            prev | levels | self.held.load(Ordering::Relaxed),
            levels,
            false,
        );
        let without = self.without_locked(&given, levels);
        let backed = levels & !without;
        if backed != 0 {
            self.card.fetch_or(backed, Ordering::Relaxed);
        }
        if without != 0 {
            self.unclaim(without);
        }
        (changed, shown)
    }

    pub(crate) fn with_level(&self, level: u32) -> u32 {
        let first_packed = self.standard.len() as u32;
        if level < first_packed {
            1 << level
        } else if level < self.levels {
            self.every_level() & !((1u32 << first_packed) - 1)
        } else {
            0
        }
    }

    pub(crate) fn packed_mask(&self) -> u32 {
        let first_packed = self.standard.len() as u32;
        if first_packed < self.levels {
            self.every_level() & !((1u32 << first_packed) - 1)
        } else {
            0
        }
    }

    pub(crate) fn claim(&self, levels: u32) -> u32 {
        let fresh = self.without(levels);
        fresh & !self.claimed.fetch_or(fresh, Ordering::Relaxed)
    }

    pub(crate) fn unclaim(&self, levels: u32) {
        self.claimed.fetch_and(!levels, Ordering::Relaxed);
    }

    pub(crate) fn without(&self, levels: u32) -> u32 {
        let given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        self.without_locked(&given, levels)
    }

    fn without_locked(&self, given: &Given, levels: u32) -> u32 {
        let first_packed = self.standard.len() as u32;
        let mut without = 0;
        for level in 0..self.levels.min(32) {
            let has = if level < first_packed { given.levels[level as usize] } else { given.packed };
            if !has {
                without |= 1 << level;
            }
        }
        levels & without
    }

    #[allow(clippy::too_many_arguments)]
    fn give_locked(
        &self,
        given: &mut Given,
        queue: &ID3D12CommandQueue,
        device: &ID3D12Device,
        texture: &ID3D12Resource,
        named: u32,
        may: u32,
        allow_gate: bool,
    ) -> (bool, u32) {
        let has = |level: u32| level < 32 && named & (1 << level) != 0;
        let now = |level: u32| level < 32 && named & may & (1 << level) != 0;
        let first_packed = self.standard.len() as u32;
        let mut wanted: Vec<(u32, u32, Option<usize>)> = Vec::new();
        for level in 0..first_packed {
            if !given.levels[level as usize] && now(level) {
                wanted.push((level, self.standard[level as usize], Some(level as usize)));
            }
        }
        if self.packed > 0 && !given.packed && (first_packed..self.levels).any(now) {
            wanted.push((first_packed, self.packed, None));
        }
        for (subresource, tiles, level) in wanted {
            let Some((heap, index, runs)) = take(device, tiles, allow_gate) else {
                continue;
            };
            let at = D3D12_TILED_RESOURCE_COORDINATE {
                X: 0,
                Y: 0,
                Z: 0,
                Subresource: subresource,
            };
            let size = D3D12_TILE_REGION_SIZE {
                NumTiles: tiles,
                ..Default::default()
            };
            let flags = vec![D3D12_TILE_RANGE_FLAG_NONE; runs.len()];
            let starts: Vec<u32> = runs.iter().map(|run| run.0).collect();
            let counts: Vec<u32> = runs.iter().map(|run| run.1).collect();
            let began = std::time::Instant::now();
            // SAFETY: live reserved texture, live tile heap, and matching range arrays.
            unsafe {
                queue.UpdateTileMappings(
                    texture,
                    1,
                    Some(&raw const at),
                    Some(&raw const size),
                    &heap,
                    runs.len() as u32,
                    Some(flags.as_ptr()),
                    Some(starts.as_ptr()),
                    Some(counts.as_ptr()),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                );
            }
            STATS[6].fetch_add(1, Ordering::Relaxed);
            STATS[7].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
            match level {
                Some(level) => given.levels[level] = true,
                None => given.packed = true,
            }
            for &(start, count) in &runs {
                given.runs.push((index, start, count));
            }
            let added = u64::from(tiles) * TILE;
            self.given_bytes.fetch_add(added, Ordering::Relaxed);
            STATS[2].fetch_add(added, Ordering::Relaxed);
            STATS[5].fetch_add(1, Ordering::Relaxed);
        }
        let with_tiles = |level: u32| {
            if level < first_packed {
                given.levels[level as usize]
            } else {
                given.packed
            }
        };
        let shown = (0..self.levels).find(|&level| has(level) && with_tiles(level)).unwrap_or(u32::MAX);
        (self.shown.swap(shown, Ordering::Relaxed) != shown, shown)
    }

    /// Publishes `shown` after the submission writing those tiles completes on the GPU.
    #[inline]
    pub(crate) fn commit_shown(&self, shown: u32) -> bool {
        self.gpu_shown.swap(shown, Ordering::Release) != shown
    }

    /// Finest host mip whose tiles are both mapped and GPU-populated (`None` if none yet).
    #[inline]
    pub(crate) fn first_shown(&self) -> Option<u32> {
        let shown = self.gpu_shown.load(Ordering::Acquire);
        (shown != u32::MAX).then_some(shown)
    }

    /// Whether GPU-populated tiles satisfy a view wanting host mip `wanted_host`:
    /// never ready before the first upload completes (`gpu_shown == u32::MAX`);
    /// once populated, ready if `gpu_shown <= wanted_host` or `gpu_shown` already
    /// matches the finest currently held/queued mip (`shown`).
    #[inline]
    pub(crate) fn mips_ready(&self, wanted_host: u32) -> bool {
        let gpu = self.gpu_shown.load(Ordering::Acquire);
        if gpu == u32::MAX {
            return false;
        }
        gpu <= wanted_host || gpu <= self.shown.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn every_level(&self) -> u32 {
        if self.levels >= 32 { u32::MAX } else { (1 << self.levels) - 1 }
    }

    #[inline]
    pub(crate) fn given_bytes(&self) -> u64 {
        self.given_bytes.load(Ordering::Relaxed)
    }
}

impl Drop for Tiled {
    fn drop(&mut self) {
        let given = self.given.get_mut().unwrap_or_else(|e| e.into_inner());
        let mut bytes = 0;
        let mut by_heap: std::collections::BTreeMap<usize, Vec<(u32, u32)>> = std::collections::BTreeMap::new();
        for &(index, start, tiles) in &given.runs {
            by_heap.entry(index).or_default().push((start, tiles));
            bytes += u64::from(tiles) * TILE;
        }
        for (index, runs) in by_heap {
            give_back(index, &runs);
        }
        STATS[0].fetch_sub(1, Ordering::Relaxed);
        STATS[1].fetch_sub(self.full, Ordering::Relaxed);
        STATS[2].fetch_sub(bytes, Ordering::Relaxed);
    }
}

/// Clamps a 2D / 2D-array SRV (already shifted by `copy.base`) to start at host mip `first`.
pub(crate) fn show_from(desc: &mut D3D12_SHADER_RESOURCE_VIEW_DESC, first: u32, levels: u32) {
    if first >= levels {
        return;
    }
    let clamp = |most: &mut u32, mips: &mut u32, min_lod: &mut f32| {
        if first <= *most {
            return;
        }
        let fewer = first - *most;
        *most = first;
        if *mips != u32::MAX {
            *mips = mips.saturating_sub(fewer).clamp(1, levels - first);
        }
        if *min_lod > 0.0 {
            *min_lod = (*min_lod - fewer as f32).max(0.0);
        }
    };
    match desc.ViewDimension {
        D3D12_SRV_DIMENSION_TEXTURE2D => {
            // SAFETY: `ViewDimension` selects `Texture2D`.
            let view = unsafe { &mut desc.Anonymous.Texture2D };
            clamp(&mut view.MostDetailedMip, &mut view.MipLevels, &mut view.ResourceMinLODClamp);
        }
        D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
            // SAFETY: `ViewDimension` selects `Texture2DArray`.
            let view = unsafe { &mut desc.Anonymous.Texture2DArray };
            clamp(&mut view.MostDetailedMip, &mut view.MipLevels, &mut view.ResourceMinLODClamp);
        }
        _ => {}
    }
}

pub(crate) fn status() {
    static BEFORE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    let s: Vec<u64> = STATS.iter().map(|s| s.load(Ordering::Relaxed)).collect();
    if s[4] == 0 {
        return;
    }
    let calls = s[6] - BEFORE[0].swap(s[6], Ordering::Relaxed);
    let micros = s[7] - BEFORE[1].swap(s[7], Ordering::Relaxed);
    let (heaps_total, heaps_sparse, heaps_dedicated, heaps_free_bytes) = pool_stats();
    tracing::info!(
        "levels on demand: {} alive ({} made), {} MiB given to {} levels, {} MiB saved ({} MiB full), \
         tile heaps {} MiB (heaps={}, sparse={}, dedicated={}, free={} MiB, {} freed); \
         UpdateTileMappings {} calls / {} us ({} total / {} us); {} waiting, {} retried",
        s[0],
        s[4],
        s[2] >> 20,
        s[5],
        s[1].saturating_sub(s[2]) >> 20,
        s[1] >> 20,
        s[3] >> 20,
        heaps_total,
        heaps_sparse,
        heaps_dedicated,
        heaps_free_bytes >> 20,
        s[8],
        calls,
        micros,
        s[6],
        s[7],
        s[9],
        s[10],
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

    #[test]
    fn show_from_clamps_mip_range_and_lod() {
        let mut desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: 5768,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MostDetailedMip: 1,
                    MipLevels: 6,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: 2.5,
                },
            },
        };
        show_from(&mut desc, 3, 10);
        // SAFETY: `ViewDimension` is `TEXTURE2D`.
        let t = unsafe { desc.Anonymous.Texture2D };
        assert_eq!(t.MostDetailedMip, 3);
        assert_eq!(t.MipLevels, 4);
        assert_eq!(t.ResourceMinLODClamp, 0.5);
    }

    #[test]
    fn reserved_texture_maps_levels_on_demand_on_live_gpu() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        // SAFETY: plain feature query.
        let ok = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            )
        };
        if ok.is_err() || options.TiledResourcesTier.0 < 2 {
            return;
        }
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 512,
            Height: 512,
            DepthOrArraySize: 1,
            MipLevels: 10,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
            ..Default::default()
        };
        let mut tex: Option<ID3D12Resource> = None;
        // SAFETY: valid reserved 2D texture creation.
        unsafe {
            host.device
                .CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut tex)
                .expect("CreateReservedResource failed");
        }
        let tex = tex.expect("reserved texture");
        let tiled = Tiled::make(&host.device, &tex, 10).expect("Tiled::make");
        assert!(tiled.full >= (1 << 20));
        assert_eq!(tiled.first_shown(), None);
        assert!(!tiled.mips_ready(0));
        assert!(!tiled.mips_ready(3));
        // Map only small mips (level 3..9); top mips 0..2 stay unallocated.
        let small = tiled.every_level() & !0b111;
        let (changed, shown, waiting) = tiled.uploaded_on(host.queue(), &host.device, &tex, small, true);
        assert!(changed && !waiting && shown == 3);
        // Before GPU completion, views still see None (fence-gated) and `mips_ready` is false.
        assert_eq!(tiled.first_shown(), None);
        assert!(!tiled.mips_ready(0));
        assert!(!tiled.mips_ready(3));
        assert!(tiled.commit_shown(shown));
        assert_eq!(tiled.first_shown(), Some(3));
        // Once gpu_shown == shown (3), even wanted_host=0 is satisfied (clamped SRV; no fresh table churn).
        assert!(tiled.mips_ready(0));
        assert!(tiled.mips_ready(3));
        let partial_bytes = tiled.given_bytes();
        assert!(partial_bytes > 0 && partial_bytes < tiled.full / 4);
        // Upgrade to mip 0: while in flight (`shown = 0 < gpu_shown = 3`), wanted 0 waits while wanted 3 stays ready.
        let (changed2, shown2, waiting2) =
            tiled.uploaded_on(host.queue(), &host.device, &tex, tiled.every_level(), true);
        assert!(changed2 && !waiting2 && shown2 == 0);
        assert_eq!(tiled.first_shown(), Some(3));
        assert!(!tiled.mips_ready(0));
        assert!(tiled.mips_ready(3));
        assert!(tiled.commit_shown(shown2));
        assert_eq!(tiled.first_shown(), Some(0));
        assert!(tiled.mips_ready(0));
        assert_eq!(tiled.given_bytes(), tiled.full);
        drop(tiled);
    }

    #[test]
    fn tile_pool_densest_fit_isolates_small_mips_and_trims_empty_heaps() {
        let mut pool: TilePool<u32> = TilePool::new();
        // Two large-class 64-tile (4 MiB) heaps and one small-class 64-tile heap.
        let h0 = pool.insert_heap(1, DEFAULT_8GB_HEAP_TILES, false, false);
        let h1 = pool.insert_heap(2, DEFAULT_8GB_HEAP_TILES, false, false);
        let h_small = pool.insert_heap(3, DEFAULT_8GB_HEAP_TILES, true, false);

        // Allocate 16 tiles from h0, 48 tiles from h1, and 1 tile from h_small.
        let (_, _, r0) = pool.take_from(h0, 16).unwrap();
        let (_, _, r1) = pool.take_from(h1, 48).unwrap();
        let (_, _, rs) = pool.take_from(h_small, 1).unwrap();
        // Small-class request (1 tile) must isolate into small heap, never pinning h0/h1.
        assert_eq!(pool.pick_existing(1, true), Some(h_small));
        // Large-class request (16 tiles) must pick denser h1 (16 free) over sparser h0 (48 free)!
        assert_eq!(pool.pick_existing(16, false), Some(h1));
        let (_, _, r1b) = pool.take_from(h1, 16).unwrap();

        // Free h0's tiles with keep_empty=1 -> 1 empty heap stays.
        let (f0, b0, e0) = pool.give_back(h0, &r0, 1);
        assert_eq!((f0, b0, e0.len()), (0, 0, 0));
        // Free h1's tiles with keep_empty=1 -> one of the two empty heaps is immediately reclaimed.
        let (freed, bytes, e1) = pool.give_back(h1, &[r1[0], r1b[0]], 1);
        assert_eq!((freed, e1.len()), (1, 1));
        assert_eq!(bytes, u64::from(DEFAULT_8GB_HEAP_TILES) * TILE);

        // Under VRAM pressure, trim_empty(0) reclaims the remaining empty large heap while h_small stays live.
        let (freed2, bytes2, e2) = pool.trim_empty(0);
        assert_eq!((freed2, e2.len()), (1, 1));
        assert_eq!(bytes2, u64::from(DEFAULT_8GB_HEAP_TILES) * TILE);
        assert_eq!(pool.heaps.iter().flatten().count(), 1);
        // Freeing h_small with keep_empty=0 drops the last heap cleanly.
        let (f3, b3, e3) = pool.give_back(h_small, &rs, 0);
        assert_eq!((f3, b3, e3.len()), (1, u64::from(DEFAULT_8GB_HEAP_TILES) * TILE, 1));
        assert_eq!(pool.heaps.iter().flatten().count(), 0);
    }

    #[test]
    fn small_class_uses_32_tiles_on_8gb_and_oversized_uses_exact_dedicated_heap() {
        assert_eq!(DEFAULT_8GB_SMALL_HEAP_TILES, 32);
        assert_eq!(alloc_heap_capacity(1, true, true), (32, false));
        assert_eq!(alloc_heap_capacity(4, true, true), (32, false));
        assert_eq!(alloc_heap_capacity(5, false, true), (64, false));
        assert_eq!(alloc_heap_capacity(64, false, true), (64, false));
        // Oversized mip (> 64 tiles) allocates exact `count` tiles without power-of-two bloat.
        assert_eq!(alloc_heap_capacity(65, false, true), (65, true));
        assert_eq!(alloc_heap_capacity(130, false, true), (130, true));
        assert_eq!(alloc_heap_capacity(MAX_HEAP_TILES, false, true), (MAX_HEAP_TILES, true));
        assert_eq!(alloc_heap_capacity(130, false, false), (MAX_HEAP_TILES, false));

        let mut pool: TilePool<u32> = TilePool::new();
        // Partially used dedicated heap (e.g. 130 tiles, 50 free) must NEVER be pinned by smaller allocs.
        let h_ded = pool.insert_heap(10, 130, false, true);
        let (_, _, r_part) = pool.take_from(h_ded, 80).unwrap();
        assert_eq!(pool.pick_existing(16, false), None, "dedicated heap must not accept smaller allocs");
        let h_shared = pool.insert_heap(11, DEFAULT_8GB_HEAP_TILES, false, false);
        let (_, _, r_shared) = pool.take_from(h_shared, 16).unwrap();
        assert_eq!(pool.stats(), (2, 1, 1, (50 + 48) * TILE));

        // Empty dedicated heap is freed immediately even when `keep_empty == 1`, while shared empty stays.
        let (f_shared, b_shared, e_shared) = pool.give_back(h_shared, &r_shared, 1);
        assert_eq!((f_shared, b_shared, e_shared.len()), (0, 0, 0));
        let (f_ded, b_ded, e_ded) = pool.give_back(h_ded, &r_part, 1);
        assert_eq!((f_ded, b_ded, e_ded.len()), (1, 130 * TILE, 1));
        assert_eq!(pool.stats(), (1, 0, 0, u64::from(DEFAULT_8GB_HEAP_TILES) * TILE));

        // Even via trim_empty(1), an empty dedicated heap is dropped unconditionally.
        let h_ded2 = pool.insert_heap(12, 75, false, true);
        let (f_trim, b_trim, e_trim) = pool.trim_empty(1);
        assert_eq!((f_trim, b_trim, e_trim.len()), (1, 75 * TILE, 1));
        assert!(pool.heaps[h_ded2].is_none());
        assert_eq!(pool.stats(), (1, 0, 0, u64::from(DEFAULT_8GB_HEAP_TILES) * TILE));
    }
}
