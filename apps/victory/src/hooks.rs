//! Opt-in per-build title executable hooks (Wave 6A/6B):
//! - `VICTORY_HOOK_CBV_ALIGN=1`: align transient CBV allocations to 256 bytes (keep `0` until `heapfeed`).
//! - `VICTORY_HOOK_VIEW_FREE=1`: defer `desc_view_pool_free` until GPU work lands.
//! - `VICTORY_HOOK_STREAM_FINAL=1`: mark streamed physical chunks immutable until release.
//! - `VICTORY_HOOK_WCHEAP=1`: mark WC-heap buffers immutable between `tex_unlock` and next `tex_lock`.
//! - `VICTORY_HOOK_GLOBAL_TABLES=1`: serialize first-per-frame global descriptor table rewrites.
//!
//! Set `VICTORY_HOOKS=1` to enable all safe Wave 6A/6B hooks unless individually set to `0`.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

fn flag_explicit(name: &str) -> bool {
    matches!(
        std::env::var(name).ok().as_deref().map(str::trim),
        Some("1" | "true" | "on")
    )
}

fn flag_on(name: &str) -> bool {
    match std::env::var(name).ok().as_deref().map(str::trim) {
        Some("1" | "true" | "on") => true,
        Some("0" | "false" | "off") => false,
        _ => flag_explicit("VICTORY_HOOKS"),
    }
}

pub fn install(blake3_hex: &str, base: usize) {
    let cbv = flag_explicit("VICTORY_HOOK_CBV_ALIGN");
    let view_free = flag_on("VICTORY_HOOK_VIEW_FREE");
    let streamed = flag_on("VICTORY_HOOK_STREAM_FINAL");
    let wcheap = flag_on("VICTORY_HOOK_WCHEAP");
    let global_tables_on = flag_on("VICTORY_HOOK_GLOBAL_TABLES");
    if !(cbv || view_free || streamed || wcheap || global_tables_on) {
        return;
    }
    let Some(hooks) = victory_game::hooks::hooks(blake3_hex) else {
        tracing::warn!(hash = blake3_hex, "hooks: no table for this executable build");
        return;
    };
    if cbv {
        constant_uploads(hooks, base);
    }
    if view_free {
        view_pool_free(hooks, base);
    }
    if streamed {
        streamed_final(hooks, base);
    }
    if global_tables_on {
        global_tables(hooks, base);
    }
    if wcheap {
        wcheap_final(hooks, base);
    }
}

fn constant_uploads(hooks: &victory_game::hooks::Hooks, base: usize) {
    let mut placed = 0usize;
    for &rva in hooks.constant_alignments {
        // SAFETY: build verified by BLAKE3, byte-checked `mov r8d, 10h` -> `mov r8d, 100h`,
        // installed before title threads start.
        match unsafe {
            victory_loader::patch(
                base + rva,
                &[0x41, 0xB8, 0x10, 0, 0, 0],
                &[0x41, 0xB8, 0, 1, 0, 0],
            )
        } {
            Ok(()) => placed += 1,
            Err(e) => tracing::warn!("hook: constant alignment at title+{rva:#x} failed: {e}"),
        }
    }
    tracing::info!(
        "hook (VICTORY_HOOK_CBV_ALIGN=1): {placed}/{} transient CBV uploads aligned to 256 bytes",
        hooks.constant_alignments.len()
    );
}

static VIEW_POOL_FREE: AtomicUsize = AtomicUsize::new(0);

extern "system" fn view_pool_freed(slot: u64) -> u64 {
    victory_gpu::slotfree::defer(slot);
    0
}

fn view_pool_free(hooks: &victory_game::hooks::Hooks, base: usize) {
    let Some(f) = hooks.view_pool_free else {
        return;
    };
    // SAFETY: build verified by BLAKE3, entry bytes verified, installed pre-main.
    match unsafe {
        victory_loader::detour(
            base + f.rva,
            f.entry,
            f.rip_relative,
            view_pool_freed as *const () as usize,
            &VIEW_POOL_FREE,
        )
    } {
        Ok(()) => {
            victory_gpu::slotfree::placed(VIEW_POOL_FREE.load(Ordering::Acquire));
            tracing::info!(
                "hook (VICTORY_HOOK_VIEW_FREE=1): desc_view_pool_free detoured at title+{:#x}",
                f.rva
            );
        }
        Err(e) => tracing::warn!("hook: desc_view_pool_free at title+{:#x} failed: {e}", f.rva),
    }
}

static RELEASE: AtomicUsize = AtomicUsize::new(0);
static RELEASE_MAP: AtomicUsize = AtomicUsize::new(0);
static VERTEX_FILLS: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];
static WINDOW_GLOBALS: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];

fn pager_windows() -> victory_gpu::streamed::Windows {
    // SAFETY: title globals inside the mapped image, initialized pre-main.
    let read = |i: usize| unsafe {
        (WINDOW_GLOBALS[i].load(Ordering::Relaxed) as *const usize).read_volatile()
    };
    victory_gpu::streamed::Windows {
        cpu: read(0),
        size: read(1),
        gpu: read(2),
    }
}

unsafe fn physical_chunks(map: *const u8) -> Vec<(usize, usize)> {
    if map.is_null() {
        return Vec::new();
    }
    // SAFETY: valid title resource map (`+0` virtual count, `+1` physical count,
    // 24-byte `{source, destination, size}` entries from `+16`).
    unsafe {
        let virtuals = usize::from(map.read());
        let physicals = usize::from(map.add(1).read());
        (virtuals..virtuals + physicals)
            .map(|i| {
                let chunk = map.add(16 + 24 * i).cast::<u64>();
                (
                    chunk.add(1).read_unaligned() as usize,
                    chunk.add(2).read_unaligned() as usize,
                )
            })
            .collect()
    }
}

extern "system" fn chunks_placed(map: *const u8) {
    // SAFETY: map passed by title's place function, alive for this call.
    let chunks = unsafe { physical_chunks(map) };
    victory_gpu::streamed::placed(pager_windows(), &chunks);
}

extern "system" fn chunk_released(address: u64, size: u64, is_physical: u64) -> u64 {
    // SAFETY: original trampoline with identical ABI.
    let original: extern "system" fn(u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(RELEASE.load(Ordering::Acquire)) };
    if is_physical & 0xff != 0 {
        victory_gpu::streamed::released(pager_windows(), address as usize, size as usize, false);
    }
    original(address, size, is_physical)
}

extern "system" fn map_released(manager: usize, map: *const u8) -> u64 {
    // SAFETY: original trampoline with identical ABI.
    let original: extern "system" fn(usize, *const u8) -> u64 =
        unsafe { std::mem::transmute(RELEASE_MAP.load(Ordering::Acquire)) };
    if !map.is_null() {
        // SAFETY: title resource map (`+2` u16 whole-map page count).
        let (whole, chunks) =
            unsafe { (map.add(2).cast::<u16>().read_unaligned() != 0, physical_chunks(map)) };
        let windows = pager_windows();
        for (address, size) in chunks {
            if address != 0 && (whole || size < 0x801) {
                victory_gpu::streamed::released(windows, address, size, true);
            }
        }
    }
    original(manager, map)
}

fn vertex_copy_filled<const N: usize>(owner: u64, b: u64, c: u64, d: u64) -> u64 {
    // SAFETY: original trampoline taking <=4 integer args.
    let original: extern "system" fn(u64, u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(VERTEX_FILLS[N].load(Ordering::Acquire)) };
    let result = original(owner, b, c, d);
    if owner != 0 {
        // SAFETY: `owner+32` copy -> `copy+32` `rage_gpu_buffer` (`+8` count, `+0xC` stride&0xFFF, `+0x18` memory).
        let (memory, len) = unsafe {
            let copy = (owner as *const u8).add(32).cast::<usize>().read_unaligned();
            let buffer = if copy == 0 {
                0
            } else {
                (copy as *const u8).add(32).cast::<usize>().read_unaligned()
            };
            if buffer == 0 {
                (0, 0)
            } else {
                let p = buffer as *const u8;
                let count = p.add(8).cast::<u32>().read_unaligned() as usize;
                let stride = usize::from(p.add(0xC).cast::<u16>().read_unaligned() & 0x0FFF);
                let mem = p.add(0x18).cast::<usize>().read_unaligned();
                (mem, count.saturating_mul(stride))
            }
        };
        victory_gpu::streamed::filled(pager_windows(), memory, len);
    }
    result
}

extern "system" fn vertex_copy_filled_0(owner: u64, b: u64, c: u64, d: u64) -> u64 {
    vertex_copy_filled::<0>(owner, b, c, d)
}

extern "system" fn vertex_copy_filled_1(owner: u64, b: u64, c: u64, d: u64) -> u64 {
    vertex_copy_filled::<1>(owner, b, c, d)
}

extern "system" fn vertex_copy_filled_2(owner: u64, b: u64, c: u64, d: u64) -> u64 {
    vertex_copy_filled::<2>(owner, b, c, d)
}

fn streamed_final(hooks: &victory_game::hooks::Hooks, base: usize) {
    let Some(chunks) = hooks.streamed else {
        return;
    };
    for (slot, rva) in WINDOW_GLOBALS
        .iter()
        .zip([chunks.window_a, chunks.window_size, chunks.window_b])
    {
        slot.store(base + rva, Ordering::Relaxed);
    }
    let fills = [
        ("gbuf_vertex_copy_fill_q", vertex_copy_filled_0 as *const () as usize),
        ("gbuf_vertex_copy_fill_from_editor_q", vertex_copy_filled_1 as *const () as usize),
        ("gbuf_vertex_copy_fill_b_q", vertex_copy_filled_2 as *const () as usize),
    ];
    for (((name, hook), f), orig) in fills
        .into_iter()
        .zip(&chunks.vertex_copy_fills)
        .zip(&VERTEX_FILLS)
    {
        // SAFETY: build verified by BLAKE3, entry verified, installed pre-main.
        if let Err(e) = unsafe { victory_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, orig) } {
            tracing::warn!("hook: {name} at title+{:#x} failed: {e}", f.rva);
        }
    }
    // Place release detours before replacing `place` so no chunk can stay final past release.
    let releases = [
        ("xmem_stream_free_single_chunk_q", &chunks.release, chunk_released as *const () as usize, &RELEASE),
        ("xmem_resource_map_release_q", &chunks.release_map, map_released as *const () as usize, &RELEASE_MAP),
    ];
    for (name, f, hook, orig) in releases {
        // SAFETY: as above.
        if let Err(e) = unsafe { victory_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, orig) } {
            tracing::warn!("hook: {name} at title+{:#x} failed: {e}; streamed_final aborted", f.rva);
            return;
        }
    }
    let f = &chunks.place;
    // SAFETY: as above; replaces `xmem_pager_writeback_ranges_if_unaliased_q` whole.
    match unsafe { victory_loader::replace(base + f.rva, f.entry, chunks_placed as *const () as usize) } {
        Ok(()) => tracing::info!(
            "hook (VICTORY_HOOK_STREAM_FINAL=1): streamed chunks place/release/fills active (place=title+{:#x})",
            f.rva
        ),
        Err(e) => tracing::warn!("hook: place at title+{:#x} failed: {e}", f.rva),
    }
}

// --- Wave 6B: Global descriptor table serialization (`VICTORY_HOOK_GLOBAL_TABLES=1`) ---

static GLOBAL_TABLE_BINDS: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
static GLOBAL_TABLE_WRITTEN: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
static GLOBAL_TABLE_LOCK: Mutex<()> = Mutex::new(());
static GLOBAL_TABLE_COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

thread_local! {
    static GLOBAL_TABLE_INSIDE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn global_table_bound<const N: usize>(context: u64, block: u64) -> u64 {
    // SAFETY: original trampoline with identical ABI.
    let original: extern "system" fn(u64, u64) -> u64 =
        unsafe { std::mem::transmute(GLOBAL_TABLE_BINDS[N].load(Ordering::Acquire)) };
    let index = block as u32 as usize;
    let written = index < GLOBAL_TABLE_WRITTEN[1].load(Ordering::Relaxed)
        // SAFETY: title per-block written-flag byte array inside the mapped image.
        && unsafe {
            ((GLOBAL_TABLE_WRITTEN[0].load(Ordering::Relaxed) + index) as *const u8).read_volatile()
        } & 1
            != 0;
    if written || GLOBAL_TABLE_INSIDE.get() {
        return original(context, block);
    }
    let held = match GLOBAL_TABLE_LOCK.try_lock() {
        Ok(held) => held,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            GLOBAL_TABLE_COUNTS[1].fetch_add(1, Ordering::Relaxed);
            GLOBAL_TABLE_LOCK.lock().unwrap_or_else(|e| e.into_inner())
        }
    };
    GLOBAL_TABLE_COUNTS[0].fetch_add(1, Ordering::Relaxed);
    GLOBAL_TABLE_INSIDE.set(true);
    let result = original(context, block);
    GLOBAL_TABLE_INSIDE.set(false);
    drop(held);
    result
}

extern "system" fn global_table_bound_gfx(context: u64, block: u64) -> u64 {
    global_table_bound::<0>(context, block)
}

extern "system" fn global_table_bound_compute(context: u64, block: u64) -> u64 {
    global_table_bound::<1>(context, block)
}

fn global_tables(hooks: &victory_game::hooks::Hooks, base: usize) {
    let Some(tables) = hooks.global_tables else {
        return;
    };
    GLOBAL_TABLE_WRITTEN[0].store(base + tables.written, Ordering::Relaxed);
    GLOBAL_TABLE_WRITTEN[1].store(tables.blocks, Ordering::Relaxed);
    let binds = [
        ("desc_global_table_bind_gfx_q", global_table_bound_gfx as *const () as usize),
        ("desc_global_table_bind_compute_q", global_table_bound_compute as *const () as usize),
    ];
    let mut placed = 0usize;
    for (((name, hook), f), orig) in binds
        .into_iter()
        .zip(&tables.binds)
        .zip(&GLOBAL_TABLE_BINDS)
    {
        // SAFETY: build & entry bytes verified, installed pre-main.
        match unsafe { victory_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, orig) } {
            Ok(()) => placed += 1,
            Err(e) => tracing::warn!("hook: {name} at title+{:#x} failed: {e}", f.rva),
        }
    }
    tracing::info!(
        "hook (VICTORY_HOOK_GLOBAL_TABLES=1): {placed}/2 global descriptor table binds serialized"
    );
}

// --- Wave 6B: Write-combined heap final write windows (`VICTORY_HOOK_WCHEAP=1`) ---

static GBUF_CREATE: AtomicUsize = AtomicUsize::new(0);
static TEX_LOCK: AtomicUsize = AtomicUsize::new(0);
static TEX_UNLOCK: AtomicUsize = AtomicUsize::new(0);
static RELEASE_PARTS: AtomicUsize = AtomicUsize::new(0);
static BUFFER_RELEASE: AtomicUsize = AtomicUsize::new(0);

unsafe fn wcheap_resource_at(resource: *const u8) -> victory_gpu::wcheap::Resource {
    // SAFETY: live `rage_gpu_buffer` passed by title code.
    unsafe {
        let count = resource.add(8).cast::<u32>().read_unaligned() as usize;
        let stride = usize::from(resource.add(0xC).cast::<u16>().read_unaligned() & 0x0FFF);
        victory_gpu::wcheap::Resource {
            bind: resource.add(0xE).cast::<u16>().read_unaligned(),
            mem_flags: resource.add(0x10).cast::<u16>().read_unaligned(),
            memory: resource.add(0x18).cast::<u64>().read_unaligned() as usize,
            len: count.saturating_mul(stride),
        }
    }
}

unsafe fn wcheap_lock_at(lock: *const u8) -> victory_gpu::wcheap::Lock {
    // SAFETY: live 64-byte `rage_tex_lock` passed by title code.
    unsafe {
        let resource = lock.add(0x30).cast::<u64>().read_unaligned() as *const u8;
        victory_gpu::wcheap::Lock {
            ptr: lock.cast::<u64>().read_unaligned() as usize,
            size: lock.add(0x18).cast::<u32>().read_unaligned() as usize,
            mode: lock.add(0x3C).read(),
            resource: (!resource.is_null()).then(|| wcheap_resource_at(resource)),
        }
    }
}

extern "system" fn wc_buffer_parts_released(parts: *const u8) -> u64 {
    // SAFETY: original trampoline with identical ABI.
    let original: extern "system" fn(*const u8) -> u64 =
        unsafe { std::mem::transmute(RELEASE_PARTS.load(Ordering::Acquire)) };
    if !parts.is_null() {
        // SAFETY: live buffer parts struct (`+0x18` memory, `+0x10` cpu_kind).
        let (memory, cpu_kind) = unsafe {
            (
                parts.add(0x18).cast::<u64>().read_unaligned() as usize,
                parts.add(0x10).read(),
            )
        };
        victory_gpu::wcheap::released(memory, cpu_kind);
    }
    original(parts)
}

extern "system" fn wc_buffer_released(buffer: *const u8) -> u64 {
    // SAFETY: original trampoline with identical ABI.
    let original: extern "system" fn(*const u8) -> u64 =
        unsafe { std::mem::transmute(BUFFER_RELEASE.load(Ordering::Acquire)) };
    if !buffer.is_null() {
        // SAFETY: live `rage_gpu_buffer` passed by title.
        let res = unsafe { wcheap_resource_at(buffer) };
        victory_gpu::wcheap::buffer_releasing(res);
    }
    original(buffer)
}

extern "system" fn wc_tex_unlocking(lock: *mut u8) -> u64 {
    // SAFETY: original trampoline with identical ABI.
    let original: extern "system" fn(*mut u8) -> u64 =
        unsafe { std::mem::transmute(TEX_UNLOCK.load(Ordering::Acquire)) };
    if !lock.is_null() {
        // SAFETY: live `rage_tex_lock` passed by title.
        let l = unsafe { wcheap_lock_at(lock) };
        victory_gpu::wcheap::unlocking(l);
    }
    original(lock)
}

extern "system" fn wc_tex_locking(lock: *mut u8) -> u64 {
    // SAFETY: original trampoline with identical ABI.
    let original: extern "system" fn(*mut u8) -> u64 =
        unsafe { std::mem::transmute(TEX_LOCK.load(Ordering::Acquire)) };
    let result = original(lock);
    if result & 0xff != 0 && !lock.is_null() {
        // SAFETY: live `rage_tex_lock` populated by `original(lock)`.
        let l = unsafe { wcheap_lock_at(lock) };
        victory_gpu::wcheap::locked(l);
    }
    result
}

extern "system" fn wc_gbuf_creating(buf: *const u8, init: *const u8) -> u64 {
    // SAFETY: original trampoline with identical ABI.
    let original: extern "system" fn(*const u8, *const u8) -> u64 =
        unsafe { std::mem::transmute(GBUF_CREATE.load(Ordering::Acquire)) };
    let (allocates, initial_data) = if init.is_null() {
        (true, false)
    } else {
        // SAFETY: init descriptor (`+0` src ptr, `+8` size, `+0x10` external memory ptr).
        unsafe {
            let src = init.cast::<u64>().read_unaligned();
            let size = init.add(8).cast::<u64>().read_unaligned();
            let ext = init.add(0x10).cast::<u64>().read_unaligned();
            (ext == 0, src != 0 && size != 0)
        }
    };
    let result = original(buf, init);
    if result & 0xff != 0 && allocates && !buf.is_null() {
        // SAFETY: live `rage_gpu_buffer` populated by `original`.
        let res = unsafe { wcheap_resource_at(buf) };
        victory_gpu::wcheap::created(res, initial_data);
    }
    result
}

fn wcheap_final(hooks: &victory_game::hooks::Hooks, base: usize) {
    let Some(w) = hooks.wcheap else {
        return;
    };
    // Place release & lock invalidation detours before unlock & create so no
    // buffer can remain final across a write lock or release.
    let detours = [
        ("gbuf_release_parts", &w.release, wc_buffer_parts_released as *const () as usize, &RELEASE_PARTS),
        ("gbuf_release", &w.buffer_release, wc_buffer_released as *const () as usize, &BUFFER_RELEASE),
        ("tex_lock", &w.lock, wc_tex_locking as *const () as usize, &TEX_LOCK),
        ("tex_unlock", &w.unlock, wc_tex_unlocking as *const () as usize, &TEX_UNLOCK),
        ("gbuf_create_resource", &w.create, wc_gbuf_creating as *const () as usize, &GBUF_CREATE),
    ];
    for (name, f, hook, orig) in detours {
        // SAFETY: build & entry bytes verified, installed pre-main.
        if let Err(e) = unsafe { victory_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, orig) } {
            tracing::warn!("hook: {name} at title+{:#x} failed: {e}; wcheap aborted", f.rva);
            return;
        }
    }
    victory_gpu::wcheap::enable();
    tracing::info!(
        "hook (VICTORY_HOOK_WCHEAP=1): WC-heap create/lock/unlock/release final windows active"
    );
}
