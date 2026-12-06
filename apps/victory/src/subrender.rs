use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use victory_game::subrender::{Act, By, Fill, Subrender, Table};

const BUILT: usize = 5;

struct Live {
    table: &'static Subrender,
    base: usize,
    homes: Vec<usize>,
    added: &'static [u8],
}

static LIVE: OnceLock<Live> = OnceLock::new();

fn element(by: By, k: usize, index: u8) -> usize {
    match by {
        By::Slot => index as usize + 1,
        By::Worker => index as usize,
        By::Thread | By::Rank => BUILT + k,
    }
}

fn elements(by: By, highest: u8) -> (usize, usize) {
    match by {
        By::Slot => (BUILT + 1, highest as usize + 2),
        By::Worker => (BUILT, highest as usize + 1),
        By::Thread | By::Rank => (BUILT, 16),
    }
}

fn room(t: &Table, highest: u8) -> usize {
    let (built, all) = elements(t.by, highest);
    t.len - built * t.stride + all * t.stride
}

impl Live {
    fn added_elements(&self, i: usize, mut each: impl FnMut(usize, usize)) {
        let t = &self.table.tables[i];
        let (built, _) = elements(t.by, 0);
        for &row in t.rows {
            let first = self.homes[i] + row;
            for (k, &index) in self.added.iter().enumerate() {
                each(
                    first + element(t.by, k, index) * t.stride,
                    first + (built - 1) * t.stride,
                );
            }
        }
    }
}

static TRACK: std::sync::RwLock<
    Option<std::collections::HashMap<usize, &'static [AtomicU64; 6]>>,
> = std::sync::RwLock::new(None);

extern "C" fn track_cell(entry: usize, slot: usize, kind: usize) -> *const AtomicU64 {
    let at = ((slot - BUILT) * 2 + kind).min(5);
    if let Some(cells) = TRACK
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|map| map.get(&entry))
    {
        return &cells[at];
    }
    let mut map = TRACK.write().unwrap_or_else(|e| e.into_inner());
    let cells = *map
        .get_or_insert_with(Default::default)
        .entry(entry)
        .or_insert_with(|| Box::leak(Box::new([const { AtomicU64::new(0) }; 6])));
    &cells[at]
}

fn track_made(entry: usize, _: usize) {
    if let Some(cells) = TRACK
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|map| map.get(&entry))
    {
        for cell in cells.iter() {
            cell.store(0, Ordering::Relaxed);
        }
    }
}

#[repr(C, align(16))]
struct View([u8; 32]);

static SHADOW_VIEWS: std::sync::RwLock<
    Option<std::collections::HashMap<(usize, usize, usize), usize>>,
> = std::sync::RwLock::new(None);

extern "C" fn shadow_view(row: usize, scaled: usize, index: usize) -> usize {
    let key = (row, scaled >> 4, index);
    let known = SHADOW_VIEWS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|map| map.get(&key).copied());
    let view = known.unwrap_or_else(|| {
        let mut map = SHADOW_VIEWS.write().unwrap_or_else(|e| e.into_inner());
        *map.get_or_insert_with(Default::default)
            .entry(key)
            .or_insert_with(|| Box::leak(Box::new(View([0; 32]))) as *mut View as usize)
    });
    unsafe {
        let first = *((*(row as *const usize) + index * 8) as *const usize);
        std::ptr::copy_nonoverlapping(first as *const u8, view as *mut u8, 32);
    }
    view
}

unsafe extern "C" {
    fn victory_shadow_view_r12();
    fn victory_shadow_view_r15();
    fn victory_track_load_first();
    fn victory_track_store_first();
    fn victory_track_clear_second();
    fn victory_track_load_second();
    fn victory_track_store_second();
    fn victory_track_clear_first();
}

std::arch::global_asm!(
    "
    .globl victory_track_cell
victory_track_cell:
    pushfq
    push rbp
    mov rbp, rsp
    push rcx
    push rdx
    push r8
    push r9
    push r10
    push r11
    lea rsp, [rsp - 0x80]
    and rsp, -16
    movups [rsp + 0x20], xmm0
    movups [rsp + 0x30], xmm1
    movups [rsp + 0x40], xmm2
    movups [rsp + 0x50], xmm3
    movups [rsp + 0x60], xmm4
    movups [rsp + 0x70], xmm5
    mov rcx, [rbp + 40]
    mov rdx, [rbp + 32]
    mov r8, [rbp + 24]
    call {cell}
    movups xmm0, [rsp + 0x20]
    movups xmm1, [rsp + 0x30]
    movups xmm2, [rsp + 0x40]
    movups xmm3, [rsp + 0x50]
    movups xmm4, [rsp + 0x60]
    movups xmm5, [rsp + 0x70]
    lea rsp, [rbp - 48]
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdx
    pop rcx
    pop rbp
    popfq
    ret

    .globl victory_shadow_view
victory_shadow_view:
    pushfq
    push rbp
    mov rbp, rsp
    push rcx
    push rdx
    push r8
    push r9
    push r10
    push r11
    lea rsp, [rsp - 0x80]
    and rsp, -16
    movups [rsp + 0x20], xmm0
    movups [rsp + 0x30], xmm1
    movups [rsp + 0x40], xmm2
    movups [rsp + 0x50], xmm3
    movups [rsp + 0x60], xmm4
    movups [rsp + 0x70], xmm5
    mov rcx, [rbp + 40]
    mov rdx, [rbp + 32]
    mov r8, [rbp + 24]
    call {view}
    movups xmm0, [rsp + 0x20]
    movups xmm1, [rsp + 0x30]
    movups xmm2, [rsp + 0x40]
    movups xmm3, [rsp + 0x50]
    movups xmm4, [rsp + 0x60]
    movups xmm5, [rsp + 0x70]
    lea rsp, [rbp - 48]
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdx
    pop rcx
    pop rbp
    popfq
    ret

    .globl victory_shadow_view_r12
victory_shadow_view_r12:
    pushfq
    cmp eax, 80
    jae 1f
    mov rax, [rax + rdx]
    mov r12, [rax + rcx*8]
    popfq
    ret
1:  push rdx
    push rax
    push rcx
    call victory_shadow_view
    lea rsp, [rsp + 24]
    mov r12, rax
    popfq
    ret

    .globl victory_shadow_view_r15
victory_shadow_view_r15:
    pushfq
    cmp eax, 80
    jae 1f
    mov rax, [rax + rdx]
    mov r15, [rax + rcx*8]
    popfq
    ret
1:  push rdx
    push rax
    push rcx
    call victory_shadow_view
    lea rsp, [rsp + 24]
    mov r15, rax
    popfq
    ret

    .globl victory_track_load_first
victory_track_load_first:
    cmp edi, 5
    jae 1f
    mov r12, [r13 + rdi*8]
    ret
1:  push rax
    push r13
    push rdi
    push 0
    call victory_track_cell
    lea rsp, [rsp + 24]
    mov r12, [rax]
    pop rax
    ret

    .globl victory_track_store_first
victory_track_store_first:
    cmp edi, 5
    jae 1f
    mov [r13 + rdi*8], r12
    ret
1:  push rax
    push r13
    push rdi
    push 0
    call victory_track_cell
    lea rsp, [rsp + 24]
    mov [rax], r12
    pop rax
    ret

    .globl victory_track_clear_second
victory_track_clear_second:
    pushfq
    cmp edi, 5
    jae 1f
    mov qword ptr [r13 + rdi*8 + 0x28], 0
    popfq
    ret
1:  push rax
    push r13
    push rdi
    push 1
    call victory_track_cell
    lea rsp, [rsp + 24]
    mov qword ptr [rax], 0
    pop rax
    popfq
    ret

    .globl victory_track_load_second
victory_track_load_second:
    cmp r12d, 5
    jae 1f
    mov rbx, [r14 + r12*8 + 0x28]
    ret
1:  push rax
    push r14
    push r12
    push 1
    call victory_track_cell
    lea rsp, [rsp + 24]
    mov rbx, [rax]
    pop rax
    ret

    .globl victory_track_store_second
victory_track_store_second:
    cmp r12d, 5
    jae 1f
    mov [r14 + r12*8 + 0x28], rbx
    ret
1:  push rax
    push r14
    push r12
    push 1
    call victory_track_cell
    lea rsp, [rsp + 24]
    mov [rax], rbx
    pop rax
    ret

    .globl victory_track_clear_first
victory_track_clear_first:
    pushfq
    cmp r12d, 5
    jae 1f
    mov qword ptr [r14 + r12*8], 0
    popfq
    ret
1:  push rax
    push r14
    push r12
    push 0
    call victory_track_cell
    lea rsp, [rsp + 24]
    mov qword ptr [rax], 0
    pop rax
    popfq
    ret
    ",
    cell = sym track_cell,
    view = sym shadow_view,
);

static RUN_PHASES: AtomicUsize = AtomicUsize::new(0);

extern "system" fn run_phases(list: usize, b: usize, c: usize, d: usize) -> u64 {
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| {
        let Some(live) = LIVE.get() else { return };
        let s = live.table;
        for (i, t) in s.tables.iter().enumerate() {
            if t.fill == Fill::Copy {
                live.added_elements(i, |element, last| unsafe {
                    std::ptr::copy_nonoverlapping(last as *const u8, element as *mut u8, t.stride);
                    for &at in t.fix {
                        let pointer = (element + at) as *mut usize;
                        if let Some(inside) =
                            pointer.read().checked_sub(last).filter(|&inside| inside < t.stride)
                        {
                            pointer.write(element + inside);
                        }
                    }
                });
            }
        }
        let create: extern "system" fn(u32) -> usize =
            unsafe { std::mem::transmute(live.base + s.semaphore_create) };
        live.added_elements(s.wait_semaphores, |element, _| unsafe {
            (element as *mut usize).write(create(0))
        });
        victory_loader::replay_for(live.added);
    });
    let original: extern "system" fn(usize, usize, usize, usize) -> u64 =
        unsafe { std::mem::transmute(RUN_PHASES.load(Ordering::Acquire)) };
    original(list, b, c, d)
}

static RESET: AtomicUsize = AtomicUsize::new(0);

extern "system" fn reset(a: usize, b: usize, c: usize, d: usize) -> u64 {
    let original: extern "system" fn(usize, usize, usize, usize) -> u64 =
        unsafe { std::mem::transmute(RESET.load(Ordering::Acquire)) };
    let result = original(a, b, c, d);
    if let Some(live) = LIVE.get() {
        let i = live.table.reset.1;
        let stride = live.table.tables[i].stride;
        live.added_elements(i, |element, _| unsafe {
            std::ptr::write_bytes(element as *mut u8, 0xFF, stride)
        });
    }
    result
}

fn built(first: usize, k: usize) {
    let Some(live) = LIVE.get() else { return };
    let built = &live.table.built[k];
    let (count, _) = elements(built.by, 0);
    let rel = i32::from_le_bytes([
        built.call.bytes[1],
        built.call.bytes[2],
        built.call.bytes[3],
        built.call.bytes[4],
    ]);
    let callee = (live.base + built.call.rva + 5).wrapping_add_signed(rel as isize);
    for &row in built.rows {
        let last = first.wrapping_add_signed(row);
        for (k, &index) in live.added.iter().enumerate() {
            let added = match built.into {
                Some(table) => live.homes[table] + element(built.by, k, index) * built.stride,
                None => last + (element(built.by, k, index) - (count - 1)) * built.stride,
            };
            unsafe {
                match built.act {
                    Act::Call => {
                        let call: extern "system" fn(usize) -> usize = std::mem::transmute(callee);
                        call(added);
                    }
                    Act::Copy => std::ptr::copy_nonoverlapping(
                        last as *const u8,
                        added as *mut u8,
                        built.stride,
                    ),
                }
            }
        }
    }
}

static VIEWPORTS_CREATE: AtomicUsize = AtomicUsize::new(0);
static VIEWPORTS_REFRESH: AtomicUsize = AtomicUsize::new(0);

fn slot_viewports() {
    let Some(live) = LIVE.get() else { return };
    let v = &live.table.slot_viewports;
    let table = live.homes[v.table] as *mut usize;
    unsafe {
        let last = table.add(BUILT + 1).read();
        if last == 0 {
            return;
        }
        let allocate: extern "system" fn(usize) -> usize =
            std::mem::transmute(live.base + v.allocate);
        for &index in live.added {
            for entry in [index as usize + 1, index as usize + 2] {
                let mut viewport = table.add(entry).read();
                if viewport == 0 {
                    viewport = allocate(v.size);
                    if viewport == 0 {
                        continue;
                    }
                }
                std::ptr::copy_nonoverlapping(last as *const u8, viewport as *mut u8, v.size);
                table.add(entry).write(viewport);
            }
        }
    }
}

extern "system" fn viewports_create(a: usize, b: usize, c: usize, d: usize) -> u64 {
    let original: extern "system" fn(usize, usize, usize, usize) -> u64 =
        unsafe { std::mem::transmute(VIEWPORTS_CREATE.load(Ordering::Acquire)) };
    let result = original(a, b, c, d);
    slot_viewports();
    result
}

extern "system" fn viewports_refresh(a: usize, b: usize, c: usize, d: usize) -> u64 {
    let original: extern "system" fn(usize, usize, usize, usize) -> u64 =
        unsafe { std::mem::transmute(VIEWPORTS_REFRESH.load(Ordering::Acquire)) };
    let result = original(a, b, c, d);
    slot_viewports();
    result
}

fn particle_arrays(s: &Subrender) -> ([(usize, usize, u8); 3], usize) {
    let all = *s.added.iter().max().unwrap_or(&0) as usize + 1;
    let mut at = s.particles.size;
    let arrays = s.particles.arrays.map(|(_, stride, fill)| {
        let array = (at, all * stride, fill);
        at += (all * stride).next_multiple_of(8);
        array
    });
    (arrays, at.next_multiple_of(16))
}

static PARTICLES: AtomicUsize = AtomicUsize::new(0);

extern "system" fn particles(this: usize, b: usize, c: usize, d: usize) -> usize {
    let original: extern "system" fn(usize, usize, usize, usize) -> usize =
        unsafe { std::mem::transmute(PARTICLES.load(Ordering::Acquire)) };
    let result = original(this, b, c, d);
    if let Some(live) = LIVE.get() {
        for (at, bytes, fill) in particle_arrays(live.table).0 {
            unsafe { std::ptr::write_bytes((this + at) as *mut u8, fill, bytes) };
        }
    }
    result
}

fn async_queue_size(s: &Subrender) -> usize {
    (s.async_queue.events_at + (*s.added.iter().max().unwrap_or(&0) as usize + 2) * 8)
        .next_multiple_of(16)
}

extern "system" fn async_queue(this: usize, b: usize, c: usize, d: usize) -> usize {
    let Some(live) = LIVE.get() else { return 0 };
    let q = &live.table.async_queue;
    let rel = i32::from_le_bytes([
        q.construct.bytes[1],
        q.construct.bytes[2],
        q.construct.bytes[3],
        q.construct.bytes[4],
    ]);
    let target = (live.base + q.construct.rva + 5).wrapping_add_signed(rel as isize);
    unsafe {
        let constructor: extern "system" fn(usize, usize, usize, usize) -> usize =
            std::mem::transmute(target);
        let result = constructor(this, b, c, d);
        let create: extern "system" fn() -> usize = std::mem::transmute(live.base + q.event_create);
        for slot in BUILT + 1..(async_queue_size(live.table) - q.events_at) / 8 {
            ((this + q.events_at + slot * 8) as *mut usize).write(create());
        }
        result
    }
}

fn index_store_stub(s: &Subrender) -> Vec<u8> {
    let mut stub = s.index_store.old.to_vec();
    stub.extend([0x40, 0x80, 0xFE, BUILT as u8, 0x72, 0x04]);
    stub.extend([0x40, 0x80, 0xC6, s.added[0] - BUILT as u8]);
    stub.extend([0x40, 0x88, 0xB0]);
    stub.extend((s.index_at as u32).to_le_bytes());
    stub.push(0xC3);
    stub
}

fn tag_stub(s: &Subrender) -> Vec<u8> {
    let mut stub = s.tag_index.old.to_vec();
    stub.extend([0x41, 0x80, 0xFA, s.added[0], 0x72, 0x04]);
    stub.extend([0x41, 0x83, 0xEA, s.added[0] - BUILT as u8]);
    stub.push(0xC3);
    stub
}

fn asked(most: usize) -> Option<usize> {
    let Ok(text) = std::env::var("VICTORY_SUBRENDER_WORKERS") else {
        return None;
    };
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    match trimmed.parse::<usize>() {
        Ok(n) if n == BUILT => None,
        Ok(n) if (BUILT + 1..=most).contains(&n) => Some(n),
        _ => {
            tracing::warn!(
                "recording threads: VICTORY_SUBRENDER_WORKERS={trimmed} is not {BUILT} to {most}; keeping {BUILT}"
            );
            None
        }
    }
}

/// Call before any other hook is placed so `move_data` rewrites all original instructions.
pub fn recording_threads(blake3_hex: &str, base: usize) {
    let Some(s) = victory_game::hooks::hooks(blake3_hex).and_then(|h| h.subrender) else {
        return;
    };
    let Some(threads) = asked((BUILT + s.added.len().min(victory_loader::MAX_ADDED)).min(8)) else {
        return;
    };
    let added = &s.added[..threads - BUILT];
    let Some(tls) = victory_loader::title_tls_index() else {
        tracing::warn!("recording threads: title TLS index unknown; keeping {BUILT}");
        return;
    };
    let highest = *s.added.iter().max().unwrap_or(&0);

    let moved: Vec<victory_loader::Moved> = s
        .tables
        .iter()
        .map(|t| victory_loader::Moved {
            rva: t.rva as u32,
            len: t.len as u32,
            room: room(t, highest) as u32,
            sites: t.sites,
            extra: t.extra,
            fields: t.fields,
        })
        .collect();
    let homes = match unsafe { victory_loader::move_data(base, &moved) } {
        Ok(homes) => homes,
        Err(e) => {
            tracing::warn!("recording threads: arrays not moved: {e}; keeping {BUILT}");
            return;
        }
    };
    let sites: u32 = s.tables.iter().map(|t| t.sites).sum();
    tracing::info!(
        "hook: recording threads: {} arrays moved, {sites} instructions relocated",
        s.tables.len()
    );
    let live = LIVE.get_or_init(|| Live {
        table: s,
        base,
        homes,
        added,
    });
    for (i, t) in s.tables.iter().enumerate() {
        if t.fill == Fill::Ones {
            live.added_elements(i, |element, _| unsafe {
                std::ptr::write_bytes(element as *mut u8, 0xFF, t.stride)
            });
        }
    }

    match place(s, base, tls, threads) {
        Ok(replayed) => tracing::info!(
            "recording threads: {threads} (added index bytes {added:?}), {replayed} setters replayed; async compute off"
        ),
        Err(e) => tracing::warn!("recording threads: {e}; keeping {BUILT}"),
    }
}

fn place(s: &'static Subrender, base: usize, tls: u32, threads: usize) -> Result<usize, String> {
    let patch = |what: &str, rva: usize, old: &[u8], new: &[u8]| unsafe {
        victory_loader::patch(base + rva, old, new)
            .map_err(|e| format!("{what} at title+{rva:#x} not patched: {e}"))
    };
    let ends = |starts: &[usize]| -> Result<Vec<(usize, usize)>, String> {
        let rvas: Vec<u32> = starts.iter().map(|&f| f as u32).collect();
        unsafe { victory_loader::function_ends(base, &rvas) }
            .iter()
            .zip(starts)
            .map(|(end, &start)| {
                end.map(|end| (base + start, base + end as usize))
                    .ok_or(format!("title+{start:#x} is no function of the image"))
            })
            .collect()
    };
    let detour = |what: &str, rva: usize, hook: usize, original: &AtomicUsize| -> Result<(), String> {
        let (start, end) = ends(&[rva])?[0];
        unsafe { victory_loader::detour_found(start, end, hook, original) }
            .map_err(|e| format!("{what} at title+{rva:#x} not placed: {e}"))
    };
    let with_last = |site: &victory_game::subrender::Site, last: &[u8]| -> Vec<u8> {
        let mut new = site.old.to_vec();
        let at = new.len() - last.len();
        new[at..].copy_from_slice(last);
        new
    };

    victory_loader::replay_bytes(tls, s.flag_at, s.index_at);
    let dirty = LIVE.get().map_or(0, |live| live.homes[s.dirty_words]);
    victory_loader::replay_dirty(std::array::from_fn(|row| {
        dirty + s.tables[s.dirty_words].rows[row]
    }));
    let starts: Vec<usize> = s.replay.iter().map(|&(start, _)| start).collect();
    let functions: Vec<(usize, usize, u32)> = ends(&starts)?
        .iter()
        .zip(s.replay)
        .map(|(&(start, end), &(_, dirty))| (start, end, dirty))
        .collect();
    let failed = unsafe { victory_loader::replay_install(&functions) };
    if let Some((at, e)) = failed.first() {
        return Err(format!(
            "{} of {} setters not detoured, first at {at:#x}: {e}",
            failed.len(),
            s.replay.len()
        ));
    }

    let p = &s.particles;
    let (arrays, size) = particle_arrays(s);
    patch(
        "particle manager size",
        p.alloc.rva,
        p.alloc.old,
        &with_last(&p.alloc, &(size as u32).to_le_bytes()),
    )?;
    patch(
        "particle manager size",
        p.free.rva,
        p.free.old,
        &with_last(&p.free, &(size as u32).to_le_bytes()),
    )?;
    detour(
        "particle manager constructor",
        p.constructor,
        particles as *const () as usize,
        &PARTICLES,
    )?;
    for &(rva, array) in p.uses {
        patch(
            "particle array offset",
            rva,
            &(p.arrays[array].0 as u32).to_le_bytes(),
            &(arrays[array].0 as u32).to_le_bytes(),
        )?;
    }

    let q = &s.async_queue;
    let size = (async_queue_size(s) as u32).to_le_bytes();
    patch("async queue size", q.alloc.rva, q.alloc.old, &with_last(&q.alloc, &size))?;
    patch("async queue size", q.free.rva, q.free.old, &with_last(&q.free, &size))?;
    unsafe {
        victory_loader::call_site(
            base + q.construct.rva,
            &q.construct.bytes,
            async_queue as *const () as usize,
        )
    }
    .map_err(|e| format!("async queue constructor call not replaced: {e}"))?;

    for (k, b) in s.built.iter().enumerate() {
        unsafe { victory_loader::call_after(base + b.call.rva, &b.call.bytes, built, k) }
            .map_err(|e| format!("call at title+{:#x} not replaced: {e}", b.call.rva))?;
    }
    for (site, size) in s.grown {
        patch("object size", site.rva, site.old, &with_last(site, &size.to_le_bytes()))?;
    }
    detour(
        "slot viewports create",
        s.slot_viewports.create,
        viewports_create as *const () as usize,
        &VIEWPORTS_CREATE,
    )?;
    detour(
        "slot viewports refresh",
        s.slot_viewports.refresh,
        viewports_refresh as *const () as usize,
        &VIEWPORTS_REFRESH,
    )?;
    detour("array reset", s.reset.0, reset as *const () as usize, &RESET)?;

    unsafe { victory_loader::call_stub(base + s.tag_index.rva, s.tag_index.old, &tag_stub(s)) }
        .map_err(|e| format!("waiter tag at title+{:#x} not patched: {e}", s.tag_index.rva))?;
    unsafe {
        victory_loader::call_stub(
            base + s.index_store.rva,
            s.index_store.old,
            &index_store_stub(s),
        )
    }
    .map_err(|e| format!("index byte store at title+{:#x} not patched: {e}", s.index_store.rva))?;

    for bound in &s.rank_bounds {
        patch(
            "rank bound",
            bound.rva,
            bound.old,
            &with_last(bound, &[(BUILT + s.added.len() - 1) as u8]),
        )?;
    }

    let routines: [unsafe extern "C" fn(); 6] = [
        victory_track_load_first,
        victory_track_store_first,
        victory_track_clear_second,
        victory_track_load_second,
        victory_track_store_second,
        victory_track_clear_first,
    ];
    for (site, routine) in s.track_slots.iter().zip(routines) {
        let mut stub = vec![0xFF, 0x25, 0, 0, 0, 0];
        stub.extend((routine as usize as u64).to_le_bytes());
        unsafe { victory_loader::call_stub(base + site.rva, site.old, &stub) }
            .map_err(|e| format!("state record slot at title+{:#x} not patched: {e}", site.rva))?;
    }

    let views: [unsafe extern "C" fn(); 2] = [victory_shadow_view_r12, victory_shadow_view_r15];
    for (site, routine) in s.shadow_views.iter().zip(views) {
        let mut stub = vec![0xFF, 0x25, 0, 0, 0, 0];
        stub.extend((routine as usize as u64).to_le_bytes());
        unsafe { victory_loader::call_stub(base + site.rva, site.old, &stub) }
            .map_err(|e| format!("shadow map view at title+{:#x} not patched: {e}", site.rva))?;
    }

    unsafe {
        victory_loader::call_after(base + s.track_made.rva, &s.track_made.bytes, track_made, 0)
    }
    .map_err(|e| format!("state record clear at title+{:#x} not replaced: {e}", s.track_made.rva))?;

    patch(
        "context slot mask",
        s.context_slots.rva,
        s.context_slots.old,
        &with_last(&s.context_slots, &[((1u32 << threads) - 1) as u8]),
    )?;
    detour(
        "frame_run_render_phases",
        s.run_phases,
        run_phases as *const () as usize,
        &RUN_PHASES,
    )?;
    patch(
        "async compute switch",
        s.async_compute.rva,
        s.async_compute.old,
        &with_last(&s.async_compute, &[0]),
    )?;
    patch(
        "subrender worker count",
        s.count.rva,
        s.count.old,
        &with_last(&s.count, &(threads as u32).to_le_bytes()),
    )?;
    Ok(s.replay.len())
}
