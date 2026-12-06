//! Title buffer copies executed on the GPU at their place in the command list
//! (`VICTORY_COPIES_IN_PLACE`, on by default; `0` disables and falls back to
//! submission-time CPU `Step::Copy`).
//!
//! Adapted from `_ref_cgbj/crates/victory-gpu/src/host/place.rs` for VIctory
//! Neptune on Intel Arc A580:
//! - Uses `HostList::buffers` (`BufferStates`) with explicit D3D12 resource
//!   state transitions (`BUFFER_READ` / `COPY_DEST` -> `BUFFER_READ`), never
//!   writing `COPY_DEST` into `D3D12_HEAP_TYPE_UPLOAD` buffers.
//! - Uses `Step::Refresh` + `Step::Fill` (for CPU-sourced copies, which
//!   `host/card_steps.rs` can also lift to GPU if an in-flight shader wrote the
//!   source) + `Step::GpuWrite` (which updates title memory cleanly on landing
//!   via `copy_back` / `card_back` and exposes the destination in `LINE.written`
//!   for subsequent submissions).
//! - Tracks known and shader-written [`Shadow`] copies via weak references
//!   registered from `HostList::defer_refresh` / `HostList::defer_gpu_write`,
//!   requiring zero changes to `shadow.rs` or `host/card_steps.rs`.

use std::collections::BTreeMap;
use std::sync::{Arc, RwLock, Weak};

use super::*;
use crate::shadow::Shadow;

const BUFFER_COPY_DEST: u32 = D3D12_RESOURCE_STATE_COPY_DEST.0 as u32;

/// Maximum bytes copied out of memory shaders do not write (streaming copies
/// larger than this stay on the CPU `Step::Copy` path).
const MOST: usize = 8 << 20;

/// Maximum bytes for which a GPU-written source may lazily materialize a
/// destination [`Shadow`] (e.g. a readback or staging buffer not yet bound to a
/// shader) to avoid a synchronous `WHY_READ` settle.
const LAZY_DST_MOST: usize = 1 << 20;

/// Maximum reusable per-list intermediate self-copy buffer size kept across
/// `HostList::reset` (`2 MiB`).
pub(super) const PLACE_BETWEEN_MAX_KEPT: u64 = 2 << 20;

/// Since the last frame-rate line:
/// `[0]` copies placed on GPU, `[1]` bytes copied, `[2]` GPU-to-GPU copies out
/// of shader-written buffers, `[3]` buffer-to-texture copies out of
/// shader-written buffers.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

fn parse_on(raw: Option<&std::ffi::OsStr>) -> bool {
    raw.is_none_or(|v| v != "0")
}

/// Whether title buffer copies run on the GPU at their place in the list
/// (`VICTORY_COPIES_IN_PLACE=0` disables for A/B testing).
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_on(std::env::var_os("VICTORY_COPIES_IN_PLACE").as_deref()))
}

#[derive(Default)]
struct ShadowIndex {
    /// `shadow.id() -> ever_gpu_written`.
    seen: crate::turbo::FastMap<u64, bool>,
    /// `(start, shadow_id) -> (weak_shadow, len)` for all indexed shadows.
    all_spans: BTreeMap<(u64, u64), (Weak<Shadow>, u64)>,
    /// `(start, shadow_id) -> (weak_shadow, len)` strictly for GPU-written
    /// shadows (never polluted by read-only `shadow::exact` copies).
    written_spans: BTreeMap<(u64, u64), (Weak<Shadow>, u64)>,
}

impl ShadowIndex {
    fn record(&mut self, shadow: &Arc<Shadow>, written: bool) {
        let id = shadow.id();
        let (start, len) = shadow.span();
        if len == 0 {
            return;
        }
        let entry = self.seen.entry(id).or_insert(false);
        let is_written = *entry || written;
        *entry = is_written;
        self.all_spans
            .insert((start, id), (Arc::downgrade(shadow), len));
        if is_written {
            self.written_spans
                .insert((start, id), (Arc::downgrade(shadow), len));
        }
    }

    fn find(&self, address: u64, len: u64, require_written: bool) -> Option<Arc<Shadow>> {
        let end = address.checked_add(len.max(1))?;
        let map = if require_written {
            &self.written_spans
        } else {
            &self.all_spans
        };
        // Walk all predecessors without an arbitrary `.take(64)` cap so dead
        // weak refs or >64 sub-buffers/exact views never truncate before a
        // large enclosing heap shadow (e.g. GTA VI's 174 MiB buffer heap).
        for (&(start, _), (weak, slen)) in map.range(..=(address, u64::MAX)).rev() {
            if start.saturating_add(*slen) < end {
                continue;
            }
            let Some(shadow) = weak.upgrade() else {
                continue;
            };
            let (actual_start, actual_len) = shadow.span();
            if actual_start <= address
                && actual_start.saturating_add(actual_len) >= end
                && !is_in_place(&shadow)
            {
                return Some(shadow);
            }
        }
        None
    }

    fn find_all(&self, address: u64, len: u64, out: &mut Vec<Arc<Shadow>>) {
        const MAX_TARGETS: usize = 8;
        let Some(end) = address.checked_add(len.max(1)) else {
            return;
        };
        for (&(start, _), (weak, slen)) in self.all_spans.range(..=(address, u64::MAX)).rev() {
            if out.len() >= MAX_TARGETS {
                break;
            }
            if start.saturating_add(*slen) < end {
                continue;
            }
            let Some(shadow) = weak.upgrade() else {
                continue;
            };
            let (actual_start, actual_len) = shadow.span();
            if actual_start <= address
                && actual_start.saturating_add(actual_len) >= end
                && !is_in_place(&shadow)
                && !out.iter().any(|s| Arc::ptr_eq(s, &shadow))
            {
                out.push(shadow);
            }
        }
    }

    fn prune_dead(&mut self) -> usize {
        let mut removed = 0usize;
        self.all_spans.retain(|&(_, id), (weak, _)| {
            let alive = weak.strong_count() > 0;
            if !alive {
                self.seen.remove(&id);
                removed += 1;
            }
            alive
        });
        self.written_spans
            .retain(|_, (weak, _)| weak.strong_count() > 0);
        removed
    }
}

static SHADOWS: OnceLock<RwLock<ShadowIndex>> = OnceLock::new();

fn shadows() -> &'static RwLock<ShadowIndex> {
    SHADOWS.get_or_init(|| RwLock::new(ShadowIndex::default()))
}

/// Registers `shadow` in the weak lookup index used by [`HostList::place_copy`]
/// and [`HostList::place_source`]. Fast shared-read check avoids write-lock
/// contention once a shadow is already indexed with its current `written` bit.
pub(super) fn note_shadow(shadow: &Arc<Shadow>, written: bool) {
    if !on() {
        return;
    }
    let id = shadow.id();
    {
        let idx = shadows().read().unwrap_or_else(|e| e.into_inner());
        if let Some(&was_written) = idx.seen.get(&id)
            && (!written || was_written)
        {
            return;
        }
    }
    let mut idx = shadows().write().unwrap_or_else(|e| e.into_inner());
    idx.record(shadow, written);
}

/// Drops dead weak entries from the shadow index during periodic `sweep()`.
pub(super) fn prune_dead() {
    let Some(lock) = SHADOWS.get() else {
        return;
    };
    let mut idx = lock.write().unwrap_or_else(|e| e.into_inner());
    let _ = idx.prune_dead();
}

/// Local check for in-place cross-adapter buffers without touching `shadow.rs`.
fn is_in_place(shadow: &Shadow) -> bool {
    if crate::inplace::level() == 0 {
        return false;
    }
    // SAFETY: live D3D12 resource.
    unsafe {
        shadow
            .buffer
            .GetDesc()
            .Flags
            .contains(D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER)
    }
}

/// Returns an existing non-in-place canonical host copy covering
/// `[address, address + len)` if any command list has already bound or written
/// it. Resolves read-only hits through canonical `shadow::find` so temporary
/// `shadow::exact` copies inside a larger buffer heap never hijack `place_copy`.
fn peek(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let hit = {
        let idx = shadows().read().unwrap_or_else(|e| e.into_inner());
        if let Some(written) = idx.find(address, len, true) {
            return Some(written);
        }
        idx.find(address, len, false)
    }?;
    // `shadow::exact` is only ever created after a canonical `shadow::find`
    // succeeded, so resolving through `shadow::find` hits the already-existing
    // canonical heap/window shadow without allocating. If the canonical buffer
    // is in-place, refuse rather than falling back to a throwaway `exact` copy.
    match crate::shadow::find(address, len) {
        Some(canonical) if is_in_place(&canonical) => None,
        Some(canonical) if shadow_covers(&canonical, address, len) => {
            note_shadow(&canonical, false);
            Some(canonical)
        }
        _ => Some(hit),
    }
}

/// Returns all live non-in-place shadows covering `[address, address + len)`
/// (with [`peek`]'s primary canonical shadow first) so `place_copy` updates both
/// sub-buffer shadows and any enclosing 4 MiB window shadow on the GPU, avoiding
/// cross-shadow `placed_read_split` settles.
fn peek_all(address: u64, len: u64) -> Vec<Arc<Shadow>> {
    let Some(primary) = peek(address, len) else {
        return Vec::new();
    };
    let mut out = vec![primary];
    shadows()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .find_all(address, len, &mut out);
    out
}
/// Returns the host copy of `[src, src + len)` if shaders have written it.
fn shaders_own(src: usize, len: usize) -> Option<Arc<Shadow>> {
    shadows()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .find(src as u64, len as u64, true)
}

fn shadow_covers(shadow: &Shadow, address: u64, len: u64) -> bool {
    let (start, slen) = shadow.span();
    let Some(end) = address.checked_add(len) else {
        return false;
    };
    address >= start && end <= start.saturating_add(slen)
}

pub(super) fn log(frames: f64) {
    if !on() {
        return;
    }
    let t: [f64; 4] = [0, 1, 2, 3].map(|i| STATS[i].swap(0, Ordering::Relaxed) as f64 / frames);
    if t[0] > 0.0 || t[3] > 0.0 {
        tracing::info!(
            "title buffer copies at their place in the lists, per frame (VICTORY_COPIES_IN_PLACE): \
             {:.1} of {:.1} KB, {:.1} of them out of what shaders wrote; {:.2} copies into textures out of what shaders wrote",
            t[0],
            t[1] / 1024.0,
            t[2],
            t[3],
        );
    }
}

impl HostList {
    /// Allocates or reuses the list's intermediate `DEFAULT` buffer for
    /// same-resource self-copies (`from.buffer == to.buffer`). Returns
    /// `(buffer, already_in_copy_source)`.
    fn place_between_buf(&self, host: &Host, len: u64) -> Option<(ID3D12Resource, bool)> {
        let needed = len.max(256).next_multiple_of(1 << 16);
        if needed > PLACE_BETWEEN_MAX_KEPT {
            let buf = self.between_fresh(host, needed)?;
            return Some((buf, false));
        }
        let mut slot = self
            .place_between
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some((buf, cap, used)) = slot.as_mut()
            && *cap >= needed
        {
            let was_used = *used;
            *used = true;
            return Some((buf.clone(), was_used));
        }
        let prev = slot.as_ref().map_or(0, |(_, cap, _)| *cap);
        let alloc = prev
            .saturating_mul(2)
            .max(needed)
            .min(PLACE_BETWEEN_MAX_KEPT)
            .next_multiple_of(1 << 16);
        let buf = host.uav_buffer(alloc)?;
        name(&buf, || format!("place between {alloc:#x}"));
        let old = slot.replace((buf.clone(), alloc, true));
        drop(slot);
        if let Some((old_buf, _, _)) = old {
            self.keep(&old_buf);
        }
        Some((buf, false))
    }

    /// A standalone `DEFAULT` buffer kept alive for this recording alone.
    fn between_fresh(&self, host: &Host, len: u64) -> Option<ID3D12Resource> {
        let alloc = len.max(256).next_multiple_of(1 << 16);
        let buffer = host.uav_buffer(alloc)?;
        name(&buffer, || "bytes between copies".into());
        self.keep(&buffer);
        Some(buffer)
    }

    /// Copies `len` bytes of title memory from `src` to `dst` on the GPU at
    /// this place in the command list. Returns `false` to fall back to
    /// submission-time CPU `Step::Copy`.
    pub(crate) fn place_copy(&self, dst: usize, src: usize, len: usize) -> bool {
        if len == 0 || dst == src {
            return true;
        }
        if dst.checked_add(len).is_none() || src.checked_add(len).is_none() {
            return false;
        }
        let src_owned = crate::alias_pool::owned(src, len);
        let dst_owned = crate::alias_pool::owned(dst, len);
        if !on() && !src_owned && !dst_owned {
            return false;
        }
        let Some(host) = host() else {
            return false;
        };
        let src_from_placed = self.has_placed_overlap(src, len);
        let own = if src_owned {
            crate::shadow::find(src as u64, len as u64).filter(|s| s.owned())
        } else {
            shaders_own(src, len)
        };
        let mut targets = peek_all(dst as u64, len as u64);
        if targets.is_empty() {
            if dst_owned {
                let Some(found) = crate::shadow::find(dst as u64, len as u64)
                    .filter(|s| shadow_covers(s, dst as u64, len as u64))
                else {
                    return false;
                };
                note_shadow(&found, false);
                targets.push(found);
            } else if own.is_some()
                && !crate::residency::critical_commit()
                && ((src_from_placed && len <= MOST)
                    || (len <= LAZY_DST_MOST
                        && (len < (64 << 10) || !crate::residency::vram_critical())))
            {
                let Some(found) = crate::shadow::find(dst as u64, len as u64)
                    .filter(|s| !is_in_place(s) && shadow_covers(s, dst as u64, len as u64))
                else {
                    return false;
                };
                note_shadow(&found, false);
                targets.push(found);
            } else {
                return false;
            }
        }
        targets.retain(|to| shadow_covers(to, dst as u64, len as u64));
        if targets.is_empty() {
            return false;
        }
        let scratch = match &own {
            Some(_) => None,
            None if len <= MOST || dst_owned => match self.scratch_at(len as u64) {
                Some(scratch) => Some(scratch),
                None => return false,
            },
            None => return false,
        };
        if src_owned || dst_owned {
            crate::alias_pool::note_on_card_copy();
        }
        if let Some(from) = &own
            && !shadow_covers(from, src as u64, len as u64)
        {
            return false;
        }
        // Upload any prior title CPU writes around/under each destination (and `from`)
        // before the GPU copy runs.
        for to in &targets {
            to.refresh(self, dst as u64, len as u64);
        }
        match (&own, &scratch) {
            (Some(from), _) => {
                from.refresh(self, src as u64, len as u64);
                let offset = from.offset(src as u64);
                let self_alias = targets
                    .iter()
                    .any(|to| to.buffer.as_raw() == from.buffer.as_raw());
                if self_alias {
                    let Some((between, was_used)) = self.place_between_buf(host, len as u64) else {
                        return false;
                    };
                    self.end_render_pass();
                    self.flush_pending_clears();
                    self.begin_command();
                    self.buffer_state(&from.buffer, BUFFER_READ);
                    self.flush_buffer_barriers();
                    // SAFETY: open list; live buffers; bounds verified above.
                    unsafe {
                        if was_used {
                            self.list.ResourceBarrier(&[transition(
                                &between,
                                D3D12_RESOURCE_STATE_COPY_SOURCE,
                                D3D12_RESOURCE_STATE_COPY_DEST,
                            )]);
                        }
                        self.list
                            .CopyBufferRegion(&between, 0, &from.buffer, offset, len as u64);
                        self.list.ResourceBarrier(&[transition(
                            &between,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                        )]);
                    }
                    for to in &targets {
                        let at = to.offset(dst as u64);
                        self.begin_command();
                        self.buffer_state(&to.buffer, BUFFER_COPY_DEST);
                        self.flush_buffer_barriers();
                        // SAFETY: `to.buffer` is in `COPY_DEST`, `between` is in `COPY_SOURCE`.
                        unsafe {
                            self.list
                                .CopyBufferRegion(&to.buffer, at, &between, 0, len as u64);
                        }
                        self.begin_command();
                        self.buffer_state(&to.buffer, BUFFER_READ);
                    }
                } else {
                    self.end_render_pass();
                    self.flush_pending_clears();
                    self.begin_command();
                    self.buffer_state(&from.buffer, BUFFER_READ);
                    for to in &targets {
                        let at = to.offset(dst as u64);
                        self.begin_command();
                        self.buffer_state(&to.buffer, BUFFER_COPY_DEST);
                        self.flush_buffer_barriers();
                        // SAFETY: `from.buffer` is in `GENERIC_READ` (includes `COPY_SOURCE`),
                        // `to.buffer` is in `COPY_DEST`.
                        unsafe {
                            self.list
                                .CopyBufferRegion(&to.buffer, at, &from.buffer, offset, len as u64);
                        }
                        self.begin_command();
                        self.buffer_state(&to.buffer, BUFFER_READ);
                    }
                }
                STATS[2].fetch_add(1, Ordering::Relaxed);
            }
            (None, Some((from, offset, ptr))) => {
                self.end_render_pass();
                self.flush_pending_clears();
                for to in &targets {
                    let at = to.offset(dst as u64);
                    self.begin_command();
                    self.buffer_state(&to.buffer, BUFFER_COPY_DEST);
                    self.flush_buffer_barriers();
                    // SAFETY: `from` is scratch/upload memory (`COMMON` or `GENERIC_READ`,
                    // legal as `COPY_SOURCE`; if `card_steps` fills it, `finish_fills`
                    // transitions it to `GENERIC_READ` beforehand); `to.buffer` is in
                    // `COPY_DEST`.
                    unsafe {
                        self.list
                            .CopyBufferRegion(&to.buffer, at, from, *offset, len as u64);
                    }
                    self.begin_command();
                    self.buffer_state(&to.buffer, BUFFER_READ);
                }
                self.defer_fill(*ptr, src as *const u8, len);
            }
            (None, None) => return false,
        }
        STATS[0].fetch_add(1, Ordering::Relaxed);
        STATS[1].fetch_add(len as u64, Ordering::Relaxed);
        for to in &targets {
            to.gpu_writes(self, dst as u64, len as u64, WriteOrigin::PlacedCopy);
        }
        {
            let mut deferred = self.deferred();
            let after_step = deferred.copies.len();
            deferred
                .placed_writes
                .push((dst, dst + len, targets, after_step));
            self.has_placed_writes.store(true, Ordering::Release);
        }
        true
    }

    /// For a buffer-to-texture copy of `[src, src + len)`: returns a `DEFAULT`
    /// buffer in `COPY_SOURCE` holding what shaders or earlier placed copies
    /// wrote there at this point in the list, or `None` if shaders do not own
    /// `src`.
    pub(crate) fn place_source(&self, src: usize, len: usize) -> Option<ID3D12Resource> {
        if len == 0 || src.checked_add(len).is_none() {
            return None;
        }
        let src_owned = crate::alias_pool::owned(src, len);
        if !on() && !src_owned {
            return None;
        }
        let host = host()?;
        let from = if src_owned {
            crate::shadow::find(src as u64, len as u64).filter(|s| s.owned())?
        } else {
            shaders_own(src, len)?
        };
        if !shadow_covers(&from, src as u64, len as u64) {
            return None;
        }
        if src_owned {
            crate::alias_pool::note_on_card_copy();
        }
        let between = self.between_fresh(host, len as u64)?;
        from.refresh(self, src as u64, len as u64);
        self.end_render_pass();
        self.flush_pending_clears();
        self.begin_command();
        self.buffer_state(&from.buffer, BUFFER_READ);
        self.flush_buffer_barriers();
        // SAFETY: `from.buffer` is in `GENERIC_READ` (`COPY_SOURCE`); `between`
        // starts in `COMMON`, promotes to `COPY_DEST`, then transitions to
        // `COPY_SOURCE` for `CopyTextureRegion`.
        unsafe {
            self.list.CopyBufferRegion(
                &between,
                0,
                &from.buffer,
                from.offset(src as u64),
                len as u64,
            );
            self.list.ResourceBarrier(&[transition(
                &between,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
        }
        STATS[3].fetch_add(1, Ordering::Relaxed);
        Some(between)
    }

    /// Returns whether `[src, src + len)` overlaps any earlier `place_copy`
    /// destination recorded on this same command list.
    fn has_placed_overlap(&self, src: usize, len: usize) -> bool {
        if len == 0 || !self.has_placed_writes.load(Ordering::Acquire) {
            return false;
        }
        let Some(end) = src.checked_add(len) else {
            return false;
        };
        let deferred = self.deferred();
        deferred
            .placed_writes
            .iter()
            .any(|&(p_dst, p_end, _, _)| src < p_end && end > p_dst)
    }

    /// If an earlier [`HostList::place_copy`] on this same list overlapped
    /// `[src, src + len)`, refreshes surrounding bytes on that shadow, copies
    /// `[src, src + len)` from the GPU shadow into a 256-byte-aligned `DEFAULT`
    /// buffer in `GENERIC_READ`, and returns its GPU virtual address so
    /// same-list CBV reads (`View::Constant` / 64 KiB unaligned root CBVs)
    /// observe the copied bytes instead of stale title memory.
    pub(crate) fn place_cbv(&self, src: usize, len: usize) -> Option<u64> {
        if len == 0 {
            return None;
        }
        let end = src.checked_add(len)?;
        let source = if self.has_placed_writes.load(Ordering::Acquire) {
            let deferred = self.deferred();
            deferred
                .placed_writes
                .iter()
                .rev()
                .find_map(|(p_dst, p_end, shadows, _)| {
                    (src < *p_end && end > *p_dst).then(|| {
                        shadows
                            .iter()
                            .find(|s| shadow_covers(s, src as u64, len as u64))
                            .cloned()
                    })?
                })
        } else {
            None
        }
        .or_else(|| {
            if crate::alias_pool::owned(src, len) {
                let s = crate::shadow::find(src as u64, len as u64)
                    .filter(|s| s.owned() && shadow_covers(s, src as u64, len as u64))?;
                crate::alias_pool::note_owned_cbv();
                Some(s)
            } else {
                None
            }
        })?;
        let host = host()?;
        let aligned = (len as u64).max(256).next_multiple_of(256);
        let cbv = self.between_fresh(host, aligned)?;
        // Refresh surrounding CPU bytes on `source` at submission time (before
        // this list runs on the GPU); the earlier `place_copy` then overwrites
        // the placed sub-range on the GPU right before this `CopyBufferRegion`.
        source.refresh(self, src as u64, len as u64);
        self.end_render_pass();
        self.flush_pending_clears();
        self.begin_command();
        self.buffer_state(&source.buffer, BUFFER_READ);
        self.flush_buffer_barriers();
        // SAFETY: `source.buffer` is in `GENERIC_READ`; `cbv` promotes from
        // `COMMON` to `COPY_DEST` and transitions to `GENERIC_READ` for CBV use.
        unsafe {
            self.list.CopyBufferRegion(
                &cbv,
                0,
                &source.buffer,
                source.offset(src as u64),
                len as u64,
            );
            self.list.ResourceBarrier(&[transition(
                &cbv,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            )]);
            Some(cbv.GetGPUVirtualAddress())
        }
    }
}

fn overlaps_any(written: &[(usize, usize, Vec<Arc<Shadow>>)], start: usize, end: usize) -> bool {
    start < end && written.iter().any(|&(w_start, w_end, _)| start < w_end && end > w_start)
}

/// Checks whether a multi-list submission has a later list `runs[idx]` whose
/// submission-time CPU steps (`Step::Fill`, `Step::Copy`, `Step::Texture`,
/// `Step::Plane`, `Step::Run`, or `Step::Refresh` into a different `Shadow`)
/// read title memory written by an earlier list's GPU `place_copy`. Returns
/// `Some((idx, needs_settle))` (with `idx > 0`) so the caller splits the
/// submission before `idx`; `needs_settle` is `true` when the conflict is a
/// different-shadow `Step::Refresh` (which `late_blocked`/`stale_under_flights`
/// would not catch on an async split) so the prefix settles into title memory
/// before the suffix refreshes. Fast-returns `None` when no list in `runs` has
/// `placed_writes`.
pub(super) fn placed_read_split(runs: &[&HostList]) -> Option<(usize, bool)> {
    if runs.len() <= 1
        || !runs
            .iter()
            .any(|l| l.has_placed_writes.load(Ordering::Acquire))
    {
        return None;
    }
    let mut written: Vec<(usize, usize, Vec<Arc<Shadow>>)> = Vec::new();
    for (idx, list) in runs.iter().enumerate() {
        let deferred = list.deferred();
        if !written.is_empty() {
            let mut conflicts = false;
            let mut needs_settle = false;
            for step in &deferred.copies {
                match step {
                    Step::Fill(_, src, len, _) => {
                        if overlaps_any(&written, *src, src.saturating_add(*len)) {
                            conflicts = true;
                        }
                    }
                    Step::Copy(dst, src, len) => {
                        if overlaps_any(&written, *src, src.saturating_add(*len))
                            || overlaps_any(&written, *dst, dst.saturating_add(*len))
                        {
                            conflicts = true;
                        }
                    }
                    Step::Texture(staging, _) => {
                        let (at, len) = staging.memory();
                        if overlaps_any(&written, at, at.saturating_add(len)) {
                            conflicts = true;
                        }
                    }
                    Step::Plane((at, len), _) => {
                        if overlaps_any(&written, *at, at.saturating_add(*len)) {
                            conflicts = true;
                        }
                    }
                    Step::Refresh(shadow, addr, len) => {
                        let end = addr.saturating_add(*len);
                        if *addr < end
                            && let Some((w_start, w_end, w_shadows)) = written.iter().find(
                                |(w_start, w_end, w_shadows)| {
                                    *addr < *w_end
                                        && end > *w_start
                                        && !w_shadows.iter().any(|w| Arc::ptr_eq(shadow, w))
                                },
                            )
                        {
                            static LOGGED: std::sync::atomic::AtomicU64 =
                                std::sync::atomic::AtomicU64::new(0);
                            if LOGGED.fetch_add(1, Ordering::Relaxed) < 8 {
                                let (ws, wl) = w_shadows[0].span();
                                let (rs, rl) = shadow.span();
                                tracing::info!(
                                    w_range = format_args!("{w_start:#x}..{w_end:#x}"),
                                    r_range = format_args!("{addr:#x}..{end:#x}"),
                                    w_targets = w_shadows.len(),
                                    w_shadow = format_args!("{ws:#x}+{wl:#x}(card={})", w_shadows[0].carded()),
                                    r_shadow = format_args!("{rs:#x}+{rl:#x}(card={})", shadow.carded()),
                                    "placed_read_split: different-shadow Refresh conflict"
                                );
                            }
                            conflicts = true;
                            needs_settle = true;
                        }
                    }
                    Step::Run(_) => {
                        conflicts = true;
                    }
                    Step::Host(_) | Step::Budget(_) | Step::GpuWrite(..) | Step::CardOwns(..) => {}
                }
            }
            if conflicts {
                return Some((idx, needs_settle));
            }
        }
        if !deferred.placed_writes.is_empty() {
            written.extend(
                deferred
                    .placed_writes
                    .iter()
                    .map(|(a, b, t, _)| (*a, *b, t.clone())),
            );
        }
    }
    None
}

/// Collects multi-shadow `place_copy` ranges from `runs` that remain the final
/// GPU write to their byte range at the end of the submission (no subsequent
/// non-`PlacedCopy` `Step::GpuWrite` overlaps them).
pub(super) fn placed_mirrors(runs: &[&HostList]) -> Vec<(usize, usize, Vec<Arc<Shadow>>)> {
    if !runs
        .iter()
        .any(|l| l.has_placed_writes.load(Ordering::Acquire))
    {
        return Vec::new();
    }
    let mut out: Vec<(usize, usize, Vec<Arc<Shadow>>)> = Vec::new();
    for list in runs {
        let deferred = list.deferred();
        // Invalidate mirrors from earlier lists overwritten by non-placed shader writes.
        if !out.is_empty() {
            for step in &deferred.copies {
                if let Step::GpuWrite(_, addr, len, origin) = step
                    && !matches!(origin, WriteOrigin::PlacedCopy)
                {
                    let end = addr.saturating_add(*len);
                    out.retain(|(m_from, m_to, _)| !(*addr < *m_to && end > *m_from));
                }
            }
        }
        for (dst, end, targets, after_step) in &deferred.placed_writes {
            if targets.len() <= 1 {
                continue;
            }
            let overwritten_later = deferred.copies[*after_step..].iter().any(|step| {
                matches!(
                    step,
                    Step::GpuWrite(_, addr, len, origin)
                        if !matches!(origin, WriteOrigin::PlacedCopy)
                            && *addr < *end
                            && addr.saturating_add(*len) > *dst
                )
            });
            if !overwritten_later {
                out.push((*dst, *end, targets.clone()));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;

    #[test]
    fn copies_in_place_env_defaults_on_and_respects_zero() {
        assert!(parse_on(None));
        assert!(parse_on(Some(OsStr::new("1"))));
        assert!(parse_on(Some(OsStr::new("true"))));
        assert!(!parse_on(Some(OsStr::new("0"))));
    }

    #[test]
    fn shadow_index_lookup_respects_bounds_innermost_and_written_flag() {
        let Some(host) = host() else {
            return;
        };
        let _ = host;
        // Allocate real committed buffers to back real Shadow entries via
        // `shadow::register` + `shadow::find`.
        let mut backing = vec![0u8; 256 << 10];
        let base = backing.as_mut_ptr() as u64;
        let outer_tag = 0xDEAD_0001usize;
        let inner_tag = 0xDEAD_0002usize;
        crate::shadow::register(outer_tag, base, 256 << 10);
        crate::shadow::register(inner_tag, base + (64 << 10), 64 << 10);

        let outer = crate::shadow::find(base, 4096).expect("outer shadow");
        let inner = crate::shadow::find(base + (64 << 10), 4096).expect("inner shadow");

        let mut idx = ShadowIndex::default();
        idx.record(&outer, false);
        idx.record(&inner, false);

        // `find` with `require_written = false` picks innermost covering shadow.
        let hit_inner = idx
            .find(base + (64 << 10) + 128, 256, false)
            .expect("inner hit");
        assert_eq!(hit_inner.id(), inner.id());
        let hit_outer = idx.find(base + 128, 256, false).expect("outer hit");
        assert_eq!(hit_outer.id(), outer.id());

        // `require_written = true` returns None until marked written.
        assert!(idx.find(base + (64 << 10) + 128, 256, true).is_none());
        idx.record(&inner, true);
        let owned = idx
            .find(base + (64 << 10) + 128, 256, true)
            .expect("written inner hit");
        assert_eq!(owned.id(), inner.id());
        // Outer is still not marked written.
        assert!(idx.find(base + 128, 256, true).is_none());

        // Out-of-bounds span returns None.
        assert!(idx.find(base + (256 << 10) - 64, 128, false).is_none());

        crate::shadow::unregister(inner_tag, base + (64 << 10));
        crate::shadow::unregister(outer_tag, base);
        drop((outer, inner, hit_inner, hit_outer, owned));
        let _ = idx.prune_dead();
    }

    #[test]
    fn place_copy_records_gpu_copy_and_declares_gpu_write_without_step_copy() {
        let Some(host) = host() else {
            return;
        };
        let list = host.new_list().expect("host list");
        let mut dst_mem = vec![0x11u8; 64 << 10];
        let mut src_mem = vec![0x22u8; 64 << 10];
        let dst_addr = dst_mem.as_mut_ptr() as u64;
        let src_addr = src_mem.as_mut_ptr() as u64;
        let dst_tag = 0xDEAD_0010usize;
        let src_tag = 0xDEAD_0011usize;
        crate::shadow::register(dst_tag, dst_addr, 64 << 10);
        crate::shadow::register(src_tag, src_addr, 64 << 10);

        let dst_shadow = crate::shadow::find(dst_addr, 4096).expect("dst shadow");
        let src_shadow = crate::shadow::find(src_addr, 4096).expect("src shadow");
        // Seed destination shadow in index (as a prior bind/refresh would).
        note_shadow(&dst_shadow, false);

        // 1. CPU-sourced copy into known destination shadow -> placed on GPU via scratch + Step::Fill.
        assert!(list.place_copy(dst_addr as usize, src_addr as usize, 1024));
        {
            let deferred = list.deferred();
            assert!(
                !deferred.copies.iter().any(|s| matches!(s, Step::Copy(..))),
                "place_copy must not emit CPU Step::Copy"
            );
            assert!(
                deferred.copies.iter().any(|s| matches!(s, Step::Fill(..))),
                "CPU-sourced place_copy must emit Step::Fill into scratch"
            );
            assert!(
                deferred
                    .copies
                    .iter()
                    .any(|s| matches!(s, Step::GpuWrite(..) | Step::CardOwns(..))),
                "place_copy must declare GPU write on destination shadow"
            );
            assert_eq!(deferred.placed_writes.len(), 1);
        }
        // Same-list CBV read of the just-placed range AND larger overlapping
        // 64 KiB root CBV both resolve via GPU `place_cbv`.
        assert!(list.place_cbv(dst_addr as usize, 256).is_some());
        assert!(
            list.place_cbv(dst_addr as usize, 64 << 10).is_some(),
            "64 KiB root CBV overlapping a 1 KiB place_copy must resolve via GPU place_cbv"
        );
        assert!(
            list.place_cbv(dst_addr as usize + 512, 2048).is_some(),
            "partial-overlap CBV spanning past placed_end must resolve via GPU place_cbv"
        );

        // 2. GPU-to-GPU self-copy inside the now-written destination shadow.
        assert!(list.place_copy(dst_addr as usize + 2048, dst_addr as usize, 512));
        // 3. Buffer-to-texture `place_source` from the now-written destination shadow.
        assert!(list.place_source(dst_addr as usize, 512).is_some());

        list.close();
        crate::shadow::unregister(src_tag, src_addr);
        crate::shadow::unregister(dst_tag, dst_addr);
        drop((list, dst_shadow, src_shadow));
        prune_dead();
    }

    #[test]
    fn shadow_index_survives_over_64_sub_entries_and_exact_never_hijacks_peek() {
        let Some(_host) = host() else {
            return;
        };
        let mut backing = vec![0u8; 512 << 10];
        let base = backing.as_mut_ptr() as u64;
        let heap_tag = 0xDEAD_0020usize;
        crate::shadow::register(heap_tag, base, 512 << 10);
        let heap = crate::shadow::find(base, 4096).expect("canonical heap shadow");
        note_shadow(&heap, false);

        // Pollute the index with 80 higher-start temporary `shadow::exact` copies
        // inside the canonical heap, including one covering our target address.
        let target = base + (320 << 10);
        let mut exacts = Vec::new();
        for i in 0..80u64 {
            let addr = base + (4 << 10) + i * (4 << 10);
            if let Some(ex) = crate::shadow::exact(addr, 4096) {
                note_shadow(&ex, false);
                exacts.push(ex);
            }
        }
        let overlapping_exact = crate::shadow::exact(target, 4096).expect("exact at target");
        note_shadow(&overlapping_exact, false);
        assert_ne!(overlapping_exact.id(), heap.id());

        // 1. `peek(target, 1024)` must return the canonical heap, NOT the `exact` copy,
        //    even past 80 higher-start `exact` entries.
        let peeked = peek(target, 1024).expect("peek canonical heap");
        assert_eq!(
            peeked.id(),
            heap.id(),
            "peek must resolve to canonical heap shadow and never a throwaway exact copy"
        );

        // 2. Once `heap` is GPU-written, `shaders_own(target, 1024)` finds it even
        //    with >64 `exact` entries sitting between `heap.start` and `target`.
        note_shadow(&heap, true);
        let owned = shaders_own(target as usize, 1024).expect("written heap hit");
        assert_eq!(owned.id(), heap.id());

        crate::shadow::unregister(heap_tag, base);
        drop((heap, overlapping_exact, exacts, peeked, owned));
        prune_dead();
    }

    #[test]
    fn placed_read_split_detects_cross_list_cpu_reads_and_ignores_same_shadow_refresh() {
        let Some(host) = host() else {
            return;
        };
        let list_a = host.new_list().expect("list_a");
        let list_b = host.new_list().expect("list_b");
        let mut dst_mem = vec![0u8; 64 << 10];
        let mut src_mem = vec![0u8; 64 << 10];
        let mut other_mem = vec![0u8; 64 << 10];
        let dst_addr = dst_mem.as_mut_ptr() as u64;
        let src_addr = src_mem.as_mut_ptr() as u64;
        let other_addr = other_mem.as_mut_ptr() as u64;
        let dst_tag = 0xDEAD_0030usize;
        let other_tag = 0xDEAD_0031usize;
        crate::shadow::register(dst_tag, dst_addr, 64 << 10);
        crate::shadow::register(other_tag, other_addr, 64 << 10);

        let dst_shadow = crate::shadow::find(dst_addr, 4096).expect("dst shadow");
        let other_shadow = crate::shadow::find(other_addr, 4096).expect("other shadow");
        note_shadow(&dst_shadow, false);

        assert!(list_a.place_copy(dst_addr as usize, src_addr as usize, 1024));

        // Same-shadow `Refresh` on List B does NOT need a split (GPU copy in List A
        // overwrites `dst_shadow` before List B runs).
        list_b.defer_refresh(&dst_shadow, dst_addr as usize, 1024);
        assert_eq!(placed_read_split(&[&list_a, &list_b]), None);

        // Non-overlapping `Step::Fill` on List B does NOT split.
        list_b.defer_fill(other_addr as *mut u8, (dst_addr + 4096) as *const u8, 256);
        assert_eq!(placed_read_split(&[&list_a, &list_b]), None);

        // Overlapping `Step::Fill` on List B MUST split before index 1 (async ok; `card_steps`/`late_blocked` handles it).
        list_b.defer_fill(other_addr as *mut u8, (dst_addr + 512) as *const u8, 256);
        assert_eq!(placed_read_split(&[&list_a, &list_b]), Some((1, false)));

        // Overlapping `Step::Plane((at, len))` on List B MUST also split before index 1.
        list_b.deferred().copies.clear();
        list_b
            .deferred()
            .copies
            .push(Step::Plane((dst_addr as usize + 256, 512), Box::new(|| {})));
        assert_eq!(placed_read_split(&[&list_a, &list_b]), Some((1, false)));

        // Different-shadow `Step::Refresh` overlapping `placed_writes` MUST split with `needs_settle = true`.
        list_b.deferred().copies.clear();
        list_b.defer_refresh(&other_shadow, dst_addr as usize + 128, 256);
        assert_eq!(placed_read_split(&[&list_a, &list_b]), Some((1, true)));

        list_a.close();
        list_b.close();
        crate::shadow::unregister(other_tag, other_addr);
        crate::shadow::unregister(dst_tag, dst_addr);
        drop((list_a, list_b, dst_shadow, other_shadow));
        prune_dead();
    }

    #[test]
    fn place_copy_updates_both_inner_and_enclosing_shadows_without_split() {
        let Some(host) = host() else {
            return;
        };
        let list_a = host.new_list().expect("list_a");
        let list_b = host.new_list().expect("list_b");
        let mut backing = vec![0u8; 256 << 10];
        let src_mem = vec![0x5Au8; 4096];
        let base = backing.as_mut_ptr() as u64;
        let inner_addr = base + (64 << 10);
        let outer_tag = 0xDEAD_0040usize;
        let inner_tag = 0xDEAD_0041usize;
        crate::shadow::register(outer_tag, base, 256 << 10);
        crate::shadow::register(inner_tag, inner_addr, 32 << 10);

        let outer = crate::shadow::find(base, 4096).expect("outer shadow");
        let inner = crate::shadow::find(inner_addr, 4096).expect("inner shadow");
        assert_ne!(outer.id(), inner.id());
        note_shadow(&outer, false);
        note_shadow(&inner, false);

        assert!(list_a.place_copy(inner_addr as usize, src_mem.as_ptr() as usize, 1024));
        // Both `inner` and `outer` received the GPU copy, so a subsequent `Refresh`
        // on `outer` overlapping `inner_addr` must NOT trigger `placed_read_split`.
        list_b.defer_refresh(&outer, base as usize, 128 << 10);
        assert_eq!(placed_read_split(&[&list_a, &list_b]), None);

        list_a.close();
        list_b.close();
        crate::shadow::unregister(inner_tag, inner_addr);
        crate::shadow::unregister(outer_tag, base);
        drop((list_a, list_b, outer, inner));
        prune_dead();
    }
}
