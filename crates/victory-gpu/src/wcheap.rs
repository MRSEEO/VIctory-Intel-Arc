//! Write-combined heap buffer write-window tracking (`VICTORY_HOOK_WCHEAP=1`):
//! marks WC-heap buffers final (`finals::Class::WcHeap`) between `tex_unlock`
//! (or `gbuf_create_resource` with initial data) and the next `tex_lock`,
//! release, or fresh allocation so host shadow refreshes skip WriteWatch/memcpy.

use std::collections::BTreeMap;
use std::sync::Mutex;

use crate::finals::{Class, Ended};

#[derive(Clone, Copy, Debug)]
pub struct Resource {
    pub mem_flags: u16,
    pub bind: u16,
    pub memory: usize,
    pub len: usize,
}

impl Resource {
    #[inline]
    fn cpu_kind(self) -> u8 {
        (self.mem_flags & 3) as u8
    }

    #[inline]
    fn owned_here(self) -> bool {
        self.mem_flags & 4 != 0 && self.cpu_kind() <= 1
    }

    #[inline]
    fn texture(self) -> bool {
        self.mem_flags & 0x1F80 == 0x980
    }

    /// Buffers the GPU may write (UAV `0x80` or copy destination `0x104`/`0x108`,
    /// including shallow-water simulation rings) must never become CPU-final.
    #[inline]
    fn gpu_written(self) -> bool {
        self.bind & 0x80 != 0 || matches!(self.bind, 0x104 | 0x108)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Lock {
    pub ptr: usize,
    pub size: usize,
    pub mode: u8,
    pub resource: Option<Resource>,
}

struct Open {
    end: usize,
    openers: u32,
}

static OPEN: Mutex<BTreeMap<usize, Open>> = Mutex::new(BTreeMap::new());

fn open() -> std::sync::MutexGuard<'static, BTreeMap<usize, Open>> {
    OPEN.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn enable() {
    crate::wc::track_ranges();
}

pub fn locked(lock: Lock) {
    if lock.ptr == 0 || lock.size == 0 || lock.mode == 1 {
        return;
    }
    let Some(end) = lock.ptr.checked_add(lock.size) else {
        return;
    };
    if !crate::wc::meets_wc(lock.ptr, lock.size) {
        return;
    }
    crate::finals::end(lock.ptr, end, Ended::LockOpened);
    let mut map = open();
    let entry = map.entry(lock.ptr).or_insert(Open { end, openers: 0 });
    entry.end = entry.end.max(end);
    entry.openers += 1;
}

pub fn unlocking(lock: Lock) {
    if lock.ptr == 0 || lock.size == 0 {
        return;
    }
    if !crate::wc::meets_wc(lock.ptr, lock.size) {
        return;
    }
    // Drain open-lock accounting, but do NOT re-mark dynamic `tex_unlock`
    // ranges as `Class::WcHeap` final: `lock.size` spans the whole buffer/ring
    // rather than the written slice, so re-marking without dirty-page filtering
    // forces whole-ring uploads (+13 MB/f) and clobbers GPU-written slices.
    let mut map = open();
    if let Some(entry) = map.get_mut(&lock.ptr) {
        entry.openers = entry.openers.saturating_sub(1);
        if entry.openers == 0 {
            map.remove(&lock.ptr);
        }
    }
}

pub fn created(resource: Resource, initial_data: bool) {
    if resource.memory == 0 || resource.len == 0 || !resource.owned_here() || resource.texture() {
        return;
    }
    let Some(end) = resource.memory.checked_add(resource.len) else {
        return;
    };
    if !crate::wc::in_wc(resource.memory, resource.len) {
        return;
    }
    if initial_data && !resource.gpu_written() {
        crate::finals::make(Class::WcHeap, resource.memory, end, resource.memory);
    } else {
        crate::finals::end(resource.memory, end, Ended::Allocated);
    }
}

pub fn released(memory: usize, cpu_kind: u8) {
    if memory == 0 || cpu_kind > 1 {
        return;
    }
    open().remove(&memory);
    crate::finals::end_origin(Class::WcHeap, memory, Ended::BufferReleased);
}

pub fn buffer_releasing(resource: Resource) {
    if resource.memory == 0 || resource.len == 0 || resource.texture() {
        return;
    }
    let Some(end) = resource.memory.checked_add(resource.len) else {
        return;
    };
    if crate::wc::meets_wc(resource.memory, resource.len) {
        open().remove(&resource.memory);
        crate::finals::end(resource.memory, end, Ended::BufferReleased);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::finals::Held;

    #[test]
    fn wcheap_lock_unlock_and_release_lifecycle() {
        enable();
        let base = 0x7100_0000_0000usize;
        // Register synthetic write-combined range (`WRITE_COMBINED = 0x400`).
        crate::wc::title_memory_protection(base, 0x10000, 0x404);
        assert!(crate::wc::in_wc(base + 0x1000, 0x2000));
        let res = Resource {
            mem_flags: 4, // owned, cpu_kind=0, not texture
            bind: 1,
            memory: base + 0x1000,
            len: 0x2000,
        };
        let held = Held::default();
        created(res, true);
        let (_, copied) = crate::finals::refresh(&held, res.memory, res.memory + res.len, |a, b| b - a).unwrap();
        assert_eq!(copied, 0x2000);
        // Second refresh skips.
        let (_, copied2) = crate::finals::refresh(&held, res.memory, res.memory + res.len, |a, b| b - a).unwrap();
        assert_eq!(copied2, 0);
        // Write lock invalidates final range; unlock keeps it on WriteWatch.
        let lk = Lock { ptr: res.memory, size: res.len, mode: 2, resource: Some(res) };
        locked(lk);
        assert!(crate::finals::refresh(&held, res.memory, res.memory + res.len, |a, b| b - a).is_none());
        unlocking(lk);
        assert!(crate::finals::refresh(&held, res.memory, res.memory + res.len, |a, b| b - a).is_none());
        // GPU-written UAV/CopyDest buffers (e.g. shallow-water rings) never become final.
        for bind in [0x80u16, 0x104, 0x108] {
            let gpu_res = Resource { bind, memory: base + 0x4000, ..res };
            created(gpu_res, true);
            assert!(crate::finals::refresh(&held, gpu_res.memory, gpu_res.memory + gpu_res.len, |a, b| b - a).is_none());
        }
        // Release invalidates by origin.
        created(res, true);
        released(res.memory, 0);
        assert!(crate::finals::refresh(&held, res.memory, res.memory + res.len, |a, b| b - a).is_none());
    }
}
