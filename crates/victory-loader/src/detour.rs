//! Detours and byte-verified patches in mapped x86-64 title code.

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, VirtualProtect};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

const JUMP: [u8; 6] = [0xFF, 0x25, 0, 0, 0, 0];
const JUMP_LEN: usize = JUMP.len() + 8;
const MAX_DISPLACED: usize = 19;
const SLOT: usize = (JUMP_LEN + MAX_DISPLACED + JUMP_LEN).next_multiple_of(16);
const PAGE: usize = 0x1000;
const REACH: usize = 0x6000_0000;

static PAGES: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

#[derive(Debug, thiserror::Error)]
pub enum DetourError {
    #[error("a detour displaces 5 to {MAX_DISPLACED} bytes and a patch as many as it replaces, not {0}")]
    Length(usize),
    #[error("a displacement at {0} is not inside the displaced bytes")]
    Displacement(usize),
    #[error("the code at {0:#x} is not the code the hook was written for")]
    OtherCode(usize),
    #[error("no free page near {0:#x}")]
    NoRoom(usize),
    #[error("{0:#x} is out of reach of a 32-bit displacement")]
    Reach(usize),
    #[error("the code at {0:#x} cannot be made writable")]
    Protect(usize),
}

/// Puts `hook` in place of the function at `target`, storing a callable
/// trampoline for the displaced original instructions into `original`.
///
/// # Safety
/// `target` is mapped code whose first `displaced.len()` bytes are whole
/// instructions with no relative branches or internal branch targets; `hook`
/// matches the target's ABI and lives for the process lifetime; no title
/// thread is executing those bytes.
pub unsafe fn detour(
    target: usize,
    displaced: &[u8],
    rip_relative: &[usize],
    hook: usize,
    original: &AtomicUsize,
) -> Result<(), DetourError> {
    // SAFETY: forwarded from `detour`'s safety contract.
    unsafe { detour_in(&PAGES, target, displaced, rip_relative, hook, original) }
}

unsafe fn detour_in(
    pages_pool: &Mutex<Vec<(usize, usize)>>,
    target: usize,
    displaced: &[u8],
    rip_relative: &[usize],
    hook: usize,
    original: &AtomicUsize,
) -> Result<(), DetourError> {
    let len = displaced.len();
    if !(5..=MAX_DISPLACED).contains(&len) {
        return Err(DetourError::Length(len));
    }
    if let Some(&at) = rip_relative.iter().find(|&&at| at + 4 > len) {
        return Err(DetourError::Displacement(at));
    }
    // SAFETY: mapped code, by contract.
    if unsafe { std::slice::from_raw_parts(target as *const u8, len) } != displaced {
        return Err(DetourError::OtherCode(target));
    }
    let mut pages = pages_pool.lock().unwrap_or_else(|e| e.into_inner());
    let serves = |&(page, used): &(usize, usize)| page.abs_diff(target) <= REACH && used + SLOT <= PAGE;
    let index = match pages.iter().position(serves) {
        Some(index) => index,
        None => {
            let page = crate::tls::near(target, 0).map_err(|_| DetourError::NoRoom(target))?;
            pages.push((page as usize, 0));
            pages.len() - 1
        }
    };
    let (page, used) = pages[index];
    let relay = page + used;
    let copy = relay + JUMP_LEN;

    let mut code = Vec::with_capacity(SLOT);
    code.extend_from_slice(&JUMP);
    code.extend_from_slice(&(hook as u64).to_le_bytes());
    code.extend_from_slice(displaced);
    for &at in rip_relative {
        let field = JUMP_LEN + at;
        let old = i32::from_le_bytes(code[field..field + 4].try_into().expect("four bytes"));
        let aimed = (target + at + 4).wrapping_add_signed(old as isize);
        let new = i32::try_from(aimed as i64 - (copy + at + 4) as i64)
            .map_err(|_| DetourError::Reach(aimed))?;
        code[field..field + 4].copy_from_slice(&new.to_le_bytes());
    }
    code.extend_from_slice(&JUMP);
    code.extend_from_slice(&((target + len) as u64).to_le_bytes());
    let jump = i32::try_from(relay as i64 - (target + 5) as i64)
        .map_err(|_| DetourError::Reach(relay))?;

    // SAFETY: our relay page + target function bytes, made writable then restored.
    unsafe {
        let mut target_old = 0u32;
        if VirtualProtect(target as *const _, len, PAGE_EXECUTE_READWRITE, &mut target_old) == 0 {
            return Err(DetourError::Protect(target));
        }
        let mut page_old = 0u32;
        if VirtualProtect(page as *const _, PAGE, PAGE_EXECUTE_READWRITE, &mut page_old) == 0 {
            VirtualProtect(target as *const _, len, target_old, &mut target_old);
            return Err(DetourError::Protect(page));
        }
        std::ptr::copy_nonoverlapping(code.as_ptr(), relay as *mut u8, code.len());
        VirtualProtect(page as *const _, PAGE, PAGE_EXECUTE_READ, &mut page_old);
        FlushInstructionCache(GetCurrentProcess(), relay as *const _, code.len());

        // Commit the relay slot and publish `original` only after both
        // `VirtualProtect` calls succeed, and before patching `target`.
        pages[index].1 = used + SLOT;
        original.store(copy, Ordering::Release);

        let entry = std::slice::from_raw_parts_mut(target as *mut u8, len);
        entry[0] = 0xE9;
        entry[1..5].copy_from_slice(&jump.to_le_bytes());
        entry[5..].fill(0xCC);
        VirtualProtect(target as *const _, len, target_old, &mut target_old);
        FlushInstructionCache(GetCurrentProcess(), target as *const _, len);
    }
    Ok(())
}

fn reach(target: usize, hook: usize) -> Result<i32, DetourError> {
    let aim = |to: usize| i32::try_from(to as i64 - (target + 5) as i64).ok();
    if let Some(jump) = aim(hook) {
        return Ok(jump);
    }
    let mut pages = PAGES.lock().unwrap_or_else(|e| e.into_inner());
    let serves = |&(page, used): &(usize, usize)| page.abs_diff(target) <= REACH && used + SLOT <= PAGE;
    let index = match pages.iter().position(serves) {
        Some(index) => index,
        None => {
            let page = crate::tls::near(target, 0).map_err(|_| DetourError::NoRoom(target))?;
            pages.push((page as usize, 0));
            pages.len() - 1
        }
    };
    let (page, used) = pages[index];
    let relay = page + used;
    let jump = aim(relay).ok_or(DetourError::Reach(relay))?;
    let mut code = Vec::with_capacity(JUMP_LEN);
    code.extend_from_slice(&JUMP);
    code.extend_from_slice(&(hook as u64).to_le_bytes());
    // SAFETY: our relay page, kept executable.
    unsafe {
        let mut old = 0u32;
        if VirtualProtect(page as *const _, PAGE, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return Err(DetourError::Protect(page));
        }
        std::ptr::copy_nonoverlapping(code.as_ptr(), relay as *mut u8, code.len());
        VirtualProtect(page as *const _, PAGE, PAGE_EXECUTE_READ, &mut old);
        FlushInstructionCache(GetCurrentProcess(), relay as *const _, code.len());
    }
    pages[index].1 = used + SLOT;
    Ok(jump)
}

/// Replaces the function at `target` (verified against `entry`) with `hook`.
///
/// # Safety
/// Same execution and ABI preconditions as [`detour`]; displaced bytes are
/// never executed again.
pub unsafe fn replace(target: usize, entry: &[u8], hook: usize) -> Result<(), DetourError> {
    let len = entry.len();
    if !(5..=MAX_DISPLACED).contains(&len) {
        return Err(DetourError::Length(len));
    }
    // SAFETY: mapped code, by contract.
    if unsafe { std::slice::from_raw_parts(target as *const u8, len) } != entry {
        return Err(DetourError::OtherCode(target));
    }
    let jump = reach(target, hook)?;
    // SAFETY: mapped target bytes, made writable then restored.
    unsafe {
        let mut old = 0u32;
        if VirtualProtect(target as *const _, len, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return Err(DetourError::Protect(target));
        }
        let bytes = std::slice::from_raw_parts_mut(target as *mut u8, len);
        bytes[0] = 0xE9;
        bytes[1..5].copy_from_slice(&jump.to_le_bytes());
        bytes[5..].fill(0xCC);
        VirtualProtect(target as *const _, len, old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), target as *const _, len);
    }
    Ok(())
}

/// Redirects a 5-byte direct `call rel32` (`E8`) at `target` to `hook`.
///
/// # Safety
/// Same execution and ABI preconditions as [`detour`].
pub unsafe fn call_site(target: usize, old: &[u8; 5], hook: usize) -> Result<(), DetourError> {
    if old[0] != 0xE8 {
        return Err(DetourError::OtherCode(target));
    }
    // SAFETY: mapped code, by contract.
    if unsafe { std::slice::from_raw_parts(target as *const u8, 5) } != old {
        return Err(DetourError::OtherCode(target));
    }
    let to = reach(target, hook)?;
    let mut new = [0xE8u8; 5];
    new[1..].copy_from_slice(&to.to_le_bytes());
    // SAFETY: as contract.
    unsafe { patch(target, old, &new) }
}

/// Allocates `len` zeroed writable bytes within `rel32` reach of `target`.
pub fn near_data(target: usize, len: usize) -> Result<usize, DetourError> {
    crate::tls::near_block(target, 0, len)
        .map(|p| p as usize)
        .map_err(|_| DetourError::NoRoom(target))
}

/// Overwrites byte-verified instructions `old` at `target` with `new`.
///
/// # Safety
/// `target` is mapped code matching `old`, replaced with valid equal-length
/// code while no thread is executing those bytes.
pub unsafe fn patch(target: usize, old: &[u8], new: &[u8]) -> Result<(), DetourError> {
    let len = old.len();
    if len == 0 || new.len() != len {
        return Err(DetourError::Length(new.len()));
    }
    // SAFETY: mapped code, made writable then restored.
    unsafe {
        if std::slice::from_raw_parts(target as *const u8, len) != old {
            return Err(DetourError::OtherCode(target));
        }
        let mut before = 0u32;
        if VirtualProtect(target as *const _, len, PAGE_EXECUTE_READWRITE, &mut before) == 0 {
            return Err(DetourError::Protect(target));
        }
        std::ptr::copy_nonoverlapping(new.as_ptr(), target as *mut u8, len);
        VirtualProtect(target as *const _, len, before, &mut before);
        FlushInstructionCache(GetCurrentProcess(), target as *const _, len);
    }
    Ok(())
}

/// Places a PIC `stub` near `target` and overwrites `old` with `call stub`.
///
/// # Safety
/// Same execution preconditions as [`patch`]; `stub` preserves caller registers.
pub unsafe fn call_stub(target: usize, old: &[u8], stub: &[u8]) -> Result<(), DetourError> {
    if !(5..=MAX_DISPLACED).contains(&old.len()) {
        return Err(DetourError::Length(old.len()));
    }
    if stub.len() > SLOT {
        return Err(DetourError::Length(stub.len()));
    }
    let at = {
        let mut pages = PAGES.lock().unwrap_or_else(|e| e.into_inner());
        let serves = |&(page, used): &(usize, usize)| page.abs_diff(target) <= REACH && used + SLOT <= PAGE;
        let index = match pages.iter().position(serves) {
            Some(index) => index,
            None => {
                let page = crate::tls::near(target, 0).map_err(|_| DetourError::NoRoom(target))?;
                pages.push((page as usize, 0));
                pages.len() - 1
            }
        };
        let (page, used) = pages[index];
        // SAFETY: our relay page, kept executable.
        unsafe {
            let mut was = 0u32;
            if VirtualProtect(page as *const _, PAGE, PAGE_EXECUTE_READWRITE, &mut was) == 0 {
                return Err(DetourError::Protect(page));
            }
            std::ptr::copy_nonoverlapping(stub.as_ptr(), (page + used) as *mut u8, stub.len());
            VirtualProtect(page as *const _, PAGE, PAGE_EXECUTE_READ, &mut was);
            FlushInstructionCache(GetCurrentProcess(), (page + used) as *const _, stub.len());
        }
        pages[index].1 = used + SLOT;
        page + used
    };
    let to = i32::try_from(at as i64 - (target + 5) as i64).map_err(|_| DetourError::Reach(at))?;
    let mut new = vec![0x90u8; old.len()];
    new[0] = 0xE8;
    new[1..5].copy_from_slice(&to.to_le_bytes());
    // SAFETY: as contract.
    unsafe { patch(target, old, &new) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patch_and_detour_roundtrip() {
        // Allocate a tiny executable stub: `mov eax, 10h; ret` (6 bytes: B8 10 00 00 00 C3).
        let page = crate::tls::near(patch_and_detour_roundtrip as *const () as usize, 0).unwrap();
        let bytes: [u8; 6] = [0xB8, 0x10, 0x00, 0x00, 0x00, 0xC3];
        let mut old = 0u32;
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), page, bytes.len());
            assert_ne!(VirtualProtect(page as *const _, PAGE, PAGE_EXECUTE_READ, &mut old), 0);
            FlushInstructionCache(GetCurrentProcess(), page as *const _, bytes.len());
            let f: extern "system" fn() -> u32 = std::mem::transmute(page);
            assert_eq!(f(), 0x10);
            // Byte-verified patch rejects mismatch and applies exact match.
            assert!(matches!(patch(page as usize, &[0xB8, 0x99], &[0xB8, 0x20]), Err(DetourError::OtherCode(_))));
            patch(page as usize, &bytes[..5], &[0xB8, 0x00, 0x01, 0x00, 0x00]).unwrap();
            assert_eq!(f(), 0x100);
            // Detour calls hook which invokes displaced original trampoline.
            static ORIG: AtomicUsize = AtomicUsize::new(0);
            extern "system" fn hooked() -> u32 {
                let orig: extern "system" fn() -> u32 = unsafe { std::mem::transmute(ORIG.load(Ordering::Acquire)) };
                orig() + 7
            }
            detour(page as usize, &[0xB8, 0x00, 0x01, 0x00, 0x00], &[], hooked as *const () as usize, &ORIG).unwrap();
            assert_eq!(f(), 0x107);
        }
    }

    #[test]
    fn detour_failed_target_protect_leaves_original_and_pages_unchanged() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_READ, FILE_MAP_WRITE, MEM_RELEASE, MapViewOfFile,
            PAGE_READWRITE, UnmapViewOfFile, VirtualFree,
        };

        extern "system" fn dummy_hook() {}

        // Create a pagefile-backed section, write a 5-byte stub via a writable
        // view, then map a read-only view so reading `displaced` succeeds while
        // `VirtualProtect(..., PAGE_EXECUTE_READWRITE)` fails deterministically.
        let stub = [0x90u8; 5];
        // SAFETY: Win32 section creation, view mapping, and cleanup.
        unsafe {
            let mapping = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                PAGE as u32,
                std::ptr::null(),
            );
            assert!(!mapping.is_null());

            let rw = MapViewOfFile(mapping, FILE_MAP_WRITE, 0, 0, PAGE);
            assert!(!rw.Value.is_null());
            std::ptr::copy_nonoverlapping(stub.as_ptr(), rw.Value.cast::<u8>(), stub.len());
            assert_ne!(UnmapViewOfFile(rw), 0);

            let ro = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, PAGE);
            assert!(!ro.Value.is_null());

            let target = ro.Value as usize;
            let original = AtomicUsize::new(0);
            // Use a test-local pool so parallel tests mutating global `PAGES`
            // can never race with our slot-usage assertions.
            let local_pages: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

            let err = detour_in(
                &local_pages,
                target,
                &stub,
                &[],
                dummy_hook as *const () as usize,
                &original,
            )
            .expect_err("VirtualProtect(PAGE_EXECUTE_READWRITE) must fail on FILE_MAP_READ view");
            assert!(
                matches!(err, DetourError::Protect(addr) if addr == target),
                "unexpected error: {err:?}"
            );
            assert_eq!(
                original.load(Ordering::Acquire),
                0,
                "original must not be mutated when VirtualProtect(target) fails"
            );
            let used_after: usize = local_pages
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .map(|&(_, used)| used)
                .sum();
            assert_eq!(
                used_after, 0,
                "relay slot must not be consumed when VirtualProtect(target) fails"
            );

            for (page, _) in local_pages.into_inner().unwrap_or_else(|e| e.into_inner()) {
                assert_ne!(VirtualFree(page as *mut _, 0, MEM_RELEASE), 0);
            }
            assert_ne!(UnmapViewOfFile(ro), 0);
            assert_ne!(CloseHandle(mapping), 0);
        }
    }

    #[test]
    fn detour_relocates_rip_relative_instruction_and_runs_original_trampoline() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };

        static ORIG: AtomicUsize = AtomicUsize::new(0);
        extern "system" fn hook(x: u32) -> u32 {
            // SAFETY: `ORIG` holds the trampoline matching `extern "system" fn(u32) -> u32`.
            let orig: extern "system" fn(u32) -> u32 =
                unsafe { std::mem::transmute(ORIG.load(Ordering::Acquire)) };
            orig(x) + 100
        }

        // Code layout in a freshly allocated executable page:
        //   0x00: 8b 05 0a 00 00 00   mov eax, dword ptr [rip + 10]  (targets 0x10)
        //   0x06: 01 c8               add eax, ecx
        //   0x08: c3                  ret
        //   0x10: 2a 00 00 00         u32 = 42
        let displaced = [0x8b, 0x05, 0x0a, 0x00, 0x00, 0x00];
        let mut page_bytes = [0u8; 20];
        page_bytes[0..6].copy_from_slice(&displaced);
        page_bytes[6..9].copy_from_slice(&[0x01, 0xc8, 0xc3]);
        page_bytes[16..20].copy_from_slice(&42u32.to_le_bytes());

        // SAFETY: allocate private executable page, verify baseline call, detour, and free.
        unsafe {
            let mem = VirtualAlloc(
                std::ptr::null(),
                PAGE,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            );
            assert!(!mem.is_null());
            std::ptr::copy_nonoverlapping(page_bytes.as_ptr(), mem.cast::<u8>(), page_bytes.len());
            let mut old = 0u32;
            assert_ne!(VirtualProtect(mem, PAGE, PAGE_EXECUTE_READ, &mut old), 0);
            FlushInstructionCache(GetCurrentProcess(), mem, page_bytes.len());

            let func: extern "system" fn(u32) -> u32 = std::mem::transmute(mem);
            assert_eq!(func(5), 47);

            ORIG.store(0, Ordering::Release);
            detour(mem as usize, &displaced, &[2], hook as *const () as usize, &ORIG)
                .expect("detour must succeed on executable page");
            assert_ne!(ORIG.load(Ordering::Acquire), 0);
            assert_eq!(func(5), 147);

            assert_ne!(VirtualFree(mem, 0, MEM_RELEASE), 0);
        }
    }
}
