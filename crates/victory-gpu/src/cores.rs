//! Which processors our own threads run on, where a processor has two kinds
//! of cores, plus opt-in process/thread priority (`KLBF_PRIORITY=1`, off by default).

/// The system's processor sets of group 0: each one's id and its efficiency
/// class (higher is faster).
fn cpu_sets() -> Vec<(u32, u8)> {
    use windows_sys::Win32::System::SystemInformation::{
        GetSystemCpuSetInformation, SYSTEM_CPU_SET_INFORMATION,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut bytes = 0u32;
    // SAFETY: a size query, then the call into a buffer of that size.
    unsafe {
        GetSystemCpuSetInformation(
            std::ptr::null_mut(),
            0,
            &mut bytes,
            GetCurrentProcess(),
            0,
        )
    };
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
    // SAFETY: as above; the buffer holds `bytes` bytes, aligned for the records.
    let ok = unsafe {
        GetSystemCpuSetInformation(
            buffer.as_mut_ptr().cast(),
            bytes,
            &mut bytes,
            GetCurrentProcess(),
            0,
        )
    };
    let mut sets = Vec::new();
    let mut at = 0usize;
    while ok != 0 && at + size_of::<SYSTEM_CPU_SET_INFORMATION>() <= bytes as usize {
        // SAFETY: a record inside the buffer; each says its own size.
        let info = unsafe {
            &*(buffer
                .as_ptr()
                .cast::<u8>()
                .add(at)
                .cast::<SYSTEM_CPU_SET_INFORMATION>())
        };
        if info.Size == 0 {
            break;
        }
        // SAFETY: the record's type is CpuSet (the only one there is).
        let set = unsafe { &info.Anonymous.CpuSet };
        if set.Group == 0 {
            sets.push((set.Id, set.EfficiencyClass));
        }
        at += info.Size as usize;
    }
    sets
}

/// The sets of the fastest class, if there are slower ones too.
fn fast_of(sets: &[(u32, u8)]) -> Vec<u32> {
    let best = sets.iter().map(|c| c.1).max().unwrap_or(0);
    let fast: Vec<u32> = sets
        .iter()
        .filter(|c| c.1 == best)
        .map(|c| c.0)
        .collect();
    if fast.len() == sets.len() {
        Vec::new()
    } else {
        fast
    }
}

/// `VICTORY_FAST_CORES`: 0: no thread asks; 1: the threads a frame waits for
/// one by one; 2 or higher (the default is 2): also the threads sharing their work.
fn stage() -> u32 {
    static STAGE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *STAGE.get_or_init(|| {
        std::env::var("VICTORY_FAST_CORES")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(2)
    })
}

/// Asks the system to run the calling thread, which a frame waits for, on
/// the fast cores only, where the processor has two kinds.
pub(crate) fn keep_on_fast_cores(what: &str) {
    ask(what, 1);
}

/// `KLBF_PRIORITY=1` (off by default): raises the process priority class to
/// `HIGH_PRIORITY_CLASS`, frame-critical threads above normal, and background
/// disposal threads below normal.
pub(crate) fn klbf_priority() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("KLBF_PRIORITY").is_some_and(|v| v == "1"))
}

/// Raises the current process priority class to `HIGH_PRIORITY_CLASS` once
/// when [`klbf_priority`] is enabled.
pub(crate) fn apply_process_priority() {
    if !klbf_priority() {
        return;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        use windows_sys::Win32::System::Threading::{
            GetCurrentProcess, HIGH_PRIORITY_CLASS, SetPriorityClass,
        };
        // SAFETY: sets only the current process's own priority class.
        let set = unsafe { SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS) } != 0;
        tracing::info!(set, "process priority HIGH_PRIORITY_CLASS (KLBF_PRIORITY=1)");
    });
}

/// Sets the calling thread priority to `level` (a `THREAD_PRIORITY_*`) when
/// [`klbf_priority`] is enabled.
pub(crate) fn priority_if_asked(what: &str, level: i32) {
    if !klbf_priority() {
        return;
    }
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
    // SAFETY: sets only the calling thread's own priority.
    let set = unsafe { SetThreadPriority(GetCurrentThread(), level) } != 0;
    tracing::info!(what, level, set, "thread priority (KLBF_PRIORITY=1)");
}

/// [`keep_on_fast_cores`] for one of the helper threads a submission or
/// landing shares its work with.
pub(crate) fn keep_helper_on_fast_cores(what: &str) {
    ask(what, 2);
}

fn ask(what: &str, from: u32) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadSelectedCpuSets};
    if stage() < from {
        return;
    }
    static FAST: std::sync::OnceLock<(Vec<u32>, usize)> = std::sync::OnceLock::new();
    let (fast, of) = FAST.get_or_init(|| {
        let sets = cpu_sets();
        (fast_of(&sets), sets.len())
    });
    if fast.is_empty() {
        return;
    }
    // SAFETY: our own thread and a list of the system's own set ids.
    let ok = unsafe {
        SetThreadSelectedCpuSets(GetCurrentThread(), fast.as_ptr(), fast.len() as u32)
    };
    if ok == 0 {
        tracing::warn!(
            what,
            error = %std::io::Error::last_os_error(),
            "the thread could not be kept on the fast cores"
        );
    } else {
        tracing::info!(
            what,
            fast = fast.len(),
            of,
            "the thread is kept on the fast cores (VICTORY_FAST_CORES=0: not)"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fast_cores_are_those_of_the_best_class_if_there_is_a_worse_one() {
        assert_eq!(fast_of(&[(256, 1), (257, 1), (258, 0)]), [256, 257]);
        assert!(fast_of(&[(256, 0), (257, 0)]).is_empty());
        assert!(fast_of(&[]).is_empty());
        assert!(!cpu_sets().is_empty());
        std::thread::spawn(|| keep_on_fast_cores("test"))
            .join()
            .unwrap();
    }
}
