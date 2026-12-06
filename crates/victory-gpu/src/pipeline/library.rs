//! Compiled host pipelines kept on disk, and the title pipelines worth
//! starting early (decision 0007, "Pipeline cache").
//!
//! 1. Every host pipeline goes into the host's pipeline library, named by
//!    a hash of all that its host description holds (the translated
//!    shaders' code, which changes when a translation does, our root
//!    signature, the graphics state). The library is saved under the cache
//!    folder; the host refuses a library of another adapter or driver, and
//!    an entry whose description differs, so neither is ever used.
//! 2. The title pipelines a run drew or dispatched with are listed by a key
//!    known when the title creates them (their shader containers and
//!    graphics state); the next run hands those to the workers at
//!    creation, during loading.
//!
//! Library calls overlap: the host documents the library as safe to use
//! from several threads ("The pipeline library is thread-safe to use, and
//! will internally synchronize as necessary", `CreatePipelineLibrary`,
//! Thread Safety), with one exception kept here: two loads of the same
//! pipeline are made one after the other ([`same_name`]). Under one lock of
//! ours for every call, the eight workers made pipelines one at a time:
//! 87 to 96 of 110 looks at each worker found it waiting for that lock
//! (run 49), and an earlier run's 2,300 pipelines, all in the library, were
//! still being loaded 46 s into the opening cutscene.
//! `VICTORY_LIBRARY_LOCK=1`: one call at a time, as before.
//!
//! The library's file is mapped, not read into memory ([`Blob`]): the host
//! keeps pointing into the bytes it was made from for as long as it lives,
//! and read into a buffer they were 1,352 MB of the process's own memory
//! for the whole run (run 60), all of it in physical memory. Mapped, the
//! pages are the file's: only those the host reads are in memory, and the
//! system can drop them without writing them anywhere. A save writes the
//! new library through a mapping of the new file in the same way (a buffer
//! of the library's size was made, filled and written out at each save).
//! `VICTORY_LIBRARY_MAP=0`: read and written through buffers, as before.
//!
//! The mapped file's handle stays open for as long as the mapping lives
//! ([`holds`]). A save renames the new library over the file this run has
//! mapped, and with the handle closed Windows then gives up the old file's
//! contents: every page of the mapping that is not in memory at that
//! moment, or leaves memory later (the trim below, or Windows taking pages
//! back), reads as zeros from then on. The host's library reads such pages
//! as stored pipelines; the driver, handed a pipeline of zeros, removes the
//! device with DXGI_ERROR_DRIVER_INTERNAL_ERROR (runs 72, 73 and 82, each
//! within 5 ms of the first library call after a save and a trim; and the
//! library run 77 saved from such pages was refused by run 78). Measured
//! with a 64 MB file written past the system's cache, mapped and replaced:
//! 16,352 of 16,384 pages read zeros with the handle closed, none with it
//! open (the test below). `VICTORY_LIBRARY_HANDLE=0`: closed, as before.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, RwLock, TryLockError};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{HSTRING, Interface, PCWSTR};

static DIR: OnceLock<PathBuf> = OnceLock::new();

/// Keeps the pipeline library, Intel per-PSO blob cache, and the early list in `dir` from now on.
pub fn use_pipeline_cache(dir: PathBuf) {
    super::blob_cache::set_dir(dir.clone());
    let _ = DIR.set(dir);
}

/// The pipeline cache folder registered by [`use_pipeline_cache`].
pub(crate) fn folder() -> Option<&'static PathBuf> {
    DIR.get()
}

/// Host pipelines created, loaded from the library, and title pipelines
/// started at creation, since the start.
pub(crate) static MADE: AtomicU64 = AtomicU64::new(0);
pub(crate) static LOADED: AtomicU64 = AtomicU64::new(0);
pub(crate) static EARLY: AtomicU64 = AtomicU64::new(0);
/// For the memory lines: the bytes of the library's file, kept in memory
/// while the library lives, and the bytes the last save wrote (a buffer of
/// that size is made, filled and written every time pipelines were added,
/// at most every 20 s).
pub(crate) static BLOB: AtomicU64 = AtomicU64::new(0);
pub(crate) static SAVED: AtomicU64 = AtomicU64::new(0);

/// Whether the library's file is mapped ([`Blob`]) and saved through a
/// mapping. On by default; `VICTORY_LIBRARY_MAP=0` uses buffers, as before.
fn mapped() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIBRARY_MAP").is_none_or(|v| v != "0"))
}

/// Whether the mapped library file's handle is kept open while it is
/// mapped (see the module's notes: without it a save in the same run turns
/// the mapping's pages into zeros as they leave memory). On by default;
/// `VICTORY_LIBRARY_HANDLE=0` closes it after mapping, as before.
fn holds() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIBRARY_HANDLE").is_none_or(|v| v != "0"))
}

/// A whole file mapped into memory: read-only (the library's file) or
/// writable (the file a save fills). Unmapped when dropped.
struct Mapped {
    at: windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS,
    len: usize,
    /// The file, for a mapping made by [`Mapped::open`] ([`holds`]): open
    /// until after the view is unmapped, so that the file a rename took
    /// the name from keeps its contents for the view.
    _file: Option<std::fs::File>,
}

impl Mapped {
    /// Maps `file` (`len` bytes, not zero) for reading, or for reading and
    /// writing.
    fn map(file: &std::fs::File, len: usize, write: bool) -> Option<Mapped> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_READ, FILE_MAP_WRITE, MapViewOfFile, PAGE_READONLY, PAGE_READWRITE,
        };
        if len == 0 {
            return None;
        }
        // SAFETY: a file we hold open; the view keeps the file's pages
        // after the mapping object and the file are closed.
        let at = unsafe {
            let mapping = CreateFileMappingW(
                file.as_raw_handle(),
                std::ptr::null(),
                if write { PAGE_READWRITE } else { PAGE_READONLY },
                0,
                0,
                std::ptr::null(),
            );
            if mapping.is_null() {
                return None;
            }
            let at = MapViewOfFile(mapping, if write { FILE_MAP_WRITE } else { FILE_MAP_READ }, 0, 0, 0);
            CloseHandle(mapping);
            at
        };
        (!at.Value.is_null()).then_some(Mapped { at, len, _file: None })
    }

    /// The file at `path`, mapped for reading; `None` if it is not there,
    /// is empty or cannot be mapped.
    fn open(path: &std::path::Path) -> Option<Mapped> {
        Mapped::open_holding(path, holds())
    }

    /// As [`Mapped::open`]; `hold` says whether the file stays open with
    /// the mapping.
    fn open_holding(path: &std::path::Path, hold: bool) -> Option<Mapped> {
        // Opened as the standard library opens a file to read: others may
        // read, write, rename and delete it meanwhile, so a save still
        // renames the new library over this one.
        let file = std::fs::File::open(path).ok()?;
        let len = usize::try_from(file.metadata().ok()?.len()).ok()?;
        let mut mapped = Mapped::map(&file, len, false)?;
        if hold {
            mapped._file = Some(file);
        }
        Some(mapped)
    }

    /// A new file of `len` bytes at `path` (replacing what is there),
    /// mapped for writing.
    fn create(path: &std::path::Path, len: usize) -> Option<Mapped> {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)
            .ok()?;
        file.set_len(len as u64).ok()?;
        Mapped::map(&file, len, true)
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: the view holds `len` readable bytes until dropped.
        unsafe { std::slice::from_raw_parts(self.at.Value.cast(), self.len) }
    }

    /// Only for a view made by [`Mapped::create`].
    fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: a writable view of `len` bytes, ours alone.
        unsafe { std::slice::from_raw_parts_mut(self.at.Value.cast(), self.len) }
    }
}

impl Drop for Mapped {
    fn drop(&mut self) {
        // SAFETY: our view.
        unsafe { windows_sys::Win32::System::Memory::UnmapViewOfFile(self.at) };
    }
}

/// The bytes a library is made from: the host reads them for as long as
/// the library lives, so they are kept beside it.
enum Blob {
    /// No file (an empty library).
    None,
    /// The file read into memory (`VICTORY_LIBRARY_MAP=0`, tests, or a file
    /// that could not be mapped).
    Held(Vec<u8>),
    /// The file itself, mapped.
    Mapped(Mapped),
}

impl Blob {
    /// The library file in `dir`: a library a save left beside it
    /// ([`NEXT_FILE`]) takes its place first.
    fn of(dir: &std::path::Path) -> Blob {
        let path = dir.join(library_file());
        let next = dir.join(next_file());
        if next.exists() && std::fs::rename(&next, &path).is_err() {
            tracing::warn!("the host pipeline library saved last could not take the old one's place");
        }
        if mapped()
            && let Some(file) = Mapped::open(&path)
        {
            return Blob::Mapped(file);
        }
        match std::fs::read(&path) {
            Ok(bytes) if !bytes.is_empty() => Blob::Held(bytes),
            _ => Blob::None,
        }
    }

    fn bytes(&self) -> &[u8] {
        match self {
            Blob::None => &[],
            Blob::Held(bytes) => bytes,
            Blob::Mapped(file) => file.bytes(),
        }
    }
}

/// The mapped library file's view (address, bytes; 0: not mapped), when a
/// pipeline was last loaded from the library (`crate::host::now_ms`), and
/// whether the view's pages were let go since ([`trim`]).
static VIEW: [std::sync::atomic::AtomicUsize; 2] = [const { std::sync::atomic::AtomicUsize::new(0) }; 2];
static LOADED_AT: AtomicU64 = AtomicU64::new(0);
static TRIMMED: AtomicBool = AtomicBool::new(false);
/// The bytes of the view let go so far, for the memory line.
pub(crate) static TRIMMED_BYTES: AtomicU64 = AtomicU64::new(0);
/// When the view's pages were last let go (`crate::host::now_ms`), and how
/// often and when a save of this run last renamed a new library over the
/// mapped file: for [`removal_note`].
static TRIMMED_AT: AtomicU64 = AtomicU64::new(0);
static REPLACED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The library calls running now: thread, what (load, make, store,
/// serialise), the pipeline, and since when (`crate::host::now_us`).
static CALLS: Mutex<Vec<(u32, &'static str, String, u64)>> = Mutex::new(Vec::new());

thread_local! {
    /// The pipeline this thread is making (its shaders), for [`CALLS`].
    static LABEL: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

/// Names the pipeline this thread makes next.
pub(crate) fn label(text: String) {
    LABEL.with(|l| *l.borrow_mut() = text);
}

/// A library call of this thread, listed in [`CALLS`] until dropped.
struct Call(u32, u64);

fn call(what: &'static str, name: &str) -> Call {
    let (thread, since) = (crate::host::thread_id(), crate::host::now_us());
    let label = LABEL.with(|l| l.borrow().clone());
    CALLS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((thread, what, format!("{name} {label}"), since));
    Call(thread, since)
}

impl Drop for Call {
    fn drop(&mut self) {
        CALLS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|c| (c.0, c.3) != (self.0, self.1));
    }
}

/// For the report when the host device is removed: the library calls
/// running at that moment, whether this run replaced the mapped file and
/// let its pages go, and how many pages of the mapping read as zeros now.
/// A library holds no page of zeros (the 259 MB one of run 83 has no run of
/// 2,048 zero bytes): each such page is one whose contents were lost (see
/// the module's notes), and a pipeline stored there is what the driver was
/// handed.
pub(crate) fn removal_note() -> String {
    use std::fmt::Write;
    let now = crate::host::now_us();
    let mut text = String::from("pipeline library: ");
    {
        let calls = CALLS.lock().unwrap_or_else(|e| e.into_inner());
        if calls.is_empty() {
            text.push_str("no call running");
        }
        for (i, (thread, what, name, since)) in calls.iter().enumerate() {
            let _ = write!(
                text,
                "{}{what} of {name} running for {:.1} ms on thread {thread}",
                if i == 0 { "" } else { ", " },
                now.saturating_sub(*since) as f64 / 1000.0
            );
        }
    }
    let (at, len) = (VIEW[0].load(Ordering::Relaxed), VIEW[1].load(Ordering::Relaxed));
    if at == 0 {
        text.push_str("; its file is not mapped");
        return text;
    }
    let ago = |ms: u64| crate::host::now_ms().saturating_sub(ms) as f64 / 1000.0;
    let _ = write!(
        text,
        "; its file is mapped ({len} bytes), the handle {}",
        if holds() { "kept open" } else { "closed (VICTORY_LIBRARY_HANDLE=0)" }
    );
    match REPLACED[0].load(Ordering::Relaxed) {
        0 => text.push_str("; this run has not replaced the file"),
        n => {
            let _ = write!(
                text,
                "; this run replaced the file under the mapping {n} times, last {:.1} s ago",
                ago(REPLACED[1].load(Ordering::Relaxed))
            );
        }
    }
    if TRIMMED_BYTES.load(Ordering::Relaxed) > 0 {
        let _ = write!(text, "; its pages were last let go {:.1} s ago", ago(TRIMMED_AT.load(Ordering::Relaxed)));
    }
    // Within two seconds: pages not in memory come from the disk.
    let started = std::time::Instant::now();
    // SAFETY: the view lives as long as the library, which is never dropped.
    let bytes = unsafe { std::slice::from_raw_parts(at as *const u8, len) };
    let (mut zero, mut looked, mut first) = (0u64, 0u64, None);
    for (n, page) in bytes.chunks(4096).enumerate() {
        if n % 4096 == 0 && started.elapsed() > std::time::Duration::from_secs(2) {
            break;
        }
        looked += 1;
        if page.iter().all(|&b| b == 0) {
            zero += 1;
            if first.is_none() {
                first = Some(n);
            }
        }
    }
    let _ = write!(text, "; {zero} of the {looked} pages looked at read as zeros now");
    if let Some(first) = first {
        let _ = write!(text, " (the first is page {first}): the library's contents were lost there");
    }
    text
}

/// Lets the mapped library file's pages go from the process's memory once
/// no pipeline has been loaded for ten seconds. The host reads nearly the
/// whole file while the early pipelines load (run 65: all 1,490 MB of it
/// were in the process's memory a minute in, and 1,300 MB still at the
/// end, on a PC with 2 GB free); after that it reads the file again only
/// when a new pipeline loads. Pages let go stay in Windows' file cache
/// while nothing else wants the memory, and come back on the next read.
/// Called once a second by the sweep; does its work on a thread of its own
/// (hundreds of thousands of pages), once after each burst of loads.
/// `VICTORY_LIBRARY_TRIM=0`: the pages stay until Windows takes them.
pub(crate) fn trim() {
    static ON: OnceLock<bool> = OnceLock::new();
    let (at, len) = (VIEW[0].load(Ordering::Relaxed), VIEW[1].load(Ordering::Relaxed));
    if at == 0
        || TRIMMED.load(Ordering::Relaxed)
        || !*ON.get_or_init(|| std::env::var_os("VICTORY_LIBRARY_TRIM").is_none_or(|v| v != "0"))
    {
        return;
    }
    let quiet_ms = crate::host::ram_idle_ms(crate::host::available_physical_ram());
    if crate::host::now_ms() < LOADED_AT.load(Ordering::Relaxed) + quiet_ms
        || TRIMMED.swap(true, Ordering::Relaxed)
    {
        return;
    }
    let work = move || {
        // SAFETY: the view lives as long as the library, which is never
        // dropped. Unlocking pages that are not locked fails, as expected,
        // and takes them out of the working set: the documented way to let
        // pages of a mapped file go.
        unsafe { windows_sys::Win32::System::Memory::VirtualUnlock(at as *const _, len) };
        TRIMMED_BYTES.fetch_add(len as u64, Ordering::Relaxed);
        TRIMMED_AT.store(crate::host::now_ms(), Ordering::Relaxed);
        crate::host::trail(|| format!("pipeline library: the mapped file's pages let go from memory ({len} bytes)"));
    };
    if std::thread::Builder::new().name("victory-library-trim".into()).spawn(work).is_err() {
        TRIMMED.store(false, Ordering::Relaxed);
    }
}

struct SaveGeneration {
    changed: AtomicU64,
    saved: AtomicU64,
}

impl SaveGeneration {
    const fn new() -> Self {
        Self { changed: AtomicU64::new(0), saved: AtomicU64::new(0) }
    }

    fn changed(&self) {
        self.changed.fetch_add(1, Ordering::Relaxed);
    }

    fn dirty(&self) -> Option<u64> {
        let changed = self.changed.load(Ordering::Relaxed);
        (changed != self.saved.load(Ordering::Relaxed)).then_some(changed)
    }

    fn publish(&self, generation: u64, write: impl FnOnce() -> std::io::Result<()>) -> std::io::Result<()> {
        write()?;
        self.saved.store(generation, Ordering::Relaxed);
        Ok(())
    }
}

struct Library {
    library: ID3D12PipelineLibrary1,
    /// The blob the library was made from: it must outlive the library.
    _blob: Blob,
    generation: SaveGeneration,
    /// Stores share it and a save takes it alone: the size the library
    /// asks for must still be its size when it is written out.
    saving: RwLock<()>,
}

// SAFETY: D3D12 objects are free-threaded, and the library synchronises
// its own calls (see the module's notes); what it does not, two loads of
// one name, is serialised by `same_name`.
unsafe impl Send for Library {}
// SAFETY: as above; the other fields are an atomic and a lock.
unsafe impl Sync for Library {}

/// Held by a load of the pipeline named `name`: loads of the same name
/// wait for each other (the host's one exception to the library's thread
/// safety: such a load may change that pipeline's entry). Names share 64
/// locks, so two different names seldom wait.
fn same_name(name: &str) -> MutexGuard<'static, ()> {
    static LOADING: [Mutex<()>; 64] = [const { Mutex::new(()) }; 64];
    let at = name.bytes().fold(0usize, |h, b| h.wrapping_mul(31).wrapping_add(usize::from(b)));
    LOADING[at % LOADING.len()].lock().unwrap_or_else(|e| e.into_inner())
}

/// With `VICTORY_LIBRARY_LOCK=1`: held by every library call, as before.
fn one_call() -> Option<MutexGuard<'static, ()>> {
    static ON: OnceLock<bool> = OnceLock::new();
    static CALLING: Mutex<()> = Mutex::new(());
    ON.get_or_init(|| std::env::var_os("VICTORY_LIBRARY_LOCK").is_some_and(|v| v == "1"))
        .then(|| CALLING.lock().unwrap_or_else(|e| e.into_inner()))
}

const LIBRARY_FILE: &str = "host-pipelines.bin";
const WARP_LIBRARY_FILE: &str = "host-pipelines-warp.bin";
/// A saved library that could not replace [`LIBRARY_FILE`] while this run
/// had it mapped (a system that refuses to replace a mapped file): the next
/// start renames it over the library first ([`Blob::of`]).
const NEXT_FILE: &str = "host-pipelines.next";
const WARP_NEXT_FILE: &str = "host-pipelines-warp.next";
const EARLY_FILE: &str = "early-pipelines.txt";
/// Title pipelines listed for an early start, at most.
const EARLY_MAX: usize = 8192;

fn library_file_for(warp: bool) -> &'static str {
    if warp { WARP_LIBRARY_FILE } else { LIBRARY_FILE }
}

fn next_file_for(warp: bool) -> &'static str {
    if warp { WARP_NEXT_FILE } else { NEXT_FILE }
}

fn is_warp_host() -> bool {
    crate::host::host().is_some_and(|h| h.is_warp())
}

fn library_file() -> &'static str {
    library_file_for(is_warp_host())
}

fn next_file() -> &'static str {
    next_file_for(is_warp_host())
}

/// The library, opened on first use (`None` inside: not opened yet).
static LIBRARY: Mutex<Option<Option<Arc<Library>>>> = Mutex::new(None);

fn library() -> Option<Arc<Library>> {
    if !super::blob_cache::use_monolithic_library() {
        return None;
    }
    LIBRARY
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(|| {
            let library = open_from_disk();
            if library.is_none() {
                tracing::warn!("no host pipeline library: pipelines are not kept");
            }
            library
        })
        .clone()
}

fn open_from_disk() -> Option<Arc<Library>> {
    let device = crate::host::host()?.device.cast::<ID3D12Device1>().ok()?;
    let blob = DIR.get().map_or(Blob::None, |d| Blob::of(d));
    open(&device, blob).map(Arc::new)
}

/// Saves the library, then opens it again from the file just written: the
/// pipelines stored into it are let go (a library holds every pipeline
/// stored into it until it is released: the pre-build's thousands). Only
/// with no library call under way that stores into it (the pre-build
/// pauses its workers).
pub(crate) fn save_and_reopen() {
    save(true);
    let mut library = LIBRARY.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(Some(open)) = &*library
        && open.generation.dirty().is_none()
    {
        // The old one first: its file mapping goes with it (and `trim`'s
        // view of it until the new one is mapped).
        VIEW[0].store(0, Ordering::Relaxed);
        *library = None;
        *library = Some(open_from_disk());
    }
}

/// The library in `blob`, or an empty one if the host rejects the blob (an
/// adapter or driver change, damage).
fn open(device: &ID3D12Device1, blob: Blob) -> Option<Library> {
    let make = |bytes: &[u8]| -> windows::core::Result<ID3D12PipelineLibrary1> {
        // SAFETY: the bytes outlive the library (kept beside it).
        unsafe {
            device.CreatePipelineLibrary::<ID3D12PipelineLibrary>(bytes)?.cast()
        }
    };
    if !blob.bytes().is_empty() {
        match make(blob.bytes()) {
            Ok(library) => {
                let bytes = blob.bytes().len();
                BLOB.store(bytes as u64, Ordering::Relaxed);
                tracing::info!(bytes, mapped = matches!(blob, Blob::Mapped(_)), "host pipeline library loaded");
                if let Blob::Mapped(file) = &blob {
                    VIEW[1].store(file.len, Ordering::Relaxed);
                    VIEW[0].store(file.at.Value as usize, Ordering::Relaxed);
                    LOADED_AT.store(crate::host::now_ms(), Ordering::Relaxed);
                }
                return Some(Library {
                    library,
                    _blob: blob,
                    generation: SaveGeneration::new(),
                    saving: RwLock::new(()),
                });
            }
            Err(e) => tracing::info!(error = %e, "host pipeline library rejected; starting an empty one"),
        }
    } else {
        tracing::info!("no host pipeline library yet; starting an empty one");
    }
    // The rejected bytes are let go (a mapped file is unmapped) before the
    // empty library is made: nothing reads them any more.
    drop(blob);
    // The slice wrapper passes a non-null pointer even for zero bytes.
    // vkd3d-proton requires a null blob pointer to create an empty library.
    let mut raw = std::ptr::null_mut();
    // SAFETY: no blob is read, and a successful output is an owned interface.
    let made = unsafe {
        (device.vtable().CreatePipelineLibrary)(
            device.as_raw(),
            std::ptr::null(),
            0,
            &ID3D12PipelineLibrary::IID,
            &raw mut raw,
        )
        .ok()
        .and_then(|()| {
            if raw.is_null() {
                return Err(windows::Win32::Foundation::E_POINTER.into());
            }
            ID3D12PipelineLibrary::from_raw(raw).cast::<ID3D12PipelineLibrary1>()
        })
    };
    let library = made
        .map_err(|e| tracing::info!(error = %e, "the host refused an empty pipeline library"))
        .ok()?;
    Some(Library {
        library,
        _blob: Blob::None,
        generation: SaveGeneration::new(),
        saving: RwLock::new(()),
    })
}

/// A pipeline's name in the library: the hash of what its host
/// description holds, tagged with `heap_views()`, wave mode, barycentrics
/// (`victory_shader::emit::host_settings()`) and all translation
/// discriminators (`loop_limit`, `group_sync`, `helper_own`,
/// `STRIDE_ABI_VERSION`, `shader_opt`) so stale PSOs never collide.
pub(crate) fn name(kind: &str, root: &[u8], code: &[&[u8]], state: &str) -> String {
    name_for_discriminators(
        victory_shader::emit::host_settings(),
        victory_shader::emit::translation_discriminators(),
        kind,
        root,
        code,
        state,
    )
}

pub(crate) fn name_for_containers(
    containers: &[&[u8]],
    kind: &str,
    root: &[u8],
    code: &[&[u8]],
    state: &str,
) -> String {
    let disc = discriminators_for_containers(
        containers,
        victory_shader::emit::translation_discriminators(),
        victory_shader::emit::water_licm(),
    );
    name_for_discriminators(victory_shader::emit::host_settings(), disc, kind, root, code, state)
}

fn discriminators_for_containers(
    containers: &[&[u8]],
    base: [u32; 3],
    water_licm_on: bool,
) -> [u32; 3] {
    let mut d = base;
    for c in containers {
        d = victory_shader::emit::translation_discriminators_for_container(c, d, water_licm_on);
    }
    d
}

#[cfg(test)]
fn name_for(host_settings: [u32; 4], kind: &str, root: &[u8], code: &[&[u8]], state: &str) -> String {
    name_for_discriminators(
        host_settings,
        victory_shader::emit::pack_translation_discriminators(
            victory_shader::emit::DEFAULT_LOOP_LIMIT,
            1,
            true,
            victory_shader::emit::STRIDE_ABI_VERSION,
            63,
        ),
        kind,
        root,
        code,
        state,
    )
}

fn name_for_discriminators(
    host_settings: [u32; 4],
    discriminators: [u32; 3],
    kind: &str,
    root: &[u8],
    code: &[&[u8]],
    state: &str,
) -> String {
    let mut h = blake3::Hasher::new();
    for setting in host_settings {
        h.update(&setting.to_le_bytes());
    }
    for word in discriminators {
        h.update(&word.to_le_bytes());
    }
    for part in [kind.as_bytes(), root].into_iter().chain(code.iter().copied()).chain([state.as_bytes()]) {
        h.update(&(part.len() as u64).to_le_bytes());
        h.update(part);
    }
    h.finalize().to_hex()[..32].to_owned()
}

/// Error returned by [`pipeline_cached`] when non-blocking mode is active and
/// `IGC_LOCK` is held by another thread on a cold compile miss.
pub(crate) const E_IGC_BUSY: windows::core::HRESULT = windows::core::HRESULT(0x8000000Au32 as i32);

thread_local! {
    static NONBLOCKING_IGC: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn with_nonblocking_igc<R>(f: impl FnOnce() -> R) -> R {
    NONBLOCKING_IGC.with(|cell| {
        let prev = cell.replace(true);
        struct Reset<'a>(&'a std::cell::Cell<bool>, bool);
        impl Drop for Reset<'_> {
            fn drop(&mut self) {
                self.0.set(self.1);
            }
        }
        let _reset = Reset(cell, prev);
        f()
    })
}

enum ColdGuard {
    Blocking(#[allow(dead_code)] Option<super::make::IgcGuard>),
    NonBlocking(#[allow(dead_code)] super::make::IgcTryGuard),
}

fn acquire_cold_igc() -> Result<ColdGuard, windows::core::Error> {
    if NONBLOCKING_IGC.with(|c| c.get()) {
        match super::make::try_igc_lock() {
            super::make::IgcTryGuard::Busy => Err(windows::core::Error::from(E_IGC_BUSY)),
            guard => Ok(ColdGuard::NonBlocking(guard)),
        }
    } else {
        Ok(ColdGuard::Blocking(super::make::igc_lock()))
    }
}

/// The pipeline named `name`:
/// 1. Checks the per-PSO Intel `Get Cached Blob` disk cache first (`CachedPSO`);
///    if the driver rejects a stale blob, deletes it and falls back cleanly.
/// 2. Falls back to `ID3D12PipelineLibrary1` when monolithic library mode is active.
/// 3. Compiles freshly on miss, notes world-entry shader warm activity, and atomically
///    persists the driver-compiled blob via Intel `_INTC_D3D12_GetCachedBlob`.
pub(crate) fn pipeline_cached(
    name: &str,
    load: impl FnOnce(&ID3D12PipelineLibrary1, PCWSTR) -> windows::core::Result<ID3D12PipelineState>,
    mut create: impl FnMut(Option<&[u8]>) -> windows::core::Result<ID3D12PipelineState>,
) -> windows::core::Result<ID3D12PipelineState> {
    let began = std::time::Instant::now();
    // 1. Intel per-PSO `Get Cached Blob` disk store (fast, incremental, no 1.35 GB mapping).
    if super::blob_cache::enabled() {
        if let Some((blob_key, cached_bytes)) = super::blob_cache::load(name) {
            let created = {
                let _one = same_name(name);
                let _blob = super::make::blob_load_lock();
                let _call = call("blob-load", name);
                create(Some(&cached_bytes))
            };
            match created {
                Ok(pso) => {
                    super::blob_cache::note_hit();
                    LOADED.fetch_add(1, Ordering::Relaxed);
                    crate::host::trail(|| {
                        let label = LABEL.with(|l| l.borrow().clone());
                        format!(
                            "intel blob cache: loaded {label} ({} bytes) in {:.1} ms",
                            cached_bytes.len(),
                            began.elapsed().as_secs_f64() * 1e3
                        )
                    });
                    return Ok(pso);
                }
                Err(e) => {
                    tracing::debug!(
                        error = %e,
                        key = %blob_key,
                        "driver rejected Intel CachedPSO blob; invalidating and recompiling"
                    );
                    super::blob_cache::invalidate(&blob_key);
                }
            }
        } else {
            super::blob_cache::note_miss();
        }
    }

    // 2. Optional monolithic `ID3D12PipelineLibrary1` fallback.
    let wide = HSTRING::from(name);
    let Some(library) = library() else {
        let pso = {
            let _igc = acquire_cold_igc()?;
            let _call = call("make", name);
            let pso = create(None)?;
            super::blob_cache::store(name, &pso);
            pso
        };
        MADE.fetch_add(1, Ordering::Relaxed);
        super::make::note_pso_compiled();
        return Ok(pso);
    };
    let loaded = {
        let _all = one_call();
        let _one = same_name(name);
        let _call = call("load", name);
        load(&library.library, PCWSTR(wide.as_ptr()))
    };
    // The load read the library's file (see `trim`).
    LOADED_AT.store(crate::host::now_ms(), Ordering::Relaxed);
    TRIMMED.store(false, Ordering::Relaxed);
    let refused = match loaded {
        Ok(pso) => {
            LOADED.fetch_add(1, Ordering::Relaxed);
            crate::host::trail(|| {
                let label = LABEL.with(|l| l.borrow().clone());
                format!("pipeline library: loaded {label} in {:.1} ms", began.elapsed().as_secs_f64() * 1e3)
            });
            return Ok(pso);
        }
        Err(e) => e,
    };
    // Serialize only cold IGC compiles so cached blob loads never starve behind them.
    let pso = {
        let _igc = acquire_cold_igc()?;
        let _call = call("make", name);
        let pso = create(None)?;
        super::blob_cache::store(name, &pso);
        pso
    };
    MADE.fetch_add(1, Ordering::Relaxed);
    super::make::note_pso_compiled();
    crate::host::trail(|| {
        let label = LABEL.with(|l| l.borrow().clone());
        format!(
            "pipeline library: made {label} in {:.1} ms (the library did not load it: {refused})",
            began.elapsed().as_secs_f64() * 1e3
        )
    });
    let _all = one_call();
    if stores_later() {
        let made = Later(wide, pso.clone());
        let stored = |Later(wide, pso)| store(&library, &wide, &pso);
        store_or_defer(&library.saving, &LATER, made, stored);
        return Ok(pso);
    }
    let _stores = library.saving.read().unwrap_or_else(|e| e.into_inner());
    store(&library, &wide, &pso);
    Ok(pso)
}

/// Stores `pso` as `wide`; the caller holds [`one_call`] and a read of
/// `saving`, in that order.
fn store(library: &Library, wide: &HSTRING, pso: &ID3D12PipelineState) {
    let _call = call("store", &wide.to_string_lossy());
    // SAFETY: a live pipeline; a name already stored (a description that
    // differs, or one made twice at once) is refused, which leaves the
    // library as it was.
    if unsafe { library.library.StorePipeline(PCWSTR(wide.as_ptr()), pso) }.is_ok() {
        library.generation.changed();
    }
}

/// Whether a pipeline made while a save holds the library is handed out at
/// once and stored by the save ([`store_later`]) instead of waiting for it.
/// Off by default; `VICTORY_LIBRARY_STORE_LATER=1` turns it on.
fn stores_later() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIBRARY_STORE_LATER").is_some_and(|v| v == "1"))
}

/// A pipeline made while a save held the library, with its name: stored by
/// the next save ([`store_later`]).
struct Later(HSTRING, ID3D12PipelineState);
// SAFETY: D3D12 objects are free-threaded; it is only moved into and out
// of `LATER`.
unsafe impl Send for Later {}

static LATER: Mutex<Vec<Later>> = Mutex::new(Vec::new());

/// Stores `item` under a read of `saving`, or, while a save holds it alone,
/// puts it in `later` without waiting.
fn store_or_defer<T>(saving: &RwLock<()>, later: &Mutex<Vec<T>>, item: T, store: impl FnOnce(T)) {
    let _stores = match saving.try_read() {
        Ok(stores) => stores,
        Err(TryLockError::Poisoned(e)) => e.into_inner(),
        Err(TryLockError::WouldBlock) => {
            later.lock().unwrap_or_else(|e| e.into_inner()).push(item);
            return;
        }
    };
    store(item);
}

/// Takes everything in `later` and stores each under `locks` (nothing taken
/// when there is nothing to store).
fn drain<T, G>(later: &Mutex<Vec<T>>, locks: impl FnOnce() -> G, mut store: impl FnMut(T)) {
    let items = std::mem::take(&mut *later.lock().unwrap_or_else(|e| e.into_inner()));
    if items.is_empty() {
        return;
    }
    let _locks = locks();
    for item in items {
        store(item);
    }
}

/// Stores the pipelines a save kept waiting ([`stores_later`]), under
/// [`one_call`] then a read of `saving`.
fn store_later(library: &Library) {
    let locks = || {
        let all = one_call();
        let stores = library.saving.read();
        (all, stores.unwrap_or_else(|e| e.into_inner()))
    };
    let stored = |Later(wide, pso)| store(library, &wide, &pso);
    drain(&LATER, locks, stored);
}

/// Writes the library (when monolithic mode is active) and the early list if pipelines
/// were added since the last save and `SAVE_EVERY` has passed (or `now`).
pub(crate) fn save(now: bool) {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    const SAVE_EVERY: std::time::Duration = std::time::Duration::from_secs(20);
    let Some(dir) = DIR.get() else { return };
    // Saves share temporary paths. Stores and note_used have separate locks.
    let mut last = if now {
        LAST.lock().unwrap_or_else(|e| e.into_inner())
    } else {
        match LAST.try_lock() {
            Ok(last) => last,
            Err(TryLockError::Poisoned(e)) => e.into_inner(),
            Err(TryLockError::WouldBlock) => return,
        }
    };
    if !now && last.is_some_and(|t| t.elapsed() < SAVE_EVERY) {
        return;
    }
    *last = Some(std::time::Instant::now());

    let library = library();
    if let Some(library) = &library {
        store_later(library);
    }
    if library.as_ref().and_then(|l| l.generation.dirty()).is_none() && USED_GENERATION.dirty().is_none() {
        return;
    }
    if let Err(e) = std::fs::create_dir_all(dir) {
        tracing::warn!(error = %e, "host pipeline library not saved");
        return;
    }

    if let Some(library) = &library {
        save_library(dir, library);
        store_later(library);
    }

    let snapshot = {
        // Keep keys from earlier runs, even if this run never asks for them.
        let used = used();
        USED_GENERATION.dirty().map(|generation| {
            (generation, used.iter().flatten().cloned().collect::<Vec<_>>())
        })
    };
    if let Some((generation, used)) = snapshot {
        let written = USED_GENERATION.publish(generation, || {
            write_atomically(&dir.join(EARLY_FILE), used.join("\n").as_bytes())
        });
        match written {
            Ok(()) => tracing::info!(early = used.len(), "host used pipeline list saved"),
            Err(e) => tracing::warn!(error = %e, "host used pipeline list not saved"),
        }
    }
}

fn save_library(dir: &std::path::Path, library: &Library) {
    let tmp = dir.join(library_file()).with_extension("tmp");
    let (generation, bytes) = {
        let _all = one_call();
        // The library must remain the same size through serialization.
        let _alone = library.saving.write().unwrap_or_else(|e| e.into_inner());
        let Some(generation) = library.generation.dirty() else { return };
        // SAFETY: a plain query.
        let size = unsafe { library.library.GetSerializedSize() };
        let _call = call("serialise", "the whole library");
        if let Err(e) = serialise(&library.library, &tmp, size) {
            tracing::warn!(error = %e, "host pipeline library not serialised");
            let _ = std::fs::remove_file(&tmp);
            return;
        }
        (generation, size)
    };

    if let Err(e) = library.generation.publish(generation, || replace_library(dir, &tmp)) {
        tracing::warn!(error = %e, "host pipeline library not saved");
        return;
    }
    SAVED.store(bytes as u64, Ordering::Relaxed);
    // In place unless the system refused and the new one waits beside it.
    let in_place = !dir.join(next_file()).exists();
    if in_place && VIEW[0].load(Ordering::Relaxed) != 0 {
        REPLACED[1].store(crate::host::now_ms(), Ordering::Relaxed);
        REPLACED[0].fetch_add(1, Ordering::Relaxed);
    }
    crate::host::trail(|| {
        format!(
            "pipeline library: saved {bytes} bytes, {}",
            if in_place { "renamed over the library's file" } else { "left beside the library's file for the next start" }
        )
    });
    tracing::info!(
        bytes,
        made = MADE.load(Ordering::Relaxed),
        loaded = LOADED.load(Ordering::Relaxed),
        started_early = EARLY.load(Ordering::Relaxed),
        "host pipeline library saved"
    );
}

/// Writes the library's `size` serialised bytes to the file `tmp`: through
/// a mapping of that file, so that the bytes are the file's pages and not
/// 1.3 GB more of the process's own memory for the seconds a save takes;
/// through a buffer where the file cannot be mapped (and with
/// `VICTORY_LIBRARY_MAP=0`).
fn serialise(library: &ID3D12PipelineLibrary1, tmp: &std::path::Path, size: usize) -> std::io::Result<()> {
    let failed = |e: windows::core::Error| std::io::Error::other(e.to_string());
    if mapped()
        && let Some(mut file) = Mapped::create(tmp, size)
    {
        // SAFETY: a buffer of the size the library asks for.
        return unsafe { library.Serialize(file.bytes_mut()) }.map_err(failed);
    }
    let mut bytes = vec![0u8; size];
    // SAFETY: a buffer of the size the library asks for.
    unsafe { library.Serialize(&mut bytes) }.map_err(failed)?;
    std::fs::write(tmp, &bytes)
}

/// Renames the written library `tmp` over the library's file in `dir`. This
/// run may have that file mapped: Windows 11 replaces a mapped file, and
/// the mapping goes on reading the old one for as long as a handle on it
/// is open ([`holds`]; with none, only the pages in memory at that moment
/// stay: the rest read as zeros). Where a system refuses, the new library
/// is left beside it as [`NEXT_FILE`] for the next start.
fn replace_library(dir: &std::path::Path, tmp: &std::path::Path) -> std::io::Result<()> {
    std::fs::rename(tmp, dir.join(library_file())).or_else(|_| std::fs::rename(tmp, dir.join(next_file())))
}

/// Writes `bytes` to a temporary file beside `path`, then renames it over
/// `path`: a reader never sees a part.
fn write_atomically(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path)
}

/// Title pipeline keys requested by draws or dispatches (this run and the last).
static USED: Mutex<Option<HashSet<String>>> = Mutex::new(None);
static USED_GENERATION: SaveGeneration = SaveGeneration::new();

fn used() -> std::sync::MutexGuard<'static, Option<HashSet<String>>> {
    let mut used = USED.lock().unwrap_or_else(|e| e.into_inner());
    if used.is_none() {
        let listed = DIR
            .get()
            .and_then(|d| std::fs::read_to_string(d.join(EARLY_FILE)).ok())
            .unwrap_or_default();
        let set: HashSet<String> = listed.lines().filter(|l| !l.is_empty()).map(str::to_owned).collect();
        tracing::info!(pipelines = set.len(), "title pipelines to start early");
        *used = Some(set);
    }
    used
}

/// Whether the host driver died making the title pipeline with `key` in
/// a pre-build (`translate --cache --pipelines` lists it in
/// `prebuild-crashed.txt`): a run skips it as `VICTORY_SKIP_PIPELINES` does
/// (it crashed in amdxc64.dll at its first bind on RX 9070 XT).
pub(crate) fn crashed(key: &str) -> bool {
    static CRASHED: OnceLock<HashSet<String>> = OnceLock::new();
    CRASHED
        .get_or_init(|| {
            let listed = DIR
                .get()
                .and_then(|d| std::fs::read_to_string(d.join("prebuild-crashed.txt")).ok())
                .unwrap_or_default();
            let set: HashSet<String> =
                listed.lines().map(str::trim).filter(|l| !l.is_empty()).map(str::to_owned).collect();
            tracing::info!(pipelines = set.len(), "pipelines skipped: the host driver died on them in a pre-build");
            set
        })
        .contains(key)
}

const BAD_FILE: &str = "warm-bad.txt";

fn parse_bad_keys(text: &str) -> HashSet<String> {
    text.lines()
        .filter_map(|l| l.split_whitespace().next())
        .filter(|k| !k.is_empty())
        .map(str::to_owned)
        .collect()
}

/// Whether `warm-bad.txt` lists `key` (a pipeline that hung or crashed Intel IGC).
pub(crate) fn bad(key: &str) -> bool {
    static BAD: OnceLock<HashSet<String>> = OnceLock::new();
    BAD.get_or_init(|| {
        let listed = DIR
            .get()
            .and_then(|d| std::fs::read_to_string(d.join(BAD_FILE)).ok())
            .unwrap_or_default();
        let set = parse_bad_keys(&listed);
        if !set.is_empty() {
            tracing::info!(pipelines = set.len(), "pipelines skipped: listed in warm-bad.txt (IGC hang/crash)");
        }
        set
    })
    .contains(key)
}

/// Whether the title pipeline with `key` was requested in this or an earlier run.
pub(crate) fn wanted_early(key: &str) -> bool {
    used().as_ref().is_some_and(|s| s.contains(key))
}

/// A draw or dispatch requested the title pipeline with `key`.
pub(crate) fn note_used(key: &str) {
    let mut used = used();
    let set = used.get_or_insert_with(HashSet::new);
    if set.len() < EARLY_MAX && set.insert(key.to_owned()) {
        USED_GENERATION.changed();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_successfully_published_generations_become_clean() {
        let dir = tempfile::tempdir().unwrap();
        let library = SaveGeneration::new();
        let used = SaveGeneration::new();
        assert_eq!(library.dirty(), None);
        library.changed();
        used.changed();

        let tmp = dir.path().join("library.tmp");
        assert!(library.publish(1, || replace_library(dir.path(), &tmp)).is_err());
        assert_eq!(library.dirty(), Some(1));

        let list = dir.path().join(EARLY_FILE);
        used.publish(1, || write_atomically(&list, b"first")).unwrap();
        assert_eq!(used.dirty(), None);
        assert_eq!(library.dirty(), Some(1));

        std::fs::write(&tmp, b"snapshot").unwrap();
        library
            .publish(1, || {
                library.changed();
                replace_library(dir.path(), &tmp)
            })
            .unwrap();
        assert_eq!(library.dirty(), Some(2));

        used.changed();
        std::fs::create_dir(list.with_extension("tmp")).unwrap();
        assert!(used.publish(2, || write_atomically(&list, b"second")).is_err());
        assert_eq!(used.dirty(), Some(2));
        assert_eq!(std::fs::read(list).unwrap(), b"first");
    }

    #[test]
    fn names_change_with_what_goes_into_the_pipeline() {
        let a = name("graphics", b"root", &[b"vs", b"ps"], "state");
        assert_eq!(a, name("graphics", b"root", &[b"vs", b"ps"], "state"));
        assert_ne!(a, name("graphics", b"root", &[b"vs", b"ps2"], "state"));
        assert_ne!(a, name("graphics", b"root", &[b"vs", b"ps"], "state2"));
        assert_ne!(a, name("graphics", b"root2", &[b"vs", b"ps"], "state"));
        assert_ne!(a, name("mesh", b"root", &[b"vs", b"ps"], "state"));
        // Parts do not run into each other.
        assert_ne!(a, name("graphics", b"root", &[b"vsp", b"s"], "state"));
    }

    #[test]
    fn parse_bad_keys_extracts_first_token_per_line() {
        let text = "0705fe43639c8313a1443a0791bcfa67 hung for 180 s\n\n  49c8cd18eeefb5fd527971a6553c520f hung for 45 s [compute foo]\n";
        let keys = parse_bad_keys(text);
        assert_eq!(keys.len(), 2);
        assert!(keys.contains("0705fe43639c8313a1443a0791bcfa67"));
        assert!(keys.contains("49c8cd18eeefb5fd527971a6553c520f"));
    }

    #[test]
    fn a_rejected_blob_gives_an_empty_library() {
        let Some(device) = crate::host::host().and_then(|h| h.device.cast::<ID3D12Device1>().ok()) else {
            return; // no host GPU here
        };
        let library = open(&device, Blob::Held(b"not a pipeline library".repeat(16))).expect("an empty library");
        // SAFETY: a plain query on a live library.
        assert!(unsafe { library.library.GetSerializedSize() } > 0);
        assert!(matches!(library._blob, Blob::None));
    }

    /// A mapped file reads as the file's bytes, a file written through a
    /// mapping holds what was written, and the library's file can be
    /// replaced while it is mapped (or the new one waits as the next).
    #[test]
    fn the_library_file_is_mapped_and_replaced() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(LIBRARY_FILE);
        assert!(matches!(Blob::of(dir.path()), Blob::None), "no file yet");
        std::fs::write(&path, b"").unwrap();
        assert!(matches!(Blob::of(dir.path()), Blob::None), "an empty file");
        let old: Vec<u8> = (0..200_000u32).map(|i| i as u8).collect();
        std::fs::write(&path, &old).unwrap();
        let blob = Blob::of(dir.path());
        assert!(matches!(blob, Blob::Mapped(_)) || !mapped());
        assert_eq!(blob.bytes(), &old[..]);
        // A save while the old file is mapped.
        let tmp = path.with_extension("tmp");
        let new: Vec<u8> = (0..300_000u32).map(|i| (i * 7) as u8).collect();
        {
            let mut file = Mapped::create(&tmp, new.len()).expect("a new file, mapped");
            file.bytes_mut().copy_from_slice(&new);
        }
        assert_eq!(std::fs::read(&tmp).unwrap(), new);
        replace_library(dir.path(), &tmp).unwrap();
        assert!(!tmp.exists());
        // The mapping still reads the old library.
        assert_eq!(blob.bytes(), &old[..]);
        drop(blob);
        // The next start reads the new one, wherever the save left it.
        assert_eq!(Blob::of(dir.path()).bytes(), &new[..]);
        assert!(!dir.path().join(NEXT_FILE).exists());
    }

    /// The bytes at `at` of the pattern the test below writes.
    fn pattern(at: usize, out: &mut [u8]) {
        for (i, word) in out.chunks_exact_mut(4).enumerate() {
            let v = ((at / 4 + i) as u32).wrapping_mul(2_654_435_761).wrapping_add(1);
            word.copy_from_slice(&v.to_le_bytes());
        }
    }

    /// A file of `len` bytes (whole MiB) of [`pattern`], written past the
    /// system's cache: none of its pages is in memory afterwards. False
    /// where the folder's file system does not take such writes.
    fn write_uncached(path: &std::path::Path, len: usize) -> bool {
        use std::io::Write;
        use std::os::windows::fs::OpenOptionsExt;
        // FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH
        const UNCACHED: u32 = 0x2000_0000 | 0x8000_0000;
        const CHUNK: usize = 1 << 20;
        let Ok(mut file) = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .custom_flags(UNCACHED)
            .open(path)
        else {
            return false;
        };
        // Such writes want a buffer on a sector boundary.
        let mut store = vec![0u8; CHUNK + 4096];
        let start = store.as_ptr().align_offset(4096);
        for at in (0..len).step_by(CHUNK) {
            let chunk = &mut store[start..start + CHUNK];
            pattern(at, chunk);
            if file.write_all(chunk).is_err() {
                return false;
            }
        }
        true
    }

    /// The device loss of runs 72, 73 and 82: the library's file is
    /// replaced while it is mapped, and pages of the mapping that were not
    /// in memory then are read afterwards (in the runs: pages the trim let
    /// go and Windows gave to something else). With the file's handle kept
    /// open they still read as the old file. (With it closed, as before,
    /// all but the first few read as zeros on the PC this was found on.)
    #[test]
    fn a_replaced_library_file_still_reads_from_the_disk() {
        const LEN: usize = 8 << 20;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(LIBRARY_FILE);
        if !write_uncached(&path, LEN) {
            return; // no uncached writes here: nothing to show
        }
        let mapped = Mapped::open_holding(&path, true).expect("the file, mapped");
        // A save: the new library, renamed over the mapped one.
        let tmp = path.with_extension("tmp");
        {
            let mut file = Mapped::create(&tmp, LEN).expect("a new file, mapped");
            file.bytes_mut().fill(0xEE);
        }
        replace_library(dir.path(), &tmp).unwrap();
        // Every page of the old mapping, read for the first time now.
        let mut expected = vec![0u8; 4096];
        for (page, bytes) in mapped.bytes().chunks(4096).enumerate() {
            pattern(page * 4096, &mut expected);
            assert!(bytes == &expected[..], "page {page} of the replaced library no longer reads as the old file");
        }
    }

    #[test]
    fn library_name_changes_with_heap_views_and_wave_mode() {
        let a = name_for([1_000_000, 32, 32, 0], "compute", b"root", &[b"dxil"], "");
        let b = name_for([1 << 21, 32, 32, 0], "compute", b"root", &[b"dxil"], "");
        let c = name_for([1_000_000, 64, 64, 0], "compute", b"root", &[b"dxil"], "");
        let d = name_for([1_000_000, 32, 32, 1], "compute", b"root", &[b"dxil"], "");
        let e = name_for([1_000_000, 32, 32, 8 << 1], "compute", b"root", &[b"dxil"], "");
        let f = name_for(
            [1_000_000, 32, 32, (8 << 1) | (1 << 9)],
            "compute",
            b"root",
            &[b"dxil"],
            "",
        );
        assert_ne!(a, b, "pipeline library tag must distinguish heap_views()");
        assert_ne!(a, c, "pipeline library tag must distinguish wave mode");
        assert_ne!(a, d, "pipeline library tag must distinguish barycentrics support");
        assert_ne!(a, e, "pipeline library tag must distinguish WaveLaneCountMin");
        assert_ne!(e, f, "pipeline library tag must distinguish WaveSizeMode");
    }

    #[test]
    fn d32_pipeline_library_names_are_distinct_from_depth_stencil() {
        let gfx_ds = name("graphics", b"root", &[b"vs", b"ps"], "state dsv=20");
        let gfx_d32 = name("graphics d32", b"root", &[b"vs", b"ps"], "state dsv=40");
        assert_ne!(gfx_ds, gfx_d32, "D32 graphics PSO must use a distinct disk library key");
        // Even with identical state strings, the explicit `d32` tag separates them.
        assert_ne!(
            name("graphics", b"root", &[b"vs", b"ps"], "same"),
            name("graphics d32", b"root", &[b"vs", b"ps"], "same"),
        );
        assert_ne!(
            name("graphics rectangles", b"root", &[b"vs", b"ps", b"gs"], "same"),
            name("graphics rectangles d32", b"root", &[b"vs", b"ps", b"gs"], "same"),
        );
        assert_ne!(
            name("mesh triangles", b"root", &[b"ms", b"ps"], "same"),
            name("mesh triangles d32", b"root", &[b"ms", b"ps"], "same"),
        );
    }

    #[test]
    fn library_name_changes_with_translation_discriminators() {
        let pack = victory_shader::emit::pack_translation_discriminators;
        let hs = [1_000_000, 32, 32, 8 << 1];
        let base = name_for_discriminators(hs, pack(1 << 20, 1, true, 2, 63), "graphics", b"r", &[b"dx"], "s");
        assert_ne!(base, name_for_discriminators(hs, pack(1 << 20, 1, false, 2, 63), "graphics", b"r", &[b"dx"], "s"));
        assert_ne!(base, name_for_discriminators(hs, pack(1 << 20, 2, true, 2, 63), "graphics", b"r", &[b"dx"], "s"));
        assert_ne!(base, name_for_discriminators(hs, pack(1024, 1, true, 2, 63), "graphics", b"r", &[b"dx"], "s"));
        assert_ne!(base, name_for_discriminators(hs, pack(1 << 20, 1, true, 1, 63), "graphics", b"r", &[b"dx"], "s"));
    }

    #[test]
    fn water_licm_pso_and_blob_keys_stay_stable_for_normal_and_split_targets() {
        let fake_dxbc = |digest: [u8; 16]| {
            let mut out = vec![0u8; 32];
            out[0..4].copy_from_slice(b"DXBC");
            out[4..20].copy_from_slice(&digest);
            out[24..28].copy_from_slice(&32u32.to_le_bytes());
            out
        };
        let hs = [1_000_000, 32, 32, 8 << 1];
        let base_disc = victory_shader::emit::pack_translation_discriminators(1 << 20, 2, true, 2, 63);
        let normal = fake_dxbc([0x11; 16]);
        let tiled = fake_dxbc([
            0x24, 0x12, 0x6c, 0x14, 0xdc, 0x76, 0x19, 0xb0, 0x82, 0xef, 0x57, 0x12, 0x96, 0x03, 0x88, 0x90,
        ]);
        let local = fake_dxbc([
            0x70, 0x99, 0xa5, 0x7f, 0xde, 0xd1, 0x42, 0x61, 0x3b, 0x44, 0xf4, 0x10, 0x46, 0x3d, 0x6b, 0xe6,
        ]);
        let pso_pair = |c: &[u8]| {
            let n0 = name_for_discriminators(hs, discriminators_for_containers(&[c], base_disc, false), "compute", b"r", &[b"dx"], "");
            let n1 = name_for_discriminators(hs, discriminators_for_containers(&[c], base_disc, true), "compute", b"r", &[b"dx"], "");
            let b0 = super::super::blob_cache::blob_key_for(&n0, hs, base_disc);
            let b1 = super::super::blob_cache::blob_key_for(&n1, hs, base_disc);
            ((n0, n1), (b0, b1))
        };
        let ((nn0, nn1), (nb0, nb1)) = pso_pair(&normal);
        assert_eq!(nn0, nn1, "normal PSO library key must stay identical across LICM=0/1");
        assert_eq!(nb0, nb1, "normal Intel .pso key must stay identical across LICM=0/1");
        let ((tn0, tn1), (tb0, tb1)) = pso_pair(&tiled);
        assert_ne!(tn0, tn1, "TILED water PSO library key must split LICM=0/1");
        assert_ne!(tb0, tb1, "TILED water Intel .pso key must split LICM=0/1");
        let ((ln0, ln1), (lb0, lb1)) = pso_pair(&local);
        assert_ne!(ln0, ln1, "LOCAL_LIGHTS water PSO library key must split LICM=0/1");
        assert_ne!(lb0, lb1, "LOCAL_LIGHTS water Intel .pso key must split LICM=0/1");
    }

    #[test]
    fn warp_adapter_uses_separate_library_filenames() {
        assert_eq!(library_file_for(false), "host-pipelines.bin");
        assert_eq!(next_file_for(false), "host-pipelines.next");
        assert_eq!(library_file_for(true), "host-pipelines-warp.bin");
        assert_eq!(next_file_for(true), "host-pipelines-warp.next");
    }

    #[test]
    fn pipelines_made_during_a_save_are_stored_once() {
        let saving = RwLock::new(());
        let later: Mutex<Vec<&str>> = Mutex::new(Vec::new());
        let mut stored: Vec<&str> = Vec::new();
        store_or_defer(&saving, &later, "a", |n| stored.push(n));
        {
            let _alone = saving.write().unwrap();
            store_or_defer(&saving, &later, "b", |n| stored.push(n));
            store_or_defer(&saving, &later, "c", |n| stored.push(n));
        }
        assert_eq!(stored, ["a"]);
        assert_eq!(later.lock().unwrap().len(), 2);
        store_or_defer(&saving, &later, "d", |n| stored.push(n));
        drain(&later, || saving.read().unwrap(), |n| stored.push(n));
        {
            let _alone = saving.write().unwrap();
            store_or_defer(&saving, &later, "e", |n| stored.push(n));
        }
        drain(&later, || saving.read().unwrap(), |n| stored.push(n));
        let locked = std::cell::Cell::new(false);
        drain(&later, || locked.set(true), |n| stored.push(n));
        assert!(!locked.get());
        assert!(later.lock().unwrap().is_empty());
        stored.sort_unstable();
        assert_eq!(stored, ["a", "b", "c", "d", "e"]);
        let _ = std::panic::catch_unwind(|| {
            let _alone = saving.write().unwrap();
            panic!("a save that failed");
        });
        let mut after: Vec<&str> = Vec::new();
        store_or_defer(&saving, &later, "f", |n| after.push(n));
        assert_eq!(after, ["f"]);
    }
}
