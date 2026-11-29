//! Per-PSO disk cache backed by Intel `_INTC_D3D12_GetCachedBlob` (`STAGE_2` / `NONE`).
//!
//! Eliminates the 1.35 GB monolithic `host-pipelines.bin` working set and 20-second
//! full-file re-serialization stalls across large console shader packs on Intel Arc A580 8 GB:
//! - Sharded across 256 directories (`pipelines/intel-blobs/<driver_fp>/<xx>/<key>.pso`)
//! - Strict atomic writes: writes to `<key>.<pid>.<seq>.tmp` in the **same shard directory**,
//!   flushes, and atomically `rename`s over `<key>.pso` so a TDR or crash mid-write never
//!   leaves a truncated or empty `.pso` file on disk.
//! - Every blob header embeds a BLAKE3 integrity digest over `(driver_fp, key, stage, payload)`.
//! - Keys incorporate **all Phase 1–3 discriminators**: `heap_views()`, wave-lane bounds and
//!   `VICTORY_WAVE_SIZE_MODE`, `barycentrics`, `VICTORY_SHADER_OPT` (e.g. 63 vs 127), and
//!   `d32` PSO tags (`"graphics d32"`, `"graphics rectangles d32"`, `"mesh triangles d32"`).
//! - Live gameplay harvests Stage-2 ISA blobs asynchronously in a bounded low-priority
//!   worker thread (`<= 512` transient PSO refs, 15 s max TTL) with zero frame hitching;
//!   offline `victory prebuild` uses `STAGE_2 | WAIT_FOR_READY`.

use std::collections::VecDeque;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::ID3D12PipelineState;

const MAGIC: [u8; 8] = *b"VIPSOB01";
const HEADER_LEN: usize = 8 + 4 + 4 + 32; // 48 bytes
const MAX_BLOB_BYTES: usize = 64 << 20; // 64 MiB defensive sanity bound per single PSO

const STAGE_1: u32 = 1;
const STAGE_2: u32 = 2;

const MAX_HARVEST_QUEUE: usize = 512;
const HARVEST_TTL: Duration = Duration::from_secs(15);

static BASE_DIR: OnceLock<PathBuf> = OnceLock::new();
static PREBUILD_MODE: AtomicBool = AtomicBool::new(false);
static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Telemetry counters for 5-second summaries and `host pipelines all made`.
pub(crate) static BLOB_HITS: AtomicU64 = AtomicU64::new(0);
pub(crate) static BLOB_MISSES: AtomicU64 = AtomicU64::new(0);
pub(crate) static BLOB_SAVED_S1: AtomicU64 = AtomicU64::new(0);
pub(crate) static BLOB_SAVED_S2: AtomicU64 = AtomicU64::new(0);
pub(crate) static BLOB_REJECTED: AtomicU64 = AtomicU64::new(0);
pub(crate) static BLOB_BYTES_WRITTEN: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlobCacheMode {
    Off,
    Auto,
    Only,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stage2Policy {
    Off,
    Async,
    Wait,
}

fn cache_mode() -> BlobCacheMode {
    static MODE: OnceLock<BlobCacheMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var("VICTORY_INTEL_CACHED_BLOB")
            .unwrap_or_else(|_| "auto".to_owned())
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "0" | "off" | "false" => BlobCacheMode::Off,
            "only" | "force" => BlobCacheMode::Only,
            _ => BlobCacheMode::Auto,
        }
    })
}

fn stage2_policy() -> Stage2Policy {
    if let Ok(raw) = std::env::var("VICTORY_INTEL_BLOB_STAGE2") {
        return match raw.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" | "stage1" | "s1" => Stage2Policy::Off,
            "wait" | "sync" | "blocking" => Stage2Policy::Wait,
            _ => Stage2Policy::Async,
        };
    }
    if PREBUILD_MODE.load(Ordering::Relaxed) {
        Stage2Policy::Wait
    } else {
        Stage2Policy::Async
    }
}

/// Registers the pipeline cache base directory (`<cache>/pipelines`) and also points
/// Intel Breadcrumbs crash dumps at the same base directory.
pub(crate) fn set_dir(dir: PathBuf) {
    crate::igdext::set_crash_dump_dir(dir.clone());
    let _ = BASE_DIR.set(dir);
}

/// Marks offline prebuild mode (`victory translate --cache --pipelines`) so newly
/// compiled PSOs wait for optimized Stage-2 blobs (`STAGE_2 | WAIT_FOR_READY`).
pub(crate) fn set_prebuild_mode(on: bool) {
    PREBUILD_MODE.store(on, Ordering::Relaxed);
}

/// Returns `true` when the per-PSO Intel Get Cached Blob disk cache is active.
pub(crate) fn enabled() -> bool {
    if cache_mode() == BlobCacheMode::Off || BASE_DIR.get().is_none() {
        return false;
    }
    crate::host::host()
        .and_then(|h| h.intel_ext())
        .is_some_and(|ext| ext.supports_cached_blob())
}

/// Whether monolithic `ID3D12PipelineLibrary1` (`host-pipelines.bin`) should remain active.
/// In default `auto` mode on Intel Arc with `Get Cached Blob`, disables duplicate storage
/// into the 1.35 GB monolithic library file to save system RAM and 20s serialization stalls.
pub(crate) fn use_monolithic_library() -> bool {
    static EXPLICIT: OnceLock<Option<bool>> = OnceLock::new();
    if let Some(force) = *EXPLICIT.get_or_init(|| {
        std::env::var("VICTORY_PIPELINE_LIBRARY")
            .ok()
            .and_then(|v| match v.trim().to_ascii_lowercase().as_str() {
                "1" | "on" | "true" => Some(true),
                "0" | "off" | "false" => Some(false),
                _ => None,
            })
    }) {
        return force;
    }
    if cache_mode() == BlobCacheMode::Only {
        return false;
    }
    !enabled()
}

/// Computes the per-PSO disk cache key, explicitly folding all discriminators:
/// `pipeline_name` (which encodes kind incl. `d32`, root signature, shader DXIL, graphics state),
/// `host_settings` (`heap_views`, wave min/max/mode, barycentrics), and
/// `discriminators` (`loop_limit`, `group_sync`, `helper_own`, `STRIDE_ABI_VERSION`,
/// `EMIT_ABI_VERSION`, `shader_opt`).
pub(crate) fn blob_key_for(
    pipeline_name: &str,
    host_settings: [u32; 4],
    discriminators: [u32; 3],
) -> String {
    let mut h = blake3::Hasher::new();
    h.update(b"victory-intel-pso-blob-v2\0");
    for s in host_settings {
        h.update(&s.to_le_bytes());
    }
    for d in discriminators {
        h.update(&d.to_le_bytes());
    }
    h.update(&(pipeline_name.len() as u64).to_le_bytes());
    h.update(pipeline_name.as_bytes());
    h.finalize().to_hex()[..32].to_owned()
}

/// Current live key for `pipeline_name` using active runtime settings.
pub(crate) fn blob_key(pipeline_name: &str) -> String {
    blob_key_for(
        pipeline_name,
        victory_shader::emit::host_settings(),
        victory_shader::emit::translation_discriminators(),
    )
}

fn store_root() -> Option<(PathBuf, String)> {
    let base = BASE_DIR.get()?;
    let fp = crate::host::host()?.driver_fingerprint();
    Some((base.join("intel-blobs").join(&fp), fp))
}

fn shard_path(root: &Path, key: &str) -> PathBuf {
    let shard = key.get(..2).unwrap_or("00");
    root.join(shard).join(format!("{key}.pso"))
}

fn compute_digest(driver_fp: &str, key: &str, stage: u32, payload: &[u8]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(&MAGIC);
    h.update(&(driver_fp.len() as u32).to_le_bytes());
    h.update(driver_fp.as_bytes());
    h.update(&(key.len() as u32).to_le_bytes());
    h.update(key.as_bytes());
    h.update(&stage.to_le_bytes());
    h.update(&(payload.len() as u64).to_le_bytes());
    h.update(payload);
    *h.finalize().as_bytes()
}

fn encode_blob(driver_fp: &str, key: &str, stage: u32, payload: &[u8]) -> Vec<u8> {
    let digest = compute_digest(driver_fp, key, stage, payload);
    let mut out = Vec::with_capacity(HEADER_LEN + payload.len());
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&stage.to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&digest);
    out.extend_from_slice(payload);
    out
}

fn decode_blob(driver_fp: &str, key: &str, raw: &[u8]) -> Option<(u32, Vec<u8>)> {
    if raw.len() < HEADER_LEN || raw[..8] != MAGIC {
        return None;
    }
    let stage = u32::from_le_bytes(raw[8..12].try_into().ok()?);
    let payload_len = u32::from_le_bytes(raw[12..16].try_into().ok()?) as usize;
    if payload_len == 0 || payload_len > MAX_BLOB_BYTES || raw.len() != HEADER_LEN + payload_len {
        return None;
    }
    let stored_digest: [u8; 32] = raw[16..48].try_into().ok()?;
    let payload = &raw[HEADER_LEN..];
    if compute_digest(driver_fp, key, stage, payload) != stored_digest {
        return None;
    }
    Some((stage, payload.to_vec()))
}

/// Writes `bytes` atomically into `dest`: creates a unique `.tmp` file in the **same
/// directory**, flushes, closes, and renames over `dest`. Cleans up `.tmp` on error.
fn write_atomic_in_same_dir(dest: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let parent = dest
        .parent()
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "missing parent"))?;
    std::fs::create_dir_all(parent)?;
    let pid = std::process::id();
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let stem = dest
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("blob");
    let tmp = parent.join(format!("{stem}.{pid}.{seq}.tmp"));

    let write_res = (|| -> std::io::Result<()> {
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)?;
        f.write_all(bytes)?;
        f.flush()?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = std::fs::rename(&tmp, dest) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

fn load_from(root: &Path, driver_fp: &str, key: &str) -> Option<(u32, Vec<u8>)> {
    let path = shard_path(root, key);
    let raw = std::fs::read(&path).ok()?;
    match decode_blob(driver_fp, key, &raw) {
        Some(ok) => Some(ok),
        None => {
            // Corrupted or truncated file: remove cleanly so it is re-generated.
            let _ = std::fs::remove_file(&path);
            BLOB_REJECTED.fetch_add(1, Ordering::Relaxed);
            None
        }
    }
}

fn store_to(root: &Path, driver_fp: &str, key: &str, stage: u32, payload: &[u8]) -> bool {
    if payload.is_empty() || payload.len() > MAX_BLOB_BYTES {
        return false;
    }
    let path = shard_path(root, key);
    let encoded = encode_blob(driver_fp, key, stage, payload);
    match write_atomic_in_same_dir(&path, &encoded) {
        Ok(()) => {
            BLOB_BYTES_WRITTEN.fetch_add(encoded.len() as u64, Ordering::Relaxed);
            if stage >= STAGE_2 {
                BLOB_SAVED_S2.fetch_add(1, Ordering::Relaxed);
            } else {
                BLOB_SAVED_S1.fetch_add(1, Ordering::Relaxed);
            }
            true
        }
        Err(e) => {
            tracing::debug!(error = %e, path = %path.display(), "intel cached blob atomic write failed");
            false
        }
    }
}

/// Looks up a previously cached driver PSO blob for `pipeline_name`.
pub(crate) fn load(pipeline_name: &str) -> Option<(String, Vec<u8>)> {
    if !enabled() {
        return None;
    }
    let (root, fp) = store_root()?;
    let key = blob_key(pipeline_name);
    let (_stage, bytes) = load_from(&root, &fp, &key)?;
    Some((key, bytes))
}

/// Deletes an invalid/driver-rejected cached PSO blob from disk.
pub(crate) fn invalidate(key: &str) {
    BLOB_REJECTED.fetch_add(1, Ordering::Relaxed);
    if let Some((root, _)) = store_root() {
        let _ = std::fs::remove_file(shard_path(&root, key));
    }
}

/// Records a cache hit or miss from `pipeline::library`.
pub(crate) fn note_hit() {
    BLOB_HITS.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn note_miss() {
    BLOB_MISSES.fetch_add(1, Ordering::Relaxed);
}

/// Extracts and atomically persists the driver-compiled blob for `pso`.
/// In live gameplay (`Async`), writes Stage-2 immediately if ready, else writes Stage-1
/// and queues a bounded background Stage-2 upgrade.
pub(crate) fn store(pipeline_name: &str, pso: &ID3D12PipelineState) {
    if !enabled() {
        return;
    }
    let Some(host) = crate::host::host() else {
        return;
    };
    let Some(ext) = host.intel_ext() else {
        return;
    };
    let Some((root, fp)) = store_root() else {
        return;
    };
    let key = blob_key(pipeline_name);
    let policy = stage2_policy();

    match policy {
        Stage2Policy::Wait => {
            if let Ok(bytes) = ext.get_cached_blob(
                pso,
                crate::igdext::INTC_CACHED_BLOB_FLAG_STAGE_2
                    | crate::igdext::INTC_CACHED_BLOB_FLAG_WAIT_FOR_READY,
            ) && !bytes.is_empty()
            {
                store_to(&root, &fp, &key, STAGE_2, &bytes);
                return;
            }
            if let Ok(bytes) = ext.get_cached_blob(pso, crate::igdext::INTC_CACHED_BLOB_FLAG_NONE)
                && !bytes.is_empty()
            {
                store_to(&root, &fp, &key, STAGE_1, &bytes);
            }
        }
        Stage2Policy::Async => {
            if let Ok(bytes) = ext.get_cached_blob(pso, crate::igdext::INTC_CACHED_BLOB_FLAG_STAGE_2)
                && !bytes.is_empty()
            {
                store_to(&root, &fp, &key, STAGE_2, &bytes);
                return;
            }
            if let Ok(bytes) = ext.get_cached_blob(pso, crate::igdext::INTC_CACHED_BLOB_FLAG_NONE)
                && !bytes.is_empty()
            {
                store_to(&root, &fp, &key, STAGE_1, &bytes);
                enqueue_stage2_upgrade(key, pso.clone());
            }
        }
        Stage2Policy::Off => {
            if let Ok(bytes) = ext.get_cached_blob(pso, crate::igdext::INTC_CACHED_BLOB_FLAG_NONE)
                && !bytes.is_empty()
            {
                store_to(&root, &fp, &key, STAGE_1, &bytes);
            }
        }
    }
}

struct HarvestItem {
    key: String,
    pso: ID3D12PipelineState,
    enqueued_at: Instant,
}

// SAFETY: `ID3D12PipelineState` is free-threaded in D3D12.
unsafe impl Send for HarvestItem {}

struct Harvester {
    queue: Mutex<VecDeque<HarvestItem>>,
    wake: Condvar,
}

fn harvester() -> &'static Harvester {
    static HARVESTER: OnceLock<Harvester> = OnceLock::new();
    HARVESTER.get_or_init(|| Harvester {
        queue: Mutex::new(VecDeque::new()),
        wake: Condvar::new(),
    })
}

fn start_harvester_thread() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("victory-intel-blob-s2".into())
            .spawn(|| {
                // Keep Stage-2 harvesting strictly below title and rendering threads.
                // SAFETY: sets priority of our own worker thread.
                unsafe {
                    use windows::Win32::System::Threading::*;
                    let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
                }
                let h = harvester();
                loop {
                    let item = {
                        let mut q = h.queue.lock().unwrap_or_else(|e| e.into_inner());
                        while q.is_empty() {
                            q = h.wake.wait(q).unwrap_or_else(|e| e.into_inner());
                        }
                        q.pop_front()
                    };
                    let Some(item) = item else { continue };
                    if item.enqueued_at.elapsed() >= HARVEST_TTL {
                        continue; // Drop transient PSO ref after TTL.
                    }
                    let Some((root, fp)) = store_root() else {
                        continue;
                    };
                    let Some(ext) = crate::host::host().and_then(|h| h.intel_ext()) else {
                        continue;
                    };
                    // Never block urgent pipeline loads/compiles: yield immediately
                    // whenever workers have pending pipelines or hold `IGC_LOCK`.
                    let deferred_for_urgent = super::make::waiting() > 0;
                    let igc_guard = if deferred_for_urgent {
                        super::make::IgcTryGuard::Busy
                    } else {
                        super::make::try_igc_lock()
                    };
                    if matches!(igc_guard, super::make::IgcTryGuard::Busy) {
                        if item.enqueued_at.elapsed() < HARVEST_TTL {
                            std::thread::sleep(Duration::from_millis(75));
                            let mut q = h.queue.lock().unwrap_or_else(|e| e.into_inner());
                            if q.len() < MAX_HARVEST_QUEUE {
                                q.push_back(item);
                            }
                        }
                        continue;
                    }
                    let harvested = ext
                        .get_cached_blob(&item.pso, crate::igdext::INTC_CACHED_BLOB_FLAG_STAGE_2);
                    // Drop the IGC lock BEFORE disk I/O so file writes never stall compilers.
                    drop(igc_guard);
                    match harvested {
                        Ok(bytes) if !bytes.is_empty() => {
                            store_to(&root, &fp, &item.key, STAGE_2, &bytes);
                        }
                        _ => {
                            // Not ready yet: re-enqueue once if within TTL and queue has headroom.
                            if item.enqueued_at.elapsed() < HARVEST_TTL {
                                std::thread::sleep(Duration::from_millis(150));
                                let mut q = h.queue.lock().unwrap_or_else(|e| e.into_inner());
                                if q.len() < MAX_HARVEST_QUEUE {
                                    q.push_back(item);
                                }
                            }
                        }
                    }
                }
            });
    });
}

fn enqueue_stage2_upgrade(key: String, pso: ID3D12PipelineState) {
    start_harvester_thread();
    let h = harvester();
    let mut q = h.queue.lock().unwrap_or_else(|e| e.into_inner());
    if q.len() >= MAX_HARVEST_QUEUE {
        // Bound transient PSO retention strictly to avoid RAM bloat.
        q.pop_front();
    }
    q.push_back(HarvestItem {
        key,
        pso,
        enqueued_at: Instant::now(),
    });
    h.wake.notify_one();
}

/// Summary counters `(hits, misses, saved_s1, saved_s2, rejected, bytes_written)`.
pub(crate) fn stats() -> [u64; 6] {
    [
        BLOB_HITS.load(Ordering::Relaxed),
        BLOB_MISSES.load(Ordering::Relaxed),
        BLOB_SAVED_S1.load(Ordering::Relaxed),
        BLOB_SAVED_S2.load(Ordering::Relaxed),
        BLOB_REJECTED.load(Ordering::Relaxed),
        BLOB_BYTES_WRITTEN.load(Ordering::Relaxed),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blob_key_discriminates_all_phase1_to_phase3_settings() {
        let pack = victory_shader::emit::pack_translation_discriminators;
        let base_settings = [1_000_000, 32, 32, 8 << 1];
        let base_disc = pack(victory_shader::emit::DEFAULT_LOOP_LIMIT, 1, true, 2, 63, victory_shader::emit::EMIT_ABI_VERSION);
        let k_base = blob_key_for("graphics|abc", base_settings, base_disc);
        let k_heap = blob_key_for("graphics|abc", [1 << 21, 32, 32, 8 << 1], base_disc);
        let k_wave = blob_key_for("graphics|abc", [1_000_000, 32, 32, (8 << 1) | (1 << 9)], base_disc);
        let k_opt127 = blob_key_for(
            "graphics|abc",
            base_settings,
            pack(victory_shader::emit::DEFAULT_LOOP_LIMIT, 1, true, 2, 127, victory_shader::emit::EMIT_ABI_VERSION),
        );
        let k_d32 = blob_key_for("graphics d32|abc", base_settings, base_disc);
        let k_no_helper = blob_key_for(
            "graphics|abc",
            base_settings,
            pack(victory_shader::emit::DEFAULT_LOOP_LIMIT, 1, false, 2, 63, victory_shader::emit::EMIT_ABI_VERSION),
        );
        let k_sync2 = blob_key_for(
            "graphics|abc",
            base_settings,
            pack(victory_shader::emit::DEFAULT_LOOP_LIMIT, 2, true, 2, 63, victory_shader::emit::EMIT_ABI_VERSION),
        );
        let k_loop1024 = blob_key_for("graphics|abc", base_settings, pack(1024, 1, true, 2, 63, victory_shader::emit::EMIT_ABI_VERSION));
        let k_abi1 = blob_key_for(
            "graphics|abc",
            base_settings,
            pack(victory_shader::emit::DEFAULT_LOOP_LIMIT, 1, true, 1, 63, victory_shader::emit::EMIT_ABI_VERSION),
        );

        assert_ne!(k_base, k_heap, "blob key must discriminate heap_views()");
        assert_ne!(k_base, k_wave, "blob key must discriminate wave mode");
        assert_ne!(k_base, k_opt127, "blob key must discriminate VICTORY_SHADER_OPT (63 vs 127)");
        assert_ne!(k_base, k_d32, "blob key must discriminate d32_pso");
        assert_ne!(k_base, k_no_helper, "blob key must discriminate helper_own");
        assert_ne!(k_base, k_sync2, "blob key must discriminate VICTORY_GROUP_SYNC");
        assert_ne!(k_base, k_loop1024, "blob key must discriminate VICTORY_SHADER_LOOP_LIMIT");
        assert_ne!(k_base, k_abi1, "blob key must discriminate STRIDE_ABI_VERSION");

        // The emit ABI: a build made under a different `EMIT_ABI_VERSION`
        // (the wave64-split barrier change) must not reuse an older blob.
        let k_emit = blob_key_for(
            "graphics|abc",
            base_settings,
            pack(
                victory_shader::emit::DEFAULT_LOOP_LIMIT,
                1,
                true,
                2,
                63,
                victory_shader::emit::EMIT_ABI_VERSION + 1,
            ),
        );
        assert_ne!(k_base, k_emit, "blob key must discriminate EMIT_ABI_VERSION");
    }

    #[test]
    fn atomic_store_roundtrip_stage2_upgrade_and_corruption_rejection() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let fp = "8086_56a2_gmd0_b9175";
        let disc = victory_shader::emit::pack_translation_discriminators(1 << 20, 1, true, 2, 63, victory_shader::emit::EMIT_ABI_VERSION);
        let key = blob_key_for("compute|test", [1_000_000, 32, 32, 16], disc);

        let s1_payload = vec![0xA5u8; 4096];
        assert!(store_to(root, fp, &key, STAGE_1, &s1_payload));
        let path = shard_path(root, &key);
        assert!(path.is_file());
        // Verify no stray `.tmp` files remain in the shard directory.
        let temps: Vec<_> = std::fs::read_dir(path.parent().unwrap())
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(temps.is_empty(), "atomic rename must leave zero .tmp files");

        let (st, got) = load_from(root, fp, &key).expect("stage-1 blob loads back");
        assert_eq!(st, STAGE_1);
        assert_eq!(got, s1_payload);

        // Atomic Stage-2 upgrade over the existing `.pso` file.
        let s2_payload = vec![0x5Au8; 8192];
        assert!(store_to(root, fp, &key, STAGE_2, &s2_payload));
        let (st2, got2) = load_from(root, fp, &key).expect("stage-2 blob replaces stage-1 atomically");
        assert_eq!(st2, STAGE_2);
        assert_eq!(got2, s2_payload);

        // Driver fingerprint mismatch must reject the blob cleanly.
        assert!(
            load_from(root, "8086_56a2_gmd0_b9999", &key).is_none(),
            "different driver fingerprint must reject blob"
        );
        // Re-store and corrupt one byte -> integrity check rejects and deletes the file.
        assert!(store_to(root, fp, &key, STAGE_2, &s2_payload));
        let mut damaged = std::fs::read(&path).unwrap();
        damaged[HEADER_LEN + 10] ^= 0xFF;
        std::fs::write(&path, &damaged).unwrap();
        assert!(load_from(root, fp, &key).is_none(), "corrupted blob must be rejected");
        assert!(!path.exists(), "corrupted blob must be deleted from disk");
    }
}
