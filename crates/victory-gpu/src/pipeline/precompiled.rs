//! Decoders for precompiled Xbox D3D12.X pipeline creation methods
//! `0x1c8` (slot 57, graphics/mesh) and `0x218` (slot 67, compute).
//!
//! The title passes pointers into its unpacked hardware cache (`PS\0\x09`
//! records paired with live `ID3D12RootSignature` pointers): GFX10 native
//! programs (starting with their 24-byte `program_id` `v_nop` header),
//! PM4/context register packets (`0x184`/`0x18c`/`0x200` bytes for graphics,
//! `0x1c` for compute), and title graphics/compute metadata.
//!
//! We validate every pointer and size through [`crate::host::read_into`],
//! map each hardware `program_id` to its DXBC container via in-process
//! [`super::SHADERS`] or lazy indexing of `known-shaders.bin` in
//! [`super::library::folder`], reconstruct [`GraphicsState`] from metadata and
//! GFX10 register state, and route into [`super::hand_out`].
//!
//! `VICTORY_PRECOMPILED_PSO=0` disables both slots (falling back to
//! [`crate::device::unknown_pipeline`]) for A/B testing; default is ON (`1`).

use std::collections::HashSet;
use std::ffi::CString;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::PCSTR;

use super::host::GraphicsState;
use super::{Origin, Shader, hand_out_with_origin};
use crate::object::{E_NOTIMPL, HRESULT, Iid, S_OK, This};
use crate::turbo::FastMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Mode {
    pub(crate) graphics: bool,
    pub(crate) compute: bool,
}

fn parse_flag_opt(raw: Option<&std::ffi::OsStr>) -> Option<bool> {
    let s = raw?.to_str()?.trim().to_ascii_lowercase();
    match s.as_str() {
        "" => None,
        "0" | "off" | "false" | "no" => Some(false),
        "1" | "on" | "true" | "yes" => Some(true),
        _ => None,
    }
}

fn parse_mode(
    pso: Option<&std::ffi::OsStr>,
    gfx: Option<&std::ffi::OsStr>,
    cs: Option<&std::ffi::OsStr>,
) -> Mode {
    let base = match pso
        .and_then(|v| v.to_str())
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("0" | "off" | "false" | "no") => Mode {
            graphics: false,
            compute: false,
        },
        Some("graphics" | "gfx" | "0x1c8" | "1c8") => Mode {
            graphics: true,
            compute: false,
        },
        Some("compute" | "cs" | "0x218" | "218") => Mode {
            graphics: false,
            compute: true,
        },
        _ => Mode {
            graphics: true,
            compute: true,
        },
    };
    Mode {
        graphics: parse_flag_opt(gfx).unwrap_or(base.graphics),
        compute: parse_flag_opt(cs).unwrap_or(base.compute),
    }
}

/// Active slot enablement policy (`VICTORY_PRECOMPILED_PSO=0|1|graphics|compute`,
/// with optional per-slot `VICTORY_PRECOMPILED_GRAPHICS=0|1` and `VICTORY_PRECOMPILED_COMPUTE=0|1`).
pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        parse_mode(
            std::env::var_os("VICTORY_PRECOMPILED_PSO").as_deref(),
            std::env::var_os("VICTORY_PRECOMPILED_GRAPHICS").as_deref(),
            std::env::var_os("VICTORY_PRECOMPILED_COMPUTE").as_deref(),
        )
    })
}

/// Default ON (`1`); `VICTORY_PRECOMPILED_PSO=0` disables both `0x1c8` and `0x218`.
pub(crate) fn enabled() -> bool {
    let m = mode();
    m.graphics || m.compute
}

pub(crate) fn slot_enabled(slot: usize) -> bool {
    let m = mode();
    match slot {
        0x1c8 => m.graphics,
        0x218 => m.compute,
        _ => false,
    }
}

#[cfg(test)]
fn parse_enabled(raw: Option<&std::ffi::OsStr>) -> bool {
    let m = parse_mode(raw, None, None);
    m.graphics || m.compute
}

pub(crate) const BUILD_NOT_STARTED: u8 = 0;
pub(crate) const BUILD_PENDING: u8 = 1;
pub(crate) const BUILD_OK: u8 = 2;
pub(crate) const BUILD_HOST_REFUSED: u8 = 3;
pub(crate) const BUILD_ROOT_SIG_REFUSED: u8 = 4;
pub(crate) const BUILD_TRANSLATION_FAILED: u8 = 5;
pub(crate) const BUILD_LEFT_OUT: u8 = 6;
pub(crate) const BUILD_WARM_BAD: u8 = 7;
pub(crate) const BUILD_DEVICE_REMOVED: u8 = 8;
pub(crate) const BUILD_NO_GFX_STATE: u8 = 9;
pub(crate) const BUILD_PANIC: u8 = 10;
pub(crate) const BUILD_MAX_CS_DXIL: u8 = 11;

fn build_status_name(code: u8) -> &'static str {
    match code {
        BUILD_NOT_STARTED => "not_started",
        BUILD_PENDING => "pending",
        BUILD_OK => "built_ok",
        BUILD_HOST_REFUSED => "host_refused",
        BUILD_ROOT_SIG_REFUSED => "root_sig_refused",
        BUILD_TRANSLATION_FAILED => "translation_failed",
        BUILD_LEFT_OUT => "left_out",
        BUILD_WARM_BAD => "warm_bad",
        BUILD_DEVICE_REMOVED => "device_removed",
        BUILD_NO_GFX_STATE => "no_gfx_state",
        BUILD_PANIC => "panic",
        BUILD_MAX_CS_DXIL => "max_cs_dxil",
        _ => "unknown",
    }
}

pub(crate) fn trace_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_PRECOMPILED_TRACE").is_some_and(|v| v != "0" && !v.is_empty())
    })
}

fn slot_bit(slot: &str) -> u8 {
    match slot {
        "0x1c8" => 1 << 0,
        "0x218" => 1 << 1,
        "0x2b0" => 1 << 2,
        "0x50" => 1 << 3,
        "0x58" => 1 << 4,
        _ => 1 << 5,
    }
}

pub(crate) struct PsoTrace {
    slot: &'static str,
    slot_mask: AtomicU8,
    key: String,
    shaders: String,
    state_note: String,
    sample_fallback: bool,
    console_topo: Option<i32>,
    creates: AtomicU64,
    collisions: AtomicU64,
    build_status: AtomicU8,
    build_hr: AtomicU64,
    first_bind_frame: AtomicU64,
    bind_count: AtomicU64,
    first_exec_frame: AtomicU64,
    exec_count: AtomicU64,
    wait_drops: AtomicU64,
    fail_drops: AtomicU64,
    bind_drops: AtomicU64,
    first_drop_reason: OnceLock<String>,
    first_bound_targets: OnceLock<String>,
}

impl PsoTrace {
    pub(crate) fn note_queued(&self) {
        let _ = self.build_status.compare_exchange(
            BUILD_NOT_STARTED,
            BUILD_PENDING,
            Ordering::AcqRel,
            Ordering::Relaxed,
        );
    }

    pub(crate) fn note_build(&self, status: u8, hr: Option<i32>) {
        if let Some(hr) = hr {
            self.build_hr.store(u64::from(hr as u32), Ordering::Relaxed);
        }
        self.build_status.store(status, Ordering::Release);
    }

    pub(crate) fn note_bind(&self, frame: u64) {
        self.bind_count.fetch_add(1, Ordering::Relaxed);
        let _ = self.first_bind_frame.compare_exchange(
            u64::MAX,
            frame,
            Ordering::Relaxed,
            Ordering::Relaxed,
        );
    }

    pub(crate) fn note_exec(&self, frame: u64, bound_targets: impl FnOnce() -> Option<String>) {
        self.exec_count.fetch_add(1, Ordering::Relaxed);
        let _ = self.first_exec_frame.compare_exchange(
            u64::MAX,
            frame,
            Ordering::Relaxed,
            Ordering::Relaxed,
        );
        if self.first_bound_targets.get().is_none()
            && let Some(desc) = bound_targets()
        {
            let _ = self.first_bound_targets.set(desc);
        }
    }

    pub(crate) fn note_drop(
        &self,
        bind_fail: bool,
        reason: &str,
        bound_targets: impl FnOnce() -> Option<String>,
    ) {
        if bind_fail {
            self.bind_drops.fetch_add(1, Ordering::Relaxed);
        } else {
            let st = self.build_status.load(Ordering::Acquire);
            if st == BUILD_NOT_STARTED || st == BUILD_PENDING {
                self.wait_drops.fetch_add(1, Ordering::Relaxed);
            } else {
                self.fail_drops.fetch_add(1, Ordering::Relaxed);
            }
        }
        if self.first_drop_reason.get().is_none() {
            let _ = self.first_drop_reason.set(reason.to_owned());
        }
        if self.first_bound_targets.get().is_none()
            && let Some(desc) = bound_targets()
        {
            let _ = self.first_bound_targets.set(desc);
        }
    }
}

const MAX_TRACE_ENTRIES: usize = 32_768;

struct TraceStore {
    records: FastMap<String, Arc<PsoTrace>>,
    overflow: u64,
    last_dump_ms: u64,
    dump_path: PathBuf,
}

static TRACE: Mutex<Option<TraceStore>> = Mutex::new(None);

fn trace_dump_path() -> PathBuf {
    let base = std::env::var_os("VICTORY_LOG_DIR")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("LOCALAPPDATA")
                .map(|p| PathBuf::from(p).join("victory").join("logs"))
        })
        .unwrap_or_else(std::env::temp_dir);
    let _ = std::fs::create_dir_all(&base);
    base.join(format!("precompiled_trace_{}.tsv", std::process::id()))
}

pub(crate) fn trace_register(
    slot: &'static str,
    key: &str,
    shaders: &str,
    state_note: &str,
    sample_fallback: bool,
    console_topo: Option<i32>,
) -> Option<Arc<PsoTrace>> {
    if !trace_enabled() {
        return None;
    }
    let mut guard = TRACE.lock().unwrap_or_else(|e| e.into_inner());
    let store = guard.get_or_insert_with(|| TraceStore {
        records: FastMap::default(),
        overflow: 0,
        last_dump_ms: 0,
        dump_path: trace_dump_path(),
    });
    if let Some(existing) = store.records.get(key) {
        existing.creates.fetch_add(1, Ordering::Relaxed);
        existing.slot_mask.fetch_or(slot_bit(slot), Ordering::Relaxed);
        if existing.slot != slot || existing.shaders != shaders || existing.state_note != state_note
        {
            existing.collisions.fetch_add(1, Ordering::Relaxed);
        }
        return Some(Arc::clone(existing));
    }
    if store.records.len() >= MAX_TRACE_ENTRIES {
        store.overflow += 1;
        return None;
    }
    let rec = Arc::new(PsoTrace {
        slot,
        slot_mask: AtomicU8::new(slot_bit(slot)),
        key: key.to_owned(),
        shaders: shaders.to_owned(),
        state_note: state_note.to_owned(),
        sample_fallback,
        console_topo,
        creates: AtomicU64::new(1),
        collisions: AtomicU64::new(0),
        build_status: AtomicU8::new(BUILD_NOT_STARTED),
        build_hr: AtomicU64::new(u64::MAX),
        first_bind_frame: AtomicU64::new(u64::MAX),
        bind_count: AtomicU64::new(0),
        first_exec_frame: AtomicU64::new(u64::MAX),
        exec_count: AtomicU64::new(0),
        wait_drops: AtomicU64::new(0),
        fail_drops: AtomicU64::new(0),
        bind_drops: AtomicU64::new(0),
        first_drop_reason: OnceLock::new(),
        first_bound_targets: OnceLock::new(),
    });
    store.records.insert(key.to_owned(), Arc::clone(&rec));
    Some(rec)
}

pub(crate) fn dump_trace(force: bool) {
    if !trace_enabled() {
        return;
    }
    let (items, overflow, path) = {
        let mut guard = TRACE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(store) = guard.as_mut() else {
            return;
        };
        let now = crate::host::now_ms();
        if !force && now.saturating_sub(store.last_dump_ms) < 2000 {
            return;
        }
        store.last_dump_ms = now;
        (
            store.records.values().cloned().collect::<Vec<_>>(),
            store.overflow,
            store.dump_path.clone(),
        )
    };
    let mut rows: Vec<(u8, u64, String)> = Vec::with_capacity(items.len());
    let mut per_slot: FastMap<&'static str, [u64; 10]> = FastMap::default();
    for r in &items {
        let st = r.build_status.load(Ordering::Acquire);
        let hr_raw = r.build_hr.load(Ordering::Relaxed);
        let hr = if hr_raw == u64::MAX {
            "-".to_owned()
        } else {
            format!("{:#010x}", hr_raw as u32)
        };
        let f_bind = r.first_bind_frame.load(Ordering::Relaxed);
        let binds = r.bind_count.load(Ordering::Relaxed);
        let f_exec = r.first_exec_frame.load(Ordering::Relaxed);
        let execs = r.exec_count.load(Ordering::Relaxed);
        let wdrop = r.wait_drops.load(Ordering::Relaxed);
        let fdrop = r.fail_drops.load(Ordering::Relaxed);
        let bdrop = r.bind_drops.load(Ordering::Relaxed);
        let coll = r.collisions.load(Ordering::Relaxed);
        let creates = r.creates.load(Ordering::Relaxed);
        let s = per_slot.entry(r.slot).or_insert([0; 10]);
        s[0] += 1;
        if st == BUILD_OK {
            s[1] += 1;
        } else if st == BUILD_PENDING || st == BUILD_NOT_STARTED {
            if binds > 0 {
                s[2] += 1;
            }
        } else {
            s[3] += 1;
        }
        if execs > 0 {
            s[4] += 1;
        }
        s[5] += wdrop;
        s[6] += fdrop;
        s[7] += bdrop;
        s[8] += coll;
        if r.console_topo.is_some() || r.sample_fallback {
            s[9] += 1;
        }
        let fmt_f = |f: u64| if f == u64::MAX { "-".to_owned() } else { f.to_string() };
        let drop_why = r.first_drop_reason.get().map_or("-", String::as_str);
        let bound_t = r.first_bound_targets.get().map_or("-", String::as_str);
        let used = usize::from(binds > 0 || execs > 0 || wdrop + fdrop + bdrop > 0);
        let sort_key = ((used as u8) << 1) | u8::from(coll > 0 || st >= BUILD_HOST_REFUSED || bdrop > 0);
        rows.push((
            sort_key,
            f_bind,
            format!(
                "{}\t{:#04x}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
                r.slot,
                r.slot_mask.load(Ordering::Relaxed),
                r.key,
                creates,
                coll,
                build_status_name(st),
                hr,
                fmt_f(f_bind),
                binds,
                fmt_f(f_exec),
                execs,
                wdrop,
                fdrop,
                bdrop,
                drop_why,
                r.shaders,
                r.state_note,
                bound_t,
                if r.sample_fallback {
                    "fallback_sample1"
                } else {
                    "-"
                },
            ),
        ));
    }
    rows.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut out = String::from(
        "slot\tmask\tkey\tcreates\tcollisions\tbuild\thr\tfirst_bind\tbinds\tfirst_exec\texecs\twait_drops\tfail_drops\tbind_drops\tdrop_reason\tshaders\tpso_state\tbound_targets\tnote\n",
    );
    for (_, _, line) in rows {
        out.push_str(&line);
    }
    let tmp = path.with_extension("tsv.tmp");
    if std::fs::write(&tmp, out).is_ok() {
        let _ = std::fs::rename(&tmp, &path);
    }
    for (slot, s) in per_slot {
        tracing::info!(
            slot,
            unique = s[0],
            built_ok = s[1],
            bound_pending = s[2],
            perm_failed = s[3],
            executed_psos = s[4],
            wait_drops = s[5],
            fail_drops = s[6],
            bind_drops = s[7],
            collisions = s[8],
            topo_or_samp_flags = s[9],
            overflow,
            trace = %path.display(),
            "precompiled pso trace summary"
        );
    }
}

const KNOWN_SHADERS_FILE: &str = "known-shaders.bin";
const STAGES: [&str; 8] = [
    "vertex",
    "pixel",
    "domain",
    "hull",
    "geometry",
    "compute",
    "amplification",
    "mesh",
];

const DESC_218_BYTES: usize = 0x48;
const DESC_1C8_BYTES: usize = 0x108;
const MAX_PACKET_BYTES: u64 = 4096;
const MAX_META_BYTES: u64 = 65536;
const MAX_STAGE_META_BYTES: u64 = 4 << 20;
const MAX_PROGRAM_BYTES: u64 = 16 << 20;
const MAX_CONTAINER_BYTES: u64 = 32 << 20;
const MAX_INPUT_ELEMENTS: usize = 32;

/// `[decoded_1c8, decoded_218, ok_1c8, ok_218, rejected_1c8, rejected_218]`
static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// Rate-limit rejection warnings per slot `[0x1c8, 0x218]`.
static WARN_CALLS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(crate) fn log_telemetry() {
    let vals: [u64; 6] = std::array::from_fn(|i| STATS[i].load(Ordering::Relaxed));
    if vals[0] != 0 || vals[1] != 0 {
        let m = mode();
        tracing::info!(
            "precompiled pipelines (VICTORY_PRECOMPILED_PSO={}, 0x1c8={}, 0x218={}): 0x1c8 decoded={} ok={} rejected={}; 0x218 decoded={} ok={} rejected={}",
            u8::from(enabled()),
            u8::from(m.graphics),
            u8::from(m.compute),
            vals[0],
            vals[2],
            vals[4],
            vals[1],
            vals[3],
            vals[5],
        );
    }
    dump_trace(false);
}

#[cfg(test)]
fn telemetry_snapshot() -> [u64; 6] {
    std::array::from_fn(|i| STATS[i].load(Ordering::Relaxed))
}

fn note_warn(slot: usize, reason: &str, detail: Option<&str>) {
    let idx = usize::from(slot == 0x218);
    let n = WARN_CALLS[idx].fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 4 || n.is_power_of_two() {
        tracing::warn!(
            slot = format_args!("{slot:#x}"),
            calls = n,
            reason,
            detail = detail.unwrap_or(""),
            "precompiled pipeline rejected"
        );
    }
}

/// Extracts the 24-byte `program_id` prefix from a GFX10/RDNA2 native program:
/// two `v_nop` VOP3 instructions (`(word >> 16) == 0xD580`) at byte offsets 0 and 12.
pub(crate) fn program_id(code: &[u8]) -> Option<[u8; 24]> {
    let head: &[u8; 24] = code.get(..24)?.try_into().ok()?;
    let w0 = u32::from_le_bytes([head[0], head[1], head[2], head[3]]);
    let w3 = u32::from_le_bytes([head[12], head[13], head[14], head[15]]);
    ((w0 >> 16) == 0xD580 && (w3 >> 16) == 0xD580).then_some(*head)
}

enum ShaderEntry {
    Live(Arc<Shader>),
    Disk {
        stage: &'static str,
        hash: [u8; 32],
        offset: u64,
        size: u32,
    },
}

pub(crate) struct ProgramCatalog {
    disk_path: Option<PathBuf>,
    disk_loaded: bool,
    by_pid: FastMap<[u8; 24], ShaderEntry>,
    indexed_live: HashSet<[u8; 32]>,
    disk_file: Option<File>,
}

impl ProgramCatalog {
    fn new(disk_path: Option<PathBuf>) -> Self {
        Self {
            disk_path,
            disk_loaded: false,
            by_pid: FastMap::default(),
            indexed_live: HashSet::new(),
            disk_file: None,
        }
    }

    fn ensure_disk_loaded(&mut self) {
        if self.disk_loaded {
            return;
        }
        self.disk_loaded = true;
        let Some(path) = self.disk_path.clone() else {
            return;
        };
        let Ok(bytes) = std::fs::read(&path) else {
            return;
        };
        let mut records: Vec<(&'static str, [u8; 32], usize, usize)> = Vec::new();
        let mut at = 0usize;
        while let Some(head) = bytes.get(at..at + 37) {
            let stage_idx = usize::from(head[0]);
            let size = u32::from_le_bytes([head[33], head[34], head[35], head[36]]) as usize;
            let data_off = at + 37;
            if data_off.saturating_add(size) > bytes.len() {
                break;
            }
            if let Some(&stage) = STAGES.get(stage_idx)
                && size as u64 <= MAX_CONTAINER_BYTES
            {
                let mut hash = [0u8; 32];
                hash.copy_from_slice(&head[1..33]);
                records.push((stage, hash, data_off, size));
            }
            at = data_off + size;
        }
        if records.is_empty() {
            return;
        }

        let entries: Vec<([u8; 24], &'static str, [u8; 32], u64, u32)> = if records.len() >= 128 {
            let workers = std::thread::available_parallelism()
                .map_or(2, |n| n.get().clamp(2, 8));
            let chunk = records.len().div_ceil(workers).max(1);
            std::thread::scope(|s| {
                let handles: Vec<_> = records
                    .chunks(chunk)
                    .map(|part| s.spawn(|| scan_record_pids(&bytes, part)))
                    .collect();
                let mut all = Vec::with_capacity(records.len());
                for h in handles {
                    if let Ok(part) = h.join() {
                        all.extend(part);
                    }
                }
                all
            })
        } else {
            scan_record_pids(&bytes, &records)
        };

        for (pid, stage, hash, offset, size) in entries {
            self.by_pid.entry(pid).or_insert(ShaderEntry::Disk {
                stage,
                hash,
                offset,
                size,
            });
        }
        tracing::info!(
            program_ids = self.by_pid.len(),
            containers = records.len(),
            "indexed known-shaders program ids for precompiled pipelines"
        );
    }

    fn sync_live_shaders(&mut self) {
        for (hash, shader) in super::all_shaders() {
            if !self.indexed_live.insert(hash) {
                continue;
            }
            for pid in extract_program_ids(&shader.container) {
                self.by_pid.insert(pid, ShaderEntry::Live(Arc::clone(&shader)));
            }
        }
    }

    #[cfg(test)]
    fn register_live_shader(&mut self, shader: Arc<Shader>) {
        for pid in extract_program_ids(&shader.container) {
            self.by_pid.insert(pid, ShaderEntry::Live(Arc::clone(&shader)));
        }
    }

    fn resolve(&mut self, pid: &[u8; 24], expected_stage: &'static str) -> Option<Arc<Shader>> {
        self.ensure_disk_loaded();
        if !self.by_pid.contains_key(pid) {
            self.sync_live_shaders();
        }
        let resolved = match self.by_pid.get(pid)? {
            ShaderEntry::Live(shader) => Arc::clone(shader),
            ShaderEntry::Disk {
                stage,
                hash,
                offset,
                size,
            } => {
                if let Some(existing) = super::find_shader(hash) {
                    self.by_pid.insert(*pid, ShaderEntry::Live(Arc::clone(&existing)));
                    existing
                } else {
                    let stage = *stage;
                    let size = *size as usize;
                    let offset = *offset;
                    if size == 0 || size as u64 > MAX_CONTAINER_BYTES {
                        return None;
                    }
                    let file = match self.disk_file.as_mut() {
                        Some(f) => f,
                        None => {
                            let path = self.disk_path.as_ref()?;
                            let opened = File::open(path).ok()?;
                            self.disk_file.insert(opened)
                        }
                    };
                    let mut container = vec![0u8; size];
                    file.seek(SeekFrom::Start(offset)).ok()?;
                    file.read_exact(&mut container).ok()?;
                    let shader = super::shader(stage, &container);
                    self.by_pid.insert(*pid, ShaderEntry::Live(Arc::clone(&shader)));
                    shader
                }
            }
        };
        (resolved.stage == expected_stage).then_some(resolved)
    }
}

fn scan_record_pids(
    bytes: &[u8],
    slice: &[(&'static str, [u8; 32], usize, usize)],
) -> Vec<([u8; 24], &'static str, [u8; 32], u64, u32)> {
    let mut found = Vec::with_capacity(slice.len());
    for &(stage, hash, off, size) in slice {
        for pid in extract_program_ids(&bytes[off..off + size]) {
            found.push((pid, stage, hash, off as u64, size as u32));
        }
    }
    found
}

fn extract_program_ids(container: &[u8]) -> Vec<[u8; 24]> {
    let Ok(parsed) = victory_shader::Container::parse(container) else {
        return Vec::new();
    };
    let Some(dxil) = parsed.part(victory_shader::FourCC::DXIL) else {
        return Vec::new();
    };
    let Ok(programs) = victory_shader::native_programs(dxil.data) else {
        return Vec::new();
    };
    programs
        .into_iter()
        .filter_map(|p| program_id(&p.code))
        .collect()
}

fn catalog() -> &'static Mutex<ProgramCatalog> {
    static CATALOG: OnceLock<Mutex<ProgramCatalog>> = OnceLock::new();
    CATALOG.get_or_init(|| {
        let path = super::library::folder().map(|dir| dir.join(KNOWN_SHADERS_FILE));
        Mutex::new(ProgramCatalog::new(path))
    })
}

fn stage_index(stage: &str) -> Option<u8> {
    STAGES.iter().position(|&s| s == stage).map(|i| i as u8)
}

/// Scans an existing `known-shaders.bin` buffer, returning `(valid_prefix_len, seen_hashes)`.
fn scan_known_shaders_prefix(bytes: &[u8]) -> (usize, HashSet<[u8; 32]>) {
    let mut seen = HashSet::new();
    let mut at = 0usize;
    while let Some(head) = bytes.get(at..at + 37) {
        let stage_idx = usize::from(head[0]);
        let size = u32::from_le_bytes([head[33], head[34], head[35], head[36]]) as usize;
        let next = at.saturating_add(37).saturating_add(size);
        if stage_idx >= STAGES.len()
            || size == 0
            || size as u64 > MAX_CONTAINER_BYTES
            || next > bytes.len()
        {
            break;
        }
        let mut hash = [0u8; 32];
        hash.copy_from_slice(&head[1..33]);
        seen.insert(hash);
        at = next;
    }
    (at, seen)
}

/// Atomically creates or merges `(stage, blake3_hash, container_bytes)` records into
/// `<dir>/known-shaders.bin` so `0x1c8`/`0x218` precompiled PSO creation resolves
/// native GFX10 `program_id`s on clean caches and across title updates.
///
/// Returns the number of newly appended shader containers (`0` when already complete).
pub(crate) fn sync_known_shaders_in<B: AsRef<[u8]>>(
    dir: &Path,
    entries: &[(&str, [u8; 32], B)],
) -> std::io::Result<usize> {
    static WRITE_SEQ: AtomicU64 = AtomicU64::new(0);
    let target = dir.join(KNOWN_SHADERS_FILE);
    let existing = std::fs::read(&target).unwrap_or_default();
    let (valid_len, mut seen) = scan_known_shaders_prefix(&existing);

    let mut pending: Vec<(u8, [u8; 32], &[u8])> = Vec::new();
    for (stage, hash, raw) in entries {
        let bytes = raw.as_ref();
        let Some(stage_idx) = stage_index(stage) else {
            continue;
        };
        if bytes.is_empty() || bytes.len() as u64 > MAX_CONTAINER_BYTES {
            continue;
        }
        if seen.insert(*hash) {
            pending.push((stage_idx, *hash, bytes));
        }
    }

    if pending.is_empty() && valid_len == existing.len() {
        return Ok(0);
    }

    std::fs::create_dir_all(dir)?;
    let seq = WRITE_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = dir.join(format!("known-shaders.{}.{seq}.tmp", std::process::id()));
    let write_res = (|| -> std::io::Result<()> {
        let mut out = BufWriter::with_capacity(256 * 1024, File::create(&tmp)?);
        if valid_len > 0 {
            out.write_all(&existing[..valid_len])?;
        }
        for &(stage_idx, ref hash, bytes) in &pending {
            out.write_all(&[stage_idx])?;
            out.write_all(hash)?;
            out.write_all(&(bytes.len() as u32).to_le_bytes())?;
            out.write_all(bytes)?;
        }
        out.flush()?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = std::fs::rename(&tmp, &target) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(pending.len())
}

/// Persists any runtime-discovered DXBC containers from [`super::SHADERS`] into
/// `<cache>/pipelines/known-shaders.bin` on shutdown so subsequent launches resolve
/// `0x1c8`/`0x218` pipelines even when `--prebuild` was not run beforehand.
pub(crate) fn save_live_known_shaders() {
    let Some(dir) = super::library::folder() else {
        return;
    };
    let live = super::all_shaders();
    if live.is_empty() {
        return;
    }
    let refs: Vec<(&str, [u8; 32], &[u8])> = live
        .iter()
        .map(|(h, s)| (s.stage, *h, s.container.as_slice()))
        .collect();
    match sync_known_shaders_in(dir, &refs) {
        Ok(added) if added > 0 => {
            tracing::info!(
                added,
                live = refs.len(),
                "persisted runtime shader containers to known-shaders.bin"
            );
        }
        Ok(_) => {}
        Err(e) => {
            tracing::warn!(error = %e, "could not update known-shaders.bin");
        }
    }
}

fn read_arr<const N: usize>(addr: u64) -> Option<[u8; N]> {
    let ptr = usize::try_from(addr).ok()?;
    if ptr == 0 {
        return None;
    }
    let mut buf = [0u8; N];
    crate::host::read_into(ptr as *const u8, &mut buf).then_some(buf)
}

fn read_bytes(
    addr: u64,
    len: u64,
    ptr_align: usize,
    size_align: usize,
    min_len: u64,
    max_len: u64,
) -> Option<Vec<u8>> {
    let ptr = usize::try_from(addr).ok()?;
    if ptr == 0 || !ptr.is_multiple_of(ptr_align) || len < min_len || len > max_len {
        return None;
    }
    let size = usize::try_from(len).ok()?;
    if size_align > 1 && !size.is_multiple_of(size_align) {
        return None;
    }
    let mut buf = vec![0u8; size];
    crate::host::read_into(ptr as *const u8, &mut buf).then_some(buf)
}

fn probe_ptr(addr: u64, align: usize) -> Option<()> {
    let ptr = usize::try_from(addr).ok()?;
    if ptr == 0 || !ptr.is_multiple_of(align) {
        return None;
    }
    read_arr::<8>(addr).map(|_| ())
}

fn probe_range(addr: u64, len: u64, align: usize, max_len: u64) -> Option<()> {
    if len == 0 {
        return (addr == 0).then_some(());
    }
    let ptr = usize::try_from(addr).ok()?;
    if ptr == 0 || !ptr.is_multiple_of(align) || len > max_len {
        return None;
    }
    read_arr::<1>(addr)?;
    let last = addr.checked_add(len - 1)?;
    read_arr::<1>(last)?;
    Some(())
}

fn read_program_id_at(ptr: u64, len: u64) -> Option<[u8; 24]> {
    let p = usize::try_from(ptr).ok()?;
    if p == 0
        || !p.is_multiple_of(4)
        || !(24..=MAX_PROGRAM_BYTES).contains(&len)
        || !len.is_multiple_of(4)
    {
        return None;
    }
    let head = read_arr::<24>(ptr)?;
    let last = ptr.checked_add(len - 4)?;
    read_arr::<4>(last)?;
    program_id(&head)
}

fn u64_at(bytes: &[u8], off: usize) -> u64 {
    let b = &bytes[off..off + 8];
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

fn u32_at(bytes: &[u8], off: usize) -> Option<u32> {
    let b: [u8; 4] = bytes.get(off..off + 4)?.try_into().ok()?;
    Some(u32::from_le_bytes(b))
}

fn zero_out(out: *mut This) {
    if !out.is_null() {
        // SAFETY: title's out pointer for pipeline creation return value.
        unsafe { *out = std::ptr::null() };
    }
}

fn reject(slot: usize, out: *mut This, reason: &str, detail: Option<&str>) -> HRESULT {
    zero_out(out);
    let idx = 4 + usize::from(slot == 0x218);
    STATS[idx].fetch_add(1, Ordering::Relaxed);
    note_warn(slot, reason, detail);
    E_NOTIMPL
}

/// D3D12.X slot `0x218` (device vtable 67): precompiled compute pipeline.
pub(crate) extern "system" fn create_compute(
    _: This,
    desc: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_compute_with_catalog(desc, iid, out, catalog())
}

fn create_compute_with_catalog(
    desc: *const u8,
    iid: *const Iid,
    out: *mut This,
    cat: &Mutex<ProgramCatalog>,
) -> HRESULT {
    zero_out(out);
    STATS[1].fetch_add(1, Ordering::Relaxed);
    if desc.is_null() || !(desc as usize).is_multiple_of(8) {
        return reject(0x218, out, "null or misaligned 0x218 descriptor", None);
    }
    let Some(raw) = read_arr::<DESC_218_BYTES>(desc as u64) else {
        return reject(0x218, out, "unreadable 0x218 descriptor", None);
    };
    let root_sig = u64_at(&raw, 0x00);
    let pkt_ptr = u64_at(&raw, 0x08);
    let pkt_len = u64_at(&raw, 0x10);
    let meta_ptr = u64_at(&raw, 0x18);
    let meta_len = u64_at(&raw, 0x20);
    let prog_ptr = u64_at(&raw, 0x28);
    let prog_len = u64_at(&raw, 0x30);
    let smeta_ptr = u64_at(&raw, 0x38);
    let smeta_len = u64_at(&raw, 0x40);

    if probe_ptr(root_sig, 8).is_none() {
        return reject(0x218, out, "invalid root signature pointer", None);
    }
    if probe_range(pkt_ptr, pkt_len, 4, MAX_PACKET_BYTES).is_none() || pkt_len < 0x1c {
        return reject(0x218, out, "invalid compute register packet", None);
    }
    if probe_range(meta_ptr, meta_len, 4, MAX_META_BYTES).is_none() || meta_len < 0x14 {
        return reject(0x218, out, "invalid compute metadata", None);
    }
    if probe_range(smeta_ptr, smeta_len, 4, MAX_STAGE_META_BYTES).is_none() {
        return reject(0x218, out, "invalid compute stage metadata", None);
    }
    let Some(pid) = read_program_id_at(prog_ptr, prog_len) else {
        return reject(0x218, out, "invalid or missing compute program_id header", None);
    };

    let cs = {
        let mut guard = cat.lock().unwrap_or_else(|e| e.into_inner());
        guard.resolve(&pid, "compute")
    };
    let Some(cs) = cs else {
        return reject(
            0x218,
            out,
            "compute shader container not found for program_id",
            Some(&hex_prefix(&pid)),
        );
    };

    let detail = if trace_enabled() {
        format!("compute:{}:{}", cs.hash, hex_prefix(&pid))
    } else {
        String::new()
    };
    let origin = Origin {
        slot: "0x218",
        detail,
        state_note: String::new(),
        sample_fallback: false,
        console_topo: None,
    };
    let hr = hand_out_with_origin(vec![cs], None, Some(origin), iid, out);
    if hr == S_OK {
        STATS[3].fetch_add(1, Ordering::Relaxed);
    } else {
        STATS[5].fetch_add(1, Ordering::Relaxed);
    }
    hr
}

/// D3D12.X slot `0x1c8` (device vtable 57): precompiled graphics/mesh pipeline.
pub(crate) extern "system" fn create_graphics(
    _: This,
    desc: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_graphics_with_catalog(desc, iid, out, catalog())
}

fn create_graphics_with_catalog(
    desc: *const u8,
    iid: *const Iid,
    out: *mut This,
    cat: &Mutex<ProgramCatalog>,
) -> HRESULT {
    zero_out(out);
    STATS[0].fetch_add(1, Ordering::Relaxed);
    if desc.is_null() || !(desc as usize).is_multiple_of(8) {
        return reject(0x1c8, out, "null or misaligned 0x1c8 descriptor", None);
    }
    let Some(raw) = read_arr::<DESC_1C8_BYTES>(desc as u64) else {
        return reject(0x1c8, out, "unreadable 0x1c8 descriptor", None);
    };

    let root_sig = u64_at(&raw, 0x00);
    let pkt_ptr = u64_at(&raw, 0x08);
    let pkt_len = u64_at(&raw, 0x10);
    let meta_ptr = u64_at(&raw, 0x18);
    let meta_len = u64_at(&raw, 0x20);

    if probe_ptr(root_sig, 8).is_none() {
        return reject(0x1c8, out, "invalid root signature pointer", None);
    }
    let Some(packet) = read_bytes(pkt_ptr, pkt_len, 4, 4, 0xf0, MAX_PACKET_BYTES) else {
        return reject(0x1c8, out, "invalid or truncated graphics packet", None);
    };
    let Some(meta) = read_bytes(meta_ptr, meta_len, 4, 1, 0x4c, MAX_META_BYTES) else {
        return reject(0x1c8, out, "invalid or truncated graphics metadata", None);
    };

    // Parse 7 hardware stage tuples at `[0x28..0x108]`:
    // 0: pixel (optional), 1: vertex, 2: mesh/geometry, 3..6: other.
    let mut stages = [(0u64, 0u64, 0u64, 0u64); 7];
    for (i, slot) in stages.iter_mut().enumerate() {
        let at = 0x28 + i * 32;
        *slot = (
            u64_at(&raw, at),
            u64_at(&raw, at + 8),
            u64_at(&raw, at + 16),
            u64_at(&raw, at + 24),
        );
        let (p, l, mp, ml) = *slot;
        if (p == 0) != (l == 0) {
            return reject(0x1c8, out, "mismatched stage program pointer/length", None);
        }
        if probe_range(mp, ml, 4, MAX_STAGE_META_BYTES).is_none() {
            return reject(0x1c8, out, "invalid stage metadata range", None);
        }
    }

    if stages[3..].iter().any(|&(p, _, _, _)| p != 0) {
        return reject(
            0x1c8,
            out,
            "unsupported pipeline stage (hull/domain/amplification)",
            None,
        );
    }

    let (ps_slot, vs_slot, ms_slot) = (stages[0], stages[1], stages[2]);
    let has_vs = vs_slot.0 != 0;
    let has_ms = ms_slot.0 != 0;
    if has_vs == has_ms {
        return reject(
            0x1c8,
            out,
            if has_vs {
                "both vertex and mesh/geometry stages populated"
            } else {
                "missing vertex/mesh primary shader stage"
            },
            None,
        );
    }

    let (first_slot, first_expected) = if has_vs {
        (vs_slot, "vertex")
    } else {
        (ms_slot, "mesh")
    };
    let Some(first_pid) = read_program_id_at(first_slot.0, first_slot.1) else {
        return reject(0x1c8, out, "invalid primary shader program_id", None);
    };
    let ps_pid = if ps_slot.0 != 0 {
        let Some(pid) = read_program_id_at(ps_slot.0, ps_slot.1) else {
            return reject(0x1c8, out, "invalid pixel shader program_id", None);
        };
        Some(pid)
    } else {
        None
    };

    let (first_shader, ps_shader) = {
        let mut guard = cat.lock().unwrap_or_else(|e| e.into_inner());
        let first = guard.resolve(&first_pid, first_expected);
        let ps = ps_pid.and_then(|pid| guard.resolve(&pid, "pixel"));
        (first, ps)
    };
    let Some(first_shader) = first_shader else {
        return reject(
            0x1c8,
            out,
            "primary shader container not found for program_id",
            Some(&hex_prefix(&first_pid)),
        );
    };
    if ps_pid.is_some() && ps_shader.is_none() {
        return reject(
            0x1c8,
            out,
            "pixel shader container not found for program_id",
            ps_pid.as_ref().map(hex_prefix).as_deref(),
        );
    }

    let mesh = first_expected == "mesh";
    let mut diag = GraphicsDiag::default();
    let Some(graphics) = decode_graphics_state_diag(&packet, &meta, mesh, Some(&mut diag)) else {
        return reject(
            0x1c8,
            out,
            "unrecognized or corrupt register packet / metadata",
            None,
        );
    };

    let mut shaders = vec![first_shader];
    if let Some(ps) = ps_shader {
        shaders.push(ps);
    }

    let detail = if trace_enabled() {
        let mut s = format!("{}:{}:{}", shaders[0].stage, shaders[0].hash, hex_prefix(&first_pid));
        if let (Some(ps), Some(pid)) = (shaders.get(1), ps_pid.as_ref()) {
            use std::fmt::Write;
            let _ = write!(s, "+pixel:{}:{}", ps.hash, hex_prefix(pid));
        }
        s
    } else {
        String::new()
    };
    let state_note = if trace_enabled() {
        format!(
            "topo={} nrt={} rt={:?} dsv={} samp={}x{}(raw={}) cull={} ccw={} depth={}/w{}/st{} wm0={:#x}",
            graphics.topology.0,
            graphics.targets.NumRenderTargets,
            graphics.targets.RTFormats[..graphics.targets.NumRenderTargets.min(8) as usize]
                .iter()
                .map(|f| f.0)
                .collect::<Vec<_>>(),
            graphics.depth_format.0,
            graphics.samples.Count,
            graphics.samples.Quality,
            diag.raw_sample_count,
            graphics.rasterizer.CullMode.0,
            graphics.rasterizer.FrontCounterClockwise.as_bool() as u8,
            graphics.depth.DepthEnable.as_bool() as u8,
            graphics.depth.DepthWriteMask.0,
            graphics.depth.StencilEnable.as_bool() as u8,
            graphics.blend.RenderTarget[0].RenderTargetWriteMask,
        )
    } else {
        String::new()
    };
    let origin = Origin {
        slot: "0x1c8",
        detail,
        state_note,
        sample_fallback: diag.sample_fallback,
        console_topo: diag.console_topo,
    };

    let hr = hand_out_with_origin(shaders, Some(Box::new(graphics)), Some(origin), iid, out);
    if hr == S_OK {
        STATS[2].fetch_add(1, Ordering::Relaxed);
    } else {
        STATS[4].fetch_add(1, Ordering::Relaxed);
    }
    hr
}

fn hex_prefix(pid: &[u8; 24]) -> String {
    pid[..8].iter().map(|b| format!("{b:02x}")).collect()
}

#[derive(Default)]
struct GraphicsDiag {
    raw_sample_count: u32,
    sample_fallback: bool,
    console_topo: Option<i32>,
}

fn decode_graphics_state_diag(
    packet: &[u8],
    meta: &[u8],
    mesh: bool,
    diag: Option<&mut GraphicsDiag>,
) -> Option<GraphicsState> {
    let kind = u32_at(packet, 4)?;
    let base = match kind {
        4 => 0x74,
        6 => 0xc8,
        _ => return None,
    };
    if packet.len() < base + 0x7c || meta.len() < 0x4c {
        return None;
    }

    let clip_cntl = u32_at(packet, base + 0x28)?;
    let mode_cntl = u32_at(packet, base + 0x2c)?;
    let clamp = f32::from_bits(u32_at(packet, base + 0x38)?);
    let slope = f32::from_bits(u32_at(packet, base + 0x3c)?) / 16.0;
    let bias = f32::from_bits(u32_at(packet, base + 0x40)?).round() as i32;
    let dc = u32_at(packet, base + 0x44)?;
    let sc = u32_at(packet, base + 0x48)?;
    let srm = u32_at(packet, base + 0x4c)?;
    let tmask = u32_at(packet, base + 0x58)?;

    let conserv = u32_at(packet, base + 0xac)
        .filter(|w| (w & 1) != 0)
        .map_or(
            D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF,
            |_| D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON,
        );

    let mut targets = D3D12_RT_FORMAT_ARRAY::default();
    for i in 0..8 {
        let raw_fmt = crate::resource::pc_format(u32::from(meta[0x10 + i]));
        targets.RTFormats[i] = DXGI_FORMAT(crate::resource::target_format(raw_fmt) as i32);
    }
    targets.NumRenderTargets = targets
        .RTFormats
        .iter()
        .rposition(|f| f.0 != 0)
        .map_or(0, |i| i + 1) as u32;

    let depth_format = DXGI_FORMAT(crate::resource::pc_format(u32::from(meta[0x24])) as i32);
    let topo_raw = i32::from(meta[0x26]);
    if !matches!(topo_raw, 1..=4 | 19 | 32) {
        return None;
    }
    let topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE(topo_raw);

    let sample_count = u32::from(meta[0x28]);
    let sample_fallback = ![1, 2, 4, 8, 16].contains(&sample_count);
    if let Some(d) = diag {
        d.raw_sample_count = sample_count;
        d.sample_fallback = sample_fallback;
        d.console_topo = matches!(topo_raw, 19 | 32).then_some(topo_raw);
    }
    let samples = if !sample_fallback {
        DXGI_SAMPLE_DESC {
            Count: sample_count,
            Quality: u32_at(meta, 0x2c)?,
        }
    } else {
        DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        }
    };

    let (names, inputs) = if mesh {
        (Vec::new(), Vec::new())
    } else {
        parse_input_layout(meta)?
    };

    let rasterizer = D3D12_RASTERIZER_DESC {
        FillMode: D3D12_FILL_MODE(if ((mode_cntl >> 5) & 7) == 1 { 2 } else { 3 }),
        CullMode: D3D12_CULL_MODE(match mode_cntl & 3 {
            1 => 2,
            2 => 3,
            _ => 1,
        }),
        FrontCounterClockwise: ((mode_cntl & 4) == 0).into(),
        DepthBias: bias,
        DepthBiasClamp: clamp,
        SlopeScaledDepthBias: slope,
        DepthClipEnable: ((clip_cntl & 0x0c00_0000) == 0).into(),
        MultisampleEnable: (samples.Count > 1).into(),
        AntialiasedLineEnable: false.into(),
        ForcedSampleCount: 0,
        ConservativeRaster: conserv,
    };

    let depth = decode_depth_stencil(dc, sc, srm);
    let blend = decode_blend(packet, base, tmask, targets.NumRenderTargets as usize)?;

    Some(GraphicsState {
        blend,
        sample_mask: u32::MAX,
        rasterizer,
        depth,
        depth_bounds: false,
        inputs,
        names,
        strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
        topology,
        targets,
        depth_format,
        samples,
    })
}

fn parse_input_layout(meta: &[u8]) -> Option<(Vec<CString>, Vec<D3D12_INPUT_ELEMENT_DESC>)> {
    let layout_bytes = u32_at(meta, 0x38)? as usize;
    let end = 0x4cusize.checked_add(layout_bytes)?;
    let layout = meta.get(0x4c..end)?;
    if layout.is_empty() {
        return Some((Vec::new(), Vec::new()));
    }
    let count = u32_at(layout, 0)? as usize;
    if count > MAX_INPUT_ELEMENTS {
        return None;
    }
    let mut at = 4usize;
    let mut parsed = Vec::with_capacity(count);
    for _ in 0..count {
        let name_len = u32_at(layout, at)? as usize;
        at += 4;
        if name_len == 0 || name_len > 128 {
            return None;
        }
        let raw_name = layout.get(at..at + name_len)?;
        at += name_len;
        let trimmed = raw_name.strip_suffix(&[0])?;
        let name = CString::new(trimmed).ok()?;
        let mut words = [0u32; 6];
        for (i, w) in words.iter_mut().enumerate() {
            *w = u32_at(layout, at + 4 * i)?;
        }
        at += 24;
        if words[4] > 1 {
            return None;
        }
        parsed.push((name, words));
    }
    let names: Vec<CString> = parsed.iter().map(|(n, _)| n.clone()).collect();
    let inputs: Vec<D3D12_INPUT_ELEMENT_DESC> = names
        .iter()
        .zip(&parsed)
        .map(|(name, (_, w))| D3D12_INPUT_ELEMENT_DESC {
            SemanticName: PCSTR(name.as_ptr().cast()),
            SemanticIndex: w[0],
            Format: DXGI_FORMAT(crate::resource::pc_format(w[1]) as i32),
            InputSlot: w[2],
            AlignedByteOffset: w[3],
            InputSlotClass: D3D12_INPUT_CLASSIFICATION(w[4] as i32),
            InstanceDataStepRate: w[5],
        })
        .collect();
    Some((names, inputs))
}

fn hw_cmp_func(v: u32) -> D3D12_COMPARISON_FUNC {
    D3D12_COMPARISON_FUNC(((v & 7) as i32) + 1)
}

fn hw_stencil_op(v: u32) -> D3D12_STENCIL_OP {
    let raw = match v & 15 {
        0 => 1,
        1 => 2,
        3 | 4 => 3,
        5 => 4,
        6 => 5,
        7 => 6,
        8 => 7,
        9 => 8,
        _ => 1,
    };
    D3D12_STENCIL_OP(raw)
}

fn stencil_face_writes(depth_on: bool, depth_func: i32, f: &D3D12_DEPTH_STENCILOP_DESC) -> bool {
    if (f.StencilFunc.0 == 1 || f.StencilPassOp.0 == 1)
        && (f.StencilFunc.0 == 8 || f.StencilFailOp.0 == 1)
    {
        f.StencilDepthFailOp.0 != 1 && depth_on && depth_func != 8
    } else {
        true
    }
}

fn decode_depth_stencil(dc: u32, sc: u32, srm: u32) -> D3D12_DEPTH_STENCIL_DESC {
    let stencil_on = (dc & 1) != 0;
    let depth_on = (dc & 2) != 0;
    let depth_write = depth_on && ((dc & 4) != 0);
    let depth_func = hw_cmp_func(dc >> 4);
    let off_face = D3D12_DEPTH_STENCILOP_DESC {
        StencilFailOp: D3D12_STENCIL_OP_KEEP,
        StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
        StencilPassOp: D3D12_STENCIL_OP_KEEP,
        StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
    };
    let (front, back, read_mask, write_mask) = if stencil_on {
        let front = D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: hw_stencil_op(sc),
            StencilDepthFailOp: hw_stencil_op(sc >> 8),
            StencilPassOp: hw_stencil_op(sc >> 4),
            StencilFunc: hw_cmp_func(dc >> 8),
        };
        let back = if ((dc >> 7) & 1) != 0 {
            D3D12_DEPTH_STENCILOP_DESC {
                StencilFailOp: hw_stencil_op(sc >> 12),
                StencilDepthFailOp: hw_stencil_op(sc >> 20),
                StencilPassOp: hw_stencil_op(sc >> 16),
                StencilFunc: hw_cmp_func(dc >> 20),
            }
        } else {
            front
        };
        let read_mask = ((srm >> 8) & 0xFF) as u8;
        let raw_write = ((srm >> 16) & 0xFF) as u8;
        let any_writes = raw_write != 0
            && (stencil_face_writes(depth_on, depth_func.0, &front)
                || stencil_face_writes(depth_on, depth_func.0, &back));
        (front, back, read_mask, if any_writes { raw_write } else { 0 })
    } else {
        let mut front = off_face;
        front.StencilFunc = hw_cmp_func(dc >> 8);
        let mut back = off_face;
        back.StencilFunc = if ((dc >> 7) & 1) != 0 {
            hw_cmp_func(dc >> 20)
        } else {
            front.StencilFunc
        };
        (front, back, 0xFF, 0)
    };

    D3D12_DEPTH_STENCIL_DESC {
        DepthEnable: depth_on.into(),
        DepthWriteMask: D3D12_DEPTH_WRITE_MASK(i32::from(depth_write)),
        DepthFunc: depth_func,
        StencilEnable: stencil_on.into(),
        StencilReadMask: read_mask,
        StencilWriteMask: write_mask,
        FrontFace: front,
        BackFace: back,
    }
}

fn hw_blend_factor(v: u32) -> Option<i32> {
    match v & 31 {
        x @ 0..=10 => Some(x as i32 + 1),
        x @ 13..=20 => Some(x as i32 + 1),
        _ => None,
    }
}

fn alpha_twin(factor: i32) -> i32 {
    match factor {
        3 => 5,
        4 => 6,
        9 => 7,
        10 => 8,
        16 => 18,
        17 => 19,
        _ => factor,
    }
}

fn hw_blend_op(v: u32) -> Option<i32> {
    match v & 7 {
        0 => Some(1),
        1 => Some(2),
        4 => Some(3),
        2 => Some(4),
        3 => Some(5),
        _ => None,
    }
}

fn rt_blend_eq(a: &D3D12_RENDER_TARGET_BLEND_DESC, b: &D3D12_RENDER_TARGET_BLEND_DESC) -> bool {
    a.BlendEnable.0 == b.BlendEnable.0
        && a.LogicOpEnable.0 == b.LogicOpEnable.0
        && a.SrcBlend.0 == b.SrcBlend.0
        && a.DestBlend.0 == b.DestBlend.0
        && a.BlendOp.0 == b.BlendOp.0
        && a.SrcBlendAlpha.0 == b.SrcBlendAlpha.0
        && a.DestBlendAlpha.0 == b.DestBlendAlpha.0
        && a.BlendOpAlpha.0 == b.BlendOpAlpha.0
        && a.LogicOp.0 == b.LogicOp.0
        && a.RenderTargetWriteMask == b.RenderTargetWriteMask
}

fn decode_blend(packet: &[u8], base: usize, tmask: u32, num_rt: usize) -> Option<D3D12_BLEND_DESC> {
    let mut rt = [D3D12_RENDER_TARGET_BLEND_DESC::default(); 8];
    for (i, dst) in rt.iter_mut().enumerate() {
        let ctrl = u32_at(packet, base + 0x5c + 4 * i)?;
        let write_mask = if i < num_rt {
            ((tmask >> (4 * i)) & 0xF) as u8
        } else {
            0x0F
        };
        if i >= num_rt || ((ctrl >> 30) & 1) == 0 {
            *dst = D3D12_RENDER_TARGET_BLEND_DESC {
                BlendEnable: false.into(),
                LogicOpEnable: false.into(),
                SrcBlend: D3D12_BLEND_ONE,
                DestBlend: D3D12_BLEND_ZERO,
                BlendOp: D3D12_BLEND_OP_ADD,
                SrcBlendAlpha: D3D12_BLEND_ONE,
                DestBlendAlpha: D3D12_BLEND_ZERO,
                BlendOpAlpha: D3D12_BLEND_OP_ADD,
                LogicOp: D3D12_LOGIC_OP_NOOP,
                RenderTargetWriteMask: write_mask,
            };
        } else {
            let src = hw_blend_factor(ctrl)?;
            let op = hw_blend_op(ctrl >> 5)?;
            let dest = hw_blend_factor(ctrl >> 8)?;
            let (src_a, op_a, dest_a) = if ((ctrl >> 29) & 1) != 0 {
                (
                    hw_blend_factor(ctrl >> 16)?,
                    hw_blend_op(ctrl >> 21)?,
                    hw_blend_factor(ctrl >> 24)?,
                )
            } else {
                (src, op, dest)
            };
            *dst = D3D12_RENDER_TARGET_BLEND_DESC {
                BlendEnable: true.into(),
                LogicOpEnable: false.into(),
                SrcBlend: D3D12_BLEND(src),
                DestBlend: D3D12_BLEND(dest),
                BlendOp: D3D12_BLEND_OP(op),
                SrcBlendAlpha: D3D12_BLEND(alpha_twin(src_a)),
                DestBlendAlpha: D3D12_BLEND(alpha_twin(dest_a)),
                BlendOpAlpha: D3D12_BLEND_OP(op_a),
                LogicOp: D3D12_LOGIC_OP_NOOP,
                RenderTargetWriteMask: write_mask,
            };
        }
    }
    let active = num_rt.min(8);
    let independent = (1..active).any(|i| !rt_blend_eq(&rt[i], &rt[0]));
    Some(D3D12_BLEND_DESC {
        AlphaToCoverageEnable: false.into(),
        IndependentBlendEnable: independent.into(),
        RenderTarget: rt,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::tests::{
        pipeline_graphics_for_test, pipeline_stages_for_test, test_dxbc_with_native_id,
    };

    #[test]
    fn precompiled_flag_defaults_on_and_disables_with_zero() {
        use std::ffi::OsStr;
        assert!(parse_enabled(None));
        assert!(parse_enabled(Some(OsStr::new("1"))));
        assert!(parse_enabled(Some(OsStr::new(""))));
        assert!(!parse_enabled(Some(OsStr::new("0"))));
        assert_eq!(
            parse_mode(None, None, None),
            Mode {
                graphics: true,
                compute: true
            }
        );
        assert_eq!(
            parse_mode(Some(OsStr::new("0")), None, None),
            Mode {
                graphics: false,
                compute: false
            }
        );
        assert_eq!(
            parse_mode(Some(OsStr::new("graphics")), None, None),
            Mode {
                graphics: true,
                compute: false
            }
        );
        assert_eq!(
            parse_mode(Some(OsStr::new("compute")), None, None),
            Mode {
                graphics: false,
                compute: true
            }
        );
        assert_eq!(
            parse_mode(
                Some(OsStr::new("1")),
                Some(OsStr::new("1")),
                Some(OsStr::new("0"))
            ),
            Mode {
                graphics: true,
                compute: false
            }
        );
        assert_eq!(
            parse_mode(
                Some(OsStr::new("0")),
                Some(OsStr::new("0")),
                Some(OsStr::new("1"))
            ),
            Mode {
                graphics: false,
                compute: true
            }
        );
    }

    #[test]
    fn precompiled_compute_0x218_decodes_valid_and_rejects_bad() {
        let dir = tempfile::tempdir().unwrap();
        let pid = [
            0x00, 0x00, 0x80, 0xD5, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x00, 0x00,
            0x80, 0xD5, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88,
        ];
        let mut code = vec![0u8; 64];
        code[..24].copy_from_slice(&pid);
        let container = test_dxbc_with_native_id(victory_shader::HwStage::Cs, &code);
        let hash = *blake3::hash(&container).as_bytes();
        let mut ks = vec![5u8];
        ks.extend_from_slice(&hash);
        ks.extend_from_slice(&(container.len() as u32).to_le_bytes());
        ks.extend_from_slice(&container);
        let ks_path = dir.path().join(KNOWN_SHADERS_FILE);
        std::fs::write(&ks_path, &ks).unwrap();

        let cat = Mutex::new(ProgramCatalog::new(Some(ks_path)));
        let dummy_root = [0x1234_5678_9ABC_DEF0u64; 2];
        let pkt = [0u32; 7];
        let meta = [0u32; 5];
        let smeta = [0u32; 4];

        let mut raw = [0u64; 9];
        raw[0] = dummy_root.as_ptr() as u64;
        raw[1] = pkt.as_ptr() as u64;
        raw[2] = std::mem::size_of_val(&pkt) as u64;
        raw[3] = meta.as_ptr() as u64;
        raw[4] = std::mem::size_of_val(&meta) as u64;
        raw[5] = code.as_ptr() as u64;
        raw[6] = code.len() as u64;
        raw[7] = smeta.as_ptr() as u64;
        raw[8] = std::mem::size_of_val(&smeta) as u64;

        let mut out: This = 1usize as This;
        let hr = create_compute_with_catalog(
            raw.as_ptr().cast(),
            &crate::pipeline::PIPELINE_IIDS[0],
            &mut out,
            &cat,
        );
        assert_eq!(hr, S_OK, "valid 0x218 must succeed: {hr:#x}");
        assert!(!out.is_null());
        crate::object::release(out);

        // Reject null, missing program_id, truncated code.
        let before = telemetry_snapshot();
        let mut out_bad: This = 1usize as This;
        assert_eq!(
            create_compute_with_catalog(
                std::ptr::null(),
                &crate::pipeline::PIPELINE_IIDS[0],
                &mut out_bad,
                &cat,
            ),
            E_NOTIMPL
        );
        assert!(out_bad.is_null());

        let mut bad_code = code.clone();
        bad_code[15] = 0x00; // corrupt v_nop marker
        raw[5] = bad_code.as_ptr() as u64;
        let mut out_bad2: This = 1usize as This;
        assert_eq!(
            create_compute_with_catalog(
                raw.as_ptr().cast(),
                &crate::pipeline::PIPELINE_IIDS[0],
                &mut out_bad2,
                &cat,
            ),
            E_NOTIMPL
        );
        assert!(out_bad2.is_null());

        // Valid v_nop but missing in catalog -> E_NOTIMPL.
        let mut miss_code = code.clone();
        miss_code[5] ^= 0xFF;
        raw[5] = miss_code.as_ptr() as u64;
        let mut out_miss: This = 1usize as This;
        assert_eq!(
            create_compute_with_catalog(
                raw.as_ptr().cast(),
                &crate::pipeline::PIPELINE_IIDS[0],
                &mut out_miss,
                &cat,
            ),
            E_NOTIMPL
        );
        assert!(out_miss.is_null());

        let after = telemetry_snapshot();
        assert!(after[1] >= before[1] + 3);
        assert!(after[5] >= before[5] + 3);
    }

    #[test]
    fn precompiled_graphics_0x1c8_decodes_vs_and_ms_and_rejects_bad() {
        let cat = Mutex::new(ProgramCatalog::new(None));
        let make_pid = |seed: u8| -> Vec<u8> {
            let mut code = vec![seed; 64];
            code[0..4].copy_from_slice(&[0x00, 0x00, 0x80, 0xD5]);
            code[12..16].copy_from_slice(&[0x00, 0x00, 0x80, 0xD5]);
            code
        };
        let vs_code = make_pid(0x11);
        let ps_code = make_pid(0x22);
        let ms_code = make_pid(0x33);

        {
            let mut guard = cat.lock().unwrap();
            guard.register_live_shader(super::super::shader(
                "vertex",
                &test_dxbc_with_native_id(victory_shader::HwStage::Vs, &vs_code),
            ));
            guard.register_live_shader(super::super::shader(
                "pixel",
                &test_dxbc_with_native_id(victory_shader::HwStage::Ps, &ps_code),
            ));
            guard.register_live_shader(super::super::shader(
                "mesh",
                &test_dxbc_with_native_id(victory_shader::HwStage::Ms, &ms_code),
            ));
        }

        let dummy_root = [0x1111_2222_3333_4444u64; 2];
        // VS+PS graphics packet (`kind = 4`, `base = 0x74`, len = 0x184)
        let mut vs_pkt = vec![0u8; 0x184];
        vs_pkt[4..8].copy_from_slice(&4u32.to_le_bytes());
        vs_pkt[0x74 + 0x28..0x74 + 0x2c].copy_from_slice(&0x0008_0000u32.to_le_bytes()); // DepthClip = 1
        vs_pkt[0x74 + 0x2c..0x74 + 0x30].copy_from_slice(&0x0020_1a46u32.to_le_bytes()); // CULL_BACK(2->3) + CW(bit 2)
        vs_pkt[0x74 + 0x3c..0x74 + 0x40].copy_from_slice(&(16.0f32).to_bits().to_le_bytes()); // slope = 1.0
        vs_pkt[0x74 + 0x40..0x74 + 0x44].copy_from_slice(&(2.0f32).to_bits().to_le_bytes()); // bias = 2
        vs_pkt[0x74 + 0x44..0x74 + 0x48].copy_from_slice(&0x0020_0247u32.to_le_bytes()); // Z on, ZWrite on, Stencil on, ALWAYS(7+1=8)
        vs_pkt[0x74 + 0x58..0x74 + 0x5c].copy_from_slice(&0x0000_000Fu32.to_le_bytes());
        vs_pkt[0x74 + 0x5c..0x74 + 0x60].copy_from_slice(&(1u32 << 30 | 4 | (5 << 8)).to_le_bytes()); // src alpha, inv src alpha, add
        vs_pkt[0x74 + 0xac..0x74 + 0xb0].copy_from_slice(&0x00e0_0441u32.to_le_bytes()); // conserv = ON

        // Metadata with 1 RT (`28` R8G8B8A8_UNORM), D32_FLOAT (`40`), TRIANGLE (`3`), 1 sample, 1 input element (`POSITION`)
        let mut meta = vec![0u8; 0x4c];
        meta[0x10] = 28;
        meta[0x24] = 40;
        meta[0x26] = 3;
        meta[0x28] = 1;
        let mut layout = 1u32.to_le_bytes().to_vec();
        layout.extend_from_slice(&(9u32).to_le_bytes());
        layout.extend_from_slice(b"POSITION\0");
        for w in [0u32, 6, 0, 0, 0, 0] {
            layout.extend_from_slice(&w.to_le_bytes());
        }
        meta[0x38..0x3c].copy_from_slice(&(layout.len() as u32).to_le_bytes());
        meta.extend_from_slice(&layout);

        let smeta = [0u32; 8];
        let mut raw = [0u64; 33];
        raw[0] = dummy_root.as_ptr() as u64;
        raw[1] = vs_pkt.as_ptr() as u64;
        raw[2] = vs_pkt.len() as u64;
        raw[3] = meta.as_ptr() as u64;
        raw[4] = meta.len() as u64;
        // Stage 0 = PS
        raw[5] = ps_code.as_ptr() as u64;
        raw[6] = ps_code.len() as u64;
        raw[7] = smeta.as_ptr() as u64;
        raw[8] = std::mem::size_of_val(&smeta) as u64;
        // Stage 1 = VS
        raw[9] = vs_code.as_ptr() as u64;
        raw[10] = vs_code.len() as u64;

        let mut out: This = std::ptr::null();
        let hr = create_graphics_with_catalog(
            raw.as_ptr().cast(),
            &crate::pipeline::PIPELINE_IIDS[0],
            &mut out,
            &cat,
        );
        assert_eq!(hr, S_OK, "VS+PS 0x1c8 must succeed: {hr:#x}");
        assert!(!out.is_null());
        let g = pipeline_graphics_for_test(out).expect("graphics state");
        assert_eq!(g.targets.NumRenderTargets, 1);
        assert_eq!(g.targets.RTFormats[0], DXGI_FORMAT_R8G8B8A8_UNORM);
        assert_eq!(g.depth_format, DXGI_FORMAT_D32_FLOAT);
        assert_eq!(g.rasterizer.CullMode, D3D12_CULL_MODE_BACK);
        assert!(!g.rasterizer.FrontCounterClockwise.as_bool());
        assert_eq!(g.rasterizer.DepthBias, 2);
        assert!((g.rasterizer.SlopeScaledDepthBias - 1.0).abs() < 1e-4);
        assert_eq!(
            g.rasterizer.ConservativeRaster,
            D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON
        );
        assert!(g.depth.DepthEnable.as_bool());
        assert!(g.depth.StencilEnable.as_bool());
        assert!(g.blend.RenderTarget[0].BlendEnable.as_bool());
        assert_eq!(g.blend.RenderTarget[0].SrcBlend, D3D12_BLEND_SRC_ALPHA);
        assert_eq!(g.inputs.len(), 1);
        crate::object::release(out);

        let mut reg_pkt = vec![0u8; 0x184];
        reg_pkt[4..8].copy_from_slice(&4u32.to_le_bytes());
        reg_pkt[0x74 + 0x44..0x74 + 0x48].copy_from_slice(&0x0050_0590u32.to_le_bytes());
        reg_pkt[0x74 + 0x58..0x74 + 0x5c].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        let active_blend = (1u32 << 30) | 4 | (5 << 8);
        for i in 0..8 {
            reg_pkt[0x74 + 0x5c + 4 * i..0x74 + 0x60 + 4 * i]
                .copy_from_slice(&active_blend.to_le_bytes());
        }
        let mut reg_meta = vec![0u8; 0x4c];
        reg_meta[0x10] = 28;
        reg_meta[0x24] = 118;
        reg_meta[0x26] = 3;
        reg_meta[0x28] = 1;
        let mut reg_layout = 1u32.to_le_bytes().to_vec();
        reg_layout.extend_from_slice(&9u32.to_le_bytes());
        reg_layout.extend_from_slice(b"POSITION\0");
        for w in [0u32, 118, 0, 0, 0, 0] {
            reg_layout.extend_from_slice(&w.to_le_bytes());
        }
        reg_meta[0x38..0x3c].copy_from_slice(&(reg_layout.len() as u32).to_le_bytes());
        reg_meta.extend_from_slice(&reg_layout);

        raw[1] = reg_pkt.as_ptr() as u64;
        raw[2] = reg_pkt.len() as u64;
        raw[3] = reg_meta.as_ptr() as u64;
        raw[4] = reg_meta.len() as u64;
        let mut out_reg: This = std::ptr::null();
        let hr_reg = create_graphics_with_catalog(
            raw.as_ptr().cast(),
            &crate::pipeline::PIPELINE_IIDS[0],
            &mut out_reg,
            &cat,
        );
        assert_eq!(hr_reg, S_OK, "regression 0x1c8 must succeed: {hr_reg:#x}");
        let gr = pipeline_graphics_for_test(out_reg).expect("regression graphics state");
        assert_eq!(gr.depth_format, DXGI_FORMAT_D24_UNORM_S8_UINT);
        assert_eq!(gr.inputs[0].Format, DXGI_FORMAT_D24_UNORM_S8_UINT);
        assert!(!gr.depth.StencilEnable.as_bool());
        assert_eq!(gr.depth.StencilWriteMask, 0);
        assert_eq!(gr.depth.StencilReadMask, 0xFF);
        assert_eq!(
            gr.depth.FrontFace.StencilFunc,
            D3D12_COMPARISON_FUNC_NOT_EQUAL
        );
        assert_eq!(gr.depth.BackFace.StencilFunc, D3D12_COMPARISON_FUNC_NOT_EQUAL);
        assert!(!gr.blend.IndependentBlendEnable.as_bool());
        assert!(gr.blend.RenderTarget[0].BlendEnable.as_bool());
        for i in 1..8 {
            assert!(!gr.blend.RenderTarget[i].BlendEnable.as_bool());
            assert_eq!(gr.blend.RenderTarget[i].SrcBlend, D3D12_BLEND_ONE);
            assert_eq!(gr.blend.RenderTarget[i].DestBlend, D3D12_BLEND_ZERO);
            assert_eq!(gr.blend.RenderTarget[i].RenderTargetWriteMask, 0x0F);
        }
        crate::object::release(out_reg);

        // Mesh-only (`kind = 6`, `base = 0xc8`, len = 0x200, no PS, no inputs)
        let mut ms_pkt = vec![0u8; 0x200];
        ms_pkt[4..8].copy_from_slice(&6u32.to_le_bytes());
        ms_pkt[0xc8 + 0x28..0xc8 + 0x2c].copy_from_slice(&0x0008_0000u32.to_le_bytes());
        ms_pkt[0xc8 + 0x2c..0xc8 + 0x30].copy_from_slice(&0x0020_1a40u32.to_le_bytes());
        ms_pkt[0xc8 + 0x44..0xc8 + 0x48].copy_from_slice(&0x0020_0242u32.to_le_bytes());
        ms_pkt[0xc8 + 0x5c..0xc8 + 0x60].copy_from_slice(&0x8000_0000u32.to_le_bytes());

        let mut ms_meta = [0u8; 0x50];
        ms_meta[0x24] = 40;
        ms_meta[0x26] = 3;
        ms_meta[0x28] = 1;
        ms_meta[0x38..0x3c].copy_from_slice(&4u32.to_le_bytes());

        let mut raw_ms = [0u64; 33];
        raw_ms[0] = dummy_root.as_ptr() as u64;
        raw_ms[1] = ms_pkt.as_ptr() as u64;
        raw_ms[2] = ms_pkt.len() as u64;
        raw_ms[3] = ms_meta.as_ptr() as u64;
        raw_ms[4] = ms_meta.len() as u64;
        // Stage 2 = MS, Stage 0 & 1 = empty
        raw_ms[13] = ms_code.as_ptr() as u64;
        raw_ms[14] = ms_code.len() as u64;

        let mut out_ms: This = std::ptr::null();
        let hr_ms = create_graphics_with_catalog(
            raw_ms.as_ptr().cast(),
            &crate::pipeline::PIPELINE_IIDS[0],
            &mut out_ms,
            &cat,
        );
        assert_eq!(hr_ms, S_OK, "mesh-only 0x1c8 must succeed: {hr_ms:#x}");
        assert_eq!(pipeline_stages_for_test(out_ms), vec!["mesh"]);
        crate::object::release(out_ms);

        // Reject truncated packet, unsupported stage 3, and misaligned desc.
        raw_ms[2] = 32;
        let mut out_bad: This = 1usize as This;
        assert_eq!(
            create_graphics_with_catalog(
                raw_ms.as_ptr().cast(),
                &crate::pipeline::PIPELINE_IIDS[0],
                &mut out_bad,
                &cat,
            ),
            E_NOTIMPL
        );
        assert!(out_bad.is_null());

        raw[17] = ms_code.as_ptr() as u64; // stage 3 non-zero
        raw[18] = ms_code.len() as u64;
        let mut out_bad2: This = 1usize as This;
        assert_eq!(
            create_graphics_with_catalog(
                raw.as_ptr().cast(),
                &crate::pipeline::PIPELINE_IIDS[0],
                &mut out_bad2,
                &cat,
            ),
            E_NOTIMPL
        );
        assert!(out_bad2.is_null());
    }

    #[test]
    fn sync_known_shaders_creates_merges_and_skips_duplicates() {
        let dir = tempfile::tempdir().unwrap();
        let pid_a = [
            0x00, 0x00, 0x80, 0xD5, 0xAA, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x00, 0x00,
            0x80, 0xD5, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80,
        ];
        let pid_b = [
            0x00, 0x00, 0x80, 0xD5, 0xBB, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x00, 0x00,
            0x80, 0xD5, 0x11, 0x21, 0x31, 0x41, 0x51, 0x61, 0x71, 0x81,
        ];
        let mut code_a = vec![0u8; 64];
        code_a[..24].copy_from_slice(&pid_a);
        let mut code_b = vec![0u8; 64];
        code_b[..24].copy_from_slice(&pid_b);

        let cs_container = test_dxbc_with_native_id(victory_shader::HwStage::Cs, &code_a);
        let ms_container = test_dxbc_with_native_id(victory_shader::HwStage::Ms, &code_b);
        let cs_hash = *blake3::hash(&cs_container).as_bytes();
        let ms_hash = *blake3::hash(&ms_container).as_bytes();

        // 1. Fresh creation with one shader.
        let added1 =
            sync_known_shaders_in(dir.path(), &[("compute", cs_hash, cs_container.as_slice())])
                .unwrap();
        assert_eq!(added1, 1);

        // 2. Re-running with the same shader is a zero-write no-op.
        let added_dup =
            sync_known_shaders_in(dir.path(), &[("compute", cs_hash, cs_container.as_slice())])
                .unwrap();
        assert_eq!(added_dup, 0);

        // 3. Merging an incomplete catalog appends only the missing shader and strips any trailing garbage.
        let ks_path = dir.path().join(KNOWN_SHADERS_FILE);
        {
            let mut f = std::fs::OpenOptions::new()
                .append(true)
                .open(&ks_path)
                .unwrap();
            f.write_all(&[0xFF, 0xAA, 0xBB]).unwrap();
        }
        let added2 = sync_known_shaders_in(
            dir.path(),
            &[
                ("compute", cs_hash, cs_container.as_slice()),
                ("mesh", ms_hash, ms_container.as_slice()),
            ],
        )
        .unwrap();
        assert_eq!(added2, 1);

        // 4. Both program_ids resolve cleanly with their expected stages.
        let mut cat = ProgramCatalog::new(Some(ks_path));
        assert!(cat.resolve(&pid_a, "compute").is_some());
        assert!(cat.resolve(&pid_b, "mesh").is_some());
        assert!(cat.resolve(&pid_b, "vertex").is_none());
    }
}
