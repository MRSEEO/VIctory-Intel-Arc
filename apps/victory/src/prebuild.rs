//! The pipeline pre-build (`victory translate --cache --pipelines`): every
//! pipeline of the title's shader pack made ahead of a run into the shader
//! cache and host pipeline library the run reads (`<cache>/shaders`,
//! `<cache>/pipelines`), so that a run compiles nothing the pack lists.
//! Ported from upstream 9c58a1c onto this tree's pipeline library.
//!
//! Each pack record becomes the creation stream the engine would hand the
//! device (`victory_game::pipelines`), which goes through the run's own
//! code (`victory_gpu::pipeline::Prebuild`): the host pipeline gets the
//! name a run gives it. Run it with the same executable and the same
//! translation switches as the game: the shader cache is keyed by both.
//!
//! - `VICTORY_SKIP_PIPELINES` (and the built-in list) is honoured as in a run.
//! - Resumable: the library is saved every [`SAVE_EVERY`] pipelines made
//!   (and every minute), and the keys it then holds are listed in
//!   `prebuilt-pipelines.txt` beside it (valid while the library file is
//!   at least the size on its first line: a run only adds to it); a next
//!   pre-build skips those.
//! - After each save the library is opened again from its file: a library
//!   holds every pipeline stored into it, and the host driver died after
//!   about 1,900 of them in one process (`amdxc64.dll`, RX 9070 XT).
//! - Each pipeline is printed (and flushed) before its host pipeline is
//!   made: if the host driver dies, the last lines name the culprit's shader
//!   hashes, for `VICTORY_SKIP_PIPELINES` (`--jobs 1` makes it the last one).
//! - The pipelines being made are also listed in `prebuild-inflight.txt`:
//!   after a crash, the next pre-build makes those first, one at a time; one
//!   that was made alone when the driver died goes to `prebuild-crashed.txt`
//!   and is skipped from then on. Running the pre-build again until it ends
//!   goes past every pipeline that kills the driver.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, RwLock};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use anyhow::Result;
use victory_game::pipelines::{self, Named, Unnamed};
use victory_game::{sgd5, shaderpack};
use victory_gpu::pipeline::{self, Prebuild};
use victory_shader::{Container, FourCC, HwStage, native_programs};

use crate::shader::{MAX_FILE, Source, sources};

/// Where a native program's container is: file, source, and its stage.
type Found = (usize, usize, HwStage);

/// One pipeline to make: a graphics or compute record of the pack.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Job {
    Compute(usize),
    Graphics(usize),
}

const LIBRARY_FILE: &str = "host-pipelines.bin";
const LIST_FILE: &str = "prebuilt-pipelines.txt";
/// The keys being made (left behind by a crash).
const INFLIGHT_FILE: &str = "prebuild-inflight.txt";
/// The keys the host driver died on, made alone: skipped.
const CRASHED_FILE: &str = "prebuild-crashed.txt";
/// The keys known to hang or crash Intel IGC (`key reason...`, one per line).
const BAD_FILE: &str = "warm-bad.txt";
/// Default per-pipeline IGC compilation hang timeout in seconds (0 disables).
const DEFAULT_IGC_TIMEOUT_S: u64 = 90;
/// Exit code when the IGC hang watchdog records a hung pipeline into `warm-bad.txt`.
const WATCHDOG_EXIT_CODE: i32 = 3;
/// Pipelines made between two saves of the library, at most.
const SAVE_EVERY: usize = 200;

pub fn run(
    paths: Vec<PathBuf>,
    jobs: Option<usize>,
    early_only: bool,
    shard: Option<String>,
) -> Result<()> {
    let shard = match shard.as_deref() {
        Some(spec) => Some(parse_shard(spec)?),
        None => None,
    };
    let shard_label = shard.map_or_else(String::new, |(i, n)| format!("[shard {i}/{n}] "));
    let list_file = shard.map_or_else(|| LIST_FILE.to_owned(), |(i, _)| format!("prebuilt-pipelines-s{i}.txt"));
    let inflight_file = shard.map_or_else(|| INFLIGHT_FILE.to_owned(), |(i, _)| format!("prebuild-inflight-s{i}.txt"));
    let paths = crate::default_paths(paths)?;
    let threads = jobs.unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()));
    let started = Instant::now();
    let cfg = victory_core::Config::load()?;
    let shaders_dir = cfg.cache_subdir("shaders")?;
    let dir = shaders_dir.with_file_name("pipelines");
    // As a run: translations in `shaders`, the library & Intel blobs in `pipelines`.
    victory_gpu::pipeline::set_prebuild_mode(true);
    victory_hle::modules::d3d12x::use_shader_cache(shaders_dir);
    println!("cache        {}", dir.display());
    let files: Vec<(PathBuf, Vec<u8>)> = paths
        .iter()
        .flat_map(|root| walkdir::WalkDir::new(root).into_iter().filter_map(Result::ok))
        .filter(|e| e.file_type().is_file() && e.metadata().is_ok_and(|m| m.len() <= MAX_FILE))
        .filter_map(|e| Some((e.path().to_owned(), std::fs::read(e.path()).ok()?)))
        .filter(|(_, d)| d.starts_with(shaderpack::MAGIC) || !sources(d).is_empty())
        .collect();
    let found = (files.iter())
        .filter(|(_, d)| d.starts_with(shaderpack::MAGIC) || sgd5::is_sgd5(d))
        .find_map(|(p, d)| Some((p, shaderpack::find(d)?)));
    let Some((pack_path, pack)) = found else {
        println!("pipelines    no shader pack among the files: nothing to pre-build");
        return Ok(());
    };
    let pack = shaderpack::Pack::parse(&pack).map_err(anyhow::Error::msg)?;
    let graphics: Vec<shaderpack::Graphics> = pack.graphics().collect();
    let compute: Vec<shaderpack::Compute> = pack.compute().collect();

    // Every container by the hash instructions its native program starts
    // with, which the pack's programs start with too.
    let sources: Vec<Vec<Source>> = files.iter().map(|(_, d)| sources(d)).collect();
    let collect_catalog = shard.is_none_or(|(i, _)| i == 0);
    let programs: Mutex<HashMap<[u8; 24], Found>> = Mutex::new(HashMap::new());
    let catalog: Mutex<Vec<(&'static str, [u8; 32], Vec<u8>)>> = Mutex::new(Vec::new());
    for (f, list) in sources.iter().enumerate() {
        let next = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..threads.min(list.len()) {
                s.spawn(|| {
                    let mut local_cat = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(source) = list.get(i) else { break };
                        let Some(bytes) = source.bytes() else { continue };
                        let pids = program_ids(&bytes);
                        if collect_catalog
                            && let Some(trimmed) = trimmed_container_bytes(&bytes)
                            && let Some(stage_name) = container_stage_name(trimmed, &pids)
                        {
                            let hash = *blake3::hash(trimmed).as_bytes();
                            local_cat.push((stage_name, hash, trimmed.to_vec()));
                        }
                        for (id, stage) in pids {
                            lock(&programs).entry(id).or_insert((f, i, stage));
                        }
                    }
                    if !local_cat.is_empty() {
                        lock(&catalog).extend(local_cat);
                    }
                });
            }
        });
    }
    if collect_catalog {
        let catalog = catalog.into_inner().unwrap_or_else(|e| e.into_inner());
        if !catalog.is_empty() {
            match pipeline::sync_known_shaders(&dir, &catalog) {
                Ok(added) if added > 0 => {
                    println!(
                        "{shard_label}known-shaders +{added} containers indexed ({} scanned)",
                        catalog.len()
                    );
                }
                Ok(_) => {}
                Err(e) => {
                    eprintln!("{shard_label}warning: failed to update known-shaders.bin: {e}");
                }
            }
        }
    }
    let programs = programs.into_inner().unwrap_or_else(|e| e.into_inner());
    let databases: Vec<sgd5::Database> = files.iter().flat_map(|(_, d)| sgd5::databases(d)).collect();
    let named = Named::find(&pack, &databases);
    eprintln!(
        "{}: shader pack, {} graphics and {} compute pipelines; states named: {} depth-stencil, {} rasteriser, {} blend",
        pack_path.display(),
        graphics.len(),
        compute.len(),
        named.depth.len(),
        named.raster.len(),
        named.blend.len(),
    );

    let container = |code: &[u8]| -> Option<(Vec<u8>, HwStage)> {
        let &(f, i, stage) = programs.get(&shaderpack::program_id(code)?)?;
        let bytes = sources[f][i].bytes()?;
        // As the title passes it: the container's own size.
        let size = u32::from_le_bytes(bytes.get(0x18..0x1c)?.try_into().ok()?) as usize;
        Some((bytes.get(..size)?.to_vec(), stage))
    };
    // A job's pipeline, or why it has none. The stream points into
    // `first`/`pixel`, which the closure's caller keeps alive through `f`.
    let with = |job: Job, f: &mut dyn FnMut(Result<&Prebuild, String>)| {
        let g = match job {
            Job::Graphics(i) => &graphics[i],
            Job::Compute(i) => {
                return match container(compute[i].stage.program) {
                    Some((cs, _)) => f(Ok(&Prebuild::compute(&cs))),
                    None => f(Err("shader not found".into())),
                };
            }
        };
        let [ps, vs, gs, ..] = g.stages;
        if g.stages[3..].iter().any(Option::is_some) {
            return f(Err("stages other than vertex, mesh and pixel".into()));
        }
        let Some((first, stage)) = vs.or(gs).and_then(|s| container(s.program)) else {
            return f(Err("shader not found".into()));
        };
        let pixel = match ps {
            Some(ps) => match container(ps.program) {
                Some((c, _)) => Some(c),
                None => return f(Err("shader not found".into())),
            },
            None => None,
        };
        let mesh = match stage {
            HwStage::Ms => true,
            HwStage::Vs => false,
            _ => return f(Err("first stage not a vertex or mesh shader".into())),
        };
        match pipelines::stream(g, &named, &first, mesh, pixel.as_deref()) {
            Err(u) => f(Err(match u {
                Unnamed::DepthStencil => "depth-stencil state not named",
                Unnamed::Rasterizer => "rasteriser state not named",
                Unnamed::Blend => "blend state not named",
                Unnamed::Metadata => "metadata not read",
            }
            .to_owned())),
            // SAFETY: the stream points at `first`, `pixel` and its own
            // input elements, all alive for the call.
            Ok(stream) => f(Ok(&unsafe { Prebuild::graphics(stream.bytes()) })),
        }
    };

    let mut jobs: Vec<Job> = (0..compute.len()).map(Job::Compute).collect();
    jobs.extend((0..graphics.len()).map(Job::Graphics));
    let skipped: Mutex<BTreeMap<String, usize>> = Mutex::new(BTreeMap::new());
    let skip = |why: String| *lock(&skipped).entry(why).or_default() += 1;
    let done: HashSet<String> = read_all_lists(&dir);
    let mut crashed = read_keys(&dir.join(CRASHED_FILE));
    let bad = read_bad_keys(&dir.join(BAD_FILE));
    let suspects: HashSet<String> = read_keys(&dir.join(&inflight_file))
        .into_iter()
        .filter(|k| !bad.contains(k))
        .collect();
    if suspects.len() == 1 {
        // Made alone when the driver died: the culprit (append atomically so
        // concurrent shard processes never clobber each other).
        if let Some(key) = suspects.iter().next()
            && crashed.insert(key.clone())
            && let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(dir.join(CRASHED_FILE))
        {
            let _ = writeln!(f, "{key}");
            let _ = f.flush();
        }
    }
    if !crashed.is_empty() || !bad.is_empty() || !suspects.is_empty() {
        println!(
            "{shard_label}crashes      {} crashed + {} warm-bad skipped, {} suspects made first, alone",
            crashed.len(),
            bad.len(),
            suspects.len()
        );
    }
    let first: Mutex<Vec<Job>> = Mutex::new(Vec::new());
    let already = AtomicUsize::new(0);
    // First every record's key (no translation): listed ones are skipped,
    // what an earlier run drew with is made first.
    let todo: Mutex<Vec<(bool, Job)>> = Mutex::new(Vec::new());
    each(&jobs, threads, |job| {
        with(job, &mut |p| match p {
            Ok(p) if done.contains(&p.key()) => drop(already.fetch_add(1, Ordering::Relaxed)),
            Ok(p) if bad.contains(&p.key()) => skip("listed in warm-bad.txt (IGC hang/crash)".into()),
            Ok(p) if crashed.contains(&p.key()) => skip("the host driver died on it in an earlier pre-build".into()),
            Ok(p) if suspects.contains(&p.key()) => lock(&first).push(job),
            Ok(p) if p.skipped().is_some() => skip(format!("VICTORY_SKIP_PIPELINES ({})", p.skipped().unwrap_or_default())),
            Ok(p) => lock(&todo).push((!pipeline::wanted_early(&p.key()), job)),
            Err(why) => skip(why),
        })
    });
    let mut todo = todo.into_inner().unwrap_or_else(|e| e.into_inner());
    let early_count = todo.iter().filter(|&&(later, _)| !later).count();
    let effective_early_only = early_only && early_count > 0;
    if early_only {
        if effective_early_only {
            let skipped_non_early = todo.len() - early_count;
            todo.retain(|&(later, _)| !later);
            println!(
                "{shard_label}early-only   building {early_count} early pipelines from early-pipelines.txt ({skipped_non_early} deferred)"
            );
        } else {
            println!("{shard_label}early-only   no unbuilt early-pipelines.txt entries found; falling back to full pack");
        }
    }
    // Deterministic ordering is mandatory before strided shard partitioning so
    // concurrent shard processes split `todo` cleanly with zero overlap/gaps.
    todo.sort_unstable();
    let total_unsharded = todo.len();
    let todo: Vec<Job> = match shard {
        Some((idx, total)) => todo
            .into_iter()
            .enumerate()
            .filter(|(i, _)| i % total == idx)
            .map(|(_, (_, job))| job)
            .collect(),
        None => todo.into_iter().map(|(_, job)| job).collect(),
    };
    let mut first = first.into_inner().unwrap_or_else(|e| e.into_inner());
    first.sort_unstable();
    let timeout_s = igc_timeout_s();
    println!(
        "{shard_label}pipelines    {} in the pack, {} already pre-built, {} to make (of {total_unsharded}) on {threads} threads (igc_timeout={}s)",
        jobs.len(),
        already.load(Ordering::Relaxed),
        todo.len() + first.len(),
        timeout_s
    );
    if timeout_s > 0 {
        spawn_igc_watchdog(
            dir.clone(),
            inflight_file.clone(),
            shard_label.clone(),
            Duration::from_secs(timeout_s),
        );
    }

    let (made0, loaded0) = pipeline::pipeline_counts();
    let pending: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let mut listed: Vec<String> = read_single_list(&dir, &list_file).into_iter().collect();
    let next = AtomicUsize::new(0);
    let finished = AtomicUsize::new(0);
    let out = Mutex::new(std::io::stdout());
    // Held by each make; a save takes it alone (the library is opened
    // again then).
    let gate = RwLock::new(());
    let inflight: Mutex<BTreeSet<String>> = Mutex::new(BTreeSet::new());
    let note_inflight = |key: &str, making: bool| {
        let mut keys = lock(&inflight);
        if making {
            keys.insert(key.to_owned());
        } else {
            keys.remove(key);
        }
        let text: String = keys.iter().map(|k| format!("{k}\n")).collect();
        // Written before the driver sees it; the system keeps it if we die.
        let _ = std::fs::write(dir.join(&inflight_file), text);
    };
    let make_one = |job: Job| {
        with(job, &mut |p| {
            let p = match p {
                Ok(p) => p,
                Err(why) => return skip(why),
            };
            let key = p.key();
            {
                // Before the driver sees it: the culprit if it dies.
                let mut o = lock(&out);
                let _ = writeln!(o, "> {key} [{}]", p.shaders());
                let _ = o.flush();
            }
            let _making = gate.read().unwrap_or_else(|e| e.into_inner());
            note_inflight(&key, true);
            let made = p.make();
            note_inflight(&key, false);
            match made {
                Ok(()) => lock(&pending).push(key),
                Err(why) => skip(why),
            }
        });
        finished.fetch_add(1, Ordering::Relaxed);
    };
    // The suspects of a crash, alone: the one the driver dies on is named.
    first.iter().for_each(|&job| make_one(job));
    std::thread::scope(|s| {
        let workers: Vec<_> = (0..threads.min(todo.len()))
            .map(|_| {
                s.spawn(|| {
                    while let Some(&job) = todo.get(next.fetch_add(1, Ordering::Relaxed)) {
                        make_one(job);
                    }
                })
            })
            .collect();
        let mut last_save = Instant::now();
        let mut last_progress = Instant::now();
        while !workers.iter().all(|w| w.is_finished()) {
            std::thread::sleep(Duration::from_millis(250));
            let pending_len = lock(&pending).len();
            let should_save = pending_len > 0
                && (last_save.elapsed() >= Duration::from_secs(60) || pending_len >= SAVE_EVERY);
            if should_save {
                {
                    let _alone = gate.write().unwrap_or_else(|e| e.into_inner());
                    save(&dir, &list_file, &pending, &mut listed);
                }
                last_save = Instant::now();
                last_progress = Instant::now();
                let (made, loaded) = pipeline::pipeline_counts();
                eprintln!(
                    "{shard_label}{}: {}/{} pipelines, {} made, {} found in the library, {:.0} s",
                    pack_path.display(),
                    finished.load(Ordering::Relaxed),
                    todo.len(),
                    made - made0,
                    loaded - loaded0,
                    started.elapsed().as_secs_f64()
                );
            } else if last_progress.elapsed() >= Duration::from_secs(15) {
                last_progress = Instant::now();
                let (made, loaded) = pipeline::pipeline_counts();
                eprintln!(
                    "{shard_label}{}: {}/{} pipelines ({} made, {} loaded), {:.0} s",
                    pack_path.display(),
                    finished.load(Ordering::Relaxed),
                    todo.len(),
                    made - made0,
                    loaded - loaded0,
                    started.elapsed().as_secs_f64()
                );
            }
        }
    });
    save(&dir, &list_file, &pending, &mut listed);
    let _ = std::fs::remove_file(dir.join(&inflight_file));
    let (made, loaded) = pipeline::pipeline_counts();
    println!(
        "{shard_label}pipelines    {} in the pack, {:.1} s: {} made, {} found in the library, {} already pre-built",
        jobs.len(),
        started.elapsed().as_secs_f64(),
        made - made0,
        loaded - loaded0,
        already.load(Ordering::Relaxed),
    );
    for (why, n) in lock(&skipped).iter() {
        println!("  {n:>7}  skipped: {why}");
    }
    Ok(())
}

/// Saves the library (and opens it again), then lists the keys made before
/// the save began into `list_file` using a PID-unique temp file.
fn save(dir: &Path, list_file: &str, pending: &Mutex<Vec<String>>, listed: &mut Vec<String>) {
    let saved: Vec<String> = std::mem::take(&mut *lock(pending));
    pipeline::save_and_reopen_pipeline_cache();
    listed.extend(saved);
    let len = std::fs::metadata(dir.join(LIBRARY_FILE)).map_or(0, |m| m.len());
    let text = format!(
        "library {} tag {}\n{}\n",
        len,
        prebuild_tag(),
        listed.join("\n")
    );
    let tmp = dir.join(format!("{list_file}.{}.tmp", std::process::id()));
    if std::fs::write(&tmp, text).is_ok() {
        let _ = std::fs::rename(&tmp, dir.join(list_file));
    }
}

fn parse_shard(spec: &str) -> Result<(usize, usize)> {
    let Some((a, b)) = spec.trim().split_once('/') else {
        anyhow::bail!("invalid --shard '{spec}': expected INDEX/TOTAL (e.g. 0/4)");
    };
    let index: usize = a
        .trim()
        .parse()
        .map_err(|_| anyhow::anyhow!("invalid --shard index in '{spec}'"))?;
    let total: usize = b
        .trim()
        .parse()
        .map_err(|_| anyhow::anyhow!("invalid --shard total in '{spec}'"))?;
    if total == 0 || index >= total {
        anyhow::bail!("invalid --shard '{spec}': require 0 <= INDEX < TOTAL and TOTAL >= 1");
    }
    Ok((index, total))
}

fn prebuild_tag() -> String {
    let disc = victory_shader::emit::translation_discriminators();
    let pixel_budget = victory_shader::emit::pixel_loop_budget();
    let mode = std::env::var("VICTORY_INTEL_CACHED_BLOB").unwrap_or_default();
    let wave = std::env::var("VICTORY_WAVE_SIZE_MODE").unwrap_or_default();
    let mut h = blake3::Hasher::new();
    h.update(b"prebuild-v9-soft-f64\0");
    h.update(victory_gpu::shader_cache::translator_fingerprint().as_bytes());
    h.update(b"\0");
    for w in disc {
        h.update(&w.to_le_bytes());
    }
    h.update(&pixel_budget.to_le_bytes());
    h.update(mode.as_bytes());
    h.update(b"\0");
    h.update(wave.as_bytes());
    h.finalize().to_hex()[..16].to_owned()
}

/// The keys an earlier pre-build listed, if the library still holds them and
/// the translation discriminators match the active build.
/// Reads one `prebuilt-pipelines*.txt` file if its library length and tag match.
fn read_single_list(dir: &Path, file: &str) -> HashSet<String> {
    let Ok(text) = std::fs::read_to_string(dir.join(file)) else {
        return HashSet::new();
    };
    let len = std::fs::metadata(dir.join(LIBRARY_FILE)).map_or(0, |m| m.len());
    listed(&text, len, &prebuild_tag())
}

/// Union of `prebuilt-pipelines.txt` and all `prebuilt-pipelines-s*.txt` files
/// matching the active translation tag.
fn read_all_lists(dir: &Path) -> HashSet<String> {
    let mut keys = read_single_list(dir, LIST_FILE);
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            if name.starts_with("prebuilt-pipelines-s") && name.ends_with(".txt") {
                keys.extend(read_single_list(dir, name));
            }
        }
    }
    keys
}

/// [`read_single_list`]'s reading of the list file `text` for a library of `len` bytes.
fn listed(text: &str, len: u64, expected_tag: &str) -> HashSet<String> {
    let mut lines = text.lines();
    let Some(header) = lines.next().and_then(|l| l.strip_prefix("library ")) else {
        return HashSet::new();
    };
    let mut parts = header.split_whitespace();
    let size = parts.next().and_then(|n| n.parse::<u64>().ok());
    let tag_ok = parts.next() == Some("tag") && parts.next() == Some(expected_tag);
    if size.is_none_or(|size| len < size) || !tag_ok {
        return HashSet::new();
    }
    lines.filter(|l| !l.is_empty()).map(str::to_owned).collect()
}

/// The keys a file lists, one a line (none without the file).
fn read_keys(path: &Path) -> HashSet<String> {
    std::fs::read_to_string(path)
        .map(|t| t.lines().map(str::trim).filter(|l| !l.is_empty()).map(str::to_owned).collect())
        .unwrap_or_default()
}

/// The keys listed in `warm-bad.txt` (first whitespace-delimited token per line).
fn read_bad_keys(path: &Path) -> HashSet<String> {
    std::fs::read_to_string(path).map(|t| parse_bad_keys(&t)).unwrap_or_default()
}

fn parse_bad_keys(text: &str) -> HashSet<String> {
    text.lines()
        .filter_map(|l| l.split_whitespace().next())
        .filter(|k| !k.is_empty())
        .map(str::to_owned)
        .collect()
}

fn igc_timeout_s() -> u64 {
    std::env::var("VICTORY_PREBUILD_TIMEOUT_S")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(DEFAULT_IGC_TIMEOUT_S)
}

fn spawn_igc_watchdog(dir: PathBuf, inflight_file: String, shard_label: String, timeout: Duration) {
    let _ = std::thread::Builder::new().name("igc-watchdog".into()).spawn(move || loop {
        std::thread::sleep(Duration::from_secs(1));
        if let Some((key, shaders, elapsed)) = pipeline::active_igc_status()
            && elapsed >= timeout
        {
            let secs = elapsed.as_secs();
            let entry = format!("{key} hung for {secs} s [{shaders}]\n");
            let bad_path = dir.join(BAD_FILE);
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&bad_path) {
                let _ = f.write_all(entry.as_bytes());
                let _ = f.flush();
            }
            let _ = std::fs::remove_file(dir.join(&inflight_file));
            eprintln!(
                "{shard_label}WATCHDOG: pipeline {key} [{shaders}] hung in host driver / IGC for {secs} s; added to {} and exiting (code {WATCHDOG_EXIT_CODE}) so pre-build can resume",
                bad_path.display()
            );
            let _ = std::io::stderr().flush();
            let _ = std::io::stdout().flush();
            std::process::exit(WATCHDOG_EXIT_CODE);
        }
    });
}

/// Runs `f` on every job, on `threads` threads.
fn each(jobs: &[Job], threads: usize, f: impl Fn(Job) + Sync) {
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..threads.min(jobs.len()) {
            s.spawn(|| {
                while let Some(&job) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                    f(job);
                }
            });
        }
    });
}

/// Exact container slice declared by its DXBC header (`0x18..0x1c`), matching runtime `Shader`.
fn trimmed_container_bytes(bytes: &[u8]) -> Option<&[u8]> {
    let size = u32::from_le_bytes(bytes.get(0x18..0x1c)?.try_into().ok()?) as usize;
    (size >= 0x20).then(|| bytes.get(..size))?
}

/// Resolves a container's canonical stage name (`"vertex"`, `"pixel"`, `"compute"`, `"mesh"`, ...)
/// from its DXIL program header, falling back to its native GFX10 program stage.
fn container_stage_name(bytes: &[u8], pids: &[([u8; 24], HwStage)]) -> Option<&'static str> {
    if let Ok(c) = Container::parse(bytes)
        && let Some(part) = c.part(FourCC::DXIL)
        && let Some(ver) = part.data.get(..4)
    {
        let kind = u32::from_le_bytes([ver[0], ver[1], ver[2], ver[3]]) >> 16;
        let from_dxil = match kind {
            0 => Some("pixel"),
            1 => Some("vertex"),
            2 => Some("geometry"),
            3 => Some("hull"),
            4 => Some("domain"),
            5 => Some("compute"),
            13 => Some("mesh"),
            14 => Some("amplification"),
            _ => None,
        };
        if from_dxil.is_some() {
            return from_dxil;
        }
    }
    for &(_, st) in pids {
        let name = match st {
            HwStage::Vs => Some("vertex"),
            HwStage::Ps => Some("pixel"),
            HwStage::Cs => Some("compute"),
            HwStage::Ms => Some("mesh"),
            HwStage::Gs => Some("geometry"),
            HwStage::Hs => Some("hull"),
            HwStage::Es => Some("domain"),
            HwStage::Ls => None,
        };
        if name.is_some() {
            return name;
        }
    }
    None
}

/// The hash instructions each native program of a container starts with.
fn program_ids(bytes: &[u8]) -> Vec<([u8; 24], HwStage)> {
    let Ok(c) = Container::parse(bytes) else {
        return Vec::new();
    };
    let Some(part) = c.part(FourCC::DXIL) else {
        return Vec::new();
    };
    native_programs(part.data)
        .map(|programs| {
            (programs.iter())
                .filter_map(|p| Some((shaderpack::program_id(&p.code)?, p.stage)))
                .collect()
        })
        .unwrap_or_default()
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_list_holds_while_the_library_only_grows_and_tag_matches() {
        let text = "library 100 tag abcdef0123456789\na\nb\n";
        assert_eq!(super::listed(text, 100, "abcdef0123456789").len(), 2);
        assert_eq!(super::listed(text, 150, "abcdef0123456789").len(), 2);
        assert!(super::listed(text, 99, "abcdef0123456789").is_empty());
        assert!(super::listed(text, 150, "other_tag_000000").is_empty());
        assert!(super::listed("library 100\na\nb\n", 150, "abcdef0123456789").is_empty());
        assert!(super::listed("garbage\na\n", 100, "abcdef0123456789").is_empty());
    }

    #[test]
    fn parse_bad_keys_reads_warm_bad_format() {
        let text = "0705fe43639c8313a1443a0791bcfa67 hung for 180 s\n49c8cd18eeefb5fd527971a6553c520f hung for 45 s\n";
        let bad = super::parse_bad_keys(text);
        assert_eq!(bad.len(), 2);
        assert!(bad.contains("0705fe43639c8313a1443a0791bcfa67"));
        assert!(bad.contains("49c8cd18eeefb5fd527971a6553c520f"));
    }

    #[test]
    fn parse_shard_validates_bounds_and_format() {
        assert_eq!(super::parse_shard("0/4").unwrap(), (0, 4));
        assert_eq!(super::parse_shard("3/4").unwrap(), (3, 4));
        assert_eq!(super::parse_shard("0/1").unwrap(), (0, 1));
        assert!(super::parse_shard("4/4").is_err());
        assert!(super::parse_shard("0/0").is_err());
        assert!(super::parse_shard("abc").is_err());
    }
}
