//! Clean-up of a finished module before it is written: the lowering emits
//! one instruction after another as the console code names them, and
//! nothing stands between it and the driver's compiler. Every pass here is
//! exact: the module computes the same values and has the same effects for
//! every input.
//!
//! - [`DEAD`]: instructions without an effect whose result nothing reads
//!   are left out (the lowering computes every dword of every register a
//!   console instruction writes; a guarded write reads the register's old
//!   value whether anything reads the new one or not).
//! - [`FOLD`]: integer arithmetic on constants is done here, and identities
//!   (`x + 0`, `x & -1`, a select between a value and itself, a cast there
//!   and back, a join of one value) give their operand. Float arithmetic is
//!   left alone: `x + 0.0` and `x * 1.0` are not `x` for every `x`.
//! - [`REUSE`]: an instruction without an effect whose operands are those
//!   of an earlier one that every path to it has run gives that one's
//!   result (a descriptor handle made again in each block, an index clamped
//!   again, a register read as a float again).
//! - [`FACTS`]: in the blocks only one side of a branch leads to, the
//!   branch's condition is that side's constant, and so is what the
//!   condition was made of (both terms of an `and` that held, the opposite
//!   comparison). The lowering branches on a lane's condition and then
//!   guards each instruction behind the branch with the same condition.
//! - [`LOADS`]: within a block, a read of the same place as an earlier read
//!   gives that one's result while no store, atomic, barrier or other call
//!   with an effect stands between them (another thread's unsynchronised
//!   store may fall between any two reads or before both: the title's code
//!   cannot tell which).
//!
//! Which passes run is `emit::shader_opt()` (`VICTORY_SHADER_OPT`), part of
//! the translation and so of the shader cache's key.

use std::collections::{HashMap, HashSet};

use super::{
    Attr, Bin, Cast, Const, Func, MdDef, Module, Op, Term, Ty, TypeDef, V, for_each_operand, pred,
    successors,
};

/// Dead-code elimination.
pub const DEAD: u32 = 1;
/// Constants folded, identities removed.
pub const FOLD: u32 = 2;
/// One instruction for one value.
pub const REUSE: u32 = 4;
/// What a branch taken says about its condition.
pub const FACTS: u32 = 8;
/// One read for one place within a block, while nothing is stored.
pub const LOADS: u32 = 16;
/// Not a pass over the module: the lowering of a first-lane read in a
/// wave64 program run as two host waves skips the exchange that asks which
/// half has a lane where every lane is in EXEC (`lower.rs`,
/// `v_readfirstlane_b32`).
pub const FIRST: u32 = 32;
/// Not a pass over the module either: the lowering reads the dwords of one
/// console load (`s_buffer_load_dwordx2` to `x16` from an SRV/UAV) by one
/// `rawBufferLoad.f32` call for every four dwords instead of one call per
/// dword (`lower.rs`, `raw_dwords`). Excluded from the runtime optimization mask.
pub const WIDE: u32 = 64;
/// The passes over the module.
pub const MODULE: u32 = DEAD | FOLD | REUSE | FACTS | LOADS;
/// Every pass (including opt-in [`WIDE`]: 127).
pub const ALL: u32 = MODULE | FIRST | WIDE;
/// Default and supported runtime passes (63: all except experimental [`WIDE`]).
pub const DEFAULT: u32 = ALL & !WIDE;

/// One cross-half wave64 LDS exchange emitted during lowering, for post-lowering
/// bank assignment and race-free trailing release-barrier elimination.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ExchangeSite {
    /// The `Bin::Add(base_pair, bank_offset)` instruction dominating every LDS
    /// access of the exchange, whose second operand is patched to `bank * bank_stride`.
    pub bank_add: u32,
    /// DXIL block holding the mandatory sync barrier, LDS loads, and trailing release barrier.
    pub read_block: usize,
    /// Mandatory sync barrier instruction (`dx.op.barrier(80, mode)`).
    pub sync_barrier: u32,
    /// Trailing release barrier instruction (`dx.op.barrier(80, mode)`),
    /// removed only when proven race-free across all reachable CFG paths.
    pub release_barrier: u32,
    /// Number of exchange slots used (`0` for non-contiguous sites like `v_readlane_b32`).
    pub slots: u32,
}

/// What the instructions a module writes use, of the features a shader
/// declares by flag (the validator's "flags must match usage").
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    /// A wave or quad operation (controls DXIL `flags::WAVE_OPS`).
    pub wave_ops: bool,
    /// A wave-width-sensitive operation (`dx.op.wave*`, excluding quad-only `dx.op.quad*`).
    pub non_quad_wave_ops: bool,
    /// A 64-bit integer, as a result or an operand.
    pub int64: bool,
    /// A typed load of several components from a UAV.
    pub typed_uav_loads: bool,
    /// A handle from the view heap.
    pub heap_views: bool,
    /// A handle from the sampler heap.
    pub heap_samplers: bool,
    /// A 64-bit atomic.
    pub atomic64: bool,
}

/// What makes two instructions without an effect the same value.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Key {
    Bin(u8, V, V),
    Cast(u8, Ty, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    Call(u32, Vec<V>),
    Gep(Ty, V, Vec<V>),
    Load(V),
}

/// The blocks reached from the entry, each after the blocks that dominate
/// it, and each block's children in the dominator tree.
struct Tree {
    order: Vec<usize>,
    children: Vec<Vec<usize>>,
    /// Per block: the reached blocks that branch to it, once per edge.
    preds: Vec<Vec<usize>>,
}

/// The comparison that holds exactly when `p` does not (floats 0-15,
/// integers 32-41).
fn opposite(p: u8) -> u8 {
    match p {
        0..=15 => 15 - p,
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        pred::SGT => pred::SLE,
        pred::SLE => pred::SGT,
        pred::SGE => pred::SLT,
        _ => pred::SGE,
    }
}

/// What holds in the block being walked: values that are a known bit there,
/// and comparisons (by their operands) with a known outcome.
#[derive(Default)]
struct Facts {
    bits: HashMap<V, bool>,
    compares: HashMap<(u8, V, V), bool>,
}

/// The facts a block added, to forget when its part of the tree is done.
#[derive(Default)]
struct Learned {
    bits: Vec<V>,
    compares: Vec<(u8, V, V)>,
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

/// `x` of `bits` bits as a signed number.
fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && x >> (bits - 1) & 1 != 0 {
        (x | !mask(bits)) as i64
    } else {
        x as i64
    }
}

/// What `v` stands for after the replacements so far.
fn resolve(repl: &[Option<V>], mut v: V) -> V {
    while let V::Inst(i) = v {
        match repl[i as usize] {
            Some(r) => v = r,
            None => break,
        }
    }
    v
}

/// Replaces every value `op` reads by `f` of it.
fn map_operands(op: &mut Op, mut f: impl FnMut(V) -> V) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => *v = f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| x.0 = f(x.0)),
        Op::Alloca(_, n) => *n = f(*n),
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            idx.iter_mut().for_each(|i| *i = f(*i));
        }
    }
}

/// What a call does besides returning its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    /// Nothing, and the result depends on the arguments alone for the whole
    /// run of the shader (arithmetic, handles, inputs, constant buffers,
    /// resource sizes).
    Pure,
    /// Nothing, but the result depends on memory a store may change
    /// (buffer and texture reads).
    Reads,
    /// Nothing, but the result depends on which lanes run the instruction
    /// (wave and quad operations).
    Lanes,
    /// Stores, atomics, barriers, outputs, discards: always kept.
    Writes,
}

pub(super) fn effect(f: &Func) -> Effect {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer, resize a resource, or change a lane's index.
        Some(Attr::ReadOnly)
            if name.starts_with("cbufferLoadLegacy")
                || name.starts_with("getDimensions")
                || name == "waveGetLaneIndex" =>
        {
            Effect::Pure
        }
        Some(Attr::ReadOnly) if name.starts_with("wave") => Effect::Lanes,
        Some(Attr::ReadOnly) => Effect::Reads,
        // Declared with the attribute of calls that have effects, and have
        // none: they read the other lanes' values.
        _ if name.starts_with("wave") || name.starts_with("quad") => Effect::Lanes,
        _ => Effect::Writes,
    }
}

impl Module {
    /// Runs the clean-up passes named in `passes` ([`ALL`]: every one).
    #[cfg(test)]
    pub(crate) fn optimise(&mut self, passes: u32) {
        self.optimise_for_stage(passes, crate::native::HwStage::Cs);
    }

    /// Runs `passes` for shader `stage`, restricting `coalesce_raw_loads_x4` to compute.
    pub(crate) fn optimise_for_stage(&mut self, passes: u32, stage: crate::native::HwStage) {
        if passes & (FOLD | REUSE | FACTS | LOADS) != 0 {
            // Values merged in one round can make two joins the same in
            // the next (a loop's registers that only go round), and a
            // branch that goes one way leaves blocks with one way in.
            for _ in 0..4 {
                let mut changed = self.merge(passes);
                if passes & FOLD != 0 {
                    changed |= self.simplify_guarded_selects();
                    changed |= self.prune();
                    if super::super::guard_simp_on() {
                        changed |= self.merge_fallthrough_blocks();
                    }
                }
                if !changed {
                    break;
                }
            }
        }
        if stage == crate::native::HwStage::Cs
            && super::super::shader_licm_on()
            && self.hoist_cs_loop_invariants() > 0
            && passes & REUSE != 0
        {
            let _ = self.merge(passes);
        }
        if passes & DEAD != 0 {
            self.drop_dead();
        }
        if passes & LOADS != 0
            && (stage == crate::native::HwStage::Cs || !super::super::wide_cs_only())
            && super::super::safe_wide_loads_on()
            && self.coalesce_raw_loads_x4()
            && passes & DEAD != 0
        {
            self.drop_dead();
        }
    }

    /// Per function: what a call of it does.
    pub(super) fn effects(&self) -> Vec<Effect> {
        self.funcs.iter().map(effect).collect()
    }

    /// The blocks reached from the entry.
    pub(super) fn reached(&self) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return seen;
        }
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        seen
    }

    /// Only move header instructions: an unconditional preheader always enters
    /// that header, even when the guarded loop body would run zero times.
    pub(crate) fn hoist_water_handles(&mut self) -> usize {
        let tree = self.dominator_tree();
        let mut parent = vec![None; self.blocks.len()];
        for (p, children) in tree.children.iter().enumerate() {
            for &child in children { parent[child] = Some(p); }
        }
        let mut moved = 0;
        for &header in &tree.order {
            let Some(pre) = parent[header] else { continue };
            if !matches!(self.blocks[pre].term, Some(Term::Br(to)) if to == header)
                || tree.preds[header].len() < 2 { continue; }
            let mut work: Vec<_> = tree.preds[header].iter().copied().filter(|&p| p != pre).collect();
            if work.is_empty() || !work.iter().all(|&pred| {
                let mut p = pred;
                while p != header {
                    let Some(up) = parent[p] else { return false };
                    p = up;
                }
                true
            }) { continue; }
            let mut members = HashSet::from([header]);
            while let Some(block) = work.pop() {
                if members.insert(block) { work.extend(&tree.preds[block]); }
            }
            let blocks: Vec<_> = tree.order.iter().copied().filter(|b| members.contains(b)).collect();
            let mut local: HashSet<u32> = blocks.iter().flat_map(|&b| {
                self.blocks[b].phis.iter().chain(&self.blocks[b].body).copied()
            }).collect();
            let mut candidates = HashSet::new();
            let mut needed = HashSet::new();
            let mut sequence = Vec::new();
            for &block in &blocks {
                for &id in &self.blocks[block].body {
                    let op = &self.insts[id as usize].op;
                    let handle = matches!(op, Op::Call(f,args) if
                        self.funcs[*f as usize].name == "dx.op.annotateHandle" ||
                        (self.funcs[*f as usize].name == "dx.op.createHandleFromHeap" && args.len()==4 && self.int_value(args[3])==Some(0)));
                    if handle {
                        for_each_operand(op, |v| if let V::Inst(i) = v { needed.insert(i); });
                    }
                    // Integer address arithmetic may be speculated. A handle
                    // itself can only move if the header executes it unconditionally.
                    if !(handle && block == header)
                        && !matches!(op, Op::Bin(Bin::Add | Bin::LShr | Bin::And, ..))
                        && !matches!(op, Op::Call(f,args) if self.funcs[*f as usize].name=="dx.op.binary.i32" && args.first().and_then(|&v| self.int_value(v))==Some(40)) {
                        continue;
                    }
                    let mut invariant = true;
                    for_each_operand(op, |v| if let V::Inst(i) = v { invariant &= !local.contains(&i); });
                    if invariant {
                        candidates.insert(id);
                        sequence.push(id);
                        local.remove(&id);
                        if handle { needed.insert(id); }
                    }
                }
            }
            for &id in sequence.iter().rev() {
                if needed.contains(&id) {
                    for_each_operand(&self.insts[id as usize].op, |v| if let V::Inst(i) = v { needed.insert(i); });
                }
            }
            needed.retain(|id| candidates.contains(id));
            if needed.is_empty() { continue; }
            let ordered = sequence.into_iter().filter(|id| needed.contains(id));
            moved += needed.len();
            for block in blocks { self.blocks[block].body.retain(|id| !needed.contains(id)); }
            self.blocks[pre].body.extend(ordered);
        }
        moved
    }

    /// Universal compute-shader LICM: hoists loop-invariant descriptor handles
    /// (`createHandleFromHeap(..., nonUniform=false)`, `annotateHandle`,
    /// `createHandleFromBinding`), their pure address/clamp math, root-CBV
    /// (`createHandleFromBinding`) loads feeding handles, and (for small loops)
    /// pure invariant `textureStore` operands out of all blocks of natural loops
    /// into unconditional preheaders (innermost first, register-pressure capped).
    pub(crate) fn hoist_cs_loop_invariants(&mut self) -> usize {
        if self.blocks.is_empty() {
            return 0;
        }
        let tree = self.dominator_tree();
        let mut parent = vec![None; self.blocks.len()];
        for (p, children) in tree.children.iter().enumerate() {
            for &child in children {
                parent[child] = Some(p);
            }
        }
        let mut loops: Vec<(usize, usize, Vec<usize>)> = Vec::new();
        for &header in &tree.order {
            let Some(pre) = parent[header] else { continue };
            if !matches!(self.blocks[pre].term, Some(Term::Br(to)) if to == header)
                || tree.preds[header].len() < 2
            {
                continue;
            }
            let mut work: Vec<_> = tree.preds[header]
                .iter()
                .copied()
                .filter(|&p| p != pre)
                .collect();
            if work.is_empty()
                || !work.iter().all(|&pred| {
                    let mut p = pred;
                    while p != header {
                        let Some(up) = parent[p] else { return false };
                        p = up;
                    }
                    true
                })
            {
                continue;
            }
            let mut members = HashSet::from([header]);
            while let Some(block) = work.pop() {
                if members.insert(block) {
                    work.extend(&tree.preds[block]);
                }
            }
            let blocks: Vec<_> = tree
                .order
                .iter()
                .copied()
                .filter(|b| members.contains(b))
                .collect();
            loops.push((header, pre, blocks));
        }
        // Innermost loops first so hoisted ops can bubble through outer loops.
        loops.sort_by_key(|(_, _, blks)| blks.len());
        let mut moved = 0;
        for (header, pre, blocks) in loops {
            let mut local: HashSet<u32> = blocks
                .iter()
                .flat_map(|&b| self.blocks[b].phis.iter().chain(&self.blocks[b].body).copied())
                .collect();
            let mut candidates = HashSet::new();
            let mut handle_roots = Vec::new();
            let mut store_roots = Vec::new();
            let mut sequence = Vec::new();
            let small_loop = blocks.len() <= 12;
            let is_binding_handle = |m: &Module, mut v: V| -> bool {
                for _ in 0..2 {
                    let V::Inst(id) = v else { return false };
                    match &m.insts[id as usize].op {
                        Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.annotateHandle" => {
                            let Some(&inner) = args.get(1) else { return false };
                            v = inner;
                        }
                        Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.createHandleFromBinding" => {
                            return true;
                        }
                        _ => return false,
                    }
                }
                false
            };
            let is_clamped_index = |m: &Module, v: V, local: &HashSet<u32>| -> bool {
                match v {
                    V::Const(_) => true,
                    V::Inst(id) if !local.contains(&id) => true,
                    V::Inst(id) => matches!(
                        &m.insts[id as usize].op,
                        Op::Call(f, args)
                            if m.funcs[*f as usize].name == "dx.op.binary.i32"
                                && args.first().and_then(|&a| m.int_value(a)) == Some(40)
                    ),
                    _ => false,
                }
            };
            for &block in &blocks {
                for &id in &self.blocks[block].body {
                    let op = &self.insts[id as usize].op;
                    if small_loop
                        && let Op::Call(f, args) = op
                        && self.funcs[*f as usize].name.starts_with("dx.op.textureStore.")
                    {
                        for &arg in args.iter().skip(2) {
                            if let V::Inst(i) = arg {
                                store_roots.push(i);
                            }
                        }
                        continue;
                    }
                    let (is_handle, allow) = match op {
                        Op::Call(f, args) => {
                            let name = self.funcs[*f as usize].name.as_str();
                            let handle = name == "dx.op.annotateHandle"
                                || name == "dx.op.createHandleFromBinding"
                                || (name == "dx.op.createHandleFromHeap"
                                    && args.len() == 4
                                    && self.int_value(args[3]) == Some(0)
                                    && (block == header || is_clamped_index(self, args[1], &local)));
                            let pure_call = (name == "dx.op.binary.i32"
                                && args.first().and_then(|&a| self.int_value(a)) == Some(40))
                                || (name.starts_with("dx.op.cbufferLoadLegacy.")
                                    && args.get(1).is_some_and(|&h| is_binding_handle(self, h)));
                            (handle, handle || pure_call)
                        }
                        Op::Bin(
                            Bin::Add
                            | Bin::Sub
                            | Bin::Mul
                            | Bin::Shl
                            | Bin::LShr
                            | Bin::AShr
                            | Bin::And
                            | Bin::Or
                            | Bin::Xor,
                            ..,
                        )
                        | Op::Cmp(..)
                        | Op::Select(..)
                        | Op::Cast(Cast::Bitcast | Cast::ZExt | Cast::SExt | Cast::Trunc, ..)
                        | Op::Extract(..) => (false, true),
                        _ => (false, false),
                    };
                    if !allow {
                        continue;
                    }
                    let mut invariant = true;
                    for_each_operand(op, |v| {
                        if let V::Inst(i) = v {
                            invariant &= !local.contains(&i);
                        }
                    });
                    if invariant {
                        candidates.insert(id);
                        sequence.push(id);
                        local.remove(&id);
                        if is_handle {
                            handle_roots.push(id);
                        }
                    }
                }
            }
            const MAX_HANDLES_PER_LOOP: usize = 24;
            const MAX_STORE_VALS_PER_LOOP: usize = 16;
            let mut needed = HashSet::new();
            for id in handle_roots.into_iter().take(MAX_HANDLES_PER_LOOP) {
                needed.insert(id);
            }
            if small_loop {
                let mut added_store = 0usize;
                for id in store_roots {
                    if candidates.contains(&id) && needed.insert(id) {
                        added_store += 1;
                        if added_store >= MAX_STORE_VALS_PER_LOOP {
                            break;
                        }
                    }
                }
            }
            for &id in sequence.iter().rev() {
                if needed.contains(&id) {
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(i) = v {
                            needed.insert(i);
                        }
                    });
                }
            }
            needed.retain(|id| candidates.contains(id));
            if needed.is_empty() {
                continue;
            }
            let ordered: Vec<u32> = sequence.into_iter().filter(|id| needed.contains(id)).collect();
            moved += ordered.len();
            for block in blocks {
                self.blocks[block].body.retain(|id| !needed.contains(id));
            }
            self.blocks[pre].body.extend(ordered);
        }
        moved
    }

    /// Per-wave single-writer election for pure loop blocks containing `dx.op.textureStore.*`:
    /// emits runtime `waveActiveAllEqual.i32` over all non-constant handle/coordinate/value
    /// operands and gates the `textureStore`s behind `!all_eq || waveIsFirstLane()`.
    /// 100% exact on divergent tiles/Z-bounds and wave-size agnostic (SIMD8/16/32).
    pub(crate) fn elect_single_writer_stores(&mut self) -> usize {
        if self.blocks.is_empty() {
            return 0;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let mut parent = vec![None; self.blocks.len()];
        for (p, children) in tree.children.iter().enumerate() {
            for &child in children {
                parent[child] = Some(p);
            }
        }
        let mut in_loop = vec![false; self.blocks.len()];
        for &header in &tree.order {
            let mut work: Vec<usize> = tree.preds[header]
                .iter()
                .copied()
                .filter(|&pred| {
                    let mut p = pred;
                    while p != header {
                        let Some(up) = parent[p] else { return false };
                        p = up;
                    }
                    true
                })
                .collect();
            if work.is_empty() {
                continue;
            }
            in_loop[header] = true;
            while let Some(b) = work.pop() {
                if !in_loop[b] {
                    in_loop[b] = true;
                    work.extend(&tree.preds[b]);
                }
            }
        }
        let resolve_handle_idx = |m: &Module, mut h: V| -> Option<V> {
            for _ in 0..2 {
                let V::Inst(id) = h else { return None };
                match &m.insts[id as usize].op {
                    Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.annotateHandle" => {
                        h = *args.get(1)?;
                    }
                    Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.createHandleFromHeap" => {
                        return args.get(1).copied();
                    }
                    Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.createHandleFromBinding" => {
                        return args.get(2).copied();
                    }
                    _ => return None,
                }
            }
            None
        };
        let mut candidates: Vec<(usize, Term, Vec<u32>, Vec<u32>, Vec<V>)> = Vec::new();
        for &b in &tree.order {
            if !in_loop[b] {
                continue;
            }
            let Some(term) = self.blocks[b].term else {
                continue;
            };
            if !matches!(term, Term::Br(_) | Term::CondBr(..)) {
                continue;
            }
            let mut pure_ids = Vec::new();
            let mut store_ids = Vec::new();
            let mut check_vals: Vec<V> = Vec::new();
            let mut ok = true;
            for &id in &self.blocks[b].body {
                match &self.insts[id as usize].op {
                    Op::Call(f, args) if self.funcs[*f as usize].name.starts_with("dx.op.textureStore.") => {
                        let Some(&handle) = args.get(1) else {
                            ok = false;
                            break;
                        };
                        let Some(hidx) = resolve_handle_idx(self, handle) else {
                            ok = false;
                            break;
                        };
                        let mut push_val = |v: V| -> bool {
                            match v {
                                V::Const(_) => true,
                                V::Inst(_) => {
                                    let td = &self.types[self.type_of(v).0 as usize];
                                    if !matches!(td, TypeDef::Int(32) | TypeDef::Float) {
                                        return false;
                                    }
                                    if !check_vals.contains(&v) {
                                        check_vals.push(v);
                                    }
                                    true
                                }
                                _ => false,
                            }
                        };
                        if !push_val(hidx) {
                            ok = false;
                            break;
                        }
                        for &arg in args.iter().skip(2) {
                            if !push_val(arg) {
                                ok = false;
                                break;
                            }
                        }
                        if !ok {
                            break;
                        }
                        store_ids.push(id);
                    }
                    Op::Store(..) | Op::Load(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) | Op::Alloca(..) => {
                        ok = false;
                        break;
                    }
                    Op::Call(f, _) if effects[*f as usize] != Effect::Pure => {
                        ok = false;
                        break;
                    }
                    _ => pure_ids.push(id),
                }
            }
            if ok && !store_ids.is_empty() && check_vals.len() <= 16 {
                candidates.push((b, term, pure_ids, store_ids, check_vals));
            }
        }
        if candidates.is_empty() {
            return 0;
        }
        let i1t = self.int(1);
        let i32t = self.int(32);
        let all_eq_ft = self.func_ty(i1t, vec![i32t, i32t]);
        let _ = self.ptr(all_eq_ft);
        let all_eq_fn = self.function(
            "dx.op.waveActiveAllEqual.i32",
            all_eq_ft,
            Some(Attr::NoUnwind),
            false,
        );
        let first_ft = self.func_ty(i1t, vec![i32t]);
        let _ = self.ptr(first_ft);
        let first_fn = self.function(
            "dx.op.waveIsFirstLane",
            first_ft,
            Some(Attr::NoUnwind),
            false,
        );
        let op_all_eq = self.i32(115);
        let op_first = self.i32(110);
        let yes = self.bool(true);
        let count = candidates.len();
        for (b, term, pure_ids, store_ids, check_vals) in candidates {
            self.blocks[b].body = pure_ids;
            let mut all_eq: Option<V> = None;
            for v in check_vals {
                let bits = if self.types[self.type_of(v).0 as usize] == TypeDef::Float {
                    self.cast(b, Cast::Bitcast, v, i32t)
                } else {
                    v
                };
                let eq = self.call(b, all_eq_fn, vec![op_all_eq, bits]);
                all_eq = Some(match all_eq {
                    None => eq,
                    Some(prev) => self.bin(b, Bin::And, prev, eq),
                });
            }
            let first = self.call(b, first_fn, vec![op_first]);
            let run = match all_eq {
                None => first,
                Some(eq) => {
                    let diff = self.bin(b, Bin::Xor, eq, yes);
                    self.bin(b, Bin::Or, diff, first)
                }
            };
            let store_blk = self.new_block();
            self.blocks[store_blk].body = store_ids;
            match term {
                Term::Br(next) if next != b => {
                    self.blocks[store_blk].term = Some(Term::Br(next));
                    self.blocks[b].term = Some(Term::CondBr(run, store_blk, next));
                    for &p in &self.blocks[next].phis {
                        if let Op::Phi(incoming) = &mut self.insts[p as usize].op
                            && let Some(&(val, _)) = incoming.iter().find(|&&(_, from)| from == b)
                        {
                            incoming.push((val, store_blk));
                        }
                    }
                }
                orig_term => {
                    let cont_blk = self.new_block();
                    self.blocks[store_blk].term = Some(Term::Br(cont_blk));
                    self.blocks[b].term = Some(Term::CondBr(run, store_blk, cont_blk));
                    self.blocks[cont_blk].term = Some(orig_term);
                    let mut seen_succs = Vec::new();
                    for &succ in successors(Some(orig_term)).iter() {
                        if !seen_succs.contains(&succ) {
                            seen_succs.push(succ);
                            for &p in &self.blocks[succ].phis {
                                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                                    for (_, from) in incoming.iter_mut() {
                                        if *from == b {
                                            *from = cont_blk;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        count
    }

    /// Merges unconditional single-predecessor fallthrough blocks (`B -> br S` where
    /// `S` has only `B` as predecessor and no phis), collapsing long guard ladders
    /// and empty loop headers.
    fn merge_fallthrough_blocks(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let mut any_changed = false;
        let reached = self.reached();
        let mut pred_count = vec![0usize; self.blocks.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &s in successors(blk.term).iter() {
                pred_count[s] += 1;
            }
        }
        let mut merged = vec![false; self.blocks.len()];
        for b in 0..self.blocks.len() {
            if !reached[b] || merged[b] {
                continue;
            }
            while let Some(Term::Br(s)) = self.blocks[b].term {
                if s == 0 || s == b || merged[s] || pred_count[s] != 1 || !self.blocks[s].phis.is_empty() {
                    break;
                }
                let s_body = std::mem::take(&mut self.blocks[s].body);
                let s_term = self.blocks[s].term.take();
                self.blocks[b].body.extend(s_body);
                self.blocks[b].term = s_term;
                for &succ in successors(s_term).iter() {
                    for &p in &self.blocks[succ].phis {
                        if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                            for (_, from) in incoming.iter_mut() {
                                if *from == s {
                                    *from = b;
                                }
                            }
                        }
                    }
                }
                pred_count[s] = 0;
                merged[s] = true;
                any_changed = true;
            }
        }
        any_changed
    }

    fn dominator_tree(&self) -> Tree {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        // Reverse postorder, as `write` lays the blocks out.
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let order = post;
        let mut number = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            number[b] = k;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &order {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        // Immediate dominators (Cooper, Harvey and Kennedy's iteration).
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while number[x] > number[y] {
                            x = idom[x];
                        }
                        while number[y] > number[x] {
                            y = idom[y];
                        }
                    }
                    new = x;
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let mut children = vec![Vec::new(); n];
        for &b in &order[1..] {
            children[idom[b]].push(b);
        }
        Tree {
            order,
            children,
            preds,
        }
    }

    /// Notes that `v` (an i1) is `holds` in the block being walked, and what
    /// follows from it for the values `v` was made of.
    fn learn(&self, v: V, holds: bool, facts: &mut Facts, learned: &mut Learned, depth: u32) {
        let V::Inst(i) = v else { return };
        if facts.bits.contains_key(&v) {
            return;
        }
        facts.bits.insert(v, holds);
        learned.bits.push(v);
        if depth == 0 {
            return;
        }
        match self.insts[i as usize].op {
            // Both terms of an `and` that holds hold; neither of an `or`
            // that does not.
            Op::Bin(Bin::And, a, b) if holds => {
                self.learn(a, true, facts, learned, depth - 1);
                self.learn(b, true, facts, learned, depth - 1);
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                self.learn(a, false, facts, learned, depth - 1);
                self.learn(b, false, facts, learned, depth - 1);
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn(x, holds != (k != 0), facts, learned, depth - 1);
            }
            // Boolean BDD select forms (`!c & f`, `c & t`, `c | f`, `!c | t`).
            Op::Select(c, t, f) if self.int_bits(self.insts[i as usize].ty) == Some(1) => {
                match (self.int_k(t).map(|k| k.1), self.int_k(f).map(|k| k.1)) {
                    (Some(0), None) if holds => {
                        self.learn(c, false, facts, learned, depth - 1);
                        self.learn(f, true, facts, learned, depth - 1);
                    }
                    (None, Some(0)) if holds => {
                        self.learn(c, true, facts, learned, depth - 1);
                        self.learn(t, true, facts, learned, depth - 1);
                    }
                    (Some(1), None) if !holds => {
                        self.learn(c, false, facts, learned, depth - 1);
                        self.learn(f, false, facts, learned, depth - 1);
                    }
                    (None, Some(1)) if !holds => {
                        self.learn(c, true, facts, learned, depth - 1);
                        self.learn(t, false, facts, learned, depth - 1);
                    }
                    _ => {}
                }
            }
            // The opposite comparison of the same operands.
            Op::Cmp(p, a, b) => {
                let key = (opposite(p), a, b);
                if let std::collections::hash_map::Entry::Vacant(e) = facts.compares.entry(key) {
                    e.insert(!holds);
                    learned.compares.push(key);
                }
            }
            _ => {}
        }
    }

    fn int_bits(&self, ty: Ty) -> Option<u32> {
        match self.types[ty.0 as usize] {
            TypeDef::Int(bits) => Some(bits),
            _ => None,
        }
    }

    /// An integer constant's width and value (the bits of that width).
    pub(crate) fn int_k(&self, v: V) -> Option<(u32, u64)> {
        let V::Const(i) = v else { return None };
        let (ty, Const::Int(x)) = &self.consts[i as usize] else {
            return None;
        };
        let bits = self.int_bits(*ty)?;
        Some((bits, *x as u64 & mask(bits)))
    }

    /// The value of a 32-bit float constant, given directly or as a bitcast of a
    /// 32-bit integer constant.
    pub(crate) fn float_k(&self, v: V) -> Option<f32> {
        let (v, cast) = match v {
            V::Inst(i) => match self.insts[i as usize].op {
                Op::Cast(Cast::Bitcast, x) => (x, true),
                _ => return None,
            },
            _ => (v, false),
        };
        let V::Const(i) = v else { return None };
        match &self.consts[i as usize].1 {
            Const::Float(bits) if !cast => Some(f32::from_bits(*bits)),
            Const::Int(_) if cast => {
                let (bits, x) = self.int_k(v)?;
                (bits == 32).then_some(f32::from_bits(x as u32))
            }
            _ => None,
        }
    }

    /// For a float that is provably finite (never NaN or infinity for any input):
    /// a power of two its magnitude cannot exceed (`|v| <= 2^bound`).
    pub(crate) fn bounded(&self, v: V, depth: u32) -> Option<f32> {
        self.bounded_inner(v, depth, &[])
    }

    fn bounded_inner(&self, v: V, depth: u32, seen_phis: &[u32]) -> Option<f32> {
        if let Some(k) = self.float_k(v) {
            return k.is_finite().then(|| k.abs().max(1e-30).log2().ceil());
        }
        let V::Inst(i) = v else { return None };
        let depth = depth.checked_sub(1)?;
        // Non-expanding ops may carry `seen_phis`; arithmetic/expanding ops reset it to `&[]`
        // so cyclic accumulators (`p = p + 1.0` or `p * 2.0`) never falsely prove boundedness.
        let of_ne = |v: V| self.bounded_inner(v, depth, seen_phis);
        let of = |v: V| self.bounded_inner(v, depth, &[]);
        // A power that overflows f32 (or might with rounding) is no bound.
        let held = |b: f32| (b < 126.0).then_some(b);
        let ty = self.insts[i as usize].ty;
        if self.types[ty.0 as usize] != TypeDef::Float {
            return None;
        }
        match &self.insts[i as usize].op {
            Op::Cast(Cast::UiToFp | Cast::SiToFp, src) => {
                let bits = self.int_bits(self.type_of(*src))?;
                (bits < 126).then_some(bits as f32)
            }
            Op::Cast(Cast::Bitcast, x) => self.bounded_i32_bits_inner(*x, depth, seen_phis),
            Op::Bin(Bin::Mul, a, b) => held(of(*a)? + of(*b)?),
            Op::Bin(Bin::Sub, a, b) if self.float_k(*a) == Some(0.0) => of_ne(*b),
            Op::Bin(Bin::Add | Bin::Sub, a, b) => held(of(*a)?.max(of(*b)?) + 1.0),
            Op::Bin(Bin::SDiv, a, b) => {
                let ba = of(*a)?;
                // `finite / b` with `b` never NaN and `b >= lb` (normal `lb > 0`):
                // `+Inf` yields finite `0.0`, and `|a / b| <= |a| / lb`.
                if let Some(k) = self.float_k(*b).filter(|k| k.is_normal()) {
                    return held(ba - k.abs().log2().floor());
                }
                if let Some(lb) = self.pos_normal_lower_bound(*b, depth) {
                    return held(ba - lb.log2().floor());
                }
                None
            }
            Op::Select(_, a, b) => Some(of_ne(*a)?.max(of_ne(*b)?)),
            Op::Phi(inc) => {
                if seen_phis.contains(&i) {
                    return Some(-126.0);
                }
                if inc.is_empty() || seen_phis.len() >= 8 {
                    return None;
                }
                let mut next_seen = [0u32; 8];
                next_seen[..seen_phis.len()].copy_from_slice(seen_phis);
                next_seen[seen_phis.len()] = i;
                let next_slice = &next_seen[..=seen_phis.len()];
                let mut best: Option<f32> = None;
                let mut saw_non_self = false;
                for &(arg, _) in inc {
                    if arg == v || matches!(arg, V::Inst(id) if seen_phis.contains(&id)) {
                        continue;
                    }
                    saw_non_self = true;
                    let ba = self.bounded_inner(arg, depth, next_slice)?;
                    best = Some(best.map_or(ba, |cur| cur.max(ba)));
                }
                saw_non_self.then_some(best?)
            }
            Op::Extract(agg, lane) if *lane < 4 => {
                // `sampleCmp` / `sampleCmpLevelZero` always return comparison values in `[0, 1]`.
                if let V::Inst(j) = *agg
                    && let Op::Call(f, _) = &self.insts[j as usize].op
                {
                    let name = self.funcs[*f as usize].name.as_str();
                    if name.starts_with("dx.op.sampleCmp") {
                        return Some(0.0);
                    }
                }
                None
            }
            Op::Call(func, args) => {
                let name = self.funcs[*func as usize].name.as_str();
                let (_, code) = self.int_k(*args.first()?)?;
                match (name, code, &args[1..]) {
                    // Saturate (7) always yields [0, 1] (including for NaN/Inf).
                    ("dx.op.unary.f32", 7, [_]) => Some(0.0),
                    // FAbs (6) preserves finiteness and magnitude bound.
                    ("dx.op.unary.f32", 6, [x]) => of_ne(*x),
                    // Frc (22), Cos (12), Sin (13) of a finite float stay in [-1, 1].
                    ("dx.op.unary.f32", 22 | 12 | 13, [x]) => of(*x).map(|_| 0.0),
                    // Exp (21, `2^x`): finite for `-non_neg` (in `(0, 1]`) or `|x| <= 64`.
                    ("dx.op.unary.f32", 21, [x]) => {
                        if self.is_negated_non_neg_bounded(*x, depth) {
                            Some(0.0)
                        } else {
                            of(*x).filter(|&b| b <= 6.0).map(|_| 64.0)
                        }
                    }
                    // Log2 (23): finite for strictly positive normal finite inputs (`|log2(x)| <= 127`).
                    ("dx.op.unary.f32", 23, [x]) => {
                        (self.pos_normal_lower_bound(*x, depth).is_some() && of(*x).is_some())
                            .then_some(7.0)
                    }
                    // Sqrt (24): finite for provably finite non-negative inputs.
                    ("dx.op.unary.f32", 24, [x]) => {
                        self.non_neg_bounded(*x, depth).map(|b| (b * 0.5).ceil().max(0.0))
                    }
                    // Rsqrt (25): finite for inputs never NaN and `>= lb` (normal `lb > 0`; `+Inf` -> `0.0`).
                    ("dx.op.unary.f32", 25, [x]) => {
                        let lb = self.pos_normal_lower_bound(*x, depth)?;
                        held((-0.5 * lb.log2().floor()).ceil().max(0.0))
                    }
                    // Round* (26..=29) of a finite float increase magnitude by at most 1.
                    ("dx.op.unary.f32", 26..=29, [x]) => held(of(*x)? + 1.0),
                    // FMax (35) / FMin (36): of two bounded floats, `FMin(FAbs(x), finite_k)`,
                    // or a clamp `min(max(x, c1), c2)` / `max(min(x, c1), c2)` with finite constants.
                    ("dx.op.binary.f32", 35 | 36, [a, b]) => match (of_ne(*a), of_ne(*b)) {
                        (Some(x), Some(y)) => Some(x.max(y)),
                        _ => {
                            let other = if code == 35 { 36 } else { 35 };
                            let (inner, k) = if self.float_k(*b).is_some() {
                                (*a, *b)
                            } else {
                                (*b, *a)
                            };
                            let kb = of_ne(k)?;
                            // `FMin(FAbs(x), k)` with finite `k`: `minNum(FAbs(x), k)` is
                            // always in `[min(0, k), max(0, k)]` (even for `NaN`/`Inf`).
                            if code == 36 && self.is_fabs_or_non_neg_unbounded(inner) {
                                return Some(kb);
                            }
                            let inner = self.peel_f32_bitcast(inner);
                            let V::Inst(j) = inner else { return None };
                            let Op::Call(inner_f, inner_args) = &self.insts[j as usize].op else {
                                return None;
                            };
                            if self.funcs[*inner_f as usize].name != "dx.op.binary.f32"
                                || inner_args.len() != 3
                            {
                                return None;
                            }
                            let (_, inner_code) = self.int_k(inner_args[0])?;
                            if inner_code != other {
                                return None;
                            }
                            let low = inner_args[1..]
                                .iter()
                                .find(|x| self.float_k(**x).is_some())?;
                            Some(kb.max(of_ne(*low)?))
                        }
                    },
                    // FMad (46): `a * b + c`.
                    ("dx.op.tertiary.f32", 46, [a, b, c]) => {
                        held((of(*a)? + of(*b)?).max(of(*c)?) + 1.0)
                    }
                    // Wave / quad lane reads and min/max reductions preserve lane finiteness bounds.
                    ("dx.op.waveReadLaneFirst.f32", 118, [x])
                    | ("dx.op.waveReadLaneAt.f32", 117, [x, _])
                    | ("dx.op.quadReadAcrossX.f32", 123, [x])
                    | ("dx.op.quadReadAcrossY.f32", 124, [x])
                    | ("dx.op.quadReadAcrossDiagonal.f32", 125, [x])
                    | ("dx.op.quadReadLaneAt.f32", 122, [x, _]) => of_ne(*x),
                    ("dx.op.waveActiveOp.f32", 119, [x, op_k, _])
                        if matches!(self.int_k(*op_k).map(|k| k.1), Some(2 | 3)) =>
                    {
                        of_ne(*x)
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Whether `v` is provably never NaN and always `>= 0.0` (may be `+Inf`).
    fn non_neg_not_nan(&self, v: V, depth: u32) -> bool {
        if let Some(k) = self.float_k(v) {
            return !k.is_nan() && k >= 0.0;
        }
        if self.non_neg_bounded(v, depth).is_some()
            || self.pos_normal_lower_bound(v, depth).is_some()
        {
            return true;
        }
        let V::Inst(i) = self.peel_f32_bitcast(v) else {
            return false;
        };
        match &self.insts[i as usize].op {
            Op::Call(f, args) if args.len() == 2 && self.funcs[*f as usize].name == "dx.op.unary.f32" => {
                self.int_k(args[0]).map(|k| k.1) == Some(7)
            }
            Op::Call(f, args) if args.len() == 3 && self.funcs[*f as usize].name == "dx.op.binary.f32" => {
                self.int_k(args[0]).map(|k| k.1) == Some(35)
                    && args[1..].iter().any(|&a| self.float_k(a).is_some_and(|k| !k.is_nan() && k >= 0.0))
            }
            _ => false,
        }
    }

    /// For a float that is provably never NaN and strictly `>= lb` with normal `lb > 0.0`
    /// (may be `+Inf`, never zero, negative, or subnormal): returns `Some(lb)`.
    fn pos_normal_lower_bound(&self, v: V, depth: u32) -> Option<f32> {
        if let Some(k) = self.float_k(v) {
            return (k.is_normal() && k > 0.0).then_some(k);
        }
        let V::Inst(i) = v else { return None };
        let depth = depth.checked_sub(1)?;
        if self.types[self.insts[i as usize].ty.0 as usize] != TypeDef::Float {
            return None;
        }
        match &self.insts[i as usize].op {
            Op::Cast(Cast::Bitcast, x) => self.pos_normal_lower_bound_i32(*x, depth),
            Op::Select(_, a, b) => {
                Some(self.pos_normal_lower_bound(*a, depth)?.min(self.pos_normal_lower_bound(*b, depth)?))
            }
            Op::Bin(Bin::Add, a, b) => {
                if let Some(la) = self.pos_normal_lower_bound(*a, depth)
                    && self.non_neg_not_nan(*b, depth)
                {
                    return Some(la);
                }
                if let Some(lb) = self.pos_normal_lower_bound(*b, depth)
                    && self.non_neg_not_nan(*a, depth)
                {
                    return Some(lb);
                }
                None
            }
            Op::Bin(Bin::Mul, a, b) => {
                let prod = self.pos_normal_lower_bound(*a, depth)? * self.pos_normal_lower_bound(*b, depth)?;
                (prod.is_normal() && prod > 0.0).then_some(prod)
            }
            Op::Bin(Bin::SDiv, a, b) => {
                let la = self.pos_normal_lower_bound(*a, depth)?;
                let _lb = self.pos_normal_lower_bound(*b, depth)?;
                let bb = self.bounded(*b, depth)?;
                let q = la * 2.0f32.powf(-bb);
                (q.is_normal() && q > 0.0).then_some(q)
            }
            Op::Call(func, args) => {
                let name = self.funcs[*func as usize].name.as_str();
                let (_, code) = self.int_k(*args.first()?)?;
                match (name, code, &args[1..]) {
                    // `FMax` (`maxNum`) is NaN-suppressing: if either operand is `>= lb`, result is `>= lb`.
                    ("dx.op.binary.f32", 35, [a, b]) => {
                        match (
                            self.pos_normal_lower_bound(*a, depth),
                            self.pos_normal_lower_bound(*b, depth),
                        ) {
                            (Some(la), Some(lb)) => Some(la.max(lb)),
                            (Some(la), None) => Some(la),
                            (None, Some(lb)) => Some(lb),
                            (None, None) => None,
                        }
                    }
                    ("dx.op.binary.f32", 36, [a, b]) => Some(
                        self.pos_normal_lower_bound(*a, depth)?
                            .min(self.pos_normal_lower_bound(*b, depth)?),
                    ),
                    // `FMad(a, b, c)`: `a*b >= 0` (not NaN) + `c >= lc` => `>= lc`.
                    ("dx.op.tertiary.f32", 46, [a, b, c]) => {
                        let lc = self.pos_normal_lower_bound(*c, depth)?;
                        let prod_non_neg = (a == b && self.bounded(*a, depth).is_some())
                            || (self.non_neg_bounded(*a, depth).is_some()
                                && self.non_neg_bounded(*b, depth).is_some());
                        prod_non_neg.then_some(lc)
                    }
                    // `Exp(x)` for `|x| <= 64`: `2^x >= 2^-64 > f32::MIN_POSITIVE`.
                    ("dx.op.unary.f32", 21, [x]) => {
                        let bx = self.bounded(*x, depth)?;
                        (bx <= 6.0).then(|| 2.0f32.powf(-(2.0f32.powf(bx).min(64.0))))
                    }
                    // `Sqrt(x)` for `x >= lx`: `sqrt(x) >= sqrt(lx)`.
                    ("dx.op.unary.f32", 24, [x]) => {
                        let s = self.pos_normal_lower_bound(*x, depth)?.sqrt();
                        (s.is_normal() && s > 0.0).then_some(s)
                    }
                    // `Rsqrt(x)` for finite `0 < lb <= x <= 2^bx`: `rsqrt(x) >= 2^(-bx/2)`.
                    ("dx.op.unary.f32", 25, [x]) => {
                        let _ = self.pos_normal_lower_bound(*x, depth)?;
                        let bx = self.bounded(*x, depth)?;
                        let lb = 2.0f32.powf(-0.5 * bx);
                        (lb.is_normal() && lb > 0.0).then_some(lb)
                    }
                    ("dx.op.waveReadLaneFirst.f32", 118, [x])
                    | ("dx.op.waveReadLaneAt.f32", 117, [x, _])
                    | ("dx.op.quadReadAcrossX.f32", 123, [x])
                    | ("dx.op.quadReadAcrossY.f32", 124, [x])
                    | ("dx.op.quadReadAcrossDiagonal.f32", 125, [x])
                    | ("dx.op.quadReadLaneAt.f32", 122, [x, _]) => {
                        self.pos_normal_lower_bound(*x, depth)
                    }
                    ("dx.op.waveActiveOp.f32", 119, [x, op_k, _])
                        if matches!(self.int_k(*op_k).map(|k| k.1), Some(2 | 3)) =>
                    {
                        self.pos_normal_lower_bound(*x, depth)
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn pos_normal_lower_bound_i32(&self, v: V, depth: u32) -> Option<f32> {
        if let Some((32, bits)) = self.int_k(v) {
            let k = f32::from_bits(bits as u32);
            return (k.is_normal() && k > 0.0).then_some(k);
        }
        let V::Inst(j) = v else { return None };
        let depth = depth.checked_sub(1)?;
        match &self.insts[j as usize].op {
            Op::Cast(Cast::Bitcast, y)
                if self.types[self.type_of(*y).0 as usize] == TypeDef::Float =>
            {
                self.pos_normal_lower_bound(*y, depth)
            }
            Op::Select(_, a, b) => Some(
                self.pos_normal_lower_bound_i32(*a, depth)?
                    .min(self.pos_normal_lower_bound_i32(*b, depth)?),
            ),
            Op::Call(func, args) => {
                let name = self.funcs[*func as usize].name.as_str();
                let (_, code) = self.int_k(*args.first()?)?;
                match (name, code, &args[1..]) {
                    ("dx.op.waveReadLaneFirst.i32", 118, [x])
                    | ("dx.op.waveReadLaneAt.i32", 117, [x, _])
                    | ("dx.op.quadReadAcrossX.i32", 123, [x])
                    | ("dx.op.quadReadAcrossY.i32", 124, [x])
                    | ("dx.op.quadReadAcrossDiagonal.i32", 125, [x])
                    | ("dx.op.quadReadLaneAt.i32", 122, [x, _]) => {
                        self.pos_normal_lower_bound_i32(*x, depth)
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Whether `v` is provably finite AND normal non-zero (`|v| >= f32::MIN_POSITIVE`,
    /// never zero even under FTZ, never NaN, never Inf).
    pub(crate) fn finite_normal_nonzero(&self, v: V, depth: u32) -> bool {
        self.finite_normal_nonzero_inner(v, depth, &[])
    }

    fn finite_normal_nonzero_inner(&self, v: V, depth: u32, seen_phis: &[u32]) -> bool {
        if let Some(k) = self.float_k(v) {
            return k.is_normal();
        }
        let V::Inst(i) = v else { return false };
        let Some(depth) = depth.checked_sub(1) else {
            return false;
        };
        if self.types[self.insts[i as usize].ty.0 as usize] != TypeDef::Float {
            return false;
        }
        match &self.insts[i as usize].op {
            Op::Cast(Cast::Bitcast, x) => self.finite_normal_nonzero_i32(*x, depth, seen_phis),
            Op::Select(_, a, b) => {
                self.finite_normal_nonzero_inner(*a, depth, seen_phis)
                    && self.finite_normal_nonzero_inner(*b, depth, seen_phis)
            }
            Op::Phi(inc) => {
                if seen_phis.contains(&i) {
                    return true;
                }
                if inc.is_empty() || seen_phis.len() >= 8 {
                    return false;
                }
                let mut next_seen = [0u32; 8];
                next_seen[..seen_phis.len()].copy_from_slice(seen_phis);
                next_seen[seen_phis.len()] = i;
                let next_slice = &next_seen[..=seen_phis.len()];
                let mut saw_non_self = false;
                for &(arg, _) in inc {
                    if arg == v || matches!(arg, V::Inst(id) if seen_phis.contains(&id)) {
                        continue;
                    }
                    saw_non_self = true;
                    if !self.finite_normal_nonzero_inner(arg, depth, next_slice) {
                        return false;
                    }
                }
                saw_non_self
            }
            Op::Bin(Bin::Sub, a, b) if self.float_k(*a) == Some(0.0) => {
                self.finite_normal_nonzero_inner(*b, depth, seen_phis)
            }
            Op::Call(func, args) => {
                let name = self.funcs[*func as usize].name.as_str();
                let Some((_, code)) = args.first().and_then(|&a| self.int_k(a)) else {
                    return false;
                };
                match (name, code, &args[1..]) {
                    ("dx.op.unary.f32", 6, [x]) => {
                        self.finite_normal_nonzero_inner(*x, depth, seen_phis)
                    }
                    ("dx.op.waveReadLaneFirst.f32", 118, [x])
                    | ("dx.op.waveReadLaneAt.f32", 117, [x, _])
                    | ("dx.op.quadReadAcrossX.f32", 123, [x])
                    | ("dx.op.quadReadAcrossY.f32", 124, [x])
                    | ("dx.op.quadReadAcrossDiagonal.f32", 125, [x])
                    | ("dx.op.quadReadLaneAt.f32", 122, [x, _]) => {
                        self.finite_normal_nonzero_inner(*x, depth, seen_phis)
                    }
                    _ => {
                        self.pos_normal_lower_bound(v, depth).is_some()
                            && self.bounded(v, depth).is_some()
                    }
                }
            }
            _ => {
                self.pos_normal_lower_bound(v, depth).is_some()
                    && self.bounded(v, depth).is_some()
            }
        }
    }

    fn finite_normal_nonzero_i32(&self, v: V, depth: u32, seen_phis: &[u32]) -> bool {
        if let Some((32, bits)) = self.int_k(v) {
            return f32::from_bits(bits as u32).is_normal();
        }
        let V::Inst(j) = v else { return false };
        let Some(depth) = depth.checked_sub(1) else {
            return false;
        };
        match &self.insts[j as usize].op {
            Op::Cast(Cast::Bitcast, y)
                if self.types[self.type_of(*y).0 as usize] == TypeDef::Float =>
            {
                self.finite_normal_nonzero_inner(*y, depth, seen_phis)
            }
            Op::Select(_, a, b) => {
                self.finite_normal_nonzero_i32(*a, depth, seen_phis)
                    && self.finite_normal_nonzero_i32(*b, depth, seen_phis)
            }
            Op::Phi(inc) => {
                if seen_phis.contains(&j) {
                    return true;
                }
                if inc.is_empty() || seen_phis.len() >= 8 {
                    return false;
                }
                let mut next_seen = [0u32; 8];
                next_seen[..seen_phis.len()].copy_from_slice(seen_phis);
                next_seen[seen_phis.len()] = j;
                let next_slice = &next_seen[..=seen_phis.len()];
                let mut saw_non_self = false;
                for &(arg, _) in inc {
                    if arg == v || matches!(arg, V::Inst(id) if seen_phis.contains(&id)) {
                        continue;
                    }
                    saw_non_self = true;
                    if !self.finite_normal_nonzero_i32(arg, depth, next_slice) {
                        return false;
                    }
                }
                saw_non_self
            }
            Op::Bin(Bin::And, a, b) => {
                let other = match (self.int_k(*a), self.int_k(*b)) {
                    (Some((32, m)), None) if (m as u32) == 0x7fff_ffff => Some(*b),
                    (None, Some((32, m))) if (m as u32) == 0x7fff_ffff => Some(*a),
                    _ => None,
                };
                other.is_some_and(|x| self.finite_normal_nonzero_i32(x, depth, seen_phis))
            }
            Op::Bin(Bin::Xor, a, b) => {
                let other = match (self.int_k(*a), self.int_k(*b)) {
                    (Some((32, m)), None) if matches!(m as u32, 0 | 0x8000_0000) => Some(*b),
                    (None, Some((32, m))) if matches!(m as u32, 0 | 0x8000_0000) => Some(*a),
                    _ => None,
                };
                other.is_some_and(|x| self.finite_normal_nonzero_i32(x, depth, seen_phis))
            }
            Op::Call(func, args) => {
                let name = self.funcs[*func as usize].name.as_str();
                let Some((_, code)) = args.first().and_then(|&a| self.int_k(a)) else {
                    return false;
                };
                match (name, code, &args[1..]) {
                    ("dx.op.waveReadLaneFirst.i32", 118, [x])
                    | ("dx.op.waveReadLaneAt.i32", 117, [x, _])
                    | ("dx.op.quadReadAcrossX.i32", 123, [x])
                    | ("dx.op.quadReadAcrossY.i32", 124, [x])
                    | ("dx.op.quadReadAcrossDiagonal.i32", 125, [x])
                    | ("dx.op.quadReadLaneAt.i32", 122, [x, _]) => {
                        self.finite_normal_nonzero_i32(*x, depth, seen_phis)
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    fn is_saturate(&self, v: V) -> bool {
        let V::Inst(i) = self.peel_f32_bitcast(v) else {
            return false;
        };
        matches!(
            &self.insts[i as usize].op,
            Op::Call(f, args)
                if args.len() == 2
                    && self.funcs[*f as usize].name == "dx.op.unary.f32"
                    && self.int_k(args[0]).map(|k| k.1) == Some(7)
        )
    }

    fn peel_f32_bitcast(&self, mut v: V) -> V {
        for _ in 0..4 {
            let V::Inst(i) = v else { break };
            if let Op::Cast(Cast::Bitcast, V::Inst(j)) = self.insts[i as usize].op
                && let Op::Cast(Cast::Bitcast, y) = self.insts[j as usize].op
                && self.types[self.type_of(y).0 as usize] == TypeDef::Float
            {
                v = y;
            } else {
                break;
            }
        }
        v
    }

    fn is_fabs_or_non_neg_unbounded(&self, v: V) -> bool {
        let V::Inst(i) = self.peel_f32_bitcast(v) else {
            return false;
        };
        match &self.insts[i as usize].op {
            Op::Call(f, args) if args.len() == 2 && self.funcs[*f as usize].name == "dx.op.unary.f32" => {
                matches!(self.int_k(args[0]).map(|k| k.1), Some(6 | 7))
            }
            Op::Call(f, args) if args.len() == 3 && self.funcs[*f as usize].name == "dx.op.binary.f32" => {
                self.int_k(args[0]).map(|k| k.1) == Some(35)
                    && args[1..].iter().any(|&a| self.float_k(a).is_some_and(|k| k.is_finite() && k >= 0.0))
            }
            _ => false,
        }
    }

    fn is_negated_non_neg_bounded(&self, v: V, depth: u32) -> bool {
        let V::Inst(i) = self.peel_f32_bitcast(v) else {
            return false;
        };
        match self.insts[i as usize].op {
            Op::Bin(Bin::Sub, a, b) if self.float_k(a) == Some(0.0) => {
                self.non_neg_bounded(b, depth).is_some()
            }
            _ => false,
        }
    }

    /// For a float that is provably finite AND non-negative (`0 <= v <= 2^bound`).
    fn non_neg_bounded(&self, v: V, depth: u32) -> Option<f32> {
        self.non_neg_bounded_inner(v, depth, &[])
    }

    fn non_neg_bounded_inner(&self, v: V, depth: u32, seen_phis: &[u32]) -> Option<f32> {
        if let Some(k) = self.float_k(v) {
            return (k.is_finite() && k >= 0.0).then(|| k.max(1e-30).log2().ceil());
        }
        let V::Inst(i) = v else { return None };
        let depth = depth.checked_sub(1)?;
        let held = |b: f32| (b < 126.0).then_some(b);
        if self.types[self.insts[i as usize].ty.0 as usize] != TypeDef::Float {
            return None;
        }
        match &self.insts[i as usize].op {
            Op::Cast(Cast::UiToFp, src) => {
                let bits = self.int_bits(self.type_of(*src))?;
                (bits < 126).then_some(bits as f32)
            }
            Op::Cast(Cast::Bitcast, x) => self.non_neg_bounded_i32_bits(*x, depth, seen_phis),
            Op::Bin(Bin::Mul, a, b) if a == b => held(self.bounded(*a, depth)? * 2.0),
            Op::Bin(Bin::Mul, a, b) => {
                held(self.non_neg_bounded(*a, depth)? + self.non_neg_bounded(*b, depth)?)
            }
            Op::Bin(Bin::Add, a, b) => {
                held(self.non_neg_bounded(*a, depth)?.max(self.non_neg_bounded(*b, depth)?) + 1.0)
            }
            Op::Bin(Bin::SDiv, a, b) => {
                let ba = self.non_neg_bounded(*a, depth)?;
                let lb = self.pos_normal_lower_bound(*b, depth)?;
                held(ba - lb.log2().floor())
            }
            Op::Select(_, a, b) => Some(
                self.non_neg_bounded_inner(*a, depth, seen_phis)?
                    .max(self.non_neg_bounded_inner(*b, depth, seen_phis)?),
            ),
            Op::Phi(inc) => {
                if seen_phis.contains(&i) {
                    return Some(-126.0);
                }
                if inc.is_empty() || seen_phis.len() >= 8 {
                    return None;
                }
                let mut next_seen = [0u32; 8];
                next_seen[..seen_phis.len()].copy_from_slice(seen_phis);
                next_seen[seen_phis.len()] = i;
                let next_slice = &next_seen[..=seen_phis.len()];
                let mut best: Option<f32> = None;
                let mut saw_non_self = false;
                for &(arg, _) in inc {
                    if arg == v || matches!(arg, V::Inst(id) if seen_phis.contains(&id)) {
                        continue;
                    }
                    saw_non_self = true;
                    let ba = self.non_neg_bounded_inner(arg, depth, next_slice)?;
                    best = Some(best.map_or(ba, |cur| cur.max(ba)));
                }
                saw_non_self.then_some(best?)
            }
            Op::Extract(agg, lane) if *lane < 4 => {
                if let V::Inst(j) = *agg
                    && let Op::Call(f, _) = &self.insts[j as usize].op
                    && self.funcs[*f as usize].name.starts_with("dx.op.sampleCmp")
                {
                    return Some(0.0);
                }
                None
            }
            Op::Call(func, args) => {
                let name = self.funcs[*func as usize].name.as_str();
                let (_, code) = self.int_k(*args.first()?)?;
                match (name, code, &args[1..]) {
                    ("dx.op.unary.f32", 7, [_]) => Some(0.0),
                    ("dx.op.unary.f32", 6, [x]) => self.bounded_inner(*x, depth, seen_phis),
                    ("dx.op.unary.f32", 21, [x]) => {
                        if self.is_negated_non_neg_bounded(*x, depth) {
                            Some(0.0)
                        } else {
                            self.bounded(*x, depth).filter(|&b| b <= 6.0).map(|_| 64.0)
                        }
                    }
                    ("dx.op.unary.f32", 24, [x]) => {
                        self.non_neg_bounded(*x, depth).map(|b| (b * 0.5).ceil().max(0.0))
                    }
                    ("dx.op.unary.f32", 25, [x]) => {
                        let lb = self.pos_normal_lower_bound(*x, depth)?;
                        held((-0.5 * lb.log2().floor()).ceil().max(0.0))
                    }
                    ("dx.op.binary.f32", 35, [a, b]) => {
                        let (ba, bb) = (
                            self.bounded_inner(*a, depth, seen_phis)?,
                            self.bounded_inner(*b, depth, seen_phis)?,
                        );
                        (self.non_neg_bounded_inner(*a, depth, seen_phis).is_some()
                            || self.non_neg_bounded_inner(*b, depth, seen_phis).is_some())
                        .then_some(ba.max(bb))
                    }
                    ("dx.op.binary.f32", 36, [a, b]) => {
                        if let (Some(ba), Some(bb)) = (
                            self.non_neg_bounded_inner(*a, depth, seen_phis),
                            self.non_neg_bounded_inner(*b, depth, seen_phis),
                        ) {
                            Some(ba.min(bb))
                        } else if let Some(k) =
                            self.float_k(*b).filter(|k| k.is_finite() && *k >= 0.0)
                            && self.is_fabs_or_non_neg_unbounded(*a)
                        {
                            Some(k.max(1e-30).log2().ceil())
                        } else if let Some(k) =
                            self.float_k(*a).filter(|k| k.is_finite() && *k >= 0.0)
                            && self.is_fabs_or_non_neg_unbounded(*b)
                        {
                            Some(k.max(1e-30).log2().ceil())
                        } else {
                            None
                        }
                    }
                    ("dx.op.tertiary.f32", 46, [a, b, c]) => {
                        let bc = self.non_neg_bounded(*c, depth)?;
                        let bp = if a == b {
                            self.bounded(*a, depth)? * 2.0
                        } else {
                            self.non_neg_bounded(*a, depth)? + self.non_neg_bounded(*b, depth)?
                        };
                        held(bp.max(bc) + 1.0)
                    }
                    ("dx.op.waveReadLaneFirst.f32", 118, [x])
                    | ("dx.op.waveReadLaneAt.f32", 117, [x, _])
                    | ("dx.op.quadReadAcrossX.f32", 123, [x])
                    | ("dx.op.quadReadAcrossY.f32", 124, [x])
                    | ("dx.op.quadReadAcrossDiagonal.f32", 125, [x])
                    | ("dx.op.quadReadLaneAt.f32", 122, [x, _]) => {
                        self.non_neg_bounded_inner(*x, depth, seen_phis)
                    }
                    ("dx.op.waveActiveOp.f32", 119, [x, op_k, _])
                        if matches!(self.int_k(*op_k).map(|k| k.1), Some(2 | 3)) =>
                    {
                        self.non_neg_bounded_inner(*x, depth, seen_phis)
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn non_neg_bounded_i32_bits(&self, v: V, depth: u32, seen_phis: &[u32]) -> Option<f32> {
        if let Some((32, bits)) = self.int_k(v) {
            let k = f32::from_bits(bits as u32);
            return (k.is_finite() && k >= 0.0).then(|| k.max(1e-30).log2().ceil());
        }
        let V::Inst(j) = v else { return None };
        let depth = depth.checked_sub(1)?;
        match &self.insts[j as usize].op {
            Op::Cast(Cast::Bitcast, y)
                if self.types[self.type_of(*y).0 as usize] == TypeDef::Float =>
            {
                self.non_neg_bounded_inner(*y, depth, seen_phis)
            }
            Op::Select(_, a, b) => Some(
                self.non_neg_bounded_i32_bits(*a, depth, seen_phis)?
                    .max(self.non_neg_bounded_i32_bits(*b, depth, seen_phis)?),
            ),
            Op::Phi(inc) => {
                if seen_phis.contains(&j) {
                    return Some(-126.0);
                }
                if inc.is_empty() || seen_phis.len() >= 8 {
                    return None;
                }
                let mut next_seen = [0u32; 8];
                next_seen[..seen_phis.len()].copy_from_slice(seen_phis);
                next_seen[seen_phis.len()] = j;
                let next_slice = &next_seen[..=seen_phis.len()];
                let mut best: Option<f32> = None;
                let mut saw_non_self = false;
                for &(arg, _) in inc {
                    if arg == v || matches!(arg, V::Inst(id) if seen_phis.contains(&id)) {
                        continue;
                    }
                    saw_non_self = true;
                    let ba = self.non_neg_bounded_i32_bits(arg, depth, next_slice)?;
                    best = Some(best.map_or(ba, |cur| cur.max(ba)));
                }
                saw_non_self.then_some(best?)
            }
            Op::Bin(Bin::And, a, b) => {
                let (other, m) = match (self.int_k(*a), self.int_k(*b)) {
                    (Some((32, m)), None) => (*b, m as u32),
                    (None, Some((32, m))) => (*a, m as u32),
                    _ => return None,
                };
                if m & 0x8000_0000 != 0 {
                    return None;
                }
                let exp_bits = (m & 0x7f80_0000) >> 23;
                let mask_bound = (exp_bits < 255).then(|| ((exp_bits as i32) - 126) as f32);
                let inner_bound = self.bounded_i32_bits_inner(other, depth, seen_phis);
                match (mask_bound, inner_bound) {
                    (Some(mb), Some(ib)) => Some(mb.min(ib)),
                    (Some(mb), None) => Some(mb),
                    (None, Some(ib)) => Some(ib),
                    (None, None) => None,
                }
            }
            _ => None,
        }
    }

    /// Finite float bound for an `i32` value carrying `f32` bits (through bitcasts,
    /// selects, non-expanding phis, sign/exponent bit masks, and wave/quad lane reads).
    fn bounded_i32_bits_inner(&self, v: V, depth: u32, seen_phis: &[u32]) -> Option<f32> {
        if let Some((32, bits)) = self.int_k(v) {
            let k = f32::from_bits(bits as u32);
            return k.is_finite().then(|| k.abs().max(1e-30).log2().ceil());
        }
        let V::Inst(j) = v else { return None };
        let depth = depth.checked_sub(1)?;
        match &self.insts[j as usize].op {
            Op::Cast(Cast::Bitcast, y)
                if self.types[self.type_of(*y).0 as usize] == TypeDef::Float =>
            {
                self.bounded_inner(*y, depth, seen_phis)
            }
            Op::Select(_, a, b) => Some(
                self.bounded_i32_bits_inner(*a, depth, seen_phis)?
                    .max(self.bounded_i32_bits_inner(*b, depth, seen_phis)?),
            ),
            Op::Phi(inc) => {
                if seen_phis.contains(&j) {
                    return Some(-126.0);
                }
                if inc.is_empty() || seen_phis.len() >= 8 {
                    return None;
                }
                let mut next_seen = [0u32; 8];
                next_seen[..seen_phis.len()].copy_from_slice(seen_phis);
                next_seen[seen_phis.len()] = j;
                let next_slice = &next_seen[..=seen_phis.len()];
                let mut best: Option<f32> = None;
                let mut saw_non_self = false;
                for &(arg, _) in inc {
                    if arg == v || matches!(arg, V::Inst(id) if seen_phis.contains(&id)) {
                        continue;
                    }
                    saw_non_self = true;
                    let ba = self.bounded_i32_bits_inner(arg, depth, next_slice)?;
                    best = Some(best.map_or(ba, |cur| cur.max(ba)));
                }
                saw_non_self.then_some(best?)
            }
            Op::Bin(Bin::And, a, b) => {
                let (other, m) = match (self.int_k(*a), self.int_k(*b)) {
                    (Some((32, m)), None) => (*b, m as u32),
                    (None, Some((32, m))) => (*a, m as u32),
                    _ => return None,
                };
                let exp_bits = (m & 0x7f80_0000) >> 23;
                let mask_bound = (exp_bits < 255).then(|| ((exp_bits as i32) - 126) as f32);
                let inner_bound = self.bounded_i32_bits_inner(other, depth, seen_phis);
                match (mask_bound, inner_bound) {
                    (Some(mb), Some(ib)) => Some(mb.min(ib)),
                    (Some(mb), None) => Some(mb),
                    (None, Some(ib)) => Some(ib),
                    (None, None) => None,
                }
            }
            Op::Bin(Bin::Xor, a, b) => {
                let other = match (self.int_k(*a), self.int_k(*b)) {
                    (Some((32, m)), None) if matches!(m as u32, 0 | 0x8000_0000) => Some(*b),
                    (None, Some((32, m))) if matches!(m as u32, 0 | 0x8000_0000) => Some(*a),
                    _ => None,
                }?;
                self.bounded_i32_bits_inner(other, depth, seen_phis)
            }
            Op::Call(func, args) => {
                let name = self.funcs[*func as usize].name.as_str();
                let (_, code) = self.int_k(*args.first()?)?;
                match (name, code, &args[1..]) {
                    ("dx.op.waveReadLaneFirst.i32", 118, [x])
                    | ("dx.op.waveReadLaneAt.i32", 117, [x, _])
                    | ("dx.op.quadReadAcrossX.i32", 123, [x])
                    | ("dx.op.quadReadAcrossY.i32", 124, [x])
                    | ("dx.op.quadReadAcrossDiagonal.i32", 125, [x])
                    | ("dx.op.quadReadLaneAt.i32", 122, [x, _]) => {
                        self.bounded_i32_bits_inner(*x, depth, seen_phis)
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// The constant `x` of the integer type `ty`, kept sign-extended as
    /// [`Module::i32`] and [`Module::bool`] keep theirs.
    fn k(&mut self, ty: Ty, bits: u32, x: u64) -> V {
        self.int_const(ty, signed(bits, x & mask(bits)))
    }

    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so).
    fn simplify(&mut self, i: u32, changed: &mut bool) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        match self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                // Floats: `x + 0.0`, `x * 1.0` and the like are not `x` for
                // every `x` (a negative zero, a signalling NaN).
                let bits = self.int_bits(ty)?;
                let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                let all = mask(bits);
                if let (Some(x), Some(y)) = (ka, kb) {
                    // A shift by the width or more and a division by zero
                    // have no defined result: left as they are.
                    let amount = u32::try_from(y).ok().filter(|&y| y < bits);
                    let r = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::Shl => x << amount?,
                        Bin::LShr => x >> amount?,
                        Bin::AShr => (signed(bits, x) >> amount?) as u64,
                        Bin::UDiv if y != 0 => x / y,
                        Bin::URem if y != 0 => x % y,
                        _ => return None,
                    };
                    return Some(self.k(ty, bits, r));
                }
                match (op, ka, kb) {
                    (
                        Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                        _,
                        Some(0),
                    ) => Some(a),
                    (Bin::Add | Bin::Or | Bin::Xor, Some(0), _) => Some(b),
                    (Bin::Mul | Bin::UDiv, _, Some(1)) => Some(a),
                    (Bin::Mul, Some(1), _) => Some(b),
                    (Bin::Mul | Bin::And, _, Some(0)) => Some(b),
                    (Bin::Mul | Bin::And, Some(0), _) => Some(a),
                    (Bin::And, _, Some(m)) if m == all => Some(a),
                    (Bin::And, Some(m), _) if m == all => Some(b),
                    (Bin::Or, _, Some(m)) if m == all => Some(b),
                    (Bin::Or, Some(m), _) if m == all => Some(a),
                    (Bin::And | Bin::Or, _, _) if a == b => Some(a),
                    (Bin::Xor, _, _) if a == b => Some(self.k(ty, bits, 0)),
                    // Associative constant folding for bitwise chains: `(x op c1) op c2 -> x op (c1 op c2)`.
                    (Bin::And | Bin::Or | Bin::Xor, None, Some(c2))
                    | (Bin::And | Bin::Or | Bin::Xor, Some(c2), None) => {
                        let (inner_v, c2) = if kb.is_some() { (a, c2) } else { (b, c2) };
                        let V::Inst(j) = inner_v else { return None };
                        let Op::Bin(op2, x, y) = self.insts[j as usize].op else {
                            return None;
                        };
                        if op2 != op {
                            return None;
                        }
                        let (base, c1) = match (self.int_k(x), self.int_k(y)) {
                            (None, Some((_, c1))) => (x, c1),
                            (Some((_, c1)), None) => (y, c1),
                            _ => return None,
                        };
                        let combined = match op {
                            Bin::And => c1 & c2,
                            Bin::Or => c1 | c2,
                            Bin::Xor => c1 ^ c2,
                            _ => unreachable!(),
                        };
                        if op == Bin::And && combined == 0 {
                            return Some(self.k(ty, bits, 0));
                        }
                        if op == Bin::Or && combined == all {
                            return Some(self.k(ty, bits, all));
                        }
                        if op == Bin::Xor && combined == 0 {
                            return Some(base);
                        }
                        if combined == c1 {
                            return Some(inner_v);
                        }
                        let kc = self.k(ty, bits, combined);
                        self.insts[i as usize].op = Op::Bin(op, base, kc);
                        *changed = true;
                        None
                    }
                    // Complement absorption: `x & ~x -> 0`, `x | ~x -> all`, `(x & y) & x -> x & y`.
                    (Bin::And | Bin::Or, None, None) => {
                        let is_not = |u: V, target: V| -> bool {
                            let V::Inst(j) = u else { return false };
                            match self.insts[j as usize].op {
                                Op::Bin(Bin::Xor, x, y) => {
                                    (x == target && self.int_k(y).is_some_and(|k| k.1 == all))
                                        || (y == target && self.int_k(x).is_some_and(|k| k.1 == all))
                                }
                                _ => false,
                            }
                        };
                        if is_not(a, b) || is_not(b, a) {
                            return Some(self.k(ty, bits, if op == Bin::And { 0 } else { all }));
                        }
                        let contains_term = |u: V, target: V| -> bool {
                            let V::Inst(j) = u else { return false };
                            match self.insts[j as usize].op {
                                Op::Bin(op2, x, y) if op2 == op => x == target || y == target,
                                _ => false,
                            }
                        };
                        if contains_term(a, b) {
                            return Some(a);
                        }
                        if contains_term(b, a) {
                            return Some(b);
                        }
                        None
                    }
                    _ => None,
                }
            }
            Op::Cmp(p, a, b) if p <= pred::TRUE => {
                // Two float constants compare one way (`v_mul_legacy` asks
                // whether its constant factor is zero).
                if let (Some(x), Some(y)) = (self.float_k(a), self.float_k(b)) {
                    let unordered = x.is_nan() || y.is_nan();
                    // Bits 0-2 of a predicate: equal, greater, less; bit 3:
                    // or unordered.
                    let holds = if unordered {
                        p & 8 != 0
                    } else {
                        (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
                    };
                    return Some(self.bool(holds));
                }
                // `Saturate(x)` is always in `[0.0, 1.0]` (never NaN).
                if self.is_saturate(a)
                    && let Some(k) = self.float_k(b).filter(|k| k.is_finite())
                {
                    if k < 0.0 {
                        return Some(self.bool(p & 2 != 0));
                    }
                    if k > 1.0 {
                        return Some(self.bool(p & 4 != 0));
                    }
                }
                if self.is_saturate(b)
                    && let Some(k) = self.float_k(a).filter(|k| k.is_finite())
                {
                    if k < 0.0 {
                        return Some(self.bool(p & 4 != 0));
                    }
                    if k > 1.0 {
                        return Some(self.bool(p & 2 != 0));
                    }
                }
                // Strictly positive normal lower bound (never NaN, `>= lb > 0`) vs `<= 0.0`.
                if self.pos_normal_lower_bound(a, 8).is_some()
                    && self.float_k(b).is_some_and(|k| k.is_finite() && k <= 0.0)
                {
                    return Some(self.bool(p & 2 != 0));
                }
                if self.pos_normal_lower_bound(b, 8).is_some()
                    && self.float_k(a).is_some_and(|k| k.is_finite() && k <= 0.0)
                {
                    return Some(self.bool(p & 4 != 0));
                }
                // Provably finite normal non-zero compared for equality with `0.0`.
                if (p == pred::OEQ || p == pred::UNE)
                    && ((self.float_k(b) == Some(0.0) && self.finite_normal_nonzero(a, 8))
                        || (self.float_k(a) == Some(0.0) && self.finite_normal_nonzero(b, 8)))
                {
                    return Some(self.bool(p == pred::UNE));
                }
                None
            }
            Op::Cmp(p, a, b) => {
                if !(pred::EQ..=pred::SLE).contains(&p) {
                    return None;
                }
                let holds = |x: u64, y: u64, bits: u32| {
                    let (sx, sy) = (signed(bits, x), signed(bits, y));
                    match p {
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IUGT => x > y,
                        pred::IUGE => x >= y,
                        pred::IULT => x < y,
                        pred::IULE => x <= y,
                        pred::SGT => sx > sy,
                        pred::SGE => sx >= sy,
                        pred::SLT => sx < sy,
                        _ => sx <= sy,
                    }
                };
                if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                    return Some(self.bool(holds(x, y, bits)));
                }
                if a == b {
                    return Some(self.bool(holds(0, 0, 32)));
                }
                // A bit widened and tested again is the bit.
                if p == pred::NE
                    && self.int_k(b).is_some_and(|k| k.1 == 0)
                    && let V::Inst(z) = a
                    && let Op::Cast(Cast::ZExt, x) = self.insts[z as usize].op
                    && self.type_of(x) == ty
                {
                    return Some(x);
                }
                None
            }
            Op::Select(c, mut t, mut f) => {
                if let Some((_, c)) = self.int_k(c) {
                    return Some(if c != 0 { t } else { f });
                }
                // Under the same condition an inner select is one of its
                // operands (two guarded writes of one register in a row).
                let mut inner = false;
                while let V::Inst(x) = t
                    && let Op::Select(c2, t2, _) = self.insts[x as usize].op
                    && c2 == c
                {
                    (t, inner) = (t2, true);
                }
                while let V::Inst(x) = f
                    && let Op::Select(c2, _, f2) = self.insts[x as usize].op
                    && c2 == c
                {
                    (f, inner) = (f2, true);
                }
                if t == f {
                    return Some(t);
                }
                if self.int_bits(ty) == Some(1) {
                    match (self.int_k(t).map(|k| k.1), self.int_k(f).map(|k| k.1)) {
                        (Some(1), Some(0)) => return Some(c),
                        (Some(0), Some(1)) => {
                            let yes = self.bool(true);
                            self.insts[i as usize].op = Op::Bin(Bin::Xor, c, yes);
                            *changed = true;
                            return None;
                        }
                        (None, Some(0)) => {
                            if t == c {
                                return Some(c);
                            }
                            self.insts[i as usize].op = Op::Bin(Bin::And, c, t);
                            *changed = true;
                            return None;
                        }
                        (Some(1), None) => {
                            if f == c {
                                return Some(c);
                            }
                            self.insts[i as usize].op = Op::Bin(Bin::Or, c, f);
                            *changed = true;
                            return None;
                        }
                        _ => {}
                    }
                }
                // Post-lowering `legacy_mul` folding:
                // `select(fcmp oeq asked, 0.0, +0.0, fmul(a, b))` collapses to `fmul(a, b)`
                // once `REUSE`/`FACTS`/`simplify_guarded_selects` expose `a == b`, a finite
                // non-zero constant factor, or two provably finite (`bounded`) factors.
                if self.types[ty.0 as usize] == TypeDef::Float
                    && self.float_k(t).is_some_and(|k| k.to_bits() == 0)
                    && let V::Inst(m_id) = f
                    && let Op::Bin(Bin::Mul, a, b) = self.insts[m_id as usize].op
                    && let V::Inst(cmp_id) = c
                    && let Op::Cmp(pred::OEQ, lhs, rhs) = self.insts[cmp_id as usize].op
                {
                    let asked = if self.float_k(rhs) == Some(0.0) {
                        Some(lhs)
                    } else if self.float_k(lhs) == Some(0.0) {
                        Some(rhs)
                    } else {
                        None
                    };
                    if let Some(asked) = asked {
                        let tested = self.legacy_mul_zero_test_mask(asked, a, b);
                        if tested != 0 {
                            if (self.float_k(a) == Some(0.0) && (tested & 1 != 0))
                                || (self.float_k(b) == Some(0.0) && (tested & 2 != 0))
                            {
                                return Some(t);
                            }
                            if a == b
                                || self.finite_normal_nonzero(a, 12)
                                || self.finite_normal_nonzero(b, 12)
                                || (self.bounded(a, 12).is_some() && self.bounded(b, 12).is_some())
                            {
                                return Some(f);
                            }
                        }
                    }
                }
                if inner {
                    self.insts[i as usize].op = Op::Select(c, t, f);
                    *changed = true;
                }
                None
            }
            Op::Cast(op, x) => {
                let from = self.type_of(x);
                let through = match x {
                    V::Inst(y) => match self.insts[y as usize].op {
                        Op::Cast(op2, z) => Some((op2, z)),
                        _ => None,
                    },
                    _ => None,
                };
                match op {
                    Cast::Bitcast => {
                        if from == ty {
                            return Some(x);
                        }
                        // There and back: the bits are the same.
                        if let Some((Cast::Bitcast, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        let V::Const(c) = x else { return None };
                        let to_float = matches!(self.types[ty.0 as usize], TypeDef::Float);
                        match self.consts[c as usize].1 {
                            Const::Int(bits) if to_float && self.int_bits(from) == Some(32) => {
                                Some(self.f32(bits as u32))
                            }
                            Const::Float(bits) if self.int_bits(ty) == Some(32) => {
                                Some(self.int_const(ty, i64::from(bits as i32)))
                            }
                            _ => None,
                        }
                    }
                    Cast::ZExt | Cast::SExt | Cast::Trunc => {
                        let to = self.int_bits(ty)?;
                        if let Some((bits, k)) = self.int_k(x) {
                            let k = if op == Cast::SExt {
                                signed(bits, k) as u64
                            } else {
                                k
                            };
                            return Some(self.k(ty, to, k));
                        }
                        // Widened and narrowed again.
                        if op == Cast::Trunc
                            && let Some((Cast::ZExt | Cast::SExt, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        None
                    }
                    _ => None,
                }
            }
            Op::Call(func, ref args) => {
                let name = self.funcs[func as usize].name.as_str();
                let (_, code) = self.int_k(*args.first()?)?;
                match (name, code, &args[1..]) {
                    // `FAbs(FAbs(x)) == FAbs(x)` and `FAbs(Saturate(x)) == Saturate(x)`.
                    ("dx.op.unary.f32", 6, &[x]) => {
                        if let V::Inst(j) = x
                            && let Op::Call(f2, a2) = &self.insts[j as usize].op
                            && self.funcs[*f2 as usize].name == "dx.op.unary.f32"
                            && a2.len() == 2
                            && matches!(self.int_k(a2[0]).map(|k| k.1), Some(6 | 7))
                        {
                            Some(x)
                        } else {
                            None
                        }
                    }
                    // `Saturate(Saturate(x)) == Saturate(x)`.
                    ("dx.op.unary.f32", 7, &[x]) => {
                        if let V::Inst(j) = x
                            && let Op::Call(f2, a2) = &self.insts[j as usize].op
                            && self.funcs[*f2 as usize].name == "dx.op.unary.f32"
                            && a2.len() == 2
                            && self.int_k(a2[0]).map(|k| k.1) == Some(7)
                        {
                            Some(x)
                        } else {
                            None
                        }
                    }
                    // `FMax(x, x) == x`, `FMin(x, x) == x` (exact for all IEEE floats incl. NaN/-0.0).
                    ("dx.op.binary.f32", 35 | 36, &[a, b]) if a == b => Some(a),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Unwraps an `FAbs` (`dx.op.unary.f32` opcode 6) if present.
    fn strip_fabs(&self, v: V) -> V {
        if let V::Inst(i) = v
            && let Op::Call(f, args) = &self.insts[i as usize].op
            && self.funcs[*f as usize].name == "dx.op.unary.f32"
            && args.len() == 2
            && self.int_k(args[0]).map(|k| k.1) == Some(6)
        {
            return args[1];
        }
        v
    }

    /// Bitmask of which factors of `fmul(a, b)` are zero-checked by `asked`:
    /// bit 0 (`1`) = tests `a`, bit 1 (`2`) = tests `b`, `0` = not a match.
    fn legacy_mul_zero_test_mask(&self, asked: V, a: V, b: V) -> u8 {
        let base = self.strip_fabs(asked);
        let mut mask = 0u8;
        if base == a {
            mask |= 1;
        }
        if base == b {
            mask |= 2;
        }
        if mask != 0 {
            return mask;
        }
        if let V::Inst(i) = asked
            && let Op::Call(f, args) = &self.insts[i as usize].op
            && self.funcs[*f as usize].name == "dx.op.binary.f32"
            && args.len() == 3
            && self.int_k(args[0]).map(|k| k.1) == Some(36)
        {
            let non_neg = |u: V| {
                self.is_fabs_or_non_neg_unbounded(u)
                    || self.float_k(u).is_some_and(|k| k >= 0.0)
            };
            if non_neg(args[1]) && non_neg(args[2]) {
                let x = self.strip_fabs(args[1]);
                let y = self.strip_fabs(args[2]);
                if (x == a && y == b) || (x == b && y == a) {
                    return 3;
                }
            }
        }
        0
    }

    /// What kind of instruction `i` is for merging.
    fn class(&self, effects: &[Effect], i: u32) -> Effect {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => Effect::Pure,
            Op::Load(p) => {
                // A constant table reads the same whatever is stored.
                let base = match *p {
                    V::Inst(g) => match &self.insts[g as usize].op {
                        Op::Gep(_, base, _) => *base,
                        _ => *p,
                    },
                    _ => *p,
                };
                match base {
                    V::Global(g) if self.globals[g as usize].init.is_some() => Effect::Pure,
                    _ => Effect::Reads,
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Effect::Writes,
            Op::Phi(_) | Op::Alloca(..) => Effect::Lanes,
            Op::Call(f, _) => effects[*f as usize],
        }
    }

    fn key(&self, i: u32) -> Option<Key> {
        let inst = &self.insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                // Integer sums, products and bit operations whichever way
                // round; float ones as written (which NaN an operation of
                // two NaNs gives is the hardware's choice by operand).
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && self.int_bits(inst.ty).is_some();
                let (a, b) = if commutes && b < a {
                    (*b, *a)
                } else {
                    (*a, *b)
                };
                Key::Bin(*op as u8, a, b)
            }
            Op::Cast(op, v) => Key::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => Key::Cmp(*p, *a, *b),
            Op::Select(c, t, f) => Key::Select(*c, *t, *f),
            Op::Extract(a, n) => Key::Extract(*a, *n),
            Op::Call(f, args) => Key::Call(*f, args.clone()),
            Op::Gep(ty, p, idx) => Key::Gep(*ty, *p, idx.clone()),
            Op::Load(p) => Key::Load(*p),
            _ => return None,
        })
    }

    /// [`FOLD`], [`REUSE`], [`FACTS`] and [`LOADS`]: one walk over the
    /// dominator tree. Returns whether anything changed.
    fn merge(&mut self, passes: u32) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut changed = false;
        // Joins of one value: until none is left (one gone can leave
        // another with one value).
        if passes & FOLD != 0 {
            let mut again = true;
            while again {
                again = false;
                for &b in &tree.order {
                    for &p in &self.blocks[b].phis {
                        if repl[p as usize].is_some() {
                            continue;
                        }
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            continue;
                        };
                        let mut one = None;
                        let mut same = true;
                        for &(v, _) in incoming {
                            let v = resolve(&repl, v);
                            if v == V::Inst(p) {
                                continue;
                            }
                            match one {
                                None => one = Some(v),
                                Some(o) if o == v => {}
                                Some(_) => same = false,
                            }
                        }
                        if let (true, Some(v)) = (same, one) {
                            repl[p as usize] = Some(v);
                            again = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        // The values every path to the block being walked has computed
        // (those of the blocks above it in the tree, and its own so far).
        let mut known: HashMap<Key, V> = HashMap::new();
        // Same-block only CSE for zero-cost casts (`bitcast`) and `@lds` GEPs so
        // pre-loop bitcasts/GEPs are not hoisted across loops (preventing GRF spill).
        let mut local_known: HashMap<Key, V> = HashMap::new();
        // The reads of the block being walked since its last store.
        let mut read: HashMap<Key, V> = HashMap::new();
        // Wave/quad lane operations in the current block (unaffected by memory writes).
        let mut lanes: HashMap<Key, V> = HashMap::new();
        let mut facts = Facts::default();
        let (yes, no) = (self.bool(true), self.bool(false));
        enum Step {
            Enter(usize),
            Leave(Vec<Key>, Learned),
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(keys, learned) => {
                    for k in keys {
                        known.remove(&k);
                    }
                    for v in learned.bits {
                        facts.bits.remove(&v);
                    }
                    for k in learned.compares {
                        facts.compares.remove(&k);
                    }
                    continue;
                }
            };
            let mut added = Vec::new();
            // Reached from one block alone, by one side of its branch: the
            // condition is that side's, here and in every block below.
            let mut learned = Learned::default();
            if passes & FACTS != 0
                && let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.learn(resolve(&repl, c), b == t, &mut facts, &mut learned, 8);
            }
            let known_bit = |facts: &Facts, v: V| match facts.bits.get(&v) {
                Some(true) => yes,
                Some(false) => no,
                None => v,
            };
            local_known.clear();
            read.clear();
            lanes.clear();
            // Two joins of the same values from the same blocks are one.
            if passes & REUSE != 0 && self.blocks[b].phis.len() > 1 {
                let mut joins: HashMap<Vec<(usize, V)>, V> = HashMap::new();
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let ty = self.insts[p as usize].ty;
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    let mut key: Vec<(usize, V)> = incoming
                        .iter()
                        .map(|&(v, from)| (from, resolve(&repl, v)))
                        .collect();
                    key.sort();
                    // The type too: an undefined value of one type is not
                    // that of another.
                    key.push((ty.0 as usize, V::Global(u32::MAX)));
                    match joins.get(&key) {
                        Some(&first) => {
                            repl[p as usize] = Some(first);
                            changed = true;
                        }
                        None => {
                            joins.insert(key, V::Inst(p));
                        }
                    }
                }
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            for i in body {
                map_operands(&mut self.insts[i as usize].op, |v| {
                    let v = resolve(&repl, v);
                    let bit = known_bit(&facts, v);
                    changed |= bit != v;
                    bit
                });
                if let Op::Cmp(p, x, y) = self.insts[i as usize].op
                    && let Some(&holds) = facts.compares.get(&(p, x, y))
                {
                    repl[i as usize] = Some(if holds { yes } else { no });
                    changed = true;
                    continue;
                }
                if passes & FOLD != 0
                    && let Some(v) = self.simplify(i, &mut changed)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                if passes & REUSE != 0
                    && super::super::guard_simp_on()
                    && let Op::Bin(Bin::And, orig_a, orig_b) = self.insts[i as usize].op
                    && self.int_bits(self.insts[i as usize].ty) == Some(1)
                {
                    let mut leaves: Vec<V> = Vec::new();
                    let mut stack = vec![orig_b, orig_a];
                    while let Some(v) = stack.pop() {
                        if leaves.len() >= 64 {
                            leaves.clear();
                            break;
                        }
                        if let V::Inst(id) = v
                            && let Op::Bin(Bin::And, x, y) = self.insts[id as usize].op
                        {
                            stack.push(y);
                            stack.push(x);
                        } else if !leaves.contains(&v) {
                            leaves.push(v);
                        }
                    }
                    if leaves.len() == 1 {
                        repl[i as usize] = Some(leaves[0]);
                        changed = true;
                        continue;
                    }
                    if leaves.len() >= 3 {
                        let mut acc = leaves[0];
                        let mut idx = 1;
                        while idx + 1 < leaves.len() {
                            let next = leaves[idx];
                            let (ka, kb) = if acc <= next { (acc, next) } else { (next, acc) };
                            if let Some(&hit) = known.get(&Key::Bin(Bin::And as u8, ka, kb)) {
                                acc = hit;
                                idx += 1;
                            } else {
                                break;
                            }
                        }
                        if idx + 1 == leaves.len() {
                            let last = leaves[idx];
                            if (acc, last) != (orig_a, orig_b) && (last, acc) != (orig_a, orig_b) {
                                self.insts[i as usize].op = Op::Bin(Bin::And, acc, last);
                                changed = true;
                            }
                        }
                    }
                }
                let class = self.class(&effects, i);
                if passes & REUSE != 0
                    && class == Effect::Pure
                    && let Some(key) = self.key(i)
                {
                    let local_only = matches!(self.insts[i as usize].op, Op::Cast(Cast::Bitcast, _))
                        || matches!(
                            self.insts[i as usize].op,
                            Op::Gep(_, V::Global(g), _) if self.globals[g as usize].init.is_none()
                        );
                    if local_only {
                        if let Some(&first) = local_known.get(&key) {
                            repl[i as usize] = Some(first);
                            changed = true;
                            continue;
                        }
                        local_known.insert(key, V::Inst(i));
                    } else {
                        if let Some(&first) = known.get(&key) {
                            repl[i as usize] = Some(first);
                            changed = true;
                            continue;
                        }
                        known.insert(key.clone(), V::Inst(i));
                        added.push(key);
                    }
                }
                // Reads of memory (cleared on writes) and wave/quad ops (block-local,
                // unaffected by memory stores since active lanes do not change inside a block).
                if passes & LOADS != 0
                    && class == Effect::Reads
                    && let Some(key) = self.key(i)
                {
                    if let Some(&first) = read.get(&key) {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                    read.insert(key, V::Inst(i));
                }
                if passes & LOADS != 0
                    && class == Effect::Lanes
                    && let Some(key) = self.key(i)
                {
                    if let Some(&first) = lanes.get(&key) {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                    lanes.insert(key, V::Inst(i));
                }
                if class == Effect::Writes {
                    read.clear();
                }
                kept.push(i);
            }
            self.blocks[b].body = kept;
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                let c = known_bit(&facts, resolve(&repl, c));
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
            }
            steps.push(Step::Leave(added, learned));
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c));
            }
        }
        if !changed {
            return false;
        }
        // Everything that read a replaced value reads its replacement
        // (joins read values from blocks walked after them).
        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// Simplifies same-guard and implied-guard `select` chains within each block via
    /// linear-time reverse guard-observation dataflow: for every pure instruction `u`
    /// in block `b`, computes the intersection of guard facts (`i1` values known true
    /// or false, decomposing `and`/`or`/`xor`/BDD-`select` guards) holding on every
    /// lane where `u`'s result can be observed, then bypasses implied `select`s and
    /// folds implied boolean operands. Kills dead old-register live ranges across
    /// arbitrarily deep multi-use guarded instruction runs.
    fn simplify_guarded_selects(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let reached = self.reached();
        let n_insts = self.insts.len();
        let mut inst_block: Vec<Option<(usize, usize)>> = vec![None; n_insts];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for (pos, &i) in blk.body.iter().enumerate() {
                inst_block[i as usize] = Some((b, pos));
            }
        }
        let is_pure_rewritable = |m: &Module, id: u32| -> bool {
            match &m.insts[id as usize].op {
                Op::Bin(op, ..) => !matches!(op, Bin::UDiv | Bin::SDiv | Bin::URem),
                Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => true,
                Op::Call(f, _) => effects[*f as usize] == Effect::Pure,
                _ => false,
            }
        };
        // Mark instructions observed outside their defining block, in phis/terminators,
        // or as operands of non-pure-rewritable instructions.
        let mut ext_observed = vec![false; n_insts];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(id) = v {
                        ext_observed[id as usize] = true;
                    }
                });
            }
            for &i in &blk.body {
                let pure = is_pure_rewritable(self, i);
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(id) = v
                        && (!pure || inst_block[id as usize].is_none_or(|(bb, _)| bb != b))
                    {
                        ext_observed[id as usize] = true;
                    }
                });
            }
            if let Some(Term::CondBr(c, ..)) = blk.term
                && let V::Inst(id) = c
            {
                ext_observed[id as usize] = true;
            }
        }

        const MAX_FACTS: usize = 24;
        fn expand_facts(m: &Module, g: V, want: bool, trues: &mut Vec<V>, falses: &mut Vec<V>) {
            let mut stack = vec![(g, want)];
            while let Some((v, w)) = stack.pop() {
                if trues.len() + falses.len() >= MAX_FACTS {
                    break;
                }
                let list = if w { &mut *trues } else { &mut *falses };
                if list.contains(&v) {
                    continue;
                }
                list.push(v);
                let V::Inst(id) = v else { continue };
                let ty = m.insts[id as usize].ty;
                match m.insts[id as usize].op {
                    Op::Bin(Bin::And, a, b) if w => {
                        stack.push((a, true));
                        stack.push((b, true));
                    }
                    Op::Bin(Bin::Or, a, b) if !w => {
                        stack.push((a, false));
                        stack.push((b, false));
                    }
                    Op::Bin(Bin::Xor, a, b) if m.int_bits(ty) == Some(1) => {
                        if m.int_k(a).is_some_and(|k| k.1 == 1) {
                            stack.push((b, !w));
                        } else if m.int_k(b).is_some_and(|k| k.1 == 1) {
                            stack.push((a, !w));
                        }
                    }
                    Op::Select(c, t, f) if m.int_bits(ty) == Some(1) => {
                        match (m.int_k(t).map(|k| k.1), m.int_k(f).map(|k| k.1)) {
                            (Some(0), None) if w => {
                                stack.push((c, false));
                                stack.push((f, true));
                            }
                            (None, Some(0)) if w => {
                                stack.push((c, true));
                                stack.push((t, true));
                            }
                            (Some(1), None) if !w => {
                                stack.push((c, false));
                                stack.push((f, false));
                            }
                            (None, Some(1)) if !w => {
                                stack.push((c, true));
                                stack.push((t, false));
                            }
                            _ => {}
                        }
                    }
                    _ => {}
                }
            }
        }

        fn eval_guard(m: &Module, v: V, trues: &[V], falses: &[V], depth: u32) -> Option<bool> {
            if trues.contains(&v) {
                return Some(true);
            }
            if falses.contains(&v) {
                return Some(false);
            }
            if let Some((1, k)) = m.int_k(v) {
                return Some(k != 0);
            }
            let depth = depth.checked_sub(1)?;
            let V::Inst(id) = v else { return None };
            let ty = m.insts[id as usize].ty;
            if m.int_bits(ty) != Some(1) {
                return None;
            }
            match m.insts[id as usize].op {
                Op::Bin(Bin::And, a, b) => {
                    let ea = eval_guard(m, a, trues, falses, depth);
                    if ea == Some(false) {
                        return Some(false);
                    }
                    let eb = eval_guard(m, b, trues, falses, depth);
                    match (ea, eb) {
                        (_, Some(false)) => Some(false),
                        (Some(true), Some(true)) => Some(true),
                        _ => None,
                    }
                }
                Op::Bin(Bin::Or, a, b) => {
                    let ea = eval_guard(m, a, trues, falses, depth);
                    if ea == Some(true) {
                        return Some(true);
                    }
                    let eb = eval_guard(m, b, trues, falses, depth);
                    match (ea, eb) {
                        (_, Some(true)) => Some(true),
                        (Some(false), Some(false)) => Some(false),
                        _ => None,
                    }
                }
                Op::Bin(Bin::Xor, a, b) => {
                    if m.int_k(a).is_some_and(|k| k.1 == 1) {
                        eval_guard(m, b, trues, falses, depth).map(|x| !x)
                    } else if m.int_k(b).is_some_and(|k| k.1 == 1) {
                        eval_guard(m, a, trues, falses, depth).map(|x| !x)
                    } else {
                        None
                    }
                }
                Op::Select(c, t, f) => {
                    if let Some(ec) = eval_guard(m, c, trues, falses, depth) {
                        return eval_guard(m, if ec { t } else { f }, trues, falses, depth);
                    }
                    match (m.int_k(t).map(|k| k.1), m.int_k(f).map(|k| k.1)) {
                        (Some(0), None) => {
                            if eval_guard(m, f, trues, falses, depth) == Some(false) {
                                Some(false)
                            } else {
                                None
                            }
                        }
                        (None, Some(0)) => {
                            if eval_guard(m, t, trues, falses, depth) == Some(false) {
                                Some(false)
                            } else {
                                None
                            }
                        }
                        (Some(1), None) => {
                            if eval_guard(m, f, trues, falses, depth) == Some(true) {
                                Some(true)
                            } else {
                                None
                            }
                        }
                        (None, Some(1)) => {
                            if eval_guard(m, t, trues, falses, depth) == Some(true) {
                                Some(true)
                            } else {
                                None
                            }
                        }
                        _ => None,
                    }
                }
                _ => None,
            }
        }

        #[derive(Clone, Default)]
        struct GuardSet {
            active: bool,
            trues: Vec<V>,
            falses: Vec<V>,
        }
        impl GuardSet {
            fn merge(&mut self, trues: &[V], falses: &[V]) {
                if !self.active {
                    self.active = true;
                    self.trues.extend_from_slice(trues);
                    self.falses.extend_from_slice(falses);
                } else {
                    if !self.trues.is_empty() {
                        self.trues.retain(|v| trues.contains(v));
                    }
                    if !self.falses.is_empty() {
                        self.falses.retain(|v| falses.contains(v));
                    }
                }
            }
        }

        let (yes, no) = (self.bool(true), self.bool(false));
        let mut changed = false;
        let mut obs: Vec<GuardSet> = Vec::new();
        let mut tmp_t: Vec<V> = Vec::with_capacity(MAX_FACTS);
        let mut tmp_f: Vec<V> = Vec::with_capacity(MAX_FACTS);
        let mut cond_rewrites: Vec<(u32, V)> = Vec::new();
        let mut arm_rewrites: Vec<(u32, usize, V)> = Vec::new();
        let mut op_rewrites: Vec<(u32, Vec<(V, V)>)> = Vec::new();

        for b in 0..self.blocks.len() {
            if !reached[b] {
                continue;
            }
            let body_len = self.blocks[b].body.len();
            if body_len == 0 {
                continue;
            }
            obs.clear();
            obs.resize_with(body_len, GuardSet::default);
            for (pos, &id) in self.blocks[b].body.iter().enumerate() {
                if ext_observed[id as usize] {
                    obs[pos].active = true;
                }
            }
            // Reverse intra-block guard-observation sweep.
            for pos in (0..body_len).rev() {
                if !obs[pos].active {
                    continue;
                }
                let u = self.blocks[b].body[pos];
                if !is_pure_rewritable(self, u) {
                    continue;
                }
                match self.insts[u as usize].op {
                    Op::Select(g, t, f) => {
                        let (base_t, base_f) = (obs[pos].trues.clone(), obs[pos].falses.clone());
                        if let V::Inst(gid) = g
                            && let Some((bb, gp)) = inst_block[gid as usize]
                            && bb == b
                        {
                            obs[gp].merge(&base_t, &base_f);
                        }
                        for (arm, want) in [(t, true), (f, false)] {
                            if let V::Inst(aid) = arm
                                && let Some((bb, ap)) = inst_block[aid as usize]
                                && bb == b
                            {
                                tmp_t.clear();
                                tmp_f.clear();
                                tmp_t.extend_from_slice(&base_t);
                                tmp_f.extend_from_slice(&base_f);
                                expand_facts(self, g, want, &mut tmp_t, &mut tmp_f);
                                obs[ap].merge(&tmp_t, &tmp_f);
                            }
                        }
                    }
                    _ => {
                        let (base_t, base_f) = (obs[pos].trues.clone(), obs[pos].falses.clone());
                        for_each_operand(&self.insts[u as usize].op, |v| {
                            if let V::Inst(id) = v
                                && let Some((bb, ip)) = inst_block[id as usize]
                                && bb == b
                            {
                                obs[ip].merge(&base_t, &base_f);
                            }
                        });
                    }
                }
            }

            // Collect all sound rewrites against the unmodified block IR, then apply.
            cond_rewrites.clear();
            arm_rewrites.clear();
            op_rewrites.clear();
            for pos in 0..body_len {
                if !obs[pos].active {
                    continue;
                }
                let u = self.blocks[b].body[pos];
                if !is_pure_rewritable(self, u) {
                    continue;
                }
                let (trues, falses) = (&obs[pos].trues, &obs[pos].falses);
                if let Op::Select(g, t, f) = self.insts[u as usize].op {
                    if (!trues.is_empty() || !falses.is_empty())
                        && let Some(val) = eval_guard(self, g, trues, falses, 6)
                    {
                        let kv = if val { yes } else { no };
                        if g != kv {
                            cond_rewrites.push((u, kv));
                        }
                        continue;
                    }
                    for (arm_idx, (arm, want)) in [(t, true), (f, false)].into_iter().enumerate() {
                        let V::Inst(sid) = arm else { continue };
                        let Op::Select(g2, a, b2) = self.insts[sid as usize].op else {
                            continue;
                        };
                        tmp_t.clear();
                        tmp_f.clear();
                        tmp_t.extend_from_slice(trues);
                        tmp_f.extend_from_slice(falses);
                        expand_facts(self, g, want, &mut tmp_t, &mut tmp_f);
                        if let Some(val) = eval_guard(self, g2, &tmp_t, &tmp_f, 6) {
                            let repl = if val { a } else { b2 };
                            if repl != arm {
                                arm_rewrites.push((u, arm_idx, repl));
                            }
                        }
                    }
                } else if !trues.is_empty() || !falses.is_empty() {
                    let is_i1_bin = matches!(
                        self.insts[u as usize].op,
                        Op::Bin(Bin::And | Bin::Or | Bin::Xor, ..)
                    ) && self.int_bits(self.insts[u as usize].ty) == Some(1);
                    let mut pairs: Vec<(V, V)> = Vec::new();
                    for_each_operand(&self.insts[u as usize].op, |v| {
                        let V::Inst(sid) = v else { return };
                        if let Op::Select(g2, a, b2) = self.insts[sid as usize].op {
                            if let Some(val) = eval_guard(self, g2, trues, falses, 6) {
                                let repl = if val { a } else { b2 };
                                if repl != v && !pairs.iter().any(|&(o, _)| o == v) {
                                    pairs.push((v, repl));
                                }
                            }
                        } else if is_i1_bin
                            && let Some(val) = eval_guard(self, v, trues, falses, 4)
                        {
                            let repl = if val { yes } else { no };
                            if repl != v && !pairs.iter().any(|&(o, _)| o == v) {
                                pairs.push((v, repl));
                            }
                        }
                    });
                    if !pairs.is_empty() {
                        op_rewrites.push((u, pairs));
                    }
                }
            }

            for &(u, kv) in &cond_rewrites {
                if let Op::Select(ref mut gc, _, _) = self.insts[u as usize].op
                    && *gc != kv
                {
                    *gc = kv;
                    changed = true;
                }
            }
            for &(u, arm_idx, repl) in &arm_rewrites {
                if let Op::Select(_, ref mut rt, ref mut rf) = self.insts[u as usize].op {
                    let slot = if arm_idx == 0 { rt } else { rf };
                    if *slot != repl {
                        *slot = repl;
                        changed = true;
                    }
                }
            }
            for (u, pairs) in &op_rewrites {
                map_operands(&mut self.insts[*u as usize].op, |v| {
                    if let Some(&(_, repl)) = pairs.iter().find(|&&(old, _)| old == v) {
                        changed = true;
                        repl
                    } else {
                        v
                    }
                });
            }
        }
        changed
    }

    /// [`FOLD`]: a branch on a constant goes one way. The side not taken
    /// loses the branching block's values at its joins, and so do the joins
    /// of blocks that nothing reaches any more. Returns whether a branch
    /// changed.
    fn prune(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                continue;
            };
            // Both sides one block: two edges into it, left as they are.
            if t == f {
                continue;
            }
            let Some((_, k)) = self.int_k(c) else {
                continue;
            };
            let (taken, not) = if k != 0 { (t, f) } else { (f, t) };
            self.blocks[b].term = Some(Term::Br(taken));
            changed = true;
            for n in 0..self.blocks[not].phis.len() {
                let p = self.blocks[not].phis[n];
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.retain(|&(_, from)| from != b);
                }
            }
        }
        if !changed {
            return false;
        }
        let reached = self.reached();
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for (_, blk) in blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &mut insts[p as usize].op {
                    incoming.retain(|&(_, from)| reached[from]);
                }
            }
        }
        true
    }

    /// Whether instruction `i` must stay whatever reads it.
    fn has_effect(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
            _ => false,
        }
    }

    /// [`DEAD`]: keeps the instructions with an effect, the branch
    /// conditions, and what they read, transitively; the rest leave their
    /// blocks. Blocks no branch reaches are emptied (they are not written).
    pub(crate) fn drop_dead(&mut self) {
        let effects = self.effects();
        let reached = self.reached();
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.has_effect(&effects, i) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b] {
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
            } else {
                blk.body.clear();
                blk.phis.clear();
            }
        }
        self.drop_unused_functions();
        self.drop_unused_tables();
    }

    /// Lower bound on the number of trailing zero bits of an `i32` value (`0..=32`),
    /// proving power-of-two byte alignment (`>= 4` proves 16-byte alignment even under
    /// 32-bit wrapping arithmetic).
    fn known_trailing_zeros(&self, v: V, depth: u32) -> u32 {
        if let Some((32, k)) = self.int_k(v) {
            return (k as u32).trailing_zeros();
        }
        let V::Inst(i) = v else { return 0 };
        let Some(depth) = depth.checked_sub(1) else {
            return 0;
        };
        match self.insts[i as usize].op {
            Op::Bin(Bin::Shl, x, s) => {
                if let Some((_, sh)) = self.int_k(s)
                    && sh < 32
                {
                    (self.known_trailing_zeros(x, depth) + sh as u32).min(32)
                } else {
                    0
                }
            }
            Op::Bin(Bin::Mul, a, b) => {
                (self.known_trailing_zeros(a, depth) + self.known_trailing_zeros(b, depth)).min(32)
            }
            Op::Bin(Bin::Add | Bin::Sub | Bin::Or | Bin::Xor, a, b) => {
                self.known_trailing_zeros(a, depth)
                    .min(self.known_trailing_zeros(b, depth))
            }
            Op::Bin(Bin::And, a, b) => self
                .known_trailing_zeros(a, depth)
                .max(self.known_trailing_zeros(b, depth)),
            Op::Select(_, a, b) => self
                .known_trailing_zeros(a, depth)
                .min(self.known_trailing_zeros(b, depth)),
            _ => 0,
        }
    }

    /// Decomposes an `i32` byte-offset expression into a canonical sorted list of
    /// non-constant additive terms and a summed constant byte offset.
    fn decompose_byte_offset(&self, v: V) -> (Vec<V>, u32) {
        let mut terms: Vec<V> = Vec::new();
        let mut const_off = 0u32;
        let mut stack = vec![(v, 0u32)];
        while let Some((cur, depth)) = stack.pop() {
            if let Some((32, k)) = self.int_k(cur) {
                const_off = const_off.wrapping_add(k as u32);
                continue;
            }
            if depth < 8
                && let V::Inst(i) = cur
            {
                match self.insts[i as usize].op {
                    Op::Bin(Bin::Add, a, b) => {
                        stack.push((a, depth + 1));
                        stack.push((b, depth + 1));
                        continue;
                    }
                    Op::Bin(Bin::Or, a, b) => {
                        // `x | k` where `x` has all bits of `k` provably zero equals `x + k`.
                        if let Some((32, k)) = self.int_k(b)
                            && (k as u32) < 16
                            && self.known_trailing_zeros(a, 6) >= 4
                        {
                            const_off = const_off.wrapping_add(k as u32);
                            stack.push((a, depth + 1));
                            continue;
                        }
                        if let Some((32, k)) = self.int_k(a)
                            && (k as u32) < 16
                            && self.known_trailing_zeros(b, 6) >= 4
                        {
                            const_off = const_off.wrapping_add(k as u32);
                            stack.push((b, depth + 1));
                            continue;
                        }
                    }
                    _ => {}
                }
            }
            terms.push(cur);
        }
        terms.sort_unstable();
        (terms, const_off)
    }

    /// Whether `h` is a uniform, read-only SRV `ByteAddressBuffer` handle (`kind & 0xFF == 11`,
    /// UAV bit `0x1000` clear, `nonUniformIndex == false`).
    fn is_readonly_uniform_raw_srv(&self, h: V) -> bool {
        let V::Inst(ann_id) = h else { return false };
        let Op::Call(f, args) = &self.insts[ann_id as usize].op else {
            return false;
        };
        if self.funcs[*f as usize].name != "dx.op.annotateHandle" || args.len() < 3 {
            return false;
        }
        let V::Const(props) = args[2] else {
            return false;
        };
        let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
            return false;
        };
        let Some(Const::Int(kind)) = fields.first().map(|&c| &self.consts[c as usize].1) else {
            return false;
        };
        if (kind & 0xFF) != 11 || (kind & 0x1000) != 0 {
            return false;
        }
        let V::Inst(ch_id) = args[1] else {
            return false;
        };
        let Op::Call(cf, cargs) = &self.insts[ch_id as usize].op else {
            return false;
        };
        let cname = self.funcs[*cf as usize].name.as_str();
        if cname != "dx.op.createHandleFromHeap" && cname != "dx.op.createHandleFromBinding" {
            return false;
        }
        cargs
            .get(3)
            .and_then(|&nu| self.int_k(nu))
            .is_some_and(|(_, v)| v == 0)
    }

    /// Post-`DEAD` safe 4-dword coalescing for scalar `dx.op.rawBufferLoad.f32`:
    /// merges 4 live, unconditional, same-block, same-epoch, read-only uniform SRV
    /// `ByteAddressBuffer` loads at exact consecutive offsets `base + {0, 4, 8, 12}`
    /// ONLY when `base` is proven 16-byte aligned (zero wrap, zero partial-OOB
    /// expansion) and the 4 loads lie within a tight 32-instruction span (zero spill growth).
    pub(crate) fn coalesce_raw_loads_x4(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let reached = self.reached();
        // Verify which `rawBufferLoad.f32` instructions are ONLY consumed via `Extract(_, 0)`.
        let mut only_ext0 = vec![true; self.insts.len()];
        let mut ext_users: HashMap<u32, Vec<u32>> = HashMap::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(id) = v {
                        only_ext0[id as usize] = false;
                    }
                });
            }
            for &i in &blk.body {
                match self.insts[i as usize].op {
                    Op::Extract(V::Inst(src), 0) => {
                        ext_users.entry(src).or_default().push(i);
                    }
                    _ => {
                        for_each_operand(&self.insts[i as usize].op, |v| {
                            if let V::Inst(id) = v {
                                only_ext0[id as usize] = false;
                            }
                        });
                    }
                }
            }
            if let Some(Term::CondBr(V::Inst(id), ..)) = blk.term {
                only_ext0[id as usize] = false;
            }
        }
        let mask15 = self.i8(15);
        let align16 = self.i32(16);
        let mut changed = false;
        for b in 0..self.blocks.len() {
            if !reached[b] || self.blocks[b].body.len() < 4 {
                continue;
            }
            // Map instruction id -> position in `b` for dominance checks on `off0` and `h`.
            let pos_in_b: HashMap<u32, usize> = self.blocks[b]
                .body
                .iter()
                .enumerate()
                .map(|(p, &id)| (id, p))
                .collect();
            // Group candidate scalar loads by `(epoch, handle, base_terms, base_off_16)`.
            type GroupKey = (u32, V, Vec<V>, u32);
            let mut groups: HashMap<GroupKey, [Option<(usize, u32, V)>; 4]> = HashMap::new();
            let mut epoch = 0u32;
            for (pos, &id) in self.blocks[b].body.iter().enumerate() {
                if self.class(&effects, id) == Effect::Writes {
                    epoch += 1;
                    continue;
                }
                if !only_ext0[id as usize] || !ext_users.contains_key(&id) {
                    continue;
                }
                let Op::Call(f, args) = &self.insts[id as usize].op else {
                    continue;
                };
                if self.funcs[*f as usize].name != "dx.op.rawBufferLoad.f32" || args.len() != 6 {
                    continue;
                }
                if self.int_k(args[0]).map(|k| k.1) != Some(139)
                    || self.int_k(args[4]).map(|k| k.1) != Some(1)
                    || self.int_k(args[5]).map(|k| k.1) != Some(4)
                {
                    continue;
                }
                let (h, off) = (args[1], args[2]);
                if !self.is_readonly_uniform_raw_srv(h) {
                    continue;
                }
                let (terms, c_off) = self.decompose_byte_offset(off);
                let rem = c_off & 15;
                if rem & 3 != 0 {
                    continue;
                }
                let lane = (rem >> 2) as usize;
                let base_off = c_off & !15;
                if !terms.iter().all(|&t| self.known_trailing_zeros(t, 8) >= 4) {
                    continue;
                }
                let slot = groups.entry((epoch, h, terms, base_off)).or_insert([None; 4]);
                if slot[lane].is_none() {
                    slot[lane] = Some((pos, id, off));
                }
            }
            let mut to_remove: HashSet<u32> = HashSet::new();
            let mut move_before: Vec<(usize, u32)> = Vec::new();
            let mut groups_sorted: Vec<[Option<(usize, u32, V)>; 4]> = groups.into_values().collect();
            groups_sorted.sort_unstable_by_key(|g| {
                g.iter().flatten().map(|x| x.0).min().unwrap_or(usize::MAX)
            });
            for g in groups_sorted {
                let [Some((p0, id0, off0)), Some((p1, id1, _)), Some((p2, id2, _)), Some((p3, id3, _))] =
                    g
                else {
                    continue;
                };
                let min_pos = p0.min(p1).min(p2).min(p3);
                let max_pos = p0.max(p1).max(p2).max(p3);
                if max_pos - min_pos > 32 {
                    continue;
                }
                // Ensure `off0` and `h` are already defined strictly before `min_pos` if
                // `id0` needs to move earlier to dominate `id1..id3`.
                if p0 > min_pos {
                    let off0_ready = match off0 {
                        V::Inst(oi) => pos_in_b.get(&oi).is_none_or(|&op| op < min_pos),
                        _ => true,
                    };
                    if !off0_ready {
                        continue;
                    }
                    move_before.push((min_pos, id0));
                }
                // Upgrade `id0` in place to 4-dword `mask=15, align=16`.
                if let Op::Call(_, ref mut args) = self.insts[id0 as usize].op {
                    args[4] = mask15;
                    args[5] = align16;
                }
                for (lane, old_id) in [(1u32, id1), (2u32, id2), (3u32, id3)] {
                    if let Some(users) = ext_users.get(&old_id) {
                        for &u in users {
                            self.insts[u as usize].op = Op::Extract(V::Inst(id0), lane);
                        }
                    }
                    to_remove.insert(old_id);
                }
                changed = true;
            }
            if !to_remove.is_empty() || !move_before.is_empty() {
                let mut moved: HashMap<usize, Vec<u32>> = HashMap::new();
                let mut moved_ids: HashSet<u32> = HashSet::new();
                for (target_pos, id0) in move_before {
                    moved.entry(target_pos).or_default().push(id0);
                    moved_ids.insert(id0);
                }
                let old_body = std::mem::take(&mut self.blocks[b].body);
                let mut new_body = Vec::with_capacity(old_body.len());
                for (pos, id) in old_body.into_iter().enumerate() {
                    if let Some(ms) = moved.get(&pos) {
                        new_body.extend_from_slice(ms);
                    }
                    if !to_remove.contains(&id) && !moved_ids.contains(&id) {
                        new_body.push(id);
                    }
                }
                self.blocks[b].body = new_body;
            }
        }
        changed
    }

    /// See [`Usage`]: over the blocks reached from the entry.
    pub(crate) fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let reached = self.reached();
        let wide = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Int(64);
        // The first field of a handle's annotation: its kind, with the UAV
        // bit; the second: the component type and count.
        let annotation = |h: V| -> Option<(i64, i64)> {
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            if self.funcs[*f as usize].name != "dx.op.annotateHandle" {
                return None;
            }
            let V::Const(props) = *args.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            match (
                &self.consts[fields[0] as usize].1,
                &self.consts[fields[1] as usize].1,
            ) {
                (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
                _ => None,
            }
        };
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                u.int64 |= wide(inst.ty);
                for_each_operand(&inst.op, |v| u.int64 |= wide(self.type_of(v)));
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                let name = self.funcs[*f as usize].name.as_str();
                let name = name.strip_prefix("dx.op.").unwrap_or(name);
                if name.starts_with("wave") {
                    u.wave_ops = true;
                    u.non_quad_wave_ops = true;
                } else if name.starts_with("quad") {
                    u.wave_ops = true;
                } else if name == "createHandleFromHeap" {
                    match args.get(2).and_then(|&s| self.int_k(s)) {
                        Some((_, 0)) => u.heap_views = true,
                        _ => u.heap_samplers = true,
                    }
                } else if name.starts_with("atomic") && name.ends_with(".i64") {
                    u.atomic64 = true;
                } else if name.starts_with("textureLoad") || name.starts_with("bufferLoad") {
                    u.typed_uav_loads |= args.get(1).and_then(|&h| annotation(h)).is_none_or(
                        |(kind, components)| kind & 0x1000 != 0 && components >> 8 & 0xff > 1,
                    );
                }
            }
        }
        u
    }

    /// A constant table no remaining load reads leaves the module (the
    /// validator refuses an internal declaration nothing uses). Shared
    /// memory stays declared whether it is read or not.
    fn drop_unused_tables(&mut self) {
        let mut used: Vec<bool> = self.globals.iter().map(|g| g.init.is_none()).collect();
        if used.iter().all(|&u| u) {
            return;
        }
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Global(g) = v {
                        used[g as usize] = true;
                    }
                });
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = md {
                used[*g as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.globals.retain(|_| {
            old += 1;
            used[old - 1]
        });
        let renumber = |v: V| match v {
            V::Global(g) if used[g as usize] => V::Global(new[g as usize]),
            v => v,
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, renumber);
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = renumber(*v);
            }
        }
    }

    /// Declarations no remaining call names leave the module (the validator
    /// refuses an external function nothing uses); the others keep their
    /// order, so `main` stays function 0.
    fn drop_unused_functions(&mut self) {
        let mut used: Vec<bool> = self.funcs.iter().map(|f| f.body).collect();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = self.insts[i as usize].op {
                    used[f as usize] = true;
                }
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                used[*f as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.funcs.retain(|_| {
            old += 1;
            used[old - 1]
        });
        self.func_ids = self
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i as u32))
            .collect();
        // Instructions that left their block keep a stale number: nothing
        // reads them again.
        for inst in &mut self.insts {
            if let Op::Call(f, _) = &mut inst.op
                && used[*f as usize]
            {
                *f = new[*f as usize];
            }
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                *f = new[*f as usize];
            }
        }
    }

    /// Fuses consecutive data-independent same-block [`ExchangeSite`]s into one
    /// multi-slot exchange (up to `bank_slots`, stepping slots by `slot_stride`) sharing
    /// a single sync barrier.
    pub(crate) fn fuse_exchanges(
        &mut self,
        sites: &mut Vec<ExchangeSite>,
        bank_slots: u32,
        slot_stride: u32,
    ) {
        if sites.len() < 2 || bank_slots < 2 || self.blocks.is_empty() {
            return;
        }
        let is_waiting_barrier = |m: &Module, inst_id: u32| -> bool {
            let Op::Call(f, args) = &m.insts[inst_id as usize].op else {
                return false;
            };
            if m.funcs[*f as usize].name != "dx.op.barrier" {
                return false;
            }
            args.get(1)
                .and_then(|&mode| m.int_k(mode))
                .is_some_and(|(_, mode)| mode & 1 != 0)
        };
        let effects = self.effects();
        let is_write = |m: &Module, id: u32| -> bool {
            match &m.insts[id as usize].op {
                Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) | Op::Alloca(..) => true,
                Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
                _ => false,
            }
        };
        let is_hoistable = |m: &Module, id: u32| -> bool {
            match &m.insts[id as usize].op {
                Op::Bin(..)
                | Op::Cast(..)
                | Op::Cmp(..)
                | Op::Select(..)
                | Op::Extract(..)
                | Op::Gep(..) => true,
                Op::Call(f, _) => matches!(effects[*f as usize], Effect::Pure | Effect::Lanes),
                _ => false,
            }
        };
        let is_speculative_hoistable = |m: &Module, id: u32| -> bool {
            match &m.insts[id as usize].op {
                Op::Bin(op, ..) => !matches!(op, Bin::UDiv | Bin::SDiv | Bin::URem),
                Op::Cast(..)
                | Op::Cmp(..)
                | Op::Select(..)
                | Op::Extract(..)
                | Op::Gep(..) => true,
                Op::Call(f, _) => matches!(effects[*f as usize], Effect::Pure | Effect::Lanes),
                _ => false,
            }
        };
        let exchange_post_ok = |m: &Module, post: &[u32], forbidden: &[&HashSet<u32>]| -> bool {
            post.iter().all(|&id| {
                let ok_op = match &m.insts[id as usize].op {
                    Op::Bin(..)
                    | Op::Gep(..)
                    | Op::Load(..)
                    | Op::Cast(..)
                    | Op::Cmp(..)
                    | Op::Select(..)
                    | Op::Extract(..) => true,
                    Op::Call(f, _) => matches!(effects[*f as usize], Effect::Pure | Effect::Lanes),
                    _ => false,
                };
                if !ok_op {
                    return false;
                }
                let mut ok = true;
                for_each_operand(&m.insts[id as usize].op, |v| {
                    if let V::Inst(x) = v && forbidden.iter().any(|s| s.contains(&x)) {
                        ok = false;
                    }
                });
                ok
            })
        };
        let mut dedup_repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut dedup_any = false;
        let collect_slot_io = |m: &Module, pre: &[u32], post: &[u32]| -> Option<Vec<(u32, V, u32, u32)>> {
            if slot_stride != 2 {
                return None;
            }
            let stores: Vec<(u32, V)> = pre
                .iter()
                .filter_map(|&id| match m.insts[id as usize].op {
                    Op::Store(_, val) => Some((id, val)),
                    _ => None,
                })
                .collect();
            let loads: Vec<u32> = post
                .iter()
                .copied()
                .filter(|&id| matches!(m.insts[id as usize].op, Op::Load(_)))
                .collect();
            if stores.is_empty() || stores.len() * 2 != loads.len() {
                return None;
            }
            Some(
                stores
                    .into_iter()
                    .enumerate()
                    .map(|(k, (st_id, val))| (st_id, val, loads[2 * k], loads[2 * k + 1]))
                    .collect(),
            )
        };
        let mut by_block: HashMap<usize, Vec<usize>> = HashMap::new();
        for (idx, s) in sites.iter().enumerate() {
            if s.slots > 0 && is_waiting_barrier(self, s.sync_barrier) {
                by_block.entry(s.read_block).or_default().push(idx);
            }
        }
        let mut removed = vec![false; sites.len()];
        for (b, mut block_sites) in by_block {
            if block_sites.len() < 2 {
                continue;
            }
            let pos_map: HashMap<u32, usize> = self.blocks[b]
                .body
                .iter()
                .enumerate()
                .map(|(p, &id)| (id, p))
                .collect();
            block_sites.retain(|&idx| {
                let s = sites[idx];
                matches!(
                    (
                        pos_map.get(&s.bank_add),
                        pos_map.get(&s.sync_barrier),
                        pos_map.get(&s.release_barrier),
                    ),
                    (Some(&p0), Some(&p1), Some(&p2)) if p0 < p1 && p1 < p2
                )
            });
            block_sites.sort_by_key(|&idx| pos_map[&sites[idx].bank_add]);
            if block_sites.len() < 2 {
                continue;
            }
            let mut cur_idx = block_sites[0];
            for &nxt_idx in &block_sites[1..] {
                let a = sites[cur_idx];
                let bn = sites[nxt_idx];
                if a.slots + bn.slots > bank_slots {
                    cur_idx = nxt_idx;
                    continue;
                }
                let a_base = match self.insts[a.bank_add as usize].op {
                    Op::Bin(Bin::Add, base, _) => Some(base),
                    _ => None,
                };
                let b_base = match self.insts[bn.bank_add as usize].op {
                    Op::Bin(Bin::Add, base, _) => Some(base),
                    _ => None,
                };
                if a_base.is_none() || a_base != b_base {
                    cur_idx = nxt_idx;
                    continue;
                }
                let body = &self.blocks[b].body;
                let (
                    Some(a_start),
                    Some(a_sync),
                    Some(a_rel),
                    Some(b_start),
                    Some(b_sync),
                    Some(b_rel),
                ) = (
                    body.iter().position(|&id| id == a.bank_add),
                    body.iter().position(|&id| id == a.sync_barrier),
                    body.iter().position(|&id| id == a.release_barrier),
                    body.iter().position(|&id| id == bn.bank_add),
                    body.iter().position(|&id| id == bn.sync_barrier),
                    body.iter().position(|&id| id == bn.release_barrier),
                )
                else {
                    cur_idx = nxt_idx;
                    continue;
                };
                if !(a_start < a_sync
                    && a_sync < a_rel
                    && a_rel < b_start
                    && b_start < b_sync
                    && b_sync < b_rel)
                {
                    cur_idx = nxt_idx;
                    continue;
                }
                let mid = &body[a_rel + 1..b_start];
                let b_pre = &body[b_start + 1..b_sync];
                let b_post = &body[b_sync + 1..b_rel];
                if mid.iter().any(|&id| is_write(self, id)) {
                    cur_idx = nxt_idx;
                    continue;
                }
                let a_after_sync: HashSet<u32> = body[a_sync..=a_rel].iter().copied().collect();
                let mid_set: HashSet<u32> = mid.iter().copied().collect();
                if !exchange_post_ok(self, b_post, &[&a_after_sync, &mid_set]) {
                    cur_idx = nxt_idx;
                    continue;
                }
                let mut deps: HashSet<u32> = HashSet::new();
                let mut work: Vec<u32> = Vec::new();
                let mut can_fuse = true;
                for &id in b_pre {
                    if !matches!(
                        self.insts[id as usize].op,
                        Op::Bin(..) | Op::Gep(..) | Op::Store(..)
                    ) {
                        can_fuse = false;
                        break;
                    }
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(x) = v {
                            if a_after_sync.contains(&x) {
                                can_fuse = false;
                            } else if mid_set.contains(&x) && deps.insert(x) {
                                work.push(x);
                            }
                        }
                    });
                }
                while can_fuse && let Some(id) = work.pop() {
                    if !is_hoistable(self, id) {
                        can_fuse = false;
                        break;
                    }
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(x) = v {
                            if a_after_sync.contains(&x) {
                                can_fuse = false;
                            } else if mid_set.contains(&x) && deps.insert(x) {
                                work.push(x);
                            }
                        }
                    });
                }
                if !can_fuse {
                    cur_idx = nxt_idx;
                    continue;
                }
                // Deduplicate any slot in `bn` whose stored value is already exchanged in `a`.
                let mut skip_insts: HashSet<u32> = HashSet::new();
                if let (Some(a_io), Some(b_io)) = (
                    collect_slot_io(self, &body[a_start + 1..a_sync], &body[a_sync + 1..a_rel]),
                    collect_slot_io(self, b_pre, b_post),
                ) {
                    for (b_st, b_val, b_lo, b_hi) in b_io {
                        if let Some(&(_, _, a_lo, a_hi)) =
                            a_io.iter().find(|&&(_, a_val, _, _)| a_val == b_val)
                        {
                            skip_insts.insert(b_st);
                            skip_insts.insert(b_lo);
                            skip_insts.insert(b_hi);
                            dedup_repl[b_lo as usize] = Some(V::Inst(a_lo));
                            dedup_repl[b_hi as usize] = Some(V::Inst(a_hi));
                            dedup_any = true;
                        }
                    }
                }
                let slot_off = self.i32(slot_stride * a.slots);
                self.insts[bn.bank_add as usize].op =
                    Op::Bin(Bin::Add, V::Inst(a.bank_add), slot_off);
                let mut fused = Vec::with_capacity(b_rel - a_start + 1);
                fused.extend_from_slice(&self.blocks[b].body[a_start..a_sync]);
                for &id in &self.blocks[b].body[a_rel + 1..b_start] {
                    if deps.contains(&id) {
                        fused.push(id);
                    }
                }
                fused.push(bn.bank_add);
                for &id in &self.blocks[b].body[b_start + 1..b_sync] {
                    if !skip_insts.contains(&id) {
                        fused.push(id);
                    }
                }
                fused.push(a.sync_barrier);
                fused.extend_from_slice(&self.blocks[b].body[a_sync + 1..a_rel]);
                for &id in &self.blocks[b].body[b_sync + 1..b_rel] {
                    if !skip_insts.contains(&id) {
                        fused.push(id);
                    }
                }
                fused.push(a.release_barrier);
                for &id in &self.blocks[b].body[a_rel + 1..b_start] {
                    if !deps.contains(&id) {
                        fused.push(id);
                    }
                }
                self.blocks[b].body.splice(a_start..=b_rel, fused);
                sites[cur_idx].slots += bn.slots;
                removed[nxt_idx] = true;
            }
        }
        // Pass 2: Cross-block single-predecessor uniform-branch fusion.
        // If `b` ends with exchange `a` and branches to `succ` (sole pred `b`, no phis)
        // whose first exchange `bn` is pure-hoistable and independent of `a`'s loads,
        // hoist `bn` into `a` so both share one sync barrier.
        let n_blocks = self.blocks.len();
        let mut pred_counts = vec![0usize; n_blocks];
        let mut sole_pred = vec![usize::MAX; n_blocks];
        for (b, blk) in self.blocks.iter().enumerate() {
            let mut seen_s = [usize::MAX; 2];
            for (k, &s) in successors(blk.term).iter().enumerate() {
                if k < 2 && !seen_s[..k].contains(&s) {
                    seen_s[k] = s;
                    pred_counts[s] += 1;
                    sole_pred[s] = b;
                }
            }
        }
        loop {
            let mut fused_cross = false;
            let mut first_in_block: HashMap<usize, (usize, usize)> = HashMap::new();
            let mut last_in_block: HashMap<usize, (usize, usize)> = HashMap::new();
            for (idx, s) in sites.iter().enumerate() {
                if removed[idx] || s.slots == 0 || !is_waiting_barrier(self, s.sync_barrier) {
                    continue;
                }
                let body = &self.blocks[s.read_block].body;
                let (Some(p0), Some(p1), Some(p2)) = (
                    body.iter().position(|&id| id == s.bank_add),
                    body.iter().position(|&id| id == s.sync_barrier),
                    body.iter().position(|&id| id == s.release_barrier),
                ) else {
                    continue;
                };
                if !(p0 < p1 && p1 < p2) {
                    continue;
                }
                first_in_block
                    .entry(s.read_block)
                    .and_modify(|e| {
                        if p0 < e.0 {
                            *e = (p0, idx);
                        }
                    })
                    .or_insert((p0, idx));
                last_in_block
                    .entry(s.read_block)
                    .and_modify(|e| {
                        if p0 > e.0 {
                            *e = (p0, idx);
                        }
                    })
                    .or_insert((p0, idx));
            }
            for succ in 0..n_blocks {
                if pred_counts[succ] != 1 || !self.blocks[succ].phis.is_empty() {
                    continue;
                }
                let b = sole_pred[succ];
                if b == succ {
                    continue;
                }
                let (Some(&(_, a_idx)), Some(&(_, b_idx))) =
                    (last_in_block.get(&b), first_in_block.get(&succ))
                else {
                    continue;
                };
                let a = sites[a_idx];
                let bn = sites[b_idx];
                if a.slots + bn.slots > bank_slots {
                    continue;
                }
                let a_base = match self.insts[a.bank_add as usize].op {
                    Op::Bin(Bin::Add, base, _) => Some(base),
                    _ => None,
                };
                let b_base = match self.insts[bn.bank_add as usize].op {
                    Op::Bin(Bin::Add, base, _) => Some(base),
                    _ => None,
                };
                if a_base.is_none() || a_base != b_base {
                    continue;
                }
                let b_body = &self.blocks[b].body;
                let s_body = &self.blocks[succ].body;
                let (
                    Some(a_start),
                    Some(a_sync),
                    Some(a_rel),
                    Some(b_start),
                    Some(b_sync),
                    Some(b_rel),
                ) = (
                    b_body.iter().position(|&id| id == a.bank_add),
                    b_body.iter().position(|&id| id == a.sync_barrier),
                    b_body.iter().position(|&id| id == a.release_barrier),
                    s_body.iter().position(|&id| id == bn.bank_add),
                    s_body.iter().position(|&id| id == bn.sync_barrier),
                    s_body.iter().position(|&id| id == bn.release_barrier),
                )
                else {
                    continue;
                };
                let b_tail = &b_body[a_rel + 1..];
                let s_pre = &s_body[..b_start];
                let b_pre = &s_body[b_start + 1..b_sync];
                let b_post = &s_body[b_sync + 1..b_rel];
                if b_tail.iter().any(|&id| is_write(self, id))
                    || s_pre.iter().any(|&id| is_write(self, id))
                {
                    continue;
                }
                let a_after_sync: HashSet<u32> = b_body[a_sync..=a_rel].iter().copied().collect();
                let b_tail_set: HashSet<u32> = b_tail.iter().copied().collect();
                let s_pre_set: HashSet<u32> = s_pre.iter().copied().collect();
                if !exchange_post_ok(self, b_post, &[&a_after_sync, &b_tail_set, &s_pre_set]) {
                    continue;
                }
                let mut deps_tail: HashSet<u32> = HashSet::new();
                let mut deps_succ: HashSet<u32> = HashSet::new();
                let mut work: Vec<u32> = Vec::new();
                let mut can_fuse = true;
                for &id in b_pre {
                    if !matches!(
                        self.insts[id as usize].op,
                        Op::Bin(..) | Op::Gep(..) | Op::Store(..)
                    ) {
                        can_fuse = false;
                        break;
                    }
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(x) = v {
                            if a_after_sync.contains(&x) {
                                can_fuse = false;
                            } else if (b_tail_set.contains(&x) && deps_tail.insert(x))
                                || (s_pre_set.contains(&x) && deps_succ.insert(x))
                            {
                                work.push(x);
                            }
                        }
                    });
                }
                while can_fuse && let Some(id) = work.pop() {
                    if !is_speculative_hoistable(self, id) {
                        can_fuse = false;
                        break;
                    }
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(x) = v {
                            if a_after_sync.contains(&x) {
                                can_fuse = false;
                            } else if (b_tail_set.contains(&x) && deps_tail.insert(x))
                                || (s_pre_set.contains(&x) && deps_succ.insert(x))
                            {
                                work.push(x);
                            }
                        }
                    });
                }
                if !can_fuse {
                    continue;
                }
                let mut skip_insts: HashSet<u32> = HashSet::new();
                if let (Some(a_io), Some(b_io)) = (
                    collect_slot_io(self, &b_body[a_start + 1..a_sync], &b_body[a_sync + 1..a_rel]),
                    collect_slot_io(self, b_pre, b_post),
                ) {
                    for (b_st, b_val, b_lo, b_hi) in b_io {
                        if let Some(&(_, _, a_lo, a_hi)) =
                            a_io.iter().find(|&&(_, a_val, _, _)| a_val == b_val)
                        {
                            skip_insts.insert(b_st);
                            skip_insts.insert(b_lo);
                            skip_insts.insert(b_hi);
                            dedup_repl[b_lo as usize] = Some(V::Inst(a_lo));
                            dedup_repl[b_hi as usize] = Some(V::Inst(a_hi));
                            dedup_any = true;
                        }
                    }
                }
                let slot_off = self.i32(slot_stride * a.slots);
                self.insts[bn.bank_add as usize].op =
                    Op::Bin(Bin::Add, V::Inst(a.bank_add), slot_off);
                let hoisted_tail: Vec<u32> = self.blocks[b].body[a_rel + 1..]
                    .iter()
                    .copied()
                    .filter(|id| deps_tail.contains(id))
                    .collect();
                let remain_tail: Vec<u32> = self.blocks[b].body[a_rel + 1..]
                    .iter()
                    .copied()
                    .filter(|id| !deps_tail.contains(id))
                    .collect();
                let hoisted_succ: Vec<u32> = self.blocks[succ].body[..b_start]
                    .iter()
                    .copied()
                    .filter(|id| deps_succ.contains(id))
                    .collect();
                let b_pre_kept: Vec<u32> = self.blocks[succ].body[b_start + 1..b_sync]
                    .iter()
                    .copied()
                    .filter(|id| !skip_insts.contains(id))
                    .collect();
                let b_post_kept: Vec<u32> = self.blocks[succ].body[b_sync + 1..b_rel]
                    .iter()
                    .copied()
                    .filter(|id| !skip_insts.contains(id))
                    .collect();
                let mut new_b = Vec::with_capacity(
                    self.blocks[b].body.len() + hoisted_succ.len() + b_pre_kept.len() + b_post_kept.len() + 1,
                );
                new_b.extend_from_slice(&self.blocks[b].body[..a_sync]);
                new_b.extend_from_slice(&hoisted_tail);
                new_b.extend_from_slice(&hoisted_succ);
                new_b.push(bn.bank_add);
                new_b.extend_from_slice(&b_pre_kept);
                new_b.push(a.sync_barrier);
                new_b.extend_from_slice(&self.blocks[b].body[a_sync + 1..a_rel]);
                new_b.extend_from_slice(&b_post_kept);
                new_b.push(a.release_barrier);
                new_b.extend_from_slice(&remain_tail);
                self.blocks[b].body = new_b;
                let mut new_succ = Vec::with_capacity(self.blocks[succ].body.len());
                for &id in &self.blocks[succ].body[..b_start] {
                    if !deps_succ.contains(&id) {
                        new_succ.push(id);
                    }
                }
                new_succ.extend_from_slice(&self.blocks[succ].body[b_rel + 1..]);
                self.blocks[succ].body = new_succ;
                sites[a_idx].slots += bn.slots;
                removed[b_idx] = true;
                fused_cross = true;
                break;
            }
            if !fused_cross {
                break;
            }
        }
        if dedup_any {
            for blk in &mut self.blocks {
                if let Some(Term::CondBr(c, t, f)) = blk.term {
                    blk.term = Some(Term::CondBr(resolve(&dedup_repl, c), t, f));
                }
            }
            let (blocks, insts) = (&self.blocks, &mut self.insts);
            for blk in blocks {
                for &i in blk.phis.iter().chain(&blk.body) {
                    map_operands(&mut insts[i as usize].op, |v| resolve(&dedup_repl, v));
                }
            }
        }
        if removed.iter().any(|&r| r) {
            let mut idx = 0;
            sites.retain(|_| {
                let keep = !removed[idx];
                idx += 1;
                keep
            });
        }
    }

    /// Assigns ping-pong LDS banks (`0..num_banks`, each `bank_stride` dwords apart)
    /// to cross-half wave64 [`ExchangeSite`]s on the finalized DXIL CFG and removes
    /// any trailing `release_barrier` where every forward CFG path reaches a mandatory
    /// waiting group barrier (`dx.op.barrier` with wait bit `1`) strictly before any
    /// subsequent exchange writing to the same bank (including across loop backedges).
    pub(crate) fn optimize_exchanges(
        &mut self,
        sites: &[ExchangeSite],
        num_banks: u32,
        bank_stride: u32,
    ) {
        if sites.is_empty() || num_banks < 2 || self.blocks.is_empty() {
            return;
        }
        let is_waiting_barrier = |m: &Module, inst_id: u32| -> bool {
            let Op::Call(f, args) = &m.insts[inst_id as usize].op else {
                return false;
            };
            if m.funcs[*f as usize].name != "dx.op.barrier" {
                return false;
            }
            args.get(1)
                .and_then(|&mode| m.int_k(mode))
                .is_some_and(|(_, mode)| mode & 1 != 0)
        };
        // Only eliminate release barriers when the exchange sync barriers actually
        // perform a threadgroup sync (`mode & 1 != 0`, i.e. `VICTORY_GROUP_SYNC != 0`).
        if !sites.iter().all(|s| is_waiting_barrier(self, s.sync_barrier)) {
            return;
        }
        let mut site_by_add: HashMap<u32, usize> = HashMap::with_capacity(sites.len());
        let mut sync_set: HashSet<u32> = HashSet::with_capacity(sites.len());
        let mut release_set: HashSet<u32> = HashSet::with_capacity(sites.len());
        for (idx, s) in sites.iter().enumerate() {
            site_by_add.insert(s.bank_add, idx);
            sync_set.insert(s.sync_barrier);
            release_set.insert(s.release_barrier);
        }
        // Step A: Build exact next-exchange interference graph (across forward edges
        // and loop backedges, treating all candidate release barriers as absent), then
        // color sites into `0..num_banks` minimizing conflicts (prioritizing high-degree
        // non-self-conflicting sites so loop sites never collide with post-loop merges).
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); sites.len()];
        let mut self_conflict = vec![false; sites.len()];
        let mut seen = vec![false; self.blocks.len()];
        let mut stack: Vec<usize> = Vec::new();
        for (idx, s) in sites.iter().enumerate() {
            let b0 = s.read_block;
            let Some(pos) = self.blocks[b0]
                .body
                .iter()
                .position(|&id| id == s.release_barrier)
            else {
                continue;
            };
            let mut add_edge = |other: usize| {
                if other == idx {
                    self_conflict[idx] = true;
                } else {
                    if !adj[idx].contains(&other) {
                        adj[idx].push(other);
                    }
                    if !adj[other].contains(&idx) {
                        adj[other].push(idx);
                    }
                }
            };
            let mut stopped = false;
            for &inst_id in &self.blocks[b0].body[pos + 1..] {
                if let Some(&s2) = site_by_add.get(&inst_id) {
                    add_edge(s2);
                }
                if !release_set.contains(&inst_id) && is_waiting_barrier(self, inst_id) {
                    stopped = true;
                    break;
                }
            }
            if !stopped {
                seen.fill(false);
                stack.clear();
                for &succ in successors(self.blocks[b0].term).iter() {
                    if !seen[succ] {
                        seen[succ] = true;
                        stack.push(succ);
                    }
                }
                while let Some(u) = stack.pop() {
                    let mut u_stopped = false;
                    for &inst_id in &self.blocks[u].body {
                        if let Some(&s2) = site_by_add.get(&inst_id) {
                            add_edge(s2);
                        }
                        if !release_set.contains(&inst_id) && is_waiting_barrier(self, inst_id) {
                            u_stopped = true;
                            break;
                        }
                    }
                    if !u_stopped {
                        for &succ in successors(self.blocks[u].term).iter() {
                            if !seen[succ] {
                                seen[succ] = true;
                                stack.push(succ);
                            }
                        }
                    }
                }
            }
        }
        let mut order: Vec<usize> = (0..sites.len()).collect();
        order.sort_by_key(|&idx| (self_conflict[idx], std::cmp::Reverse(adj[idx].len()), idx));
        let mut bank_of: Vec<Option<u32>> = vec![None; sites.len()];
        for &idx in &order {
            let mut best_bank = 0u32;
            let mut best_conflicts = usize::MAX;
            for bk in 0..num_banks {
                let conflicts = adj[idx]
                    .iter()
                    .filter(|&&n| bank_of[n] == Some(bk))
                    .count();
                if conflicts < best_conflicts {
                    best_conflicts = conflicts;
                    best_bank = bk;
                    if conflicts == 0 {
                        break;
                    }
                }
            }
            bank_of[idx] = Some(best_bank);
        }
        let bank_of: Vec<u32> = bank_of.into_iter().map(|b| b.unwrap_or(0)).collect();
        // Patch each exchange's bank offset `Bin::Add(base_pair, bank * bank_stride)`.
        for (idx, s) in sites.iter().enumerate() {
            let off = self.i32(bank_of[idx] * bank_stride);
            if let Op::Bin(Bin::Add, _, ref mut rhs) = self.insts[s.bank_add as usize].op {
                *rhs = off;
            }
        }
        // Step B: Exact forward CFG reachability check.
        // Treat ALL candidate release barriers as absent; only mandatory waiting
        // barriers (`sync_barrier`s and non-exchange waiting barriers) stop paths.
        // Therefore every site that passes can safely drop its release barrier
        // simultaneously without any inter-site race.
        let mut drop_barriers: HashSet<u32> = HashSet::new();
        for (idx, s) in sites.iter().enumerate() {
            let target_bank = bank_of[idx];
            let b0 = s.read_block;
            let Some(pos) = self.blocks[b0]
                .body
                .iter()
                .position(|&id| id == s.release_barrier)
            else {
                continue;
            };
            let mut conflict = false;
            let mut stopped = false;
            for &inst_id in &self.blocks[b0].body[pos + 1..] {
                if let Some(&s2) = site_by_add.get(&inst_id)
                    && bank_of[s2] == target_bank
                {
                    conflict = true;
                    break;
                }
                if !release_set.contains(&inst_id) && is_waiting_barrier(self, inst_id) {
                    stopped = true;
                    break;
                }
            }
            if conflict {
                continue;
            }
            if !stopped {
                seen.fill(false);
                stack.clear();
                // Do not pre-mark `b0` in `seen` so single-block self-loops re-enter `b0`
                // from instruction 0 and detect conflicts on `s.bank_add`.
                for &succ in successors(self.blocks[b0].term).iter() {
                    if !seen[succ] {
                        seen[succ] = true;
                        stack.push(succ);
                    }
                }
                while let Some(u) = stack.pop() {
                    let mut u_stopped = false;
                    for &inst_id in &self.blocks[u].body {
                        if let Some(&s2) = site_by_add.get(&inst_id)
                            && bank_of[s2] == target_bank
                        {
                            conflict = true;
                            break;
                        }
                        if !release_set.contains(&inst_id) && is_waiting_barrier(self, inst_id) {
                            u_stopped = true;
                            break;
                        }
                    }
                    if conflict {
                        break;
                    }
                    if !u_stopped {
                        for &succ in successors(self.blocks[u].term).iter() {
                            if !seen[succ] {
                                seen[succ] = true;
                                stack.push(succ);
                            }
                        }
                    }
                }
            }
            if !conflict {
                drop_barriers.insert(s.release_barrier);
            }
        }
        if !drop_barriers.is_empty() {
            for s in sites {
                if drop_barriers.contains(&s.release_barrier) {
                    self.blocks[s.read_block]
                        .body
                        .retain(|id| *id != s.release_barrier);
                }
            }
        }
    }

    /// Removes `split_lds` group barriers made redundant by finalized waiting barriers
    /// (such as cross-half exchange sync barriers): a `split_lds` barrier `B` is dropped
    /// iff no conflicting pair of program-LDS accesses (`READ|WRITE` vs `WRITE`, excluding
    /// host-private `non_program_lds` accesses) reaches `B` from before and after without
    /// passing another waiting barrier. Checked sequentially so mutually redundant barriers
    /// are never both deleted.
    pub(crate) fn prune_redundant_split_lds_barriers(
        &mut self,
        barriers: &[(usize, u32)],
        non_program_lds: &HashSet<u32>,
        program_lds_dwords: u32,
        all_dxil: &HashSet<usize>,
    ) {
        if barriers.is_empty() || self.blocks.is_empty() {
            return;
        }
        let n = self.blocks.len();
        let tree = self.dominator_tree();
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        for (p, ch) in tree.children.iter().enumerate() {
            for &c in ch {
                idom[c] = p;
            }
        }
        let dominates = |a: usize, mut b: usize| -> bool {
            if a >= n || b >= n {
                return false;
            }
            loop {
                if b == a {
                    return true;
                }
                let p = idom[b];
                if p == b || p == usize::MAX {
                    return false;
                }
                b = p;
            }
        };
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &s in successors(blk.term).iter() {
                if s < n && !preds[s].contains(&b) {
                    preds[s].push(b);
                }
            }
        }
        let is_waiting_barrier = |m: &Module, inst_id: u32| -> bool {
            let Op::Call(f, args) = &m.insts[inst_id as usize].op else {
                return false;
            };
            m.funcs[*f as usize].name == "dx.op.barrier"
                && args
                    .get(1)
                    .and_then(|&mode| m.int_k(mode))
                    .is_some_and(|(_, mode)| mode & 1 != 0)
        };
        let is_lds_ptr = |m: &Module, ptr: V| -> bool {
            match ptr {
                V::Global(g) => m.globals[g as usize].init.is_none(),
                V::Inst(gi) => match &m.insts[gi as usize].op {
                    Op::Gep(_, V::Global(g), idx) => {
                        if m.globals[*g as usize].init.is_some() {
                            return false;
                        }
                        if let Some(&last) = idx.last()
                            && let Some((_, k)) = m.int_k(last)
                            && k >= u64::from(program_lds_dwords)
                        {
                            return false;
                        }
                        true
                    }
                    _ => false,
                },
                _ => false,
            }
        };
        let program_lds_mask = |m: &Module, inst_id: u32| -> u8 {
            if non_program_lds.contains(&inst_id) {
                return 0;
            }
            match m.insts[inst_id as usize].op {
                Op::Load(ptr) if is_lds_ptr(m, ptr) => 1,
                Op::Store(ptr, _) if is_lds_ptr(m, ptr) => 2,
                Op::AtomicRmw(_, ptr, _) | Op::CmpXchg(ptr, _, _) if is_lds_ptr(m, ptr) => 3,
                _ => 0,
            }
        };
        let mut seen = vec![false; n];
        let mut stack: Vec<usize> = Vec::new();
        for &(b0, bar_id) in barriers {
            if b0 >= n || !is_waiting_barrier(self, bar_id) {
                continue;
            }
            let Some(pos) = self.blocks[b0].body.iter().position(|&id| id == bar_id) else {
                continue;
            };
            // 1. Backward reachability of program-LDS accesses before `bar_id`.
            let mut before = 0u8;
            let mut stopped = false;
            for &id in self.blocks[b0].body[..pos].iter().rev() {
                if is_waiting_barrier(self, id) {
                    stopped = true;
                    break;
                }
                before |= program_lds_mask(self, id);
            }
            if !stopped && before != 3 {
                seen.fill(false);
                stack.clear();
                for &p in &preds[b0] {
                    if !seen[p] {
                        seen[p] = true;
                        stack.push(p);
                    }
                }
                while let Some(u) = stack.pop() {
                    let mut u_stopped = false;
                    for &id in self.blocks[u].body.iter().rev() {
                        if id == bar_id {
                            continue;
                        }
                        if is_waiting_barrier(self, id) {
                            u_stopped = true;
                            break;
                        }
                        before |= program_lds_mask(self, id);
                    }
                    if before == 3 {
                        break;
                    }
                    if !u_stopped {
                        for &p in &preds[u] {
                            if !seen[p] {
                                seen[p] = true;
                                stack.push(p);
                            }
                        }
                    }
                }
            }
            if before == 0 {
                self.blocks[b0].body.remove(pos);
                continue;
            }
            // 2. Forward reachability of program-LDS accesses after `bar_id`.
            let mut after = 0u8;
            let mut f_stopped = false;
            for &id in &self.blocks[b0].body[pos + 1..] {
                if is_waiting_barrier(self, id) {
                    f_stopped = true;
                    break;
                }
                after |= program_lds_mask(self, id);
            }
            if !f_stopped && after != 3 {
                seen.fill(false);
                stack.clear();
                for &s in successors(self.blocks[b0].term).iter() {
                    if s < n && !seen[s] {
                        seen[s] = true;
                        stack.push(s);
                    }
                }
                while let Some(u) = stack.pop() {
                    let mut u_stopped = false;
                    for &id in &self.blocks[u].body {
                        if id == bar_id {
                            continue;
                        }
                        if is_waiting_barrier(self, id) {
                            u_stopped = true;
                            break;
                        }
                        after |= program_lds_mask(self, id);
                    }
                    if after == 3 {
                        break;
                    }
                    if !u_stopped {
                        for &s in successors(self.blocks[u].term).iter() {
                            if s < n && !seen[s] {
                                seen[s] = true;
                                stack.push(s);
                            }
                        }
                    }
                }
            }
            let conflicts = (before & 2 != 0 && after != 0) || (before != 0 && after & 2 != 0);
            if !conflicts {
                self.blocks[b0].body.remove(pos);
                continue;
            }
            // 3. Loop-hoist a preheader-only `split_lds` barrier out of a natural loop
            //    whose backedges are already separated by another waiting barrier.
            let before_in_b0 = self.blocks[b0].body[..pos]
                .iter()
                .fold(0u8, |acc, &id| acc | program_lds_mask(self, id));
            if stopped || before_in_b0 != 0 {
                continue;
            }
            let mut h = b0;
            loop {
                let backedges: Vec<usize> = preds[h]
                    .iter()
                    .copied()
                    .filter(|&p| dominates(h, p))
                    .collect();
                let preheaders: Vec<usize> = preds[h]
                    .iter()
                    .copied()
                    .filter(|&p| !dominates(h, p))
                    .collect();
                if !backedges.is_empty() && !preheaders.is_empty() {
                    let mut in_loop = vec![false; n];
                    in_loop[h] = true;
                    let mut lstack = backedges.clone();
                    while let Some(u) = lstack.pop() {
                        if in_loop[u] {
                            continue;
                        }
                        in_loop[u] = true;
                        for &p in &preds[u] {
                            if !in_loop[p] {
                                lstack.push(p);
                            }
                        }
                    }
                    if in_loop[b0] {
                        // (a) No program-LDS access along any path from `h` entry to `(b0, pos)` inside the loop.
                        let mut loop_pre_lds = 0u8;
                        if b0 != h {
                            seen.fill(false);
                            stack.clear();
                            for &p in &preds[b0] {
                                if in_loop[p] && !seen[p] {
                                    seen[p] = true;
                                    stack.push(p);
                                }
                            }
                            while let Some(u) = stack.pop() {
                                let mut u_stop = false;
                                for &id in self.blocks[u].body.iter().rev() {
                                    if id == bar_id {
                                        continue;
                                    }
                                    if is_waiting_barrier(self, id) {
                                        u_stop = true;
                                        break;
                                    }
                                    loop_pre_lds |= program_lds_mask(self, id);
                                }
                                if loop_pre_lds != 0 {
                                    break;
                                }
                                if !u_stop && u != h {
                                    for &p in &preds[u] {
                                        if in_loop[p] && !seen[p] {
                                            seen[p] = true;
                                            stack.push(p);
                                        }
                                    }
                                }
                            }
                        }
                        // (b) Every backedge is isolated by another waiting barrier with zero program-LDS after it.
                        let mut back_ok = loop_pre_lds == 0;
                        if back_ok {
                            seen.fill(false);
                            stack.clear();
                            for &bk in &backedges {
                                if !seen[bk] {
                                    seen[bk] = true;
                                    stack.push(bk);
                                }
                            }
                            while let Some(u) = stack.pop() {
                                let mut u_stop = false;
                                for &id in self.blocks[u].body.iter().rev() {
                                    if id == bar_id {
                                        continue;
                                    }
                                    if is_waiting_barrier(self, id) {
                                        u_stop = true;
                                        break;
                                    }
                                    if program_lds_mask(self, id) != 0 {
                                        back_ok = false;
                                        break;
                                    }
                                }
                                if !back_ok {
                                    break;
                                }
                                if !u_stop {
                                    if u == h {
                                        back_ok = false;
                                        break;
                                    }
                                    for &p in &preds[u] {
                                        if !seen[p] {
                                            seen[p] = true;
                                            stack.push(p);
                                        }
                                    }
                                }
                            }
                        }
                        // (c) Single conflicting `all_dxil` preheader jumping unconditionally to `h`.
                        if back_ok {
                            let mut conflict_pre: Vec<usize> = Vec::new();
                            for &pre in &preheaders {
                                let mut bp = 0u8;
                                seen.fill(false);
                                stack.clear();
                                seen[pre] = true;
                                stack.push(pre);
                                while let Some(u) = stack.pop() {
                                    let mut u_stop = false;
                                    for &id in self.blocks[u].body.iter().rev() {
                                        if id == bar_id {
                                            continue;
                                        }
                                        if is_waiting_barrier(self, id) {
                                            u_stop = true;
                                            break;
                                        }
                                        bp |= program_lds_mask(self, id);
                                    }
                                    if bp == 3 {
                                        break;
                                    }
                                    if !u_stop {
                                        for &p in &preds[u] {
                                            if !seen[p] {
                                                seen[p] = true;
                                                stack.push(p);
                                            }
                                        }
                                    }
                                }
                                if (bp & 2 != 0 && after != 0) || (bp != 0 && after & 2 != 0) {
                                    conflict_pre.push(pre);
                                }
                            }
                            if conflict_pre.len() == 1 {
                                let pre = conflict_pre[0];
                                if all_dxil.contains(&pre)
                                    && matches!(self.blocks[pre].term, Some(Term::Br(t)) if t == h)
                                {
                                    self.blocks[b0].body.remove(pos);
                                    self.blocks[pre].body.push(bar_id);
                                    break;
                                }
                            }
                        }
                    }
                }
                let next = idom[h];
                if next == h || next == usize::MAX {
                    break;
                }
                h = next;
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn test_stats(&self) -> TestStats {
        let mut s = TestStats::default();
        let n = self.blocks.len();
        let mut pred_total = vec![0usize; n];
        let mut pred_cond = vec![0usize; n];
        for blk in &self.blocks {
            match blk.term {
                Some(Term::Br(t)) => pred_total[t] += 1,
                Some(Term::CondBr(_, t, f)) => {
                    s.cond_brs += 1;
                    pred_total[t] += 1;
                    pred_total[f] += 1;
                    if t != f {
                        pred_cond[t] += 1;
                        pred_cond[f] += 1;
                    }
                }
                _ => {}
            }
        }
        for (b, blk) in self.blocks.iter().enumerate() {
            let cond_only = pred_total[b] > 0 && pred_total[b] == pred_cond[b];
            for &id in &blk.body {
                match &self.insts[id as usize].op {
                    Op::Select(..) => s.selects += 1,
                    Op::Bin(Bin::URem, ..) => {
                        if cond_only {
                            s.urem_in_cond_block += 1;
                        } else {
                            s.urem_uncond += 1;
                        }
                    }
                    Op::Cmp(p, a, b_op)
                        if *p == pred::OEQ
                            && (self.float_k(*a) == Some(0.0)
                                || self.float_k(*b_op) == Some(0.0)) =>
                    {
                        s.fcmp_oeq_zero += 1;
                    }
                    Op::Call(f, _) => {
                        let name = self.funcs[*f as usize].name.as_str();
                        if name == "dx.op.barrier" {
                            s.barriers += 1;
                        } else if name.starts_with("dx.op.sampleLevel.") {
                            s.sample_levels += 1;
                            if b == 0 {
                                s.sample_level_in_entry += 1;
                            }
                        } else if name.starts_with("dx.op.textureLoad.") {
                            s.texture_loads += 1;
                            if b == 0 {
                                s.texture_load_in_entry += 1;
                            }
                        } else if name.starts_with("dx.op.sample.") {
                            s.samples += 1;
                            if b == 0 {
                                s.sample_in_entry += 1;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        s
    }
}

#[cfg(test)]
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct TestStats {
    pub barriers: usize,
    pub cond_brs: usize,
    pub sample_levels: usize,
    pub sample_level_in_entry: usize,
    pub texture_loads: usize,
    pub texture_load_in_entry: usize,
    pub samples: usize,
    pub sample_in_entry: usize,
    pub fcmp_oeq_zero: usize,
    pub urem_in_cond_block: usize,
    pub urem_uncond: usize,
    pub selects: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `main` with one block and a function of each kind of effect.
    struct Kit {
        m: Module,
        b: usize,
        pure: V,
        reads: V,
        writes: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let pure = m.function("dx.op.binary.i32", fty, Some(Attr::ReadNone), false);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit {
            m,
            b,
            pure,
            reads,
            writes,
        }
    }

    fn body(m: &Module, b: usize) -> usize {
        m.blocks[b].body.len()
    }

    #[test]
    fn unread_results_without_effect_are_dropped() {
        let Kit {
            mut m,
            b,
            pure,
            reads,
            writes,
        } = kit();
        let (one, two) = (m.i32(1), m.i32(2));
        let used = m.call(b, reads, vec![one, two]);
        let dead = m.call(b, reads, vec![two, one]);
        let chain = m.bin(b, Bin::Add, dead, one);
        let _unread = m.call(b, pure, vec![chain, two]);
        // A store's result is unread and stays, with what it reads.
        let kept = m.bin(b, Bin::Add, used, two);
        m.call(b, writes, vec![kept, one]);
        m.terminate(b, Term::Ret);
        m.optimise(DEAD);
        assert_eq!(body(&m, b), 3, "the load, the add and the store");
        m.write();
    }

    #[test]
    fn branch_conditions_and_phi_cycles() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let (zero, one) = (m.i32(0), m.i32(1));
        let (head, exit) = (m.new_block(), m.new_block());
        m.terminate(b, Term::Br(head));
        // A counter that decides the branch, and a register that only
        // feeds itself round the loop.
        let count = m.phi(head, i32t);
        let idle = m.phi(head, i32t);
        let next = m.bin(head, Bin::Add, count, one);
        let idle_next = m.call(head, reads, vec![idle, one]);
        let more = m.cmp(head, pred::IULT, next, one);
        m.terminate(head, Term::CondBr(more, head, exit));
        m.set_phi(count, vec![(zero, b), (next, head)]);
        m.set_phi(idle, vec![(zero, b), (idle_next, head)]);
        m.call(exit, writes, vec![zero, one]);
        m.terminate(exit, Term::Ret);
        m.optimise(DEAD);
        assert_eq!(m.blocks[head].phis.len(), 1, "the counter");
        assert_eq!(body(&m, head), 2, "the step and the test");
        assert_eq!(body(&m, exit), 1);
        m.write();
    }

    #[test]
    fn wave_operations_have_no_effect_of_their_own() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let first = k.m.function(
            "dx.op.waveReadLaneFirst.i32",
            fty,
            Some(Attr::NoUnwind),
            false,
        );
        let barrier =
            k.m.function("dx.op.barrier", fty, Some(Attr::NoDuplicate), false);
        let one = k.m.i32(1);
        k.m.call(k.b, first, vec![one, one]);
        k.m.call(k.b, barrier, vec![one, one]);
        k.m.terminate(k.b, Term::Ret);
        k.m.optimise(DEAD);
        assert_eq!(body(&k.m, k.b), 1, "the barrier");
        // The declarations nothing calls any more are gone, and the call
        // that stayed names its function by the new number.
        let names: Vec<&str> = k.m.funcs.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, ["main", "dx.op.barrier"]);
        let Op::Call(f, _) = k.m.insts[k.m.blocks[k.b].body[0] as usize].op else {
            panic!("a call");
        };
        assert_eq!(k.m.funcs[f as usize].name, "dx.op.barrier");
        k.m.write();
    }

    /// The operands of each store left in block `b`.
    fn stores(m: &Module, b: usize) -> Vec<Vec<V>> {
        m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(g, args) if m.funcs[*g as usize].name.contains("Store") => {
                    Some(args.clone())
                }
                _ => None,
            })
            .collect()
    }

    #[test]
    fn constants_and_identities_fold() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let (i32t, f32t) = (m.int(32), m.float());
        let (zero, one, all) = (m.i32(0), m.i32(1), m.i32(u32::MAX));
        let x = m.call(b, reads, vec![one, one]);
        // x + 0, -1 & x, x >> 0, x * 1, x | x: all x.
        let a = m.bin(b, Bin::Add, x, zero);
        let a = m.bin(b, Bin::And, all, a);
        let a = m.bin(b, Bin::LShr, a, zero);
        let a = m.bin(b, Bin::Mul, a, one);
        let a = m.bin(b, Bin::Or, a, a);
        // There and back.
        let f = m.cast(b, Cast::Bitcast, a, f32t);
        let a = m.cast(b, Cast::Bitcast, f, i32t);
        // Constants: (262168 >> 16) & 127 = 4, 7 & 31 = 7, -8 >>s 1 = -4.
        let k = m.i32(262168);
        let sixteen = m.i32(16);
        let k = m.bin(b, Bin::LShr, k, sixteen);
        let k127 = m.i32(127);
        let k = m.bin(b, Bin::And, k, k127);
        let minus8 = m.i32(-8i32 as u32);
        let s = m.bin(b, Bin::AShr, minus8, one);
        // A shift by the width is left alone.
        let k32 = m.i32(32);
        let wide = m.bin(b, Bin::Shl, one, k32);
        // A select between a value and itself, and on a constant.
        let c = m.cmp(b, pred::IULT, zero, one);
        let sel = m.select(b, c, a, wide);
        let same = m.select(b, c, sel, sel);
        m.call(b, writes, vec![same, k]);
        m.call(b, writes, vec![s, wide]);
        m.terminate(b, Term::Ret);
        m.optimise(FOLD | DEAD);
        assert_eq!(body(&m, b), 4, "the read, the wide shift and two stores");
        let four = m.i32(4);
        let minus4 = m.i32(-4i32 as u32);
        let stores = stores(&m, b);
        assert_eq!(stores, [vec![x, four], vec![minus4, wide]]);
        m.write();
    }

    #[test]
    fn float_arithmetic_is_not_folded() {
        let Kit {
            mut m, b, writes, ..
        } = kit();
        let f32t = m.float();
        let fty = m.func_ty(f32t, vec![f32t, f32t]);
        let input = m.function("dx.op.loadInput.f32", fty, Some(Attr::ReadNone), false);
        let (zero, one, two) = (m.f32(0), m.f32(1.0f32.to_bits()), m.f32(2.0f32.to_bits()));
        let x = m.call(b, input, vec![zero, zero]);
        let y = m.call(b, input, vec![one, one]);
        let a = m.bin(b, Bin::Add, x, zero);
        let p = m.bin(b, Bin::Mul, a, one);
        // The same sum the other way round is another instruction.
        let xy = m.bin(b, Bin::Add, x, y);
        let yx = m.bin(b, Bin::Add, y, x);
        // Constants compare here: 1 < 2, and nothing equals a NaN.
        let nan = m.f32(f32::NAN.to_bits());
        let lt = m.cmp(b, pred::OLT, one, two);
        let eq = m.cmp(b, pred::OEQ, nan, nan);
        let une = m.cmp(b, pred::UNE, nan, one);
        let sel = m.select(b, lt, xy, yx);
        let sel = m.select(b, eq, p, sel);
        let sel = m.select(b, une, sel, p);
        m.call(b, writes, vec![sel, p]);
        m.terminate(b, Term::Ret);
        m.optimise(ALL);
        // Two inputs, x + 0.0, * 1.0, x + y and the store: y + x and the
        // selects are gone.
        assert_eq!(body(&m, b), 6);
        assert_eq!(stores(&m, b), [[xy, p]]);
        m.write();
    }

    /// entry: `c = x < y`, branch to `then` or `other`, which join.
    struct Diamond {
        k: Kit,
        x: V,
        y: V,
        c: V,
        then: usize,
        other: usize,
        join: usize,
    }

    fn diamond() -> Diamond {
        let mut k = kit();
        let (one, two) = (k.m.i32(1), k.m.i32(2));
        let x = k.m.call(k.b, k.reads, vec![one, one]);
        let y = k.m.call(k.b, k.reads, vec![two, two]);
        let c = k.m.cmp(k.b, pred::IULT, x, y);
        let (then, other, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(c, then, other));
        k.m.terminate(then, Term::Br(join));
        k.m.terminate(other, Term::Br(join));
        k.m.terminate(join, Term::Ret);
        Diamond {
            k,
            x,
            y,
            c,
            then,
            other,
            join,
        }
    }

    #[test]
    fn a_value_is_reused_below_its_block_and_not_beside_it() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    pure,
                    writes,
                    ..
                },
            x,
            y,
            then,
            other,
            join,
            ..
        } = diamond();
        // The entry's value again in a branch; a branch's value again in
        // the other branch and in the join (neither is on every path).
        let top = m.call(b, pure, vec![x, y]);
        m.call(b, writes, vec![top, top]);
        let again = m.call(then, pure, vec![x, y]);
        let side = m.bin(then, Bin::Add, y, x);
        m.call(then, writes, vec![again, side]);
        let beside = m.bin(other, Bin::Add, x, y);
        m.call(other, writes, vec![beside, beside]);
        let after = m.bin(join, Bin::Add, x, y);
        m.call(join, writes, vec![after, after]);
        m.optimise(REUSE);
        assert_eq!(stores(&m, then), [[top, side]]);
        assert_eq!(body(&m, then), 2);
        assert_eq!(body(&m, other), 2);
        assert_eq!(body(&m, join), 2);
        m.write();
    }

    #[test]
    fn a_branch_taken_says_what_its_condition_is() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            c,
            then,
            other,
            join,
        } = diamond();
        let three = m.i32(3);
        let d = m.call(b, reads, vec![three, three]);
        let d = m.cmp(b, pred::NE, d, three);
        let both = m.bin(b, Bin::And, c, d);
        // Behind the branch: the condition again (a guard), its opposite
        // comparison, and a guarded write.
        let guard = m.bin(then, Bin::And, c, d);
        let old = m.select(then, guard, x, y);
        let not = m.cmp(then, pred::IUGE, x, y);
        let new = m.select(then, not, y, old);
        m.call(then, writes, vec![new, new]);
        let kept = m.select(other, c, x, y);
        m.call(other, writes, vec![kept, kept]);
        // After the join nothing is known.
        let open = m.select(join, c, x, y);
        m.call(join, writes, vec![open, open]);
        m.optimise(FOLD | FACTS);
        // then: select(d, x, y) and the store; other: y is stored.
        assert_eq!(body(&m, then), 2);
        let V::Inst(sel) = stores(&m, then)[0][0] else {
            panic!()
        };
        assert!(matches!(m.insts[sel as usize].op, Op::Select(g, a, z) if (g, a, z) == (d, x, y)));
        assert_eq!(stores(&m, other), [[y, y]]);
        assert_eq!(body(&m, join), 2);
        let _ = both;
        m.write();

        // Both terms of an `and` that held hold behind it.
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            c,
            ..
        } = diamond();
        let three = m.i32(3);
        let d = m.call(b, reads, vec![three, three]);
        let d = m.cmp(b, pred::NE, d, three);
        let both = m.bin(b, Bin::And, c, d);
        let (inner, out) = (m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(both, inner, out));
        let a = m.select(inner, c, x, y);
        let z = m.select(inner, d, a, y);
        m.call(inner, writes, vec![z, z]);
        m.terminate(inner, Term::Br(out));
        // Where the `and` did not hold either term may.
        let w = m.select(out, d, x, y);
        m.call(out, writes, vec![w, w]);
        m.terminate(out, Term::Ret);
        m.optimise(FOLD | FACTS);
        assert_eq!(stores(&m, inner), [[x, x]]);
        assert_eq!(body(&m, out), 2);
        m.write();
    }

    #[test]
    fn a_branch_on_a_constant_goes_one_way() {
        let Diamond {
            k: Kit {
                mut m, b, writes, ..
            },
            x,
            y,
            c,
            then,
            other,
            join,
        } = diamond();
        let i32t = m.int(32);
        // Behind the branch the same test again: its other side is never
        // run, and the join behind it has one value.
        let (deep, never, meet) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(then, Term::CondBr(c, deep, never));
        m.terminate(deep, Term::Br(meet));
        m.call(never, writes, vec![y, y]);
        m.terminate(never, Term::Br(meet));
        let p = m.phi(meet, i32t);
        m.set_phi(p, vec![(x, deep), (y, never)]);
        m.call(meet, writes, vec![p, p]);
        m.terminate(meet, Term::Br(join));
        let q = m.phi(join, i32t);
        m.set_phi(q, vec![(p, meet), (y, other)]);
        m.call(join, writes, vec![q, q]);
        m.optimise(ALL);
        assert!(matches!(m.blocks[then].term, Some(Term::Br(t)) if t == deep));
        assert_eq!(stores(&m, meet), [[x, x]]);
        assert!(m.blocks[meet].phis.is_empty());
        assert_eq!(body(&m, never), 0, "emptied: nothing reaches it");
        let Op::Phi(incoming) = &m.insts[m.blocks[join].phis[0] as usize].op else {
            panic!()
        };
        assert_eq!(incoming, &vec![(x, meet), (y, other)]);
        let _ = b;
        m.write();
    }

    #[test]
    fn a_read_is_reused_within_its_block_until_a_store() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            then,
            ..
        } = diamond();
        let i32t = m.int(32);
        // The entry reads (1, 1) for x: again in the entry it is x; in the
        // next block it is read again.
        let one = m.i32(1);
        let again = m.call(b, reads, vec![one, one]);
        m.call(b, writes, vec![again, y]);
        let after = m.call(b, reads, vec![one, one]);
        let twice = m.call(b, reads, vec![one, one]);
        let sum = m.bin(b, Bin::Add, after, twice);
        m.call(b, writes, vec![sum, sum]);
        let below = m.call(then, reads, vec![one, one]);
        m.call(then, writes, vec![below, below]);
        // A constant buffer cannot change: one load for the function.
        let cfty = m.func_ty(i32t, vec![i32t, i32t]);
        let cb = m.function(
            "dx.op.cbufferLoadLegacy.i32",
            cfty,
            Some(Attr::ReadOnly),
            false,
        );
        let top = m.call(b, cb, vec![one, one]);
        m.call(b, writes, vec![top, top]);
        let under = m.call(then, cb, vec![one, one]);
        m.call(then, writes, vec![under, under]);
        m.optimise(REUSE | LOADS);
        let stores = stores(&m, b);
        assert_eq!(stores[0], [x, y], "the second read is the first");
        let V::Inst(sum) = stores[1][0] else { panic!() };
        assert!(
            matches!(m.insts[sum as usize].op, Op::Bin(Bin::Add, a, z) if a == after && z == after),
            "read again after the store, once"
        );
        assert_eq!(stores[2], [top, top]);
        assert_eq!(
            super::tests::stores(&m, then),
            [vec![below, below], vec![top, top]]
        );
        m.write();
    }

    #[test]
    fn a_join_of_one_value_and_two_equal_joins() {
        let Diamond {
            k: Kit { mut m, writes, .. },
            x,
            y,
            then,
            other,
            join,
            ..
        } = diamond();
        let i32t = m.int(32);
        let one = m.phi(join, i32t);
        m.set_phi(one, vec![(x, then), (x, other)]);
        let p = m.phi(join, i32t);
        m.set_phi(p, vec![(x, then), (y, other)]);
        let q = m.phi(join, i32t);
        m.set_phi(q, vec![(y, other), (x, then)]);
        m.call(join, writes, vec![one, p]);
        let sum = m.bin(join, Bin::Add, p, q);
        m.call(join, writes, vec![sum, q]);
        m.optimise(FOLD | REUSE);
        assert_eq!(
            m.blocks[join].phis,
            [match p {
                V::Inst(i) => i,
                _ => unreachable!(),
            }]
        );
        let stores = stores(&m, join);
        assert_eq!(stores[0], [x, p]);
        assert_eq!(stores[1][1], p);
        m.write();
    }

    // ---- the passes against an interpreter, on random programs ----

    /// Runs `m` on `inputs`: the stores it makes, in order (and how it
    /// ended). Reads a value before its definition ran: a panic.
    fn run(m: &Module, inputs: &[u32]) -> Vec<(String, Vec<u64>)> {
        let mut vals: Vec<Option<u64>> = vec![None; m.insts.len()];
        let mut memory = [0u64; 16];
        let mut trace = Vec::new();
        let eval = |vals: &[Option<u64>], v: V| -> u64 {
            match v {
                V::Inst(i) => vals[i as usize].expect("a value defined before its use"),
                V::Const(c) => {
                    match (&m.consts[c as usize].1, m.int_bits(m.consts[c as usize].0)) {
                        (Const::Int(x), Some(bits)) => *x as u64 & mask(bits),
                        (Const::Float(bits), _) => u64::from(*bits),
                        _ => 0,
                    }
                }
                _ => panic!("a global or function as a value"),
            }
        };
        let (mut b, mut from) = (0usize, usize::MAX);
        for _ in 0..4000 {
            let blk = &m.blocks[b];
            // Joins take their values together, before any is assigned.
            let joined: Vec<(u32, u64)> = blk
                .phis
                .iter()
                .map(|&p| {
                    let Op::Phi(incoming) = &m.insts[p as usize].op else {
                        panic!("a join")
                    };
                    let v = incoming
                        .iter()
                        .find(|x| x.1 == from)
                        .expect("a value for the edge taken");
                    (p, eval(&vals, v.0))
                })
                .collect();
            for (p, x) in joined {
                vals[p as usize] = Some(x);
            }
            for &i in &blk.body {
                let inst = &m.insts[i as usize];
                let bits = m.int_bits(inst.ty);
                let float = |x: u64| f32::from_bits(x as u32);
                let r = match &inst.op {
                    Op::Bin(op, x, y) => {
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        match bits {
                            Some(bits) => {
                                let r = match op {
                                    Bin::Add => x.wrapping_add(y),
                                    Bin::Sub => x.wrapping_sub(y),
                                    Bin::Mul => x.wrapping_mul(y),
                                    Bin::And => x & y,
                                    Bin::Or => x | y,
                                    Bin::Xor => x ^ y,
                                    Bin::Shl => x << y,
                                    Bin::LShr => x >> y,
                                    Bin::AShr => (signed(bits, x) >> y) as u64,
                                    _ => panic!("no divisions here"),
                                };
                                r & mask(bits)
                            }
                            None => {
                                let (x, y) = (float(x), float(y));
                                let r = match op {
                                    Bin::Add => x + y,
                                    Bin::Sub => x - y,
                                    _ => x * y,
                                };
                                u64::from(r.to_bits())
                            }
                        }
                    }
                    Op::Cmp(p, x, y) => {
                        let wide = m.int_bits(m.type_of(*x));
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        let holds = match wide {
                            Some(bits) => {
                                let (sx, sy) = (signed(bits, x), signed(bits, y));
                                match *p {
                                    pred::EQ => x == y,
                                    pred::NE => x != y,
                                    pred::IUGT => x > y,
                                    pred::IUGE => x >= y,
                                    pred::IULT => x < y,
                                    pred::IULE => x <= y,
                                    pred::SGT => sx > sy,
                                    pred::SGE => sx >= sy,
                                    pred::SLT => sx < sy,
                                    _ => sx <= sy,
                                }
                            }
                            None => {
                                let (x, y) = (float(x), float(y));
                                if x.is_nan() || y.is_nan() {
                                    p & 8 != 0
                                } else {
                                    (p & 1 != 0 && x == y)
                                        || (p & 2 != 0 && x > y)
                                        || (p & 4 != 0 && x < y)
                                }
                            }
                        };
                        u64::from(holds)
                    }
                    Op::Select(c, t, f) => {
                        if eval(&vals, *c) != 0 {
                            eval(&vals, *t)
                        } else {
                            eval(&vals, *f)
                        }
                    }
                    Op::Cast(op, x) => {
                        let from_bits = m.int_bits(m.type_of(*x));
                        let x = eval(&vals, *x);
                        match (op, from_bits, bits) {
                            (Cast::Bitcast, _, _) => x,
                            (Cast::ZExt, _, _) => x,
                            (Cast::SExt, Some(f), Some(t)) => signed(f, x) as u64 & mask(t),
                            (Cast::Trunc, _, Some(t)) => x & mask(t),
                            _ => panic!("a cast the generator does not make"),
                        }
                    }
                    Op::Call(f, args) => {
                        let a: Vec<u64> = args.iter().map(|&v| eval(&vals, v)).collect();
                        let name = m.funcs[*f as usize].name.as_str();
                        match name {
                            "dx.op.loadInput.i32" => {
                                u64::from(inputs[(a[0] ^ a[1]) as usize % inputs.len()])
                            }
                            "dx.op.binary.i32" => a[0].min(a[1]),
                            "dx.op.cbufferLoadLegacy.i32" => u64::from(
                                inputs[a[0] as usize % inputs.len()].rotate_left(a[1] as u32 & 31),
                            ),
                            "dx.op.bufferLoad.i32" => memory[(a[0] ^ a[1]) as usize % 16],
                            "dx.op.waveReadLaneFirst.i32" => a[0] ^ a[1],
                            _ => {
                                memory[a[0] as usize % 16] = a[1];
                                trace.push((name.to_owned(), a));
                                0
                            }
                        }
                    }
                    _ => panic!("an instruction the generator does not make"),
                };
                vals[i as usize] = Some(r);
            }
            from = b;
            b = match blk.term.expect("a terminator") {
                Term::Ret => {
                    trace.push(("ret".into(), Vec::new()));
                    return trace;
                }
                Term::Br(t) => t,
                Term::CondBr(c, t, f) => {
                    if eval(&vals, c) != 0 {
                        t
                    } else {
                        f
                    }
                }
            };
        }
        trace.push(("still running".into(), Vec::new()));
        trace
    }

    /// A random structured program over a few registers, as the lowering
    /// makes them: every register joined at every join, conditions tested
    /// again behind their branch, values computed again.
    struct Gen {
        k: Kit,
        rng: u64,
        regs: Vec<V>,
        conds: Vec<V>,
        cur: usize,
        input: V,
        table: V,
        wave: V,
        /// The operands of the block's last read (to read the place again,
        /// and to store to it).
        last: Option<(V, V)>,
    }

    impl Gen {
        fn next(&mut self, n: u64) -> u64 {
            self.rng ^= self.rng << 13;
            self.rng ^= self.rng >> 7;
            self.rng ^= self.rng << 17;
            (self.rng >> 11) % n
        }

        fn reg(&mut self) -> V {
            let n = self.next(self.regs.len() as u64) as usize;
            self.regs[n]
        }

        /// A register or a small constant.
        fn value(&mut self) -> V {
            match self.next(4) {
                0 => {
                    let k = [0u32, 1, 2, 31, u32::MAX, 0x8000_0000, 7][self.next(7) as usize];
                    self.k.m.i32(k)
                }
                _ => self.reg(),
            }
        }

        fn cond(&mut self) -> V {
            let c = self.cur;
            let made = match self.next(6) {
                0 if !self.conds.is_empty() => {
                    let n = self.next(self.conds.len() as u64) as usize;
                    return self.conds[n];
                }
                1 if self.conds.len() > 1 => {
                    let (a, b) = (
                        self.next(self.conds.len() as u64),
                        self.next(self.conds.len() as u64),
                    );
                    let op = [Bin::And, Bin::Or, Bin::Xor][self.next(3) as usize];
                    self.k
                        .m
                        .bin(c, op, self.conds[a as usize], self.conds[b as usize])
                }
                2 if !self.conds.is_empty() => {
                    let n = self.next(self.conds.len() as u64) as usize;
                    let t = self.k.m.bool(true);
                    self.k.m.bin(c, Bin::Xor, self.conds[n], t)
                }
                _ => {
                    let p = pred::EQ + self.next(10) as u8;
                    let (x, y) = (self.reg(), self.value());
                    self.k.m.cmp(c, p, x, y)
                }
            };
            self.conds.push(made);
            made
        }

        fn statement(&mut self) {
            let c = self.cur;
            let d = self.next(self.regs.len() as u64) as usize;
            let i32t = self.k.m.int(32);
            let f32t = self.k.m.float();
            let r = match self.next(14) {
                0..=3 => {
                    let op = [Bin::Add, Bin::Sub, Bin::Mul, Bin::And, Bin::Or, Bin::Xor]
                        [self.next(6) as usize];
                    let (x, y) = (self.value(), self.value());
                    self.k.m.bin(c, op, x, y)
                }
                4 => {
                    let op = [Bin::Shl, Bin::LShr, Bin::AShr][self.next(3) as usize];
                    let x = self.value();
                    let by = self.next(32) as u32;
                    let by = self.k.m.i32(by);
                    self.k.m.bin(c, op, x, by)
                }
                5 | 6 => {
                    // A guarded write: the old value where the guard fails.
                    let g = self.cond();
                    let x = self.value();
                    self.k.m.select(self.cur, g, x, self.regs[d])
                }
                7 => {
                    let (x, y) = (self.value(), self.value());
                    let f = [self.k.pure, self.input, self.table, self.wave][self.next(4) as usize];
                    self.k.m.call(c, f, vec![x, y])
                }
                8 | 9 => {
                    let again = self.next(2) == 0;
                    let (x, y) = match self.last {
                        Some(last) if again => last,
                        _ => (self.value(), self.value()),
                    };
                    self.last = Some((x, y));
                    self.k.m.call(c, self.k.reads, vec![x, y])
                }
                10 => {
                    // A store, half the time to the place read last.
                    let (mut x, y) = (self.value(), self.value());
                    let there = self.next(2) == 0;
                    if let Some((a, b)) = self.last
                        && there
                    {
                        x = self.k.m.bin(c, Bin::Xor, a, b);
                    }
                    self.k.m.call(c, self.k.writes, vec![x, y]);
                    return;
                }
                11 => {
                    // Float arithmetic, read back as bits.
                    let (x, y) = (self.value(), self.value());
                    let (x, y) = (
                        self.k.m.cast(c, Cast::Bitcast, x, f32t),
                        self.k.m.cast(c, Cast::Bitcast, y, f32t),
                    );
                    let op = [Bin::Add, Bin::Sub, Bin::Mul][self.next(3) as usize];
                    let f = self.k.m.bin(c, op, x, y);
                    if self.next(2) == 0 {
                        let p = self.next(16) as u8;
                        let t = self.k.m.cmp(c, p, f, y);
                        self.conds.push(t);
                    }
                    self.k.m.cast(c, Cast::Bitcast, f, i32t)
                }
                12 => {
                    let g = self.cond();
                    self.k.m.cast(self.cur, Cast::ZExt, g, i32t)
                }
                _ => {
                    let x = self.value();
                    let f = self.k.m.cast(c, Cast::Bitcast, x, f32t);
                    self.k.m.cast(c, Cast::Bitcast, f, i32t)
                }
            };
            self.regs[d] = r;
        }

        fn code(&mut self, depth: u32) {
            for _ in 0..1 + self.next(6) {
                match self.next(8) {
                    0 | 1 if depth > 0 => self.branch(depth - 1),
                    2 if depth > 0 => self.repeat(depth - 1),
                    _ => self.statement(),
                }
            }
        }

        /// if / else, every register joined.
        fn branch(&mut self, depth: u32) {
            let c = self.cond();
            let i32t = self.k.m.int(32);
            let (then, other, join) = (
                self.k.m.new_block(),
                self.k.m.new_block(),
                self.k.m.new_block(),
            );
            self.k.m.terminate(self.cur, Term::CondBr(c, then, other));
            let (before, known) = (self.regs.clone(), self.conds.len());
            self.cur = then;
            self.last = None;
            self.code(depth);
            let (then_regs, then_end) = (std::mem::replace(&mut self.regs, before), self.cur);
            self.k.m.terminate(then_end, Term::Br(join));
            self.conds.truncate(known);
            self.cur = other;
            self.last = None;
            if self.next(3) != 0 {
                self.code(depth);
            }
            let other_end = self.cur;
            self.k.m.terminate(other_end, Term::Br(join));
            self.conds.truncate(known);
            for (r, &t) in then_regs.iter().enumerate() {
                let p = self.k.m.phi(join, i32t);
                self.k
                    .m
                    .set_phi(p, vec![(t, then_end), (self.regs[r], other_end)]);
                self.regs[r] = p;
            }
            self.cur = join;
            self.last = None;
        }

        /// A loop that runs at most a few times, every register joined at
        /// its head.
        fn repeat(&mut self, depth: u32) {
            let i32t = self.k.m.int(32);
            let (head, exit) = (self.k.m.new_block(), self.k.m.new_block());
            let before = self.cur;
            self.k.m.terminate(before, Term::Br(head));
            let entering = self.regs.clone();
            let joins: Vec<V> = (0..self.regs.len())
                .map(|_| self.k.m.phi(head, i32t))
                .collect();
            let count = self.k.m.phi(head, i32t);
            self.regs = joins.clone();
            let known = self.conds.len();
            self.cur = head;
            self.last = None;
            self.code(depth);
            let one = self.k.m.i32(1);
            let next = self.k.m.bin(self.cur, Bin::Add, count, one);
            let limit = 1 + self.next(3) as u32;
            let limit = self.k.m.i32(limit);
            let mut more = self.k.m.cmp(self.cur, pred::IULT, next, limit);
            if self.next(2) == 0 {
                let c = self.cond();
                more = self.k.m.bin(self.cur, Bin::And, more, c);
            }
            let latch = self.cur;
            self.k.m.terminate(latch, Term::CondBr(more, head, exit));
            for (r, &p) in joins.iter().enumerate() {
                self.k
                    .m
                    .set_phi(p, vec![(entering[r], before), (self.regs[r], latch)]);
            }
            let zero = self.k.m.i32(0);
            self.k.m.set_phi(count, vec![(zero, before), (next, latch)]);
            self.conds.truncate(known);
            self.cur = exit;
            self.last = None;
        }
    }

    fn random_program(seed: u64) -> Module {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let input =
            k.m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let table = k.m.function(
            "dx.op.cbufferLoadLegacy.i32",
            fty,
            Some(Attr::ReadOnly),
            false,
        );
        let wave = k.m.function(
            "dx.op.waveReadLaneFirst.i32",
            fty,
            Some(Attr::NoUnwind),
            false,
        );
        let b = k.b;
        let mut g = Gen {
            k,
            rng: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
            regs: Vec::new(),
            conds: Vec::new(),
            cur: b,
            input,
            table,
            wave,
            last: None,
        };
        for r in 0..5 {
            let (x, y) = (g.k.m.i32(r), g.k.m.i32(r * 3));
            let v = g.k.m.call(b, input, vec![x, y]);
            g.regs.push(v);
        }
        g.code(3);
        g.code(2);
        // Every register is read at the end.
        for r in 0..g.regs.len() {
            let at = g.k.m.i32(r as u32);
            g.k.m.call(g.cur, g.k.writes, vec![at, g.regs[r]]);
        }
        g.k.m.terminate(g.cur, Term::Ret);
        g.k.m
    }

    #[test]
    fn every_pass_leaves_what_random_programs_store() {
        let mut removed = 0;
        for seed in 1..=400u64 {
            let plain = random_program(seed);
            let inputs: Vec<Vec<u32>> = (0..6u32)
                .map(|n| {
                    (0..7u32)
                        .map(|i| match n {
                            0 => 0,
                            1 => i,
                            2 => u32::MAX - i,
                            _ => {
                                (seed as u32 ^ n)
                                    .wrapping_mul(0x9E37_79B9)
                                    .rotate_left(i * 5)
                                    ^ (i << 28)
                            }
                        })
                        .collect()
                })
                .collect();
            let expected: Vec<_> = inputs.iter().map(|i| run(&plain, i)).collect();
            let written: usize = plain
                .blocks
                .iter()
                .map(|b| b.body.len() + b.phis.len())
                .sum();
            for passes in [
                DEAD,
                FOLD,
                REUSE,
                FACTS,
                LOADS,
                FOLD | FACTS,
                FOLD | REUSE | DEAD,
                ALL,
            ] {
                let mut m = random_program(seed);
                m.optimise(passes);
                for (i, want) in inputs.iter().zip(&expected) {
                    assert_eq!(&run(&m, i), want, "seed {seed}, passes {passes}");
                }
                if passes == ALL {
                    let left: usize = m.blocks.iter().map(|b| b.body.len() + b.phis.len()).sum();
                    removed += written - left;
                }
                m.write();
            }
        }
        // The programs are of the wasteful kind: the passes find work.
        assert!(removed > 4000, "{removed} instructions removed");
    }

    #[test]
    fn bounded_float_and_guarded_select_folding() {
        // Part 1: `float_k` and `bounded` finite-value analysis.
        {
            let mut k = kit();
            let (i32t, f32t) = (k.m.int(32), k.m.float());
            let unary_ty = k.m.func_ty(f32t, vec![i32t, f32t]);
            k.m.ptr(unary_ty);
            let unary = k.m.function("dx.op.unary.f32", unary_ty, Some(Attr::ReadNone), false);
            let bin_ty = k.m.func_ty(f32t, vec![i32t, f32t, f32t]);
            k.m.ptr(bin_ty);
            let bin = k.m.function("dx.op.binary.f32", bin_ty, Some(Attr::ReadNone), false);
            let (zero, one) = (k.m.i32(0), k.m.i32(1));
            let raw_i = k.m.call(k.b, k.reads, vec![zero, one]);
            let unk_f = k.m.cast(k.b, Cast::Bitcast, raw_i, f32t);
            let f_two = k.m.f32(2.0f32.to_bits());
            let f_nan = k.m.f32(f32::NAN.to_bits());
            let f_inf = k.m.f32(f32::INFINITY.to_bits());
            let f_huge = k.m.f32(1e38f32.to_bits());
            assert_eq!(k.m.float_k(f_two), Some(2.0));
            assert!(k.m.bounded(f_two, 8).is_some());
            assert!(k.m.bounded(f_nan, 8).is_none());
            assert!(k.m.bounded(f_inf, 8).is_none());
            assert!(k.m.bounded(unk_f, 8).is_none());
            let as_f = k.m.cast(k.b, Cast::UiToFp, raw_i, f32t);
            assert!(k.m.bounded(as_f, 8).is_some());
            let (k7, k35, k36, f_zero) = (k.m.i32(7), k.m.i32(35), k.m.i32(36), k.m.f32(0));
            let sat = k.m.call(k.b, unary, vec![k7, unk_f]);
            assert_eq!(k.m.bounded(sat, 8), Some(0.0));
            let lo = k.m.call(k.b, bin, vec![k35, unk_f, f_zero]);
            let clamped = k.m.call(k.b, bin, vec![k36, lo, f_two]);
            assert!(k.m.bounded(clamped, 8).is_some());
            let overflow = k.m.bin(k.b, Bin::Mul, f_huge, f_huge);
            assert!(k.m.bounded(overflow, 8).is_none());
        }

        // Part 2: Same-guard and `and`-implied select folding: private inner select is
        // bypassed, while a shared external use is preserved intact.
        let mut k = kit();
        let (zero, one, two) = (k.m.i32(0), k.m.i32(1), k.m.i32(2));
        let raw_i = k.m.call(k.b, k.reads, vec![zero, one]);
        let g = k.m.cmp(k.b, pred::NE, raw_i, zero);
        let h = k.m.cmp(k.b, pred::IULT, raw_i, two);
        let g_and_h = k.m.bin(k.b, Bin::And, g, h);
        let a = k.m.call(k.b, k.reads, vec![one, two]);
        let old = k.m.call(k.b, k.reads, vec![two, zero]);
        let s1 = k.m.select(k.b, g, a, old);
        let inc1 = k.m.bin(k.b, Bin::Add, s1, one);
        let outer1 = k.m.select(k.b, g_and_h, inc1, old);
        let s2 = k.m.select(k.b, g, a, old);
        let inc_shared = k.m.bin(k.b, Bin::Add, s2, two);
        let outer2 = k.m.select(k.b, g, inc_shared, old);
        k.m.call(k.b, k.writes, vec![zero, outer1]);
        k.m.call(k.b, k.writes, vec![one, inc_shared]);
        k.m.call(k.b, k.writes, vec![two, outer2]);
        k.m.terminate(k.b, Term::Ret);
        let before_outs: Vec<_> = [0u32, 1, 2, 5]
            .into_iter()
            .map(|x| run(&k.m, &[x, 10, 20, 30]))
            .collect();
        k.m.optimise(FOLD | DEAD);
        for (x, want) in [0u32, 1, 2, 5].into_iter().zip(&before_outs) {
            assert_eq!(&run(&k.m, &[x, 10, 20, 30]), want, "x={x}");
        }
        // `s1` became dead and was dropped; `s2`, `outer1`, `outer2` remain (3 selects, not 4).
        assert_eq!(k.m.test_stats().selects, 3);
    }

    #[test]
    fn optimize_exchanges_ping_pong_and_loop_safety() {
        let build_exchange = |m: &mut Module, b: usize, barrier: V, base: V| -> ExchangeSite {
            let zero = m.i32(0);
            let V::Inst(bank_add) = m.bin(b, Bin::Add, base, zero) else {
                unreachable!()
            };
            let op_code = m.i32(80);
            let mode = m.i32(9);
            let V::Inst(sync_barrier) = m.call(b, barrier, vec![op_code, mode]) else {
                unreachable!()
            };
            let V::Inst(release_barrier) = m.call(b, barrier, vec![op_code, mode]) else {
                unreachable!()
            };
            ExchangeSite {
                bank_add,
                read_block: b,
                sync_barrier,
                release_barrier,
                slots: 1,
            }
        };
        let make_barrier = |m: &mut Module| -> V {
            let i32t = m.int(32);
            let void = m.void();
            let bty = m.func_ty(void, vec![i32t, i32t]);
            m.ptr(bty);
            m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false)
        };

        // 1. Two sequential exchanges in straight-line code: ping-pong drops both releases (4 -> 2).
        {
            let mut k = kit();
            let barrier = make_barrier(&mut k.m);
            let base = k.m.i32(0);
            let s1 = build_exchange(&mut k.m, k.b, barrier, base);
            let s2 = build_exchange(&mut k.m, k.b, barrier, base);
            k.m.terminate(k.b, Term::Ret);
            k.m.optimize_exchanges(&[s1, s2], 3, 16);
            assert_eq!(k.m.test_stats().barriers, 2);
        }

        // 2. Single exchange inside a self-loop: MUST keep release barrier (loop safety, 2 -> 2).
        {
            let mut k = kit();
            let barrier = make_barrier(&mut k.m);
            let head = k.m.new_block();
            let exit = k.m.new_block();
            k.m.terminate(k.b, Term::Br(head));
            let base = k.m.i32(0);
            let s1 = build_exchange(&mut k.m, head, barrier, base);
            let flag = k.m.call(head, k.reads, vec![base, base]);
            let cond = k.m.cmp(head, pred::NE, flag, base);
            k.m.terminate(head, Term::CondBr(cond, head, exit));
            k.m.terminate(exit, Term::Ret);
            k.m.optimize_exchanges(&[s1], 3, 16);
            assert_eq!(
                k.m.test_stats().barriers,
                2,
                "single exchange in loop must keep release barrier to avoid backedge race"
            );
        }

        // 3. Two exchanges inside a loop: ping-pong retires each bank via the other's sync (4 -> 2).
        {
            let mut k = kit();
            let barrier = make_barrier(&mut k.m);
            let head = k.m.new_block();
            let exit = k.m.new_block();
            k.m.terminate(k.b, Term::Br(head));
            let base = k.m.i32(0);
            let s1 = build_exchange(&mut k.m, head, barrier, base);
            let s2 = build_exchange(&mut k.m, head, barrier, base);
            let flag = k.m.call(head, k.reads, vec![base, base]);
            let cond = k.m.cmp(head, pred::NE, flag, base);
            k.m.terminate(head, Term::CondBr(cond, head, exit));
            k.m.terminate(exit, Term::Ret);
            k.m.optimize_exchanges(&[s1, s2], 3, 16);
            assert_eq!(k.m.test_stats().barriers, 2);
        }

        // 4. Bypass diamond (`B0 -> B1(ex) | B2(empty) -> B3(ex)`): 2 banks keeps B0's release,
        //    3 banks assigns B3 bank 2 and drops all 3 releases.
        for (num_banks, want_barriers) in [(2, 4), (3, 3)] {
            let mut k = kit();
            let barrier = make_barrier(&mut k.m);
            let b1 = k.m.new_block();
            let b2 = k.m.new_block();
            let b3 = k.m.new_block();
            let base = k.m.i32(0);
            let s0 = build_exchange(&mut k.m, k.b, barrier, base);
            let flag = k.m.call(k.b, k.reads, vec![base, base]);
            let cond = k.m.cmp(k.b, pred::NE, flag, base);
            k.m.terminate(k.b, Term::CondBr(cond, b1, b2));
            let s1 = build_exchange(&mut k.m, b1, barrier, base);
            k.m.terminate(b1, Term::Br(b3));
            k.m.terminate(b2, Term::Br(b3));
            let s3 = build_exchange(&mut k.m, b3, barrier, base);
            k.m.terminate(b3, Term::Ret);
            k.m.optimize_exchanges(&[s0, s1, s3], num_banks, 16);
            assert_eq!(
                k.m.test_stats().barriers,
                want_barriers,
                "num_banks={num_banks}"
            );
        }
    }

    #[test]
    fn fuse_exchanges_merges_independent_and_preserves_deps() {
        let make_barrier = |m: &mut Module| -> V {
            let i32t = m.int(32);
            let void = m.void();
            let bty = m.func_ty(void, vec![i32t, i32t]);
            m.ptr(bty);
            m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false)
        };
        let emit_site = |m: &mut Module, b: usize, barrier: V, lds: V, base: V, mine: V| -> (ExchangeSite, V, V) {
            let zero = m.i32(0);
            let one = m.i32(1);
            let pair = m.bin(b, Bin::Add, base, zero);
            let V::Inst(bank_add) = pair else { unreachable!() };
            let ptr = m.element(b, lds, pair);
            m.store(b, ptr, mine);
            let op = m.i32(80);
            let mode = m.i32(9);
            let V::Inst(sync_barrier) = m.call(b, barrier, vec![op, mode]) else { unreachable!() };
            let k1 = m.bin(b, Bin::Add, pair, one);
            let p0 = m.element(b, lds, pair);
            let p1 = m.element(b, lds, k1);
            let lo = m.load(b, p0);
            let hi = m.load(b, p1);
            let V::Inst(release_barrier) = m.call(b, barrier, vec![op, mode]) else { unreachable!() };
            (
                ExchangeSite { bank_add, read_block: b, sync_barrier, release_barrier, slots: 1 },
                lo,
                hi,
            )
        };
        let mut k = kit();
        let barrier = make_barrier(&mut k.m);
        let i32t = k.m.int(32);
        let arr = k.m.array(64, i32t);
        let lds = k.m.global("lds", arr, 3);
        let base = k.m.i32(0);
        let x0 = k.m.i32(7);
        let x1 = k.m.i32(11);
        let (s0, lo0, hi0) = emit_site(&mut k.m, k.b, barrier, lds, base, x0);
        let sum0 = k.m.bin(k.b, Bin::Add, lo0, hi0);
        let indep = k.m.bin(k.b, Bin::Xor, x1, x0);
        let (s1, lo1, _hi1) = emit_site(&mut k.m, k.b, barrier, lds, base, indep);
        let dep = k.m.bin(k.b, Bin::Add, sum0, lo1);
        let (s2, _lo2, _hi2) = emit_site(&mut k.m, k.b, barrier, lds, base, dep);
        let p_other = k.m.element(k.b, lds, x1);
        k.m.store(k.b, p_other, x0);
        let (s3, _lo3, _hi3) = emit_site(&mut k.m, k.b, barrier, lds, base, x1);
        k.m.terminate(k.b, Term::Ret);
        let mut sites = vec![s0, s1, s2, s3];
        k.m.fuse_exchanges(&mut sites, 8, 2);
        assert_eq!(sites.len(), 3, "s0+s1 fuse; s2 depends on s0/s1; s3 blocked by store");
        assert_eq!(sites[0].slots, 2);
        assert_eq!(sites[1].slots, 1);
        assert_eq!(sites[2].slots, 1);
        k.m.optimize_exchanges(&sites, 3, 16);
        assert_eq!(k.m.test_stats().barriers, 3);
    }

    #[test]
    fn wave_e_bounded_legacy_mul_and_pure_identities() {
        let mut k = kit();
        let f32t = k.m.float();
        let i32t = k.m.int(32);
        let ufty = k.m.func_ty(f32t, vec![i32t, f32t]);
        let bfty = k.m.func_ty(f32t, vec![i32t, f32t, f32t]);
        let unary = k.m.function("dx.op.unary.f32", ufty, Some(Attr::ReadNone), false);
        let binary = k.m.function("dx.op.binary.f32", bfty, Some(Attr::ReadNone), false);
        let lane_ty = k.m.func_ty(i32t, vec![i32t]);
        let lane_fn = k.m.function("dx.op.waveGetLaneIndex", lane_ty, Some(Attr::ReadOnly), false);

        let (zero_i, one_i, two_i) = (k.m.i32(0), k.m.i32(1), k.m.i32(2));
        let (op_fabs, op_sat, op_exp, op_sqrt, op_fmax, op_fmin) = (
            k.m.i32(6),
            k.m.i32(7),
            k.m.i32(21),
            k.m.i32(24),
            k.m.i32(35),
            k.m.i32(36),
        );
        let zero_f = k.m.f32(0);
        let eps_f = k.m.f32(1.0e-5f32.to_bits());
        let cap_f = k.m.f32(4.0f32.to_bits());
        let raw_a = k.m.call(k.b, k.reads, vec![zero_i, one_i]);
        let raw_b = k.m.call(k.b, k.reads, vec![one_i, two_i]);
        let fa = k.m.cast(k.b, Cast::Bitcast, raw_a, f32t);
        let fb = k.m.cast(k.b, Cast::Bitcast, raw_b, f32t);

        // 1. `bounded()` recognizes `FMin(|fa|, 4.0)`, `Exp(-Saturate(fb))` (while rejecting
        //    unbounded `Exp(-|fb|)` because `FAbs(NaN)` is `NaN`), `Sqrt(Saturate(fa))`,
        //    and `fdiv / FMax(fb, 1e-5)`.
        let abs_a = k.m.call(k.b, unary, vec![op_fabs, fa]);
        let clamped_a = k.m.call(k.b, binary, vec![op_fmin, abs_a, cap_f]);
        let abs_b = k.m.call(k.b, unary, vec![op_fabs, fb]);
        let neg_abs_b = k.m.bin(k.b, Bin::Sub, zero_f, abs_b);
        let exp_unbounded = k.m.call(k.b, unary, vec![op_exp, neg_abs_b]);
        let sat_b = k.m.call(k.b, unary, vec![op_sat, fb]);
        let neg_sat_b = k.m.bin(k.b, Bin::Sub, zero_f, sat_b);
        let exp_b = k.m.call(k.b, unary, vec![op_exp, neg_sat_b]);
        let sat_a = k.m.call(k.b, unary, vec![op_sat, fa]);
        let sqrt_a = k.m.call(k.b, unary, vec![op_sqrt, sat_a]);
        let denom = k.m.call(k.b, binary, vec![op_fmax, fb, eps_f]);
        let div_v = k.m.bin(k.b, Bin::SDiv, clamped_a, denom);
        assert!(k.m.bounded(clamped_a, 12).is_some());
        assert!(k.m.bounded(exp_unbounded, 12).is_none());
        assert!(k.m.bounded(exp_b, 12).is_some());
        assert!(k.m.bounded(sqrt_a, 12).is_some());
        assert!(k.m.bounded(div_v, 12).is_some());

        // 2. Post-lowering `legacy_mul` select folds when both operands are finite (`clamped_a * exp_b`)
        //    and when `a == b` (`fa * fa`), while staying intact for unknown `fa * fb` (`0 * Inf = 0`).
        let prod_fin = k.m.bin(k.b, Bin::Mul, clamped_a, exp_b);
        let z_fin = k.m.cmp(k.b, pred::OEQ, clamped_a, zero_f);
        let leg_fin = k.m.select(k.b, z_fin, zero_f, prod_fin);

        let prod_sq = k.m.bin(k.b, Bin::Mul, fa, fa);
        let min_sq = k.m.call(k.b, binary, vec![op_fmin, abs_a, abs_a]);
        let z_sq = k.m.cmp(k.b, pred::OEQ, min_sq, zero_f);
        let leg_sq = k.m.select(k.b, z_sq, zero_f, prod_sq);

        let prod_unk = k.m.bin(k.b, Bin::Mul, fa, fb);
        let min_unk = k.m.call(k.b, binary, vec![op_fmin, abs_a, abs_b]);
        let z_unk = k.m.cmp(k.b, pred::OEQ, min_unk, zero_f);
        let leg_unk = k.m.select(k.b, z_unk, zero_f, prod_unk);

        // 3. Pure identities: `FAbs(Saturate(fa)) -> Saturate(fa)`, `Saturate(Saturate(fa)) -> Saturate(fa)`,
        //    associative `(x & 0xFF) & 0x0F -> x & 0x0F`, `x ^ x -> 0`, and `waveGetLaneIndex` Pure CSE.
        let abs_sat = k.m.call(k.b, unary, vec![op_fabs, sat_a]);
        let sat_sat = k.m.call(k.b, unary, vec![op_sat, sat_a]);
        let m_ff = k.m.i32(0xFF);
        let m_0f = k.m.i32(0x0F);
        let and1 = k.m.bin(k.b, Bin::And, raw_a, m_ff);
        let and2 = k.m.bin(k.b, Bin::And, and1, m_0f);
        let xor_self = k.m.bin(k.b, Bin::Xor, raw_a, raw_a);
        let op_lane = k.m.i32(111);
        let l1 = k.m.call(k.b, lane_fn, vec![op_lane]);
        let l2 = k.m.call(k.b, lane_fn, vec![op_lane]);

        let i_fin = k.m.cast(k.b, Cast::Bitcast, leg_fin, i32t);
        let i_sq = k.m.cast(k.b, Cast::Bitcast, leg_sq, i32t);
        let i_unk = k.m.cast(k.b, Cast::Bitcast, leg_unk, i32t);
        let i_abs_sat = k.m.cast(k.b, Cast::Bitcast, abs_sat, i32t);
        let i_sat_sat = k.m.cast(k.b, Cast::Bitcast, sat_sat, i32t);
        k.m.call(k.b, k.writes, vec![i_fin, i_sq]);
        k.m.call(k.b, k.writes, vec![i_unk, i_abs_sat]);
        k.m.call(k.b, k.writes, vec![i_sat_sat, and2]);
        k.m.call(k.b, k.writes, vec![xor_self, l1]);
        k.m.call(k.b, k.writes, vec![l2, l1]);
        k.m.terminate(k.b, Term::Ret);

        k.m.optimise(FOLD | REUSE | DEAD);
        // Only the unknown `fa * fb` legacy_mul select survives (1 select, not 3).
        assert_eq!(k.m.test_stats().selects, 1);
        let st = stores(&k.m, k.b);
        assert_eq!(st[1][1], st[2][0], "FAbs(Saturate) and Saturate(Saturate) both fold to Saturate");
        assert_eq!(st[3][0], zero_i, "x ^ x folds to 0");
        assert_eq!(st[4][0], st[4][1], "duplicate waveGetLaneIndex CSEs");
    }

    #[test]
    fn wave_e_multi_use_reverse_guard_select_fold() {
        // Shared inner `select(g, a, old)` feeds TWO pure ops (`add` and `xor`), both
        // observed ONLY under guards implying `g` (`g & h` and BDD `select(k, false, g)`).
        // Also an external unguarded use of a second select `s_ext` MUST NOT be stripped.
        let mut k = kit();
        let (zero, one, two) = (k.m.i32(0), k.m.i32(1), k.m.i32(2));
        let f_false = k.m.bool(false);
        let raw = k.m.call(k.b, k.reads, vec![zero, one]);
        let g = k.m.cmp(k.b, pred::NE, raw, zero);
        let h = k.m.cmp(k.b, pred::IULT, raw, two);
        let kk = k.m.cmp(k.b, pred::EQ, raw, two);
        let g_and_h = k.m.bin(k.b, Bin::And, g, h);
        let bdd_g = k.m.select(k.b, kk, f_false, g); // !kk & g => g
        let a = k.m.call(k.b, k.reads, vec![one, two]);
        let old = k.m.call(k.b, k.reads, vec![two, zero]);

        let s_shared = k.m.select(k.b, g, a, old);
        let p1 = k.m.bin(k.b, Bin::Add, s_shared, one);
        let p2 = k.m.bin(k.b, Bin::Xor, s_shared, two);
        let o1 = k.m.select(k.b, g_and_h, p1, old);
        let o2 = k.m.select(k.b, bdd_g, p2, old);

        let s_ext = k.m.select(k.b, g, a, old);
        let p3 = k.m.bin(k.b, Bin::Add, s_ext, two);
        k.m.call(k.b, k.writes, vec![o1, o2]);
        k.m.call(k.b, k.writes, vec![p3, zero]);
        k.m.terminate(k.b, Term::Ret);

        let before: Vec<_> = [0u32, 1, 2, 3]
            .into_iter()
            .map(|x| run(&k.m, &[x, 10, 20, 30]))
            .collect();
        k.m.optimise(FOLD | DEAD);
        for (x, want) in [0u32, 1, 2, 3].into_iter().zip(&before) {
            assert_eq!(&run(&k.m, &[x, 10, 20, 30]), want, "x={x}");
        }
        // `s_shared` was eliminated across both pure uses; `bdd_g`, `o1`, `o2`, `s_ext` remain (4, not 5).
        assert_eq!(k.m.test_stats().selects, 4);
    }

    #[test]
    fn wave_e_interference_coloring_eliminates_loop_merge_releases() {
        let make_barrier = |m: &mut Module| -> V {
            let i32t = m.int(32);
            let void = m.void();
            let bty = m.func_ty(void, vec![i32t, i32t]);
            m.ptr(bty);
            m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false)
        };
        let build_ex = |m: &mut Module, b: usize, barrier: V, base: V| -> ExchangeSite {
            let zero = m.i32(0);
            let V::Inst(bank_add) = m.bin(b, Bin::Add, base, zero) else {
                unreachable!()
            };
            let op = m.i32(80);
            let mode = m.i32(9);
            let V::Inst(sync_barrier) = m.call(b, barrier, vec![op, mode]) else {
                unreachable!()
            };
            let V::Inst(release_barrier) = m.call(b, barrier, vec![op, mode]) else {
                unreachable!()
            };
            ExchangeSite {
                bank_add,
                read_block: b,
                sync_barrier,
                release_barrier,
                slots: 1,
            }
        };
        // Diamond inside a loop (`H(s0) -> {L1(s1), L2(s2)} -> M(s3) -> H | Exit`):
        // Interference graph is a 4-clique-free graph where 3/4-bank coloring assigns
        // distinct banks to every adjacent pair across forward edges AND backedge,
        // dropping ALL 4 release barriers (8 -> 4 barriers).
        let mut k = kit();
        let barrier = make_barrier(&mut k.m);
        let h = k.m.new_block();
        let l1 = k.m.new_block();
        let l2 = k.m.new_block();
        let m = k.m.new_block();
        let exit = k.m.new_block();
        let base = k.m.i32(0);
        k.m.terminate(k.b, Term::Br(h));
        let s0 = build_ex(&mut k.m, h, barrier, base);
        let f1 = k.m.call(h, k.reads, vec![base, base]);
        let c1 = k.m.cmp(h, pred::NE, f1, base);
        k.m.terminate(h, Term::CondBr(c1, l1, l2));
        let s1 = build_ex(&mut k.m, l1, barrier, base);
        k.m.terminate(l1, Term::Br(m));
        let s2 = build_ex(&mut k.m, l2, barrier, base);
        k.m.terminate(l2, Term::Br(m));
        let s3 = build_ex(&mut k.m, m, barrier, base);
        let f2 = k.m.call(m, k.reads, vec![base, base]);
        let c2 = k.m.cmp(m, pred::NE, f2, base);
        k.m.terminate(m, Term::CondBr(c2, h, exit));
        k.m.terminate(exit, Term::Ret);
        k.m.optimize_exchanges(&[s0, s1, s2, s3], 4, 16);
        assert_eq!(
            k.m.test_stats().barriers,
            4,
            "interference coloring with 4 banks should eliminate all 4 release barriers"
        );
    }

    #[test]
    fn wave_e_legacy_mul_and_subnormal_ftz_soundness() {
        let mut k = kit();
        let f32t = k.m.float();
        let i32t = k.m.int(32);
        let bfty = k.m.func_ty(f32t, vec![i32t, f32t, f32t]);
        let binary = k.m.function("dx.op.binary.f32", bfty, Some(Attr::ReadNone), false);
        let (zero_i, one_i, op_fmax) = (k.m.i32(0), k.m.i32(1), k.m.i32(35));
        let zero_f = k.m.f32(0);
        let sub_f = k.m.f32(1.0e-40f32.to_bits());
        let fin_f = k.m.f32(1.0e-10f32.to_bits());
        let raw_b = k.m.call(k.b, k.reads, vec![zero_i, one_i]);
        let fb = k.m.cast(k.b, Cast::Bitcast, raw_b, f32t);

        // Regression #7: subnormal constants must NOT be treated as non-zero / normal under FTZ.
        let div_sub = k.m.bin(k.b, Bin::SDiv, fin_f, sub_f);
        let fmax_sub = k.m.call(k.b, binary, vec![op_fmax, fb, sub_f]);
        let div_fmax_sub = k.m.bin(k.b, Bin::SDiv, fin_f, fmax_sub);
        assert!(k.m.bounded(div_sub, 12).is_none());
        assert!(k.m.bounded(div_fmax_sub, 12).is_none());

        // Regression #7: `legacy_mul` with subnormal factor must keep its zero-check select
        // (under FTZ `1e-40` flushes to 0, so `sub_f * Inf` needs the zero check).
        let prod_sub = k.m.bin(k.b, Bin::Mul, sub_f, fb);
        let z_sub = k.m.cmp(k.b, pred::OEQ, fb, zero_f);
        let leg_sub = k.m.select(k.b, z_sub, zero_f, prod_sub);

        // Regression #6: `select(fcmp oeq b, 0.0, +0.0, fmul(0.0, b))` where `asked == b`
        // (does NOT cover `a == 0.0`) must NOT fold to `+0.0` (when `b = +Inf`, original is NaN!).
        let prod_zero_other = k.m.bin(k.b, Bin::Mul, zero_f, fb);
        let z_other = k.m.cmp(k.b, pred::OEQ, fb, zero_f);
        let leg_other = k.m.select(k.b, z_other, zero_f, prod_zero_other);

        // Regression: bare signed `FMin(0.0, fb)` must NOT match `legacy_mul`'s `FMin(|a|, |b|)`
        // (for `fb = -Inf`, `FMin(0.0, -Inf) = -Inf != 0.0`, so `0.0 * -Inf = NaN`, not `+0.0`).
        let op_fmin = k.m.i32(36);
        let prod_signed_fmin = k.m.bin(k.b, Bin::Mul, zero_f, fb);
        let signed_fmin = k.m.call(k.b, binary, vec![op_fmin, zero_f, fb]);
        let z_signed_fmin = k.m.cmp(k.b, pred::OEQ, signed_fmin, zero_f);
        let leg_signed_fmin = k.m.select(k.b, z_signed_fmin, zero_f, prod_signed_fmin);

        // Contrast: when `asked == a` (`0.0`), folding to `+0.0` IS exact.
        let prod_zero_same = k.m.bin(k.b, Bin::Mul, zero_f, fb);
        let z_same = k.m.cmp(k.b, pred::OEQ, zero_f, zero_f);
        let leg_same = k.m.select(k.b, z_same, zero_f, prod_zero_same);

        let i_sub = k.m.cast(k.b, Cast::Bitcast, leg_sub, i32t);
        let i_other = k.m.cast(k.b, Cast::Bitcast, leg_other, i32t);
        let i_signed_fmin = k.m.cast(k.b, Cast::Bitcast, leg_signed_fmin, i32t);
        let i_same = k.m.cast(k.b, Cast::Bitcast, leg_same, i32t);
        k.m.call(k.b, k.writes, vec![i_sub, i_other]);
        k.m.call(k.b, k.writes, vec![i_same, i_signed_fmin]);
        k.m.terminate(k.b, Term::Ret);

        k.m.optimise(FOLD | DEAD);
        // `leg_sub`, `leg_other`, and `leg_signed_fmin` MUST keep their selects; only `leg_same` folds.
        assert_eq!(k.m.test_stats().selects, 3);
        let st = stores(&k.m, k.b);
        assert_eq!(st[1][0], zero_i, "asked == a (0.0) folds to +0.0");
    }

    #[test]
    fn finite_propagation_rsqrt_phi_and_soundness_guards() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let unary_ty = k.m.func_ty(f32t, vec![i32t, f32t]);
        k.m.ptr(unary_ty);
        let unary = k.m.function("dx.op.unary.f32", unary_ty, Some(Attr::ReadNone), false);
        let bin_ty = k.m.func_ty(f32t, vec![i32t, f32t, f32t]);
        k.m.ptr(bin_ty);
        let bin = k.m.function("dx.op.binary.f32", bin_ty, Some(Attr::ReadNone), false);
        let tert_ty = k.m.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
        k.m.ptr(tert_ty);
        let tert = k.m.function("dx.op.tertiary.f32", tert_ty, Some(Attr::ReadNone), false);
        let (zero, one, two) = (k.m.i32(0), k.m.i32(1), k.m.i32(2));
        let raw_i = k.m.call(k.b, k.reads, vec![zero, one]);
        let cond = k.m.cmp(k.b, pred::NE, raw_i, zero);
        let unk_f = k.m.cast(k.b, Cast::Bitcast, raw_i, f32t);
        let eps = k.m.f32(1e-6f32.to_bits());
        let one_f = k.m.f32(1.0f32.to_bits());
        let sub_f = k.m.f32(1u32); // subnormal (may flush to 0 under FTZ)
        let (k7, k23, k25, k35, k46) = (
            k.m.i32(7),
            k.m.i32(23),
            k.m.i32(25),
            k.m.i32(35),
            k.m.i32(46),
        );
        let sat = k.m.call(k.b, unary, vec![k7, unk_f]);

        // Positive 1: `Rsqrt(FMax(unk_f, 1e-6))` is finite (`+Inf -> 0.0`), but NOT
        // `finite_normal_nonzero` because `unk_f` might be `+Inf`.
        let clamped_pos = k.m.call(k.b, bin, vec![k35, unk_f, eps]);
        let rsq_unbounded = k.m.call(k.b, unary, vec![k25, clamped_pos]);
        assert!(k.m.bounded(rsq_unbounded, 12).is_some());
        assert!(!k.m.finite_normal_nonzero(rsq_unbounded, 12));
        // `Log2(FMax(unk_f, 1e-6))` is NOT bounded because `+Inf -> +Inf`.
        let log_unbounded = k.m.call(k.b, unary, vec![k23, clamped_pos]);
        assert!(k.m.bounded(log_unbounded, 12).is_none());

        // Positive 2: `Rsqrt(FMad(sat, sat, 1e-6))` is BOTH finite AND `finite_normal_nonzero`.
        let dot_eps = k.m.call(k.b, tert, vec![k46, sat, sat, eps]);
        let rsq_bounded = k.m.call(k.b, unary, vec![k25, dot_eps]);
        assert!(k.m.bounded(rsq_bounded, 12).is_some());
        assert!(k.m.finite_normal_nonzero(rsq_bounded, 12));

        // Positive 3: `Select` of two normal i32-bit floats (`+1.0 / -1.0`) is `finite_normal_nonzero`.
        let pos1_i = k.m.i32(1.0f32.to_bits());
        let neg1_i = k.m.i32((-1.0f32).to_bits());
        let sel_bits = k.m.select(k.b, cond, pos1_i, neg1_i);
        let sel_f = k.m.cast(k.b, Cast::Bitcast, sel_bits, f32t);
        assert!(k.m.finite_normal_nonzero(sel_f, 12));

        // Negative 1: subnormal constant is finite, NEVER `finite_normal_nonzero`.
        assert!(k.m.bounded(sub_f, 12).is_some());
        assert!(!k.m.finite_normal_nonzero(sub_f, 12));

        // Positive 4 & Negative 2: Non-expanding loop phi (`select(c, sat, phi)`) IS bounded,
        // whereas expanding arithmetic loop phi (`phi + 1.0`) MUST return `None`.
        let lp = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::Br(lp));
        let p_copy = k.m.phi(lp, f32t);
        let p_grow = k.m.phi(lp, f32t);
        let next_copy = k.m.select(lp, cond, sat, p_copy);
        let next_grow = k.m.bin(lp, Bin::Add, p_grow, one_f);
        k.m.set_phi(p_copy, vec![(one_f, k.b), (next_copy, lp)]);
        k.m.set_phi(p_grow, vec![(one_f, k.b), (next_grow, lp)]);
        k.m.terminate(lp, Term::CondBr(cond, lp, exit));
        k.m.terminate(exit, Term::Ret);
        assert!(k.m.bounded(p_copy, 12).is_some());
        assert!(k.m.bounded(p_grow, 12).is_none());
        let _ = two;
    }

    #[test]
    fn water_licm_moves_only_invariant_uniform_handles() {
        let mut k = kit();
        let pre = k.b;
        let h = k.m.new_block();
        let exit = k.m.new_block();
        let i32t = k.m.int(32);
        let ty = k.m.func_ty(i32t, vec![i32t; 4]);
        let f = k.m.function("dx.op.createHandleFromHeap", ty, Some(Attr::ReadNone), false);
        let zero = k.m.i32(0);
        let one = k.m.i32(1);
        let idx = k.m.bin(h, Bin::Add, one, one);
        k.m.call(h, f, vec![one, idx, zero, zero]);
        let varying = k.m.phi(h, i32t);
        k.m.call(h, f, vec![one, varying, zero, zero]);
        k.m.call(h, f, vec![one, idx, zero, one]);
        k.m.terminate(pre, Term::Br(h));
        k.m.terminate(h, Term::CondBr(one, h, exit));
        k.m.terminate(exit, Term::Ret);
        assert_eq!(k.m.hoist_water_handles(), 2);
        assert_eq!(k.m.blocks[h].body.len(), 2);
        assert_eq!(k.m.hoist_water_handles(), 0);
    }

    #[test]
    fn coalesce_raw_loads_x4_aligned_and_soundness_rejects() {
        let mut k = kit();
        let (i8t, i32t, f32t, i1t) = (k.m.int(8), k.m.int(32), k.m.float(), k.m.int(1));
        let i8p = k.m.ptr(i8t);
        let handle_ty = k.m.named_struct("dx.types.Handle", vec![i8p]);
        let props_ty = k.m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ret_ty = k.m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let ch_ty = k.m.func_ty(handle_ty, vec![i32t, i32t, i1t, i1t]);
        k.m.ptr(ch_ty);
        let ch_fn = k.m.function("dx.op.createHandleFromHeap", ch_ty, Some(Attr::ReadNone), false);
        let ann_ty = k.m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        k.m.ptr(ann_ty);
        let ann_fn = k.m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let raw_ty = k.m.func_ty(ret_ty, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        k.m.ptr(raw_ty);
        let raw_fn = k.m.function("dx.op.rawBufferLoad.f32", raw_ty, Some(Attr::ReadOnly), false);

        let (k0, k1, k4, k139, k216, k218) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(4),
            k.m.i32(139),
            k.m.i32(216),
            k.m.i32(218),
        );
        let (f_bool, m1, undef_i32) = (k.m.bool(false), k.m.i8(1), k.m.undef(i32t));
        let raw_h = k.m.call(k.b, ch_fn, vec![k218, k0, f_bool, f_bool]);
        let k_srv = k.m.i32(11);
        let k_uav = k.m.i32(11 | 0x1000);
        let srv_props = k.m.aggregate(props_ty, &[k_srv, k0]);
        let uav_props = k.m.aggregate(props_ty, &[k_uav, k0]);
        let h_srv = k.m.call(k.b, ann_fn, vec![k216, raw_h, srv_props]);
        let h_uav = k.m.call(k.b, ann_fn, vec![k216, raw_h, uav_props]);

        let idx = k.m.call(k.b, k.reads, vec![k0, k1]);
        // Case 1 (MUST coalesce): 16B-aligned dynamic base `(idx << 4) + 16..28` on uniform SRV.
        let base16 = k.m.bin(k.b, Bin::Shl, idx, k4);
        let mut sum = k.m.f32(0);
        for off in [16u32, 20, 24, 28] {
            let off_v = k.m.i32(off);
            let a = k.m.bin(k.b, Bin::Add, base16, off_v);
            let ld = k.m.call(k.b, raw_fn, vec![k139, h_srv, a, undef_i32, m1, k4]);
            let v = k.m.extract(k.b, ld, 0);
            sum = k.m.bin(k.b, Bin::Add, sum, v);
        }
        // Case 2 (MUST NOT coalesce): 8B-aligned stride `idx * 136 + 0..12` (`136 % 16 == 8`).
        let k136 = k.m.i32(136);
        let base8 = k.m.bin(k.b, Bin::Mul, idx, k136);
        for off in [0u32, 4, 8, 12] {
            let off_v = k.m.i32(off);
            let a = k.m.bin(k.b, Bin::Add, base8, off_v);
            let ld = k.m.call(k.b, raw_fn, vec![k139, h_srv, a, undef_i32, m1, k4]);
            let v = k.m.extract(k.b, ld, 0);
            sum = k.m.bin(k.b, Bin::Add, sum, v);
        }
        // Case 3 (MUST NOT coalesce): UAV handle (`kind & 0x1000 != 0`) even at aligned offsets.
        for off in [32u32, 36, 40, 44] {
            let off_v = k.m.i32(off);
            let ld = k.m.call(k.b, raw_fn, vec![k139, h_uav, off_v, undef_i32, m1, k4]);
            let v = k.m.extract(k.b, ld, 0);
            sum = k.m.bin(k.b, Bin::Add, sum, v);
        }
        let out_i = k.m.cast(k.b, Cast::Bitcast, sum, i32t);
        k.m.call(k.b, k.writes, vec![out_i, out_i]);
        k.m.terminate(k.b, Term::Ret);

        // Non-compute stage must leave all raw loads scalar under `optimise_for_stage`.
        k.m.optimise_for_stage(LOADS, crate::native::HwStage::Ps);
        let ps_scalar = k.m.blocks[k.b]
            .body
            .iter()
            .filter(|&&id| match &k.m.insts[id as usize].op {
                Op::Call(f, args) if k.m.funcs[*f as usize].name == "dx.op.rawBufferLoad.f32" => {
                    k.m.int_k(args[4]).map(|x| x.1) == Some(1)
                }
                _ => false,
            })
            .count();
        assert_eq!(ps_scalar, 12, "PS must never run coalesce_raw_loads_x4");
        assert!(k.m.coalesce_raw_loads_x4());
        let (mut wide, mut scalar) = (0usize, 0usize);
        for &id in &k.m.blocks[k.b].body {
            if let Op::Call(f, args) = &k.m.insts[id as usize].op
                && k.m.funcs[*f as usize].name == "dx.op.rawBufferLoad.f32"
            {
                match k.m.int_k(args[4]).map(|x| x.1) {
                    Some(15) => {
                        assert_eq!(k.m.int_k(args[5]).map(|x| x.1), Some(16));
                        wide += 1;
                    }
                    Some(1) => scalar += 1,
                    other => panic!("unexpected mask {other:?}"),
                }
            }
        }
        assert_eq!(wide, 1, "aligned uniform SRV x4 coalesces to 1 wide load");
        assert_eq!(scalar, 8, "mul-136 unaligned x4 and UAV x4 stay scalar");
    }

    #[test]
    fn phase1_licm_single_writer_and_guard_simp() {
        // 1. Right-nested `and` chain + unconditional fallthrough blocks collapse cleanly.
        let mut k = kit();
        let (k0, k1, k2, k3) = (k.m.i32(0), k.m.i32(1), k.m.i32(2), k.m.i32(3));
        let x = k.m.call(k.b, k.reads, vec![k0, k1]);
        let c0 = k.m.cmp(k.b, pred::NE, x, k0);
        let c1 = k.m.cmp(k.b, pred::NE, x, k1);
        let c2 = k.m.cmp(k.b, pred::NE, x, k2);
        let c3 = k.m.cmp(k.b, pred::NE, x, k3);
        let ab = k.m.bin(k.b, Bin::And, c0, c1);
        let b1 = k.m.new_block();
        k.m.terminate(k.b, Term::Br(b1));
        let bc = k.m.bin(b1, Bin::And, c1, c2);
        let abc = k.m.bin(b1, Bin::And, c0, bc);
        let b2 = k.m.new_block();
        k.m.terminate(b1, Term::Br(b2));
        let cd = k.m.bin(b2, Bin::And, c2, c3);
        let bcd = k.m.bin(b2, Bin::And, c1, cd);
        let abcd = k.m.bin(b2, Bin::And, c0, bcd);
        let s1 = k.m.select(b2, ab, k1, k0);
        let s2 = k.m.select(b2, abc, k2, s1);
        let s3 = k.m.select(b2, abcd, k3, s2);
        k.m.call(b2, k.writes, vec![s3, s3]);
        k.m.terminate(b2, Term::Ret);
        let prev = crate::emit::TEST_PHASE1_FLAGS.replace(Some(crate::emit::P1_GUARD_SIMP));
        k.m.optimise_for_stage(MODULE, crate::native::HwStage::Cs);
        crate::emit::TEST_PHASE1_FLAGS.set(prev);
        let and_cnt = k.m.blocks[k.b]
            .body
            .iter()
            .filter(|&&id| matches!(k.m.insts[id as usize].op, Op::Bin(Bin::And, ..)))
            .count();
        assert_eq!(and_cnt, 3, "O(N^2) right-nested and-chain must collapse to N-1 linear ands");
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::Ret)), "fallthrough blocks must merge");

        // 2. Non-header handle LICM + single-writer election on a CondBr textureStore loop.
        let mut m = Module::default();
        let i1t = m.int(1);
        let i32t = m.int(32);
        let f32t = m.float();
        let voidt = m.void();
        let i8t = m.int(8);
        let i8p = m.ptr(i8t);
        let main_ty = m.func_ty(voidt, vec![]);
        let _ = m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let rd_ft = m.func_ty(i32t, vec![i32t, i32t]);
        let _ = m.ptr(rd_ft);
        let rd_fn = m.function("dx.op.bufferLoad.i32", rd_ft, Some(Attr::ReadOnly), false);
        let h_ty = m.named_struct("dx.types.Handle", vec![i8p]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ch_ft = m.func_ty(h_ty, vec![i32t, i32t, i1t, i1t]);
        let _ = m.ptr(ch_ft);
        let ch_fn = m.function("dx.op.createHandleFromHeap", ch_ft, Some(Attr::ReadNone), false);
        let ann_ft = m.func_ty(h_ty, vec![i32t, h_ty, props_ty]);
        let _ = m.ptr(ann_ft);
        let ann_fn = m.function("dx.op.annotateHandle", ann_ft, Some(Attr::ReadNone), false);
        let umin_ft = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let _ = m.ptr(umin_ft);
        let umin_fn = m.function("dx.op.binary.i32", umin_ft, Some(Attr::ReadNone), false);
        let ts_ft = m.func_ty(
            voidt,
            vec![i32t, h_ty, i32t, i32t, i32t, f32t, f32t, f32t, f32t, i8t],
        );
        let _ = m.ptr(ts_ft);
        let ts_fn = m.function("dx.op.textureStore.f32", ts_ft, Some(Attr::NoUnwind), false);

        let pre = m.new_block();
        let hdr = m.new_block();
        let body = m.new_block();
        let exit = m.new_block();
        let (k0, k1, k2, k3, k4, k5) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3), m.i32(4), m.i32(5));
        let (k8, k40, k67, k216, k218, k99) =
            (m.i32(8), m.i32(40), m.i32(67), m.i32(216), m.i32(218), m.i32(99));
        let k4100 = m.i32(4100);
        let f_false = m.bool(false);
        let props = m.aggregate(props_ty, &[k4100, k0]);
        let fone = m.f32(1.0f32.to_bits());
        let mask15 = m.i8(15);
        let raw_idx = m.call(pre, rd_fn, vec![k0, k1]);
        let cx = m.call(pre, rd_fn, vec![k2, k3]);
        let cy = m.call(pre, rd_fn, vec![k4, k5]);
        m.terminate(pre, Term::Br(hdr));

        let z = m.phi(hdr, i32t);
        m.terminate(hdr, Term::Br(body));
        let clamped = m.call(body, umin_fn, vec![k40, raw_idx, k99]);
        let h_raw = m.call(body, ch_fn, vec![k218, clamped, f_false, f_false]);
        let h_ann = m.call(body, ann_fn, vec![k216, h_raw, props]);
        m.call(body, ts_fn, vec![k67, h_ann, cx, cy, z, fone, fone, fone, fone, mask15]);
        let z_next = m.bin(body, Bin::Add, z, k1);
        let done = m.cmp(body, pred::IUGE, z_next, k8);
        m.terminate(body, Term::CondBr(done, exit, hdr));
        m.set_phi(z, vec![(k0, pre), (z_next, body)]);
        m.terminate(exit, Term::Ret);

        let moved = m.hoist_cs_loop_invariants();
        assert!(moved >= 3, "non-header clamped handle must hoist to preheader (moved={moved})");
        let elected = m.elect_single_writer_stores();
        assert_eq!(elected, 1, "pure loop textureStore block must be single-writer elected");
        assert!(m.has_func("dx.op.waveActiveAllEqual.i32"));
        assert!(m.has_func("dx.op.waveIsFirstLane"));
        let V::Inst(z_id) = z else { unreachable!() };
        let Op::Phi(inc) = &m.insts[z_id as usize].op else { unreachable!() };
        assert_eq!(inc.len(), 2);
        assert!(inc.iter().any(|&(_, from)| from == pre));
        assert!(inc.iter().all(|&(_, from)| from != body));
    }
}
