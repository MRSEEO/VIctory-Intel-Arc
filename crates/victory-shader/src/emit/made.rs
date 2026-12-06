//! First-lane reads of values made of scalars (`VICTORY_MADE_SCALARS=1`, off by default).
//!
//! Adapted from `cnf` (`larp-shader::emit::made`): proves VGPR values computed purely
//! from wave-uniform scalars (across branches, loop phis, and `v_cndmask_b32` selects
//! on scalar-made compares) so every host wave computes them directly without
//! cross-half LDS exchange barriers in `v_readfirstlane_b32`.

use std::collections::{HashMap, HashSet};

use crate::gfx10::{Fields, Operand};
use crate::ir::{EXEC, Inst, Program, Reg, Value};
use crate::structure::{Atom, Bool, LaneExit, Meets, Structured};

#[derive(Debug, Default)]
pub(super) struct Made {
    pub needed: HashSet<Value>,
    pub compares: HashSet<(usize, usize)>,
    pub reads: HashSet<(usize, usize)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tag {
    Every,
    When(Bool),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Plain(Value),
    Compare(Value),
    Select(Value, Value),
}

fn kind(inst: &Inst) -> Option<Kind> {
    let Fields::Valu(v) = &inst.fields else {
        return None;
    };
    let name = inst.name();
    if v.dpp.is_some() || v.sdwa.is_some() {
        return None;
    }
    if v.src
        .iter()
        .any(|o| matches!(*o, Operand::Scalar { code, .. } if code == EXEC || code == EXEC + 1) || *o == Operand::Const(252))
    {
        return None;
    }
    if name.starts_with("v_cmp_") {
        let Some(Operand::Scalar { code, .. }) = v.dst else {
            return None;
        };
        return inst.write(Reg::S(code)).map(Kind::Compare);
    }
    if name.starts_with("v_cmp")
        || name.starts_with("v_mbcnt")
        || name.contains("lane")
        || name.contains("_co_")
        || name.contains("_ci_")
        || !matches!(v.dst, Some(Operand::Vector { .. }))
    {
        return None;
    }
    let &[(Reg::V(_), w)] = inst.writes.as_slice() else {
        return None;
    };
    if partial(name) {
        return None;
    }
    if name == "v_cndmask_b32" {
        let Some(&Operand::Scalar { code, .. }) = v.src.get(2) else {
            return None;
        };
        return inst.read(Reg::S(code)).map(|m| Kind::Select(w, m));
    }
    Some(Kind::Plain(w))
}

pub(super) fn partial(name: &str) -> bool {
    if name.starts_with("v_pk_") || name.starts_with("v_cvt_pk") {
        return false;
    }
    if name.contains("mixlo") || name.contains("mixhi") {
        return true;
    }
    name.split('_')
        .find(|t| {
            t.len() > 1
                && t[1..].chars().all(|c| c.is_ascii_digit())
                && matches!(&t[..1], "f" | "i" | "u" | "b")
        })
        .is_some_and(|t| t.ends_with("16") || t.ends_with('8'))
}

pub(super) fn operands(p: &Program, inst: &Inst) -> Vec<Reg> {
    let mut regs = crate::ir::operand_reads(p, inst);
    let name = inst.name();
    let accumulates = name.contains("mac_") || (name.starts_with("v_dot") && name.contains("c_"));
    if accumulates
        && let Fields::Valu(v) = &inst.fields
        && let Some(Operand::Vector { reg, .. }) = v.dst
    {
        regs.push(Reg::V(reg));
    }
    regs
}

fn select_mask(inst: &Inst) -> Option<u8> {
    match &inst.fields {
        Fields::Valu(v) if inst.name() == "v_cndmask_b32" => match v.src.get(2) {
            Some(&Operand::Scalar { code, .. }) => Some(code),
            _ => None,
        },
        _ => None,
    }
}

const DEPTH: usize = 6;
const STEPS: usize = 256;

fn copied_from(
    p: &Program,
    st: &Structured,
    def: &HashMap<Value, (usize, Option<usize>)>,
    dominates: &dyn Fn(usize, usize) -> bool,
    x: Value,
) -> Option<(usize, Vec<(Bool, usize)>, bool)> {
    let join = |e: Bool| match st.bools.node(e) {
        Some((Atom::Phi(z), Bool::FALSE, Bool::TRUE)) if st.masks.get(&z) == Some(&e) => {
            match def.get(&z) {
                Some(&(block, None)) => Some((z, block)),
                _ => None,
            }
        }
        _ => None,
    };
    let (_, head) = join(*st.masks.get(&x)?)?;
    let (mut inside, mut work, mut outside) = (vec![x], vec![x], Vec::new());
    let mut handed_round = false;
    while let Some(y) = work.pop() {
        let (edges, &(block, _)) = (st.phi_masks.get(&y)?, def.get(&y)?);
        let preds = &p.blocks[block].preds;
        if edges.len() != preds.len() {
            return None;
        }
        for (&e, &q) in edges.iter().zip(preds) {
            match join(e) {
                Some((z, zb))
                    if st.phi_masks.contains_key(&z) && dominates(head, zb) && dominates(zb, q) =>
                {
                    handed_round = true;
                    if !inside.contains(&z) {
                        inside.push(z);
                        work.push(z);
                    }
                }
                _ => outside.push((e, q)),
            }
        }
    }
    (!outside.is_empty()).then_some((head, outside, handed_round))
}

#[allow(clippy::too_many_arguments)]
fn implied(
    p: &Program,
    st: &Structured,
    def: &HashMap<Value, (usize, Option<usize>)>,
    dominates: &dyn Fn(usize, usize) -> bool,
    (seen, steps): (&std::cell::RefCell<Meets>, &std::cell::Cell<usize>),
    (facts, at, through): (&[(Bool, bool)], usize, &[usize]),
    t: Bool,
    depth: usize,
) -> bool {
    if steps.get() == 0 {
        return false;
    }
    steps.set(steps.get() - 1);
    let mut all: Vec<(Bool, bool)> = facts.to_vec();
    all.push((t, false));
    if !st.bools.meet_seen(&all, &mut seen.borrow_mut()) {
        return true;
    }
    if depth == 0 {
        return false;
    }
    let stale = |e: Bool, blocks: &[usize]| {
        st.bools.support(e).iter().any(|a| {
            a.values()
                .any(|v| def.get(&v).is_some_and(|&(d, _)| blocks.iter().any(|&j| dominates(j, d))))
        })
    };
    if let Some((Atom::Phi(x), Bool::FALSE, Bool::TRUE)) = st.bools.node(t)
        && st.masks.get(&x) == Some(&t)
        && let Some((head, outside, _)) = copied_from(p, st, def, dominates, x)
        && dominates(head, at)
    {
        let mut through = through.to_vec();
        through.push(head);
        if outside.iter().all(|&(e, _)| {
            !stale(e, &through)
                && implied(p, st, def, dominates, (seen, steps), (facts, at, &through), e, depth - 1)
        }) {
            return true;
        }
    }
    let joins: Vec<Value> = facts
        .iter()
        .flat_map(|f| st.bools.support(f.0))
        .filter_map(|a| match a {
            Atom::Phi(x) => Some(x),
            _ => None,
        })
        .collect();
    joins.into_iter().any(|x| {
        let Some(&bit) = st.masks.get(&x) else {
            return false;
        };
        let Some((head, outside, handed_round)) = copied_from(p, st, def, dominates, x) else {
            return false;
        };
        if !dominates(head, at) {
            return false;
        }
        let mut through = through.to_vec();
        through.push(head);
        if outside.iter().any(|&(e, _)| stale(e, &through)) || (handed_round && stale(t, &through)) {
            return false;
        }
        let with = |more: &[(Bool, bool)], at: usize| {
            let mut f = facts.to_vec();
            f.extend_from_slice(more);
            implied(p, st, def, dominates, (seen, steps), (&f, at, &through), t, depth - 1)
        };
        with(&[(bit, false)], at) && outside.iter().all(|&(e, q)| with(&[(bit, true), (e, true)], q))
    })
}

pub(super) fn find(p: &Program, st: &Structured, all: &[bool]) -> Made {
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut index = vec![usize::MAX; p.blocks.len()];
    for (n, &b) in order.iter().enumerate() {
        index[b] = n;
    }
    let idom = crate::ir::idoms(&p.blocks, &order, &index);
    let dominates = |a: usize, mut b: usize| loop {
        if a == b {
            return true;
        }
        let d = idom.get(b).copied().unwrap_or(usize::MAX);
        if d == b || d == usize::MAX {
            return false;
        }
        b = d;
    };
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let mut def: HashMap<Value, (usize, Option<usize>)> = HashMap::new();
    let mut tags: HashMap<Value, Tag> = HashMap::new();
    let mut answers: HashMap<Value, Tag> = HashMap::new();
    for &b in &order {
        let block = &p.blocks[b];
        for phi in &block.phis {
            def.insert(phi.value, (b, None));
            if matches!(phi.reg, Reg::V(_)) {
                tags.insert(phi.value, Tag::Every);
            }
        }
        for (i, inst) in block.insts.iter().enumerate() {
            for &(_, w) in &inst.writes {
                def.insert(w, (b, Some(i)));
            }
            let tag = st.guards[b][i].map_or(Tag::Every, Tag::When);
            match kind(inst) {
                Some(Kind::Plain(w) | Kind::Select(w, _)) => {
                    tags.insert(w, tag);
                }
                Some(Kind::Compare(m)) => {
                    answers.insert(m, tag);
                }
                None => {}
            }
        }
    }
    let seen = std::cell::RefCell::new(Meets::default());
    let settled = |t: Bool, b: usize| {
        st.bools.support(t).iter().all(|a| {
            a.values()
                .all(|v| def.get(&v).is_none_or(|&(d, _)| d != b && dominates(d, b)))
        })
    };
    let asked: std::cell::RefCell<HashMap<(Vec<(Bool, bool)>, usize, Bool), bool>> =
        Default::default();
    let implies = |facts: &[(Bool, bool)], at: usize, t: Bool| {
        let key = (facts.to_vec(), at, t);
        if let Some(&known) = asked.borrow().get(&key) {
            return known;
        }
        let steps = std::cell::Cell::new(STEPS);
        let r = implied(p, st, &def, &dominates, (&seen, &steps), (facts, at, &[]), t, DEPTH);
        asked.borrow_mut().insert(key, r);
        r
    };
    let held = |facts: &[(Bool, bool)], at: usize, tag: Option<Tag>| match tag {
        None => false,
        Some(Tag::Every) => true,
        Some(Tag::When(t)) => implies(facts, at, t),
    };
    loop {
        let mut changed = false;
        for &b in &order {
            let block = &p.blocks[b];
            for phi in &block.phis {
                let Some(&old) = tags.get(&phi.value) else {
                    continue;
                };
                let args: Option<Vec<(Tag, usize)>> = phi
                    .args
                    .iter()
                    .enumerate()
                    .map(|(k, a)| Some((tags.get(a).copied()?, block.preds.get(k).copied()?)))
                    .collect();
                let tag = args.and_then(|args| {
                    let over = |c: &dyn Fn(usize) -> Option<Bool>| {
                        args.iter().enumerate().all(|(k, &(t, q))| {
                            let mut facts = vec![(st.reach[q], true)];
                            facts.extend(c(k).map(|c| (c, true)));
                            held(&facts, q, Some(t))
                        })
                    };
                    if over(&|_| None) {
                        return Some(Tag::Every);
                    }
                    if let Some(c) = args.iter().find_map(|&(t, _)| match t {
                        Tag::When(c) if settled(c, b) && over(&|_| Some(c)) => Some(c),
                        _ => None,
                    }) {
                        return Some(Tag::When(c));
                    }
                    let exec = block.phis.iter().find(|x| x.reg == Reg::S(EXEC))?.value;
                    let (&bit, edges) = (st.masks.get(&exec)?, st.phi_masks.get(&exec)?);
                    (st.bools.node(bit) == Some((Atom::Phi(exec), Bool::FALSE, Bool::TRUE))
                        && edges.len() == args.len()
                        && over(&|k| Some(edges[k])))
                    .then_some(Tag::When(bit))
                });
                if tag != Some(old) {
                    changed = true;
                    match tag {
                        Some(t) => tags.insert(phi.value, t),
                        None => tags.remove(&phi.value),
                    };
                }
            }
            for (i, inst) in block.insts.iter().enumerate() {
                let Some(k) = kind(inst) else { continue };
                let there = match k {
                    Kind::Plain(w) | Kind::Select(w, _) => tags.contains_key(&w),
                    Kind::Compare(m) => answers.contains_key(&m),
                };
                if !there {
                    continue;
                }
                let mut facts = vec![(st.reach[b], true)];
                facts.extend(st.guards[b][i].map(|g| (g, true)));
                let mask = select_mask(inst);
                let mut ok = operands(p, inst).into_iter().all(|reg| match reg {
                    Reg::S(c) if c == EXEC || c == EXEC + 1 => true,
                    Reg::S(c) if mask.is_some_and(|m| c == m || c == m + 1) => true,
                    Reg::S(_) => inst.read(reg).is_none_or(|x| !is_mask(x)),
                    Reg::V(_) => held(&facts, b, inst.read(reg).and_then(|x| tags.get(&x).copied())),
                    _ => false,
                });
                if let Kind::Select(_, m) = k {
                    ok = ok && held(&facts, b, answers.get(&m).copied());
                }
                if !ok {
                    match k {
                        Kind::Plain(w) | Kind::Select(w, _) => tags.remove(&w),
                        Kind::Compare(m) => answers.remove(&m),
                    };
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    let mut made = Made::default();
    let Some(regions) = super::lower::lane_regions(st) else {
        return made;
    };
    for &b in &order {
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            if inst.name() != "v_readfirstlane_b32" {
                continue;
            }
            let Fields::Valu(v) = &inst.fields else { continue };
            let Some(&Operand::Vector { reg, .. }) = v.src.first() else {
                continue;
            };
            let Some(w) = inst.read(Reg::V(reg)) else { continue };
            let guard = st.guards[b][i];
            let mut facts = vec![(st.reach[b], true)];
            facts.extend(guard.map(|g| (g, true)));
            if !held(&facts, b, tags.get(&w).copied()) {
                continue;
            }
            if let Some(g) = guard {
                let some_lane = all.get(b).copied().unwrap_or(false)
                    && st.wide.iter().any(|&q| {
                        let LaneExit::Branch {
                            when,
                            taken,
                            not_taken,
                        } = st.exits[q]
                        else {
                            return false;
                        };
                        let Some(any) = st.wave_any.get(q).copied().flatten() else {
                            return false;
                        };
                        let s = if any { taken } else { not_taken };
                        taken != not_taken
                            && p.blocks[s].preds.as_slice() == [q]
                            && dominates(s, b)
                            && implies(&[(when, any), (st.reach[b], true)], b, g)
                    });
                if !some_lane {
                    continue;
                }
            }
            if let Ok((needed, compares)) = alike(p, &def, &regions, w, b) {
                made.reads.insert((b, i));
                made.needed.extend(needed);
                made.compares.extend(compares);
            }
        }
    }
    made
}

fn alike(
    p: &Program,
    def: &HashMap<Value, (usize, Option<usize>)>,
    regions: &[(usize, Vec<bool>)],
    w: Value,
    at: usize,
) -> Result<(HashSet<Value>, HashSet<(usize, usize)>), usize> {
    let apart = |d: usize, u: usize| regions.iter().any(|(_, r)| r[d] && !r[u]);
    let chosen = |b: usize| {
        regions
            .iter()
            .any(|(x, r)| !r[b] && p.blocks[b].preds.iter().any(|&q| q == *x || r[q]))
    };
    let vectors = |b: usize, i: usize| {
        let inst = &p.blocks[b].insts[i];
        operands(p, inst)
            .into_iter()
            .filter(|r| matches!(r, Reg::V(_)))
            .filter_map(|r| inst.read(r))
            .collect::<Vec<Value>>()
    };
    let (mut needed, mut compares) = (HashSet::new(), HashSet::new());
    let mut seen: HashSet<(Value, usize)> = HashSet::new();
    let mut work = vec![(w, at)];
    while let Some((v, u)) = work.pop() {
        if !seen.insert((v, u)) {
            continue;
        }
        needed.insert(v);
        let Some(&(b, i)) = def.get(&v) else { continue };
        if apart(b, u) {
            return Err(p.blocks[u].offset);
        }
        match i {
            None => {
                if chosen(b) {
                    return Err(p.blocks[b].offset);
                }
                if let Some(phi) = p.blocks[b].phis.iter().find(|phi| phi.value == v) {
                    work.extend(phi.args.iter().map(|&a| (a, b)));
                }
            }
            Some(i) => {
                work.extend(vectors(b, i).into_iter().map(|a| (a, b)));
                if let Some(Kind::Select(_, m)) = kind(&p.blocks[b].insts[i])
                    && let Some(&(cb, Some(ci))) = def.get(&m)
                {
                    if apart(cb, b) {
                        return Err(p.blocks[b].offset);
                    }
                    compares.insert((cb, ci));
                    work.extend(vectors(cb, ci).into_iter().map(|a| (a, cb)));
                }
            }
        }
    }
    Ok((needed, compares))
}
