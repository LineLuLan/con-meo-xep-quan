//! Adaptive shrinking cell for repeating strip layouts. Method inspiration:
//! Torquato & Jiao, Nature 460 (2009), and Atkinson, Jiao & Torquato,
//! Phys. Rev. E 86, 031302 (2012). Only the x period is variable.
//!
//! Research command only. Validate every winner before export. The next
//! check is the saved-block comparison against wall compression. Geometric
//! validity is checked locally, improvement on unseen jobs is uncertain.
use crate::{
    Instance, Placement, Solution,
    io::emit,
    pitch,
    solve::{baseline_squeeze, extent},
    squeeze::{Body, Feature, Pose, Snapshot, SqueezeOptions, save, sweep},
    types::Rot,
    validate::{Mode, validate},
};
use rand::{RngExt, SeedableRng, rngs::Xoshiro256PlusPlus as Generator};
use std::{
    collections::BTreeMap,
    f64::consts::{PI, TAU},
    thread,
    time::{Duration, Instant},
};

const MARGIN: f64 = 2e-3;

#[derive(Debug, Clone, Copy)]
pub struct Options {
    pub secs: f64,
    pub seed: u64,
    pub workers: usize,
    /// Attempt budget for deterministic single-worker replay, subject to the deadline.
    pub move_limit: Option<usize>,
}

#[derive(Debug)]
pub struct Outcome {
    pub solution: Solution,
    pub sets: usize,
    /// Width of the original one-copy bounding box.
    pub box_len: f64,
    pub start_period: f64,
    pub jam_period: f64,
    pub final_period: f64,
    pub tries: usize,
    pub accepted: usize,
    pub misses: usize,
}

#[derive(Clone)]
pub(crate) struct State {
    pub(crate) solution: Solution,
    pub(crate) period: f64,
}

// Solve the two interval inequalities for m instead of assuming adjacent
// copies suffice. A self pair at -m is the same constraint as the one at
// +m with the vertex and edge roles exchanged.
fn images(
    a: &Snapshot,
    b: &Snapshot,
    period: f64,
    limit: f64,
    mut visit: impl FnMut(&Snapshot, &Snapshot, f64) -> bool,
) -> bool {
    let (p, q) = (a.bounds, b.bounds);
    if p.lo[1] > q.hi[1] + limit || q.lo[1] > p.hi[1] + limit {
        return true;
    }
    let first = if a.index == b.index {
        1
    } else {
        ((p.lo[0] - q.hi[0] - limit) / period).ceil() as i64
    };
    let last = ((p.hi[0] - q.lo[0] + limit) / period).floor() as i64;
    for m in first..=last {
        let dx = m as f64 * period;
        let mut shifted = q;
        shifted.lo[0] += dx;
        shifted.hi[0] += dx;
        if p.distance2(shifted) > limit * limit {
            continue;
        }
        let image;
        let other = if m == 0 {
            b
        } else {
            image = b.shifted(dx);
            &image
        };
        if !visit(a, other, dx) {
            return false;
        }
    }
    true
}

fn clear(a: &Snapshot, b: &Snapshot, period: f64, gap: f64) -> bool {
    images(a, b, period, gap, |p, q, _| p.distance(q) >= gap)
}

fn views(bodies: &[Body]) -> Vec<Snapshot> {
    bodies
        .iter()
        .enumerate()
        .map(|(i, b)| Snapshot::new(i, b))
        .collect()
}

fn pairs(
    shapes: &[Snapshot],
    period: f64,
    limit: f64,
    mut visit: impl FnMut(&Snapshot, &Snapshot, f64) -> bool,
) -> bool {
    shapes.iter().enumerate().all(|(i, a)| {
        shapes[i..]
            .iter()
            .all(|b| images(a, b, period, limit, &mut visit))
    })
}

struct Periodic<'a> {
    opts: SqueezeOptions,
    width: f64,
    gap: f64,
    stop: &'a dyn Fn() -> bool,
    built: Vec<Pose>,
    features: Vec<Feature>,
}

impl<'a> Periodic<'a> {
    fn new(inst: &Instance, stop: &'a dyn Fn() -> bool) -> Self {
        let opts = SqueezeOptions {
            gap_margin: MARGIN,
            ..baseline_squeeze()
        };
        Self {
            gap: inst.gap + opts.gap_margin,
            opts,
            width: inst.w,
            stop,
            built: Vec::new(),
            features: Vec::new(),
        }
    }

    fn refresh(&mut self, bodies: &[Body], period: f64) {
        if self.built.len() == bodies.len()
            && bodies
                .iter()
                .zip(&self.built)
                .all(|(b, &pose)| b.motion(pose) <= self.opts.skin / 2.)
        {
            return;
        }
        self.built.clear();
        self.built.extend(bodies.iter().map(|b| b.pose));
        self.features.clear();
        let limit = self.gap + self.opts.skin;
        pairs(&views(bodies), period, limit, |a, b, dx| {
            a.collect(b, limit, dx, &mut self.features);
            b.collect(a, limit, -dx, &mut self.features);
            true
        });
    }

    fn relax(
        &mut self,
        bodies: &mut [Body],
        period: f64,
        old_period: f64,
        checkpoint: &[Pose],
    ) -> bool {
        // Feature offsets are valid only at this period.
        self.built.clear();
        let project = |this: &Self, bodies: &mut [Body], factor| {
            sweep::<true>(
                bodies,
                &this.features,
                this.gap,
                [period, this.width],
                this.opts.border,
                factor,
            )
        };
        for _ in 0..self.opts.max_sweeps {
            if (self.stop)() {
                return false;
            }
            self.refresh(bodies, period);
            let worst = project(self, bodies, self.opts.relax);
            if bodies
                .iter()
                .any(|b| !b.pose.theta.is_finite() || !b.pose.c.into_iter().all(f64::is_finite))
            {
                return false;
            }
            if worst > self.opts.tol {
                continue;
            }
            self.refresh(bodies, period);
            if project(self, bodies, 0.) > self.opts.tol {
                continue;
            }
            // Unsigned vertex-edge distances miss containment and crossings.
            // Only overlapping boxes need a proof. Charge the full motion of
            // image m to b, even when both references are to the same body.
            let bound = (self.gap - self.opts.tol) / 2.;
            let moved: Vec<_> = bodies
                .iter()
                .zip(checkpoint)
                .map(|(b, &old)| b.motion(old))
                .collect();
            return pairs(&views(bodies), period, 0., |a, b, dx| {
                let shift = (dx / period).round().abs() * (period - old_period).abs();
                (!moved.is_empty() && moved[a.index] < bound && moved[b.index] + shift < bound)
                    || a.distance(b) > 0.
            });
        }
        false
    }
}

fn bodies(inst: &Instance, sol: &Solution, spin: f64) -> Vec<Body> {
    let spin = if inst.has_limits() { 0. } else { spin };
    sol.placements
        .iter()
        .map(|p| Body::new(inst, p, spin))
        .collect()
}

// Only publish a converged checkpoint. A failed step restores every pose.
pub(crate) fn shrink(
    inst: &Instance,
    cell: &Solution,
    mut period: f64,
    stop: &dyn Fn() -> bool,
) -> Option<State> {
    let mut projector = Periodic::new(inst, stop);
    let mut bodies = bodies(inst, cell, projector.opts.rot_scale);
    if !pairs(&views(&bodies), period, 0., |a, b, _| a.distance(b) > 0.) {
        return None;
    }
    let mut step = projector.opts.step;
    let mut checkpoint = Vec::with_capacity(bodies.len());
    if !projector.relax(&mut bodies, period, period, &checkpoint) {
        return None;
    }
    let mut solution = cell.clone();
    save(&bodies, &mut checkpoint, &mut solution);
    let floor = inst.set_area() * cell.placements.len() as f64
        / inst.types().iter().map(|t| f64::from(t.qty)).sum::<f64>()
        / inst.w;
    while step >= projector.opts.min_step && !stop() {
        let next = period - step;
        if next > floor {
            for b in &mut bodies {
                b.pose.c[0] *= next / period;
            }
            if projector.relax(&mut bodies, next, period, &checkpoint) {
                save(&bodies, &mut checkpoint, &mut solution);
                period = next;
                continue;
            }
            for (b, &pose) in bodies.iter_mut().zip(&checkpoint) {
                b.pose = pose;
            }
        }
        step /= 2.;
    }
    Some(State { solution, period })
}

fn set_angle(b: &mut Body, theta: f64) {
    b.pose.theta = theta;
    b.pose.rot = theta.sin_cos();
}

fn angle(inst: &Instance, p: &Placement, rng: &mut Generator) -> f64 {
    let t = &inst.types()[p.type_idx];
    if t.radius.is_some() {
        return p.theta;
    }
    match &t.rot {
        Rot::Free if inst.has_limits() => p.theta,
        Rot::Free => rng.random::<f64>() * TAU,
        Rot::List(a) => (a[rng.random_range(0..a.len())] % 360.).to_radians(),
        Rot::Range { min, max } => ((min % 360.) + rng.random::<f64>() * (max - min)).to_radians(),
    }
}

#[derive(Clone, Copy)]
enum Move {
    Shake,
    Swap,
    Insert,
    Flip,
}

fn exchange_center(
    center: [f64; 2],
    src: &Snapshot,
    dst: &Snapshot,
    attempt: usize,
    rng: &mut Generator,
) -> [f64; 2] {
    // Left-aligned and centered exchanges first, then jitter near the destination.
    std::array::from_fn(|axis| {
        let side = src.bounds.size()[axis];
        let mut x = center[axis] + dst.bounds.lo[axis] - src.bounds.lo[axis];
        if attempt > 0 {
            x += (dst.bounds.size()[axis] - side) / 2.;
        }
        if attempt > 1 {
            x += rng.random_range(-0.2..=0.2) * side;
        }
        x
    })
}

fn disturb(
    inst: &Instance,
    state: &State,
    period: f64,
    kind: Move,
    rng: &mut Generator,
    stop: &dyn Fn() -> bool,
) -> Option<Solution> {
    let mut sol = state.solution.clone();
    let mut bodies = bodies(inst, &sol, 0.);
    for b in &mut bodies {
        b.pose.c[0] *= period / state.period;
    }
    if matches!(kind, Move::Shake) {
        let step = inst.gap * 0.15;
        for b in &mut bodies {
            for x in &mut b.pose.c {
                *x += rng.random_range(-step..=step);
            }
            if !inst.has_limits() && b.max_arm > 0. {
                let theta = b.pose.theta + rng.random_range(-step..=step) / b.max_arm;
                set_angle(b, theta);
            }
        }
        // As in wall squeezing, a shake may use part of the clearance.
        // shrink checks exact separation before relaxing it back to full gap.
        save(&bodies, &mut Vec::new(), &mut sol);
        return Some(sol);
    }
    let poses = &sol.placements;
    let i = rng.random_range(0..poses.len());
    let t = &inst.types()[poses[i].type_idx];
    let shapes = views(&bodies);
    let gap = inst.gap + 2e-5;
    let free = |s: &Snapshot, other: usize| {
        s.bounds.lo[1] >= 0.
            && s.bounds.hi[1] <= inst.w
            && clear(s, s, period, gap)
            && shapes
                .iter()
                .all(|q| q.index == s.index || q.index == other || clear(s, q, period, gap))
    };
    let centers: Vec<_> = bodies.iter().map(|b| b.pose.c).collect();
    let mut location = centers[i];
    let mut theta = poses[i].theta;
    if matches!(kind, Move::Flip) {
        theta = (theta + PI).rem_euclid(TAU);
        if t.radius.is_some() || !t.rot.allows(theta) {
            return None;
        }
    }
    let mut partners = Vec::new();
    if matches!(kind, Move::Swap) {
        let area = |p: &Placement| {
            let t = &inst.types()[p.type_idx];
            t.radius
                .map_or_else(|| crate::geom::area(&t.verts), |r| PI * r * r)
        };
        let a = area(&poses[i]);
        partners.extend(poses.iter().enumerate().filter_map(|(j, p)| {
            (p.type_idx != poses[i].type_idx && (0.4..=2.5).contains(&(a / area(p)))).then_some(j)
        }));
        if partners.is_empty() {
            return None;
        }
    }

    let samples = if matches!(kind, Move::Swap) { 100 } else { 200 };
    for k in 0..samples {
        if stop() {
            return None;
        }
        if matches!(kind, Move::Swap) {
            let j = partners[rng.random_range(0..partners.len())];
            for (src, dst) in [(i, j), (j, i)] {
                bodies[src].pose.c =
                    exchange_center(centers[src], &shapes[src], &shapes[dst], k, rng);
            }
            let a = Snapshot::new(i, &bodies[i]);
            let b = Snapshot::new(j, &bodies[j]);
            if free(&a, j) && free(&b, i) && clear(&a, &b, period, gap) {
                save(&bodies, &mut Vec::new(), &mut sol);
                return Some(sol);
            }
            // The next attempt overwrites i, but may choose a different partner.
            bodies[j].pose.c = centers[j];
            continue;
        }

        let b = &mut bodies[i];
        if matches!(kind, Move::Insert) {
            if k % 2 == 0 {
                location = [rng.random::<f64>() * period, rng.random::<f64>() * inst.w];
                theta = angle(inst, &poses[i], rng);
            } else {
                if t.radius.is_some() {
                    continue;
                }
                theta = (theta + PI).rem_euclid(TAU);
                if !t.rot.allows(theta) {
                    continue;
                }
            }
        } else if k > 0 {
            let radius = b.max_arm * 0.2;
            location = centers[i];
            for x in &mut location {
                *x += rng.random_range(-radius..=radius);
            }
        }
        set_angle(b, theta);
        b.pose.c = location;
        if free(&Snapshot::new(i, b), i) {
            save(&bodies, &mut Vec::new(), &mut sol);
            return Some(sol);
        }
    }
    None
}

struct Worker {
    rng: Generator,
    current: State,
    best: State,
    tries: usize,
    accepted: usize,
    misses: usize,
    limit: Option<usize>,
}

impl Worker {
    fn active(&self) -> bool {
        self.limit.is_none_or(|n| self.tries < n)
    }

    fn run(&mut self, inst: &Instance, start: Instant, end: Instant, until: Instant) {
        let stop = || Instant::now() >= until;
        while self.active() && !stop() {
            let progress = match self.limit {
                Some(n) => self.tries as f64 / n.saturating_sub(1).max(1) as f64,
                None => (start.elapsed().as_secs_f64() / (end - start).as_secs_f64()).min(1.),
            };
            self.tries += 1;
            let old = self.current.period;
            let opened = old * (1. + self.rng.random_range(0.003..=0.04));
            let kind =
                [Move::Shake, Move::Swap, Move::Insert, Move::Flip][self.rng.random_range(0..4)];
            let trial = disturb(inst, &self.current, opened, kind, &mut self.rng, &stop)
                .and_then(|s| shrink(inst, &s, opened, &stop));
            let Some(trial) = trial else {
                self.misses += 1;
                continue;
            };
            let temperature = old * (0.005 - 0.0048 * progress);
            if trial.period < old
                || self.rng.random::<f64>() < ((old - trial.period) / temperature).exp()
            {
                if trial.period < self.best.period {
                    self.best = trial.clone();
                }
                self.current = trial;
                self.accepted += 1;
            }
        }
    }
}

fn share_best(workers: &mut [Worker]) {
    let best = workers
        .iter()
        .min_by(|a, b| a.best.period.total_cmp(&b.best.period))
        .unwrap()
        .best
        .clone();
    workers.sort_by(|a, b| a.current.period.total_cmp(&b.current.period));
    let keep = workers.len().div_ceil(2);
    for (rank, w) in workers.iter_mut().enumerate() {
        w.best = best.clone();
        if rank >= keep {
            w.current = best.clone();
        }
    }
}

fn explore(inst: &Instance, jam: State, opts: &Options, end: Instant, out: &mut Outcome) {
    let start = Instant::now();
    let mut workers: Vec<_> = (0..opts.workers)
        .map(|i| Worker {
            rng: Generator::seed_from_u64(opts.seed.wrapping_add(i as u64)),
            current: jam.clone(),
            best: jam.clone(),
            tries: 0,
            accepted: 0,
            misses: 0,
            limit: opts
                .move_limit
                .map(|n| n / opts.workers + usize::from(i < n % opts.workers)),
        })
        .collect();
    while Instant::now() < end && workers.iter().any(Worker::active) {
        if workers.len() == 1 {
            workers[0].run(inst, start, end, end);
            break;
        }
        let until = (Instant::now() + Duration::from_secs(2)).min(end);
        thread::scope(|scope| {
            for worker in &mut workers {
                scope.spawn(move || worker.run(inst, start, end, until));
            }
        });
        share_best(&mut workers);
    }
    for w in workers {
        out.tries += w.tries;
        out.accepted += w.accepted;
        out.misses += w.misses;
        if w.best.period < out.final_period {
            out.final_period = w.best.period;
            out.solution = w.best.solution;
        }
    }
}

pub(crate) fn normalize(inst: &Instance, sol: &mut Solution) -> f64 {
    let (lo, hi) = extent(inst, sol);
    for p in &mut sol.placements {
        p.tx -= lo;
    }
    hi - lo
}

// Use distinct dense IDs even for sparse or very large input set IDs.
// Three copies exercise the actual JSON/fit/strict-checker path. Also
// check farther images, which the finite validation strip cannot see.
pub(crate) fn certify(
    inst: &Instance,
    sol: &Solution,
    period: f64,
    sets: usize,
) -> Result<(), String> {
    if !period.is_finite() || period <= 0. {
        return Err("invalid period".into());
    }
    let mut ids = BTreeMap::new();
    let mut copies = Solution {
        placements: Vec::with_capacity(3 * sol.placements.len()),
    };
    for i in 0..3 {
        for mut p in sol.placements.clone() {
            let next = ids.len() + 1;
            let id = *ids.entry(p.set_id).or_insert(next);
            p.set_id = u32::try_from(i * sets + id).map_err(|_| "too many sets")?;
            p.tx += i as f64 * period;
            copies.placements.push(p);
        }
    }
    let mut sheet = inst.clone();
    sheet.l = extent(inst, &copies).1.ceil() + 1.;
    let r = validate(&sheet, &emit(inst, &copies), Mode::Strict)?;
    if r.ne != 0 || r.n_valid != 3 * sets || ids.len() != sets {
        return Err(format!(
            "invalid three-copy layout: {} of {} sets, {:?}",
            r.n_valid,
            3 * sets,
            r.violations
        ));
    }
    let gap = inst.gap + 1e-5;
    if !pairs(&views(&bodies(inst, sol, 0.)), period, gap, |a, b, dx| {
        dx.abs() <= 2. * period || a.distance(b) >= gap
    }) {
        return Err("gap violation beyond second image".into());
    }
    Ok(())
}

pub fn search(inst: &Instance, cell: &Solution, opts: &Options) -> Result<Outcome, String> {
    search_from(inst, cell, opts, Instant::now())
}

/// Charge CLI parsing and file reads to the same wall-clock budget.
pub fn search_from(
    inst: &Instance,
    cell: &Solution,
    opts: &Options,
    start: Instant,
) -> Result<Outcome, String> {
    inst.require_rectangle()?;
    let budget = Duration::try_from_secs_f64(opts.secs).map_err(|e| format!("--secs: {e}"))?;
    let end = start.checked_add(budget).ok_or("--secs out of range")?;
    if opts.workers == 0 {
        return Err("--workers must be positive".into());
    }
    if cell.placements.is_empty()
        || cell.placements.iter().any(|p| {
            p.type_idx >= inst.types().len()
                || ![p.tx, p.ty, p.theta].into_iter().all(f64::is_finite)
        })
    {
        return Err("expected a nonempty block with valid poses".into());
    }
    let mut solution = cell.clone();
    let box_len = normalize(inst, &mut solution);
    if !box_len.is_finite() || box_len <= 0. {
        return Err("invalid block width".into());
    }
    let mut sheet = inst.clone();
    sheet.l = box_len.ceil() + 1.;
    let r = validate(&sheet, &emit(inst, &solution), Mode::Checker)?;
    if r.ne != 0 {
        return Err(format!("invalid input layout: {:?}", r.violations));
    }
    let sets = r.n_valid;
    let gap = inst.gap + MARGIN;
    let stop = || Instant::now() >= end;
    // The one-entry matrix is pitch(cell,cell) with deadline polling.
    let mut period = pitch::matrix(inst, std::slice::from_ref(&solution), gap, end)
        .map_or(box_len + gap, |p| p[0][0]);
    // A pitch certifies adjacency only. A more distant copy can collide.
    if period <= 0.
        || (2. * period < box_len + gap
            && !pairs(
                &views(&bodies(inst, &solution, 0.)),
                period,
                gap,
                |a, b, dx| dx.abs() < 2. * period || a.distance(b) >= gap,
            ))
    {
        period = box_len + gap;
    }
    let jam = shrink(inst, &solution, period, &stop).unwrap_or(State { solution, period });
    let mut out = Outcome {
        solution: jam.solution.clone(),
        sets,
        box_len,
        start_period: period,
        jam_period: jam.period,
        final_period: jam.period,
        tries: 0,
        accepted: 0,
        misses: 0,
    };
    if !stop() && opts.move_limit != Some(0) {
        explore(inst, jam, opts, end, &mut out);
    }
    normalize(inst, &mut out.solution);
    certify(inst, &out.solution, out.final_period, sets)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::parse_instance;

    fn circles() -> (Instance, Solution) {
        let inst =
            parse_instance(r#"{"L":100,"W":5,"pieces":[{"id":"c","quantity":1,"radius":2}]}"#)
                .unwrap();
        let sol = Solution {
            placements: vec![Placement {
                type_idx: 0,
                set_id: 17,
                theta: 0.,
                tx: 2.,
                ty: 2.5,
            }],
        };
        (inst, sol)
    }

    #[test]
    fn forbidden_period_is_an_error() {
        let (inst, sol) = circles();
        for p in [0., -5., f64::INFINITY, f64::NAN] {
            assert!(certify(&inst, &sol, p, 1).is_err());
        }
    }

    #[test]
    fn worst_half_restarts_from_historical_best() {
        let (_, solution) = circles();
        let state = |period| State {
            solution: solution.clone(),
            period,
        };
        let mut workers = [9., 7., 8., 6.].map(|period| Worker {
            current: state(period),
            best: state(if period == 9. { 5.1 } else { period }),
            rng: Generator::seed_from_u64(42),
            tries: 0,
            accepted: 0,
            misses: 0,
            limit: None,
        });
        share_best(&mut workers);
        assert!(workers.iter().all(|w| w.best.period == 5.1));
        assert_eq!(workers.map(|w| w.current.period), [6., 7., 5.1, 5.1]);
    }

    #[test]
    fn failed_swap_restores_previous_partner() {
        let inst = parse_instance(
            r#"{"L":48,"W":10,"pieces":[
            {"id":"a","quantity":1,"radius":3},
            {"id":"b","quantity":1,"radius":2},
            {"id":"c","quantity":1,"radius":3}]}"#,
        )
        .unwrap();
        // The small circle touches the upper wall. A larger circle cannot
        // take its place, but the two larger circles can exchange places.
        let placements = [(6., 4.), (20., 8.), (34., 4.)]
            .into_iter()
            .enumerate()
            .map(|(type_idx, (tx, ty))| Placement {
                type_idx,
                set_id: 1,
                tx,
                ty,
                theta: 0.,
            })
            .collect();
        let state = State {
            solution: Solution { placements },
            period: inst.l,
        };
        let mut rng = Generator::seed_from_u64(1);
        let sol = disturb(&inst, &state, inst.l, Move::Swap, &mut rng, &|| false).unwrap();
        let poses: Vec<_> = sol
            .placements
            .iter()
            .map(|p| (p.tx, p.ty, p.theta))
            .collect();
        assert_eq!(poses, [(34., 4., 0.), (20., 8., 0.), (6., 4., 0.)]);
    }

    #[test]
    fn disturbances_respect_fixed_and_free_angles() {
        let mut inst = parse_instance(
            r#"{"L":30,"W":20,"pieces":[
            {"id":"p","quantity":1,"vertices":[[0,0],[3,0],[3,2],[0,2]],"angles":[0]}]}"#,
        )
        .unwrap();
        let state = State {
            solution: Solution {
                placements: vec![Placement {
                    type_idx: 0,
                    set_id: 1,
                    tx: 5.,
                    ty: 5.,
                    theta: 0.,
                }],
            },
            period: 20.,
        };
        let attempt = |inst: &Instance, kind| {
            disturb(
                inst,
                &state,
                20.5,
                kind,
                &mut Generator::seed_from_u64(42),
                &|| false,
            )
            .map(|sol| sol.placements[0].theta)
        };
        assert_eq!(attempt(&inst, Move::Flip), None);
        assert_eq!(attempt(&inst, Move::Swap), None);
        assert_eq!(attempt(&inst, Move::Shake), Some(0.));
        assert_eq!(attempt(&inst, Move::Insert), Some(0.));
        inst.set_rotation(0, Rot::Free);
        assert_eq!(attempt(&inst, Move::Flip), Some(PI));
        assert_ne!(attempt(&inst, Move::Shake).unwrap(), 0.);
        assert_ne!(attempt(&inst, Move::Insert).unwrap(), 0.);
    }

    #[test]
    fn overlapping_final_state_is_an_error() {
        let (inst, sol) = circles();
        assert!(certify(&inst, &sol, 4.9, 1).unwrap_err().contains("Gap"));
        assert!(certify(&inst, &sol, 3., 1).unwrap_err().contains("Gap"));
        assert!(certify(&inst, &sol, 5.000001, 1).is_err());
        assert!(certify(&inst, &sol, 5.01, 1).is_ok());
    }

    #[test]
    fn missing_whole_set_is_an_error() {
        let (inst, sol) = circles();
        assert!(certify(&inst, &sol, 6., 2).is_err());
    }

    #[test]
    fn fourth_image_can_invalidate_three_clean_copies() {
        let (inst, mut sol) = circles();
        let mut p = sol.placements[0].clone();
        p.set_id = u32::MAX;
        p.tx += 40.;
        sol.placements.push(p);
        assert!(certify(&inst, &sol, 10., 2).unwrap_err().contains("beyond"));
    }

    #[test]
    fn period_change_alone_can_cause_containment() {
        let inst = parse_instance(
            r#"{"L":60,"W":12,"pieces":[
            {"id":"box","quantity":1,"vertices":[[0,0],[10,0],[10,10],[0,10]]},
            {"id":"dot","quantity":1,"radius":0.5}]}"#,
        )
        .unwrap();
        let sol = Solution {
            placements: vec![
                Placement {
                    type_idx: 0,
                    set_id: 1,
                    tx: 0.,
                    ty: 1.,
                    theta: 0.,
                },
                Placement {
                    type_idx: 1,
                    set_id: 1,
                    tx: 45.,
                    ty: 6.,
                    theta: 0.,
                },
            ],
        };
        let mut bodies = bodies(&inst, &sol, 0.);
        let mut projector = Periodic::new(&inst, &|| false);
        assert!(projector.relax(&mut bodies, 27., 27., &[]));
        let checkpoint: Vec<_> = bodies.iter().map(|b| b.pose).collect();
        // Neither centre moved. Image -2 of the dot jumped from -9 to
        // the middle of the box, clear of every vertex-edge constraint.
        assert!(!projector.relax(&mut bodies, 20., 27., &checkpoint));
    }

    #[test]
    fn second_image_and_distant_pair_are_checked() {
        let (inst, sol) = circles();
        let a = Snapshot::new(0, &Body::new(&inst, &sol.placements[0], 0.));
        let mut offsets = vec![];
        // Diameter 4, so even copy +2 overlaps at period 1.75.
        images(&a, &a, 1.75, 0., |a, b, dx| {
            if a.distance(b) == 0. {
                offsets.push(dx);
            }
            true
        });
        assert_eq!(offsets, vec![1.75, 3.5]);
        let mut other = sol.placements[0].clone();
        other.tx += 21.;
        let b = Snapshot::new(1, &Body::new(&inst, &other, 0.));
        // +/-1 clear. Only the -2 image violates the gap.
        assert!(!clear(&a, &b, 10., 1.));
    }

    #[test]
    fn shrink_stops_at_self_contact() {
        let (inst, sol) = circles();
        let jam = shrink(&inst, &sol, 9., &|| false).unwrap();
        assert!((5.00001..5.05).contains(&jam.period));
        // No left wall. Only export shifts the left edge back to zero.
        assert!(jam.solution.placements[0].tx < 2.);
        assert!(shrink(&inst, &sol, 1.75, &|| false).is_none());
    }
}
