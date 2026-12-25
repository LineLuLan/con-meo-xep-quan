//! Close both ends of a certified repeating cell. Keep the cut and all
//! sheet assembly in f64. Only the local end searches use Sparrow's f32.
//! The judge gates every export. Host trials still need to measure yield.
use crate::{
    Instance, Placement, Solution,
    cell::certify,
    engine::{StripJob, export_poses, import_job, local_bounds, search_config, shift},
    geom::area,
    io::emit,
    solve::{VARIANTS, extent},
    squeeze::squeeze,
    types::Rot,
    validate::{Mode, validate},
};
use jagua_rs::{geometry::DTransformation as Dt, io::import::ext_to_int_transformation};
use rand::{Rng, RngExt, SeedableRng, rngs::Xoshiro256PlusPlus as Generator};
use sparrow::{
    consts::{DEFAULT_COMPRESS_TIME_RATIO, DEFAULT_EXPLORE_TIME_RATIO},
    optimizer::ends,
};
use std::{
    f64::consts::{PI, TAU},
    thread,
    time::{Duration, Instant},
};

#[derive(Clone, Copy, clap::ValueEnum)]
pub enum Start {
    Lbf,
    Pattern,
    Mix,
}

#[derive(clap::Args)]
pub struct Options {
    #[arg(long)]
    pub period: f64,
    #[arg(long)]
    pub sets: u32,
    #[arg(long)]
    pub target: u32,
    #[arg(long)]
    pub secs: f64,
    #[arg(long, default_value_t = 1)]
    pub threads: usize,
    /// Mix alternates pattern and LBF within each cut and side.
    #[arg(long, value_enum, default_value = "mix")]
    pub start: Start,
    /// Shared cuts. Zero gives each lane a private cut and both ends.
    #[arg(long, default_value_t = 0)]
    pub cuts: usize,
    #[arg(long, default_value_t = StripJob::default().seed)]
    pub seed: u64,
    #[arg(long, default_value_t = 350.)]
    pub end_mm: f64,
    #[arg(long, default_value_t = 0.02)]
    pub squeeze_max: f64,
    #[arg(long, default_value_t = 30.)]
    pub squeeze_secs: f64,
}

#[derive(Default)]
pub struct Outcome {
    pub middle: u32,
    pub lengths: Option<[f64; 3]>,
    pub squeezed: Option<f64>,
    pub output: Option<String>,
}

fn middle_sets(n: u32, sets: u32, period: f64, end_mm: f64) -> Result<u32, String> {
    if n == 0 {
        return Err("--target must be positive".into());
    }
    if sets == 0 {
        return Err("--sets must be positive".into());
    }
    // At pattern density one set occupies P/N mm. Rounding each end
    // up to a half set is one ceiling in units of whole sets for both.
    let reserved = (2. * end_mm * f64::from(sets) / period).ceil() as u32;
    let copies = n.saturating_sub(reserved) / sets;
    if copies == 0 {
        return Err("--target too small for one middle period and both ends".into());
    }
    Ok(copies * sets)
}

fn split(inst: &Instance, rest: u32) -> [Vec<usize>; 2] {
    let mut left = Vec::new();
    let mut odds = Vec::new();
    for (i, t) in inst.types().iter().enumerate() {
        let count = rest as usize * t.qty as usize;
        left.push(count / 2);
        if count % 2 == 1 {
            odds.push((i, t.radius.map_or_else(|| area(&t.verts), |r| PI * r * r)));
        }
    }
    let mut sides = [left.clone(), left];
    odds.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut extra = [0.; 2];
    for (i, a) in odds {
        let side = usize::from(extra[0] > extra[1]);
        sides[side][i] += 1;
        extra[side] += a;
    }
    sides
}

fn reference(inst: &Instance, p: &Placement) -> f64 {
    let b = local_bounds(inst, p);
    p.tx + b.lo[0].midpoint(b.hi[0])
}

fn representatives(inst: &Instance, cell: &Solution, period: f64, cut: f64) -> Solution {
    let mut first = cell.clone();
    for p in &mut first.placements {
        let x = reference(inst, p);
        let offset = (x - cut).rem_euclid(period);
        p.tx = (p.tx - x) + offset;
    }
    first
}

fn repeat(first: &Solution, period: f64, copies: u32) -> Solution {
    let mut sheet = Solution::default();
    for k in 0..copies {
        sheet
            .placements
            .extend(first.placements.iter().cloned().map(|mut p| {
                p.tx += f64::from(k) * period;
                p
            }));
    }
    sheet
}

// Unlike rotating a tight bounding box, the axis must preserve the cut.
// [0,P) becomes (0,P], so an exact tie belongs only to the left edge.
fn turn(inst: &Instance, sol: &Solution, width: f64) -> Solution {
    let mut turned = sol.clone();
    for p in &mut turned.placements {
        p.tx = width - p.tx;
        p.ty = inst.w - p.ty;
        p.theta = (p.theta + PI).rem_euclid(TAU);
    }
    turned
}

fn turned_limits(inst: &Instance) -> Instance {
    let mut right = inst.clone();
    for (i, t) in inst.types().iter().enumerate() {
        let rot = match &t.rot {
            Rot::Free => continue,
            Rot::List(a) => Rot::List(a.iter().map(|x| x % 360. + 180.).collect()),
            Rot::Range { min, max } => Rot::Range {
                min: min % 360. + 180.,
                max: min % 360. + 180. + (max - min),
            },
        };
        right.set_rotation(i, rot);
    }
    right
}

fn pattern_images(
    inst: &Instance,
    first: &Solution,
    period: f64,
    demand: &[usize],
) -> Vec<Placement> {
    let mut types = vec![Vec::new(); demand.len()];
    for mut p in first.placements.iter().cloned() {
        p.tx -= period;
        // A turned representative can be exactly one period from the cut.
        if reference(inst, &p) >= 0. {
            p.tx -= period;
        }
        types[p.type_idx].push((reference(inst, &p), p));
    }
    let mut free = Vec::with_capacity(demand.iter().sum());
    for (images, &count) in types.iter_mut().zip(demand) {
        images.sort_by(|a, b| b.0.total_cmp(&a.0));
        for i in 0..count {
            let mut p = images[i % images.len()].1.clone();
            p.tx -= (i / images.len()) as f64 * period;
            free.push(p);
        }
    }
    free
}

struct End<'a> {
    inst: &'a Instance,
    demand: &'a [usize],
    period: f64,
    solve_deadline: Option<Instant>,
}

impl End<'_> {
    fn search(
        &self,
        first: &Solution,
        pattern: bool,
        seed: u64,
        start: Instant,
        end: Instant,
    ) -> Result<(f64, Solution), String> {
        if self
            .solve_deadline
            .is_some_and(|cutoff| Instant::now() >= cutoff)
        {
            return Err("weave deadline reached".into());
        }
        let inst = self.inst;
        let floor = (-extent(inst, first).0).max(0.);
        if self.demand.iter().all(|&n| n == 0) {
            return Ok((floor, Solution::default()));
        }
        let secs = end.saturating_duration_since(start).as_secs_f64();
        let job = StripJob {
            seed,
            workers: 1,
            explore_secs: secs * f64::from(DEFAULT_EXPLORE_TIME_RATIO),
            compress_secs: secs * f64::from(DEFAULT_COMPRESS_TIME_RATIO),
            ..Default::default()
        };
        let cfg = search_config(&job)?;
        let mut sp = import_job(inst, &job, &cfg)?;
        for ((_, qty), &n) in sp.items.iter_mut().zip(self.demand) {
            *qty = n;
        }
        let origin = shift(&job);
        let convert = |p: &Placement, x: f64| {
            let dt = Dt::new(p.theta as f32, (x as f32, (p.ty + origin) as f32));
            let item = sp.item(p.type_idx);
            (
                p.type_idx,
                ext_to_int_transformation(&dt, &item.shape_orig().pre_transform),
            )
        };
        let pattern = pattern.then(|| {
            // A jammed f64 cell can be closer than the f32 optimizer's
            // separation. For solve, start one clearance farther from
            // the cut so the outer wall doesn't trap the free end against
            // the frozen middle. Standalone starts retain their exact poses.
            let slack = if self.solve_deadline.is_some() {
                job.min_sep
            } else {
                0.
            };
            pattern_images(inst, first, self.period, self.demand)
                .iter()
                .map(|p| convert(p, p.tx - slack))
                .collect()
        });
        // Sample centres reach D past the cut, vertices at most 2D.
        // Include every image with reference through 3D, even for m=1.
        let horizon = 3. * f64::from(ends::diameter(&sp));
        let mut frozen = Vec::new();
        for p in &first.placements {
            let last = ((horizon - reference(inst, p)) / self.period).floor() as i64;
            for k in 0..=last {
                frozen.push(convert(p, p.tx + k as f64 * self.period));
            }
        }
        let result = ends::optimize(
            sp,
            ends::Images { frozen, pattern },
            ((floor + origin) as f32).next_up(),
            &cfg,
            Generator::seed_from_u64(seed),
            start,
            end,
        )
        .map_err(|e| format!("end search: {e}"))?;
        let (placements, _) = export_poses(inst, &result.solution, origin);
        let mut sol = Solution { placements };
        // Remove unused wall slack in the original geometry, preserving
        // free-to-frozen distances and the furthest frozen overhang.
        let x = f64::from(result.period) - origin;
        let trim = extent(inst, &sol).0.min(x - floor);
        for p in &mut sol.placements {
            p.tx -= trim;
        }
        Ok((x - trim, sol))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Side {
    Left,
    Right,
    Both,
}

#[derive(Clone, Copy)]
struct Job {
    group: usize,
    side: Side,
    pattern: bool,
}

fn assignment(lane: usize, cuts: usize, start: Start) -> Job {
    let (group, side, round) = if cuts == 0 {
        (lane, Side::Both, 0)
    } else {
        let side = if lane.is_multiple_of(2) {
            Side::Left
        } else {
            Side::Right
        };
        (lane / 2 % cuts, side, lane / 2 / cuts)
    };
    let pattern = match start {
        Start::Lbf => false,
        Start::Pattern => true,
        Start::Mix => round.is_multiple_of(2),
    };
    Job {
        group,
        side,
        pattern,
    }
}

struct Candidate {
    lane: usize,
    length: f64,
    solution: Solution,
}

type Group = [Vec<Candidate>; 2];

fn pairs(groups: &mut [Group], middle: f64) -> Vec<(usize, &Candidate, &Candidate)> {
    for side in groups.iter_mut().flatten() {
        side.sort_by(|a, b| a.length.total_cmp(&b.length).then(a.lane.cmp(&b.lane)));
    }
    let mut pairs: Vec<_> = groups
        .iter()
        .enumerate()
        .filter_map(|(i, [l, r])| Some((i, l.first()?, r.first()?)))
        .collect();
    let total = |l: &Candidate, r: &Candidate| l.length + middle + r.length;
    if let Some(&(i, l, r)) = pairs.iter().min_by(|(_, a, b), (_, c, d)| {
        total(a, b)
            .total_cmp(&total(c, d))
            .then(a.lane.cmp(&c.lane))
    }) {
        if let Some(second) = groups[i][0].get(1) {
            pairs.push((i, second, r));
        }
        if let Some(second) = groups[i][1].get(1) {
            pairs.push((i, l, second));
        }
    }
    pairs
}

pub(crate) struct Sheet {
    lane: usize,
    pub(crate) left: f64,
    pub(crate) right: f64,
    pub(crate) length: f64,
    pub(crate) solution: Solution,
}

fn rank(sheets: &mut [Sheet]) {
    sheets.sort_by(|a, b| a.length.total_cmp(&b.length).then(a.lane.cmp(&b.lane)));
}

struct Plan<'a> {
    ends: [End<'a>; 2],
    cell: &'a Solution,
    opts: &'a Options,
    middle: u32,
    start: Instant,
    budget: Duration,
}

impl Plan<'_> {
    fn lane(
        &self,
        lane: usize,
        job: Job,
        cut: f64,
        mut rng: Generator,
    ) -> Result<[Option<Candidate>; 2], String> {
        let inst = self.ends[0].inst;
        let period = self.opts.period;
        let first = representatives(inst, self.cell, period, cut);
        let stop = self.start + self.budget;
        let split = match job.side {
            Side::Left => stop,
            Side::Right => self.start,
            Side::Both => self.start + self.budget / 2,
        };
        let candidate = |(length, solution)| Candidate {
            lane,
            length,
            solution,
        };
        let mut results = [None, None];
        if job.side != Side::Right {
            results[0] = Some(candidate(self.ends[0].search(
                &first,
                job.pattern,
                rng.next_u64(),
                self.start,
                split,
            )?));
        }
        if job.side != Side::Left {
            let right = turn(inst, &first, period);
            results[1] = Some(candidate(self.ends[1].search(
                &right,
                job.pattern,
                rng.next_u64(),
                split,
                stop,
            )?));
        }
        Ok(results)
    }

    fn sheet(&self, cut: f64, head: &Candidate, tail: &Candidate) -> Sheet {
        let inst = self.ends[0].inst;
        let period = self.opts.period;
        let first = representatives(inst, self.cell, period, cut);
        let (left, right) = (head.length, tail.length);
        let mut sol = head.solution.clone();
        let copies = self.middle / self.opts.sets;
        let length = left + f64::from(copies) * period + right;
        let mut mid = repeat(&first, period, copies);
        for p in &mut mid.placements {
            p.tx += left;
        }
        sol.placements.append(&mut mid.placements);
        sol.placements
            .extend(turn(inst, &tail.solution, length).placements);
        let mut counts = vec![0usize; inst.types().len()];
        for p in &mut sol.placements {
            let count = &mut counts[p.type_idx];
            p.set_id = (*count % self.opts.target as usize) as u32 + 1;
            *count += 1;
        }
        Sheet {
            lane: head.lane,
            left,
            right,
            length,
            solution: sol,
        }
    }
}

fn checked(inst: &Instance, sol: &Solution, target: u32) -> Option<String> {
    let text = emit(inst, sol);
    let r = validate(inst, &text, Mode::Strict).ok()?;
    (r.ne == 0 && r.n_valid == target as usize).then_some(text)
}

fn squeeze_jobs(count: usize) -> Vec<(usize, usize)> {
    (0..VARIANTS.len())
        .flat_map(|v| (0..count).map(move |i| (i, v)))
        .collect()
}

fn finish(inst: &Instance, sheets: &[Sheet], opts: &Options, until: Instant, out: &mut Outcome) {
    for sheet in sheets {
        if sheet.length <= inst.l
            && let Some(text) = checked(inst, &sheet.solution, opts.target)
        {
            out.output = Some(text);
            return;
        }
    }
    let eligible: Vec<_> = sheets
        .iter()
        .filter(|s| s.length > inst.l && s.length <= inst.l * (1. + opts.squeeze_max))
        .collect();
    let jobs = squeeze_jobs(eligible.len());
    for batch in jobs.chunks(opts.threads) {
        if Instant::now() >= until {
            break;
        }
        let results = thread::scope(|scope| {
            let handles: Vec<_> = batch
                .iter()
                .map(|&(i, v)| {
                    let sol = &eligible[i].solution;
                    let options = VARIANTS[v].options();
                    scope.spawn(move || {
                        squeeze(inst, sol, inst.l, &options, &|| Instant::now() >= until)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Vec<_>>()
        });
        for result in results {
            out.squeezed = Some(out.squeezed.map_or(result.len, |x| x.min(result.len)));
            if result.reached
                && let Some(text) = checked(inst, &result.solution, opts.target)
            {
                out.squeezed = Some(result.len);
                out.output = Some(text);
                return;
            }
        }
    }
}

pub fn search_from(
    inst: &Instance,
    cell: &Solution,
    opts: &Options,
    start: Instant,
) -> Result<Outcome, String> {
    inst.require_rectangle()?;
    let budget = Duration::try_from_secs_f64(opts.secs).map_err(|e| format!("--secs: {e}"))?;
    let extra = Duration::try_from_secs_f64(opts.squeeze_secs)
        .map_err(|e| format!("--squeeze-secs: {e}"))?;
    if budget.is_zero() || opts.threads == 0 {
        return Err("--secs and --threads must be positive".into());
    }
    if opts.cuts > opts.threads / 2 {
        return Err("2 * --cuts must not exceed --threads".into());
    }
    let stop = start.checked_add(budget).ok_or("--secs out of range")?;
    stop.checked_add(extra)
        .ok_or("--squeeze-secs out of range")?;
    let (middle, sheets) = sheets_from(inst, cell, opts, start, stop, None)?;
    let mut out = Outcome {
        middle,
        lengths: sheets.first().map(|s| [s.length, s.left, s.right]),
        ..Default::default()
    };
    finish(
        inst,
        &sheets,
        opts,
        Instant::now().min(stop) + extra,
        &mut out,
    );
    Ok(out)
}

// Solve owns validation and squeeze scheduling. Return the ranked layouts
// before the standalone command spends its independent squeeze allowance.
pub(crate) fn sheets_from(
    inst: &Instance,
    cell: &Solution,
    opts: &Options,
    start: Instant,
    stop: Instant,
    deadline: Option<Instant>,
) -> Result<(u32, Vec<Sheet>), String> {
    let budget = stop.saturating_duration_since(start);
    let expired = || deadline.is_some_and(|end| Instant::now() >= end);
    for (name, x) in [("end-mm", opts.end_mm), ("squeeze-max", opts.squeeze_max)] {
        if !x.is_finite() || x < 0. {
            return Err(format!("--{name} must be finite and nonnegative"));
        }
    }
    let mut counts = vec![0usize; inst.types().len()];
    for p in &cell.placements {
        counts[p.type_idx] += 1;
    }
    if opts.sets == 0
        || inst
            .types()
            .iter()
            .zip(counts)
            .any(|(t, n)| n != t.qty as usize * opts.sets as usize)
    {
        return Err("pattern counts do not match --sets".into());
    }
    certify(inst, cell, opts.period, opts.sets as usize)
        .map_err(|e| format!("pattern period: {e}"))?;
    let middle = middle_sets(opts.target, opts.sets, opts.period, opts.end_mm)?;
    let demand = split(inst, opts.target - middle);
    let turned = turned_limits(inst);
    let plan = Plan {
        ends: [
            End {
                inst,
                demand: &demand[0],
                period: opts.period,
                solve_deadline: deadline,
            },
            End {
                inst: &turned,
                demand: &demand[1],
                period: opts.period,
                solve_deadline: deadline,
            },
        ],
        cell,
        opts,
        middle,
        start,
        budget,
    };
    let debug = deadline.is_none() && std::env::var("HPFN_DEBUG").as_deref() == Ok("1");
    let middle_length = f64::from(middle / opts.sets) * opts.period;
    let mut cuts = vec![0.];
    if opts.cuts > 0 {
        let mut rng = Generator::seed_from_u64(opts.seed);
        while cuts.len() < opts.cuts {
            let cut = rng.random_range(0.0..opts.period);
            if !cuts.contains(&cut) {
                cuts.push(cut);
            }
        }
    }
    let mut groups = thread::scope(|scope| {
        let plan = &plan;
        let mut seeds = Generator::seed_from_u64(opts.seed);
        let lanes: Vec<_> = (0..opts.threads)
            .take_while(|_| !expired())
            .map(|lane| {
                let mut rng = Generator::seed_from_u64(seeds.next_u64());
                let job = assignment(lane, opts.cuts, opts.start);
                if opts.cuts == 0 && lane != 0 {
                    cuts.push(rng.random_range(0.0..opts.period));
                }
                let cut = cuts[job.group];
                (
                    lane,
                    job,
                    cut,
                    scope.spawn(move || plan.lane(lane, job, cut, rng)),
                )
            })
            .collect();
        let mut groups: Vec<Group> = (0..cuts.len()).map(|_| Group::default()).collect();
        for (lane, job, cut, handle) in lanes {
            let Ok(result) = handle.join() else { continue };
            if debug {
                let side = match job.side {
                    Side::Both => "both",
                    Side::Left => "left",
                    Side::Right => "right",
                };
                let start = if job.pattern { "pattern" } else { "lbf" };
                let length = |i: usize| result.as_ref().ok()?[i].as_ref().map(|s| s.length);
                let (left, right) = (length(0), length(1));
                let total = left.zip(right).map(|(l, r)| l + middle_length + r);
                let [left, right, total] =
                    [left, right, total].map(|x| x.map_or_else(|| "-".into(), |x| x.to_string()));
                eprintln!(
                    "weave lane={lane} cut={cut} side={side} start={start} left={left} right={right} total={total}"
                );
            }
            if let Ok(results) = result {
                for (side, candidate) in groups[job.group].iter_mut().zip(results) {
                    side.extend(candidate);
                }
            }
        }
        groups
    });
    let mut sheets: Vec<_> = pairs(&mut groups, middle_length)
        .into_iter()
        .take_while(|_| !expired())
        .map(|(i, l, r)| plan.sheet(cuts[i], l, r))
        .collect();
    rank(&mut sheets);
    Ok((middle, sheets))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::parse_instance;

    #[test]
    fn pattern_images_are_nearest_and_clear() {
        use crate::squeeze::{Body, Snapshot};
        let inst = parse_instance(
            r#"{"L":1000,"W":50,"pieces":[
                {"id":"a","quantity":2,"radius":3},
                {"id":"b","quantity":1,"vertices":[[3,0],[13,0],[3,4]]}]}"#,
        )
        .unwrap();
        let cell = Solution {
            placements: [(0, 10., 10.), (0, 60., 10.), (1, 75., 25.)]
                .map(|(type_idx, tx, ty)| Placement {
                    type_idx,
                    tx,
                    ty,
                    theta: 0.,
                    set_id: 1,
                })
                .to_vec(),
        };
        let refs = |poses: &[Placement], i| {
            poses
                .iter()
                .filter(|p| p.type_idx == i)
                .map(|p| reference(&inst, p))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            refs(&pattern_images(&inst, &cell, 100., &[3, 0]), 0),
            [-40., -90., -140.]
        );
        let mut rng = Generator::seed_from_u64(41);
        for trial in 0..150 {
            let cut = if trial == 0 {
                10.
            } else {
                rng.random_range(0.0..100.)
            };
            let first = representatives(&inst, &cell, 100., cut);
            let demand = [rng.random_range(0..9), rng.random_range(0..6)];
            for base in [&first, &turn(&inst, &first, 100.)] {
                let free = pattern_images(&inst, base, 100., &demand);
                for (i, &n) in demand.iter().enumerate() {
                    let mut expected = Vec::new();
                    for x in refs(&base.placements, i) {
                        for k in 1..=n + 1 {
                            let r = x - k as f64 * 100.;
                            if r < 0. {
                                expected.push(r);
                            }
                        }
                    }
                    expected.sort_by(|a, b| b.total_cmp(a));
                    let got = refs(&free, i);
                    assert_eq!(got.len(), n);
                    for (x, y) in got.iter().zip(expected) {
                        assert!(*x < 0. && (x - y).abs() < 1e-10);
                    }
                }
                let frozen = repeat(base, 100., 3);
                let shapes: Vec<_> = free
                    .iter()
                    .chain(&frozen.placements)
                    .enumerate()
                    .map(|(i, p)| Snapshot::new(i, &Body::new(&inst, p, 1.)))
                    .collect();
                for (i, a) in shapes.iter().enumerate() {
                    assert!(shapes[..i].iter().all(|b| a.distance(b) >= inst.gap));
                }
            }
        }
    }

    #[test]
    fn pair_independent_ends_with_failures_and_ties() {
        let end = |lane, length| Candidate {
            lane,
            length,
            solution: Solution::default(),
        };
        for reverse in [false, true] {
            // Lane 2 failed. Pairing by round produces 11 or 10 instead of 3.
            let mut groups = vec![
                [
                    vec![end(0, 9.), end(4, 1.), end(8, 1.)],
                    vec![end(1, 2.), end(5, 9.)],
                ],
                [vec![], vec![end(3, 1.)]],
                [vec![end(6, 3.), end(10, 5.)], vec![end(7, 2.)]],
                [vec![end(12, 1.)], vec![]],
            ];
            if reverse {
                for side in groups.iter_mut().flatten() {
                    side.reverse();
                }
            }
            let got: Vec<_> = pairs(&mut groups, 100.)
                .into_iter()
                .map(|(i, l, r)| (i, l.lane, r.lane, l.length + r.length))
                .collect();
            assert_eq!(
                got,
                [(0, 4, 1, 3.), (2, 6, 7, 5.), (0, 8, 1, 3.), (0, 4, 5, 10.)]
            );
        }
    }

    #[test]
    fn mix_alternates_per_job() {
        for lane in 0..12 {
            let job = assignment(lane, 2, Start::Mix);
            assert_eq!(job.group, lane % 4 / 2);
            assert_eq!(
                job.side,
                if lane % 2 == 0 {
                    Side::Left
                } else {
                    Side::Right
                }
            );
            assert_eq!(job.pattern, lane / 4 != 1);
            let old = assignment(lane, 0, Start::Lbf);
            assert_eq!(
                (old.group, old.side, old.pattern),
                (lane, Side::Both, false)
            );
        }
    }

    #[test]
    fn squeeze_visits_ranked_sheets_before_repeat_variants() {
        let jobs = squeeze_jobs(3);
        assert_eq!(&jobs[..5], &[(0, 0), (1, 0), (2, 0), (0, 1), (1, 1)]);
        assert_eq!(jobs.len(), 3 * VARIANTS.len());
    }

    #[test]
    fn scattered_images_at_random_cuts_and_exact_ties() {
        let inst = parse_instance(
            r#"{"L":400,"W":50,"pieces":[
            {"id":"a","quantity":2,"radius":2},
            {"id":"b","quantity":1,"vertices":[[3,0],[13,0],[3,4]]}]}"#,
        )
        .unwrap();
        let cell = Solution {
            placements: [(-55., 0), (126., 0), (7., 1)]
                .map(|(tx, type_idx)| Placement {
                    type_idx,
                    set_id: 1,
                    theta: 0.,
                    tx,
                    ty: 10.,
                })
                .to_vec(),
        };
        // The triangle origin is 7, but its box centre is 15. At cut 15
        // it is the first left image and a full pitch inside the right edge.
        let mut rng = Generator::seed_from_u64(17);
        for cut in [15., 0.]
            .into_iter()
            .chain((0..500).map(|_| rng.random_range(0.0..20.)))
        {
            let first = representatives(&inst, &cell, 20., cut);
            let mid = repeat(&first, 20., 4);
            for (i, t) in inst.types().iter().enumerate() {
                assert_eq!(
                    mid.placements.iter().filter(|p| p.type_idx == i).count(),
                    4 * t.qty as usize
                );
            }
            for (i, p) in mid.placements.iter().enumerate() {
                let x = reference(&inst, p);
                assert!((0.0..80.).contains(&x));
                let turns = (p.tx + cut - cell.placements[i % 3].tx) / 20.;
                assert!((turns - turns.round()).abs() < 1e-12);
            }
            if cut == 15. {
                assert_eq!(reference(&inst, &first.placements[2]), 0.);
                let right = turn(&inst, &first, 20.);
                assert_eq!(reference(&inst, &right.placements[2]), 20.);
            }
        }
    }

    #[test]
    fn half_set_rounding_and_odd_pieces() {
        // P/N=200. Two ends of 201 need three sets together, so
        // n=10,N=2 leaves six middle and four free, not eight and two.
        assert_eq!(middle_sets(10, 2, 400., 201.).unwrap(), 6);
        assert_eq!(middle_sets(10, 2, 400., 200.).unwrap(), 8);
        let inst = parse_instance(
            r#"{"L":400,"W":50,"pieces":[
            {"id":"a","quantity":1,"radius":2},
            {"id":"b","quantity":1,"radius":4},
            {"id":"c","quantity":2,"radius":1}]}"#,
        )
        .unwrap();
        let [l, r] = split(&inst, 3);
        assert_eq!(l, [1, 2, 3]);
        assert_eq!(r, [2, 1, 3]);
    }

    #[test]
    fn strict_gate_rejects_incomplete_or_overlapping_sheet() {
        let inst =
            parse_instance(r#"{"L":40,"W":10,"pieces":[{"id":"a","quantity":1,"radius":2}]}"#)
                .unwrap();
        let mut sheet = Solution {
            placements: vec![Placement {
                set_id: 1,
                type_idx: 0,
                tx: 2.,
                ty: 5.,
                theta: 0.,
            }],
        };
        assert!(checked(&inst, &sheet, 2).is_none());
        sheet.placements.push(Placement {
            set_id: 2,
            ..sheet.placements[0]
        });
        assert!(checked(&inst, &sheet, 2).is_none());
        sheet.placements[1].tx = 7.01;
        assert!(checked(&inst, &sheet, 2).is_some());
    }

    #[test]
    fn finish_order_does_not_break_ties() {
        for order in [[0, 1, 2], [2, 1, 0], [1, 0, 2]] {
            let mut sheets = order.map(|lane| Sheet {
                lane,
                left: if lane == 0 { 5. } else { 4. },
                right: 3.,
                length: if lane == 0 { 18. } else { 17. },
                solution: Solution::default(),
            });
            rank(&mut sheets);
            assert_eq!(sheets.map(|s| s.lane), [1, 2, 0]);
        }
    }
}
