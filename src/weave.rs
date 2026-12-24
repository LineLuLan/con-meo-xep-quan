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

struct End<'a> {
    inst: &'a Instance,
    demand: &'a [usize],
    period: f64,
}

impl End<'_> {
    fn search(
        &self,
        first: &Solution,
        seed: u64,
        start: Instant,
        end: Instant,
    ) -> Result<(f64, Solution), String> {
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
        // Sample centres reach D past the cut, vertices at most 2D.
        // Include every image with reference through 3D, even for m=1.
        let horizon = 3. * f64::from(ends::diameter(&sp));
        let mut frozen = Vec::new();
        for p in &first.placements {
            let item = sp.item(p.type_idx);
            let last = ((horizon - reference(inst, p)) / self.period).floor() as i64;
            for k in 0..=last {
                let dt = Dt::new(
                    p.theta as f32,
                    (
                        (p.tx + k as f64 * self.period) as f32,
                        (p.ty + origin) as f32,
                    ),
                );
                frozen.push((
                    p.type_idx,
                    ext_to_int_transformation(&dt, &item.shape_orig().pre_transform),
                ));
            }
        }
        let result = ends::optimize(
            sp,
            frozen,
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

struct Sheet {
    lane: usize,
    left: f64,
    right: f64,
    length: f64,
    solution: Solution,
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
    fn lane(&self, lane: usize, cut: f64, mut rng: Generator) -> Result<Sheet, String> {
        let inst = self.ends[0].inst;
        let period = self.opts.period;
        let first = representatives(inst, self.cell, period, cut);
        let half = self.start + self.budget / 2;
        let (left, mut sol) = self.ends[0].search(&first, rng.next_u64(), self.start, half)?;
        let (right, tail) = self.ends[1].search(
            &turn(inst, &first, period),
            rng.next_u64(),
            half,
            self.start + self.budget,
        )?;
        let copies = self.middle / self.opts.sets;
        let length = left + f64::from(copies) * period + right;
        let mut mid = repeat(&first, period, copies);
        for p in &mut mid.placements {
            p.tx += left;
        }
        sol.placements.append(&mut mid.placements);
        sol.placements.extend(turn(inst, &tail, length).placements);
        let mut counts = vec![0usize; inst.types().len()];
        for p in &mut sol.placements {
            let count = &mut counts[p.type_idx];
            p.set_id = (*count % self.opts.target as usize) as u32 + 1;
            *count += 1;
        }
        Ok(Sheet {
            lane,
            left,
            right,
            length,
            solution: sol,
        })
    }
}

fn checked(inst: &Instance, sol: &Solution, target: u32) -> Option<String> {
    let text = emit(inst, sol);
    let r = validate(inst, &text, Mode::Strict).ok()?;
    (r.ne == 0 && r.n_valid == target as usize).then_some(text)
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
    let jobs: Vec<_> = sheets
        .iter()
        .filter(|s| s.length > inst.l && s.length <= inst.l * (1. + opts.squeeze_max))
        .flat_map(|s| VARIANTS.iter().map(move |v| (&s.solution, v.options())))
        .collect();
    for batch in jobs.chunks(opts.threads) {
        if Instant::now() >= until {
            break;
        }
        let results = thread::scope(|scope| {
            let handles: Vec<_> = batch
                .iter()
                .map(|(sol, options)| {
                    scope.spawn(move || {
                        squeeze(inst, sol, inst.l, options, &|| Instant::now() >= until)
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
    let budget = Duration::try_from_secs_f64(opts.secs).map_err(|e| format!("--secs: {e}"))?;
    let extra = Duration::try_from_secs_f64(opts.squeeze_secs)
        .map_err(|e| format!("--squeeze-secs: {e}"))?;
    if budget.is_zero() || opts.threads == 0 {
        return Err("--secs and --threads must be positive".into());
    }
    let stop = start.checked_add(budget).ok_or("--secs out of range")?;
    stop.checked_add(extra)
        .ok_or("--squeeze-secs out of range")?;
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
            },
            End {
                inst: &turned,
                demand: &demand[1],
                period: opts.period,
            },
        ],
        cell,
        opts,
        middle,
        start,
        budget,
    };
    let debug = std::env::var("HPFN_DEBUG").as_deref() == Ok("1");
    let mut sheets = thread::scope(|scope| {
        let plan = &plan;
        let mut seeds = Generator::seed_from_u64(opts.seed);
        let lanes: Vec<_> = (0..opts.threads)
            .map(|lane| {
                let mut rng = Generator::seed_from_u64(seeds.next_u64());
                let cut = if lane == 0 {
                    0.
                } else {
                    rng.random_range(0.0..opts.period)
                };
                (lane, cut, scope.spawn(move || plan.lane(lane, cut, rng)))
            })
            .collect();
        let mut sheets = Vec::new();
        for (lane, cut, handle) in lanes {
            match handle.join().unwrap() {
                Ok(sheet) => {
                    if debug {
                        eprintln!(
                            "weave lane={lane} cut={cut} left={} right={} total={}",
                            sheet.left, sheet.right, sheet.length
                        );
                    }
                    sheets.push(sheet);
                }
                Err(e) => {
                    if debug {
                        eprintln!("weave lane={lane} cut={cut} left=- right=- total=- {e}");
                    }
                }
            }
        }
        sheets
    });
    rank(&mut sheets);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::parse_instance;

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
