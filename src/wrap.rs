//! Measure one repeating block. Only certified f64 checkpoints can reach
//! the CLI. This stays experimental pending the multi-seed cluster comparison.
use crate::{
    Instance, Solution,
    cell::{State, certify, normalize, shrink},
    engine::{StripJob, export_poses, import_job, search_config, shift},
};
use rand::{SeedableRng, rngs::Xoshiro256PlusPlus};
use sparrow::{
    consts::{DEFAULT_COMPRESS_TIME_RATIO, DEFAULT_EXPLORE_TIME_RATIO},
    optimizer::wrap,
};
use std::time::{Duration, Instant};

pub struct Outcome {
    pub solution: Solution,
    pub period: f64,
    pub jam_period: f64,
    pub box_len: f64,
    pub density: f64,
    pub evals: usize,
}

// Bracket a rounding miss locally. Increasing P does not in general
// preserve feasibility for interlocking shapes, so certify each candidate
// and keep the last passing endpoint even if the deadline interrupts us.
fn widen(
    inst: &Instance,
    sol: &Solution,
    period: f64,
    sets: usize,
    stop: &dyn Fn() -> bool,
) -> Option<f64> {
    let mut lo = period;
    let mut step = f64::from((period as f32).next_up()) - period;
    let mut hi;
    loop {
        if stop() || step <= 0. || !step.is_finite() {
            return None;
        }
        hi = period + step;
        if certify(inst, sol, hi, sets).is_ok() {
            break;
        }
        lo = hi;
        if step >= inst.gap {
            return None;
        }
        step *= 2.;
    }
    while !stop() {
        let mid = lo.midpoint(hi);
        if mid == lo || mid == hi {
            break;
        }
        if certify(inst, sol, mid, sets).is_ok() {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Some(hi)
}

fn finish(
    inst: &Instance,
    mut solution: Solution,
    mut period: f64,
    sets: usize,
    slack: Option<f32>,
    stop: &dyn Fn() -> bool,
) -> Result<(State, f64), String> {
    let original_box = normalize(inst, &mut solution);
    let fits = |width: f64, p: f64| slack.is_none_or(|mm| width <= p + f64::from(mm));
    // Copies after the first one in a full sheet.
    let copies = ((inst.l - original_box) / period).floor().max(0.);
    let original = certify(inst, &solution, period, sets);
    let jam = shrink(inst, &solution, period, stop);
    if let Some(mut jam) = jam {
        let box_len = normalize(inst, &mut jam.solution);
        if certify(inst, &jam.solution, jam.period, sets).is_ok() {
            let p = if (original.is_err() || slack.is_some())
                && certify(inst, &jam.solution, period, sets).is_err()
            {
                jam.period
            } else {
                period
            };
            // The unwalled projector can shorten the pitch but spread the
            // ends apart. Only the length of a full row of copies matters.
            let row = |p: f64, width: f64| copies * p + width;
            let shorter = row(jam.period, box_len) < row(period, original_box);
            if std::env::var_os("HPFN_DEBUG").is_some() {
                eprintln!(
                    "hpfn-debug: wrap exact period={period}->{} box={original_box}->{box_len} in_slack={} shorter={shorter} certified={}",
                    jam.period,
                    fits(box_len, p),
                    original.is_ok()
                );
            }
            if slack.is_none() || shorter || original.is_err() {
                return Ok((jam, p));
            }
        }
    }
    if let Err(error) = original {
        period = widen(inst, &solution, period, sets, stop)
            .ok_or_else(|| format!("no certified wrap layout: {error}"))?;
    }
    if !fits(original_box, period) {
        return Err("certified block exceeds --slack".into());
    }
    Ok((State { solution, period }, period))
}

pub fn search_from(
    inst: &Instance,
    sets: u32,
    secs: f64,
    seed: u64,
    symmetric: bool,
    slack: Option<f32>,
    start: Instant,
) -> Result<Outcome, String> {
    inst.require_rectangle()?;
    search(inst, sets, secs, seed, symmetric, slack, (start, None))
}

pub(crate) fn search_until(
    inst: &Instance,
    sets: u32,
    secs: f64,
    seed: u64,
    symmetric: bool,
    start: Instant,
    deadline: Option<Instant>,
) -> Result<Outcome, String> {
    search(inst, sets, secs, seed, symmetric, None, (start, deadline))
}

fn search(
    inst: &Instance,
    sets: u32,
    secs: f64,
    seed: u64,
    symmetric: bool,
    slack: Option<f32>,
    (start, deadline): (Instant, Option<Instant>),
) -> Result<Outcome, String> {
    let (solution, period, evals) =
        search_block(inst, sets, secs, seed, symmetric, slack, (start, deadline))?;
    let until = Instant::now() + Duration::from_secs(2);
    let until = deadline.map_or(until, |end| end.min(until));
    let (mut jam, period) = finish(inst, solution, period, sets as usize, slack, &|| {
        Instant::now() >= until
    })?;
    let box_len = normalize(inst, &mut jam.solution);
    certify(inst, &jam.solution, jam.period, sets as usize)?;
    Ok(Outcome {
        solution: jam.solution,
        period,
        jam_period: jam.period,
        box_len,
        density: inst.set_area() * f64::from(sets) / (inst.w * jam.period),
        evals,
    })
}

fn search_block(
    inst: &Instance,
    sets: u32,
    secs: f64,
    seed: u64,
    symmetric: bool,
    slack: Option<f32>,
    (start, deadline): (Instant, Option<Instant>),
) -> Result<(Solution, f64, usize), String> {
    if slack.is_some_and(|mm| !mm.is_finite() || mm < 0.) {
        return Err("--slack must be finite and nonnegative".into());
    }
    if sets == 0 {
        return Err("--sets must be positive".into());
    }
    if !secs.is_finite() || secs <= 0. {
        return Err("--secs must be finite and positive".into());
    }
    if symmetric
        && let Some(t) = inst
            .types()
            .iter()
            .find(|t| !(u64::from(sets) * u64::from(t.qty)).is_multiple_of(2))
    {
        return Err(format!(
            "{}: --symmetric requires even total demand for every type",
            t.id
        ));
    }
    let job = StripJob {
        n_sets: sets,
        symmetric,
        seed,
        workers: 1,
        explore_secs: secs * f64::from(DEFAULT_EXPLORE_TIME_RATIO),
        compress_secs: secs * f64::from(DEFAULT_COMPRESS_TIME_RATIO),
        ..Default::default()
    };
    let mut cfg = search_config(&job)?;
    if let Some(end) = deadline {
        let budget = end.saturating_duration_since(start);
        cfg.expl_cfg.time_limit = cfg.expl_cfg.time_limit.min(budget);
        cfg.cmpr_cfg.time_limit = cfg
            .cmpr_cfg
            .time_limit
            .min(budget - cfg.expl_cfg.time_limit);
    }
    let instance = import_job(inst, &job, &cfg)?;
    let result = wrap::optimize(
        instance,
        &cfg,
        Xoshiro256PlusPlus::seed_from_u64(seed),
        start,
        slack,
    )
    .map_err(|e| format!("wrap optimization: {e}"))?;
    if deadline.is_some_and(|end| Instant::now() >= end) {
        return Err("wrap deadline reached".into());
    }
    let (mut placements, _) = export_poses(inst, &result.solution, shift(&job));
    let mut counts = vec![0u64; inst.types().len()];
    for p in &mut placements {
        let count = &mut counts[p.type_idx];
        p.set_id = (*count % u64::from(sets)) as u32 + 1;
        *count += 1;
    }
    Ok((
        Solution { placements },
        f64::from(result.period),
        result.evals,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Placement, io::parse_instance};

    #[test]
    fn slack_blocks_certify_before_exact_shrink() {
        let inst = parse_instance(
            r#"{"L":1000,"W":40.02,"pieces":[{"id":"p","quantity":1,
            "vertices":[[0,0],[100,0],[140,40],[40,40]],"angles":[0,180]}]}"#,
        )
        .unwrap();
        for symmetric in [false, true] {
            for mm in [0., 30., 200.] {
                let (mut block, period, _) = search_block(
                    &inst,
                    2,
                    0.3,
                    1,
                    symmetric,
                    Some(mm),
                    (Instant::now(), None),
                )
                .unwrap();
                let width = normalize(&inst, &mut block);
                assert_eq!(block.placements.len(), 2);
                certify(&inst, &block, period, 2).unwrap();
                assert!(
                    width <= period + f64::from(mm) - inst.gap + 0.05,
                    "{symmetric} {mm} {width} {period}"
                );
                assert!(width - period <= f64::from(mm));
            }
        }
    }

    fn circle() -> (Instance, Solution) {
        let inst =
            parse_instance(r#"{"L":100,"W":5,"pieces":[{"id":"c","quantity":1,"radius":2}]}"#)
                .unwrap();
        let sol = Solution {
            placements: vec![Placement {
                type_idx: 0,
                set_id: 1,
                theta: 0.,
                tx: 2.,
                ty: 2.5,
            }],
        };
        (inst, sol)
    }

    #[test]
    fn slack_takes_the_exact_step_only_when_the_row_gets_shorter() {
        // A 3-4-5 triangle just clears the strict 1 mm gap. The exact
        // projector needs more clearance, and the y walls force dx up.
        let inst =
            parse_instance(r#"{"L":100,"W":8,"pieces":[{"id":"c","quantity":1,"radius":2}]}"#)
                .unwrap();
        let mut sol = circle().1;
        sol.placements[0].ty = 2.;
        let mut second = sol.placements[0].clone();
        second.set_id = 2;
        second.tx += 3.0001;
        second.ty = 6.;
        sol.placements.push(second);
        let period = normalize(&inst, &mut sol);
        certify(&inst, &sol, period, 2).unwrap();
        // Fourteen copies: the shorter pitch pays for the wider box.
        let (mut jam, _) = finish(&inst, sol.clone(), period, 2, Some(0.), &|| false).unwrap();
        let width = normalize(&inst, &mut jam.solution);
        assert!(jam.period < period && width > period);
        certify(&inst, &jam.solution, jam.period, 2).unwrap();
        // One copy: only the box counts, so the certified input stays.
        let mut short = inst.clone();
        short.l = 8.;
        let (mut kept, p) = finish(&short, sol, period, 2, Some(0.), &|| false).unwrap();
        assert_eq!((kept.period, p), (period, period));
        assert!(normalize(&short, &mut kept.solution) <= p);
    }

    #[test]
    fn rounding_miss_widens_to_first_passing_float() {
        // Diameter 4 + gap 1 is short by the strict checker's 1e-5 margin.
        let (inst, sol) = circle();
        let (jam, period) = finish(&inst, sol, 5., 1, None, &|| false).unwrap();
        assert_eq!(jam.period, period);
        assert!((period - 5.00001).abs() < 1e-9);
        assert!(certify(&inst, &jam.solution, period, 1).is_ok());
        assert!(certify(&inst, &jam.solution, period.next_down(), 1).is_err());
    }

    #[test]
    fn interrupted_projection_keeps_only_certified_input() {
        let (inst, sol) = circle();
        let (jam, period) = finish(&inst, sol.clone(), 6., 1, None, &|| true).unwrap();
        assert_eq!((jam.period, period), (6., 6.));
        assert!(finish(&inst, sol, 5., 1, None, &|| true).is_err());
    }

    #[test]
    fn widening_cannot_repair_same_copy_overlap() {
        let (inst, mut sol) = circle();
        let mut other = sol.placements[0].clone();
        other.set_id = 2;
        sol.placements.push(other);
        assert!(finish(&inst, sol, 12., 2, None, &|| false).is_err());
    }
}
