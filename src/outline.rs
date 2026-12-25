//! Shaped sheets reuse private rectangle solves. A cut or a separated layout
//! becomes public only after strict validation. Fill is best effort: an
//! unrepresentable obstacle or a late lane leaves the last checked answer intact.
use crate::{
    Instance, Placement, Solution,
    engine::{local_bounds, separate_on_sheet, solve_strip},
    geom::{self, Bounds, Point, edges, rotate},
    sheet::{Shape, crossing},
    solve::{LiveLanes, Options, Outcome, TraceEvent, before, checked, run_tracked},
    types::Rot,
};
use rand::{RngExt, SeedableRng, rngs::Xoshiro256PlusPlus};
use sparrow::util::terminator::Terminator;
use std::{
    f64::consts::{PI, TAU},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn period_runs_inside_outline_and_hole_bases() {
        use crate::validate::{Mode, validate};
        for sheet in [
            r#""outline":[[0,0],[2085,0],[2085,40.1],[10,40.1],[0,30]]"#,
            r#""holes":[{"vertices":[[1,1],[3,1],[3,3],[1,3]]}]"#,
        ] {
            let inst = crate::io::parse_instance(&format!(
                r#"{{
                "L":2085,"W":40.1,"pieces":[{{"id":"p","quantity":1,
                "vertices":[[0,0],[250,0],[290,40],[40,40]]}}],
                "sheet":{{{sheet}}}
            }}"#
            ))
            .unwrap();
            let opts = Options {
                deadline: 9.,
                max_k: 1,
                pitch: false,
                cell_secs: 0.1,
                threads: 2,
                lane_workers: 1,
                period_secs: 0.7,
                period_ends_secs: 0.3,
                period_cell_budget: Some(0.1),
                squeeze_secs: 8.,
                ..Options::contest()
            };
            assert!(opts.free_split.is_some());
            BASE_PERIOD.set(false);
            let out = crate::solve::solve(&inst, &opts).unwrap();
            assert!(BASE_PERIOD.get());
            let r = validate(&inst, &crate::io::emit(&inst, &out.solution), Mode::Strict).unwrap();
            assert!(out.final_n > 0);
            assert_eq!((r.ne, r.n_valid), (0, out.final_n));
        }
    }

    fn split() -> (Instance, Vec<Placement>) {
        let inst = crate::io::parse_instance(
            r#"{
            "L":260,"W":62,"pieces":[{"id":"p","quantity":1,"angles":[0],
            "vertices":[[0,0],[60,0],[60,60],[0,60]]}],
            "sheet":{"holes":[{"vertices":[[125,0],[135,0],[135,62],[125,62]]}]}
        }"#,
        )
        .unwrap();
        let base = [0., 61., 122., 183.]
            .into_iter()
            .map(|tx| Placement {
                type_idx: 0,
                set_id: 1,
                theta: 0.,
                tx,
                ty: 1.,
            })
            .collect();
        (inst, base)
    }

    #[test]
    fn fill_bounds_cancelled_drain() {
        assert_eq!(slow_sibling(3, false), (2, 4));
    }

    #[test]
    fn fill_bounds_drain_after_error() {
        assert_eq!(slow_sibling(3, true), (2, 3));
    }

    #[test]
    fn next_round_respects_the_live_sibling() {
        // Two jobs in round one leave only one free slot in round two.
        assert_eq!(slow_sibling(2, false), (3, 4));
    }

    fn slow_sibling(initial: usize, fail: bool) -> (u64, usize) {
        use std::sync::Barrier;
        let (inst, mut base) = split();
        for (p, x) in base.iter_mut().zip([1., 63., 137., 199.]) {
            p.tx = x;
        }
        let mut view = View::new(&inst, base);
        let complete = view.take(&inst, 4);
        let both = Barrier::new(2);
        view.separate = Some(Arc::new(move |seed, poses| {
            if seed <= 2 {
                both.wait();
            }
            if seed == 2 {
                thread::sleep(Duration::from_secs(3));
                return Ok(None);
            }
            if fail {
                return Err("fixture lane error".into());
            }
            // The next round adds a random copy to its three-set seed.
            // Simulate Sparrow putting it in the last free position.
            if seed > 2 {
                return Ok(Some(complete.clone()));
            }
            Ok(Some(poses.to_vec()))
        }));
        let start = Instant::now();
        let mut out = empty(start, LiveLanes::default());
        (out.final_n, out.solution) = checked(
            &inst,
            Solution {
                placements: view.take(&inst, initial),
            },
        )
        .unwrap();
        fill(
            &inst,
            &Options {
                threads: 3,
                ..Options::default()
            },
            start,
            start + Duration::from_secs(6),
            vec![view],
            &mut out,
        );
        let elapsed = start.elapsed();
        let live = out.live_lanes.count();
        eprintln!(
            "fill returned after {elapsed:?}, live siblings {live}, attempts {}",
            out.attempts
        );
        assert_eq!(checked(&inst, out.solution).unwrap().0, out.final_n);
        assert!(elapsed < Duration::from_secs(1), "drain took {elapsed:?}");
        assert_eq!(live, 1);
        while out.live_lanes.count() > 0 && start.elapsed() < Duration::from_secs(5) {
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(out.live_lanes.count(), 0);
        (out.attempts, out.final_n)
    }

    #[test]
    fn fill_retries_fresh_poses_until_deadline() {
        use std::sync::{Mutex, atomic::AtomicUsize};
        let (inst, base) = split();
        let starts = Arc::new(Mutex::new(Vec::new()));
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let mut view = View::new(&inst, base);
        let (log, current, high) = (starts.clone(), active.clone(), peak.clone());
        view.separate = Some(Arc::new(move |seed, poses| {
            let n = current.fetch_add(1, Ordering::SeqCst) + 1;
            high.fetch_max(n, Ordering::SeqCst);
            log.lock().unwrap().push((seed, poses.to_vec()));
            thread::sleep(Duration::from_millis(25));
            current.fetch_sub(1, Ordering::SeqCst);
            Ok(None)
        }));
        let start = Instant::now();
        let end = start + Duration::from_millis(1250);
        let mut out = empty(start, LiveLanes::default());
        out.solution.placements = view.take(&inst, 3);
        out.solution.placements[1].tx += 0.1;
        (out.final_n, out.solution) = checked(&inst, out.solution).unwrap();
        assert_eq!(out.final_n, 3);
        fill(
            &inst,
            &Options {
                threads: 3,
                ..Options::default()
            },
            start,
            end,
            vec![view],
            &mut out,
        );
        assert!(Instant::now() >= end && start.elapsed() < Duration::from_secs(2));
        assert_eq!(checked(&inst, out.solution).unwrap().0, 3);
        while out.live_lanes.count() > 0 && start.elapsed() < Duration::from_secs(3) {
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(out.live_lanes.count(), 0);
        assert_eq!(peak.load(Ordering::SeqCst), 2);
        let mut log = starts.lock().unwrap();
        log.sort_by_key(|(seed, _)| *seed);
        eprintln!("{} starts, peak 2 lanes", log.len());
        assert!(log.len() > 4);
        let first = &log[0].1;
        let coords = |p: &Placement| (p.tx, p.ty, p.theta);
        for (i, (seed, poses)) in log.iter().enumerate().skip(1) {
            assert_eq!(*seed, i as u64 + 1);
            assert_eq!(poses.len(), first.len());
            let moved: Vec<_> = first
                .iter()
                .zip(poses)
                .filter(|(a, b)| coords(a) != coords(b))
                .collect();
            assert_eq!(moved.len(), 1);
            let (old, new) = moved[0];
            assert_eq!(old.type_idx, new.type_idx);
            assert_eq!(depth(&inst, new), 0.);
            assert!(
                poses
                    .iter()
                    .zip(&log[i - 1].1)
                    .any(|(a, b)| coords(a) != coords(b))
            );
        }
    }

    #[test]
    fn retry_replaces_ten_percent_without_changing_types() {
        let (inst, _) = split();
        let mut types = inst.types().to_vec();
        types[0].qty = 10;
        types.push(types[0].clone());
        types[1].id = "second".into();
        let inst = Instance::new(1400., 62., 1., types)
            .with_sheet(None, vec![Shape::Circle([1390., 30.], 5.)])
            .unwrap();
        let base: Vec<_> = (0..20)
            .map(|i| Placement {
                type_idx: i / 10,
                set_id: 1,
                tx: i as f64 * 62.,
                ty: 1.,
                theta: 0.,
            })
            .collect();
        let mut view = View::new(&inst, base.clone());
        view.separate = Some(Arc::new(move |_, poses| {
            assert_eq!(poses.len(), base.len());
            let mut moved = 0;
            for (old, p) in base.iter().zip(poses) {
                assert_eq!((old.type_idx, old.set_id), (p.type_idx, p.set_id));
                moved += usize::from(old.tx != p.tx || old.ty != p.ty);
            }
            assert_eq!(moved, 2);
            Ok(None)
        }));
        let stop = Stop {
            end: Instant::now() + Duration::from_secs(1),
            cancel: Arc::new(AtomicBool::new(false)),
        };
        assert!(matches!(
            attempt(&inst, &Options::default(), &view, 1, 7, true, &stop),
            Ok(Attempt::Miss)
        ));
    }

    #[test]
    fn fill_stops_after_a_pass_without_a_legal_pose() {
        let (inst, _) = split();
        let inst = Instance::new(260., 62., 1., inst.types().to_vec())
            .with_sheet(
                None,
                vec![Shape::Polygon(vec![
                    [0., 25.],
                    [260., 25.],
                    [260., 35.],
                    [0., 35.],
                ])],
            )
            .unwrap();
        assert!(inst.n_max() > 0);
        let start = Instant::now();
        let mut out = empty(start, LiveLanes::default());
        fill(
            &inst,
            &Options {
                threads: 1,
                ..Options::default()
            },
            start,
            start + Duration::from_secs(3),
            vec![View::new(&inst, vec![]), View::new(&inst, vec![])],
            &mut out,
        );
        assert!(start.elapsed() < Duration::from_secs(1));
        assert_eq!(out.attempts, 2);
        assert_eq!(checked(&inst, out.solution).unwrap().0, 0);
    }

    #[test]
    fn shifted_triangle_keeps_checked_incumbent() {
        let mut types = split().0.types().to_vec();
        types[0].verts = vec![[0., 0.], [10., 0.], [20., 0.01]];
        let inst = Instance::new(100., 1_000_000., 1., types)
            .with_sheet(None, vec![Shape::Circle([50., 50.], 10.)])
            .unwrap();
        let view = View::new(
            &inst,
            [1., 900_000.]
                .into_iter()
                .map(|ty| Placement {
                    type_idx: 0,
                    set_id: 1,
                    tx: 1.,
                    ty,
                    theta: 0.,
                })
                .collect(),
        );
        let start = Instant::now();
        let mut out = empty(start, LiveLanes::default());
        (out.final_n, out.solution) = checked(
            &inst,
            Solution {
                placements: view.take(&inst, 1),
            },
        )
        .unwrap();
        assert_eq!(out.final_n, 1);
        fill(
            &inst,
            &Options {
                threads: 1,
                ..Options::default()
            },
            start,
            start + Duration::from_secs(3),
            vec![view],
            &mut out,
        );
        assert_eq!((out.attempts, out.final_n), (1, 1));
        assert_eq!(out.solution.placements[0].ty, 1.);
        assert_eq!(checked(&inst, out.solution).unwrap().0, 1);
    }

    #[test]
    fn listing_timeout_preserves_the_first_cut() {
        let (inst, mut base) = split();
        base[1].tx += 0.1;
        let start = Instant::now();
        let end = start + Duration::from_millis(300);
        let mut out = empty(start, LiveLanes::default());
        let entered = Arc::new(AtomicBool::new(false));
        let flag = entered.clone();
        let candidates = cut(&inst, vec![base], end, &mut out, move |_, _, _, _| {
            flag.store(true, Ordering::Release);
            thread::sleep(
                end.saturating_duration_since(Instant::now()) + Duration::from_millis(100),
            );
            Vec::new()
        })
        .unwrap();
        assert!(entered.load(Ordering::Acquire));
        assert!(candidates.is_empty());
        assert_eq!(out.final_n, 3);
        assert_eq!(checked(&inst, out.solution).unwrap().0, 3);
        assert!(start.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn hand_cut_and_fill() {
        let (inst, base) = split();
        let view = View::new(&inst, base);
        assert_eq!(view.n, 3);
        let start = Instant::now();
        let mut out = empty(start, LiveLanes::default());
        out.final_n = view.n;
        fill(
            &inst,
            &Options {
                threads: 1,
                ..Options::default()
            },
            start,
            start + Duration::from_secs(10),
            vec![view],
            &mut out,
        );
        eprintln!(
            "hand cut 3 final {} in {:.3}s",
            out.final_n,
            start.elapsed().as_secs_f64()
        );
        assert_eq!(out.final_n, 4);
        assert!(start.elapsed().as_secs_f64() < 10.);
        assert_eq!(
            out.solution
                .placements
                .iter()
                .filter(|p| p.tx < 125.)
                .count(),
            2
        );
        assert_eq!(checked(&inst, out.solution).unwrap().0, 4);
    }

    #[test]
    fn free_rectangle_must_be_lower_and_cover_half() {
        let (inst, _) = split();
        let end = Instant::now() + Duration::from_secs(1);
        assert!(free_rectangle(&inst, end).is_none()); // full height
        let rect = Instance::new(400., 300., 1., inst.types().to_vec());
        let slope = rect
            .clone()
            .with_sheet(
                Some(vec![[0., 0.], [400., 0.], [400., 200.], [0., 300.]]),
                vec![],
            )
            .unwrap();
        let b = free_rectangle(&slope, end).unwrap();
        assert_eq!((b.lo, b.hi), ([0., 0.], [400., 200.]));
        let disk = rect
            .with_sheet(None, vec![Shape::Circle([200., 150.], 40.)])
            .unwrap();
        assert!(free_rectangle(&disk, end).is_none());
    }

    #[test]
    fn interchangeable_copies_and_step_fallback() {
        let (inst, base) = split();
        let mut types = inst.types().to_vec();
        types[0].qty = 2;
        let mut second = types[0].clone();
        second.id = "q".into();
        second.qty = 1;
        types.push(second);
        let sheet = Instance::new(260., 62., 1., types)
            .with_sheet(None, inst.sheet().unwrap().holes().to_vec())
            .unwrap();
        let mut poses = base;
        poses[0].set_id = 2;
        poses[3].type_idx = 1;
        assert_eq!(step(&poses[..1], sheet.l), sheet.l / 8.);
        let view = View::new(&sheet, poses);
        assert_eq!(view.n, 1);
        let cut = view.take(&sheet, view.n);
        assert_eq!(cut.len(), 3);
        assert!(cut.iter().all(|p| p.set_id == 1 && p.tx != 122.));
    }

    #[test]
    fn too_late_to_start_keeps_the_checked_cut() {
        let (inst, mut base) = split();
        base[1].tx += 0.1;
        let view = View::new(&inst, base);
        let start = Instant::now();
        let mut out = empty(start, LiveLanes::default());
        (out.final_n, out.solution) = checked(
            &inst,
            Solution {
                placements: view.take(&inst, view.n),
            },
        )
        .unwrap();
        fill(
            &inst,
            &Options::default(),
            start,
            start + Duration::from_millis(999),
            vec![view],
            &mut out,
        );
        assert_eq!(
            (out.attempts, out.final_n, out.live_lanes.count()),
            (0, 3, 0)
        );
        assert_eq!(checked(&inst, out.solution).unwrap().0, 3);
    }

    #[test]
    fn turn_checks_every_pose() {
        let (mut inst, mut base) = split();
        assert!(!can_turn(&inst, &base));
        inst.set_rotation(0, Rot::List(vec![0., 180.]));
        assert!(can_turn(&inst, &base));
        inst.set_rotation(0, Rot::List(vec![0., 90., 180.]));
        base[2].theta = PI / 2.;
        assert!(!can_turn(&inst, &base));
        assert_eq!(step(&base, inst.l), 61.);
    }
}

// The vertex grid need not be uniform. A cell is blocked if a polygon
// boundary cuts its open interior or the polygon contains its centre.
fn blocked(b: Bounds, shape: &Shape) -> bool {
    match shape {
        Shape::Circle([x, y], r) => {
            (x - x.clamp(b.lo[0], b.hi[0])).hypot(y - y.clamp(b.lo[1], b.hi[1])) < *r
        }
        Shape::Polygon(poly) => {
            edges(poly).any(|(p, q)| {
                let (mut lo, mut hi) = (0_f64, 1_f64);
                for i in 0..2 {
                    let d = q[i] - p[i];
                    if d == 0. {
                        if p[i] <= b.lo[i] || p[i] >= b.hi[i] {
                            return false;
                        }
                    } else {
                        let a = (b.lo[i] - p[i]) / d;
                        let z = (b.hi[i] - p[i]) / d;
                        lo = lo.max(a.min(z));
                        hi = hi.min(a.max(z));
                    }
                }
                lo < hi
            }) || geom::contains(poly, [b.lo[0].midpoint(b.hi[0]), b.lo[1].midpoint(b.hi[1])])
        }
    }
}

fn free_rectangle(inst: &Instance, end: Instant) -> Option<Bounds> {
    let forbidden = inst.sheet()?.forbidden();
    let axis = |i: usize, limit: f64| {
        let mut v = vec![0., limit];
        for f in forbidden {
            match f {
                Shape::Polygon(p) => v.extend(p.iter().map(|p| p[i])),
                Shape::Circle(c, r) => v.extend([c[i] - r, c[i] + r]),
            }
        }
        v.retain(|&x| x >= 0. && x <= limit);
        v.sort_by(f64::total_cmp);
        v.dedup();
        v
    };
    let xs = axis(0, inst.l);
    let ys = axis(1, inst.w);
    // Largest rectangle in a histogram of contiguous free columns.
    let mut bottom = vec![0.; xs.len() - 1];
    let mut best = None;
    let mut area = 0.;
    for y in ys.windows(2) {
        let mut stack: Vec<(f64, f64)> = Vec::new();
        for (i, &x) in xs.iter().enumerate() {
            if Instant::now() >= end {
                return None;
            }
            let low = if i == bottom.len() {
                y[1]
            } else {
                let cell = Bounds {
                    lo: [x, y[0]],
                    hi: [xs[i + 1], y[1]],
                };
                if forbidden.iter().any(|f| blocked(cell, f)) {
                    bottom[i] = y[1];
                }
                bottom[i]
            };
            let mut left = x;
            while let Some(&(a, b)) = stack.last() {
                if b >= low {
                    break;
                }
                stack.pop();
                left = a;
                let size = (x - a) * (y[1] - b);
                if size > area {
                    area = size;
                    best = Some(Bounds {
                        lo: [a, b],
                        hi: [x, y[1]],
                    });
                }
            }
            if stack.last().is_none_or(|&(_, b)| b != low) {
                stack.push((left, low));
            }
        }
    }
    best.filter(|b| b.size()[1] < inst.w && area >= 0.5 * inst.usable_area())
}

#[cfg(test)]
thread_local! {
    static BASE_PERIOD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn bases(
    inst: &Instance,
    opts: &Options,
    start: Instant,
    budget: Duration,
    end: Instant,
    live: &LiveLanes,
) -> Result<Vec<Vec<Placement>>, String> {
    // Fill wins come within seconds of the cut; a better base helps more.
    // HPFN_SHEET_BASE overrides the share for experiments.
    let share = match std::env::var("HPFN_SHEET_BASE") {
        Ok(s) => s
            .parse()
            .ok()
            .filter(|x| *x > 0. && *x < 1.)
            .ok_or("HPFN_SHEET_BASE must be between 0 and 1")?,
        Err(_) => 0.7,
    };
    let time = budget.mul_f64(share);
    // The rectangle engine has no side cap. Keep its checked shelf as
    // the base if a piece cannot be imported for sheet separation.
    let types = inst.types().to_vec();
    // One polygon check can outlast a short job. Bound the caller's
    // wait and stop the preflight worker between types on expiry.
    let Some(shelf_only) = before(end, live, move || {
        types
            .iter()
            .any(|p| Instant::now() >= end || crate::engine::sheet_polygon(p).is_err())
    }) else {
        return Ok(Vec::new());
    };
    let extra = free_rectangle(inst, start + time / 2);
    let full = Bounds {
        lo: [0., 0.],
        hi: [inst.l, inst.w],
    };
    let slice = if extra.is_some() { time / 2 } else { time };
    let mut result = Vec::new();
    for (i, b) in std::iter::once(full).chain(extra).enumerate() {
        if Instant::now() >= end {
            break;
        }
        let [l, w] = b.size();
        let rect = Instance::new(l, w, inst.gap, inst.types().to_vec());
        let now = Instant::now();
        let left = (start + slice * (i as u32 + 1))
            .saturating_duration_since(now)
            .min(slice);
        let private = Options {
            progress: None,
            strategy: if shelf_only {
                crate::solve::Strategy::A
            } else {
                opts.strategy
            },
            deadline: left.as_secs_f64(),
            race_secs: Some(0.),
            double: 0,
            free_split: None,
            squeeze_secs: 0.,
            keep_going: false,
            reach_until: opts
                .reach_until
                .map(|s| s.min(left.as_secs_f64()))
                .filter(|s| *s > 0.),
            ..opts.clone()
        };
        let base = run_tracked(&rect, &private, now, solve_strip, LiveLanes(live.0.clone()))?;
        #[cfg(test)]
        if base.trace.iter().any(|e| e.phase == "period_end") {
            assert!(!base.trace.iter().any(|e| e.phase == "squeeze_end"));
            BASE_PERIOD.set(true);
        }
        let mut poses = base.solution.placements;
        for p in &mut poses {
            p.tx += b.lo[0];
            p.ty += b.lo[1];
        }
        result.push(poses);
    }
    Ok(result)
}

// Rank overlaps by sampled penetration. Split the edges at crossings so
// a thin cut through the middle is seen even when every vertex is clear.
fn boundary_depth(p: &[Point], q: &[Point]) -> f64 {
    let mut depth = 0_f64;
    let mut cuts = Vec::new();
    for (a, b) in edges(p) {
        cuts.clear();
        cuts.extend([0., 1.]);
        cuts.extend(edges(q).filter_map(|(c, d)| crossing(a, b, c, d)));
        cuts.sort_by(f64::total_cmp);
        for t in cuts.windows(2).flat_map(|s| [s[0], s[0].midpoint(s[1])]) {
            let x = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
            if geom::contains(q, x) {
                depth = depth.max(
                    edges(q)
                        .map(|(c, d)| geom::point_segment2(x, c, d))
                        .fold(f64::INFINITY, f64::min),
                );
            }
        }
    }
    depth.sqrt()
}

fn depth(inst: &Instance, p: &Placement) -> f64 {
    use Shape::*;
    let t = &inst.types()[p.type_idx];
    let rot = p.theta.sin_cos();
    let piece = if let Some(r) = t.radius {
        Circle([p.tx, p.ty], r)
    } else {
        Polygon(
            t.verts
                .iter()
                .map(|&v| {
                    let [x, y] = rotate(v, rot);
                    [p.tx + x, p.ty + y]
                })
                .collect(),
        )
    };
    let bounds = match &piece {
        Polygon(v) => Bounds::of(v.iter().copied()),
        Circle([x, y], r) => Bounds {
            lo: [x - r, y - r],
            hi: [x + r, y + r],
        },
    };
    let mut worst = 0_f64;
    for f in inst.sheet().unwrap().forbidden() {
        let overlap = match (&piece, f) {
            (Circle([x, y], r), Circle([a, b], s)) => r + s - (x - a).hypot(y - b),
            (Polygon(v), Circle(c, r)) | (Circle(c, r), Polygon(v)) => {
                r - geom::circle_polygon_distance(*c, 0., v)
            }
            (Polygon(v), Polygon(q)) => {
                let other = Bounds::of(q.iter().copied());
                if (0..2).any(|i| bounds.lo[i] >= other.hi[i] || other.lo[i] >= bounds.hi[i]) {
                    continue;
                }
                let d = boundary_depth(v, q).max(boundary_depth(q, v));
                // Coincident boundaries can cover an entire piece.
                if d == 0. && v.iter().all(|&x| geom::contains(q, x)) {
                    bounds.size()[0].min(bounds.size()[1]) / 2.
                } else {
                    d
                }
            }
        };
        worst = worst.max(overlap);
    }
    worst
}

fn step(poses: &[Placement], length: f64) -> f64 {
    let mut sorted: Vec<_> = poses.iter().collect();
    sorted.sort_by(|a, b| a.tx.total_cmp(&b.tx));
    let mut shortest = f64::INFINITY;
    for (i, p) in sorted.iter().enumerate() {
        for q in &sorted[i + 1..] {
            let d = q.tx - p.tx;
            if d >= shortest {
                break;
            }
            if d > 1e-6
                && p.type_idx == q.type_idx
                && (p.ty - q.ty).abs() <= 1e-6
                && (p.theta - q.theta).abs() <= 1e-6
            {
                shortest = d;
            }
        }
    }
    if shortest.is_finite() {
        shortest
    } else {
        length / 8.
    }
}

fn can_turn(inst: &Instance, poses: &[Placement]) -> bool {
    poses
        .iter()
        .all(|p| inst.types()[p.type_idx].rot.allows(p.theta + PI))
}

#[cfg(test)]
type SeparationHook = dyn Fn(u64, &[Placement]) -> Result<Option<Vec<Placement>>, String>
    + Send
    + Sync
    + std::panic::RefUnwindSafe;

struct View {
    #[cfg(test)]
    separate: Option<Arc<SeparationHook>>,
    by_type: Vec<Vec<Placement>>,
    n: usize,
    clear_area: f64,
}

impl View {
    fn new(inst: &Instance, poses: Vec<Placement>) -> Self {
        let mut groups = vec![Vec::new(); inst.types().len()];
        for p in poses {
            groups[p.type_idx].push((depth(inst, &p), p));
        }
        let mut n = inst.n_max();
        let mut clear_area = 0.;
        let by_type = groups
            .into_iter()
            .zip(inst.types())
            .map(|(mut group, t)| {
                group.sort_by(|a, b| a.0.total_cmp(&b.0));
                let clear = group.iter().take_while(|(d, _)| *d <= 1e-9).count();
                n = n.min(clear / t.qty as usize);
                clear_area += clear as f64
                    * t.radius
                        .map_or_else(|| geom::area(&t.verts), |r| PI * r * r);
                group.into_iter().map(|(_, p)| p).collect()
            })
            .collect();
        Self {
            #[cfg(test)]
            separate: None,
            by_type,
            n,
            clear_area,
        }
    }

    fn take(&self, inst: &Instance, n: usize) -> Vec<Placement> {
        self.by_type
            .iter()
            .zip(inst.types())
            .flat_map(|(group, t)| {
                group
                    .iter()
                    .take(n * t.qty as usize)
                    .cloned()
                    .enumerate()
                    .map(|(i, mut p)| {
                        p.set_id = i as u32 / t.qty + 1;
                        p
                    })
            })
            .collect()
    }
}

fn views(inst: &Instance, bases: Vec<Vec<Placement>>, end: Instant, first: View) -> Vec<View> {
    let mut result = vec![first];
    for (base_idx, base) in bases.into_iter().enumerate() {
        let stride = step(&base, inst.l) / 24.;
        for i in 0..24 {
            if Instant::now() >= end {
                return result;
            }
            let mut poses = base.clone();
            for p in &mut poses {
                p.tx += i as f64 * stride;
            }
            poses.retain(|p| {
                let b = local_bounds(inst, p);
                p.tx + b.lo[0] >= -1e-9 && p.tx + b.hi[0] <= inst.l + 1e-9
            });
            let listed = base_idx == 0 && i == 0;
            if !poses.is_empty() && can_turn(inst, &poses) {
                if !listed {
                    result.push(View::new(inst, poses.clone()));
                }
                for p in &mut poses {
                    p.tx = inst.l - p.tx;
                    p.ty = inst.w - p.ty;
                    p.theta = (p.theta + PI).rem_euclid(TAU);
                }
                result.push(View::new(inst, poses));
            } else if !listed {
                result.push(View::new(inst, poses));
            }
            if base.is_empty() {
                break;
            }
        }
    }
    result
}

// Commit the plain cut on the coordinator before starting the remaining
// views. A late listing worker owns no reference to the checked answer.
fn cut(
    inst: &Instance,
    layouts: Vec<Vec<Placement>>,
    end: Instant,
    out: &mut Outcome,
    list: impl FnOnce(&Instance, Vec<Vec<Placement>>, Instant, View) -> Vec<View> + Send + 'static,
) -> Result<Vec<View>, String> {
    let Some(base) = layouts.first() else {
        return Ok(Vec::new());
    };
    let sheet = Arc::new(inst.clone());
    let plain = sheet.clone();
    let poses = base.clone();
    let Some((first, result)) = before(end, &out.live_lanes, move || {
        let first = View::new(&plain, poses);
        let sol = Solution {
            placements: first.take(&plain, first.n),
        };
        (first, checked(&plain, sol))
    }) else {
        return Ok(Vec::new());
    };
    (out.final_n, out.solution) = result?;
    let n = out.final_n;
    let Some((views, gain)) = before(end, &out.live_lanes, move || {
        let views = list(&sheet, layouts, end, first);
        let gain = views
            .iter()
            .skip(1)
            .max_by_key(|v| v.n)
            .filter(|v| v.n > n)
            .and_then(|v| {
                checked(
                    &sheet,
                    Solution {
                        placements: v.take(&sheet, v.n),
                    },
                )
                .ok()
            });
        (views, gain)
    }) else {
        return Ok(Vec::new());
    };
    if let Some((count, sol)) = gain
        && count > n
    {
        out.final_n = count;
        out.solution = sol;
    }
    Ok(views)
}

struct Stop {
    end: Instant,
    cancel: Arc<AtomicBool>,
}

impl Terminator for Stop {
    fn kill(&self) -> bool {
        self.cancel.load(Ordering::Acquire) || Instant::now() >= self.end
    }
    fn timeout_at(&self) -> Option<Instant> {
        Some(self.end)
    }
    fn new_timeout(&mut self, _: Duration) {} // All starts share the absolute solve deadline.
}

fn random_pose(
    inst: &Instance,
    i: usize,
    rng: &mut Xoshiro256PlusPlus,
    stop: &Stop,
) -> Option<Placement> {
    let t = &inst.types()[i];
    for _ in 0..200 {
        if stop.kill() {
            return None;
        }
        let theta = match &t.rot {
            Rot::Free => rng.random_range(0. ..TAU),
            Rot::List(v) => (v[rng.random_range(0..v.len())] % 360.).to_radians(),
            Rot::Range { min, max } => (rng.random_range(*min..=*max) % 360.).to_radians(),
        };
        let mut p = Placement {
            type_idx: i,
            theta,
            set_id: 0,
            tx: 0.,
            ty: 0.,
        };
        let b = local_bounds(inst, &p);
        let [w, h] = b.size();
        if w > inst.l || h > inst.w {
            continue;
        }
        p.tx = rng.random_range(0. ..=inst.l - w) - b.lo[0];
        p.ty = rng.random_range(0. ..=inst.w - h) - b.lo[1];
        if depth(inst, &p) == 0. {
            return Some(p);
        }
    }
    None
}

enum Attempt {
    NoStart,
    Miss,
    Win(Solution),
}

fn attempt(
    inst: &Instance,
    opts: &Options,
    view: &View,
    target: usize,
    seed: u64,
    retry: bool,
    stop: &Stop,
) -> Result<Attempt, String> {
    let mut poses = view.take(inst, target);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    if retry && !poses.is_empty() {
        // Sample without replacement, keeping the other copies in order.
        let mut indices: Vec<_> = (0..poses.len()).collect();
        for i in 0..(poses.len() / 10).max(1) {
            indices.swap(i, rng.random_range(i..poses.len()));
            let p = &mut poses[indices[i]];
            let Some(new) = random_pose(inst, p.type_idx, &mut rng, stop) else {
                return Ok(Attempt::NoStart);
            };
            if (new.tx, new.ty, new.theta) == (p.tx, p.ty, p.theta) {
                return Ok(Attempt::NoStart);
            }
            *p = Placement {
                set_id: p.set_id,
                ..new
            };
        }
    }
    for (i, t) in inst.types().iter().enumerate() {
        for _ in view.by_type[i].len()..target * t.qty as usize {
            let Some(p) = random_pose(inst, i, &mut rng, stop) else {
                return Ok(Attempt::NoStart);
            };
            poses.push(p);
        }
    }
    let separate = || {
        separate_on_sheet(
            inst,
            &poses,
            &opts.cell_angles,
            opts.range_step_deg,
            seed,
            1,
            stop,
        )
    };
    #[cfg(test)]
    let separate = || match &view.separate {
        Some(hook) => hook(seed, &poses),
        None => separate(),
    };
    let Some(placements) = separate()? else {
        return Ok(Attempt::Miss);
    };
    let (n, sol) = checked(inst, Solution { placements })?;
    Ok(if n == target && !stop.kill() {
        Attempt::Win(sol)
    } else {
        Attempt::Miss
    })
}

fn record(out: &mut Outcome, opts: &Options, start: Instant, phase: &'static str) {
    let ms = start.elapsed().as_millis() as u64;
    if out.trace.last().is_some_and(|e| e.n < out.final_n) {
        out.best_ms = ms;
    }
    out.trace.push(TraceEvent {
        phase,
        n: out.final_n,
        ms,
    });
    if std::env::var("HPFN_DEBUG").as_deref() == Ok("1") {
        eprintln!("{phase} n={} ms={ms}", out.final_n);
    }
    opts.publish(phase, out.final_n);
}

fn fill(
    inst: &Instance,
    opts: &Options,
    start: Instant,
    end: Instant,
    mut views: Vec<View>,
    out: &mut Outcome,
) {
    views.sort_by(|a, b| b.clear_area.total_cmp(&a.clear_area));
    let inst = Arc::new(inst.clone());
    let lanes = opts.threads.saturating_sub(1).max(1);
    let limit = inst.n_max().min(u32::MAX as usize);
    let can_start = || end.saturating_duration_since(Instant::now()) >= Duration::from_secs(1);
    while out.final_n < limit && can_start() && !views.is_empty() {
        let target = out.final_n + 1;
        let shared = Arc::new(views);
        let cancel = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        let mut workers = Vec::new();
        let mut idle = Vec::new();
        let mut turn = 0; // Runs on across passes, so every view gets its share.
        // Keep the same lanes for retries, including the final second.
        // Old rounds hold their LiveLanes slots until their threads exit.
        'round: while Instant::now() < end {
            while out.live_lanes.count() < lanes && can_start() {
                let slot = workers.len();
                let (jobs, queue) = mpsc::channel::<(usize, u64, bool)>();
                workers.push(jobs);
                idle.push(slot);
                let (inst, opts, views) = (inst.clone(), opts.clone(), shared.clone());
                let stop = Stop {
                    end,
                    cancel: cancel.clone(),
                };
                let tx = tx.clone();
                let live = out.live_lanes.0.clone();
                thread::spawn(move || {
                    while let Ok((index, seed, retry)) = queue.recv() {
                        if stop.kill() {
                            break;
                        }
                        let result = std::panic::catch_unwind(|| {
                            attempt(&inst, &opts, &views[index], target, seed, retry, &stop)
                        })
                        .unwrap_or_else(|_| Err("sheet lane panicked".into()));
                        if tx.send((slot, result)).is_err() {
                            break;
                        }
                    }
                    drop(live);
                });
            }
            if workers.is_empty() {
                if !can_start() {
                    break;
                }
                thread::sleep(Duration::from_millis(1));
                continue;
            }
            let count = shared.len().max(workers.len());
            let mut next = 0;
            let mut reached = false;
            for _ in 0..count {
                while next < count && !idle.is_empty() {
                    let slot = idle.pop().unwrap();
                    out.attempts += 1;
                    let job = (turn % shared.len(), out.attempts, turn >= shared.len());
                    if workers[slot].send(job).is_err() {
                        break 'round;
                    }
                    next += 1;
                    turn += 1;
                }
                let Ok((slot, result)) =
                    rx.recv_timeout(end.saturating_duration_since(Instant::now()))
                else {
                    break 'round;
                };
                if Instant::now() >= end {
                    break 'round;
                }
                idle.push(slot);
                match result {
                    Ok(Attempt::NoStart) => {}
                    Ok(Attempt::Miss) => reached = true,
                    Ok(Attempt::Win(sol)) => {
                        out.final_n = target;
                        out.solution = sol;
                        record(out, opts, start, "sheet_fill");
                        break 'round;
                    }
                    Err(e) => {
                        eprintln!("hpfn: sheet fill: {e}");
                        break 'round;
                    }
                }
            }
            if !reached {
                break;
            }
        }
        // A single drain cutoff covers all siblings. Dropping this round's
        // receiver isolates even a checked result returned after cancellation.
        let until = end.min(Instant::now() + Duration::from_millis(250));
        cancel.store(true, Ordering::Release);
        drop(workers);
        drop(tx);
        while let Some(left) = until.checked_duration_since(Instant::now()) {
            if rx.recv_timeout(left).is_err() {
                break;
            }
        }
        if out.final_n != target || !can_start() || target >= limit {
            break;
        }
        // The incumbent is already clear. Avoid rechecking all forbidden
        // geometry on the coordinator thread after a win.
        let mut by_type = vec![Vec::new(); inst.types().len()];
        for p in &out.solution.placements {
            by_type[p.type_idx].push(p.clone());
        }
        views = vec![View {
            #[cfg(test)]
            separate: shared[0].separate.clone(),
            by_type,
            n: target,
            clear_area: inst.set_area() * target as f64,
        }];
    }
}

fn empty(start: Instant, live_lanes: LiveLanes) -> Outcome {
    Outcome {
        solution: Solution::default(),
        shelf_n: 0,
        b_n: 0,
        final_n: 0,
        attempts: 0,
        best_ms: 0,
        trace: vec![TraceEvent {
            phase: "sheet_base",
            n: 0,
            ms: start.elapsed().as_millis() as u64,
        }],
        live_lanes,
    }
}

pub(crate) fn solve(
    inst: &Instance,
    opts: &Options,
    start: Instant,
    budget: Duration,
    live: LiveLanes,
) -> Result<Outcome, String> {
    // Preserve the rectangle solver's shelf-only convention at deadline zero.
    let end = start
        .checked_add(if budget.is_zero() {
            Duration::from_millis(100)
        } else {
            budget
        })
        .ok_or("deadline out of range")?;
    let mut out = empty(start, live);
    opts.publish("sheet_base", 0);
    let mut candidates = Vec::new();
    if inst.n_max() > 0 && Instant::now() < end {
        let layouts = bases(inst, opts, start, budget, end, &out.live_lanes)?;
        candidates = cut(inst, layouts, end, &mut out, views)?;
    }
    out.b_n = out.final_n;
    record(&mut out, opts, start, "sheet_cut");
    record(&mut out, opts, start, "sheet_fill");
    fill(inst, opts, start, end, candidates, &mut out);
    Ok(out)
}
