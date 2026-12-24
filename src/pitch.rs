//! Horizontal interlocking of complete strip cells. Only adjacent cells may
//! interlock. All older cells must clear the new cell's left edge.
use crate::{
    Instance, Placement, Solution,
    engine::StripJob,
    geom::{self, Bounds, Point},
    solve::{PLAN_CAP, extent, plan_table},
};
use std::{
    collections::BTreeMap,
    f64::consts::{PI, TAU},
    time::Instant,
};

pub(crate) fn can_rotate(inst: &Instance, cells: &[Solution]) -> bool {
    !inst.has_limits()
        || cells.iter().flat_map(|cell| &cell.placements).all(|p| {
            let t = &inst.types()[p.type_idx];
            t.radius.is_some() || t.rot.allows(p.theta + PI)
        })
}

pub fn rotate_cell(inst: &Instance, cell: &Solution) -> Solution {
    let (left, right) = extent(inst, cell);
    let mut rotated = cell.clone();
    for p in &mut rotated.placements {
        p.theta = (p.theta + PI).rem_euclid(TAU);
        p.tx = left + right - p.tx;
        p.ty = inst.w - p.ty;
    }
    rotated
}

struct Piece {
    bounds: Bounds,
    center: Point,
    radius: Option<f64>,
    vertices: Vec<Point>,
}

// Match emit's rigid transform on the original f64 shapes. Cache each variant
// with its left edge at zero, translating only nearby pieces during probes.
fn pieces(inst: &Instance, cell: &Solution) -> Vec<Piece> {
    let left = extent(inst, cell).0;
    let mut pieces = Vec::new();
    for p in &cell.placements {
        let t = &inst.types()[p.type_idx];
        let (x, y) = (p.tx - left, p.ty);
        let rot = p.theta.sin_cos();
        let vertices: Vec<_> = t
            .verts
            .iter()
            .map(|&v| {
                let [u, v] = geom::rotate(v, rot);
                [x + u, y + v]
            })
            .collect();
        let bounds = match t.radius {
            Some(r) => Bounds {
                lo: [x - r, y - r],
                hi: [x + r, y + r],
            },
            None => Bounds::of(vertices.iter().copied()),
        };
        pieces.push(Piece {
            bounds,
            center: [x, y],
            radius: t.radius,
            vertices,
        });
    }
    pieces.sort_by(|a, b| a.bounds.lo[0].total_cmp(&b.bounds.lo[0]));
    pieces
}

// A violating pair at distance r rules out all offsets within gap - r
// of this probe. A single such witness suffices, even for concave pieces.
fn blocked_radius(a: &[Piece], b: &[Piece], d: f64, gap: f64, moved: &mut Vec<Point>) -> f64 {
    for q in b {
        let mut bounds = q.bounds;
        bounds.lo[0] += d;
        bounds.hi[0] += d;
        moved.clear();
        let center = [q.center[0] + d, q.center[1]];
        for p in a {
            if p.bounds.lo[0] > bounds.hi[0] + gap {
                break;
            }
            if p.bounds.distance2(bounds) >= gap * gap {
                continue;
            }
            if moved.is_empty() && q.radius.is_none() {
                moved.extend(q.vertices.iter().map(|&[x, y]| [x + d, y]));
            }
            let distance = match (p.radius, q.radius) {
                (Some(r), Some(s)) => geom::circle_distance(p.center, r, center, s),
                (Some(r), None) => geom::circle_polygon_distance(p.center, r, moved),
                (None, Some(s)) => geom::circle_polygon_distance(center, s, &p.vertices),
                (None, None) => geom::polygon_distance(&p.vertices, moved),
            };
            if distance < gap {
                return gap - distance;
            }
        }
    }
    0.
}

fn search(a: &[Piece], b: &[Piece], width: f64, gap: f64, cutoff: Option<Instant>) -> Option<f64> {
    let mut moved = Vec::new();
    let mut blocked = |d| {
        if cutoff.is_some_and(|end| Instant::now() >= end) {
            return None;
        }
        Some(blocked_radius(a, b, d, gap, &mut moved))
    };
    let start = blocked(0.)?;
    if start == 0. {
        return Some(0.);
    }
    let mut hi = width + gap;
    while blocked(hi)? > 0. {
        // Round outward if normalization lost a few ulps of the box gap.
        hi = hi.next_up();
    }
    // Feasibility need not be monotone. Bisect left first, discarding only
    // provably blocked intervals, and keep hi as a feasible incumbent.
    let mut intervals = vec![(start, hi)];
    while let Some((lo, end)) = intervals.pop() {
        if end - lo <= 0.01 || lo >= hi {
            continue;
        }
        let mid = (lo + end) / 2.;
        let radius = blocked(mid)?;
        if radius == 0. {
            hi = mid;
        } else {
            intervals.push((mid + radius, end));
        }
        intervals.push((lo, mid - radius));
    }
    Some(hi)
}

pub fn pitch(inst: &Instance, a: &Solution, b: &Solution, gap: f64) -> f64 {
    let (lo, hi) = extent(inst, a);
    search(&pieces(inst, a), &pieces(inst, b), hi - lo, gap, None).unwrap()
}

pub(crate) fn matrix(
    inst: &Instance,
    cells: &[Solution],
    gap: f64,
    cutoff: Instant,
) -> Option<Vec<Vec<f64>>> {
    let mut shapes = Vec::with_capacity(cells.len());
    for cell in cells {
        if Instant::now() >= cutoff {
            return None;
        }
        shapes.push(pieces(inst, cell));
    }
    shapes
        .iter()
        .map(|a| {
            let width = a.iter().map(|p| p.bounds.hi[0]).fold(0., f64::max);
            shapes
                .iter()
                .map(|b| search(a, b, width, gap, Some(cutoff)))
                .collect()
        })
        .collect()
}

pub fn plan(
    variants: &[(usize, f64)],
    pitches: &[Vec<f64>],
    length: f64,
    limit: usize,
) -> Vec<usize> {
    best_plan(variants, pitches, length, limit).1
}

pub fn exact_plan(
    variants: &[(usize, f64)],
    pitches: &[Vec<f64>],
    target: usize,
) -> Option<Vec<usize>> {
    if target > PLAN_CAP {
        return None;
    }
    let (count, seq) = best_plan(variants, pitches, f64::INFINITY, target);
    (count == target).then_some(seq)
}

#[derive(Clone, Copy, Default)]
struct Frontier {
    left: f64,
    // Farthest right edge plus gap among cells preceding the last one.
    clear: f64,
}

impl Frontier {
    fn append(self, width: f64, pitch: f64, gap: f64) -> Self {
        let clear = self.clear.max(self.left + width + gap);
        let next = self.left + pitch;
        // Pitch certifies one offset, not every larger one (concave shapes).
        // If an older box blocks that offset, clear the entire prefix instead.
        let left = if next >= self.clear { next } else { clear };
        Self { left, clear }
    }
}

fn best_plan(
    variants: &[(usize, f64)],
    pitches: &[Vec<f64>],
    length: f64,
    limit: usize,
) -> (usize, Vec<usize>) {
    if variants.is_empty() {
        return (0, Vec::new());
    }
    let gap = StripJob::default().min_sep;
    let limit = limit.min(PLAN_CAP);
    let stride = variants.len();
    let Some(mut states) = plan_table(limit, stride, (None::<Frontier>, 0usize)) else {
        return (0, Vec::new());
    };
    let (mut count, mut last) = (0, 0);
    for n in 1..=limit {
        let mut shortest = f64::INFINITY;
        for (v, &(k, width)) in variants.iter().enumerate() {
            if k > n || k == 0 {
                continue;
            }
            let mut best = (k == n).then(Frontier::default);
            let mut prev = 0;
            let row = (n - k) * stride;
            for (u, &(prior, _)) in states[row..row + stride].iter().enumerate() {
                let Some(prior) = prior else { continue };
                let next = prior.append(variants[u].1, pitches[u][v], gap);
                if best.is_none_or(|b| (next.left, next.clear) < (b.left, b.clear)) {
                    best = Some(next);
                    prev = u;
                }
            }
            let Some(best) = best else { continue };
            let right = best.left + width;
            if right <= length {
                states[n * stride + v] = (Some(best), prev);
                if right < shortest {
                    shortest = right;
                    count = n;
                    last = v;
                }
            }
        }
    }
    let mut seq = Vec::new();
    if seq.try_reserve_exact(count).is_err() {
        return (0, seq);
    }
    let mut n = count;
    while n > 0 {
        seq.push(last);
        let k = variants[last].0;
        last = states[n * stride + last].1;
        n -= k;
    }
    seq.reverse();
    (count, seq)
}

pub fn tile_pitched(
    inst: &Instance,
    cells: &[Solution],
    seq: &[usize],
    pitches: &[Vec<f64>],
) -> Solution {
    let mut sol = Solution::default();
    let gap = StripJob::default().min_sep;
    let mut frontier = Frontier::default();
    let mut width = 0.;
    let mut next_id = 1;
    for (i, &v) in seq.iter().enumerate() {
        if i > 0 {
            frontier = frontier.append(width, pitches[seq[i - 1]][v], gap);
        }
        let cell = &cells[v];
        let (min, max) = extent(inst, cell);
        width = max - min;
        let mut ids = BTreeMap::new();
        for p in &cell.placements {
            let set_id = *ids.entry(p.set_id).or_insert_with(|| {
                let id = next_id;
                next_id += 1;
                id
            });
            sol.placements.push(Placement {
                tx: (p.tx - min) + frontier.left,
                set_id,
                ..*p
            });
        }
    }
    sol
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        engine::StripJob,
        io::{emit, parse_instance},
        validate::{Mode, validate},
    };

    fn cell(tx: f64, ty: f64) -> Solution {
        Solution {
            placements: vec![Placement {
                type_idx: 0,
                set_id: 1,
                theta: 0.,
                tx,
                ty,
            }],
        }
    }

    fn gap() -> f64 {
        StripJob::default().min_sep
    }

    #[test]
    fn full_matrix_on_forty_set_instance() {
        use crate::{engine::solve_strip, io::read_instance};
        let inst = read_instance("data/train/set_000114.json").unwrap();
        assert_eq!(inst.n_max(), 40);
        let mut cells = Vec::new();
        for n_sets in 1..=8 {
            let job = StripJob {
                n_sets,
                explore_secs: 0.,
                compress_secs: 0.,
                workers: 1,
                ..Default::default()
            };
            let placements = solve_strip(&inst, &job).unwrap().placements;
            let cell = Solution { placements };
            cells.push(rotate_cell(&inst, &cell));
            cells.push(cell);
        }
        let start = std::time::Instant::now();
        let pitches = matrix(
            &inst,
            &cells,
            gap(),
            start + std::time::Duration::from_secs(30),
        )
        .unwrap();
        eprintln!("16 x 16 pitches on one thread: {:?}", start.elapsed());
        assert_eq!(pitches.len(), 16);
        for row in pitches {
            assert_eq!(row.len(), 16);
            assert!(row.iter().all(|d| d.is_finite() && *d > 0.));
        }
    }

    #[test]
    fn rectangles_pay_the_full_gap_regardless_of_origin() {
        let inst = parse_instance(
            r#"{"L":100,"W":20,"pieces":[
                {"id":"r","quantity":1,"vertices":[[2,0],[12,0],[12,5],[2,5]]}
            ]}"#,
        )
        .unwrap();
        let d = pitch(&inst, &cell(-30., 2.), &cell(14., 3.), gap());
        assert!((d - (10. + gap())).abs() < 0.02);
    }

    #[test]
    fn rotated_triangles_share_a_diagonal() {
        let inst = parse_instance(
            r#"{"L":22,"W":20,"pieces":[
                {"id":"t","quantity":1,"vertices":[[0,0],[20,0],[0,20]]}
            ]}"#,
        )
        .unwrap();
        let a = cell(7., 0.);
        let b = rotate_cell(&inst, &a);
        let d = pitch(&inst, &a, &b, gap());
        assert!(d < (20. + gap()) / 2.);
        let expected = gap() * 2_f64.sqrt();
        assert!((expected..=expected + 0.01).contains(&d), "{d}");
        let tiled = tile_pitched(&inst, &[a, b], &[0, 1], &[vec![0., d], vec![]]);
        let report = validate(&inst, &emit(&inst, &tiled), Mode::Strict).unwrap();
        assert_eq!((report.ne, report.n_valid), (0, 2));
    }

    #[test]
    fn half_turn_preserves_height_and_is_an_involution() {
        let inst = parse_instance(
            r#"{"L":100,"W":25,"pieces":[
                {"id":"r","quantity":1,"vertices":[[0,0],[6,0],[6,3],[0,3]]},
                {"id":"c","quantity":1,"radius":2}
            ]}"#,
        )
        .unwrap();
        let mut a = cell(7., 8.);
        a.placements[0].theta = 5.5;
        a.placements.push(Placement {
            type_idx: 1,
            set_id: 1,
            tx: 22.,
            ty: 2.,
            theta: 0.,
        });
        let b = rotate_cell(&inst, &a);
        let p = &b.placements[1];
        assert_eq!((p.tx, p.ty, p.theta), (9., 23., PI));
        assert!(b.placements.iter().all(|p| (0.0..TAU).contains(&p.theta)));
        let report = validate(&inst, &emit(&inst, &b), Mode::Strict).unwrap();
        assert_eq!((report.ne, report.n_valid), (0, 1));
        let back = rotate_cell(&inst, &b);
        for (p, q) in a.placements.iter().zip(back.placements) {
            assert!((p.tx - q.tx).abs() < 1e-9);
            assert!((p.ty - q.ty).abs() < 1e-9);
            assert!((p.theta - q.theta).abs() < 1e-9);
        }
    }

    #[test]
    fn mixed_seams_use_corner_distance_and_renumber_complete_sets() {
        let inst = parse_instance(
            r#"{"L":60,"W":10,"pieces":[
                {"id":"r","quantity":1,"vertices":[[0,0],[6,0],[6,4],[0,4]]},
                {"id":"c","quantity":1,"radius":2}
            ]}"#,
        )
        .unwrap();
        let mut a = cell(0., 0.);
        a.placements[0].set_id = 17;
        a.placements.push(Placement {
            type_idx: 1,
            set_id: 17,
            tx: 10.,
            ty: 6.,
            theta: 0.,
        });
        let expected = 10. + ((2. + gap()).powi(2) - 4.).sqrt();
        for variant in [rotate_cell(&inst, &a), a] {
            let d = pitch(&inst, &variant, &variant, gap());
            assert!((expected..=expected + 0.01).contains(&d), "{d}");
            let tiled = tile_pitched(&inst, &[variant], &[0, 0, 0], &[vec![d]]);
            let ids: Vec<_> = tiled.placements.iter().map(|p| p.set_id).collect();
            assert_eq!(ids, [1, 1, 2, 2, 3, 3]);
            let report = validate(&inst, &emit(&inst, &tiled), Mode::Strict).unwrap();
            assert_eq!((report.ne, report.n_valid), (0, 3));
        }
    }

    #[test]
    fn circles_find_the_first_opening_before_a_second_collision() {
        let inst =
            parse_instance(r#"{"L":50,"W":10,"pieces":[{"id":"c","quantity":1,"radius":2}]}"#)
                .unwrap();
        let mut a = cell(2., 3.);
        a.placements.push(Placement {
            set_id: 2,
            tx: 14.,
            ..a.placements[0]
        });
        // At the midpoint of the full range the second disk blocks the moving disk.
        let d = pitch(&inst, &a, &cell(8., 3.), gap());
        let expected = 4. + gap();
        assert!((expected..=expected + 0.01).contains(&d), "{d}");
    }

    #[test]
    fn zero_pitch_rectangles_separate_all_six_sets_before_repair() {
        let inst = parse_instance(
            r#"{"L":6000,"W":1500,"pieces":[
                {"id":"p","quantity":1,"vertices":[[0,0],[1800,0],[1800,600],[0,600]]}
            ]}"#,
        )
        .unwrap();
        let a = cell(0., 0.);
        let cells = [a.clone(), rotate_cell(&inst, &a)];
        let variants = [(1, 1800.); 2];
        assert!(matrix(&inst, &cells, gap(), Instant::now()).is_none());
        let end = Instant::now() + std::time::Duration::from_secs(2);
        let pitches = matrix(&inst, &cells, gap(), end).unwrap();
        assert_eq!((pitches[0][1], pitches[1][0]), (0., 0.));
        for seq in [
            plan(&variants, &pitches, inst.l, inst.n_max()),
            exact_plan(&variants, &pitches, 6).unwrap(),
        ] {
            let tiled = tile_pitched(&inst, &cells, &seq, &pitches);
            let report = validate(&inst, &emit(&inst, &tiled), Mode::Strict).unwrap();
            assert_eq!((seq.len(), report.n_valid, report.ne), (6, 6, 0));
        }
    }

    #[test]
    fn overlapping_nonadjacent_boxes_require_a_new_column() {
        let variants = [(1, 10.), (1, 10.)];
        let pitches = [vec![11., 3.], vec![4., 11.]];
        // The old A, B, A prefix put two A copies only 7 mm apart.
        assert_eq!(plan(&variants, &pitches, 20., 8), [0, 1]);
    }

    #[test]
    fn directed_pitches_alternate_and_respect_exact_capacity() {
        // A repeated variant at 6 + 7 clears its earlier 10 mm box.
        let variants = [(1, 10.), (1, 10.)];
        let pitches = [vec![11.01, 6.], vec![7., 11.01]];
        assert_eq!(plan(&variants, &pitches, 29., 8), [0, 1, 0, 1]);
        assert_eq!(plan(&variants, &pitches, 28.999, 8).len(), 3);
        assert_eq!(plan(&variants, &pitches, 20., 2), [0, 1]);
        assert!(plan(&variants, &pitches, 9., 8).is_empty());
    }

    #[test]
    fn exact_count_includes_the_last_width_and_skips_unreachable_counts() {
        let variants = [(2, 8.), (4, 15.)];
        let pitches = [vec![6., 9.], vec![14., 16.]];
        assert_eq!(exact_plan(&variants, &pitches, 3), None);
        assert_eq!(exact_plan(&variants, &pitches, 4), Some(vec![0, 0]));
        assert_eq!(exact_plan(&variants, &pitches, 0), Some(vec![]));
    }
}
