use crate::{
    Instance, Solution,
    geom::{self, Bounds, Point},
    io::emit,
    sheet::{Shape, crossing},
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};

#[derive(Debug, Clone, Copy, clap::ValueEnum)]
pub enum Mode {
    Checker,
    Strict,
}

#[derive(Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Clone, Copy)]
#[serde(rename_all = "snake_case")]
pub enum Violation {
    Incomplete,
    Rigid,
    Rotation,
    OutOfSheet,
    Gap(u32),
}

#[derive(Debug, Serialize)]
pub struct Report {
    pub n_total: usize,
    pub n_valid: usize,
    pub ne: usize,
    pub wa: f64,
    /// Infinity if fewer than two shapes could be checked (null in JSON).
    pub min_gap: f64,
    pub violations: BTreeMap<u32, BTreeSet<Violation>>,
}

#[derive(Deserialize)]
struct Submission {
    placements: Vec<Submitted>,
}
#[derive(Deserialize)]
struct Submitted {
    set_id: u32,
    piece_id: String,
    vertices: Option<Vec<Point>>,
    center: Option<Point>,
}

impl Shape {
    fn bounds(&self) -> Bounds {
        match self {
            Self::Polygon(p) => Bounds::of(p.iter().copied()),
            Self::Circle([x, y], r) => Bounds {
                lo: [x - r, y - r],
                hi: [x + r, y + r],
            },
        }
    }
    fn distance(&self, b: &Self) -> f64 {
        use Shape::*;
        match (self, b) {
            (Polygon(p), Polygon(q)) => geom::polygon_distance(p, q),
            (Polygon(p), Circle(c, r)) | (Circle(c, r), Polygon(p)) => {
                geom::circle_polygon_distance(*c, *r, p)
            }
            (Circle(c, r), Circle(d, s)) => geom::circle_distance(*c, *r, *d, *s),
        }
    }
}

fn deep(p: Point, poly: &[Point], border: f64) -> bool {
    geom::contains(poly, p)
        && geom::edges(poly).all(|(a, b)| geom::point_segment2(p, a, b) > border * border)
}

fn along(a: Point, b: Point, t: f64) -> Point {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
}

// A horizontal cut between consecutive vertex heights has no vertex
// ambiguities. Its first two crossings bound an open interior interval.
fn interior(poly: &[Point]) -> Option<Point> {
    // Use the widest slab so nearly horizontal fitted edges cannot
    // round the scanline onto an extreme vertex.
    let mut ys: Vec<_> = poly.iter().map(|p| p[1]).collect();
    ys.sort_unstable_by(f64::total_cmp);
    let slab = ys
        .windows(2)
        .max_by(|a, b| (a[1] - a[0]).total_cmp(&(b[1] - b[0])))?;
    let y = slab[0].midpoint(slab[1]);
    let mut xs: Vec<_> = geom::edges(poly)
        .filter(|(a, b)| (a[1] > y) != (b[1] > y))
        .map(|(a, b)| along(a, b, (y - a[1]) / (b[1] - a[1]))[0])
        .collect();
    xs.sort_unstable_by(f64::total_cmp);
    xs.chunks_exact(2).find_map(|pair| {
        let x = pair[0].midpoint(pair[1]);
        (pair[0] < x && x < pair[1]).then_some([x, y])
    })
}

fn split_edge(a: Point, b: Point, other: &[Point], border: f64, cuts: &mut Vec<f64>) {
    let ab = geom::sub(b, a);
    let len2 = geom::dot(ab, ab);
    for (c, d) in geom::edges(other) {
        if let Some(t) = crossing(a, b, c, d) {
            cuts.push(t);
        }
        if len2 > 0. && geom::point_segment2(c, a, b) <= border * border {
            cuts.push((geom::dot(geom::sub(c, a), ab) / len2).clamp(0., 1.));
        }
    }
}

fn samples(a: Point, b: Point, cuts: &mut Vec<f64>, test: &impl Fn(Point) -> bool) -> bool {
    cuts.extend([0., 1.]);
    cuts.sort_unstable_by(f64::total_cmp);
    cuts.dedup();
    test(a)
        || cuts
            .windows(2)
            .any(|w| test(along(a, b, w[0].midpoint(w[1]))) || test(along(a, b, w[1])))
}

fn boundary_hit(p: &[Point], q: &[Point], border: f64, test: impl Fn(Point) -> bool) -> bool {
    let mut cuts = Vec::new();
    geom::edges(p).any(|(a, b)| {
        cuts.clear();
        split_edge(a, b, q, border, &mut cuts);
        samples(a, b, &mut cuts, &test)
    })
}

impl Shape {
    fn covers(&self, p: Point) -> bool {
        match self {
            Self::Polygon(v) => geom::contains(v, p),
            Self::Circle([x, y], r) => (p[0] - x).hypot(p[1] - y) <= *r,
        }
    }

    fn enters(&self, forbidden: &Self, border: f64) -> bool {
        use Shape::*;
        let q = match forbidden {
            Circle(c, r) => {
                // Depth in a disk is maximized at the nearest point of the piece.
                let distance = match self {
                    Circle(d, s) => ((c[0] - d[0]).hypot(c[1] - d[1]) - s).max(0.),
                    Polygon(p) => geom::circle_polygon_distance(*c, 0., p),
                };
                return r - distance > border;
            }
            Polygon(q) => q,
        };
        let witness = |p| self.covers(p) && deep(p, q, border);
        match self {
            Circle(c, r) => {
                if geom::circle_polygon_distance(*c, *r, q) > 0. {
                    return false;
                }
                if deep(*c, q, border) {
                    return true;
                }
            }
            Polygon(p) => {
                if interior(p).is_some_and(|x| deep(x, q, border))
                    || boundary_hit(p, q, border, |x| deep(x, q, border))
                {
                    return true;
                }
                // Split both ways, including projected vertices on collinear
                // runs. A covered hole vertex is a candidate, but the depth
                // must be measured into the hole, even for a very thin hole.
                if boundary_hit(q, p, border, |[x, y]| {
                    let d = 2. * border;
                    geom::contains(p, [x, y])
                        && [[x - d, y], [x + d, y], [x, y - d], [x, y + d]]
                            .into_iter()
                            .any(witness)
                }) {
                    return true;
                }
            }
        }
        interior(q).is_some_and(witness) || self.offset_hit(q, border)
    }

    // Crossings and midpoints alone need not find a deep point in a
    // concavity. Thicken the forbidden boundary by an axis-aligned square
    // of half-width 2b. Its union boundary is between 2b and sqrt(8)b
    // from the polygon boundary. From a point at depth >= 4b, follow a
    // path in the piece to its tested interior point. Unless that point
    // already proves overlap, the path first hits an exposed strip edge
    // inside the polygon. Split there at strip and piece crossings: each
    // exposed subsegment stays exposed and membership is constant between
    // cuts. Test endpoints too. For a disk use the closest point on each
    // subsegment. Every rejection has a witness in the piece deeper than b.
    fn offset_hit(&self, q: &[Point], border: f64) -> bool {
        let d = 2. * border;
        let bounds = self.bounds();
        let mut strips = Vec::new();
        for (a, b) in geom::edges(q) {
            if bounds.distance2(Bounds::of([a, b])) > 2. * d * d {
                continue;
            }
            let corners = [a, b].map(|[x, y]| {
                [
                    [x - d, y - d],
                    [x + d, y - d],
                    [x + d, y + d],
                    [x - d, y + d],
                ]
            });
            let hull = geom::convex_hull(corners.as_flattened());
            strips.extend(
                geom::edges(&hull).filter(|&(c, e)| bounds.distance2(Bounds::of([c, e])) == 0.),
            );
        }
        let mut cuts = Vec::new();
        for &(a, b) in &strips {
            cuts.clear();
            let ab = Bounds::of([a, b]);
            for &(c, d) in &strips {
                if ab.distance2(Bounds::of([c, d])) == 0.
                    && let Some(t) = crossing(a, b, c, d)
                {
                    cuts.push(t);
                }
            }
            match self {
                Self::Polygon(p) => split_edge(a, b, p, border, &mut cuts),
                Self::Circle(c, _) => {
                    let dir = geom::sub(b, a);
                    cuts.push(
                        (geom::dot(geom::sub(*c, a), dir) / geom::dot(dir, dir)).clamp(0., 1.),
                    );
                }
            }
            if samples(a, b, &mut cuts, &|x| self.covers(x) && deep(x, q, border)) {
                return true;
            }
        }
        false
    }
}

struct Item {
    id: u32,
    shape: Shape,
    bounds: Bounds,
}

// Sweep by left edge. Stop only when every later box is too far away to
// improve the global minimum or add a conflict, even on sparse sheets.
fn gaps(
    items: &mut [Item],
    threshold: f64,
    violations: &mut BTreeMap<u32, BTreeSet<Violation>>,
) -> f64 {
    items.sort_unstable_by(|a, b| a.bounds.lo[0].total_cmp(&b.bounds.lo[0]));
    let mut best = f64::INFINITY;
    for (i, a) in items.iter().enumerate() {
        for b in &items[i + 1..] {
            let limit = threshold.max(best);
            if b.bounds.lo[0] - a.bounds.hi[0] > limit {
                break;
            }
            if a.bounds.distance2(b.bounds) > limit * limit {
                continue;
            }
            let d = a.shape.distance(&b.shape);
            best = best.min(d);
            if d < threshold {
                violations
                    .entry(a.id)
                    .or_default()
                    .insert(Violation::Gap(b.id));
                violations
                    .entry(b.id)
                    .or_default()
                    .insert(Violation::Gap(a.id));
            }
        }
    }
    best
}

pub fn validate(inst: &Instance, text: &str, mode: Mode) -> Result<Report, String> {
    // Specialize the unrestricted loop so it never checks a pose's rotation.
    if inst.has_limits() {
        validate_inner::<true>(inst, text, mode)
    } else {
        validate_inner::<false>(inst, text, mode)
    }
}

fn validate_inner<const LIMITED: bool>(
    inst: &Instance,
    text: &str,
    mode: Mode,
) -> Result<Report, String> {
    let output: Submission = serde_json::from_str(text).map_err(|e| format!("output JSON: {e}"))?;
    let (rigid_eps, border, threshold) = match mode {
        Mode::Checker => (1e-6, 1e-6, inst.gap - 1e-6),
        Mode::Strict => (1e-7, 1e-9, inst.gap + 1e-5),
    };
    let ids: HashMap<_, _> = inst
        .types()
        .iter()
        .enumerate()
        .map(|(i, t)| (t.id.as_str(), i))
        .collect();
    let mut counts = BTreeMap::new();
    let mut violations: BTreeMap<u32, BTreeSet<Violation>> = BTreeMap::new();
    let mut items = Vec::with_capacity(output.placements.len());
    for p in output.placements {
        let id = p.set_id;
        let count = counts
            .entry(id)
            .or_insert_with(|| vec![0usize; inst.types().len()]);
        let Some(&index) = ids.get(p.piece_id.as_str()) else {
            violations
                .entry(id)
                .or_default()
                .insert(Violation::Incomplete);
            continue;
        };
        count[index] += 1;
        let t = &inst.types()[index];
        let shape = match (t.radius, p.center, p.vertices) {
            (Some(r), Some(c), None) => Shape::Circle(c, r),
            (None, None, Some(q)) => {
                let Some(fit) = geom::fit(&t.verts, &q).filter(|f| f.deviation <= rigid_eps) else {
                    violations.entry(id).or_default().insert(Violation::Rigid);
                    continue;
                };
                if LIMITED && !t.rot.allows(fit.theta) {
                    violations
                        .entry(id)
                        .or_default()
                        .insert(Violation::Rotation);
                }
                Shape::Polygon(fit.fitted)
            }
            _ => {
                violations.entry(id).or_default().insert(Violation::Rigid);
                continue;
            }
        };
        let bounds = shape.bounds();
        if bounds.lo[0] < -border
            || bounds.lo[1] < -border
            || bounds.hi[0] > inst.l + border
            || bounds.hi[1] > inst.w + border
            || inst.sheet().is_some_and(|sheet| {
                sheet
                    .forbidden()
                    .iter()
                    .any(|f| bounds.distance2(f.bounds()) == 0. && shape.enters(f, border))
            })
        {
            violations
                .entry(id)
                .or_default()
                .insert(Violation::OutOfSheet);
        }
        items.push(Item { id, shape, bounds });
    }
    let n_total = counts.len();
    for (id, count) in counts {
        if count
            .iter()
            .zip(inst.types())
            .any(|(&n, t)| n != t.qty as usize)
        {
            violations
                .entry(id)
                .or_default()
                .insert(Violation::Incomplete);
        }
    }
    let min_gap = gaps(&mut items, threshold, &mut violations);
    let ne = violations.len();
    let n_valid = n_total - ne;
    let wa = inst.usable_area() - n_valid as f64 * inst.set_area();
    Ok(Report {
        n_total,
        n_valid,
        ne,
        wa,
        min_gap,
        violations,
    })
}

type Graph = BTreeMap<u32, BTreeSet<u32>>;

// Include the smallest remaining ID first for deterministic ties. Including
// it rules out all its neighbors. Even taking every remaining vertex must
// beat the incumbent for the other branch to be worth exploring.
fn independent_set(edges: &[u32], remaining: u32, kept: u32, best: &mut u32) {
    if kept.count_ones() + remaining.count_ones() <= best.count_ones() {
        return;
    }
    if remaining == 0 {
        *best = kept;
        return;
    }
    let i = remaining.trailing_zeros() as usize;
    let bit = 1 << i;
    let rest = remaining ^ bit;
    independent_set(edges, rest & !edges[i], kept | bit, best);
    independent_set(edges, rest, kept, best);
}

fn resolve_conflicts(mut graph: Graph, live: &mut BTreeSet<u32>) {
    while let Some(&root) = graph.keys().next() {
        let mut pending = vec![root];
        let mut component = Graph::new();
        while let Some(id) = pending.pop() {
            if let Some(neighbors) = graph.remove(&id) {
                pending.extend(neighbors.iter().copied());
                component.insert(id, neighbors);
            }
        }
        if component.len() <= 20 {
            let ids: Vec<_> = component.keys().copied().collect();
            let edges: Vec<_> = component
                .values()
                .map(|neighbors| {
                    neighbors
                        .iter()
                        .fold(0, |mask, id| mask | (1 << ids.binary_search(id).unwrap()))
                })
                .collect();
            let mut best = 0;
            independent_set(&edges, (1 << ids.len()) - 1, 0, &mut best);
            for (i, id) in ids.iter().enumerate() {
                if best & (1 << i) == 0 {
                    live.remove(id);
                }
            }
        } else {
            // Keep the original highest-degree, largest-ID rule for large components.
            while let Some((_, id)) = component
                .iter()
                .filter(|(_, s)| !s.is_empty())
                .map(|(&id, s)| (s.len(), id))
                .max()
            {
                live.remove(&id);
                for other in component.remove(&id).unwrap() {
                    component.get_mut(&other).unwrap().remove(&id);
                }
            }
        }
    }
}

/// Remove unconditional failures before resolving the live conflict graph.
/// Re-emit after renumbering to certify the result.
pub fn repair(inst: &Instance, sol: &Solution, mode: Mode) -> Result<Solution, String> {
    let report = validate(inst, &emit(inst, sol), mode)?;
    let mut live: BTreeSet<_> = sol.placements.iter().map(|p| p.set_id).collect();
    for (&id, reasons) in &report.violations {
        if reasons
            .iter()
            .any(|v| !matches!(v, Violation::Gap(other) if *other != id))
        {
            live.remove(&id);
        }
    }
    let mut graph = BTreeMap::new();
    for (&id, reasons) in &report.violations {
        if live.contains(&id) {
            let neighbors: BTreeSet<_> = reasons
                .iter()
                .filter_map(|v| match v {
                    Violation::Gap(other) if live.contains(other) => Some(*other),
                    _ => None,
                })
                .collect();
            graph.insert(id, neighbors);
        }
    }
    resolve_conflicts(graph, &mut live);
    let ids: BTreeMap<_, _> = live.into_iter().zip(1u32..).collect();
    let placements = sol
        .placements
        .iter()
        .filter_map(|p| {
            let mut copy = p.clone();
            copy.set_id = *ids.get(&p.set_id)?;
            Some(copy)
        })
        .collect();
    let fixed = Solution { placements };
    let checked = validate(inst, &emit(inst, &fixed), mode)?;
    if checked.ne != 0 {
        return Err(format!("repair left {} invalid sets", checked.ne));
    }
    Ok(fixed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Placement, io::parse_instance};

    fn circles(xs: &[(u32, f64)]) -> (Instance, Solution) {
        let inst =
            parse_instance(r#"{"L":100,"W":10,"pieces":[{"id":"p","quantity":1,"radius":1}]}"#)
                .unwrap();
        let placements = xs
            .iter()
            .map(|&(set_id, tx)| Placement {
                type_idx: 0,
                set_id,
                tx,
                ty: 2.,
                theta: 0.,
            })
            .collect();
        (inst, Solution { placements })
    }

    #[test]
    fn minimum_across_distant_buckets() {
        let (inst, sol) = circles(&[(1, 1.9), (2, 6.1), (3, 20.5), (4, 25.5)]);
        for mode in [Mode::Checker, Mode::Strict] {
            let r = validate(&inst, &emit(&inst, &sol), mode).unwrap();
            assert!((r.min_gap - 2.2).abs() < 1e-10, "{r:?}");
            assert_eq!(r.ne, 0);
        }
    }

    #[test]
    fn repair_keeps_three_on_five_vertex_path() {
        let (inst, sol) = circles(&[(1, 2.), (2, 4.), (5, 6.), (3, 8.), (4, 10.)]);
        let fixed = repair(&inst, &sol, Mode::Strict).unwrap();
        let xs: Vec<_> = fixed.placements.iter().map(|p| p.tx).collect();
        assert_eq!(xs, [2., 6., 10.]);
    }

    #[test]
    fn forced_drops_cannot_eliminate_valid_neighbors() {
        // Set 1 is outside, set 3 has excess copies, and both conflict with set 2.
        let (inst, sol) = circles(&[(1, 0.9), (2, 3.), (3, 5.), (3, 9.)]);
        let fixed = repair(&inst, &sol, Mode::Strict).unwrap();
        assert_eq!(fixed.placements.len(), 1);
        assert_eq!(fixed.placements[0].tx, 3.);
    }

    #[test]
    fn small_graphs_match_brute_force() {
        use rand::{RngExt, SeedableRng, rngs::Xoshiro256PlusPlus};
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
        for n in 1..=10u32 {
            for _ in 0..40 {
                let mut graph: BTreeMap<_, BTreeSet<_>> =
                    (0..n).map(|i| (i, BTreeSet::new())).collect();
                let mut edges = vec![];
                for i in 0..n {
                    for j in 0..i {
                        if rng.random_bool(0.4) {
                            graph.get_mut(&i).unwrap().insert(j);
                            graph.get_mut(&j).unwrap().insert(i);
                            edges.push((i, j));
                        }
                    }
                }
                let mut live = (0..n).collect();
                resolve_conflicts(graph, &mut live);
                assert!(
                    edges
                        .iter()
                        .all(|(i, j)| !live.contains(i) || !live.contains(j))
                );
                let best = (0..1u32 << n)
                    .filter(|mask| {
                        edges
                            .iter()
                            .all(|&(i, j)| mask & (1 << i) == 0 || mask & (1 << j) == 0)
                    })
                    .map(u32::count_ones)
                    .max()
                    .unwrap();
                assert_eq!(live.len(), best as usize, "{edges:?}");
            }
        }
    }

    #[test]
    fn exact_limit_is_per_component_and_large_ties_drop_largest_id() {
        // A 21-clique leaves its smallest ID. The separate path still needs exact repair.
        let mut xs = vec![(1, 2.), (2, 4.), (5, 6.), (3, 8.), (4, 10.)];
        xs.extend((10..31).map(|id| (id, 20. + f64::from(id) / 100.)));
        let (inst, sol) = circles(&xs);
        let fixed = repair(&inst, &sol, Mode::Strict).unwrap();
        let xs: Vec<_> = fixed.placements.iter().map(|p| p.tx).collect();
        assert_eq!(xs, [2., 6., 10., 20.1]);
    }
}
