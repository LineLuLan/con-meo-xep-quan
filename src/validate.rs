use crate::{
    Instance, Solution,
    geom::{self, Bounds, Point},
    io::emit,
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

enum Shape {
    Polygon(Vec<Point>),
    Circle(Point, f64),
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
    let wa = inst.l * inst.w - n_valid as f64 * inst.set_area();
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
