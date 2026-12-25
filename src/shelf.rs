use crate::{
    Instance, PieceType, Placement, Solution,
    geom::{Bounds, convex_hull, edges, rotate},
    types::Rot,
};
use std::{
    f64::consts::{FRAC_PI_2, TAU},
    time::Instant,
};

struct Rectangle {
    type_idx: usize,
    theta: f64,
    bounds: Bounds,
}

fn rectangle(inst: &Instance, type_idx: usize, p: &PieceType) -> Option<Rectangle> {
    let fits = |b: Bounds| {
        let [x, y] = b.size();
        x + inst.gap <= inst.l && y + inst.gap <= inst.w
    };
    let mut theta = 0.;
    let mut bounds = if let Some(r) = p.radius {
        Bounds {
            lo: [-r, -r],
            hi: [r, r],
        }
    } else {
        let hull = convex_hull(&p.verts);
        let at = |angle: f64| {
            let rot = angle.sin_cos();
            Bounds::of(hull.iter().map(|&v| rotate(v, rot)))
        };
        let area = |b: Bounds| {
            let [x, y] = b.size();
            x * y
        };
        if p.rot != Rot::Free {
            let ends;
            let (candidates, align) = match &p.rot {
                Rot::List(values) => (values.as_slice(), &[][..]),
                Rot::Range { min, max } => {
                    ends = [*min, *max, 0.];
                    let n = if p.rot.allows(0.) { 3 } else { 2 };
                    (&ends[..n], hull.as_slice())
                }
                Rot::Free => unreachable!(),
            };
            // Keep the original candidates first so they win equal-area ties.
            let aligned = edges(align)
                .flat_map(|(a, b)| {
                    let angle = -(b[1] - a[1]).atan2(b[0] - a[0]);
                    (0..4).map(move |k| (angle + f64::from(k) * FRAC_PI_2).rem_euclid(TAU))
                })
                .filter_map(|theta| p.rot.snap(theta));
            return candidates
                .iter()
                .map(|a| (a % 360.).to_radians())
                .chain(aligned)
                .map(|theta| Rectangle {
                    type_idx,
                    theta,
                    bounds: at(theta),
                })
                .filter(|r| fits(r.bounds))
                .min_by(|a, b| area(a.bounds).total_cmp(&area(b.bounds)));
        }
        let (angle, b) = edges(&hull)
            .map(|(a, b)| {
                let angle = -(b[1] - a[1]).atan2(b[0] - a[0]);
                (angle, at(angle))
            })
            .min_by(|a, b| area(a.1).total_cmp(&area(b.1)))?;
        let [x, y] = b.size();
        theta = (if x < y { angle + FRAC_PI_2 } else { angle }).rem_euclid(TAU);
        at(theta)
    };
    if !fits(bounds) {
        theta = (theta + FRAC_PI_2).rem_euclid(TAU);
        if p.radius.is_none() {
            let rot = theta.sin_cos();
            bounds = Bounds::of(p.verts.iter().map(|&v| rotate(v, rot)));
        }
        if !fits(bounds) {
            return None;
        }
    }
    Some(Rectangle {
        type_idx,
        theta,
        bounds,
    })
}

struct Column {
    x: f64,
    next_y: f64,
}

fn pack(inst: &Instance, rects: &[Rectangle], n: u32, pad: f64) -> Option<Solution> {
    let mut columns: Vec<Column> = Vec::new();
    let mut placements = Vec::new();
    let mut next_x = 0.;
    for r in rects {
        let [width, height] = r.bounds.size();
        for set_id in 1..=n {
            for _ in 0..inst.types()[r.type_idx].qty {
                let col = match columns.iter_mut().find(|c| c.next_y + height <= inst.w) {
                    Some(col) => col,
                    None => {
                        if next_x + width > inst.l {
                            return None;
                        }
                        columns.push(Column {
                            x: next_x,
                            next_y: 0.,
                        });
                        next_x += width + pad;
                        columns.last_mut()?
                    }
                };
                placements.push(Placement {
                    set_id,
                    type_idx: r.type_idx,
                    theta: r.theta,
                    tx: col.x - r.bounds.lo[0],
                    ty: col.next_y - r.bounds.lo[1],
                });
                col.next_y += height + pad;
            }
        }
    }
    Some(Solution { placements })
}

/// Returns an empty solution for a sheet outline or holes.
pub fn solve(inst: &Instance) -> Solution {
    solve_until(inst, None)
}

/// Returns an empty solution for a sheet outline or holes.
pub fn solve_until(inst: &Instance, deadline: Option<Instant>) -> Solution {
    if inst.sheet().is_some() {
        return Solution::default();
    }
    let pad = inst.gap + 0.001;
    let mut rects = Vec::new();
    for (idx, p) in inst.types().iter().enumerate() {
        let Some(r) = rectangle(inst, idx, p) else {
            return Solution::default();
        };
        rects.push(r);
    }
    // In column-oriented FFDH the shelf height is along x. Sorting this
    // dimension first fixes each column's width at its first piece.
    rects.sort_by(|a, b| b.bounds.size()[0].total_cmp(&a.bounds.size()[0]));
    let upper = inst.n_max().min(u32::MAX as usize) as u32;
    for n in (1..=upper).rev() {
        if deadline.is_some_and(|t| Instant::now() >= t) {
            break;
        }
        if let Some(sol) = pack(inst, &rects, n, pad) {
            return sol;
        }
    }
    Solution::default()
}
