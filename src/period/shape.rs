//! Centroid poses and real outlines for the repeating-cell search.
use crate::{
    Instance, Placement, Solution,
    geom::{self, Bounds, Point, rotate},
};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

/// Position of a piece: its area centroid and its rotation.
#[derive(Clone, Copy, Debug)]
pub struct Pose {
    pub x: f64,
    pub y: f64,
    pub a: f64,
    /// Sine and cosine of `a`.
    pub rot: (f64, f64),
}

impl Pose {
    pub fn new(x: f64, y: f64, a: f64) -> Self {
        let a = a.rem_euclid(TAU);
        Self {
            x,
            y,
            a,
            rot: a.sin_cos(),
        }
    }
}

/// Minimum bounding rectangle. Rotating the piece by `angle` puts its long
/// side `w` on the x axis.
#[derive(Clone, Copy, Debug)]
pub struct Mbr {
    pub angle: f64,
    pub w: f64,
    pub h: f64,
}
pub struct Shape {
    pub area: f64,
    centroid: Point,
    pub verts: Vec<Point>,
    pub disk: Option<f64>,
    pub mbr: Mbr,
}

fn centroid(v: &[Point]) -> (f64, Point) {
    // Work relative to the first vertex to keep digits on shifted input.
    let o = v[0];
    let (mut double, mut c) = (0., [0.; 2]);
    for (a, b) in geom::edges(v) {
        let (a, b) = (geom::sub(a, o), geom::sub(b, o));
        let cross = geom::cross(a, b);
        double += cross;
        c[0] += (a[0] + b[0]) * cross;
        c[1] += (a[1] + b[1]) * cross;
    }
    let k = 1. / (3. * double);
    (0.5 * double.abs(), [o[0] + c[0] * k, o[1] + c[1] * k])
}

fn mbr(hull: &[Point]) -> Mbr {
    let mut best: Option<(f64, Mbr)> = None;
    for (a, b) in geom::edges(hull) {
        let mut angle = -(b[1] - a[1]).atan2(b[0] - a[0]);
        let mut box_ = Bounds::of(hull.iter().map(|&p| rotate(p, angle.sin_cos())));
        let [mut w, mut h] = box_.size();
        if best.as_ref().is_some_and(|(area, _)| w * h >= *area) {
            continue;
        }
        if h > w {
            angle += FRAC_PI_2;
            box_ = Bounds::of(hull.iter().map(|&p| rotate(p, angle.sin_cos())));
            [w, h] = box_.size();
        }
        best = Some((w * h, Mbr { angle, w, h }));
    }
    best.expect("a hull has edges").1
}

impl Shape {
    pub fn placement(&self, type_idx: usize, set_id: u32, pose: &Pose) -> Placement {
        let c = rotate(self.centroid, pose.rot);
        Placement {
            type_idx,
            set_id,
            theta: pose.a,
            tx: pose.x - c[0],
            ty: pose.y - c[1],
        }
    }
}

pub fn prepare(inst: &Instance) -> Vec<Shape> {
    inst.types()
        .iter()
        .map(|piece| {
            if let Some(r) = piece.radius {
                return Shape {
                    area: PI * r * r,
                    centroid: [0.; 2],
                    verts: Vec::new(),
                    disk: Some(r),
                    mbr: Mbr {
                        angle: 0.,
                        w: 2. * r,
                        h: 2. * r,
                    },
                };
            }
            let (area, centroid) = centroid(&piece.verts);
            let verts: Vec<_> = piece
                .verts
                .iter()
                .map(|&v| geom::sub(v, centroid))
                .collect();
            Shape {
                area,
                centroid,
                mbr: mbr(&geom::convex_hull(&verts)),
                verts,
                disk: None,
            }
        })
        .collect()
}

/// Give the copies of each type to sets 1, 2, ... in turn.
pub fn number(inst: &Instance, shapes: &[Shape], placed: &[(usize, Pose)]) -> Solution {
    let mut used = vec![0; shapes.len()];
    let placements = placed
        .iter()
        .map(|(t, pose)| {
            let set = used[*t] / inst.types()[*t].qty + 1;
            used[*t] += 1;
            shapes[*t].placement(*t, set, pose)
        })
        .collect();
    Solution { placements }
}

/// A placed outline in sheet coordinates for exact checks.
#[derive(Clone, Debug)]
pub struct Outline {
    pub bounds: Bounds,
    pub center: Point,
    pub disk: Option<f64>,
    pub verts: Vec<Point>,
}

impl Default for Outline {
    fn default() -> Self {
        Self {
            bounds: Bounds {
                lo: [0.; 2],
                hi: [0.; 2],
            },
            center: [0.; 2],
            disk: None,
            verts: Vec::new(),
        }
    }
}

impl Outline {
    pub fn new(shape: &Shape, pose: &Pose) -> Self {
        let mut o = Self::default();
        o.set(shape, pose);
        o
    }

    /// Reuse the buffer: builders move one candidate many times.
    pub fn set(&mut self, shape: &Shape, pose: &Pose) {
        self.center = [pose.x, pose.y];
        self.disk = shape.disk;
        self.verts.clear();
        self.verts.extend(shape.verts.iter().map(|&v| {
            let [x, y] = rotate(v, pose.rot);
            [x + pose.x, y + pose.y]
        }));
        self.bounds = match shape.disk {
            Some(r) => Bounds {
                lo: [pose.x - r, pose.y - r],
                hi: [pose.x + r, pose.y + r],
            },
            None => Bounds::of(self.verts.iter().copied()),
        };
    }

    /// Exact test on the real edges: is the clearance at least `gap`?
    pub fn apart(&self, b: &Self, gap: f64) -> bool {
        let g2 = gap * gap;
        if self.bounds.distance2(b.bounds) >= g2 {
            return true;
        }
        match (self.disk, b.disk) {
            (Some(r), Some(s)) => geom::circle_distance(self.center, r, b.center, s) >= gap,
            (Some(r), None) => geom::circle_polygon_distance(self.center, r, &b.verts) >= gap,
            (None, Some(s)) => geom::circle_polygon_distance(b.center, s, &self.verts) >= gap,
            (None, None) => {
                for (p, q) in geom::edges(&self.verts) {
                    let e = Bounds::of([p, q]);
                    if e.distance2(b.bounds) >= g2 {
                        continue;
                    }
                    for (u, v) in geom::edges(&b.verts) {
                        if u[0].max(v[0]) + gap <= e.lo[0]
                            || u[0].min(v[0]) >= e.hi[0] + gap
                            || u[1].max(v[1]) + gap <= e.lo[1]
                            || u[1].min(v[1]) >= e.hi[1] + gap
                        {
                            continue;
                        }
                        if geom::segment_distance2(p, q, u, v) < g2 {
                            return false;
                        }
                    }
                }
                !geom::contains(&self.verts, b.verts[0]) && !geom::contains(&b.verts, self.verts[0])
            }
        }
    }
}
