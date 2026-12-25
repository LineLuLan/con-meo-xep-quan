//! Cells that repeat: one set and its half-turned copy fill the height of the
//! sheet and tile the plane along x. A strip cell has two straight ends and
//! loses cloth at every seam. A repeating cell has none, so only the two ends
//! of the sheet are straight, and those are packed once more against the edge.
//!
//! Our team wrote this code in a separate repository. The overlap measure,
//! weights and move order follow the Sparrow paper (arXiv 2509.13329).
//! The idea of repeating a set with its half-turned copy follows another
//! contest team's public README. The implementation is our own.
mod shape;
use crate::{
    Instance, Solution,
    geom::{self, Point},
    types::Rot,
};
use rand::{Rng as _, SeedableRng, rngs::Xoshiro256PlusPlus};
use shape::{Outline, Pose, Shape, number};
use std::{
    f64::consts::{FRAC_PI_2, PI, TAU},
    panic::{RefUnwindSafe, catch_unwind},
    sync::{
        Mutex,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

/// Values per block. The compiler turns loops over a block into vector code.
const LANES: usize = 8;
const FIELD_MM: f64 = 1.6;
const MAX_FIELD_NODES: usize = 50_000_000;
/// Each grid node scans every edge of its type in Field::new.
const MAX_FIELD_EDGE_EVALS: usize = 500_000_000;
/// The hull scan and the pair tables are quadratic. These keep a type under
/// some milliseconds and an end under 72 MB per thread.
const MAX_CORNERS: usize = 1000;
const MAX_END_PIECES: usize = 1500;
/// A larger sheet or a longer angle list goes to the tiles. Pieces reach at most
/// half of the length, so this also bounds the rim samples.
const MAX_SHEET_MM: f64 = 20_000.;
const MAX_ANGLES: usize = 720;
const NODE_MM: f32 = 1.2;
const RIM_MM: f64 = 4.;
/// Blocks of circles that are looked at before any of their samples.
const PARTS: usize = 32;
/// Wider than the circle around one group of rim samples, plus the gap.
const FIELD_MARGIN_MM: f64 = 18.;
const MAX_POLES: usize = 64;
const MIN_POLE_MM: f32 = 1.5;
/// Corners of the polygon that stands for a circle during the search.
const CIRCLE_CORNERS: usize = 64;
/// Soft end of the overlap measure, as a share of the larger diameter, and
/// how many times that far apart two poles still count.
const SOFT: f32 = 0.005;
const FAR: f32 = 8.;
/// Random positions per move, near the piece and anywhere.
const NEAR: usize = 40;
const ANYWHERE: usize = 80;
/// Positions that the coarse descent starts from.
const KEEP: usize = 3;
/// Rounds without progress before a strike, and strikes before giving up.
const PATIENCE: usize = 100;
const STRIKES: usize = 2;
/// Share of a run that may leave the best layout to look elsewhere.
const EXPLORE: f64 = 0.8;
/// Share of a run before the threads begin to share their best layout.
const ALONE: f64 = 0.4;
/// What begins this close to the cut gets loose: in the many short searches for
/// an end, and in the last long one.
const REACH_MM: [f64; 2] = [200., 350.];
/// Loose pieces may move this far behind the last one of them.
const ROOM_MM: f64 = 60.;
/// Time of a short search, and the share of the time for ends that these get.
const END_RUN_S: f64 = 1.5;
const END_SHARE: f64 = 0.3;

#[derive(Debug)]
pub(crate) struct PeriodOptions {
    threads: usize,
    pub cell_s: f64,
    pub cap_s: f64,
    #[cfg(test)]
    run_s: f64,
    #[cfg(test)]
    fail: Option<&'static str>,
}

const RUN_S: f64 = 90.;

impl PeriodOptions {
    pub fn new(threads: usize, cell_s: f64, cap_s: f64) -> Self {
        Self {
            threads,
            cell_s,
            cap_s,
            #[cfg(test)]
            run_s: RUN_S,
            #[cfg(test)]
            fail: None,
        }
    }

    fn runs(&self) -> usize {
        #[cfg(test)]
        let run_s = self.run_s;
        #[cfg(not(test))]
        let run_s = RUN_S;
        (self.cell_s / run_s).round().max(1.) as usize
    }

    #[cfg(test)]
    fn inject(&self, job: &str, i: usize) {
        if self.fail == Some(job) && i == 0 || self.fail == Some("ends") && job != "cell" {
            panic!("injected {job} failure");
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Clock<'a> {
    pub end: Instant,
    pub cancel: &'a AtomicBool,
}

impl Clock<'_> {
    pub fn out(&self) -> bool {
        self.cancel.load(Ordering::Relaxed) || Instant::now() >= self.end
    }
}

struct Rng(Xoshiro256PlusPlus);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(Xoshiro256PlusPlus::seed_from_u64(seed))
    }

    /// Uniform in [0, 1).
    pub fn unit(&mut self) -> f64 {
        (self.0.next_u64() >> 11) as f64 * (1. / (1u64 << 53) as f64)
    }

    pub fn below(&mut self, n: usize) -> usize {
        ((self.unit() * n as f64) as usize).min(n - 1)
    }

    pub fn normal(&mut self) -> f64 {
        let r = (-2. * (1. - self.unit()).ln()).sqrt();
        r * (std::f64::consts::TAU * self.unit()).cos()
    }
}

// Keep the index order even when a job panics. Only completed jobs publish.
fn parallel<T: Send + Sync>(
    count: usize,
    threads: usize,
    work: impl Fn(usize) -> T + Sync + RefUnwindSafe,
) -> Vec<Option<T>> {
    let next = AtomicUsize::new(0);
    let slots: Vec<_> = (0..count).map(|_| std::sync::OnceLock::new()).collect();
    thread::scope(|s| {
        for _ in 0..threads.min(count) {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(slot) = slots.get(i) else { break };
                    if let Ok(value) = catch_unwind(|| work(i)) {
                        let _ = slot.set(value);
                    }
                }
            });
        }
    });
    slots.into_iter().map(|slot| slot.into_inner()).collect()
}

/// Signed distance to the outline on a grid, negative inside.
struct Field {
    lo: [f32; 2],
    inv: f32,
    /// Largest usable grid coordinates.
    hi: [f32; 2],
    nx: usize,
    v: Vec<f32>,
}

impl Field {
    fn dimensions(b: geom::Bounds) -> [usize; 2] {
        b.size().map(|side| {
            let cells = ((side + 2. * FIELD_MARGIN_MM) / FIELD_MM).ceil() as usize;
            cells.saturating_add(2)
        })
    }

    fn new(verts: &[Point], clock: Clock) -> Option<Self> {
        if clock.out() {
            return None;
        }
        let b = geom::Bounds::of(verts.iter().copied());
        let lo = b.lo.map(|v| v - FIELD_MARGIN_MM);
        let [nx, ny] = Self::dimensions(b);
        let edges: Vec<_> = geom::edges(verts)
            .map(|(a, b)| (a, [b[0] - a[0], b[1] - a[1]]))
            .filter(|(_, d)| d[0] != 0. || d[1] != 0.)
            .map(|(a, d)| (a, d, 1. / (d[0] * d[0] + d[1] * d[1])))
            .collect();
        let mut v = Vec::with_capacity(nx * ny);
        for j in 0..ny {
            if clock.out() {
                return None;
            }
            for i in 0..nx {
                let (x, y) = (lo[0] + i as f64 * FIELD_MM, lo[1] + j as f64 * FIELD_MM);
                let (mut best, mut inside) = (f64::INFINITY, false);
                for &(a, d, inv) in &edges {
                    let (px, py) = (x - a[0], y - a[1]);
                    let t = ((px * d[0] + py * d[1]) * inv).clamp(0., 1.);
                    let (ex, ey) = (px - t * d[0], py - t * d[1]);
                    best = best.min(ex * ex + ey * ey);
                    if (a[1] > y) != (a[1] + d[1] > y)
                        && ((d[0] * py - d[1] * px > 0.) == (d[1] > 0.))
                    {
                        inside = !inside;
                    }
                }
                let d = best.sqrt() as f32;
                v.push(if inside { -d } else { d });
            }
        }
        Some(Self {
            lo: lo.map(|v| v as f32),
            inv: (1. / FIELD_MM) as f32,
            hi: [nx as f32 - 1.01, ny as f32 - 1.01],
            nx,
            v,
        })
    }

    /// The value at the nearest node, at most `NODE_MM` off.
    fn near(&self, x: f32, y: f32) -> f32 {
        self.v[(y + 0.5) as usize * self.nx + (x + 0.5) as usize]
    }

    fn at(&self, x: f32, y: f32) -> f32 {
        let (i, j) = (x as i32, y as i32);
        let (u, v) = (x - i as f32, y - j as f32);
        let k = j as usize * self.nx + i as usize;
        let (low, high) = (&self.v[k..k + 2], &self.v[k + self.nx..k + self.nx + 2]);
        (low[0] * (1. - u) + low[1] * u) * (1. - v) + (high[0] * (1. - u) + high[1] * u) * v
    }

    /// Circles inside the outline, deepest first, until they cover most of it.
    fn poles(&self, area: f64, clock: Clock) -> Option<Vec<[f32; 3]>> {
        let step = FIELD_MM as f32;
        let point = |k: usize| {
            [
                self.lo[0] + (k % self.nx) as f32 * step,
                self.lo[1] + (k / self.nx) as f32 * step,
            ]
        };
        let mut open: Vec<usize> = (0..self.v.len()).filter(|&k| self.v[k] < 0.).collect();
        let (mut poles, mut covered) = (Vec::new(), 0.);
        while poles.len() < MAX_POLES {
            if clock.out() {
                return None;
            }
            if poles.len() >= 8 && covered >= 0.9 * area
                || poles.len() >= 16 && covered >= 0.8 * area
            {
                break;
            }
            let deepest = open
                .iter()
                .copied()
                .min_by(|&a, &b| self.v[a].total_cmp(&self.v[b]));
            let Some(k) = deepest.filter(|&k| self.v[k] <= -MIN_POLE_MM) else {
                break;
            };
            let (c, r) = (point(k), -self.v[k]);
            poles.push([c[0], c[1], r]);
            let before = open.len();
            open.retain(|&q| {
                let p = point(q);
                (p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) >= r * r
            });
            covered += (before - open.len()) as f64 * FIELD_MM * FIELD_MM;
        }
        if poles.is_empty() {
            poles.push([0., 0., 1.]);
        }
        Some(poles)
    }
}

type Block = [f32; LANES];

/// Up to `LANES` neighbours and a circle around them: poles with their radii, or
/// samples of the rim with radius zero.
#[derive(Clone)]
struct Group {
    center: [f32; 2],
    reach: f32,
    x: Block,
    y: Block,
    /// Negative where there is no pole.
    r: Block,
}

impl Group {
    fn new(points: &[[f32; 3]], pad: [f32; 3]) -> Self {
        let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
        for p in points {
            for d in 0..2 {
                lo[d] = lo[d].min(p[d] - p[2]);
                hi[d] = hi[d].max(p[d] + p[2]);
            }
        }
        let center = [0, 1].map(|d| 0.5 * (lo[d] + hi[d]));
        let far = |p: &[f32; 3]| (p[0] - center[0]).hypot(p[1] - center[1]) + p[2];
        let pick = |d: usize| std::array::from_fn(|k| points.get(k).unwrap_or(&pad)[d]);
        Self {
            center,
            reach: points.iter().map(far).fold(0., f32::max),
            x: pick(0),
            y: pick(1),
            r: pick(2),
        }
    }

    /// Split poles into groups that lie close together.
    fn split(mut poles: Vec<[f32; 3]>, groups: &mut Vec<Self>) {
        if poles.len() <= LANES {
            groups.push(Self::new(&poles, [0., 0., -1.]));
            return;
        }
        let side = |d: usize| {
            let all = poles.iter().map(|p| p[d]);
            all.clone().fold(f32::MIN, f32::max) - all.fold(f32::MAX, f32::min)
        };
        let d = usize::from(side(1) > side(0));
        poles.sort_by(|a, b| a[d].total_cmp(&b[d]));
        let rest = poles.split_off(poles.len().div_ceil(LANES) / 2 * LANES);
        Self::split(poles, groups);
        Self::split(rest, groups);
    }
}

/// Samples of an outline in groups, and the circles of these groups in blocks.
struct Rim {
    groups: Vec<Group>,
    circles: Vec<[Block; 3]>,
}

impl Rim {
    fn new(verts: &[Point]) -> Self {
        let mut samples = Vec::new();
        for (a, b) in geom::edges(verts) {
            let d = [b[0] - a[0], b[1] - a[1]];
            let parts = (d[0].hypot(d[1]) / RIM_MM).ceil().max(1.);
            samples.extend((0..parts as usize).map(|q| {
                let t = q as f64 / parts;
                [(a[0] + t * d[0]) as f32, (a[1] + t * d[1]) as f32, 0.]
            }));
        }
        let group = |c: &[[f32; 3]]| Group::new(c, c[0]);
        let mut groups: Vec<_> = samples.chunks(LANES).map(group).collect();
        // Fill the last block of circles with copies.
        while groups.len() % LANES > 0 {
            groups.push(groups[0].clone());
        }
        let circle = |g: &Group| [g.center[0], g.center[1], g.reach];
        let block = |c: &[Group]| [0, 1, 2].map(|d| std::array::from_fn(|k| circle(&c[k])[d]));
        Self {
            circles: groups.chunks(LANES).map(block).collect(),
            groups,
        }
    }
}

/// What the search reads about one type, around the area centroid.
struct Form {
    hull: Vec<Point>,
    hull_area: f64,
    diameter: f32,
    /// Shorter side of the bounding box in the input position.
    side: f64,
    angles: Vec<f64>,
    limited: bool,
    poles: Vec<Group>,
    rim: Rim,
    field: Field,
}

impl Form {
    fn vertices(shape: &Shape) -> std::borrow::Cow<'_, [Point]> {
        let circle = |r: f64| {
            let out = r / (PI / CIRCLE_CORNERS as f64).cos();
            let corner = |i: usize| (TAU * i as f64 / CIRCLE_CORNERS as f64).sin_cos();
            let corners = (0..CIRCLE_CORNERS).map(corner);
            corners
                .map(|(s, c)| [out * c, out * s])
                .collect::<Vec<Point>>()
        };
        match shape.disk {
            Some(r) => circle(r).into(),
            None => shape.verts.as_slice().into(),
        }
    }

    /// Upright, and with the smallest bounding rectangle upright.
    fn angles(shape: &Shape, usable: &[f64]) -> Vec<f64> {
        if !usable.is_empty() {
            return usable.to_vec();
        }
        let mut angles: Vec<f64> = (0..4).map(|k| k as f64 * FRAC_PI_2).collect();
        let lean = shape.mbr.angle.rem_euclid(FRAC_PI_2);
        if lean.min(FRAC_PI_2 - lean) > 1e-4 {
            angles.extend((0..4).map(|k| lean + k as f64 * FRAC_PI_2));
        }
        if shape.disk.is_some() {
            angles.truncate(1);
        }
        angles
    }

    fn new(shape: &Shape, usable: &[f64], clock: Clock) -> Option<Self> {
        if clock.out() {
            return None;
        }
        let verts = Self::vertices(shape);
        let hull = geom::convex_hull(&verts);
        let far = |a: &Point, b: &Point| (a[0] - b[0]).hypot(a[1] - b[1]);
        let diameter = hull
            .iter()
            .flat_map(|a| hull.iter().map(move |b| far(a, b)));
        let size = geom::Bounds::of(hull.iter().copied()).size();
        let angles = Self::angles(shape, usable);
        let field = Field::new(&verts, clock)?;
        let mut poles = Vec::new();
        Group::split(field.poles(shape.area, clock)?, &mut poles);
        Some(Self {
            hull_area: geom::area(&hull),
            diameter: diameter.fold(0., f64::max) as f32,
            side: size[0].min(size[1]),
            angles,
            limited: !usable.is_empty(),
            rim: Rim::new(&verts),
            poles,
            field,
            hull,
        })
    }

    /// Bounding box at a pose: low x, high x, low y, high y.
    fn bounds(&self, p: &Pose) -> [f64; 4] {
        let (sin, cos) = p.rot;
        let mut b = [
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        for v in &self.hull {
            let (x, y) = (v[0] * cos - v[1] * sin, v[0] * sin + v[1] * cos);
            b = [b[0].min(x), b[1].max(x), b[2].min(y), b[3].max(y)];
        }
        [b[0] + p.x, b[1] + p.x, b[2] + p.y, b[3] + p.y]
    }

    /// Sum of the pole overlaps. `b` lies at `t`, turned.
    fn depth(&self, b: &Self, (s, c): (f32, f32), t: [f32; 2], half: f32, soft: f32) -> f32 {
        let place = |x: f32, y: f32| [c * x - s * y + t[0], s * x + c * y + t[1]];
        let mut sum = [0f32; LANES];
        for q in &b.poles {
            let center = place(q.center[0], q.center[1]);
            let mut moved: Option<[Block; 3]> = None;
            for p in &self.poles {
                let (dx, dy) = (center[0] - p.center[0], center[1] - p.center[1]);
                let reach = p.reach + q.reach + 2. * half + FAR * soft;
                if dx * dx + dy * dy >= reach * reach {
                    continue;
                }
                let [x, y, r] = moved.get_or_insert_with(|| {
                    let mut m = [[0f32; LANES]; 3];
                    for k in 0..LANES {
                        m[0][k] = c * q.x[k] - s * q.y[k] + t[0];
                        m[1][k] = s * q.x[k] + c * q.y[k] + t[1];
                        m[2][k] = q.r[k] + half;
                    }
                    m
                });
                for u in 0..LANES {
                    if p.r[u] <= 0. {
                        break;
                    }
                    let (ax, ay, ar) = (p.x[u], p.y[u], p.r[u] + half);
                    for k in 0..LANES {
                        let (dx, dy) = (x[k] - ax, y[k] - ay);
                        let d = ar + r[k] - (dx * dx + dy * dy).sqrt();
                        let far = soft * soft / (2. * soft - d);
                        let value = if d >= soft { d } else { far };
                        let least = if ar < r[k] { ar } else { r[k] };
                        sum[k] += if q.r[k] > 0. { value * least } else { 0. };
                    }
                }
            }
        }
        sum.iter().sum()
    }

    /// Distances from this piece to points that lie turned at `t`.
    fn distances(&self, x: &Block, y: &Block, (s, c): (f32, f32), t: [f32; 2]) -> Block {
        let f = &self.field;
        let (s, c) = (s * f.inv, c * f.inv);
        let (ox, oy) = ((t[0] - f.lo[0]) * f.inv, (t[1] - f.lo[1]) * f.inv);
        let (mut u, mut v) = ([0f32; LANES], [0f32; LANES]);
        for k in 0..LANES {
            let (a, b) = (c * x[k] - s * y[k] + ox, s * x[k] + c * y[k] + oy);
            let (a, b) = (if a > 0. { a } else { 0. }, if b > 0. { b } else { 0. });
            u[k] = if a < f.hi[0] { a } else { f.hi[0] };
            v[k] = if b < f.hi[1] { b } else { f.hi[1] };
        }
        std::array::from_fn(|k| f.at(u[k], v[k]))
    }

    /// Is all of this rim at least `gap` away from this piece?
    fn clears(&self, rim: &Rim, rot: (f32, f32), t: [f32; 2], gap: f32) -> bool {
        let f = &self.field;
        let (s, c) = (rot.0 * f.inv, rot.1 * f.inv);
        let (ox, oy) = ((t[0] - f.lo[0]) * f.inv, (t[1] - f.lo[1]) * f.inv);
        for (part, circles) in rim.circles.chunks(PARTS).enumerate() {
            let mut open = [0u8; PARTS];
            for (open, [x, y, reach]) in open.iter_mut().zip(circles) {
                // Nothing outside the grid is close to the piece.
                let (mut u, mut v, mut on_grid) = ([0f32; LANES], [0f32; LANES], [false; LANES]);
                for k in 0..LANES {
                    let (a, b) = (c * x[k] - s * y[k] + ox, s * x[k] + c * y[k] + oy);
                    (u[k], v[k]) = (a, b);
                    on_grid[k] = (a >= 0.) & (a <= f.hi[0]) & (b >= 0.) & (b <= f.hi[1]);
                }
                if on_grid == [false; LANES] {
                    continue;
                }
                for k in (0..LANES).filter(|&k| on_grid[k]) {
                    let d = f.near(u[k], v[k]) - gap;
                    if d < -reach[k] - NODE_MM {
                        return false;
                    }
                    *open |= u8::from(d < reach[k] + NODE_MM) << k;
                }
            }
            for (i, open) in open.iter().enumerate().filter(|x| *x.1 > 0) {
                for k in (0..LANES).filter(|k| open >> k & 1 > 0) {
                    let g = &rim.groups[(part * PARTS + i) * LANES + k];
                    let d = self.distances(&g.x, &g.y, rot, t);
                    if d.iter().any(|&d| d < gap) {
                        return false;
                    }
                }
            }
        }
        true
    }
}

/// Weighted overlap removal for a repeating cell or for one end of the sheet.
struct Pack<'a> {
    forms: &'a [Form],
    shapes: &'a [Shape],
    gap: f64,
    /// Clearance that the real edges must keep, and what single pairs keep on
    /// top of `gap` because the field misjudged them.
    need: f64,
    extra: Vec<f64>,
    height: f64,
    /// The period of a cell, or the room that a loose end may use.
    length: f64,
    /// Every piece also stands half-turned, and all of it repeats.
    cell: bool,
    /// Pieces from here on are frozen.
    free: usize,
    kind: Vec<usize>,
    pose: Vec<Pose>,
    bounds: Vec<Box4>,
    /// The half-turned copy of every piece and its box.
    twin: Vec<(Pose, Box4)>,
    /// Overlap, its weight and the size factor per pair.
    clash: Vec<f64>,
    weight: Vec<f64>,
    scale: Vec<f64>,
    pair_order: Vec<u32>,
    /// The same for the edge of the sheet.
    out: Vec<f64>,
    out_weight: Vec<f64>,
    /// The largest pieces, which may trade places.
    big: Vec<usize>,
    rng: Rng,
    /// Least overlap that the last separation reached, and its poses.
    best: (f64, Vec<Pose>),
}

fn moved(p: &Pose, dx: f64, dy: f64) -> Pose {
    Pose {
        x: p.x + dx,
        y: p.y + dy,
        ..*p
    }
}

/// Low x, high x, low y, high y.
type Box4 = [f64; 4];

fn flipped(b: &Box4, height: f64) -> Box4 {
    [-b[1], -b[0], height - b[3], height - b[2]]
}

/// The same place in the copy of the cell turned about the middle of x = 0.
fn turned(p: &Pose, height: f64) -> Pose {
    Pose::new(-p.x, height - p.y, p.a + PI)
}

impl<'a> Pack<'a> {
    fn new(
        search: &Search<'a>,
        placed: Vec<(usize, Pose)>,
        free: usize,
        cell: bool,
        length: f64,
        seed: u64,
    ) -> Self {
        let (n, forms) = (placed.len(), search.forms);
        let (kind, pose): (Vec<_>, Vec<_>) = placed.into_iter().unzip();
        let size = |i: usize| forms[kind[i]].hull_area;
        let scale = (0..n * n)
            .map(|k| (size(k / n) * size(k % n)).powf(0.25))
            .collect();
        let mut order: Vec<_> = (0..free).collect();
        order.sort_by(|&a, &b| size(b).total_cmp(&size(a)));
        let total: f64 = order.iter().map(|&i| size(i)).sum();
        let mut sum = 0.;
        let count = order.iter().take_while(|&&i| {
            let short = sum <= 0.75 * total;
            sum += size(i);
            short
        });
        let big = order[..count.count()].to_vec();
        let mut pack = Self {
            forms,
            shapes: search.shapes,
            gap: search.inst.gap + MORE_MM,
            need: search.inst.gap + SAFE_MM,
            extra: vec![0.; n * n],
            height: search.inst.w,
            length,
            cell,
            free,
            bounds: vec![[0.; 4]; n],
            twin: vec![(Pose::new(0., 0., 0.), [0.; 4]); n],
            clash: vec![0.; n * n],
            weight: vec![1.; n * n],
            scale,
            pair_order: (0..n as u32).collect(),
            out: vec![0.; n],
            out_weight: vec![1.; n],
            big,
            rng: Rng::new(seed),
            best: (f64::INFINITY, Vec::new()),
            kind,
            pose,
        };
        (0..n).for_each(|i| pack.settle(i));
        pack
    }

    fn form(&self, i: usize) -> &'a Form {
        &self.forms[self.kind[i]]
    }

    /// Note the box of a piece, and bring a cell piece back into the cell.
    fn settle(&mut self, i: usize) {
        if self.cell {
            self.pose[i].x = self.pose[i].x.rem_euclid(self.length);
        }
        self.bounds[i] = self.form(i).bounds(&self.pose[i]);
        self.twin[i] = (
            turned(&self.pose[i], self.height),
            flipped(&self.bounds[i], self.height),
        );
    }

    /// Zero if both pieces keep the gap, else the root of the overlap measure.
    fn touch(&self, a: &Form, p: &Pose, b: &Form, q: &Pose, gap: f64) -> f64 {
        let (dx, dy) = (q.x - p.x, q.y - p.y);
        let ((ps, pc), (qs, qc)) = (p.rot, q.rot);
        let rot = ((pc * qs - ps * qc) as f32, (pc * qc + ps * qs) as f32);
        let t = [(pc * dx + ps * dy) as f32, (pc * dy - ps * dx) as f32];
        let gap = gap as f32;
        let soft = SOFT * a.diameter.max(b.diameter);
        let back = [(-qc * dx - qs * dy) as f32, (qs * dx - qc * dy) as f32];
        let turn = (-rot.0, rot.1);
        if a.clears(&b.rim, rot, t, gap) && b.clears(&a.rim, turn, back, gap) {
            return 0.;
        }
        let sum = a.depth(b, rot, t, 0.5 * gap, soft);
        f64::from(std::f32::consts::PI * sum + soft * soft).sqrt()
    }

    /// Overlap of piece `i` at `p`, with box `a`, and every repeat of piece `j`,
    /// which stands at `q` with box `b`.
    #[inline]
    fn repeats(&self, i: usize, (p, a): (&Pose, &Box4), j: usize, (q, b): (&Pose, &Box4)) -> f64 {
        let gap = self.gap + self.extra[i * self.kind.len() + j];
        if b[2] >= a[3] + gap || b[3] <= a[2] - gap {
            return 0.;
        }
        if !self.cell {
            return match b[0] >= a[1] + gap || b[1] <= a[0] - gap {
                true => 0.,
                false => self.touch(self.form(i), p, self.form(j), q, gap),
            };
        }
        let mut k = ((a[0] - gap - b[1]) / self.length).ceil();
        let last = (a[1] + gap - b[0]) / self.length;
        let mut sum = 0.;
        while k <= last {
            // A piece does not touch itself.
            if i != j || k != 0. || !std::ptr::eq(p, q) {
                let at = moved(q, k * self.length, 0.);
                sum += self.touch(self.form(i), p, self.form(j), &at, gap);
            }
            k += 1.;
        }
        sum
    }

    /// Overlap of piece `i` at `p`, with box `a`, and piece `j` where it stands.
    fn pair(&self, i: usize, p: &Pose, a: &Box4, j: usize) -> f64 {
        if i != j {
            let (q, b) = (&self.pose[j], &self.bounds[j]);
            let sum = self.repeats(i, (p, a), j, (q, b));
            return match self.cell {
                true => sum + self.repeats(i, (p, a), j, (&self.twin[j].0, &self.twin[j].1)),
                false => sum,
            };
        }
        if !self.cell {
            return 0.;
        }
        let (twin, b) = (turned(p, self.height), flipped(a, self.height));
        0.5 * self.repeats(i, (p, a), i, (p, a)) + self.repeats(i, (p, a), i, (&twin, &b))
    }

    /// Penalty for leaving the sheet.
    fn outside(&self, i: usize, b: &[f64; 4]) -> f64 {
        let (lo, hi) = match self.cell {
            true => (b[0], b[1]),
            false => (0., self.length),
        };
        if b[0] >= lo - EPS && b[1] <= hi + EPS && b[2] >= -EPS && b[3] <= self.height + EPS {
            return 0.;
        }
        let area = (b[1] - b[0]) * (b[3] - b[2]);
        let (x, y) = (
            b[1].min(hi) - b[0].max(lo),
            b[3].min(self.height) - b[2].max(0.),
        );
        let lost = if x > 0. && y > 0. {
            area - x * y + 1e-4 * area
        } else {
            let far = [b[0] + b[1] - lo - hi, b[2] + b[3] - self.height];
            area + 0.5 * far[0].hypot(far[1])
        };
        2. * (lost * self.form(i).hull_area).sqrt()
    }

    /// Weighted overlap of piece `i` at `p`. Stops once it reaches `limit`.
    fn cost(&self, i: usize, p: &Pose, limit: f64) -> f64 {
        let n = self.kind.len();
        let b = self.form(i).bounds(p);
        let mut sum = self.out_weight[i] * self.outside(i, &b);
        let (weight, scale) = (&self.weight[i * n..][..n], &self.scale[i * n..][..n]);
        for &j in &self.pair_order {
            if sum >= limit {
                break;
            }
            let j = j as usize;
            let v = self.pair(i, p, &b, j);
            if v > 0. {
                sum += v * weight[j] * scale[j];
            }
        }
        sum
    }

    /// Measure piece `i` against all others where it stands.
    fn measure(&mut self, i: usize) {
        let n = self.kind.len();
        self.out[i] = self.outside(i, &self.bounds[i]);
        for j in 0..n {
            let skip = j == i && !self.cell || i >= self.free && j >= self.free;
            let v = match skip {
                true => 0.,
                false => self.pair(i, &self.pose[i], &self.bounds[i], j) * self.scale[i * n + j],
            };
            self.clash[i * n + j] = v;
            self.clash[j * n + i] = v;
        }
    }

    fn measure_all(&mut self) -> f64 {
        for i in 0..self.kind.len() {
            self.settle(i);
        }
        for i in 0..self.free {
            self.measure(i);
        }
        self.total()
    }

    fn total(&self) -> f64 {
        let n = self.kind.len();
        (0..self.free)
            .map(|i| self.out[i] + self.clash[i * n + i..(i + 1) * n].iter().sum::<f64>())
            .sum()
    }

    fn collides(&self, i: usize) -> bool {
        let n = self.kind.len();
        self.out[i] > 0. || self.clash[i * n..][..n].iter().any(|&v| v > 0.)
    }

    /// A random allowed angle at a random place in a box, or None if it cannot
    /// fit the height there.
    fn sample(&mut self, i: usize, near: Option<[f64; 4]>) -> Option<Pose> {
        let form = self.form(i);
        let a = form.angles[self.rng.below(form.angles.len())];
        let mut p = Pose::new(0., 0., a);
        let b = form.bounds(&p);
        let [x0, x1, y0, y1] = near.unwrap_or([
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
        ]);
        let (mut lo, mut hi) = match self.cell {
            true => (0., self.length),
            false => (-b[0], self.length - b[1]),
        };
        if near.is_some() {
            (lo, hi) = match self.cell {
                true => (x0, x1),
                false => (lo.max(x0), hi.min(x1)),
            };
        }
        let (low, high) = ((-b[2]).max(y0), (self.height - b[3]).min(y1));
        if lo > hi + EPS || low > high + EPS {
            return None;
        }
        // A rotation can reverse an exact-fit interval by a few ulps.
        p.x = lo + self.rng.unit() * (hi - lo).max(0.);
        p.y = low + self.rng.unit() * (high - low).max(0.);
        Some(p)
    }

    /// Coordinate descent with steps that grow on success and halve on failure.
    fn descend(
        &mut self,
        i: usize,
        p: &mut Pose,
        mut value: f64,
        step: [f64; 2],
        turn: [f64; 2],
    ) -> f64 {
        let (mut sx, mut sy, mut sa) = (step[0], step[0], turn[0]);
        let rotate = !self.form(i).limited;
        let directions = if rotate { 6 } else { 4 };
        let mut way = self.rng.below(directions);
        while value > 0. && (sx >= step[1] || sy >= step[1] || rotate && sa >= turn[1]) {
            let (a, b) = match way {
                0 => (moved(p, sx, 0.), moved(p, -sx, 0.)),
                1 => (moved(p, 0., sy), moved(p, 0., -sy)),
                2 => (moved(p, sx, sy), moved(p, -sx, -sy)),
                3 => (moved(p, -sx, sy), moved(p, sx, -sy)),
                _ => (Pose::new(p.x, p.y, p.a + sa), Pose::new(p.x, p.y, p.a - sa)),
            };
            let va = self.cost(i, &a, value);
            let vb = self.cost(i, &b, value.min(va));
            let better = va.min(vb) < value;
            if better {
                (*p, value) = if va <= vb { (a, va) } else { (b, vb) };
            }
            let factor: f64 = if better { 1.1 } else { 0.5 };
            match way {
                0 => sx *= factor,
                1 => sy *= factor,
                2 | 3 => (sx, sy) = (sx * factor.sqrt(), sy * factor.sqrt()),
                _ => sa *= factor,
            }
            if !better {
                way = self.rng.below(directions);
            }
        }
        value
    }

    /// Move piece `i` to the best place found. False if none is better.
    fn relocate(&mut self, i: usize) -> bool {
        // Try heavy pairs first so all probes of this piece can cut off sooner.
        let row = i * self.kind.len();
        let penalty = |j: u32| {
            let k = row + j as usize;
            self.weight[k] * self.scale[k]
        };
        self.pair_order
            .sort_unstable_by(|&a, &b| penalty(b).total_cmp(&penalty(a)));
        let old = self.cost(i, &self.pose[i], f64::INFINITY);
        if old <= 0. {
            return false;
        }
        let side = self.form(i).side;
        let mut kept = Kept {
            found: Vec::with_capacity(KEEP + 1),
            near: 0.05 * side,
            period: self.cell.then_some(self.length),
        };
        kept.add(old, self.pose[i]);
        let here = Some(self.bounds[i]);
        for near in std::iter::repeat_n(here, NEAR).chain(std::iter::repeat_n(None, ANYWHERE)) {
            if let Some(p) = self.sample(i, near) {
                let v = self.cost(i, &p, kept.limit());
                kept.add(v, p);
            }
        }
        for (v, mut p) in kept.found.clone() {
            let v = self.descend(i, &mut p, v, [0.25 * side, 0.02 * side], [0.0873, 0.01745]);
            kept.add(v, p);
        }
        let (v, mut p) = kept.found[0];
        let v = self.descend(
            i,
            &mut p,
            v,
            [0.005 * side, 0.001 * side],
            [0.00873, 0.000873],
        );
        if v >= old {
            return false;
        }
        self.pose[i] = p;
        self.settle(i);
        self.measure(i);
        true
    }

    fn reweigh(&mut self) {
        let n = self.kind.len();
        let most = self.out[..self.free]
            .iter()
            .chain(&self.clash[..self.free * n]);
        let most = most.fold(0., |a: f64, &b| a.max(b));
        if most <= 0. {
            return;
        }
        let next = |w: f64, v: f64| {
            let factor = if v > 0. { 1.2 + 0.8 * v / most } else { 0.95 };
            (w * factor).max(1.)
        };
        for i in 0..self.free {
            self.out_weight[i] = next(self.out_weight[i], self.out[i]);
            for j in i..n {
                let w = next(self.weight[i * n + j], self.clash[i * n + j]);
                self.weight[i * n + j] = w;
                self.weight[j * n + i] = w;
            }
        }
    }

    /// Remove all overlap. On failure `best` holds the best attempt.
    fn separate(
        &mut self,
        patience: usize,
        strikes: usize,
        clock: &Clock,
        team: Option<&Team>,
    ) -> bool {
        self.weight.fill(1.);
        self.out_weight.fill(1.);
        let mut sum = self.measure_all();
        self.best = (sum, self.pose.clone());
        if sum <= 0. {
            return true;
        }
        let mut struck = 0;
        let mut order = Vec::new();
        while struck < strikes {
            let (start, mut idle) = (sum, 0);
            while idle < patience {
                if clock.out() || team.is_some_and(|t| t.beats(self.length)) {
                    return false;
                }
                order.clear();
                order.extend((0..self.free).filter(|&i| self.collides(i)));
                for k in (1..order.len()).rev() {
                    order.swap(k, self.rng.below(k + 1));
                }
                for &i in &order {
                    if clock.out() {
                        return false;
                    }
                    if self.collides(i) {
                        self.relocate(i);
                    }
                }
                sum = self.total();
                if sum <= 0. {
                    sum = self.measure_all();
                    if sum <= 0. {
                        return true;
                    }
                }
                if sum < self.best.0 {
                    if sum < 0.98 * self.best.0 {
                        idle = 0;
                    }
                    self.best = (sum, self.pose.clone());
                } else {
                    idle += 1;
                }
                self.reweigh();
            }
            struck = if self.best.0 >= 0.98 * start {
                struck + 1
            } else {
                0
            };
            self.pose.clone_from(&self.best.1);
            sum = self.measure_all();
        }
        false
    }

    /// Remove all overlap, first by the field and then by the real edges.
    fn clean(
        &mut self,
        patience: usize,
        strikes: usize,
        clock: &Clock,
        team: Option<&Team>,
    ) -> bool {
        self.extra.fill(0.);
        for _ in 0..REPAIRS {
            if !self.separate(patience, strikes, clock, team) {
                return false;
            }
            if self.keeps_gap() {
                return true;
            }
        }
        false
    }

    /// The field is an estimate, so look at the real edges and ask more of every
    /// pair that came too close. True if there was none.
    fn keeps_gap(&mut self) -> bool {
        let n = self.kind.len();
        let outline = |i: usize, p: &Pose| Outline::new(&self.shapes[self.kind[i]], p);
        let own: Vec<_> = (0..self.free).map(|i| outline(i, &self.pose[i])).collect();
        let mut close = Vec::new();
        for (i, a) in own.iter().enumerate() {
            for j in i..n {
                let near: Vec<_> = self.around(i, j).iter().map(|q| outline(j, q)).collect();
                let apart = |gap: f64| near.iter().all(|b| a.apart(b, gap));
                if apart(self.need) {
                    continue;
                }
                let (mut low, mut high) = (0., self.need);
                for _ in 0..6 {
                    let middle = 0.5 * (low + high);
                    *(if apart(middle) { &mut low } else { &mut high }) = middle;
                }
                close.push((i, j, self.need - low + MORE_MM));
            }
        }
        for &(i, j, more) in &close {
            self.extra[i * n + j] += more;
            self.extra[j * n + i] = self.extra[i * n + j];
        }
        close.is_empty()
    }

    /// Where piece `j` and its repeats stand close to piece `i`.
    fn around(&self, i: usize, j: usize) -> Vec<Pose> {
        let (a, q) = (&self.bounds[i], &self.pose[j]);
        let b = &self.bounds[j];
        let apart = |b: &[f64; 4], x: f64| {
            let g = self.need;
            b[0] + x >= a[1] + g || b[1] + x <= a[0] - g || b[2] >= a[3] + g || b[3] <= a[2] - g
        };
        if !self.cell {
            return if i == j || apart(b, 0.) {
                Vec::new()
            } else {
                vec![*q]
            };
        }
        let (twin, flip) = (turned(q, self.height), flipped(b, self.height));
        let mut found = Vec::new();
        for (own, q, b) in [(i == j, q, b), (false, &twin, &flip)] {
            let first = ((a[0] - b[1]) / self.length).floor() as i64;
            let last = ((a[1] - b[0]) / self.length).ceil() as i64;
            let shifts = (first..=last).filter(|&k| !own || k != 0);
            let shifts = shifts.map(|k| k as f64 * self.length);
            found.extend(shifts.filter(|&x| !apart(b, x)).map(|x| moved(q, x, 0.)));
        }
        found
    }

    /// Does a frozen piece reach over the edge? Then an end is as short as it gets.
    fn blocked(&self) -> bool {
        let left = |i: usize| self.form(i).bounds(&self.pose[i])[0];
        !self.cell && (self.free..self.kind.len()).any(|i| left(i) < 0.)
    }

    /// Two different large pieces trade places.
    fn swap(&mut self) {
        let pick = |rng: &mut Rng, big: &[usize]| big[rng.below(big.len())];
        let a = pick(&mut self.rng, &self.big);
        for _ in 0..30 {
            let b = pick(&mut self.rng, &self.big);
            if self.kind[a] != self.kind[b] {
                let (p, q) = (self.pose[a], self.pose[b]);
                self.pose[a] = Pose {
                    x: q.x,
                    y: q.y,
                    ..p
                };
                self.pose[b] = Pose {
                    x: p.x,
                    y: p.y,
                    ..q
                };
                return;
            }
        }
    }

    /// Shorten the cell, or push the edge of the sheet into a loose end.
    fn shorten(&mut self, by: f64) {
        if self.cell {
            let cut = self.rng.unit() * self.length;
            for p in &mut self.pose {
                p.x = p.x.rem_euclid(self.length);
                if p.x > cut {
                    p.x -= by;
                }
            }
        } else {
            self.pose.iter_mut().for_each(|p| p.x -= by);
        }
        self.length -= by;
    }

    /// Shorten as far as the clock allows and return the shortest clean layout.
    fn compress(&mut self, clock: &Clock, team: Option<&Team>) -> Option<(f64, Vec<Pose>)> {
        let begin = Instant::now();
        let total = clock.end.saturating_duration_since(begin).as_secs_f64();
        let passed = |share: f64| begin.elapsed().as_secs_f64() >= share * total;
        let mut best = (f64::INFINITY, Vec::new());
        while !self.clean(PATIENCE, STRIKES, clock, team) {
            // Only a random start gets here. Take what others have found by now,
            // or give it more room.
            if team.is_some_and(|t| t.trade(&mut best)) {
                (self.length, self.pose) = best;
                break;
            }
            if clock.out() || !self.cell {
                return None;
            }
            self.length *= 1.05;
        }
        let mut best = (self.length, self.pose.clone());
        let mut pool: Vec<(f64, Vec<Pose>)> = Vec::new();
        let early = Clock {
            end: begin + Duration::from_secs_f64(EXPLORE * total),
            ..*clock
        };
        // Large steps first, then small ones that may leave the best layout.
        let mut fast = true;
        self.shorten(0.01 * best.0);
        while !passed(EXPLORE) && !clock.out() {
            if team.is_some_and(|t| t.trade(&mut best)) {
                (fast, self.length) = (false, best.0);
                self.pose.clone_from(&best.1);
                pool.clear();
                self.shorten(0.001 * best.0);
            }
            let done = !self.blocked()
                && match fast {
                    true => self.clean(PATIENCE * 2 / 5, 1, &early, team),
                    false => self.clean(PATIENCE, STRIKES, &early, team),
                };
            if done {
                best = (self.length, self.pose.clone());
                pool.clear();
                self.shorten(if fast { 0.01 } else { 0.001 } * best.0);
            } else if fast {
                fast = false;
                self.pose.clone_from(&best.1);
                self.length = best.0;
                self.shorten(0.001 * best.0);
            } else if self.blocked() {
                break;
            } else {
                let at = pool.partition_point(|x| x.0 < self.best.0);
                pool.insert(at, self.best.clone());
                let u = (self.rng.normal().abs() * 0.25).min(0.999);
                self.pose
                    .clone_from(&pool[(u * pool.len() as f64) as usize].1);
                self.swap();
            }
        }
        while !clock.out() {
            if let Some(team) = team {
                team.trade(&mut best);
            }
            let late = (begin.elapsed().as_secs_f64() / total - EXPLORE) / (1. - EXPLORE);
            self.pose.clone_from(&best.1);
            self.length = best.0;
            self.shorten((5e-4 + (1e-5 - 5e-4) * late.clamp(0., 1.)) * best.0);
            if self.blocked() {
                break;
            }
            if self.clean(PATIENCE, STRIKES + 1, clock, team) {
                best = (self.length, self.pose.clone());
            }
        }
        if let Some(team) = team {
            team.trade(&mut best);
        }
        Some(best)
    }
}

/// From a certain time on, threads that search the same cell go on from the
/// shortest layout that any of them has found.
struct Team {
    from: Instant,
    best: Mutex<(f64, Vec<Pose>)>,
    /// Bits of the shortest length, to look at without a lock.
    length: AtomicU64,
}

impl Team {
    fn new(from: Instant) -> Self {
        Self {
            from,
            best: Mutex::new((f64::INFINITY, Vec::new())),
            length: AtomicU64::new(f64::INFINITY.to_bits()),
        }
    }

    /// Is a layout of this length of no use to the others?
    fn beats(&self, length: f64) -> bool {
        f64::from_bits(self.length.load(Ordering::Relaxed)) <= length
    }

    /// Show the own layout or take a shorter one. True if `best` is new.
    fn trade(&self, best: &mut (f64, Vec<Pose>)) -> bool {
        if Instant::now() < self.from {
            return false;
        }
        let mut top = self.best.lock().unwrap_or_else(|e| e.into_inner());
        if best.0 <= top.0 {
            if best.0 < top.0 {
                top.clone_from(best);
                self.length.store(best.0.to_bits(), Ordering::Relaxed);
            }
            return false;
        }
        best.clone_from(&top);
        true
    }
}

/// The best few places of one move, no two of them alike.
struct Kept {
    found: Vec<(f64, Pose)>,
    near: f64,
    period: Option<f64>,
}

impl Kept {
    fn limit(&self) -> f64 {
        self.found.get(KEEP - 1).map_or(f64::INFINITY, |f| f.0)
    }

    fn add(&mut self, v: f64, p: Pose) {
        if v >= self.limit() {
            return;
        }
        let wrap = |d: f64, all: f64| d - (d / all).round() * all;
        let same = |q: &Pose| {
            let dx = self.period.map_or(q.x - p.x, |l| wrap(q.x - p.x, l));
            dx.abs() < self.near
                && (q.y - p.y).abs() < self.near
                && wrap(q.a - p.a, TAU).abs() < 0.02
        };
        if let Some(k) = self.found.iter().position(|f| same(&f.1)) {
            if v >= self.found[k].0 {
                return;
            }
            self.found.remove(k);
        }
        let at = self.found.partition_point(|f| f.0 <= v);
        self.found.insert(at, (v, p));
        self.found.truncate(KEEP);
    }
}

/// One end of the sheet: loose pieces against the edge at x = 0.
#[derive(Clone)]
struct End {
    /// From the edge to the line where the untouched cells begin.
    front: f64,
    placed: Vec<(usize, Pose)>,
}

/// A repeating cell with both of its ends packed.
pub(crate) struct Repeat {
    shapes: Vec<Shape>,
    height: f64,
    period: f64,
    /// One set. Its half-turned copy completes the cell.
    set: Vec<(usize, Pose)>,
    /// Sets in each end.
    sets: usize,
    /// Ends for a cut at the middle of the cell copy and half a period later.
    ends: [End; 2],
}

/// The cell as a list of centers from 0 to one period, for a cut `half` times
/// half a period to the right.
fn laid_out(set: &[(usize, Pose)], period: f64, height: f64, half: usize) -> Vec<(usize, Pose)> {
    let place = |p: Pose| Pose {
        x: p.x.rem_euclid(period),
        ..p
    };
    set.iter()
        .flat_map(|&(t, p)| {
            let p = moved(&p, -0.5 * period * half as f64, 0.);
            [(t, place(p)), (t, place(turned(&p, height)))]
        })
        .collect()
}

/// Copies of the cell with centers in a range.
fn copies(cell: &[(usize, Pose)], period: f64, from: f64, to: f64) -> Vec<(usize, Pose)> {
    let last = (to / period).ceil().max(0.) as usize;
    (0..=last)
        .flat_map(|k| {
            cell.iter()
                .map(move |&(t, p)| (t, moved(&p, k as f64 * period, 0.)))
        })
        .filter(|(_, p)| p.x >= from && p.x < to)
        .collect()
}

/// The real edges must keep the gap of the task by this much.
const SAFE_MM: f64 = 5e-4;
// The strict check allows 1e-9 after rounding to ten decimals.
const EPS: f64 = 5e-10;
/// What a pair that came too close keeps beyond the clearance it lacked.
const MORE_MM: f64 = 0.01;
const REPAIRS: usize = 8;

struct Search<'a> {
    inst: &'a Instance,
    shapes: &'a [Shape],
    forms: &'a [Form],
    #[cfg(test)]
    opts: &'a PeriodOptions,
}

impl Search<'_> {
    /// The densest cell of one run, by its period.
    fn cell(&self, seed: u64, clock: Clock, team: &Team) -> Option<(f64, Vec<(usize, Pose)>)> {
        let (inst, height) = (self.inst, self.inst.w);
        let mut set = Vec::new();
        for (t, piece) in inst.types().iter().enumerate() {
            let upright = |a: &&f64| {
                let b = self.forms[t].bounds(&Pose::new(0., 0., **a));
                b[3] - b[2] <= height + EPS
            };
            let angle = *self.forms[t].angles.iter().find(upright)?;
            set.extend((0..piece.qty).map(|_| (t, Pose::new(0., 0.5 * height, angle))));
        }
        let (free, length) = (set.len(), 2. * inst.set_area() / (0.5 * height));
        let mut pack = Pack::new(self, set, free, true, length, seed);
        for i in 0..free {
            if clock.out() {
                return None;
            }
            if let Some(p) = (0..50).find_map(|_| pack.sample(i, None)) {
                pack.pose[i] = p;
            }
        }
        let (period, pose) = pack.compress(&clock, Some(team))?;
        Some((period, pack.kind.into_iter().zip(pose).collect()))
    }

    /// Sets per end, so that all pieces that ever get loose are among them.
    fn end_sets(&self, period: f64, set: &[(usize, Pose)]) -> usize {
        let unit = 0.5 * period;
        let most = (0.5 * self.inst.l / unit) as usize;
        let cells = [0, 1].map(|half| laid_out(set, period, self.inst.w, half));
        let holds_all = |k: &usize| {
            let from = *k as f64 * unit;
            let rest = cells
                .iter()
                .flat_map(|cell| copies(cell, period, from, from + period));
            rest.into_iter().all(|x| self.left(&x) >= REACH_MM[1])
        };
        (1..most).find(holds_all).unwrap_or(most.max(1))
    }

    fn left(&self, (t, p): &(usize, Pose)) -> f64 {
        self.forms[*t].bounds(p)[0]
    }

    /// Untouched cells, cut at a center of symmetry and moved to the edge.
    fn cut_off(&self, cell: &[(usize, Pose)], period: f64, sets: usize) -> End {
        let front = 0.5 * period * sets as f64;
        let all = copies(cell, period, 0., front + period);
        let low = all
            .iter()
            .map(|x| self.left(x))
            .fold(f64::INFINITY, f64::min);
        let own = all.into_iter().filter(|x| x.1.x < front);
        End {
            front: front - low,
            placed: own.map(|(t, p)| (t, moved(&p, -low, 0.))).collect(),
        }
    }

    /// Press an end against the edge while the cells behind it stand.
    #[allow(clippy::too_many_arguments)]
    fn press(
        &self,
        cell: &[(usize, Pose)],
        period: f64,
        sets: usize,
        start: &End,
        reach: f64,
        seed: u64,
        clock: Clock,
        team: Option<&Team>,
    ) -> Option<End> {
        if clock.out() {
            return None;
        }
        let front = 0.5 * period * sets as f64;
        let shift = start.front - front;
        let loose = |x: &(usize, Pose)| self.left(x) < reach + shift;
        let (mut placed, fixed): (Vec<_>, Vec<_>) = start.placed.iter().partition(|x| loose(x));
        let free = placed.len();
        if free == 0 {
            return None;
        }
        let right = placed.iter().map(|(t, p)| self.forms[*t].bounds(p)[1]);
        let room = right.fold(0., f64::max) + ROOM_MM;
        placed.extend(fixed);
        // Loose pieces stay left of `room`, so nothing behind it matters.
        let widest = self.forms.iter().map(|f| f.diameter).fold(0., f32::max);
        let until = (room - shift).max(front) + f64::from(widest);
        // Most copies behind are dropped again, but do not even list too many.
        let listed = ((until - front) / period + 2.) * cell.len() as f64;
        if placed.len() > MAX_END_PIECES || listed > 50. * MAX_END_PIECES as f64 {
            return None;
        }
        let behind = copies(cell, period, front, until);
        let behind = behind.iter().map(|(t, p)| (*t, moved(p, shift, 0.)));
        placed.extend(behind.filter(|x| self.left(x) < room + self.inst.gap + MORE_MM));
        if placed.len() > MAX_END_PIECES {
            return None;
        }
        let mut pack = Pack::new(self, placed, free, false, room, seed);
        let (length, pose) = pack.compress(&clock, team)?;
        let packed = pack.kind.into_iter().zip(pose);
        Some(End {
            front: start.front + length - room,
            placed: packed.take(start.placed.len()).collect(),
        })
    }

    /// Both kinds of ends: many short searches from the plain cut, then a long
    /// one from the best of them.
    fn ends(
        &self,
        period: f64,
        set: &[(usize, Pose)],
        sets: usize,
        threads: usize,
        seed: u64,
        clock: Clock,
    ) -> [End; 2] {
        let begin = Instant::now();
        let total = clock.end.saturating_duration_since(begin).as_secs_f64();
        let cells = [0, 1].map(|half| laid_out(set, period, self.inst.w, half));
        let plain = [0, 1].map(|half: usize| self.cut_off(&cells[half], period, sets));
        let best = [0, 1].map(|half: usize| Mutex::new(plain[half].clone()));
        let get = |half: usize| best[half].lock().unwrap_or_else(|e| e.into_inner()).clone();
        let at = |share: f64| begin + Duration::from_secs_f64(share * total);
        let keep = |half: usize, end: Option<End>| {
            let mut best = best[half].lock().unwrap_or_else(|e| e.into_inner());
            if let Some(end) = end.filter(|e| e.front < best.front) {
                *best = end;
            }
        };
        let least = 2usize.div_ceil(threads);
        let rounds = ((END_SHARE * total / END_RUN_S) as usize).max(least);
        parallel(rounds * threads, threads, |i| {
            #[cfg(test)]
            self.opts.inject("short", i);
            let half = i % 2;
            let share = END_SHARE * (i / threads + 1) as f64 / rounds as f64;
            let clock = Clock {
                end: at(share),
                ..clock
            };
            let (cell, start, seed) = (&cells[half], &plain[half], seed + i as u64);
            let end = self.press(cell, period, sets, start, REACH_MM[0], seed, clock, None);
            keep(half, end);
        });
        // An even count of sets needs only the better kind.
        let starts = [get(0), get(1)];
        let (half, m) = self.next_count(period, sets, [starts[0].front, starts[1].front]);
        let goal = if m % 2 == 0 { [half; 2] } else { [0, 1] };
        let teams = [0, 1].map(|_: usize| Team::new(at(END_SHARE + ALONE * (1. - END_SHARE))));
        parallel(least * threads, threads, |i| {
            #[cfg(test)]
            self.opts.inject("long", i);
            let half = goal[i % 2];
            let share = END_SHARE + (1. - END_SHARE) * (i / threads + 1) as f64 / least as f64;
            let clock = Clock {
                end: at(share),
                ..clock
            };
            let (cell, start, team) = (&cells[half], &starts[half], &teams[half]);
            let seed = seed + 1000 + i as u64;
            let end = self.press(
                cell,
                period,
                sets,
                start,
                REACH_MM[1],
                seed,
                clock,
                Some(team),
            );
            keep(half, end);
        });
        [get(0), get(1)]
    }

    /// The better cut for the shortest strip that is too long for the sheet, and
    /// its number of sets.
    fn next_count(&self, period: f64, sets: usize, fronts: [f64; 2]) -> (usize, usize) {
        let cut = |m: usize| cut(period, sets, fronts, m);
        let m = (2 * sets..).find(|&m| cut(m).1 > self.inst.l);
        m.map_or((0, 1), |m| (cut(m).0, m))
    }
}

/// The better first cut for `m` sets and the length of that strip.
fn cut(period: f64, sets: usize, fronts: [f64; 2], m: usize) -> (usize, f64) {
    let middle = 0.5 * period * (m as f64 - 2. * sets as f64);
    let length = |half: usize| fronts[half] + middle + fronts[(half + m) % 2];
    let half = usize::from(length(1) < length(0));
    (half, length(half))
}

/// Can one set and its half-turned copy fill the height? Tiny sets cannot: a
/// period is at least as long as the largest piece is wide. And there is no
/// room for repeats with very few sets or with very long pieces.
const MIN_WIDTHS: f64 = 1.2;
const MIN_SETS: usize = 3;

fn suits(inst: &Instance, shapes: &[Shape]) -> bool {
    let width = |s: &Shape| s.mbr.w.min(s.mbr.h);
    let widest = shapes.iter().map(width).fold(0., f64::max);
    inst.n_max() >= MIN_SETS
        && shapes.iter().all(|s| s.mbr.w.max(s.mbr.h) <= 0.5 * inst.l)
        && 2. * inst.set_area() / inst.w >= MIN_WIDTHS * widest
}

// Reject unsupported rotations before spawning workers. An empty vector here
// means the reference angle search is unrestricted.
fn usable_angles(inst: &Instance) -> Option<Vec<Vec<f64>>> {
    inst.types()
        .iter()
        .map(|t| {
            if t.radius.is_some() || t.rot == Rot::Free {
                return Some(Vec::new());
            }
            let Rot::List(list) = &t.rot else { return None };
            let angles: Vec<_> = list
                .iter()
                .map(|d| (d % 360.).to_radians().rem_euclid(TAU))
                .filter(|&a| t.rot.allows(a) && t.rot.allows(a + PI))
                .collect();
            (!angles.is_empty()).then_some(angles)
        })
        .collect()
}

struct Prepared {
    shapes: Vec<Shape>,
    angles: Vec<Vec<f64>>,
}

// Both tile scheduling and find use this gate. Count every type before
// allocating any fields, including the circumscribed polygon of each disk.
fn preflight(inst: &Instance) -> Option<Prepared> {
    if inst.gap > 2.5 || inst.types().iter().map(|t| u64::from(t.qty)).sum::<u64>() > 200 {
        return None;
    }
    let corners = |t: &crate::PieceType| t.radius.map_or(t.verts.len(), |_| CIRCLE_CORNERS);
    let long = |t: &crate::PieceType| matches!(&t.rot, Rot::List(a) if a.len() > MAX_ANGLES);
    if inst.l.max(inst.w) > MAX_SHEET_MM || inst.types().iter().any(long) {
        return None;
    }
    if inst.types().iter().any(|t| corners(t) > MAX_CORNERS)
        || inst.types().iter().map(corners).sum::<usize>() > 10 * MAX_CORNERS
    {
        return None;
    }
    let angles = usable_angles(inst)?;
    let shapes = shape::prepare(inst);
    if !suits(inst, &shapes) {
        return None;
    }
    let mut remaining = MAX_FIELD_NODES;
    let mut evaluations = MAX_FIELD_EDGE_EVALS;
    for (shape, usable) in shapes.iter().zip(&angles) {
        if shape.mbr.w.min(shape.mbr.h) < 1. {
            return None;
        }
        let verts = Form::vertices(shape);
        // The cell search needs one start angle that fits the height.
        let upright = |a: &f64| {
            let (sin, cos) = a.sin_cos();
            let b = geom::Bounds::of(verts.iter().map(|&v| geom::rotate(v, (sin, cos))));
            b.size()[1] <= inst.w + EPS
        };
        if !Form::angles(shape, usable).iter().any(upright) {
            return None;
        }
        let [nx, ny] = Field::dimensions(geom::Bounds::of(verts.iter().copied()));
        let nodes = nx.checked_mul(ny)?;
        remaining = remaining.checked_sub(nodes)?;
        evaluations = evaluations.checked_sub(nodes.checked_mul(verts.len())?)?;
    }
    Some(Prepared { shapes, angles })
}

pub(crate) fn serves(inst: &Instance) -> bool {
    preflight(inst).is_some()
}

pub(crate) fn find(
    inst: &Instance,
    opts: &PeriodOptions,
    seed: u64,
    clock: Clock,
) -> Option<Repeat> {
    if clock.out() {
        return None;
    }
    let begin = Instant::now();
    let Prepared { shapes, angles } = preflight(inst)?;
    let threads = opts.threads;
    let forms: Vec<_> = parallel(shapes.len(), threads, |i| {
        Form::new(&shapes[i], &angles[i], clock)
    })
    .into_iter()
    .map(Option::flatten)
    .collect::<Option<_>>()?;
    if clock.out() {
        return None;
    }
    let search = Search {
        inst,
        shapes: &shapes,
        forms: &forms,
        #[cfg(test)]
        opts,
    };
    let until = |s: f64| Clock {
        end: clock.end.min(begin + Duration::from_secs_f64(s)),
        ..clock
    };
    let runs = opts.runs();
    let run_s = opts.cell_s / runs as f64;
    let teams: Vec<_> = (0..runs)
        .map(|r| Team::new(until(run_s * (r as f64 + ALONE)).end))
        .collect();
    let shorter = |a: &Option<(f64, _)>, b: &Option<(f64, _)>| {
        let period = |c: &Option<(f64, _)>| c.as_ref().map_or(f64::INFINITY, |c| c.0);
        period(a).total_cmp(&period(b))
    };
    let mut cells = Vec::new();
    thread::scope(|s| {
        let (search, teams) = (&search, &teams);
        let workers: Vec<_> = (0..threads)
            .map(|t| {
                s.spawn(move || {
                    #[cfg(test)]
                    opts.inject("cell", t);
                    let run = |r: usize| {
                        let end = until(run_s * (r + 1) as f64);
                        search.cell(seed + (r * threads + t) as u64, end, &teams[r])
                    };
                    (0..runs)
                        .take_while(|_| !clock.out())
                        .map(run)
                        .min_by(shorter)
                        .flatten()
                })
            })
            .collect();
        for worker in workers {
            match worker.join() {
                Ok(cell) => cells.push(cell),
                Err(_) => eprintln!("hpfn: a cell search panicked"),
            }
        }
    });
    if clock.cancel.load(Ordering::Relaxed) {
        return None;
    }
    let (period, set) = cells.into_iter().min_by(shorter).flatten()?;
    let sets = search.end_sets(period, &set);
    let end = until(begin.elapsed().as_secs_f64() + opts.cap_s);
    let ends = search.ends(period, &set, sets, threads, seed + 1000, end);
    if clock.cancel.load(Ordering::Relaxed) {
        return None;
    }
    Some(Repeat {
        shapes,
        height: inst.w,
        period,
        set,
        sets,
        ends,
    })
}

impl Repeat {
    pub fn period(&self) -> f64 {
        self.period
    }

    /// Fronts of the two kinds of ends, compared with untouched cells.
    pub fn extra(&self) -> [f64; 2] {
        [0, 1].map(|i| self.ends[i].front - 0.5 * self.period * self.sets as f64)
    }

    fn fronts(&self) -> [f64; 2] {
        [0, 1].map(|i| self.ends[i].front)
    }

    // End savings can exceed a whole period. Use the actual cut length
    // before allocating, and skip cuts that lose pieces at a symmetry line.
    pub fn count(&self, length: f64, limit: usize) -> usize {
        (2 * self.sets..=limit)
            .rev()
            .find(|&m| self.length(m) <= length && self.strip(m).is_some())
            .unwrap_or(0)
    }

    pub fn length(&self, m: usize) -> f64 {
        cut(self.period, self.sets, self.fronts(), m).1
    }

    pub fn solution(&self, inst: &Instance, m: usize) -> Option<(f64, Solution)> {
        let (length, placed) = self.strip(m)?;
        let sol = number(inst, &self.shapes, &placed);
        inst.allows_poses(&sol.placements).then_some((length, sol))
    }

    /// Length and pieces of a strip of `m` sets. None for the few sets of very
    /// large pieces, where the two ends would meet.
    fn strip(&self, m: usize) -> Option<(f64, Vec<(usize, Pose)>)> {
        if m < 2 * self.sets {
            return None;
        }
        let (half, length) = cut(self.period, self.sets, self.fronts(), m);
        let front = 0.5 * self.period * self.sets as f64;
        let cell = laid_out(&self.set, self.period, self.height, half);
        let mut placed = self.ends[half].placed.clone();
        let last = 0.5 * self.period * m as f64 - front;
        let shift = self.ends[half].front - front;
        let middle = copies(&cell, self.period, front, last);
        placed.extend(middle.into_iter().map(|(t, p)| (t, moved(&p, shift, 0.))));
        let right = &self.ends[(half + m) % 2].placed;
        placed.extend(
            right
                .iter()
                .map(|(t, p)| (*t, moved(&turned(p, self.height), length, 0.))),
        );
        (placed.len() == m * self.set.len()).then_some((length, placed))
    }
}

#[cfg(test)]
pub(crate) fn triangle_and_l() -> Instance {
    crate::io::parse_instance(
        r#"{"L":3000,"W":400,"pieces":[
            {"id":"a","quantity":2,"vertices":[[0,0],[190,0],[0,250]]},
            {"id":"b","quantity":1,"vertices":[[0,0],[120,0],[120,60],[60,60],[60,180],[0,180]]}]}"#,
    )
    .unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        io::{emit, parse_instance},
        solve::checked,
        validate::{Mode, validate},
    };
    use std::sync::atomic::AtomicBool;

    #[test]
    fn strips_of_a_repeating_cell_keep_the_gap_and_every_set() {
        let inst = triangle_and_l();
        let opts = PeriodOptions {
            threads: 2,
            cell_s: 4.,
            run_s: 2.,
            cap_s: 2.,
            ..options()
        };
        let cancel = AtomicBool::new(false);
        let clock = Clock {
            end: Instant::now() + Duration::from_secs(60),
            cancel: &cancel,
        };
        let repeat = find(&inst, &opts, 1, clock).unwrap();
        assert!(2. * inst.set_area() / (repeat.period() * inst.w) > 0.5);
        let least = 2 * repeat.sets;
        let most = repeat.count(inst.l, inst.n_max());
        assert!(most > least);
        // The two kinds of cuts take turns, so look at an odd and an even count.
        for m in [most - 1, most] {
            let (length, placed) = repeat.strip(m).unwrap();
            assert!(length <= inst.l);
            assert_eq!(placed.len(), 3 * m);
            let layout = checked(&inst, number(&inst, &repeat.shapes, &placed)).unwrap();
            assert_eq!(layout.0, m);
        }
        assert!(repeat.strip(most + 1).unwrap().0 > inst.l);
        assert!(repeat.strip(least - 1).is_none());
    }

    #[test]
    fn a_cell_that_cannot_stand_upright_is_no_cell() {
        let inst = Instance::new(900., 100., 1., vec![rectangle(150., 150., Rot::Free)]);
        assert!(suits(&inst, &shape::prepare(&inst)));
        let cancel = AtomicBool::new(false);
        let clock = Clock {
            end: Instant::now() + Duration::from_secs(5),
            cancel: &cancel,
        };
        let opts = PeriodOptions {
            cell_s: 1.,
            ..options()
        };
        assert!(find(&inst, &opts, 1, clock).is_none());
    }

    fn rectangle(w: f64, h: f64, rot: Rot) -> crate::PieceType {
        crate::PieceType {
            id: "rect".into(),
            qty: 1,
            radius: None,
            rot,
            verts: vec![[0., 0.], [w, 0.], [w, h], [0., h]],
        }
    }

    #[test]
    fn relocate_orders_every_pair_by_current_weight_and_scale() {
        for cell in [true, false] {
            for rot in [Rot::Free, Rot::List(vec![0., 180.])] {
                let inst = Instance::new(900., 50., 1., vec![rectangle(60., 40., rot)]);
                let Prepared { shapes, angles } = preflight(&inst).unwrap();
                let clock = Clock {
                    end: Instant::now() + Duration::from_secs(5),
                    cancel: &AtomicBool::new(false),
                };
                let forms = [Form::new(&shapes[0], &angles[0], clock).unwrap()];
                let stage = Search {
                    inst: &inst,
                    shapes: &shapes,
                    forms: &forms,
                    opts: &options(),
                };
                let p = Pose::new(0., inst.w / 2., 0.);
                let free = if cell { 4 } else { 2 };
                let mut pack = Pack::new(&stage, vec![(0, p); 4], free, cell, 300., 1);
                assert_eq!(pack.pair_order, [0, 1, 2, 3]);
                // Products [6, 2, 9, 4] then [2, 8, 1, 6]. Weight alone ranks
                // index 3 first in both rows. End pieces 2 and 3 are frozen.
                pack.weight[..8].copy_from_slice(&[3., 2., 1., 4., 2., 1., 1., 3.]);
                pack.scale[..8].copy_from_slice(&[2., 1., 9., 1., 1., 8., 1., 2.]);
                for (i, order) in [(0, [2, 0, 3, 1]), (1, [1, 3, 0, 2])] {
                    pack.relocate(i);
                    assert_eq!(pack.pair_order, order);
                    let b = pack.form(i).bounds(&p);
                    let term = |j| {
                        let k = i * pack.kind.len() + j;
                        pack.pair(i, &p, &b, j) * pack.weight[k] * pack.scale[k]
                    };
                    assert!(term(if cell { i } else { free }) > 0.);
                    let outside = pack.out_weight[i] * pack.outside(i, &b);
                    let natural = outside + (0..pack.kind.len()).map(term).sum::<f64>();
                    let full = pack.cost(i, &p, f64::INFINITY);
                    assert!((full - natural).abs() <= 1e-9 * natural);
                    for limit in [0., natural * 0.5, natural * 1.01] {
                        assert_eq!(pack.cost(i, &p, limit) < limit, natural < limit);
                    }
                    if i == 0 {
                        // A cutoff inside the first heavy pair proves cost uses the order.
                        let limit = outside + term(2) / 2.;
                        assert_eq!(pack.cost(i, &p, limit), outside + term(2));
                    }
                }
            }
        }
    }

    #[test]
    fn exact_height_quarter_and_half_turns() {
        for (w, h, angles) in [(10., 200., vec![90., 270.]), (200., 10., vec![0., 180.])] {
            let inst = Instance::new(2000., 10., 1., vec![rectangle(w, h, Rot::List(angles))]);
            let repeat = search(&inst, options()).expect("exact-height rectangle fits");
            strict(&inst, &repeat);
        }
    }

    fn options() -> PeriodOptions {
        PeriodOptions::new(2, 0.65, 0.35)
    }

    fn search(inst: &Instance, opts: PeriodOptions) -> Option<Repeat> {
        find(
            inst,
            &opts,
            1,
            Clock {
                end: Instant::now() + Duration::from_secs_f64(opts.cell_s + opts.cap_s),
                cancel: &AtomicBool::new(false),
            },
        )
    }

    fn fixture() -> Instance {
        parse_instance(
            r#"{"L":2000,"W":110,"pieces":[{"id":"p","quantity":1,
            "vertices":[[0,0],[100,0],[105,80],[5,80]]}]}"#,
        )
        .unwrap()
    }

    fn strict(inst: &Instance, repeat: &Repeat) -> Solution {
        let n = repeat.count(inst.l, inst.n_max());
        assert!(n > 0);
        let (_, sol) = repeat.solution(inst, n).unwrap();
        let r = validate(inst, &emit(inst, &sol), Mode::Strict).unwrap();
        assert_eq!((r.ne, r.n_valid), (0, n));
        assert!(sol.placements.iter().all(|p| (0.0..TAU).contains(&p.theta)));
        assert!(inst.allows_poses(&sol.placements));
        sol
    }

    #[test]
    fn legal_half_turns_and_gaps() {
        for (gap, partner) in [(0.5, 180.), (1., 180.004), (2., 180.)] {
            let mut inst = fixture();
            inst.gap = gap;
            inst.set_rotation(0, Rot::List(vec![0., partner]));
            let mut sol = strict(&inst, &search(&inst, options()).unwrap());
            if partner == 180. {
                assert!(
                    sol.placements
                        .iter()
                        .all(|p| p.theta == 0. || p.theta == PI)
                );
            }
            sol.placements[0].theta = 0.25;
            assert!(!inst.allows_poses(&sol.placements));
            assert!(
                validate(&inst, &emit(&inst, &sol), Mode::Strict)
                    .unwrap()
                    .ne
                    > 0
            );
        }
    }

    #[test]
    fn mixed_rotations_and_circles() {
        for second in [
            r#""vertices":[[0,0],[50,0],[50,45],[0,45]]"#,
            r#""radius":25"#,
        ] {
            let mut inst = parse_instance(&format!(
                r#"{{"L":2600,"W":120,"pieces":[
                {{"id":"p","quantity":1,"vertices":[[0,0],[80,0],[80,90],[0,90]]}},
                {{"id":"q","quantity":1,{second}}}]}}"#
            ))
            .unwrap();
            inst.set_rotation(0, Rot::List(vec![90., 270.]));
            if inst.types()[1].radius.is_some() {
                inst.set_rotation(1, Rot::Range { min: 0., max: 10. });
            }
            strict(&inst, &search(&inst, options()).unwrap());
        }
    }

    #[test]
    fn split_runs_and_survive_poisoned_sharing() {
        assert_eq!(PeriodOptions::new(2, 134., 12.).runs(), 1);
        assert_eq!(PeriodOptions::new(2, 135., 12.).runs(), 2);
        let team = Team::new(Instant::now());
        let mut best = (10., vec![Pose::new(1., 2., 0.)]);
        team.trade(&mut best);
        let results = parallel(3, 2, |i| {
            if i == 1 {
                let _guard = team.best.lock().unwrap();
                panic!("failed while sharing");
            }
            i
        });
        assert_eq!(results, [Some(0), None, Some(2)]);
        let mut other = (15., Vec::new());
        assert!(team.trade(&mut other));
        assert_eq!((other.0, other.1[0].x), (10., 1.));
    }

    #[test]
    fn fit_checks_strip_and_both_end_lengths() {
        // Two short ends save four half-periods, beyond the old +2 estimate.
        let pose = Pose::new(2., 1., 0.);
        let end = End {
            front: 5.,
            placed: vec![(0, pose); 3],
        };
        let mut repeat = Repeat {
            shapes: Vec::new(),
            height: 2.,
            period: 10.,
            set: vec![(0, pose)],
            sets: 3,
            ends: [end.clone(), end],
        };
        assert_eq!(repeat.count(30., 12), 10);
        assert_eq!(repeat.count(30., 9), 9);
        // A missing piece in the second end rules out odd cuts.
        repeat.ends[1].placed.pop();
        assert_eq!(repeat.count(30., 9), 8);
        assert_eq!(repeat.count(9., 10), 0);
    }

    #[test]
    fn preflight_refusals() {
        let mut inst = fixture();
        for rot in [
            Rot::List(vec![0., 90.]),
            Rot::List(vec![]),
            Rot::Range { min: 0., max: 360. },
        ] {
            inst.set_rotation(0, rot);
            let start = Instant::now();
            assert!(search(&inst, options()).is_none());
            assert!(start.elapsed() < Duration::from_millis(250));
        }
        let mut inst = fixture();
        inst.gap = 3.;
        assert!(search(&inst, options()).is_none());
        // Only the unpaired zero fits this height.
        let list = |angles| vec![rectangle(200., 10., Rot::List(angles))];
        assert!(!serves(&Instance::new(
            2000.,
            10.,
            1.,
            list(vec![0., 90., 270.])
        )));
        assert!(serves(&Instance::new(2000., 10., 1., list(vec![0., 180.]))));
        let ring = |n: usize| {
            let corner = |i: usize| (TAU * i as f64 / n as f64).sin_cos();
            let mut piece = rectangle(1., 1., Rot::Free);
            piece.verts = (0..n)
                .map(corner)
                .map(|(s, c)| [90. * c, 90. * s])
                .collect();
            Instance::new(3000., 200., 1., vec![piece])
        };
        let mut sheet = ring(100);
        assert!(serves(&sheet));
        sheet.l = MAX_SHEET_MM + 1.;
        assert!(!serves(&sheet));
        let angles = |n: usize| list([0., 180.].repeat(n / 2));
        assert!(serves(&Instance::new(2000., 10., 1., angles(MAX_ANGLES))));
        assert!(!serves(&Instance::new(
            2000.,
            10.,
            1.,
            angles(MAX_ANGLES + 2)
        )));
        assert!(serves(&ring(MAX_CORNERS)));
        assert!(!serves(&ring(MAX_CORNERS + 1)));
    }

    #[test]
    fn preflight_checks_the_short_side_of_each_piece() {
        for (width, accepted) in [(1., true), (0.99, false)] {
            let mut narrow = rectangle(100., width, Rot::Free);
            narrow.id = "narrow".into();
            for v in &mut narrow.verts {
                *v = geom::rotate(*v, (0.8, 0.6));
            }
            let pieces = vec![rectangle(200., 80., Rot::Free), narrow];
            assert_eq!(serves(&Instance::new(2000., 110., 1., pieces)), accepted);
        }
    }

    #[test]
    fn preflight_counts_field_edges_across_types() {
        let ellipse = |i, w: f64, h: f64| crate::PieceType {
            id: format!("ellipse-{i}"),
            verts: (0..96)
                .map(|j| {
                    let (s, c) = (TAU * j as f64 / 96.).sin_cos();
                    [0.5 * w * c, 0.5 * h * s]
                })
                .collect(),
            ..rectangle(w, h, Rot::Free)
        };
        let large = |i| ellipse(i, 1500., 700.);
        let mut pieces = vec![large(0)];
        pieces.extend((1..=20).map(|i| ellipse(i, 1000., 300.)));
        assert!(serves(&Instance::new(20_000., 1500., 1., pieces)));

        // 962 x 462 nodes x 96 edges per type. Eleven fit, twelve exceed 500M.
        for (n, accepted) in [(11, true), (12, false)] {
            let inst = Instance::new(20_000., 1500., 1., (0..n).map(large).collect());
            assert!(suits(&inst, &shape::prepare(&inst)));
            assert_eq!(serves(&inst), accepted);
        }
    }

    #[test]
    fn crowded_ends_keep_the_plain_cut_and_the_clock() {
        let mut thin = rectangle(1., 10., Rot::Free);
        thin.qty = 200;
        let inst = Instance::new(3000., 1000., 1., vec![thin]);
        assert!(serves(&inst));
        let shapes = shape::prepare(&inst);
        let clock = Clock {
            end: Instant::now() + Duration::from_millis(500),
            cancel: &AtomicBool::new(false),
        };
        let forms = [Form::new(&shapes[0], &[], clock).unwrap()];
        let stage = Search {
            inst: &inst,
            shapes: &shapes,
            forms: &forms,
            opts: &options(),
        };
        let set: Vec<_> = (0..200)
            .map(|i| {
                (
                    0,
                    Pose::new(2. + 2.5 * (i % 4) as f64, 10. + 12. * (i / 4) as f64, 0.),
                )
            })
            .collect();
        let cell = laid_out(&set, 24., inst.w, 0);
        let plain = stage.cut_off(&cell, 24., 8);
        assert!(plain.placed.len() > MAX_END_PIECES);
        assert!(
            stage
                .press(&cell, 24., 8, &plain, REACH_MM[0], 1, clock, None)
                .is_none()
        );
        assert!(!clock.out());
        let start = Instant::now();
        let repeat = search(&inst, options());
        assert!(start.elapsed() < Duration::from_millis(1500));
        if let Some(repeat) = repeat {
            strict(&inst, &repeat);
        }
    }

    #[test]
    fn grid_cap_counts_all_types_before_allocation() {
        let strips = |n: usize| {
            let strip = |i| crate::PieceType {
                id: format!("strip-{i}"),
                ..rectangle(10_000., 30., Rot::Free)
            };
            Instance::new(20_000., 20_000., 1., (0..n).map(strip).collect())
        };
        // 6,275 x 44 nodes per type: 181 types need 49,974,100, one more 50,250,200.
        assert!(serves(&strips(181)));
        let inst = strips(182);
        assert!(suits(&inst, &shape::prepare(&inst)));
        assert!(!serves(&inst));
        let start = Instant::now();
        assert!(search(&inst, options()).is_none());
        assert!(start.elapsed() < Duration::from_millis(250));
    }

    #[test]
    fn cancelled_preparation_produces_no_field_or_cell() {
        let inst = fixture();
        assert!(serves(&inst));
        let cancel = AtomicBool::new(true);
        let clock = Clock {
            end: Instant::now() + Duration::from_secs(3),
            cancel: &cancel,
        };
        assert!(Field::new(&inst.types()[0].verts, clock).is_none());
        assert!(find(&inst, &options(), 1, clock).is_none());
    }

    #[test]
    fn large_set_deadline_and_piece_limit() {
        for qty in [150, 201] {
            let mut types = fixture().types().to_vec();
            types[0].qty = qty;
            let inst = Instance::new(10000., 1000., 1., types);
            let start = Instant::now();
            let result = search(&inst, PeriodOptions::new(2, 1., 1.));
            if qty > 200 {
                assert!(result.is_none());
                assert!(start.elapsed() < Duration::from_millis(250));
            }
            assert!(start.elapsed() < Duration::from_secs(3));
        }
    }

    #[test]
    fn surviving_end_jobs_shorten_plain_cuts() {
        let inst = fixture();
        let shapes = shape::prepare(&inst);
        let cancel = AtomicBool::new(false);
        let clock = || Clock {
            end: Instant::now() + Duration::from_millis(500),
            cancel: &cancel,
        };
        let forms = [Form::new(&shapes[0], &[], clock()).unwrap()];
        // Each half-period has 45 mm of slack beyond the 105 mm piece.
        // Use the same valid, loose cell for the control and both failures.
        let period = 300.;
        let set = vec![(0, Pose::new(75., inst.w / 2., 0.))];
        for fail in [None, Some("short"), Some("long")] {
            let opts = PeriodOptions { fail, ..options() };
            let search = Search {
                inst: &inst,
                shapes: &shapes,
                forms: &forms,
                opts: &opts,
            };
            let sets = search.end_sets(period, &set);
            let plain = [0, 1].map(|half| {
                let cell = laid_out(&set, period, inst.w, half);
                search.cut_off(&cell, period, sets).front
            });
            let ends = search.ends(period, &set, sets, opts.threads, 1001, clock());
            assert!(
                ends.iter()
                    .zip(plain)
                    .any(|(end, cut)| end.front < cut - 1.),
                "{fail:?}"
            );
            strict(
                &inst,
                &Repeat {
                    shapes: shape::prepare(&inst),
                    height: inst.w,
                    period,
                    set: set.clone(),
                    sets,
                    ends,
                },
            );
        }
    }

    #[test]
    fn worker_panics_preserve_siblings_and_plain_cuts() {
        let inst = fixture();
        for failure in ["cell", "short", "long", "ends"] {
            let mut opts = options();
            opts.fail = Some(failure);
            let repeat = search(&inst, opts).unwrap();
            strict(&inst, &repeat);
            if failure == "ends" {
                for half in 0..2 {
                    let cell = laid_out(&repeat.set, repeat.period, inst.w, half);
                    let low = cell
                        .iter()
                        .map(|(t, p)| Outline::new(&repeat.shapes[*t], p).bounds.lo[0])
                        .fold(f64::INFINITY, f64::min);
                    assert!((repeat.extra()[half] + low).abs() < 1e-8);
                }
            }
        }
    }
}
