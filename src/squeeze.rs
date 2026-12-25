//! Deterministic rigid-body compaction of an already separated layout.
use crate::{
    Instance, Placement, Solution,
    geom::{self, Bounds, Point, rotate},
};
use serde::Deserialize;

#[derive(Clone, Debug)]
pub struct SqueezeOptions {
    /// Extra clearance above the instance gap, in mm.
    pub gap_margin: f64,
    /// Inset from the sheet edges and moving wall, in mm.
    pub border: f64,
    /// Maximum residual shortfall for a converged state, in mm.
    pub tol: f64,
    /// Initial wall displacement in mm. Failed attempts halve this.
    pub step: f64,
    /// Stop before trying a smaller wall displacement.
    pub min_step: f64,
    /// Projection budget per wall position.
    pub max_sweeps: usize,
    /// Multiplier on inverse inertia. Zero preserves all input angles.
    pub rot_scale: f64,
    /// Multiplier on each constraint correction.
    pub relax: f64,
    /// Extra radius of the candidate search in mm.
    pub skin: f64,
}

impl Default for SqueezeOptions {
    fn default() -> Self {
        Self {
            gap_margin: 3e-4,
            border: 1e-4,
            tol: 1e-4,
            step: 0.25,
            min_step: 0.02,
            max_sweeps: 300,
            rot_scale: 1.,
            relax: 1.,
            skin: 0.6,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SqueezeResult {
    /// Last converged layout, or the input if initialization failed.
    pub solution: Solution,
    pub start_len: f64,
    pub len: f64,
    pub reached: bool,
    /// Successful wall moves, excluding initial relaxation.
    pub steps_ok: usize,
    pub steps_failed: usize,
    pub sweeps: usize,
    pub rebuilds: usize,
}

fn add(a: Point, b: Point) -> Point {
    [a[0] + b[0], a[1] + b[1]]
}

fn sub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1]]
}

fn scale(p: Point, s: f64) -> Point {
    [p[0] * s, p[1] * s]
}

fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

fn mean(points: &[Point]) -> Point {
    let [x, y] = points.iter().copied().fold([0.; 2], add);
    let n = points.len() as f64;
    [x / n, y / n]
}

/// Recover the poses in a contest submission, preserving placement order.
pub fn read_layout(inst: &Instance, text: &str) -> Result<Solution, String> {
    inst.require_rectangle()?;
    #[derive(Deserialize)]
    struct Layout {
        placements: Vec<Item>,
    }
    #[derive(Deserialize)]
    struct Item {
        set_id: u32,
        piece_id: String,
        vertices: Option<Vec<Point>>,
        center: Option<Point>,
    }
    let layout: Layout = serde_json::from_str(text).map_err(|e| format!("layout JSON: {e}"))?;
    let mut placements = Vec::with_capacity(layout.placements.len());
    for item in layout.placements {
        let id = item.piece_id;
        let type_idx = inst
            .types()
            .iter()
            .position(|t| t.id == id)
            .ok_or_else(|| format!("unknown piece id {id:?}"))?;
        let t = &inst.types()[type_idx];
        let (theta, [tx, ty]) = match (t.radius, item.center, item.vertices) {
            (Some(_), Some(c), None) => (0., c),
            (None, None, Some(q)) => {
                let fit = geom::fit(&t.verts, &q)
                    .filter(|f| f.deviation <= 1e-6)
                    .ok_or_else(|| format!("{id}: polygon does not fit"))?;
                (
                    fit.theta,
                    sub(mean(&q), rotate(mean(&t.verts), fit.theta.sin_cos())),
                )
            }
            _ => return Err(format!("{id}: invalid layout geometry")),
        };
        placements.push(Placement {
            type_idx,
            set_id: item.set_id,
            theta,
            tx,
            ty,
        });
    }
    Ok(Solution { placements })
}

#[derive(Clone, Copy)]
pub(crate) struct Pose {
    pub(crate) c: Point,
    pub(crate) theta: f64,
    pub(crate) rot: (f64, f64),
}

pub(crate) struct Body {
    pub(crate) pose: Pose,
    mean: Point,
    local: Vec<Point>,
    radius: f64,
    pub(crate) max_arm: f64,
    inv_mass: f64,
    inv_inertia: f64,
}

impl Body {
    pub(crate) fn new(inst: &Instance, p: &Placement, rot_scale: f64) -> Self {
        let t = &inst.types()[p.type_idx];
        let (mean, local, mass) = match t.radius {
            Some(r) => ([0.; 2], vec![[0.; 2]], std::f64::consts::PI * r * r),
            None => {
                let m = mean(&t.verts);
                (
                    m,
                    t.verts.iter().map(|&v| sub(v, m)).collect(),
                    geom::area(&t.verts),
                )
            }
        };
        let rot = p.theta.sin_cos();
        let c = add([p.tx, p.ty], rotate(mean, rot));
        let arms2 = local.iter().map(|&v| dot(v, v));
        let max_arm = arms2.clone().fold(0., f64::max).sqrt();
        let inertia = mass * (arms2.sum::<f64>() / local.len() as f64);
        Self {
            pose: Pose {
                c,
                theta: p.theta,
                rot,
            },
            mean,
            local,
            radius: t.radius.unwrap_or(0.),
            max_arm,
            inv_mass: 1. / mass,
            inv_inertia: if inertia > 0. {
                rot_scale / inertia
            } else {
                0.
            },
        }
    }

    fn world(&self, i: usize) -> Point {
        add(self.pose.c, rotate(self.local[i], self.pose.rot))
    }

    fn write_pose(&self, p: &mut Placement) {
        p.theta = self.pose.theta;
        [p.tx, p.ty] = sub(self.pose.c, rotate(self.mean, self.pose.rot));
    }

    pub(crate) fn motion(&self, from: Pose) -> f64 {
        let d = sub(self.pose.c, from.c);
        dot(d, d).sqrt() + (self.pose.theta - from.theta).abs() * self.max_arm
    }

    fn weight(&self, p: Point, n: Point) -> (f64, f64) {
        let [x, y] = sub(p, self.pose.c);
        let torque = x * n[1] - y * n[0];
        (
            self.inv_mass + torque * torque * self.inv_inertia,
            torque * self.inv_inertia,
        )
    }

    fn apply(&mut self, n: Point, angular: f64, lambda: f64) {
        self.pose.c = add(self.pose.c, scale(n, lambda * self.inv_mass));
        if angular != 0. {
            self.pose.theta += lambda * angular;
            self.pose.rot = self.pose.theta.sin_cos();
        }
    }
}

fn closest(p: Point, a: Point, b: Point) -> Point {
    let ab = sub(b, a);
    let length2 = dot(ab, ab);
    if length2 == 0. {
        return a;
    }
    let t = (dot(sub(p, a), ab) / length2).clamp(0., 1.);
    add(a, scale(ab, t))
}

pub(crate) struct Feature {
    a: usize,
    b: usize,
    vertex: usize,
    edge: usize,
    // Horizontal displacement of b's image relative to a.
    shift: f64,
}

pub(crate) struct Snapshot {
    pub(crate) index: usize,
    points: Vec<Point>,
    radius: f64,
    pub(crate) bounds: Bounds,
}

impl Snapshot {
    pub(crate) fn new(index: usize, body: &Body) -> Self {
        let points: Vec<_> = (0..body.local.len()).map(|i| body.world(i)).collect();
        let radius = body.radius;
        let mut bounds = Bounds::of(points.iter().copied());
        bounds.lo = sub(bounds.lo, [radius; 2]);
        bounds.hi = add(bounds.hi, [radius; 2]);
        Self {
            index,
            points,
            radius,
            bounds,
        }
    }

    fn overlaps(&self, b: &Self) -> bool {
        self.distance(b) == 0.
    }

    pub(crate) fn distance(&self, b: &Self) -> f64 {
        let (p, q) = (&self.points, &b.points);
        match (self.radius, b.radius) {
            (0., 0.) => geom::polygon_distance(p, q),
            (r, 0.) => geom::circle_polygon_distance(p[0], r, q),
            (0., s) => geom::circle_polygon_distance(q[0], s, p),
            (r, s) => geom::circle_distance(p[0], r, q[0], s),
        }
    }

    pub(crate) fn shifted(&self, dx: f64) -> Self {
        let mut bounds = self.bounds;
        bounds.lo[0] += dx;
        bounds.hi[0] += dx;
        Self {
            index: self.index,
            points: self.points.iter().map(|&[x, y]| [x + dx, y]).collect(),
            radius: self.radius,
            bounds,
        }
    }

    pub(crate) fn collect(&self, b: &Self, limit: f64, shift: f64, features: &mut Vec<Feature>) {
        let reach = limit + self.radius + b.radius;
        for (edge, (u, v)) in geom::edges(&b.points).enumerate() {
            let lo = [u[0].min(v[0]) - reach, u[1].min(v[1]) - reach];
            let hi = [u[0].max(v[0]) + reach, u[1].max(v[1]) + reach];
            for (vertex, &p) in self.points.iter().enumerate() {
                if p[0] < lo[0] || p[0] > hi[0] || p[1] < lo[1] || p[1] > hi[1] {
                    continue;
                }
                let d = sub(p, closest(p, u, v));
                if dot(d, d) < reach * reach {
                    features.push(Feature {
                        a: self.index,
                        b: b.index,
                        vertex,
                        edge,
                        shift,
                    });
                }
            }
        }
    }
}

#[derive(Default)]
struct Candidates {
    built_at: Vec<Pose>,
    features: Vec<Feature>,
}

impl Candidates {
    fn stale(&self, bodies: &[Body], skin: f64) -> bool {
        self.built_at.len() != bodies.len()
            || bodies
                .iter()
                .zip(&self.built_at)
                .any(|(b, &old)| b.motion(old) > skin / 2.)
    }

    fn build(&mut self, bodies: &[Body], limit: f64) {
        self.features.clear();
        self.built_at.clear();
        self.built_at.extend(bodies.iter().map(|b| b.pose));
        nearby(bodies, limit, |a, b| {
            a.collect(b, limit, 0., &mut self.features);
            b.collect(a, limit, 0., &mut self.features);
            true
        });
    }
}

fn nearby(
    bodies: &[Body],
    limit: f64,
    mut visit: impl FnMut(&Snapshot, &Snapshot) -> bool,
) -> bool {
    let mut views: Vec<_> = bodies
        .iter()
        .enumerate()
        .map(|(i, b)| Snapshot::new(i, b))
        .collect();
    views.sort_by(|a, b| a.bounds.lo[0].total_cmp(&b.bounds.lo[0]));
    for (i, a) in views.iter().enumerate() {
        for b in &views[i + 1..] {
            if b.bounds.lo[0] - a.bounds.hi[0] > limit {
                break;
            }
            if a.bounds.distance2(b.bounds) <= limit * limit && !visit(a, b) {
                return false;
            }
        }
    }
    true
}

fn separated(bodies: &[Body]) -> bool {
    nearby(bodies, 0., |a, b| !a.overlaps(b))
}

// A zero relaxation factor measures the final residual without moving anything.
// Later corrections in a Gauss-Seidel pass can reopen an earlier constraint.
pub(crate) fn sweep<const PERIODIC: bool>(
    bodies: &mut [Body],
    features: &[Feature],
    gap: f64,
    [wall, width]: Point,
    border: f64,
    relax: f64,
) -> f64 {
    let mut worst = 0.0_f64;
    for &Feature {
        a,
        b,
        vertex,
        edge,
        shift,
    } in features
    {
        let p = bodies[a].world(vertex);
        // Work in b's frame to keep its torque arm independent of the image.
        let local_p = if PERIODIC { sub(p, [shift, 0.]) } else { p };
        let q = closest(
            local_p,
            bodies[b].world(edge),
            bodies[b].world((edge + 1) % bodies[b].local.len()),
        );
        let delta = sub(local_p, q);
        let dist = dot(delta, delta).sqrt();
        let shortfall = gap - (dist - bodies[a].radius - bodies[b].radius);
        if shortfall <= 0. {
            continue;
        }
        worst = worst.max(shortfall);
        if dist < 1e-12 || relax == 0. {
            continue;
        }
        let n = scale(delta, 1. / dist);
        let (wa, spin_a) = bodies[a].weight(p, n);
        let (wb, spin_b) = bodies[b].weight(q, n);
        let lambda = relax * shortfall / (wa + wb);
        if PERIODIC && a == b {
            // One rigid body. Translation cancels and the torques combine.
            bodies[a].apply([0.; 2], spin_a - spin_b, lambda);
            continue;
        }
        bodies[a].apply(n, spin_a, lambda);
        bodies[b].apply(n, spin_b, -lambda);
    }
    for body in bodies.iter_mut() {
        let inset = border + body.radius;
        let walls = [
            ([1., 0.], inset),
            ([0., 1.], inset),
            ([0., -1.], inset - width),
            ([-1., 0.], inset - wall),
        ];
        let walls = if PERIODIC { &walls[1..3] } else { &walls[..] };
        for i in 0..body.local.len() {
            let mut p = body.world(i);
            for &(n, limit) in walls {
                let shortfall = limit - dot(p, n);
                if shortfall <= 0. {
                    continue;
                }
                worst = worst.max(shortfall);
                if relax != 0. {
                    let (w, spin) = body.weight(p, n);
                    body.apply(n, spin, relax * shortfall / w);
                    p = body.world(i);
                }
            }
        }
    }
    worst
}

struct Projector<'a> {
    opts: &'a SqueezeOptions,
    stop: &'a dyn Fn() -> bool,
    gap: f64,
    width: f64,
    list: Candidates,
    sweeps: usize,
    rebuilds: usize,
    cancelled: bool,
}

impl<'a> Projector<'a> {
    fn new(inst: &Instance, opts: &'a SqueezeOptions, stop: &'a dyn Fn() -> bool) -> Self {
        Self {
            opts,
            stop,
            gap: inst.gap + opts.gap_margin,
            width: inst.w,
            list: Candidates::default(),
            sweeps: 0,
            rebuilds: 0,
            cancelled: false,
        }
    }

    fn refresh(&mut self, bodies: &[Body]) {
        if self.list.stale(bodies, self.opts.skin) {
            self.rebuilds += 1;
            self.list.build(bodies, self.gap + self.opts.skin);
        }
    }

    fn relax(&mut self, bodies: &mut [Body], wall: f64, checkpoint: &[Pose]) -> bool {
        let (opts, gap, width) = (self.opts, self.gap, self.width);
        let project = |bodies: &mut [Body], features: &[Feature], factor| {
            sweep::<false>(bodies, features, gap, [wall, width], opts.border, factor)
        };
        for pass in 0..opts.max_sweeps {
            if (self.stop)() {
                self.cancelled = true;
                return false;
            }
            // Separation of overlapping inputs is outside the projection model.
            if pass == 0 && checkpoint.is_empty() && !separated(bodies) {
                return false;
            }
            self.refresh(bodies);
            self.sweeps += 1;
            let worst = project(bodies, &self.list.features, opts.relax);
            if !bodies
                .iter()
                .all(|b| b.pose.theta.is_finite() && b.pose.c.into_iter().all(f64::is_finite))
            {
                return false;
            }
            if worst > opts.tol {
                continue;
            }
            self.refresh(bodies);
            if project(bodies, &self.list.features, 0.) <= opts.tol {
                // Unsigned features cannot detect containment or crossing edges.
                // A prior certified gap rules both out for small displacements.
                let small = !checkpoint.is_empty()
                    && bodies
                        .iter()
                        .zip(checkpoint)
                        .all(|(b, &old)| b.motion(old) < (self.gap - opts.tol) / 2.);
                return small || separated(bodies);
            }
        }
        false
    }
}

pub(crate) fn save(bodies: &[Body], checkpoint: &mut Vec<Pose>, sol: &mut Solution) {
    checkpoint.clear();
    for (p, b) in sol.placements.iter_mut().zip(bodies) {
        checkpoint.push(b.pose);
        b.write_pose(p);
    }
}

fn length(inst: &Instance, sol: &Solution) -> f64 {
    sol.placements
        .iter()
        .map(|p| {
            let t = &inst.types()[p.type_idx];
            let rot = p.theta.sin_cos();
            p.tx + t.radius.unwrap_or_else(|| {
                t.verts
                    .iter()
                    .map(|&v| rotate(v, rot)[0])
                    .fold(f64::NEG_INFINITY, f64::max)
            })
        })
        .fold(0., f64::max)
}

/// Shorten a separated layout. Cancellation is polled before every projection
/// sweep. For a sheet outline or holes, return the input with reached=false.
pub fn squeeze(
    inst: &Instance,
    sol: &Solution,
    target_len: f64,
    opts: &SqueezeOptions,
    stop: &dyn Fn() -> bool,
) -> SqueezeResult {
    drive(inst, sol, target_len, opts, stop)
}

fn drive(
    inst: &Instance,
    sol: &Solution,
    target_len: f64,
    opts: &SqueezeOptions,
    stop: &dyn Fn() -> bool,
) -> SqueezeResult {
    let start_len = length(inst, sol);
    let mut result = SqueezeResult {
        solution: sol.clone(),
        start_len,
        len: start_len,
        reached: start_len <= target_len,
        steps_ok: 0,
        steps_failed: 0,
        sweeps: 0,
        rebuilds: 0,
    };
    if inst.sheet().is_some() {
        result.reached = false;
        return result;
    }
    // Keep the starting orientations fixed when grain limits apply.
    let rot_scale = if inst.has_limits() {
        0.
    } else {
        opts.rot_scale
    };
    let mut bodies: Vec<_> = sol
        .placements
        .iter()
        .map(|p| Body::new(inst, p, rot_scale))
        .collect();
    let mut projector = Projector::new(inst, opts, stop);
    let mut wall = start_len + opts.border;
    let mut checkpoint = Vec::with_capacity(bodies.len());
    if projector.relax(&mut bodies, wall, &checkpoint) {
        save(&bodies, &mut checkpoint, &mut result.solution);
        result.len = length(inst, &result.solution);
        let mut step = opts.step;
        while result.len > target_len && step >= opts.min_step && !projector.cancelled && !stop() {
            // The projection leaves up to `tol` of wall overlap, so aim 2 tol inside the
            // target: stopping exactly at it ended a real run 6e-7 mm long, unreached.
            let next = (wall - step).max(target_len + opts.border - 2. * opts.tol);
            if next >= wall {
                break;
            }
            for b in &mut bodies {
                b.pose.c[0] *= next / wall;
            }
            if projector.relax(&mut bodies, next, &checkpoint) {
                save(&bodies, &mut checkpoint, &mut result.solution);
                result.len = length(inst, &result.solution);
                result.steps_ok += 1;
                wall = next;
                if wall - result.len > step {
                    wall = result.len + opts.border;
                }
            } else {
                result.steps_failed += 1;
                step /= 2.;
                for (b, &saved) in bodies.iter_mut().zip(&checkpoint) {
                    b.pose = saved;
                }
            }
        }
    }
    result.reached = result.len <= target_len;
    result.sweeps = projector.sweeps;
    result.rebuilds = projector.rebuilds;
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        PieceType,
        io::emit,
        validate::{Mode, validate},
    };

    fn inst(l: f64, w: f64, pieces: Vec<PieceType>) -> Instance {
        Instance::new(l, w, 1., pieces)
    }

    fn square(side: f64, qty: u32) -> PieceType {
        PieceType {
            id: "square".into(),
            rot: Default::default(),
            qty,
            verts: vec![[0., 0.], [side, 0.], [side, side], [0., side]],
            radius: None,
        }
    }

    fn circle(qty: u32) -> PieceType {
        PieceType {
            id: "circle".into(),
            rot: Default::default(),
            qty,
            verts: vec![],
            radius: Some(5.),
        }
    }

    fn pose(type_idx: usize, tx: f64, ty: f64) -> Placement {
        Placement {
            type_idx,
            set_id: 1,
            theta: 0.,
            tx,
            ty,
        }
    }

    fn row(xs: &[f64]) -> (Instance, Solution) {
        (
            inst(100., 12., vec![square(10., xs.len() as u32)]),
            Solution {
                placements: xs.iter().map(|&x| pose(0, x, 1.)).collect(),
            },
        )
    }

    fn slope() -> (Instance, Solution) {
        let triangle = PieceType {
            id: "triangle".into(),
            rot: Default::default(),
            qty: 1,
            radius: None,
            verts: vec![[0., 0.], [10., 0.], [0., 10.]],
        };
        (
            inst(100., 30., vec![triangle, square(4., 1)]),
            Solution {
                placements: vec![pose(0, 0.5, 1.), pose(1, 8.5, 4.5)],
            },
        )
    }

    fn check(i: &Instance, r: &SqueezeResult) {
        let report = validate(i, &emit(i, &r.solution), Mode::Strict).unwrap();
        assert_eq!((report.ne, report.n_valid), (0, 1), "{report:?}");
        assert!(r.len <= r.start_len + 1e-9, "{r:?}");
    }

    fn run((i, s): (Instance, Solution), target: f64, rot_scale: f64) -> SqueezeResult {
        let opts = SqueezeOptions {
            rot_scale,
            ..Default::default()
        };
        let r = squeeze(&i, &s, target, &opts, &|| false);
        check(&i, &r);
        r
    }

    fn same_poses(a: &Solution, b: &Solution) {
        assert_eq!(a.placements.len(), b.placements.len());
        for (a, b) in a.placements.iter().zip(&b.placements) {
            assert_eq!((a.type_idx, a.set_id), (b.type_idx, b.set_id));
            assert_eq!(
                [a.tx, a.ty, a.theta].map(f64::to_bits),
                [b.tx, b.ty, b.theta].map(f64::to_bits)
            );
        }
    }

    fn wedge() -> (Instance, Solution) {
        let small = PieceType {
            id: "small".into(),
            ..square(2., 1)
        };
        (
            inst(100., 30., vec![square(10., 2), small]),
            Solution {
                placements: vec![pose(0, 0.5, 1.), pose(0, 15.7, 1.), pose(1, 12.1, 5.)],
            },
        )
    }

    #[test]
    fn full_squeeze_jams_on_wedge() {
        let r = run(wedge(), 22., 0.);
        assert_eq!(
            (r.steps_ok, r.steps_failed, r.sweeps, r.rebuilds),
            (8, 4, 1561, 5)
        );
        assert!(!r.reached && r.len > 23.9, "{r:?}");
        // Original driver output with rotation disabled.
        let (_, mut expected) = wedge();
        expected.placements[0].tx = 0.01199813247396353;
        expected.placements[1].tx = 14.0125;
        expected.placements[2].tx = 11.01220377432592;
        same_poses(&r.solution, &expected);
    }

    #[test]
    fn two_squares_move_together() {
        let r = run(row(&[0.5, 20.]), 0., 0.);
        assert_eq!(r.start_len, 30.);
        assert!((21.0003..=21.06).contains(&r.len), "{r:?}");
        assert!(!r.reached && r.steps_ok > 0);
    }

    #[test]
    fn three_squares_close_both_gaps() {
        let r = run(row(&[0.5, 14., 30.]), 0., 0.);
        assert!((32.0007..=32.07).contains(&r.len), "{r:?}");
    }

    #[test]
    fn target_clamps_wall() {
        let r = run(row(&[0.5, 20.]), 25., 0.);
        assert!(r.reached && r.len <= 25. && r.len > 24., "{r:?}");
    }

    #[test]
    fn slides_up_slope() {
        let r = run(slope(), 0., 0.);
        assert_eq!(r.start_len, 12.5);
        assert!(r.len <= 10.06, "{r:?}");
        assert!(r.solution.placements[1].ty > 4.5);
    }

    #[test]
    fn rotation_off_preserves_bits() {
        let (i, mut s) = slope();
        s.placements[0].theta = -0.;
        let r = run((i, s.clone()), 0., 0.);
        for (a, b) in s.placements.iter().zip(r.solution.placements) {
            assert_eq!(a.theta.to_bits(), b.theta.to_bits());
        }
    }

    #[test]
    fn rotation_on_stays_valid() {
        for case in [slope(), row(&[0.5, 20.])] {
            let fixed = run(case.clone(), 0., 0.);
            let free = run(case, 0., 1.);
            assert!(free.len <= fixed.len + 0.5, "{free:?}");
        }
        let r = run(slope(), 0., 1.);
        assert!(r.solution.placements.iter().any(|p| p.theta != 0.));
    }

    #[test]
    fn strict_across_sets_and_mixed_shapes() {
        let i = inst(100., 12., vec![square(10., 1), circle(1)]);
        let mut s = Solution {
            placements: vec![
                pose(0, 0.5, 1.),
                pose(1, 20., 6.),
                pose(0, 30., 1.),
                pose(1, 50., 6.),
            ],
        };
        for p in &mut s.placements[2..] {
            p.set_id = 2;
        }
        let opts = SqueezeOptions {
            rot_scale: 0.,
            skin: 0.1,
            ..Default::default()
        };
        let r = squeeze(&i, &s, 0., &opts, &|| false);
        let report = validate(&i, &emit(&i, &r.solution), Mode::Strict).unwrap();
        assert_eq!((report.ne, report.n_valid), (0, 2), "{report:?}");
        assert!(report.min_gap >= i.gap + opts.gap_margin - opts.tol);
        assert!(
            r.rebuilds > 1 && r.len < 43.06 && r.len < r.start_len,
            "{r:?}"
        );
    }

    #[test]
    fn stop_during_step_returns_last_checkpoint() {
        let (i, s) = row(&[0.5, 20.]);
        let opts = SqueezeOptions {
            rot_scale: 0.,
            ..Default::default()
        };
        let polls = std::cell::Cell::new(0);
        let r = squeeze(&i, &s, 0., &opts, &|| {
            polls.set(polls.get() + 1);
            polls.get() == 7
        });
        check(&i, &r);
        assert!(r.steps_ok > 0 && r.steps_ok < 3, "{r:?}");
        let prior = squeeze(&i, &s, 30. - r.steps_ok as f64 * opts.step, &opts, &|| {
            false
        });
        same_poses(&r.solution, &prior.solution);
    }

    #[test]
    fn wide_skin_cannot_hide_containment() {
        let small = PieceType {
            id: "small".into(),
            ..square(2., 1)
        };
        let i = inst(100., 20., vec![square(16., 1), small]);
        let s = Solution {
            placements: vec![pose(0, 20., 1.), pose(1, 16., 8.)],
        };
        let opts = SqueezeOptions {
            rot_scale: 0.,
            step: 19.,
            min_step: 19.,
            skin: 100.,
            ..Default::default()
        };
        let r = squeeze(&i, &s, 0., &opts, &|| false);
        check(&i, &r);
        assert_eq!(r.steps_ok, 0);
    }

    #[test]
    fn circles_keep_surface_gap() {
        let i = inst(100., 12., vec![circle(2)]);
        let s = Solution {
            placements: vec![pose(0, 5.5, 6.), pose(0, 30., 6.)],
        };
        let opts = SqueezeOptions::default();
        let r = squeeze(&i, &s, 0., &opts, &|| false);
        check(&i, &r);
        assert!((21.0003..=21.06).contains(&r.len), "{r:?}");
        let [a, b] = &r.solution.placements[..] else {
            panic!()
        };
        assert!((a.tx - b.tx).hypot(a.ty - b.ty) >= 10. + i.gap + opts.gap_margin - opts.tol);
    }

    #[test]
    fn immediate_stop_preserves_input() {
        let (i, s) = row(&[0.5, 20.]);
        let r = squeeze(&i, &s, 0., &Default::default(), &|| true);
        check(&i, &r);
        same_poses(&s, &r.solution);
        assert_eq!(r.len, r.start_len);
        assert_eq!(r.steps_ok, 0);
        assert!(!r.reached);
    }

    #[test]
    fn jam_restores_checkpoint() {
        let (mut i, mut s) = row(&[0.5, 11.6]);
        i.w = 10.01;
        for p in &mut s.placements {
            p.ty = 0.005;
        }
        let r = run((i, s), 0., 1.);
        assert!(
            (21.0003..=21.06).contains(&r.len) && r.steps_failed >= 1,
            "{r:?}"
        );
    }

    #[test]
    fn initial_sweep_budget_preserves_input() {
        let (i, s) = row(&[0.5, 20.]);
        let opts = SqueezeOptions {
            max_sweeps: 0,
            ..Default::default()
        };
        let r = squeeze(&i, &s, 30., &opts, &|| false);
        check(&i, &r);
        same_poses(&s, &r.solution);
        assert!(r.reached);
        assert_eq!((r.steps_ok, r.sweeps), (0, 0));
    }

    #[test]
    fn overlap_preserves_input() {
        // Separating invalid inputs is out of scope. This one must remain invalid.
        let (i, s) = row(&[0.5, 5.]);
        let r = squeeze(&i, &s, 0., &Default::default(), &|| false);
        same_poses(&s, &r.solution);
        assert_eq!(r.steps_ok, 0);
        assert_eq!(r.len, r.start_len);
        assert_eq!(
            validate(&i, &emit(&i, &r.solution), Mode::Strict)
                .unwrap()
                .ne,
            1
        );
    }

    #[test]
    fn layout_round_trip() {
        let (i, mut s) = slope();
        let mut types = i.types().to_vec();
        types.push(circle(1));
        let i = Instance::new(i.l, i.w, i.gap, types);
        s.placements.push(pose(2, 28., 13.));
        for (p, theta) in s.placements.iter_mut().zip([0.3, -1.2, 2.9]) {
            p.theta = theta;
            p.set_id = 7;
        }
        let original = emit(&i, &s);
        let parsed = read_layout(&i, &original).unwrap();
        let json = |text: &str| serde_json::from_str::<serde_json::Value>(text).unwrap();
        let before = json(&original);
        let after = json(&emit(&i, &parsed));
        assert_eq!(parsed.placements.len(), 3);
        for (k, p) in parsed.placements.iter().enumerate() {
            assert_eq!((p.type_idx, p.set_id), (k, 7));
            let a = &before["placements"][k];
            let b = &after["placements"][k];
            assert_eq!(a["center"], b["center"]);
            for j in 0..i.types()[k].verts.len() {
                for axis in 0..2usize {
                    assert!(
                        (a["vertices"][j][axis].as_f64().unwrap()
                            - b["vertices"][j][axis].as_f64().unwrap())
                        .abs()
                            < 1e-7
                    );
                }
            }
        }
    }

    #[test]
    fn layout_rejects_unknown_id() {
        let (i, s) = slope();
        assert!(read_layout(&i, &emit(&i, &s).replace("square", "missing")).is_err());
    }

    #[test]
    fn layout_rejects_deformation() {
        let (i, s) = slope();
        let mut json: serde_json::Value = serde_json::from_str(&emit(&i, &s)).unwrap();
        json["placements"][0]["vertices"][0][0] = 0.51.into();
        assert!(read_layout(&i, &json.to_string()).is_err());
    }

    #[test]
    fn layout_rejects_malformed_json() {
        let (i, _) = slope();
        for text in [
            "{",
            "{}",
            r#"{"placements":[{"piece_id":"square","set_id":1,"center":[1,2]}]}"#,
        ] {
            assert!(read_layout(&i, text).is_err());
        }
    }

    #[test]
    fn deterministic_poses() {
        let twice = || run(row(&[0.5, 14., 30.]), 0., 0.);
        same_poses(&twice().solution, &twice().solution);
    }

    #[test]
    fn grid_compacts() {
        let i = inst(120., 120., vec![square(10., 60)]);
        let placements = (0..60)
            .map(|k| {
                pose(
                    0,
                    0.5 + 11.3 * f64::from(k % 6),
                    1. + 11.3 * f64::from(k / 6),
                )
            })
            .collect();
        let r = run((i, Solution { placements }), 0., 1.);
        assert!(r.steps_ok > 0 && r.len < r.start_len - 1., "{r:?}");
    }
}
