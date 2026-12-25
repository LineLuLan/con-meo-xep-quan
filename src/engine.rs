//! Single fixed-height strip job. Keep the original f64 geometry for scoring
//! and convert only at jagua's external representation boundary.
//! Status: a complete layout can seed the next call. The caller decides fit.
//! Cancellation is cooperative during sparrow's search. Recheck latency on
//! larger jobs since construction polls only between symmetric attempts.
use crate::{
    Instance, PieceType, Placement,
    geom::{self, Bounds, rotate},
    types::Rot,
};
use jagua_rs::{
    entities::Layout,
    io::{
        ext_repr::{
            ExtItem, ExtLayout, ExtOrientation, ExtPlacedItem, ExtRotation, ExtSPolygon, ExtShape,
            ExtTransformation,
        },
        import::Importer,
    },
    probs::spp::entities::{SPProblem, SPSolution},
    probs::spp::io::{
        self as spp,
        ext_repr::{ExtItem as DemandItem, ExtSPInstance, ExtSPSolution},
    },
};
use rand::{SeedableRng, rngs::Xoshiro256PlusPlus};
use sparrow::{
    config::{DEFAULT_SPARROW_CONFIG, Shake, SparrowConfig, SplitMode},
    optimizer::{optimize, separator::Separator},
    util::{
        listener::{DummySolListener, ReportType, SolutionListener},
        terminator::Terminator,
    },
};
use std::{
    cell::Cell,
    f64::consts::{PI, TAU},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

#[derive(Clone, Debug, PartialEq)]
pub enum Angles {
    Continuous,
    /// Allowed rotations in degrees, without reflections.
    Discrete(Vec<f64>),
}

pub fn parse_angles(value: &str) -> Result<Angles, String> {
    if value == "continuous" {
        return Ok(Angles::Continuous);
    }
    value
        .split(',')
        .map(|s| {
            if s.trim().is_empty() {
                return Err("angles must not be empty".into());
            }
            s.trim()
                .parse::<f64>()
                .ok()
                .filter(|a| a.is_finite())
                .ok_or_else(|| format!("invalid angle: {s}"))
        })
        .collect::<Result<Vec<_>, _>>()
        .map(Angles::Discrete)
}

#[derive(Clone, Debug)]
pub struct StripJob {
    pub n_sets: u32,
    pub symmetric: bool,
    pub angles: Angles,
    pub range_step_deg: f64,
    pub explore_secs: f64,
    pub compress_secs: f64,
    pub stall_secs: f64,
    pub workers: usize,
    pub seed: u64,
    pub min_sep: f64,
    pub cancel: Arc<AtomicBool>,
    pub warm_start: Option<Vec<Placement>>,
    pub target_length: Option<f64>,
}

impl Default for StripJob {
    fn default() -> Self {
        let config = DEFAULT_SPARROW_CONFIG;
        Self {
            n_sets: 1,
            symmetric: false,
            angles: Angles::Continuous,
            range_step_deg: 1.,
            explore_secs: config.expl_cfg.time_limit.as_secs_f64(),
            compress_secs: config.cmpr_cfg.time_limit.as_secs_f64(),
            stall_secs: 0.,
            workers: 2,
            seed: 1,
            min_sep: min_sep(override_value).unwrap_or(DEFAULT_MIN_SEP),
            cancel: Arc::new(AtomicBool::new(false)),
            warm_start: None,
            target_length: None,
        }
    }
}

#[derive(Debug)]
pub struct StripResult {
    pub length: f64,
    pub placements: Vec<Placement>,
    pub density: f64,
    pub elapsed_secs: f64,
    pub last_improve_secs: f64,
}

// A target hit stops this job only. Siblings keep searching until the
// orchestrator has checked the exported f64 geometry.
struct Target<'a> {
    moves: usize,
    separation_secs: f64,
    inst: &'a Instance,
    shift: f64,
    length: Option<f64>,
    hit: &'a AtomicBool,
    best_width: Option<f32>,
    last_improve: &'a Cell<Instant>,
    /// Start of the job and last printed width, for the HPFN_DEBUG progress trace.
    trace: Option<(Instant, f32)>,
}

impl SolutionListener for Target<'_> {
    fn report_separation_result(&mut self, result: sparrow::util::listener::SeparationResult) {
        self.moves += result.total_moves;
        self.separation_secs += f64::from(result.elapsed_seconds);
    }

    fn report(&mut self, report: ReportType, solution: &SPSolution) {
        if !matches!(report, ReportType::ExplFeas | ReportType::CmprFeas) {
            return;
        }
        let width = solution.strip_width();
        if let Some((start, last)) = &mut self.trace
            && width <= *last * 0.998
        {
            eprintln!("trace {:.1} {width:.2}", start.elapsed().as_secs_f64());
            *last = width;
        }
        match self.best_width {
            None => self.best_width = Some(width),
            Some(best) if width < best => {
                self.best_width = Some(width);
                self.last_improve.set(Instant::now());
            }
            _ => {}
        }
        // sparrow 6186a79 src/optimizer/explore.rs:30-39 reports the initial
        // snapshot before separating. Check it with jagua src/entities/layout.rs:163.
        // fit_strip also adds relative padding (spp/entities/problem.rs:52-63),
        // so compare the exported right edge, not the padded strip width.
        if let Some(limit) = self.length
            && export_poses(self.inst, solution, self.shift).1 <= limit
            && Layout::from_snapshot(solution.layout_snapshot()).is_collision_free()
        {
            self.hit.store(true, Ordering::Release);
        }
    }
}

// Give each phase a fresh stall window while keeping the job's width record.
// Opt-in pending bench 2026-12-16. High confidence in the clock rule, poll latency varies.
fn stalled(now: Instant, phase_start: Instant, last_improve: Instant, stall_secs: f64) -> bool {
    stall_secs > 0.
        && now
            .duration_since(phase_start.max(last_improve))
            .as_secs_f64()
            >= stall_secs
}

struct Stop<'a> {
    cancel: &'a AtomicBool,
    hit: &'a AtomicBool,
    end: Instant,
    phase_end: Instant,
    phase_start: Option<Instant>,
    stall_secs: f64,
    last_improve: &'a Cell<Instant>,
}

impl<'a> Stop<'a> {
    fn new(
        job: &'a StripJob,
        hit: &'a AtomicBool,
        end: Instant,
        last_improve: &'a Cell<Instant>,
    ) -> Self {
        Self {
            cancel: &job.cancel,
            hit,
            end,
            phase_end: end,
            phase_start: None,
            stall_secs: if job.target_length.is_some() {
                0.
            } else {
                job.stall_secs
            },
            last_improve,
        }
    }
}

impl Terminator for Stop<'_> {
    fn kill(&self) -> bool {
        if self.cancel.load(Ordering::Acquire) || self.hit.load(Ordering::Acquire) {
            return true;
        }
        let now = Instant::now();
        now >= self.phase_end
            || (self.stall_secs > 0.
                && self.phase_start.is_some_and(|start| {
                    stalled(now, start, self.last_improve.get(), self.stall_secs)
                }))
    }

    fn new_timeout(&mut self, timeout: Duration) {
        let now = Instant::now();
        self.phase_start = Some(now);
        self.phase_end = now.checked_add(timeout).unwrap_or(self.end).min(self.end);
    }

    fn timeout_at(&self) -> Option<Instant> {
        Some(self.phase_end)
    }
}

fn circle_sides(r: f64) -> f64 {
    (PI / (r / (r + 0.005)).acos()).ceil()
}

fn polygon(piece: &PieceType) -> ExtSPolygon {
    if let Some(r) = piece.radius {
        // Apothem >= r even after f32 rounding. Reserve half the 0.01 mm
        // radial allowance for rounding and the small outward margin.
        let sides = circle_sides(r) as usize;
        let outer = r * (1. + f64::from(f32::EPSILON)) / (PI / sides as f64).cos();
        ExtSPolygon(
            (0..sides)
                .map(|i| {
                    let (sin, cos) = (TAU * i as f64 / sides as f64).sin_cos();
                    ((outer * cos) as f32, (outer * sin) as f32)
                })
                .collect(),
        )
    } else {
        ExtSPolygon(
            piece
                .verts
                .iter()
                .map(|&[x, y]| (x as f32, y as f32))
                .collect(),
        )
    }
}

#[test]
fn circle_edges_enclose_the_disk_after_f32_conversion() {
    for r in [1., 45., 749.] {
        let ExtSPolygon(vertices) = polygon(&PieceType {
            rot: Rot::Free,
            id: "circle".into(),
            qty: 1,
            verts: vec![],
            radius: Some(r),
        });
        for (&(x, y), &(a, b)) in vertices.iter().zip(vertices.iter().cycle().skip(1)) {
            let (x, y, a, b) = (f64::from(x), f64::from(y), f64::from(a), f64::from(b));
            assert!(x.hypot(y) - r < 0.01);
            assert!((x * b - y * a) / (a - x).hypot(b - y) >= r);
        }
    }
}

const EDGE: f64 = 0.005;

// jagua-rs 2.0.0 src/io/import.rs:48-54,88 inflates each piece by sep/2.
// src/probs/spp/io/import.rs:54-61 and entities/strip.rs:46-49 deflate the
// strip by sep/2. Extend each side by sep - EDGE and translate the origin
// by the same amount, preserving the full separation between pieces.
pub(crate) fn shift(job: &StripJob) -> f64 {
    job.min_sep - EDGE
}

pub(crate) fn check_range_step(step: f64) -> Result<(), String> {
    if !step.is_finite() || step <= 0. {
        return Err("range-step must be finite and positive".into());
    }
    Ok(())
}

fn intersect_angle(t: &PieceType, degrees: f64) -> Option<f32> {
    let angle = t.rot.snap((degrees % 360.).to_radians())?.to_degrees() as f32;
    t.rot.allows(f64::from(angle).to_radians()).then_some(angle)
}

fn range_sample_count(min: f64, max: f64, step: f64) -> usize {
    // Measure the remainder in steps so the endpoint rule scales with the grid.
    let steps = (max - min) / step;
    let intervals = steps.floor();
    let extra_end = (min != max && intervals == 0.) || steps > intervals + 1e-6;
    // A tiny positive step can overflow usize before the job checks its cap.
    (intervals as usize).saturating_add(1 + usize::from(extra_end))
}

fn range_samples(min: f64, max: f64, step: f64) -> impl Iterator<Item = f64> {
    let count = range_sample_count(min, max, step);
    // Reduce the origin first so small offsets survive even at large bounds.
    let start = min % 360.;
    (0..count).map(move |i| {
        if i == 0 {
            min
        } else if i == count - 1 {
            max
        } else {
            start + i as f64 * step
        }
    })
}

impl StripJob {
    pub(crate) fn check_sampling(&self, inst: &Instance) -> Result<(), String> {
        check_sampling(inst, &self.angles, self.range_step_deg)
    }
}

// Report impossible sample counts before a lane can swallow the error.
// Ranges span less than a turn, so ordinary steps need no scan.
fn check_sampling(inst: &Instance, angles: &Angles, step: f64) -> Result<(), String> {
    check_sampling_for(inst.types(), angles, step)
}

fn check_sampling_for<'a>(
    types: impl IntoIterator<Item = &'a PieceType>,
    angles: &Angles,
    step: f64,
) -> Result<(), String> {
    const MAX_SAMPLES: usize = 3600;
    check_range_step(step)?;
    if range_sample_count(0., 360., step) > MAX_SAMPLES {
        for t in types {
            if let Rot::Range { min, max } = t.rot
                && t.radius.is_none()
                && range_sample_count(min, max, step) > MAX_SAMPLES
                && !matches!(angles, Angles::Discrete(a) if a.iter().any(|&x| intersect_angle(t, x).is_some()))
            {
                return Err(format!(
                    "{}: rotation needs more than {MAX_SAMPLES} samples",
                    t.id
                ));
            }
        }
    }
    Ok(())
}

// Intersect in degrees before quantizing. A job may narrow the legal set,
// but empty hints leave the full piece limit available to Sparrow.
fn rotation(t: &PieceType, hint: &Angles, step: f64) -> ExtRotation {
    if t.radius.is_some() || t.rot == Rot::Free {
        return match hint {
            Angles::Continuous => ExtRotation::Continuous {},
            Angles::Discrete(a) => ExtRotation::Discrete {
                angles: a.iter().map(|&x| x as f32).collect(),
            },
        };
    }
    let degrees = |x: f64| (x % 360.) as f32;
    if let Angles::Discrete(values) = hint {
        let angles: Vec<_> = values
            .iter()
            .filter_map(|&a| intersect_angle(t, a))
            .collect();
        if !angles.is_empty() {
            return ExtRotation::Discrete { angles };
        }
    }
    let angles = match &t.rot {
        Rot::Free => unreachable!(),
        Rot::List(values) => values.iter().copied().map(degrees).collect(),
        Rot::Range { min, max } => range_samples(*min, *max, step).map(degrees).collect(),
    };
    ExtRotation::Discrete { angles }
}

fn has_half_turn(angles: &[f32], a: f32) -> bool {
    angles
        .iter()
        .any(|&b| ((f64::from(b) - f64::from(a)).rem_euclid(360.) - 180.).abs() <= 1e-4)
}

pub(crate) fn allows_half_turns(inst: &Instance, angles: &Angles, range_step_deg: f64) -> bool {
    // Check the cap before rotation allocates samples. Dispatch reports the error.
    if check_sampling(inst, angles, range_step_deg).is_err() {
        return false;
    }
    if !inst.has_limits() && *angles == Angles::Continuous {
        return true;
    }
    inst.types().iter().filter(|t| t.radius.is_none()).all(|t| {
        let ExtRotation::Discrete { angles } = rotation(t, angles, range_step_deg) else {
            return true;
        };
        angles.iter().any(|&a| has_half_turn(&angles, a))
    })
}

fn strip_dimension(size: f64, origin: f64) -> f32 {
    ((size + 2. * origin) as f32).next_up().next_up()
}

fn external(inst: &Instance, job: &StripJob) -> Result<ExtSPInstance, String> {
    job.check_sampling(inst)?;
    let mut items: Vec<_> = inst
        .types()
        .iter()
        .enumerate()
        .map(|(id, t)| DemandItem {
            demand: u64::from(t.qty) * u64::from(job.n_sets),
            base: ExtItem {
                id: id as u64,
                orientation: ExtOrientation {
                    rotation: rotation(t, &job.angles, job.range_step_deg),
                    reflection_axes: vec![],
                },
                shape: ExtShape::SimplePolygon(polygon(t)),
                min_quality: None,
            },
        })
        .collect();
    if job.symmetric {
        for (piece, item) in inst.types().iter().zip(&mut items) {
            if piece.radius.is_none()
                && let ExtRotation::Discrete { angles } = &mut item.base.orientation.rotation
            {
                // A legal subset can still contain isolated angles. Sample only
                // those with a half-turn in the effective set, modulo a turn.
                let allowed = angles.clone();
                angles.retain(|&a| has_half_turn(&allowed, a));
                if angles.is_empty() {
                    return Err(format!(
                        "{}: symmetric strip requires angles 180 degrees apart",
                        piece.id
                    ));
                }
            }
        }
    }
    Ok(ExtSPInstance {
        name: "hpfn".into(),
        items,
        // Leave two f32 steps for contact rounding at exact fits (one per
        // edge). Restore the physical margin on export in f64.
        strip_height: strip_dimension(inst.w, shift(job)),
        min_item_separation: job.min_sep as f32,
    })
}

pub(crate) fn local_bounds(inst: &Instance, p: &Placement) -> Bounds {
    let piece = &inst.types()[p.type_idx];
    if let Some(r) = piece.radius {
        return Bounds {
            lo: [-r, -r],
            hi: [r, r],
        };
    }
    let rot = p.theta.sin_cos();
    Bounds::of(piece.verts.iter().map(|&v| rotate(v, rot)))
}

fn length(inst: &Instance, placements: &[Placement]) -> f64 {
    placements
        .iter()
        .map(|p| p.tx + local_bounds(inst, p).hi[0])
        .fold(0., f64::max)
}

fn warm_solution(
    inst: &Instance,
    job: &StripJob,
    poses: &[Placement],
) -> Result<ExtSPSolution, String> {
    if !inst.allows_poses(poses) {
        return Err("warm start violates piece rotation limits".into());
    }
    let mut remaining: Vec<_> = inst
        .types()
        .iter()
        .map(|t| u64::from(t.qty) * u64::from(job.n_sets))
        .collect();
    let mut placed_items = Vec::with_capacity(poses.len());
    for p in poses {
        let count = remaining
            .get_mut(p.type_idx)
            .ok_or("unknown warm start type")?;
        *count = count.checked_sub(1).ok_or("excess warm start copies")?;
        if ![p.tx, p.ty, p.theta.to_degrees()]
            .iter()
            .all(|&x| (x as f32).is_finite())
        {
            return Err("invalid warm start pose".into());
        }
        placed_items.push(ExtPlacedItem {
            item_id: p.type_idx as u64,
            transformation: ExtTransformation {
                reflected: false,
                rotation: p.theta.to_degrees() as f32,
                translation: ((p.tx + shift(job)) as f32, (p.ty + shift(job)) as f32),
            },
        });
    }
    if remaining.iter().any(|&n| n != 0) {
        return Err("incomplete warm start".into());
    }
    // From the shifted origin, allow the full inset at the right plus
    // rounding and the circle polygon's outward allowance.
    let width = shift(job) + length(inst, poses) + job.min_sep + 0.01;
    let density = (inst.set_area() * f64::from(job.n_sets) / (inst.w * width)) as f32;
    Ok(ExtSPSolution {
        strip_width: width as f32,
        layout: ExtLayout {
            container_id: 0,
            placed_items,
            density,
        },
        density,
        run_time_sec: 0,
    })
}

pub(crate) fn export_poses(
    inst: &Instance,
    solution: &SPSolution,
    shift: f64,
) -> (Vec<Placement>, f64) {
    let mut right = 0.0_f64;
    let poses = spp::export(solution, solution.time_stamp)
        .layout
        .placed_items
        .into_iter()
        .map(|item| {
            let t = item.transformation;
            let mut p = Placement {
                type_idx: item.item_id as usize,
                set_id: 0,
                theta: f64::from(t.rotation).to_radians(),
                tx: f64::from(t.translation.0) - shift,
                ty: f64::from(t.translation.1) - shift,
            };
            let b = local_bounds(inst, &p);
            p.tx = p.tx.max(EDGE - b.lo[0]);
            p.ty = p.ty.min(inst.w - EDGE - b.hi[1]).max(EDGE - b.lo[1]);
            right = right.max(p.tx + b.hi[0]);
            p
        })
        .collect();
    (poses, right)
}

// The imported proxy can round neighboring translations apart. Sweep the
// original poses in f64, using the same transforms and distances as output.
fn warm_separated(inst: &Instance, poses: &[Placement], min_sep: f64) -> bool {
    let gap = min_sep - 1e-9;
    let mut shapes = Vec::with_capacity(poses.len());
    for p in poses {
        let t = &inst.types()[p.type_idx];
        let center = [p.tx, p.ty];
        let rot = p.theta.sin_cos();
        let vertices: Vec<_> = t
            .verts
            .iter()
            .map(|&v| {
                let [x, y] = rotate(v, rot);
                [x + p.tx, y + p.ty]
            })
            .collect();
        let bounds = match t.radius {
            Some(r) => Bounds {
                lo: [p.tx - r, p.ty - r],
                hi: [p.tx + r, p.ty + r],
            },
            None => Bounds::of(vertices.iter().copied()),
        };
        shapes.push((bounds, center, t.radius, vertices));
    }
    shapes.sort_unstable_by(|a, b| a.0.lo[0].total_cmp(&b.0.lo[0]));
    for (i, (a, c, r, p)) in shapes.iter().enumerate() {
        for (b, d, s, q) in &shapes[i + 1..] {
            if b.lo[0] - a.hi[0] > gap {
                break;
            }
            if a.distance2(*b) > gap * gap {
                continue;
            }
            let distance = match (*r, *s) {
                (Some(r), Some(s)) => geom::circle_distance(*c, r, *d, s),
                (Some(r), None) => geom::circle_polygon_distance(*c, r, q),
                (None, Some(s)) => geom::circle_polygon_distance(*d, s, p),
                (None, None) => geom::polygon_distance(p, q),
            };
            if !distance.is_finite() || distance < gap {
                return false;
            }
        }
    }
    true
}

fn choose_layout(
    inst: &Instance,
    job: &StripJob,
    warm_feasible: bool,
    optimized: (Vec<Placement>, f64),
) -> (Vec<Placement>, f64) {
    // A narrower padded f32 strip need not improve the true f64 right edge.
    if let Some(warm) = &job.warm_start
        && warm_feasible
        && inst.allows_poses(warm)
    {
        let previous = length(inst, warm);
        if previous <= optimized.1 && warm_separated(inst, warm, job.min_sep) {
            return (warm.clone(), previous);
        }
    }
    optimized
}

const DEFAULT_MIN_SEP: f64 = 1.01;

#[derive(Debug, Default)]
pub(crate) struct Overrides {
    explore_ratio: Option<f64>,
    no_imprv: Option<usize>,
    shrink_step: Option<f32>,
    cmpr_range: Option<(f32, f32)>,
    cmpr_split: Option<SplitMode>,
    shake: Option<Shake>,
    expl_handoff: Option<f32>,
    // Outer None keeps Sparrow's default, inner None disables the modification.
    simpl_tol: Option<Option<f32>>,
    concavity: Option<Option<(f32, f32)>>,
    poles: Option<usize>,
    ff_ratio: Option<f32>,
    samples: Option<(usize, usize, usize)>,
    strikes: Option<usize>,
}

fn override_value(name: &str) -> Result<Option<String>, String> {
    let read = || match std::env::var(name) {
        Ok(value) => Ok(Some(value)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(_) => Err(format!("invalid {name}")),
    };
    // Keep the original input (including errors) for both job defaults and startup validation.
    if name == "HPFN_MIN_SEP" {
        static VALUE: std::sync::OnceLock<Result<Option<String>, String>> =
            std::sync::OnceLock::new();
        VALUE.get_or_init(read).clone()
    } else {
        read()
    }
}

fn min_sep(get: impl Fn(&str) -> Result<Option<String>, String>) -> Result<f64, String> {
    let Some(value) = get("HPFN_MIN_SEP")? else {
        return Ok(DEFAULT_MIN_SEP);
    };
    value
        .parse::<f64>()
        .ok()
        .filter(|v| (1.0005..=1.5).contains(v))
        .ok_or_else(|| "HPFN_MIN_SEP must be in [1.0005, 1.5]".into())
}

pub(crate) fn sparrow_overrides() -> Result<Overrides, String> {
    Overrides::parse(override_value)
}

impl Overrides {
    fn parse_shapes(get: impl Fn(&str) -> Result<Option<String>, String>) -> Result<Self, String> {
        min_sep(&get)?;
        let simpl_tol = get("HPFN_SIMPL_TOL")?
            .map(|s| match s.as_str() {
                "off" => Ok(None),
                _ => s
                    .parse::<f32>()
                    .ok()
                    .filter(|&v| 0. < v && v < 0.05)
                    .map(Some)
                    .ok_or("HPFN_SIMPL_TOL must be off or in (0, 0.05)"),
            })
            .transpose()?;
        let concavity = get("HPFN_CONCAVITY")?
            .map(|s| match s.as_str() {
                "off" => Ok(None),
                _ => s
                    .split_once(',')
                    .and_then(|(a, b)| Some((a.parse::<f32>().ok()?, b.parse::<f32>().ok()?)))
                    .filter(|&(a, b)| 0. < a && a < 0.1 && 0. < b && b < 0.1)
                    .map(Some)
                    .ok_or("HPFN_CONCAVITY must be off or a,b with both in (0, 0.1)"),
            })
            .transpose()?;
        let poles = get("HPFN_POLES")?
            .map(|s| {
                s.parse::<usize>()
                    .ok()
                    .filter(|v| (8..=64).contains(v))
                    .ok_or("HPFN_POLES must be an integer in [8, 64]")
            })
            .transpose()?;
        let ff_ratio = get("HPFN_FF_RATIO")?
            .map(|s| {
                s.parse::<f32>()
                    .ok()
                    .filter(|v| (0.05..=1.0).contains(v))
                    .ok_or("HPFN_FF_RATIO must be in [0.05, 1]")
            })
            .transpose()?;
        Ok(Self {
            simpl_tol,
            concavity,
            poles,
            ff_ratio,
            ..Self::default()
        })
    }

    fn parse(get: impl Fn(&str) -> Result<Option<String>, String>) -> Result<Self, String> {
        let explore_ratio = get("HPFN_EXPLORE_RATIO")?
            .map(|s| {
                s.parse::<f64>()
                    .ok()
                    .filter(|&v| 0. < v && v < 1.)
                    .ok_or("HPFN_EXPLORE_RATIO must be in (0, 1)")
            })
            .transpose()?;
        let no_imprv = get("HPFN_NO_IMPRV")?
            .map(|s| {
                s.parse::<usize>()
                    .ok()
                    .filter(|&v| v >= 1)
                    .ok_or("HPFN_NO_IMPRV must be a positive integer")
            })
            .transpose()?;
        let shrink_step = get("HPFN_SHRINK_STEP")?
            .map(|s| {
                s.parse::<f32>()
                    .ok()
                    .filter(|&v| 0. < v && v < 1.)
                    .ok_or("HPFN_SHRINK_STEP must be in (0, 1)")
            })
            .transpose()?;
        let cmpr_range = get("HPFN_CMPR_RANGE")?
            .map(|s| {
                s.split_once(',')
                    .and_then(|(a, b)| Some((a.parse::<f32>().ok()?, b.parse::<f32>().ok()?)))
                    .filter(|&(a, b)| 1. > a && a >= b && b > 0.)
                    .ok_or("HPFN_CMPR_RANGE must be a,b with 1 > a >= b > 0")
            })
            .transpose()?;
        let cmpr_split = get("HPFN_CMPR_SPLIT")?
            .map(|s| match s.as_str() {
                "random" => Ok(SplitMode::Random),
                "golden" => Ok(SplitMode::Golden),
                _ => Err("HPFN_CMPR_SPLIT must be random or golden"),
            })
            .transpose()?;
        let shake = get("HPFN_SHAKE")?
            .map(|s| match s.as_str() {
                "swap" => Ok(Shake::Swap),
                "turn" => Ok(Shake::Turn),
                "jump" => Ok(Shake::Jump),
                "flip" => Ok(Shake::Flip),
                "mix" => Ok(Shake::Mix),
                _ => Err("HPFN_SHAKE must be swap, turn, jump, flip or mix"),
            })
            .transpose()?;
        let expl_handoff = get("HPFN_EXPL_HANDOFF")?
            .map(|s| {
                s.parse::<f32>()
                    .ok()
                    .filter(|&v| 0. < v && v < 1.)
                    .ok_or("HPFN_EXPL_HANDOFF must be in (0, 1)")
            })
            .transpose()?;
        let positive = |s: &str| s.parse::<usize>().ok().filter(|&v| v > 0);
        let samples = get("HPFN_SAMPLES")?
            .map(|s| {
                let mut parts = s.split(',').map(positive);
                match (parts.next(), parts.next(), parts.next(), parts.next()) {
                    (Some(Some(c)), Some(Some(f)), Some(Some(d)), None) => Ok((c, f, d)),
                    _ => Err("HPFN_SAMPLES must be c,f,d with three positive integers"),
                }
            })
            .transpose()?;
        let strikes = get("HPFN_STRIKES")?
            .map(|s| positive(&s).ok_or("HPFN_STRIKES must be a positive integer"))
            .transpose()?;
        Ok(Self {
            explore_ratio,
            no_imprv,
            shrink_step,
            cmpr_range,
            cmpr_split,
            shake,
            expl_handoff,
            samples,
            strikes,
            ..Self::parse_shapes(get)?
        })
    }

    fn apply(self, cfg: &mut SparrowConfig) -> Result<(), String> {
        if let Some(ratio) = self.explore_ratio {
            let total = cfg
                .expl_cfg
                .time_limit
                .checked_add(cfg.cmpr_cfg.time_limit)
                .ok_or("deadline out of range")?;
            cfg.expl_cfg.time_limit = Duration::try_from_secs_f64(total.as_secs_f64() * ratio)
                .map_err(|e| format!("invalid time: {e}"))?;
            cfg.cmpr_cfg.time_limit = total
                .checked_sub(cfg.expl_cfg.time_limit)
                .ok_or("deadline out of range")?;
        }
        if let Some(limit) = self.no_imprv {
            cfg.expl_cfg.separator_config.iter_no_imprv_limit = limit;
            cfg.cmpr_cfg.separator_config.iter_no_imprv_limit = limit;
        }
        if let Some(step) = self.shrink_step {
            cfg.expl_cfg.shrink_step = step;
        }
        if let Some(range) = self.cmpr_range {
            cfg.cmpr_cfg.shrink_range = range;
        }
        if let Some(mode) = self.cmpr_split {
            cfg.cmpr_cfg.split_mode = mode;
        }
        if let Some(shake) = self.shake {
            cfg.expl_cfg.shake = shake;
        }
        if let Some(fraction) = self.expl_handoff {
            cfg.expl_cfg.stall_handoff = Some(fraction);
        }
        if let Some(tolerance) = self.simpl_tol {
            cfg.poly_simpl_tolerance = tolerance;
        }
        if let Some(cutoff) = self.concavity {
            cfg.narrow_concavity_cutoff_ratio = cutoff;
        }
        let surrogate = &mut cfg.cde_config.item_surrogate_config;
        if let Some(n) = self.poles {
            surrogate.n_pole_limits = [(n, 0.0), (n.min(16), 0.8), (n.min(8), 0.9)];
        }
        if let Some(ratio) = self.ff_ratio {
            surrogate.ff_pole_area_ratio = ratio;
        }
        for sep in [
            &mut cfg.expl_cfg.separator_config,
            &mut cfg.cmpr_cfg.separator_config,
        ] {
            if let Some((container, focussed, descents)) = self.samples {
                sep.sample_config.n_container_samples = container;
                sep.sample_config.n_focussed_samples = focussed;
                sep.sample_config.n_coord_descents = descents;
            }
            if let Some(strikes) = self.strikes {
                sep.strike_limit = strikes;
            }
        }
        Ok(())
    }
}

fn apply_job_overrides(
    cfg: &mut SparrowConfig,
    job: &StripJob,
    get: impl Fn(&str) -> Result<Option<String>, String>,
) -> Result<(), String> {
    if job.target_length.is_some() {
        Overrides::parse_shapes(&get)?.apply(cfg)?;
        // Targeted race jobs bypass all Sparrow search overrides.
        // Sparrow polls the terminator between strikes. Its default 200
        // non-improving iterations can keep a cancelled race alive for
        // several seconds on a full sheet. Use shorter strikes for races.
        // HPFN_RACE_STRIKE overrides the cap (0 = keep sparrow's default);
        // experiment knob for search quality versus cancel latency.
        let cap = get("HPFN_RACE_STRIKE")
            .unwrap_or_default()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(8);
        if cap > 0 {
            for sep in [
                &mut cfg.expl_cfg.separator_config,
                &mut cfg.cmpr_cfg.separator_config,
            ] {
                sep.iter_no_imprv_limit = sep.iter_no_imprv_limit.min(cap);
            }
        }
    } else {
        Overrides::parse(get)?.apply(cfg)?;
    }
    Ok(())
}

pub(crate) fn search_config(job: &StripJob) -> Result<SparrowConfig, String> {
    let mut cfg = DEFAULT_SPARROW_CONFIG;
    let duration =
        |secs| Duration::try_from_secs_f64(secs).map_err(|e| format!("invalid time: {e}"));
    cfg.expl_cfg.time_limit = duration(job.explore_secs)?;
    cfg.cmpr_cfg.time_limit = duration(job.compress_secs)?;
    cfg.expl_cfg.separator_config.n_workers = job.workers;
    cfg.cmpr_cfg.separator_config.n_workers = job.workers;
    cfg.expl_cfg.separator_config.symmetric = job.symmetric;
    cfg.cmpr_cfg.separator_config.symmetric = job.symmetric;
    apply_job_overrides(&mut cfg, job, override_value)?;
    Ok(cfg)
}

pub(crate) fn import_job(
    inst: &Instance,
    job: &StripJob,
    cfg: &SparrowConfig,
) -> Result<jagua_rs::probs::spp::entities::SPInstance, String> {
    let importer = Importer::new(
        cfg.cde_config,
        cfg.poly_simpl_tolerance,
        cfg.narrow_concavity_cutoff_ratio,
    );
    spp::import_instance(&importer, &external(inst, job)?).map_err(|e| format!("strip input: {e}"))
}

pub(crate) fn sheet_polygon(piece: &PieceType) -> Result<ExtSPolygon, String> {
    if let Some(r) = piece.radius
        && !(3. ..=2048.).contains(&circle_sides(r))
    {
        return Err(format!("{}: unrepresentable circle", piece.id));
    }
    let poly = polygon(piece);
    let mut points: Vec<_> = poly
        .0
        .iter()
        .map(|&(x, y)| [f64::from(x), f64::from(y)])
        .collect();
    crate::sheet::check_polygon(&mut points, &piece.id)?;
    let area = geom::area(&points) as f32;
    if !area.is_finite() || area <= 0. || geom::edges(&points).any(|(a, b)| a == b) {
        return Err(format!("{}: degenerate f32 geometry", piece.id));
    }
    Ok(poly)
}

/// Fixed-width separation only. Jagua inflates both pieces and obstacles by
/// half of StripJob's separation, so the search leaves roughly min_sep at
/// cutouts. The exact sheet validator permits boundary contact.
pub fn separate_on_sheet(
    inst: &Instance,
    poses: &[Placement],
    angles: &Angles,
    range_step_deg: f64,
    seed: u64,
    workers: usize,
    stop: &impl Terminator,
) -> Result<Option<Vec<Placement>>, String> {
    use crate::sheet::Shape;
    if poses.is_empty() {
        return Ok(Some(Vec::new()));
    }
    let sheet = inst.sheet().ok_or("missing sheet")?;
    if workers == 0 || !inst.allows_poses(poses) {
        return Err("invalid sheet worker count or rotation".into());
    }
    let job = StripJob {
        angles: angles.clone(),
        range_step_deg,
        seed,
        workers,
        ..StripJob::default()
    };
    let cfg = search_config(&job)?;
    let origin = shift(&job);
    let mut counts = vec![0u64; inst.types().len()];
    let mut placed_items = Vec::with_capacity(poses.len());
    let place = |item_id, x: f64, y: f64, theta: f64| {
        let (x, y, rotation) = (
            (x + origin) as f32,
            (y + origin) as f32,
            theta.to_degrees() as f32,
        );
        if ![x, y, rotation].into_iter().all(f32::is_finite) {
            return Err("nonfinite sheet pose");
        }
        Ok(ExtPlacedItem {
            item_id,
            transformation: ExtTransformation {
                reflected: false,
                rotation,
                translation: (x, y),
            },
        })
    };
    for p in poses {
        *counts.get_mut(p.type_idx).ok_or("unknown sheet piece")? += 1;
        placed_items.push(place(p.type_idx as u64, p.tx, p.ty, p.theta)?);
    }
    check_sampling_for(
        inst.types()
            .iter()
            .zip(&counts)
            .filter_map(|(t, &n)| (n > 0).then_some(t)),
        angles,
        range_step_deg,
    )?;
    let mut items = Vec::new();
    let mut add = |id, piece: &PieceType, demand| -> Result<(), String> {
        items.push(DemandItem {
            demand,
            base: ExtItem {
                id,
                orientation: ExtOrientation {
                    rotation: rotation(piece, angles, range_step_deg),
                    reflection_axes: vec![],
                },
                shape: ExtShape::SimplePolygon(sheet_polygon(piece)?),
                min_quality: None,
            },
        });
        Ok(())
    };
    for (i, &count) in counts.iter().enumerate() {
        if count > 0 {
            add(i as u64, &inst.types()[i], count)?;
        }
    }
    let first = inst.types().len() as u64;
    let rect = [[0., 0.], [inst.l, 0.], [inst.l, inst.w], [0., inst.w]];
    for (i, shape) in sheet.forbidden().iter().enumerate() {
        let (verts, radius, [x, y]) = match shape {
            Shape::Polygon(v) => {
                if geom::polygon_distance(v, &rect) > 0. {
                    continue;
                }
                (v.clone(), None, [0., 0.])
            }
            Shape::Circle(c, r) => {
                if geom::circle_polygon_distance(*c, *r, &rect) > 0. {
                    continue;
                }
                (vec![], Some(*r), *c)
            }
        };
        let id = first + i as u64;
        let obstacle = PieceType {
            id: format!("obstacle {i}"),
            verts,
            radius,
            qty: 1,
            rot: Rot::List(vec![0.]),
        };
        add(id, &obstacle, 1)?;
        placed_items.push(place(id, x, y, 0.)?);
    }
    // A finite translation can collapse edges, flatten a polygon or
    // create a self-intersection after f32 rounding.
    // IDs may have gaps, so resolve them against the ordered external items.
    let mut points = Vec::new();
    for pose in &placed_items {
        if stop.kill() {
            return Ok(None);
        }
        let i = items
            .binary_search_by_key(&pose.item_id, |item| item.base.id)
            .map_err(|_| "unknown sheet item")?;
        let ExtShape::SimplePolygon(poly) = &items[i].base.shape else {
            unreachable!()
        };
        let (sin, cos) = pose.transformation.rotation.to_radians().sin_cos();
        let (tx, ty) = pose.transformation.translation;
        points.clear();
        points.extend(poly.0.iter().map(|&(x, y)| {
            [
                f64::from(x * cos - y * sin + tx),
                f64::from(x * sin + y * cos + ty),
            ]
        }));
        if geom::edges(&points).any(|(a, b)| a == b) {
            return Err("degenerate shifted sheet pose".into());
        }
        crate::sheet::check_polygon(&mut points, "shifted sheet pose")?;
    }
    let importer = Importer::new(
        cfg.cde_config,
        cfg.poly_simpl_tolerance,
        cfg.narrow_concavity_cutoff_ratio,
    );
    let input = ExtSPInstance {
        name: "sheet".into(),
        items,
        strip_height: strip_dimension(inst.w, origin),
        min_item_separation: job.min_sep as f32,
    };
    let instance =
        spp::import_instance(&importer, &input).map_err(|e| format!("sheet input: {e}"))?;
    let mut config = cfg.expl_cfg.separator_config;
    // Jagua compacts the indices after dropping zero demand. Even when
    // all holes are exterior, keep polling the terminator inside strikes.
    config.pinned_from = Some(
        instance
            .items
            .iter()
            .position(|(it, _)| it.external_id() >= first)
            .unwrap_or(instance.items.len()),
    );
    let warm = ExtSPSolution {
        strip_width: strip_dimension(inst.l, origin),
        layout: ExtLayout {
            container_id: 0,
            placed_items,
            density: 0.,
        },
        density: 0.,
        run_time_sec: 0,
    };
    let initial =
        spp::import_solution(&instance, &warm).map_err(|e| format!("sheet poses: {e}"))?;
    let mut prob = SPProblem::new(instance).map_err(|e| e.to_string())?;
    prob.restore(&initial);
    let mut sep = Separator::try_new(prob, Xoshiro256PlusPlus::seed_from_u64(seed), config)
        .map_err(|e| e.to_string())?;
    let (solution, tracker) = sep.separate(stop, &mut DummySolListener);
    if tracker.get_total_loss() != 0. || stop.kill() {
        return Ok(None);
    }
    let mut result = Vec::with_capacity(poses.len());
    for item in spp::export(&solution, solution.time_stamp)
        .layout
        .placed_items
    {
        if item.item_id >= first {
            continue;
        }
        let type_idx = item.item_id as usize;
        let t = item.transformation;
        let count = &mut counts[type_idx];
        *count -= 1;
        result.push(Placement {
            type_idx,
            set_id: (*count / u64::from(inst.types()[type_idx].qty) + 1) as u32,
            theta: f64::from(t.rotation).to_radians(),
            tx: f64::from(t.translation.0) - origin,
            ty: f64::from(t.translation.1) - origin,
        });
    }
    Ok(Some(result))
}

/// Pack exactly the requested demand. The strip may extend past the sheet.
/// A warm start must be complete, but squeezed seeds can overlap.
pub fn solve_strip(inst: &Instance, job: &StripJob) -> Result<StripResult, String> {
    inst.require_rectangle()?;
    let start = Instant::now();
    if job.n_sets == 0 || job.workers == 0 {
        return Err("sets and workers must be positive".into());
    }
    if job.symmetric && !job.n_sets.is_multiple_of(2) {
        return Err("symmetric strip requires an even number of sets".into());
    }
    if job.symmetric && job.warm_start.is_some() {
        return Err("symmetric strip cannot use a warm start".into());
    }
    if inst
        .types()
        .iter()
        .any(|p| p.radius.is_some_and(|r| 2. * (r + EDGE) > inst.w))
    {
        return Err("circle too large for strip".into());
    }
    let cfg = search_config(job)?;
    let end = start
        .checked_add(cfg.expl_cfg.time_limit)
        .and_then(|t| t.checked_add(cfg.cmpr_cfg.time_limit))
        .ok_or("deadline out of range")?;
    let hit = AtomicBool::new(false);
    // Sparrow calls both callbacks on this lane. No clock is shared across jobs.
    let last_improve = Cell::new(start);
    let mut stop = Stop::new(job, &hit, end, &last_improve);

    let instance = import_job(inst, job, &cfg)?;
    let mut initial = job
        .warm_start
        .as_deref()
        .map(|poses| {
            let ext = warm_solution(inst, job, poses).map_err(|e| format!("warm start: {e}"))?;
            spp::import_solution(&instance, &ext).map_err(|e| format!("warm start: {e}"))
        })
        .transpose()?;
    // solve.rs::squeeze scales translations without checking pair distances.
    // explore.rs:30-48 retains the seed unless the strip gets *narrower*,
    // losing a successful separation at the original width. Separate such
    // seeds first so even a zero-improvement optimization has a safe baseline.
    let warm_feasible = initial
        .as_ref()
        .is_some_and(|seed| Layout::from_snapshot(seed.layout_snapshot()).is_collision_free());
    if let Some(seed) = &initial
        && !warm_feasible
    {
        let mut prob = SPProblem::new(instance.clone()).map_err(|e| format!("warm start: {e}"))?;
        prob.restore(seed);
        let mut separator = Separator::new(
            prob,
            Xoshiro256PlusPlus::seed_from_u64(job.seed),
            cfg.expl_cfg.separator_config,
        );
        let (separated, tracker) = separator.separate(&stop, &mut DummySolListener);
        initial = if tracker.get_total_loss() == 0. {
            Some(separated)
        } else if stop.kill() {
            return Err("warm start: separation stopped before feasibility".into());
        } else {
            // A squeezed width can be impossible. Let sparrow construct a
            // cold layout with room to grow instead of retaining collisions.
            None
        };
    }
    let mut target = Target {
        inst,
        shift: shift(job),
        length: job.target_length,
        hit: &hit,
        best_width: None,
        last_improve: &last_improve,
        moves: 0,
        separation_secs: 0.,
        trace: (std::env::var("HPFN_DEBUG").as_deref() == Ok("1")).then_some((start, f32::MAX)),
    };
    let solution = optimize(
        instance,
        Xoshiro256PlusPlus::seed_from_u64(job.seed),
        &mut target,
        &mut stop,
        &cfg.expl_cfg,
        &cfg.cmpr_cfg,
        initial.as_ref(),
    )
    .map_err(|e| format!("strip optimization: {e}"))?;
    if job.symmetric && std::env::var("HPFN_DEBUG").as_deref() == Ok("1") {
        let error = sparrow::optimizer::separator::symmetry_error(&solution);
        let rate = target.moves as f64 / target.separation_secs.max(f64::EPSILON);
        eprintln!("symmetry_error={error:.8} moves/s={rate:.1}");
    }
    let optimized = export_poses(inst, &solution, shift(job));
    let (mut placements, right) = choose_layout(inst, job, warm_feasible, optimized);
    if !inst.allows_poses(&placements) {
        return Err("strip result violates piece rotation limits".into());
    }
    let mut counts = vec![0u64; inst.types().len()];
    for p in &mut placements {
        let count = &mut counts[p.type_idx];
        p.set_id = (*count % u64::from(job.n_sets)) as u32 + 1;
        *count += 1;
    }
    if inst
        .types()
        .iter()
        .zip(counts)
        .any(|(t, n)| n != u64::from(t.qty) * u64::from(job.n_sets))
    {
        return Err("incomplete strip solution".into());
    }
    Ok(StripResult {
        length: right,
        density: inst.set_area() * f64::from(job.n_sets) / (inst.w * right),
        placements,
        elapsed_secs: start.elapsed().as_secs_f64(),
        last_improve_secs: last_improve.get().duration_since(start).as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Solution,
        io::{emit, read_instance},
        validate::{Mode, validate},
    };

    fn half_turn_cases() -> impl Iterator<Item = (Instance, StripJob, bool)> {
        use Angles::{Continuous, Discrete};
        use Rot::{Free, List, Range};

        let both = |limit: Rot| {
            let mut inst = crate::io::parse_instance(
                r#"{"L":100,"W":40,"pieces":[
                    {"id":"a","quantity":1,"vertices":[[0,0],[12,0],[12,8],[0,8]]},
                    {"id":"b","quantity":1,"vertices":[[0,0],[6,0],[6,8],[0,8]]}
                ]}"#,
            )
            .unwrap();
            inst.set_rotation(0, limit.clone());
            inst.set_rotation(1, limit);
            inst
        };
        let mut mixed = both(Free);
        mixed.set_rotation(1, List(vec![0.]));
        let circle = crate::io::parse_instance(
            r#"{"L":100,"W":40,"pieces":[
                {"id":"c","quantity":1,"radius":4,"angles":[0]},
                {"id":"b","quantity":1,"vertices":[[0,0],[6,0],[6,8],[0,8]]}
            ]}"#,
        )
        .unwrap();
        let halves = Discrete(vec![0., 180.]);
        let range = Range { min: 0., max: 180. };
        [
            (both(Free), Continuous, 1., true),
            (both(List(vec![0., 180.])), Continuous, 1., true),
            (both(List(vec![0., 90., 180., 270.])), Continuous, 1., true),
            (both(List(vec![0.])), Continuous, 1., false),
            (both(List(vec![180.])), Continuous, 1., false),
            (both(List(vec![0., 90.])), Continuous, 1., false),
            (mixed.clone(), Continuous, 1., false),
            (both(Range { min: -3., max: 3. }), Continuous, 1., false),
            (both(Range { min: 0., max: 360. }), Continuous, 1., true),
            (both(range.clone()), Continuous, 1., true),
            (both(Free), halves.clone(), 1., true),
            (circle, Continuous, 1., true),
            (mixed, halves.clone(), 1., false),
            (both(List(vec![0., 180.])), Discrete(vec![0.]), 1., false),
            (both(List(vec![-90., 45., 450.])), Continuous, 1., true),
            (both(List(vec![0., 180.00009])), Continuous, 1., true),
            (both(List(vec![0., 180.00012])), Continuous, 1., false),
            (both(range.clone()), Continuous, 0., false),
            (both(range.clone()), Continuous, 0.01, false),
            (both(range), halves, 0.01, true),
        ]
        .into_iter()
        .map(|(inst, angles, range_step_deg, expected)| {
            let job = StripJob {
                symmetric: true,
                n_sets: 2,
                angles,
                range_step_deg,
                explore_secs: 0.,
                compress_secs: 0.,
                workers: 1,
                ..Default::default()
            };
            (inst, job, expected)
        })
    }

    #[test]
    fn half_turns_use_effective_angles() {
        for (inst, job, expected) in half_turn_cases() {
            assert_eq!(
                allows_half_turns(&inst, &job.angles, job.range_step_deg),
                expected,
                "{inst:?} {job:?}"
            );
        }
    }

    #[test]
    fn half_turns_agree_with_symmetric_strip() {
        for (inst, job, _) in half_turn_cases() {
            let result = solve_strip(&inst, &job);
            assert_eq!(
                result.is_ok(),
                allows_half_turns(&inst, &job.angles, job.range_step_deg),
                "{inst:?} {job:?} {result:?}"
            );
        }
    }

    #[test]
    fn sparrow_receives_legal_angles_after_rounding() {
        let mut inst = sheet(None);
        let list = Rot::List(vec![270.]);
        let range = Rot::Range {
            min: 269.,
            max: 270.,
        };
        for (limit, hint, expected) in [
            (list.clone(), 270.005725, vec![270.]),
            (list, 271., vec![270.]),
            (Rot::List(vec![90., 270.]), 270.005725, vec![270.]),
            (Rot::List(vec![90., 270.]), 271., vec![90., 270.]),
            (Rot::List(vec![89.995, 90.]), 90., vec![90.]),
            (Rot::List(vec![90., 89.995]), 89.995, vec![89.995]),
            (Rot::List(vec![0.004, 359.999]), 0., vec![359.999]),
            (range.clone(), 270.005725, vec![270.]),
            (range, 268.994275, vec![269.]),
        ] {
            inst.set_rotation(0, limit);
            let job = StripJob {
                angles: Angles::Discrete(vec![hint]),
                ..Default::default()
            };
            let input = external(&inst, &job).unwrap();
            let ExtRotation::Discrete { angles } = &input.items[0].base.orientation.rotation else {
                panic!("expected discrete rotations");
            };
            assert_eq!(angles, &expected, "hint {hint}");
            assert!(
                angles
                    .iter()
                    .all(|&a| inst.types()[0].rot.allows(f64::from(a).to_radians()))
            );
        }
    }

    #[test]
    fn intersections_precede_sampling_and_empty_hints_fall_back() {
        let mut inst = sheet(None);
        let quarters = Angles::Discrete(vec![0., 90., 180., 270.]);
        let range = Rot::Range { min: -5., max: 5. };
        let list = Rot::List(vec![0., 180.]);
        for (limit, hint, expected) in [
            (range.clone(), quarters.clone(), vec![0.]),
            (
                range,
                Angles::Continuous,
                (-5..=5).map(|x| x as f32).collect(),
            ),
            (list.clone(), quarters, vec![0., 180.]),
            (list, Angles::Discrete(vec![90.]), vec![0., 180.]),
        ] {
            inst.set_rotation(0, limit);
            let ExtRotation::Discrete { angles } = rotation(&inst.types()[0], &hint, 1.) else {
                panic!("expected discrete rotations");
            };
            assert_eq!(angles, expected);
        }
    }

    #[test]
    fn range_sample_cap_includes_rounded_and_extra_endpoints() {
        let mut inst = sheet(None);
        let mut job = short_job(1);
        for (max, step) in [(3.5995e-7, 1e-10), (252., 0.07), (359.95, 0.1)] {
            inst.set_rotation(0, Rot::Range { min: 0., max });
            job.range_step_deg = step;
            assert_eq!(range_sample_count(0., max, step), 3601);
            let error = job.check_sampling(&inst).expect_err("3601 samples");
            assert!(error.contains("p:") && error.contains("3600"), "{error}");
        }
        inst.set_rotation(
            0,
            Rot::Range {
                min: 0.,
                max: 359.9,
            },
        );
        assert!(job.check_sampling(&inst).is_ok());
    }

    #[test]
    fn partial_interval_tolerance_is_relative_to_the_step() {
        for step in [1e-10, 0.1, 10.] {
            assert_eq!(range_sample_count(0., 2.0000005 * step, step), 3);
            assert_eq!(range_sample_count(0., 2.000002 * step, step), 4);
        }
    }

    #[test]
    fn huge_step_still_samples_both_range_ends() {
        assert_eq!(range_sample_count(0., 36., 0.01), 3601);
        assert_eq!(range_samples(12., 12., 1e8).collect::<Vec<_>>(), [12.]);
        assert_eq!(range_samples(0., 90., 1e8).collect::<Vec<_>>(), [0., 90.]);
        assert_eq!(
            range_samples(405., 495., 1e8).collect::<Vec<_>>(),
            [405., 495.]
        );
    }

    #[test]
    fn range_samples_include_the_maximum_once() {
        let samples: Vec<_> = range_samples(0., 0.3, 0.1).collect();
        assert_eq!(samples.len(), 4);
        assert!((samples[3] - 0.3).abs() <= 1e-9);
        let mut inst = sheet(None);
        for (max, expected) in [
            (0.3, vec![0., 0.1, 0.2, 0.3]),
            (0.25, vec![0., 0.1, 0.2, 0.25]),
            (0., vec![0.]),
        ] {
            inst.set_rotation(0, Rot::Range { min: 0., max });
            let ExtRotation::Discrete { angles } =
                rotation(&inst.types()[0], &Angles::Continuous, 0.1)
            else {
                panic!("expected discrete rotations");
            };
            assert_eq!(angles, expected);
        }
    }

    #[test]
    fn range_spacing_survives_large_finite_bounds() {
        let mut inst = sheet(None);
        let min = 1e18;
        inst.set_rotation(
            0,
            Rot::Range {
                min,
                max: min + 128.,
            },
        );
        let ExtRotation::Discrete { angles } = rotation(&inst.types()[0], &Angles::Continuous, 1.)
        else {
            panic!("expected discrete rotations");
        };
        assert_eq!(angles.len(), 129);
        for (i, angle) in angles.iter().enumerate() {
            assert_eq!(*angle, (280. + i as f32) % 360.);
        }
    }

    #[test]
    fn sampling_limits_apply_only_when_sampling() {
        let mut inst = sheet(None);
        inst.set_rotation(0, Rot::Range { min: 0., max: 36. });
        let mut job = short_job(1);
        for step in [0., -1., f64::NAN, f64::INFINITY] {
            job.range_step_deg = step;
            assert!(solve_strip(&inst, &job).unwrap_err().contains("range-step"));
        }
        job.range_step_deg = 0.01;
        assert!(external(&inst, &job).err().unwrap().contains("3600"));
        job.angles = Angles::Discrete(vec![0.]);
        assert!(external(&inst, &job).is_ok());
    }

    #[test]
    fn forbidden_warm_start_cannot_be_imported_or_restored() {
        let mut inst = sheet(None);
        inst.set_rotation(0, Rot::List(vec![90.]));
        let mut job = short_job(1);
        let poses = vec![Placement {
            type_idx: 0,
            set_id: 1,
            theta: 0.,
            tx: 0.,
            ty: 0.,
        }];
        assert!(warm_solution(&inst, &job, &poses).is_err());
        job.warm_start = Some(poses);
        let (_, length) = choose_layout(&inst, &job, true, (vec![], 2000.));
        assert_eq!(length, 2000.);
    }

    #[test]
    fn stall_uses_the_later_clock_and_includes_the_boundary() {
        let start = Instant::now();
        let at = |s| start + Duration::from_secs_f64(s);
        for (phase, last, now, limit, expected) in [
            (0., 2., 6., 5., false),
            (0., 2., 7., 5., true),
            (0., 2., 7.1, 5., true),
            (0., 0., 4.9, 5., false),
            (10., 2., 14., 5., false),
            (10., 2., 15., 5., true),
            (0., 2., 7., 0., false),
        ] {
            assert_eq!(stalled(at(now), at(phase), at(last), limit), expected);
        }
        assert_eq!(StripJob::default().stall_secs, 0.);
    }

    #[test]
    fn stall_only_applies_between_phase_timeouts_for_untargeted_jobs() {
        let start = Instant::now() - Duration::from_secs(10);
        let last = Cell::new(start);
        let hit = AtomicBool::new(false);
        for target_length in [None, Some(10.)] {
            let job = StripJob {
                stall_secs: 5.,
                target_length,
                ..Default::default()
            };
            let mut stop = Stop::new(&job, &hit, start + Duration::from_secs(70), &last);
            assert!(!stop.kill());
            stop.new_timeout(Duration::from_secs(30));
            stop.phase_start = Some(start);
            assert_eq!(stop.kill(), target_length.is_none());
            stop.new_timeout(Duration::from_secs(30));
            assert!(!stop.kill());
        }
    }

    #[test]
    fn only_strict_feasible_width_records_advance_the_job_clock() {
        let inst = sheet(Some(10.));
        let job = short_job(1);
        let seed = |tx| {
            import_seed(
                &inst,
                &job,
                &[Placement {
                    type_idx: 0,
                    set_id: 1,
                    tx,
                    ty: 11.,
                    theta: 0.,
                }],
            )
        };
        let start = Instant::now() - Duration::from_secs(1);
        let last = Cell::new(start);
        let mut listener = Target {
            trace: None,
            moves: 0,
            separation_secs: 0.,
            inst: &inst,
            shift: shift(&job),
            length: None,
            hit: &AtomicBool::new(false),
            best_width: None,
            last_improve: &last,
        };
        listener.report(ReportType::ExplFeas, &seed(50.));
        listener.report(ReportType::ExplInfeas, &seed(20.));
        listener.report(ReportType::ExplFeas, &seed(60.));
        listener.report(ReportType::CmprFeas, &seed(50.));
        assert_eq!(last.get(), start);
        listener.report(ReportType::CmprFeas, &seed(40.));
        assert!(last.get() > start);
    }

    #[test]
    fn strip_job_shape_and_strike_overrides() {
        let config = |job: &StripJob, concavity: Option<&str>, strike: Option<&str>| {
            let mut cfg = DEFAULT_SPARROW_CONFIG;
            apply_job_overrides(&mut cfg, job, |name| {
                Ok(match name {
                    "HPFN_CONCAVITY" => concavity.map(String::from),
                    "HPFN_RACE_STRIKE" => strike.map(String::from),
                    _ => None,
                })
            })
            .unwrap();
            (
                cfg.narrow_concavity_cutoff_ratio,
                cfg.expl_cfg.separator_config.iter_no_imprv_limit,
                cfg.cmpr_cfg.separator_config.iter_no_imprv_limit,
            )
        };
        let default = StripJob::default();
        let original = config(&default, None, None);
        assert_eq!(original.0, Some((0.01, 0.01)));
        let race = StripJob {
            target_length: Some(20.),
            ..default
        };
        assert_eq!(config(&race, None, None), (original.0, 8, 8));
        let uncapped = config(&race, Some("off"), Some("0"));
        assert_eq!(uncapped, (None, original.1, original.2));
        assert_eq!(
            config(&race, Some("0.02,0.03"), Some("3")),
            (Some((0.02, 0.03)), 3, 3)
        );
    }

    #[test]
    fn shake_modes() {
        for (value, mode) in [
            (None, Shake::Swap),
            (Some("swap"), Shake::Swap),
            (Some("turn"), Shake::Turn),
            (Some("jump"), Shake::Jump),
            (Some("flip"), Shake::Flip),
            (Some("mix"), Shake::Mix),
        ] {
            let mut cfg = DEFAULT_SPARROW_CONFIG;
            apply_job_overrides(&mut cfg, &StripJob::default(), |name| {
                Ok(value.filter(|_| name == "HPFN_SHAKE").map(String::from))
            })
            .unwrap();
            assert_eq!(cfg.expl_cfg.shake, mode);
        }
    }

    #[test]
    fn shake_rejects_invalid_value() {
        let err =
            Overrides::parse(|name| Ok((name == "HPFN_SHAKE").then(|| "TURN".into()))).unwrap_err();
        assert!(err.contains("HPFN_SHAKE"));
    }

    #[test]
    fn race_ignores_shake() {
        let mut cfg = DEFAULT_SPARROW_CONFIG;
        let job = StripJob {
            target_length: Some(20.),
            ..Default::default()
        };
        apply_job_overrides(&mut cfg, &job, |name| {
            assert_ne!(name, "HPFN_SHAKE");
            Ok(None)
        })
        .unwrap();
        assert_eq!(cfg.expl_cfg.shake, Shake::Swap);
    }

    #[test]
    fn empty_env_preserves_sparrow_search_defaults() {
        let mut cfg = DEFAULT_SPARROW_CONFIG;
        Overrides::parse(|_| Ok(None))
            .unwrap()
            .apply(&mut cfg)
            .unwrap();
        assert_eq!(cfg.cmpr_cfg.split_mode, SplitMode::Random);
        assert_eq!(cfg.expl_cfg.stall_handoff, None);
        assert_eq!(cfg.poly_simpl_tolerance, Some(0.001));
        assert_eq!(cfg.narrow_concavity_cutoff_ratio, Some((0.01, 0.01)));
        assert_eq!(
            cfg.cde_config.item_surrogate_config,
            DEFAULT_SPARROW_CONFIG.cde_config.item_surrogate_config
        );
        for (sep, strikes) in [
            (cfg.expl_cfg.separator_config, 3),
            (cfg.cmpr_cfg.separator_config, 5),
        ] {
            let samples = sep.sample_config;
            assert_eq!(samples.n_container_samples, 50);
            assert_eq!(samples.n_focussed_samples, 25);
            assert_eq!(samples.n_coord_descents, 3);
            assert_eq!(sep.strike_limit, strikes);
        }
    }

    #[test]
    fn shape_overrides_apply_independently_and_together() {
        for (simpl, concavity, tolerance, cutoff) in [
            (Some("off"), None, None, Some((0.01, 0.01))),
            (None, Some("off"), Some(0.001), None),
            (
                Some("0.005"),
                Some("0.03,0.02"),
                Some(0.005),
                Some((0.03, 0.02)),
            ),
            (Some("off"), Some("off"), None, None),
        ] {
            let mut cfg = DEFAULT_SPARROW_CONFIG;
            Overrides::parse(|name| {
                Ok(match name {
                    "HPFN_SIMPL_TOL" => simpl.map(String::from),
                    "HPFN_CONCAVITY" => concavity.map(String::from),
                    _ => None,
                })
            })
            .unwrap()
            .apply(&mut cfg)
            .unwrap();
            assert_eq!(cfg.poly_simpl_tolerance, tolerance);
            assert_eq!(cfg.narrow_concavity_cutoff_ratio, cutoff);
        }
    }

    #[test]
    fn surrogate_overrides_apply_independently() {
        for (key, value, max, middle, ratio) in [
            ("HPFN_POLES", "8", 8, 8, 0.5),
            ("HPFN_POLES", "32", 32, 16, 0.5),
            ("HPFN_POLES", "64", 64, 16, 0.5),
            ("HPFN_FF_RATIO", "0.05", 64, 16, 0.05),
            ("HPFN_FF_RATIO", "0.25", 64, 16, 0.25),
            ("HPFN_FF_RATIO", "1", 64, 16, 1.0),
        ] {
            let mut cfg = DEFAULT_SPARROW_CONFIG;
            Overrides::parse(|name| Ok((name == key).then(|| value.into())))
                .unwrap()
                .apply(&mut cfg)
                .unwrap();
            let surrogate = cfg.cde_config.item_surrogate_config;
            assert_eq!(
                surrogate.n_pole_limits,
                [(max, 0.0), (middle, 0.8), (8, 0.9)]
            );
            assert_eq!(surrogate.ff_pole_area_ratio, ratio);
        }
    }

    #[test]
    fn invalid_surrogate_overrides_report_bounds() {
        for (key, values, error) in [
            (
                "HPFN_POLES",
                &["7", "65", "3.5", "x", ""][..],
                "HPFN_POLES must be an integer in [8, 64]",
            ),
            (
                "HPFN_FF_RATIO",
                &["0", "0.04", "1.5", "x", "", "NaN"][..],
                "HPFN_FF_RATIO must be in [0.05, 1]",
            ),
        ] {
            for &value in values {
                let result = Overrides::parse(|name| Ok((name == key).then(|| value.into())));
                assert_eq!(result.unwrap_err(), error, "{key}={value}");
            }
        }
    }

    #[test]
    fn race_shapes_bypass_search_overrides() {
        let mut cfg = DEFAULT_SPARROW_CONFIG;
        Overrides::parse_shapes(|name| match name {
            "HPFN_SIMPL_TOL" | "HPFN_CONCAVITY" => Ok(Some("off".into())),
            "HPFN_POLES" => Ok(Some("12".into())),
            "HPFN_FF_RATIO" => Ok(Some("0.25".into())),
            "HPFN_MIN_SEP" => Ok(None),
            _ => panic!("unexpected search override {name}"),
        })
        .unwrap()
        .apply(&mut cfg)
        .unwrap();
        assert_eq!(cfg.poly_simpl_tolerance, None);
        assert_eq!(cfg.narrow_concavity_cutoff_ratio, None);
        let surrogate = cfg.cde_config.item_surrogate_config;
        assert_eq!(surrogate.n_pole_limits, [(12, 0.0), (12, 0.8), (8, 0.9)]);
        assert_eq!(surrogate.ff_pole_area_ratio, 0.25);
        assert_eq!(cfg.expl_cfg.separator_config.iter_no_imprv_limit, 200);
    }

    #[test]
    fn min_sep_accepts_inclusive_bounds_and_screening_margin() {
        assert_eq!(min_sep(|_| Ok(None)).unwrap(), 1.01);
        for (value, expected) in [("1.0005", 1.0005), ("1.002", 1.002), ("1.5", 1.5)] {
            let get = |name: &str| Ok((name == "HPFN_MIN_SEP").then(|| value.into()));
            Overrides::parse(get).unwrap();
            assert_eq!(min_sep(get).unwrap(), expected);
        }
    }

    #[test]
    fn invalid_shape_overrides_name_the_variable() {
        for (key, value) in [
            ("HPFN_SIMPL_TOL", "0.2"),
            ("HPFN_SIMPL_TOL", "x"),
            ("HPFN_SIMPL_TOL", ""),
            ("HPFN_CONCAVITY", "0"),
            ("HPFN_CONCAVITY", "0,0.01"),
            ("HPFN_CONCAVITY", "0.01,0"),
            ("HPFN_CONCAVITY", "0.1,0.01"),
            ("HPFN_CONCAVITY", "0.01,0.1"),
            ("HPFN_CONCAVITY", "0.2,0.01"),
            ("HPFN_CONCAVITY", "0.01,x"),
            ("HPFN_CONCAVITY", "0.01,0.02,0.03"),
            ("HPFN_CONCAVITY", ""),
            ("HPFN_MIN_SEP", "1.0001"),
            ("HPFN_MIN_SEP", "2"),
            ("HPFN_MIN_SEP", "x"),
            ("HPFN_MIN_SEP", "NaN"),
            ("HPFN_MIN_SEP", ""),
        ] {
            let result = Overrides::parse(|name| Ok((name == key).then(|| value.into())));
            assert!(result.unwrap_err().contains(key), "{key}={value}");
        }
    }

    #[test]
    fn strikes_and_no_improvement_limits_apply_together() {
        let mut cfg = DEFAULT_SPARROW_CONFIG;
        Overrides::parse(|name| {
            Ok(match name {
                "HPFN_NO_IMPRV" => Some("17".into()),
                "HPFN_STRIKES" => Some("4".into()),
                _ => None,
            })
        })
        .unwrap()
        .apply(&mut cfg)
        .unwrap();
        for sep in [cfg.expl_cfg.separator_config, cfg.cmpr_cfg.separator_config] {
            assert_eq!(sep.iter_no_imprv_limit, 17);
            assert_eq!(sep.strike_limit, 4);
        }
    }

    #[test]
    fn sparrow_knobs_validate_independently_and_preserve_unset_defaults() {
        for (key, value) in [
            ("HPFN_EXPLORE_RATIO", "0.6"),
            ("HPFN_NO_IMPRV", "17"),
            ("HPFN_SHRINK_STEP", "0.02"),
            ("HPFN_CMPR_RANGE", "0.003,0.001"),
            ("HPFN_CMPR_SPLIT", "random"),
            ("HPFN_CMPR_SPLIT", "golden"),
            ("HPFN_EXPL_HANDOFF", "0.25"),
            ("HPFN_SIMPL_TOL", "0.005"),
            ("HPFN_SAMPLES", "40,20,4"),
            ("HPFN_STRIKES", "4"),
        ] {
            let mut cfg = DEFAULT_SPARROW_CONFIG;
            let overrides =
                Overrides::parse(|name| Ok((name == key).then(|| value.to_string()))).unwrap();
            overrides.apply(&mut cfg).unwrap();
            let expl = cfg.expl_cfg;
            let cmpr = cfg.cmpr_cfg;
            let mode = match (key, value) {
                ("HPFN_CMPR_SPLIT", "golden") => SplitMode::Golden,
                _ => SplitMode::Random,
            };
            assert_eq!(cmpr.split_mode, mode);
            assert_eq!(
                expl.stall_handoff,
                (key == "HPFN_EXPL_HANDOFF").then_some(0.25)
            );
            let tolerance = if key == "HPFN_SIMPL_TOL" {
                0.005
            } else {
                0.001
            };
            assert_eq!(cfg.poly_simpl_tolerance, Some(tolerance));
            for sep in [expl.separator_config, cmpr.separator_config] {
                if key == "HPFN_SAMPLES" {
                    assert_eq!(sep.sample_config.n_container_samples, 40);
                    assert_eq!(sep.sample_config.n_focussed_samples, 20);
                    assert_eq!(sep.sample_config.n_coord_descents, 4);
                }
                if key == "HPFN_STRIKES" {
                    assert_eq!(sep.strike_limit, 4);
                }
            }
            let ratio = key == "HPFN_EXPLORE_RATIO";
            assert_eq!(
                expl.time_limit,
                Duration::from_secs(if ratio { 360 } else { 540 })
            );
            assert_eq!(
                cmpr.time_limit,
                Duration::from_secs(if ratio { 240 } else { 60 })
            );
            let limit = key == "HPFN_NO_IMPRV";
            assert_eq!(
                expl.separator_config.iter_no_imprv_limit,
                if limit { 17 } else { 200 }
            );
            assert_eq!(
                cmpr.separator_config.iter_no_imprv_limit,
                if limit { 17 } else { 100 }
            );
            assert_eq!(
                expl.shrink_step,
                if key == "HPFN_SHRINK_STEP" {
                    0.02
                } else {
                    0.001
                }
            );
            assert_eq!(
                cmpr.shrink_range,
                if key == "HPFN_CMPR_RANGE" {
                    (0.003, 0.001)
                } else {
                    (0.0005, 0.00001)
                }
            );
        }
        for (key, value) in [
            ("HPFN_EXPLORE_RATIO", "0"),
            ("HPFN_EXPLORE_RATIO", "1"),
            ("HPFN_EXPLORE_RATIO", "NaN"),
            ("HPFN_NO_IMPRV", "0"),
            ("HPFN_NO_IMPRV", "-1"),
            ("HPFN_SHRINK_STEP", "1"),
            ("HPFN_SHRINK_STEP", "0"),
            ("HPFN_CMPR_RANGE", "0.001,0.002"),
            ("HPFN_CMPR_RANGE", "1,0.1"),
            ("HPFN_CMPR_RANGE", "0.1,0"),
            ("HPFN_CMPR_RANGE", "0.1"),
            ("HPFN_CMPR_SPLIT", "GOLDEN"),
            ("HPFN_CMPR_SPLIT", "foo"),
            ("HPFN_EXPL_HANDOFF", "0"),
            ("HPFN_EXPL_HANDOFF", "1"),
            ("HPFN_EXPL_HANDOFF", "NaN"),
            ("HPFN_SIMPL_TOL", "0"),
            ("HPFN_SIMPL_TOL", "0.05"),
            ("HPFN_SIMPL_TOL", "-1"),
            ("HPFN_SAMPLES", "50,25"),
            ("HPFN_SAMPLES", "0,25,3"),
            ("HPFN_SAMPLES", "50,25,3,1"),
            ("HPFN_SAMPLES", "50,25,x"),
            ("HPFN_STRIKES", "0"),
        ] {
            let result = Overrides::parse(|name| Ok((name == key).then(|| value.to_string())));
            assert!(result.unwrap_err().contains(key), "{key}={value}");
        }
    }

    #[test]
    fn parse_angles_accepts_continuous_or_finite_degrees() {
        assert_eq!(parse_angles("continuous"), Ok(Angles::Continuous));
        assert_eq!(
            parse_angles("0, 90,180,270"),
            Ok(Angles::Discrete(vec![0., 90., 180., 270.]))
        );
        for value in ["", "0,,90", "0,  ", "x", "0,NaN", "inf"] {
            assert!(parse_angles(value).is_err(), "{value:?}");
        }
    }

    fn sheet(radius: Option<f64>) -> Instance {
        let a = 1499.99;
        Instance::new(
            6000.,
            1500.,
            1.,
            vec![PieceType {
                rot: Rot::Free,
                id: "p".into(),
                qty: 1,
                radius,
                verts: if radius.is_some() {
                    vec![]
                } else {
                    vec![[0., 0.], [a, 0.], [a, a], [0., a]]
                },
            }],
        )
    }

    fn check_strip(inst: &Instance, job: &StripJob) -> StripResult {
        let result = solve_strip(inst, job).unwrap();
        let sol = Solution {
            placements: result.placements.clone(),
        };
        let report = validate(inst, &emit(inst, &sol), Mode::Strict).unwrap();
        eprintln!(
            "length={} ms={:.1} {report:?}",
            result.length,
            result.elapsed_secs * 1000.
        );
        assert_eq!(report.ne, 0);
        assert_eq!(report.n_valid, job.n_sets as usize);
        result
    }

    fn short_job(n_sets: u32) -> StripJob {
        StripJob {
            n_sets,
            explore_secs: 2.,
            compress_secs: 0.,
            target_length: Some(6000.),
            ..Default::default()
        }
    }

    #[test]
    fn nearly_full_height_squares() {
        let inst = sheet(None);
        for p in check_strip(&inst, &short_job(3)).placements {
            let b = local_bounds(&inst, &p);
            assert!((p.ty + b.lo[1] - EDGE).abs() < 1e-9);
            assert!((inst.w - p.ty - b.hi[1] - EDGE).abs() < 1e-9);
        }
    }

    #[test]
    fn nearly_full_height_circles() {
        check_strip(&sheet(Some(749.99)), &short_job(3));
    }

    #[test]
    fn training_cell_reaches_horizontal_edge() {
        let inst = read_instance("data/train/set_000000.json").unwrap();
        let cell = check_strip(
            &inst,
            &StripJob {
                seed: 0,
                ..short_job(1)
            },
        );
        let mut margin = f64::INFINITY;
        for p in cell.placements {
            for &v in &inst.types()[p.type_idx].verts {
                let y = p.ty + rotate(v, p.theta.sin_cos())[1];
                margin = margin.min(y).min(inst.w - y);
            }
        }
        eprintln!("horizontal margin={margin}");
        assert!((EDGE - 1e-9..=0.02).contains(&margin));
    }

    fn overlapping_pair() -> Vec<Placement> {
        [50., 51.]
            .into_iter()
            .map(|ty| Placement {
                type_idx: 0,
                set_id: 1,
                tx: 10. + EDGE,
                ty,
                theta: 0.,
            })
            .collect()
    }

    fn import_seed(inst: &Instance, job: &StripJob, poses: &[Placement]) -> SPSolution {
        let mut cfg = DEFAULT_SPARROW_CONFIG;
        Overrides::parse_shapes(override_value)
            .unwrap()
            .apply(&mut cfg)
            .unwrap();
        let importer = Importer::new(
            cfg.cde_config,
            cfg.poly_simpl_tolerance,
            cfg.narrow_concavity_cutoff_ratio,
        );
        let instance = spp::import_instance(&importer, &external(inst, job).unwrap()).unwrap();
        spp::import_solution(&instance, &warm_solution(inst, job, poses).unwrap()).unwrap()
    }

    #[test]
    fn proxy_rounding_cannot_restore_overlapping_disks() {
        let inst = sheet(Some(10.));
        let mut job = short_job(2);
        let mut poses = overlapping_pair();
        // At 2^26 an f32 step is 8. The shifted centers round from +3 and
        // +22.9 to +0 and +24, hiding 0.1 mm of actual disk overlap.
        poses[0].tx = 67_108_867. - shift(&job);
        poses[1].tx = poses[0].tx + 19.9;
        poses[1].ty = poses[0].ty;
        let items = warm_solution(&inst, &job, &poses)
            .unwrap()
            .layout
            .placed_items;
        let x = |i: usize| items[i].transformation.translation.0;
        assert_eq!(x(1) - x(0), 24.);
        let mut optimized = poses.clone();
        optimized[1].tx = optimized[0].tx + 24.;
        let right = length(&inst, &optimized);
        job.warm_start = Some(poses);
        let (chosen, edge) = choose_layout(&inst, &job, true, (optimized, right));
        assert_eq!(edge, right);
        assert_eq!(chosen[1].tx - chosen[0].tx, 24.);
    }

    #[test]
    fn restore_checks_rotated_polygons_and_mixed_pairs_at_the_job_gap() {
        let inst = sheet(None);
        let mut types = inst.types().to_vec();
        types[0].verts = vec![[0., 0.], [10., 0.], [10., 2.], [0., 2.]];
        types.push(sheet(Some(1.)).types()[0].clone());
        let inst = Instance::new(inst.l, inst.w, inst.gap, types);
        let mut job = short_job(2);
        job.min_sep = 1.25;
        for (kind, offset) in [(0, 2.), (1, 1.)] {
            let mut poses = overlapping_pair();
            poses[0].theta = PI / 2.;
            poses[1].theta = PI / 2.;
            poses[1].type_idx = kind;
            // Rotating the first rectangle puts its right edge at tx.
            for (gap, restore) in [(1.20, false), (1.25, true)] {
                poses[1].tx = poses[0].tx + offset + gap;
                let previous = length(&inst, &poses);
                let mut optimized = poses.clone();
                optimized[1].tx += 2.;
                job.warm_start = Some(poses.clone());
                let (_, edge) = choose_layout(&inst, &job, true, (optimized, previous + 2.));
                assert_eq!(edge, if restore { previous } else { previous + 2. });
            }
        }
    }

    #[test]
    fn overlapping_seed_under_target_is_not_a_hit_or_a_fallback() {
        let inst = sheet(Some(10.));
        let mut job = short_job(2);
        let poses = overlapping_pair();
        let seed = import_seed(&inst, &job, &poses);
        let hit = AtomicBool::new(false);
        let mut listener = Target {
            trace: None,
            moves: 0,
            separation_secs: 0.,
            inst: &inst,
            shift: shift(&job),
            length: job.target_length,
            hit: &hit,
            best_width: None,
            last_improve: &Cell::new(Instant::now()),
        };
        listener.report(ReportType::ExplFeas, &seed);
        assert!(!hit.load(Ordering::Acquire));
        let old_right = length(&inst, &poses);
        job.warm_start = Some(poses);
        let result = check_strip(&inst, &job);
        assert!(result.length >= old_right);
    }

    #[test]
    fn real_right_edge_controls_target_even_when_strip_is_wider() {
        let inst = sheet(Some(10.));
        let mut job = short_job(1);
        let poses = vec![Placement {
            type_idx: 0,
            set_id: 1,
            tx: inst.l - 10.,
            ty: 11.,
            theta: 0.,
        }];
        let seed = import_seed(&inst, &job, &poses);
        assert!(f64::from(seed.strip_width()) > inst.l);
        let hit = AtomicBool::new(false);
        let mut listener = Target {
            trace: None,
            moves: 0,
            separation_secs: 0.,
            inst: &inst,
            shift: shift(&job),
            length: Some(inst.l - 0.01),
            hit: &hit,
            best_width: None,
            last_improve: &Cell::new(Instant::now()),
        };
        listener.report(ReportType::ExplFeas, &seed);
        assert!(!hit.load(Ordering::Acquire));
        listener.length = Some(inst.l);
        listener.report(ReportType::ExplFeas, &seed);
        assert!(hit.load(Ordering::Acquire));
        job.warm_start = Some(poses);
        let result = check_strip(&inst, &job);
        assert!((result.length - inst.l).abs() < 0.001);
        assert!((result.placements[0].ty - 11.).abs() < 0.001);
    }

    #[test]
    fn impossible_seed_width_can_grow_on_cold_construction() {
        let mut inst = sheet(Some(10.));
        inst.w = 22.;
        let mut job = short_job(2);
        let mut poses = overlapping_pair();
        for p in &mut poses {
            p.ty = 11.;
        }
        job.warm_start = Some(poses);
        assert!(check_strip(&inst, &job).length > 40.);
    }

    #[test]
    fn cancelled_separation_cannot_return_imported_overlap() {
        let mut job = short_job(2);
        job.warm_start = Some(overlapping_pair());
        job.cancel.store(true, Ordering::Release);
        let err = solve_strip(&sheet(Some(10.)), &job).unwrap_err();
        assert!(err.starts_with("warm start:"), "{err}");
    }
}
