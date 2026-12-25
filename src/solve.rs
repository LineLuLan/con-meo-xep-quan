//! Deadline-bound search. Only repaired, strictly checked placements can win.
//! Sparrow polls cancellation cooperatively. Keep the final I/O reserve even
//! if construction stalls, and recheck shutdown latency on larger instances.
use crate::{
    Instance, Placement, Solution,
    engine::{Angles, StripJob, StripResult, parse_angles, solve_strip, sparrow_overrides},
    geom::{Bounds, rotate},
    io::emit,
    period, pitch, shelf,
    squeeze::{SqueezeOptions, SqueezeResult},
    validate::{Mode, repair, validate},
    weave, wrap,
};
use sparrow::consts::{DEFAULT_COMPRESS_TIME_RATIO, DEFAULT_EXPLORE_TIME_RATIO};
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    panic::catch_unwind,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Strategy {
    A,
    B,
    Ab,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Warm {
    Stack,
    Squeeze,
    Tiling,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum ShrinkPlan {
    Shortest,
    MinNeed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileUnit {
    Auto,
    Fixed(usize),
}

fn parse_tile_unit(value: &str) -> Result<TileUnit, String> {
    if value == "auto" {
        return Ok(TileUnit::Auto);
    }
    value
        .parse::<usize>()
        .ok()
        .filter(|&n| n > 0)
        .map(TileUnit::Fixed)
        .ok_or_else(|| "tile unit must be auto or a positive integer".into())
}

// Auto targets about 40 units per sheet and caps the largest tile at 480
// pieces when possible. The effect on small sets awaits benchmarking.
fn tile_unit(mode: TileUnit, n_max: usize, items_per_set: usize, max_k: usize) -> usize {
    match mode {
        TileUnit::Fixed(n) => n,
        TileUnit::Auto => {
            let cap = (480 / max_k.saturating_mul(items_per_set).max(1)).max(1);
            (n_max / 40).clamp(1, cap)
        }
    }
}

const MAX_SYMMETRIC_CELLS: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SymmetricCells {
    Auto,
    Fixed(usize),
}

impl std::fmt::Display for SymmetricCells {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Fixed(n) => write!(f, "{n}"),
        }
    }
}

fn parse_symmetric_cells(value: &str) -> Result<SymmetricCells, String> {
    if value == "auto" {
        return Ok(SymmetricCells::Auto);
    }
    value
        .parse::<usize>()
        .ok()
        .filter(|&n| n <= MAX_SYMMETRIC_CELLS)
        .map(SymmetricCells::Fixed)
        .ok_or_else(|| format!("symmetric cells must be auto or in 0..={MAX_SYMMETRIC_CELLS}"))
}

#[derive(Debug, Default)]
pub struct Progress {
    pub phase: &'static str,
    pub best_n: usize,
}

/// Seconds for tiles, the repeating cell, both ends and squeeze on free rotation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FreeSplit {
    pub cells: f64,
    pub cell: f64,
    pub ends: f64,
    pub squeeze: f64,
}

#[derive(Clone, Debug, clap::Args)]
pub struct Options {
    #[arg(skip)]
    pub progress: Option<Arc<Mutex<Progress>>>,
    #[arg(long, default_value_t = Options::default().deadline)]
    pub deadline: f64,
    /// Repeat tile search and squeeze while time remains.
    #[arg(long)]
    pub keep_going: bool,
    /// Stop starting rounds after this many seconds without a gain.
    #[arg(long, value_name = "SECS")]
    pub patience: Option<f64>,
    #[arg(long, value_enum, default_value_t = Options::default().strategy)]
    pub strategy: Strategy,
    #[arg(long, default_value_t = Options::default().threads)]
    pub threads: usize,
    #[arg(long, default_value_t = Options::default().lane_workers)]
    pub lane_workers: usize,
    #[arg(long, default_value_t = Options::default().cell_secs)]
    pub cell_secs: f64,
    /// Stop each tile, double or reach phase after S seconds without improvement. Zero disables it.
    #[arg(long, value_name = "S", default_value_t = Options::default().stall_secs)]
    pub stall_secs: f64,
    /// Total time in seconds for all tile search waves. Overrides --cell-secs.
    #[arg(long, value_name = "SECS")]
    pub cell_budget: Option<f64>,
    /// Maximum seeds per k, using only spare tile lanes.
    #[arg(long, value_name = "S", default_value_t = Options::default().cell_seeds)]
    pub cell_seeds: usize,
    /// Extra symmetric searches for even tiles in the first pass (auto fills spare lanes, 0 to 16).
    /// Each non-circular piece needs two available angles 180 degrees apart.
    #[arg(long, value_name = "auto|N", default_value_t = Options::default().symmetric_cells,
          value_parser = parse_symmetric_cells)]
    pub symmetric_cells: SymmetricCells,
    /// Seconds to search for a repeating cell. Zero skips the stage.
    #[arg(long, value_name = "S", default_value_t = Options::default().period_secs)]
    pub period_secs: f64,
    /// Seconds shared by both ends of the repeating strip.
    #[arg(long, value_name = "S", default_value_t = Options::default().period_ends_secs)]
    pub period_ends_secs: f64,
    /// Tile budget for instances eligible for the enabled repeating-cell search.
    #[arg(long, value_name = "S")]
    pub period_cell_budget: Option<f64>,
    /// Doubling levels to use with --period-cell-budget (0 to 4).
    #[arg(long, value_name = "N", default_value_t = Options::default().period_double)]
    pub period_double: usize,
    #[arg(skip)]
    pub free_split: Option<FreeSplit>,
    /// Seconds for symmetric wrap patterns and full sheets. Zero skips this stage.
    #[arg(long, value_name = "S", default_value_t = Options::default().weave_secs)]
    pub weave_secs: f64,
    /// Fraction of the weave budget for pattern search (strictly between 0 and 1).
    #[arg(long, value_name = "F", default_value_t = Options::default().weave_share)]
    pub weave_share: f64,
    /// Tiles per size (1 to 4).
    #[arg(long, value_name = "K", default_value_t = Options::default().tile_keep,
          value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..=4))]
    pub tile_keep: usize,
    /// Sets per tile size increment. Use 1 for consecutive sizes.
    #[arg(long, value_name = "auto|N", default_value = "auto", value_parser = parse_tile_unit)]
    pub tile_unit: TileUnit,
    /// Rotations for tiles and doubling, continuous or comma-separated degrees.
    #[arg(long, default_value = "continuous", value_parser = parse_angles)]
    pub cell_angles: Angles,
    /// Degree spacing for piece ranges when a job needs samples.
    #[arg(long = "range-step", default_value_t = Options::default().range_step_deg, value_parser = parse_range_step)]
    pub range_step_deg: f64,
    /// Override --cell-angles for extra seeds on spare tile lanes.
    #[arg(long, value_parser = parse_angles)]
    pub seed_angles: Option<Angles>,
    #[arg(long, default_value_t = Options::default().max_k)]
    pub max_k: usize,
    /// Block sizes for the fallback without half-turns. Presets set it; an
    /// explicit `--max-k` clears it.
    #[arg(skip)]
    pub limited_max_k: Option<usize>,
    #[arg(long, default_value_t = Options::default().double)]
    pub double: usize,
    #[arg(long, default_value_t = Options::default().double_secs)]
    pub double_secs: f64,
    #[arg(long, action = clap::ArgAction::Set, default_value_t = Options::default().shrink)]
    pub shrink: bool,
    #[arg(long, value_enum, default_value_t = Options::default().shrink_plan)]
    pub shrink_plan: ShrinkPlan,
    #[arg(long, default_value_t = Options::default().shrink_secs)]
    pub shrink_secs: f64,
    /// Seconds per round for compressing the current tiles when the best layout is close to one more set. Zero skips it.
    #[arg(long, value_name = "S", default_value_t = Options::default().reach_secs)]
    pub reach_secs: f64,
    /// Limit reach jobs to S seconds from process start, including earlier search phases.
    #[arg(long, value_name = "S")]
    pub reach_until: Option<f64>,
    /// Run reach only when the missing length for one more set is at most this fraction of the used sheet length.
    #[arg(long, value_name = "F", default_value_t = Options::default().reach_gate)]
    pub reach_gate: f64,
    /// Seconds for re-solving the last sets plus the unused end of the sheet with one more set. Zero skips it.
    #[arg(long, value_name = "S", default_value_t = Options::default().tail_secs)]
    pub tail_secs: f64,
    /// Seconds for fitting extra sets with per-type lattices and a Sparrow finish. Zero skips it.
    #[arg(long, value_name = "S", default_value_t = Options::default().lattice_secs)]
    pub lattice_secs: f64,
    /// Seconds for squeezing the tiling for one more set onto the sheet with all pieces moving together. Zero skips it.
    #[arg(long, value_name = "S", default_value_t = Options::default().squeeze_secs)]
    pub squeeze_secs: f64,
    /// Maximum distinct tilings to squeeze per target (1 to 8).
    #[arg(long, value_name = "N", default_value_t = Options::default().squeeze_starts,
          value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..=8))]
    pub squeeze_starts: usize,
    /// Skip the squeeze when the tiling for one more set is longer than the sheet by more than this fraction of its length.
    #[arg(long, value_name = "F", default_value_t = Options::default().squeeze_max)]
    pub squeeze_max: f64,
    #[arg(long, action = clap::ArgAction::Set, default_value_t = Options::default().pitch)]
    pub pitch: bool,
    #[arg(long, value_enum, default_value_t = Options::default().warm)]
    pub warm: Warm,
    #[arg(long, default_value_t = Options::default().jump_secs)]
    pub jump_secs: f64,
    /// Cap each race attempt and stop on a missed next set. Zero skips the race.
    #[arg(long)]
    pub race_secs: Option<f64>,
}

fn parse_range_step(value: &str) -> Result<f64, String> {
    let step = value.parse::<f64>().map_err(|e| e.to_string())?;
    crate::engine::check_range_step(step)?;
    Ok(step)
}

impl Default for Options {
    fn default() -> Self {
        Self {
            progress: None,
            deadline: 100.,
            keep_going: false,
            patience: None,
            strategy: Strategy::Ab,
            threads: thread::available_parallelism().map_or(8, |threads| threads.get()),
            lane_workers: StripJob::default().workers,
            cell_secs: 25.,
            stall_secs: 0.,
            cell_budget: None,
            cell_seeds: 1,
            symmetric_cells: SymmetricCells::Fixed(0),
            period_secs: 0.,
            period_ends_secs: 12.,
            period_cell_budget: None,
            period_double: 0,
            free_split: None,
            weave_secs: 0.,
            weave_share: 0.5,
            tile_keep: 1,
            tile_unit: TileUnit::Auto,
            cell_angles: Angles::Continuous,
            range_step_deg: StripJob::default().range_step_deg,
            seed_angles: None,
            max_k: 4,
            limited_max_k: None,
            double: 0,
            double_secs: 10.,
            shrink: false,
            shrink_plan: ShrinkPlan::Shortest,
            shrink_secs: 20.,
            reach_secs: 0.,
            reach_until: None,
            reach_gate: 0.025,
            tail_secs: 0.,
            lattice_secs: 0.,
            squeeze_secs: 0.,
            squeeze_starts: 1,
            squeeze_max: 0.02,
            pitch: true,
            warm: Warm::Stack,
            jump_secs: 15.,
            race_secs: None,
        }
    }
}

/// Ordinary tile and squeeze budgets on every build. On 2026-12-25 the
/// 86/10 split gave 553 sets on 28 files against 543 for 50/30.
pub const CONTEST_CELL_BUDGET: f64 = 86.;
pub const CONTEST_SQUEEZE_SECS: f64 = 10.;

pub const QUICK_DEADLINE: f64 = 45.;
const QUICK_CELL_BUDGET: f64 = 15.;
const QUICK_DOUBLE: usize = 1;
const QUICK_DOUBLE_SECS: f64 = 5.;
const QUICK_SQUEEZE_SECS: f64 = 8.;
pub const SLOW_DEADLINE: f64 = 290.;
const ROUND_MIN_SECS: u64 = 12;

#[derive(Debug, PartialEq)]
struct CellJob<'a> {
    k: usize,
    seed: u64,
    angles: &'a Angles,
    symmetric: bool,
}

impl Options {
    /// Scale quick below 45 s and blend into contest. Above 110 s, blend
    /// repeating-cell budgets up to slow and scale the ordinary fallback.
    /// From 220 s the fallback reserves 70 s after tiling.
    pub fn timed(secs: f64) -> Result<Self, String> {
        if !(10.0..=300.0).contains(&secs) {
            return Err("seconds must be finite and in 10..=300".into());
        }
        let mut opts = Self::contest();
        if secs < opts.deadline {
            let blend = |quick: f64, contest: f64| {
                if secs <= QUICK_DEADLINE {
                    quick * (secs / QUICK_DEADLINE)
                } else {
                    quick
                        + (contest - quick)
                            * ((secs - QUICK_DEADLINE) / (opts.deadline - QUICK_DEADLINE))
                }
            };
            opts.cell_budget = Some(blend(QUICK_CELL_BUDGET, CONTEST_CELL_BUDGET));
            opts.double_secs = blend(QUICK_DOUBLE_SECS, opts.double_secs);
            opts.squeeze_secs = blend(QUICK_SQUEEZE_SECS, opts.squeeze_secs);
            opts.period_cell_budget = opts.period_cell_budget.map(|s| blend(9., s));
            opts.period_secs = blend(18., opts.period_secs);
            opts.period_ends_secs = blend(6., opts.period_ends_secs);
            // Below 20 s the original split leaves more usable cell time.
            opts.free_split = opts.free_split.filter(|_| secs >= 20.).map(|s| FreeSplit {
                cells: blend(5., s.cells),
                cell: blend(22., s.cell),
                ends: blend(7., s.ends),
                squeeze: blend(7., s.squeeze),
            });
            if secs < 78. {
                opts.double = QUICK_DOUBLE;
            }
        } else {
            let fraction =
                (secs.min(SLOW_DEADLINE) - opts.deadline) / (SLOW_DEADLINE - opts.deadline);
            let blend = |contest: f64, slow: f64| contest + (slow - contest) * fraction;
            opts.period_cell_budget = opts.period_cell_budget.map(|s| blend(s, 60.));
            opts.period_secs = blend(opts.period_secs, 160.);
            opts.period_ends_secs = blend(opts.period_ends_secs, 20.);
            opts.free_split = opts.free_split.map(|s| FreeSplit {
                cells: blend(s.cells, 10.),
                cell: blend(s.cell, 225.),
                ends: blend(s.ends, 30.),
                squeeze: blend(s.squeeze, 15.),
            });
            let scale = secs / opts.deadline;
            opts.cell_budget = Some(CONTEST_CELL_BUDGET * scale);
            opts.squeeze_secs *= scale;
            if secs >= 2. * opts.deadline {
                opts.max_k = 4;
                opts.period_double = 2;
                opts.cell_budget = Some(secs - 70.);
                opts.squeeze_secs = 40.;
                opts.tile_keep = 3;
                opts.squeeze_starts = 4;
            }
        }
        opts.keep_going = secs > opts.deadline;
        opts.deadline = secs;
        Ok(opts)
    }

    /// On 2026-12-25 repeating cells gave 699 sets on 33 files against
    /// 689 with the best ordinary split. Recheck on the contest cluster.
    pub fn contest() -> Self {
        Self {
            deadline: 110.,
            max_k: 2,
            double: 2,
            double_secs: QUICK_DOUBLE_SECS,
            limited_max_k: Some(4),
            period_cell_budget: Some(20.),
            period_secs: 64.,
            period_ends_secs: 12.,
            period_double: 0,
            // At 110 s the cell beat blocks on 666 of 900 files and tied
            // on the rest (2026-12-26). Limited angles can still favor blocks.
            free_split: Some(FreeSplit {
                cells: 8.,
                cell: 74.,
                ends: 14.,
                squeeze: CONTEST_SQUEEZE_SECS,
            }),
            race_secs: Some(0.),
            cell_budget: Some(CONTEST_CELL_BUDGET),
            symmetric_cells: SymmetricCells::Auto,
            squeeze_secs: CONTEST_SQUEEZE_SECS,
            ..Self::default()
        }
    }

    // Decide once before scheduling tile waves, including later rounds.
    fn period_schedule(&self, inst: &Instance) -> std::borrow::Cow<'_, Self> {
        let mut schedule = std::borrow::Cow::Borrowed(self);
        if self.period_secs > 0. && period::serves(inst) {
            if let Some(split) = self.free_split
                && !inst.has_limits()
            {
                let local = schedule.to_mut();
                local.cell_budget = Some(split.cells);
                local.period_cell_budget = local.cell_budget;
                local.period_secs = split.cell;
                local.period_ends_secs = split.ends;
                local.squeeze_secs = split.squeeze;
                local.max_k = local.max_k.min(2);
                local.double = 0;
            } else if let Some(seconds) = self.period_cell_budget {
                let local = schedule.to_mut();
                local.cell_budget = Some(seconds);
                local.double = self.period_double;
            }
            return schedule;
        }
        if self.period_secs > 0. {
            schedule.to_mut().period_secs = 0.;
        }
        // The presets search two block sizes since symmetric blocks fill the
        // other lanes. Without half-turns those are off: four sizes then gave
        // 143 sets on 8 files against 139 (+-3 degrees, 2026-12-25).
        if let Some(max_k) = self.limited_max_k
            && !crate::engine::allows_half_turns(inst, &self.cell_angles, self.range_step_deg)
        {
            schedule.to_mut().max_k = max_k;
        }
        schedule
    }

    pub(crate) fn publish(&self, phase: &'static str, best_n: usize) {
        if let Some(progress) = &self.progress {
            *progress.lock().unwrap() = Progress { phase, best_n };
        }
    }

    fn lanes(&self) -> usize {
        (self.threads.saturating_sub(1) / self.lane_workers).max(1)
    }

    fn waves(&self) -> usize {
        self.max_k.div_ceil(self.lanes())
    }

    fn tile_secs(&self) -> f64 {
        self.tile_secs_for(self.max_k)
    }

    fn tile_secs_for(&self, jobs: usize) -> f64 {
        self.cell_budget.map_or(self.cell_secs, |budget| {
            budget / jobs.div_ceil(self.lanes()) as f64
        })
    }

    fn cell_jobs(&self, inst: &Instance, unit: usize) -> Vec<CellJob<'_>> {
        let normal = |j, seed| CellJob {
            k: j * unit,
            seed,
            angles: &self.cell_angles,
            symmetric: false,
        };
        let mut jobs: Vec<_> = (1..=self.max_k).map(|j| normal(j, 1)).collect();
        // Fill only the original spare lanes before appending symmetric searches.
        let spare = self.waves() * self.lanes() - self.max_k;
        let seed_angles = self.seed_angles.as_ref().unwrap_or(&self.cell_angles);
        jobs.extend(
            (2..=self.cell_seeds)
                .flat_map(|round| (1..=self.max_k).rev().map(move |j| (round, j)))
                .take(spare)
                .map(|(round, j)| CellJob {
                    angles: seed_angles,
                    ..normal(j, 1000 * round as u64 + j as u64)
                }),
        );
        // Resolve after seed placement and any server thread sharing. Only
        // the first pass can spend a second contest budget on another wave.
        let count = match self.symmetric_cells {
            SymmetricCells::Fixed(n) => n,
            SymmetricCells::Auto => {
                let budget_waves = self
                    .cell_budget
                    .map_or(0, |budget| ((budget / CONTEST_CELL_BUDGET) as usize).min(2));
                self.waves()
                    .max(budget_waves)
                    .saturating_mul(self.lanes())
                    .saturating_sub(jobs.len())
                    .min(MAX_SYMMETRIC_CELLS)
            }
        };
        if count == 0 {
            return jobs;
        }
        if !crate::engine::allows_half_turns(inst, &self.cell_angles, self.range_step_deg) {
            if std::env::var_os("HPFN_DEBUG").is_some() {
                eprintln!("hpfn-debug: --symmetric-cells disabled by rotation limits");
            }
            return jobs;
        }
        let even = (1..=self.max_k).filter(|j| (j * unit).is_multiple_of(2));
        for (i, j) in even.cycle().take(count).enumerate() {
            jobs.push(CellJob {
                symmetric: true,
                ..normal(j, 5000 + i as u64)
            });
        }
        jobs
    }
}

// Search moves its one reference into Outcome. Engine lanes and before()
// workers acquire their own before spawn, including late starts and panics.
#[derive(Debug, Default)]
pub struct LiveLanes(pub(crate) Arc<()>);

impl LiveLanes {
    pub fn count(&self) -> usize {
        Arc::strong_count(&self.0) - 1
    }
}

#[derive(Debug)]
pub struct Outcome {
    pub solution: Solution,
    pub shelf_n: usize,
    pub b_n: usize,
    pub final_n: usize,
    pub attempts: u64,
    pub best_ms: u64,
    pub trace: Vec<TraceEvent>,
    pub live_lanes: LiveLanes,
}

#[derive(Debug)]
pub struct TraceEvent {
    pub ms: u64,
    pub phase: &'static str,
    pub n: usize,
}

pub fn format_trace(trace: &[TraceEvent]) -> String {
    trace
        .iter()
        .map(|e| format!("{}:{}@{}", e.phase, e.n, e.ms))
        .collect::<Vec<_>>()
        .join(";")
}

struct BestStore(Mutex<Best>);

struct Best {
    n: usize,
    last_gain: Instant,
    solution: Solution,
    start: Instant,
    trace: Vec<TraceEvent>,
}

impl Best {
    fn record(&mut self, phase: &'static str) {
        self.trace.push(TraceEvent {
            ms: self.start.elapsed().as_millis() as u64,
            phase,
            n: self.n,
        });
    }
}

// Validation and repair have no cancellation API. Bound the caller's wait
// and keep late results isolated from the store, just like engine lanes.
pub(crate) fn before<T: Send + 'static>(
    cutoff: Instant,
    live_lanes: &LiveLanes,
    work: impl FnOnce() -> T + Send + 'static,
) -> Option<T> {
    if Instant::now() >= cutoff {
        return None;
    }
    let (tx, rx) = mpsc::channel();
    let lane = live_lanes.0.clone();
    thread::spawn(move || {
        let _lane = lane;
        if Instant::now() < cutoff {
            let _ = tx.send(work());
        }
    });
    let wait = cutoff.saturating_duration_since(Instant::now());
    match rx.recv_timeout(wait) {
        Ok(value) => (Instant::now() < cutoff).then_some(value),
        Err(mpsc::RecvTimeoutError::Timeout) => None,
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            eprintln!("hpfn: worker stopped before returning a result");
            None
        }
    }
}

pub(crate) fn checked(inst: &Instance, mut sol: Solution) -> Result<(usize, Solution), String> {
    let mut report = validate(inst, &emit(inst, &sol), Mode::Strict)?;
    if report.ne > 0 {
        sol = repair(inst, &sol, Mode::Strict)?;
        report = validate(inst, &emit(inst, &sol), Mode::Strict)?;
    }
    if report.ne > 0 {
        return Err(format!("strict validation failed: {:?}", report.violations));
    }
    Ok((report.n_valid, sol))
}

/// A repeating strip wins only with all `m` sets strictly valid.
fn period_winner(inst: &Instance, sol: Solution, m: usize) -> Option<(usize, Solution)> {
    checked(inst, sol).ok().filter(|hit| hit.0 == m)
}

impl BestStore {
    fn new(start: Instant, n: usize, solution: Solution) -> Self {
        let mut best = Best {
            n,
            last_gain: start,
            solution,
            start,
            trace: Vec::new(),
        };
        best.record("shelf");
        Self(Mutex::new(best))
    }

    fn mark(&self, phase: &'static str) {
        self.0.lock().unwrap().record(phase);
    }

    fn offer(&self, phase: &'static str, (n, solution): (usize, Solution)) -> bool {
        let mut best = self.0.lock().unwrap();
        if n <= best.n {
            return false;
        }
        best.n = n;
        best.last_gain = Instant::now();
        best.solution = solution;
        // Timestamp inside the update lock so competing offers stay in order.
        best.record(phase);
        true
    }
}

fn bounds(inst: &Instance, p: &Placement) -> Bounds {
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

pub(crate) fn extent(inst: &Instance, sol: &Solution) -> (f64, f64) {
    if sol.placements.is_empty() {
        return (0., 0.);
    }
    sol.placements
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| {
            let b = bounds(inst, p);
            (lo.min(p.tx + b.lo[0]), hi.max(p.tx + b.hi[0]))
        })
}

fn boxed_gap() -> f64 {
    // Guard against rounding both translations to ten decimal places.
    StripJob::default().min_sep + 1e-9
}

// The area bound ignores spacing and can reach billions for tiny circles.
// Up to 12 cells (8 cold + 4 doubled) give 24 variants and 240,024 pitch DP slots.
// Keep n_max intact for reporting. Revisit the cap if larger plans are needed.
pub(crate) const PLAN_CAP: usize = 10_000;

pub(crate) fn plan_table<T: Copy>(limit: usize, width: usize, initial: T) -> Option<Vec<T>> {
    let slots = limit.checked_add(1)?.checked_mul(width)?;
    let mut table = Vec::new();
    table.try_reserve_exact(slots).ok()?;
    table.resize(slots, initial);
    Some(table)
}

// Index by value, retaining the shortest exact f64 length for each count.
// Each cell can be used again, including after an unreachable smaller count.
fn knapsack(cells: &[(f64, usize)], capacity: f64, limit: usize) -> Vec<usize> {
    let gap = boxed_gap();
    let limit = limit.min(PLAN_CAP);
    let Some(mut table) = plan_table(limit, 1, (f64::INFINITY, 0usize)) else {
        return Vec::new();
    };
    table[0].0 = 0.;
    let mut best = 0;
    for n in 1..=limit {
        for (i, &(length, k)) in cells.iter().enumerate() {
            if k <= n {
                let next = table[n - k].0 + (length + gap);
                if next <= capacity && next < table[n].0 {
                    table[n] = (next, i);
                    best = n;
                }
            }
        }
    }
    let mut plan = Vec::new();
    if plan.try_reserve_exact(best).is_err() {
        return plan;
    }
    while best > 0 {
        let i = table[best].1;
        plan.push(i);
        best -= cells[i].1;
    }
    plan
}

#[derive(Default)]
struct Cells {
    weights: Vec<(f64, usize)>,
    solutions: Vec<Solution>,
    variants: Vec<(usize, f64)>,
    pitches: Vec<Vec<f64>>,
}

impl Cells {
    // Rotated pitch variants follow the boxed cells and have no weight index.
    fn boxed_copy(&self) -> Self {
        Self {
            weights: self.weights.clone(),
            solutions: self.solutions[..self.weights.len()].to_vec(),
            ..Self::default()
        }
    }

    fn add(&mut self, inst: &Instance, k: usize, cell: Solution) {
        let (lo, hi) = extent(inst, &cell);
        self.weights.push((hi - lo, k));
        self.solutions.push(cell);
    }

    // Only merge boxed tiles. A pitched copy has additional solution indices.
    fn merge(&mut self, inst: &Instance, k: usize, cell: Solution) -> bool {
        debug_assert_eq!(self.weights.len(), self.solutions.len());
        if let Some(i) = self.weights.iter().position(|&(_, count)| count == k) {
            let (lo, hi) = extent(inst, &cell);
            if hi - lo < self.weights[i].0 {
                self.weights[i].0 = hi - lo;
                self.solutions[i] = cell;
                return true;
            }
            return false;
        }
        self.add(inst, k, cell);
        true
    }

    // Keep each size together in its first arrival slot. Only the opt-in
    // pool treats near-equal widths as duplicates.
    fn keep(&mut self, inst: &Instance, k: usize, cell: Solution, limit: usize) -> bool {
        if limit == 1 {
            return self.merge(inst, k, cell);
        }
        debug_assert_eq!(self.weights.len(), self.solutions.len());
        let (lo, hi) = extent(inst, &cell);
        let width = hi - lo;
        let first = self
            .weights
            .iter()
            .position(|&(_, n)| n == k)
            .unwrap_or(self.weights.len());
        if let Some(i) = self
            .weights
            .iter()
            .position(|&(w, n)| n == k && (w - width).abs() <= SAME_TILE_MM)
        {
            if width < self.weights[i].0 {
                self.weights[i].0 = width;
                self.solutions[i] = cell;
                return true;
            }
            return false;
        }
        let mut pos = first;
        let mut end = first;
        for &(w, n) in &self.weights[first..] {
            if n != k {
                break;
            }
            pos += usize::from(w < width);
            end += 1;
        }
        if pos == first + limit {
            return false;
        }
        self.weights.insert(pos, (width, k));
        self.solutions.insert(pos, cell);
        if end == first + limit {
            self.weights.remove(end);
            self.solutions.remove(end);
        }
        true
    }

    fn boxed(&self, inst: &Instance, cutoff: Instant) -> Option<Solution> {
        let capacity = inst.l + boxed_gap();
        let plan = knapsack(&self.weights, capacity, inst.n_max());
        (Instant::now() < cutoff).then(|| tile(inst, &self.solutions, &plan))
    }

    fn prepare_pitch(&mut self, inst: &Instance, cutoff: Instant) -> Option<()> {
        // Keep the original indices for the boxed plan. The race reuses the
        // same directed pitches for every exact target, including jumps.
        let count = self.weights.len();
        for i in 0..count {
            if Instant::now() >= cutoff {
                return None;
            }
            self.solutions
                .push(pitch::rotate_cell(inst, &self.solutions[i]));
        }
        self.variants = self
            .solutions
            .iter()
            .zip(self.weights.iter().cycle())
            .map(|(cell, &(_, k))| {
                let (lo, hi) = extent(inst, cell);
                (k, hi - lo)
            })
            .collect();
        self.pitches = pitch::matrix(inst, &self.solutions, StripJob::default().min_sep, cutoff)?;
        Some(())
    }

    fn pitched(&self, inst: &Instance, cutoff: Instant) -> Option<Solution> {
        let seq = pitch::plan(&self.variants, &self.pitches, inst.l, inst.n_max());
        (Instant::now() < cutoff)
            .then(|| pitch::tile_pitched(inst, &self.solutions, &seq, &self.pitches))
    }

    // Transfer the cache with the work. Only a completed candidate can
    // return it to the race, so partial pitch matrices are never visible.
    fn evaluate(
        &mut self,
        inst: &Arc<Instance>,
        pitch: bool,
        cutoff: Instant,
        live_lanes: &LiveLanes,
    ) -> Result<Option<(usize, Solution)>, String> {
        let mut cells = std::mem::take(self);
        let inst = inst.clone();
        let result = before(cutoff, live_lanes, move || {
            let sol = if pitch {
                cells.prepare_pitch(&inst, cutoff)?;
                cells.pitched(&inst, cutoff)?
            } else {
                cells.boxed(&inst, cutoff)?
            };
            (Instant::now() < cutoff).then(|| (checked(&inst, sol), cells))
        });
        let Some((candidate, cells)) = result.flatten() else {
            return Ok(None);
        };
        *self = cells;
        candidate.map(Some)
    }

    fn best_tiling(
        &mut self,
        inst: &Arc<Instance>,
        use_pitch: bool,
        cutoff: Instant,
        live_lanes: &LiveLanes,
    ) -> Result<Option<(usize, Solution)>, String> {
        let Some(boxed) = self.evaluate(inst, false, cutoff, live_lanes)? else {
            return Ok(None);
        };
        if use_pitch && pitch::can_rotate(inst, &self.solutions) {
            let Some(pitched) = self.evaluate(inst, true, cutoff, live_lanes)? else {
                return Ok(Some(boxed));
            };
            // Experiment log: per-variant width vs best pitch, and both tilings.
            if std::env::var_os("HPFN_DEBUG").is_some() {
                for (v, &(k, w)) in self.variants.iter().enumerate() {
                    let best = self
                        .pitches
                        .iter()
                        .map(|row| row[v])
                        .fold(f64::INFINITY, f64::min);
                    eprintln!(
                        "hpfn-debug: variant {v} k={k} width={w:.1} self_pitch={:.1} best_in={best:.1}",
                        self.pitches[v][v]
                    );
                }
                eprintln!(
                    "hpfn-debug: boxed n={} len={:.1}; pitched n={} len={:.1}",
                    boxed.0,
                    extent(inst, &boxed.1).1,
                    pitched.0,
                    extent(inst, &pitched.1).1
                );
            }
            if pitched.0 >= boxed.0 {
                return Ok(Some(pitched));
            }
        }
        Ok(Some(boxed))
    }

    fn warm_plan(&self, target: usize) -> Option<Vec<usize>> {
        if self.pitches.is_empty() {
            exact_plan(&self.weights, target)
        } else {
            pitch::exact_plan(&self.variants, &self.pitches, target)
        }
    }

    fn materialize(&self, inst: &Instance, seq: &[usize]) -> Solution {
        if self.pitches.is_empty() {
            tile(inst, &self.solutions, seq)
        } else {
            pitch::tile_pitched(inst, &self.solutions, seq, &self.pitches)
        }
    }

    fn warm_tiling(&self, inst: &Instance, target: usize) -> Option<Solution> {
        Some(self.materialize(inst, &self.warm_plan(target)?))
    }

    fn copies(&self, plan: &[usize]) -> Vec<usize> {
        let mut copies = vec![0; self.weights.len()];
        for &i in plan {
            copies[i % self.weights.len()] += 1;
        }
        copies
    }

    fn squeeze_plans(&self, target: usize, limit: usize, end: Instant) -> Vec<Vec<usize>> {
        let mut plans = Vec::new();
        let mut seen = BTreeSet::new();
        let mut queue = VecDeque::from([BTreeSet::<usize>::new()]);
        let count = self.weights.len();
        while let Some(forbidden) = queue.pop_front() {
            if Instant::now() >= end {
                break;
            }
            let plan = if forbidden.is_empty() {
                self.warm_plan(target)
            } else if self.pitches.is_empty() {
                let mut weights = self.weights.clone();
                for &i in &forbidden {
                    weights[i].1 = target + 1;
                }
                exact_plan(&weights, target)
            } else {
                // Leave the pitch matrix indexed as built, disabling both poses.
                let mut variants = self.variants.clone();
                for &i in &forbidden {
                    variants[i].0 = target + 1;
                    variants[i + count].0 = target + 1;
                }
                pitch::exact_plan(&variants, &self.pitches, target)
            };
            let Some(plan) = plan else { continue };
            let copies = self.copies(&plan);
            if !seen.insert(copies.clone()) {
                continue;
            }
            plans.push(plan);
            if plans.len() == limit {
                break;
            }
            for (i, n) in copies.into_iter().enumerate() {
                if n > 0 {
                    let mut next = forbidden.clone();
                    next.insert(i);
                    queue.push_back(next);
                }
            }
        }
        plans
    }
}

fn exact_plan(cells: &[(f64, usize)], target: usize) -> Option<Vec<usize>> {
    if cells.is_empty() || target > PLAN_CAP {
        return None;
    }
    // Without a capacity limit the best reachable count can still be below target.
    let plan = knapsack(cells, f64::INFINITY, target);
    let count = plan.iter().map(|&i| cells[i].1).sum::<usize>();
    (count == target).then_some(plan)
}

fn tile(inst: &Instance, cells: &[Solution], plan: &[usize]) -> Solution {
    let mut sol = Solution::default();
    let gap = boxed_gap();
    let mut left = 0.;
    let mut offset = 0;
    for &i in plan {
        let cell = &cells[i];
        let (min, max) = extent(inst, cell);
        let dx = left - min;
        let mut count = 0;
        for p in &cell.placements {
            count = count.max(p.set_id);
            sol.placements.push(Placement {
                tx: p.tx + dx,
                set_id: p.set_id + offset,
                ..*p
            });
        }
        offset += count;
        left += (max - min) + gap;
    }
    sol
}

fn warm_start(
    inst: &Instance,
    best: &Solution,
    shelf: &Solution,
    n: usize,
    target: usize,
) -> Option<Vec<Placement>> {
    let template = if shelf.placements.is_empty() {
        best
    } else {
        shelf
    };
    if template.placements.is_empty() {
        return None;
    }
    let mut poses = best.placements.clone();
    let gap = StripJob::default().min_sep + 0.001;
    let mut x = extent(inst, best).1 + gap;
    let mut y = gap;
    let mut width: f64 = 0.;
    for id in n + 1..=target {
        for p in template.placements.iter().filter(|p| p.set_id == 1) {
            let b = bounds(inst, p);
            let [w, h] = b.size();
            if y + h + gap > inst.w {
                x += width + gap;
                width = 0.;
                y = gap.min((inst.w - h).max(0.) / 2.);
            }
            poses.push(Placement {
                set_id: id as u32,
                tx: x - b.lo[0],
                ty: y - b.lo[1],
                ..*p
            });
            width = width.max(w);
            y += h + gap;
        }
    }
    // A loose incumbent can leave room even for the extra columns.
    let shift = (inst.l + gap - (x + width)).max(0.);
    for p in &mut poses[best.placements.len()..] {
        p.tx += shift;
    }
    Some(poses)
}

fn squeeze(inst: &Instance, mut sol: Solution) -> Option<Vec<Placement>> {
    let right = extent(inst, &sol).1;
    let scale = if right > inst.l { inst.l / right } else { 1. };
    for p in &mut sol.placements {
        let b = bounds(inst, p);
        let (lo, hi) = (-b.lo[0], inst.l - b.hi[0]);
        // Raw strip cells can contain poses that no horizontal shift can fit.
        if lo > hi || p.ty + b.lo[1] < 0. || p.ty + b.hi[1] > inst.w {
            return None;
        }
        if right > inst.l {
            p.tx = (p.tx * scale).clamp(lo, hi);
        }
        if p.tx + b.lo[0] < 0. || p.tx + b.hi[0] > inst.l {
            return None;
        }
    }
    Some(sol.placements)
}

fn double_source(weights: &[(f64, usize)]) -> Option<usize> {
    (0..weights.len()).min_by(|&a, &b| {
        let (wa, ka) = weights[a];
        let (wb, kb) = weights[b];
        (wa / ka as f64)
            .total_cmp(&(wb / kb as f64))
            .then_with(|| kb.cmp(&ka))
    })
}

// Reserve time for tiling, pitch and the race at admission. Once admitted,
// a level drains like the cold batch, even if Sparrow exceeds its budget.
const DOUBLE_RESERVE: Duration = Duration::from_secs(15);

fn double_has_time(left: Duration, secs: f64) -> bool {
    Duration::try_from_secs_f64(secs)
        .ok()
        .and_then(|duration| duration.checked_add(DOUBLE_RESERVE))
        .is_some_and(|required| left >= required)
}

fn double_improves(warm: f64, width: f64) -> bool {
    width < warm - 1e-6
}

// Check inside the lane so validation also respects the receive cutoff.
// Repair could drop sets and invalidate the next level's warm start.
fn checked_double(inst: &Instance, k: usize, strip: StripResult) -> Result<StripResult, String> {
    let mut region = Solution {
        placements: strip.placements,
    };
    // A strip's horizontal origin is arbitrary. Preserve all relative poses.
    let (lo, _) = extent(inst, &region);
    for p in &mut region.placements {
        p.tx -= lo;
    }
    let report = validate(inst, &emit(inst, &region), Mode::Strict)?;
    if report.ne != 0 || report.n_valid != k {
        return Err(format!(
            "invalid doubled region: expected {k} sets, got {} valid and {} invalid",
            report.n_valid, report.ne
        ));
    }
    Ok(StripResult {
        placements: region.placements,
        ..strip
    })
}

struct DoubleWinner {
    width: f64,
    region: Solution,
    last_improve_secs: f64,
    elapsed_secs: f64,
}

fn double_winner(inst: &Instance, results: Vec<(usize, StripResult)>) -> Option<DoubleWinner> {
    results
        .into_iter()
        .map(|(lane, strip)| {
            let region = Solution {
                placements: strip.placements,
            };
            let (lo, hi) = extent(inst, &region);
            (
                hi - lo,
                lane,
                region,
                strip.last_improve_secs,
                strip.elapsed_secs,
            )
        })
        .min_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)))
        .map(
            |(width, _, region, last_improve_secs, elapsed_secs)| DoubleWinner {
                width,
                region,
                last_improve_secs,
                elapsed_secs,
            },
        )
}

// Exact plans for a positive target contain at least one cell.
fn shrink_source(weights: &[(f64, usize)], plan: &[usize]) -> (usize, usize) {
    let mut repeats = vec![0; weights.len()];
    for &i in plan {
        repeats[i] += 1;
    }
    let t = *plan
        .iter()
        .max_by_key(|&&i| (repeats[i], weights[i].1, std::cmp::Reverse(i)))
        .unwrap();
    (t, repeats[t])
}

struct ShrinkCandidate {
    plan: Vec<usize>,
    source: usize,
    repeats: usize,
    total: f64,
    need: f64,
    alt: bool,
}

impl ShrinkCandidate {
    fn new(weights: &[(f64, usize)], plan: Vec<usize>, length: f64, alt: bool) -> Self {
        let gap = boxed_gap();
        let total = plan.iter().map(|&i| weights[i].0 + gap).sum::<f64>() - gap;
        // The remainder can reuse the prefix cell or outnumber it.
        let (source, repeats) = shrink_source(weights, &plan);
        Self {
            plan,
            source,
            repeats,
            total,
            need: (total - length) / repeats as f64,
            alt,
        }
    }

    fn precedes(&self, other: &Self, weights: &[(f64, usize)], length: f64) -> bool {
        let score = |c: &Self| c.need / weights[c.source].0;
        match (self.total <= length, other.total <= length) {
            (true, false) => return true,
            (false, true) => return false,
            (true, true) => std::cmp::Ordering::Equal,
            (false, false) => score(self).total_cmp(&score(other)),
        }
        .then_with(|| self.total.total_cmp(&other.total))
        .then_with(|| self.source.cmp(&other.source))
        .is_lt()
    }
}

fn shrink_copies(q: usize) -> std::ops::RangeInclusive<usize> {
    q.saturating_sub(2).max(1)..=q
}

// Keep shortest as the default pending the benchmark. Count duplicates, but
// replace only on a strict improvement so generation order breaks full ties.
fn select_shrink_plan(
    weights: &[(f64, usize)],
    target: usize,
    length: f64,
    mode: ShrinkPlan,
) -> Option<(ShrinkCandidate, usize)> {
    let mut best = ShrinkCandidate::new(weights, exact_plan(weights, target)?, length, false);
    let mut count = 1;
    if mode == ShrinkPlan::MinNeed {
        for (t, &(_, k)) in weights.iter().enumerate() {
            for c in shrink_copies(target / k) {
                let Some(rest) = exact_plan(weights, target - c * k) else {
                    continue;
                };
                let mut plan = vec![t; c];
                plan.extend(rest);
                let candidate = ShrinkCandidate::new(weights, plan, length, true);
                count += 1;
                if candidate.precedes(&best, weights, length) {
                    best = candidate;
                }
            }
        }
    }
    Some((best, count))
}

fn shrink_time(opts: &Options, left: Duration) -> Option<f64> {
    let reserve = if opts.strategy == Strategy::Ab {
        10.
    } else {
        0.
    };
    let secs = opts.shrink_secs.min(left.as_secs_f64() - reserve);
    (secs >= 3.).then_some(secs)
}

// Reserve time for cooperative shutdown across reach rounds and queued jobs.
// Opt-in pending bench 2026-12-16. High confidence in budgets, actual drain time varies.
fn reach_job_secs(secs: f64, until_left: Option<f64>) -> Option<f64> {
    let secs = until_left.map_or(secs, |left| secs.min(left - 0.5));
    (secs >= 3.).then_some(secs)
}

fn reach_round_secs(reach_secs: f64, until_left: Option<f64>, stop_left: f64) -> Option<f64> {
    reach_job_secs(reach_secs.min(stop_left - 3.), until_left)
}

fn reach_shortfall(inst: &Instance, sol: &Solution, n: usize) -> Option<(f64, f64)> {
    if n == 0 || sol.placements.is_empty() {
        return None;
    }
    let used = extent(inst, sol).1;
    let short = used / n as f64 + StripJob::default().min_sep - (inst.l - used);
    Some((short, used))
}

struct TailSet {
    lo: f64,
    hi: f64,
    pieces: Solution,
}

// Compute polygon bounds once per round. Stable sorting preserves the map's
// set ID order when two sets have the same left edge.
fn tail_sets(inst: &Instance, incumbent: &Solution) -> Vec<TailSet> {
    let mut groups = BTreeMap::<u32, Solution>::new();
    for p in &incumbent.placements {
        groups
            .entry(p.set_id)
            .or_default()
            .placements
            .push(p.clone());
    }
    let mut sets: Vec<_> = groups
        .into_values()
        .map(|pieces| {
            let (lo, hi) = extent(inst, &pieces);
            TailSet { lo, hi, pieces }
        })
        .collect();
    sets.sort_by(|a, b| a.lo.total_cmp(&b.lo));
    sets
}

struct TailCut<'a> {
    s: usize,
    prefix: &'a [TailSet],
    region_start: f64,
    target: f64,
}

fn split_tail<'a>(inst: &Instance, sets: &'a [TailSet], s: usize) -> Option<TailCut<'a>> {
    if s == 0 || s >= sets.len() {
        return None;
    }
    let prefix = &sets[..sets.len() - s];
    let x0 = prefix.iter().map(|set| set.hi).reduce(f64::max)?;
    let region_start = x0 + StripJob::default().min_sep;
    let target = inst.l - region_start;
    (target > 0.).then_some(TailCut {
        s,
        prefix,
        region_start,
        target,
    })
}

impl TailCut<'_> {
    fn merge(&self, inst: &Instance, strip: StripResult) -> (f64, Option<Solution>) {
        let mut region = Solution {
            placements: strip.placements,
        };
        let (lo, hi) = extent(inst, &region);
        let width = hi - lo;
        let merged = (width <= self.target).then(|| {
            let mut sol = Solution::default();
            let mut offset = 0;
            for set in self.prefix {
                for p in &set.pieces.placements {
                    offset = offset.max(p.set_id);
                    sol.placements.push(p.clone());
                }
            }
            // solve_strip numbers complete sets from 1, even for offset strips.
            for p in &mut region.placements {
                p.tx = (p.tx - lo) + self.region_start;
                p.set_id += offset;
            }
            sol.placements.append(&mut region.placements);
            sol
        });
        (width, merged)
    }
}

pub(crate) struct SqueezeVariant(f64, f64, usize, f64, f64);

impl SqueezeVariant {
    pub(crate) fn options(&self) -> SqueezeOptions {
        let Self(relax, rot_scale, max_sweeps, step, min_step) = *self;
        SqueezeOptions {
            relax,
            rot_scale,
            max_sweeps,
            step,
            min_step,
            // Contest output keeps 2 um over the 1 mm gap, so a checker with a
            // looser float tolerance than ours still accepts every pair.
            gap_margin: 2e-3,
            ..Default::default()
        }
    }
}

// Sample of 40 train files (2026-12-18): every win came from one of these lanes
// within 15 s; the slow lanes (10000 sweeps, step 0.1) never won and jam at the
// same length, so they only cost time.
pub(crate) const VARIANTS: [SqueezeVariant; 6] = [
    SqueezeVariant(1.9, 1., 3000, 0.25, 0.02),
    SqueezeVariant(1.8, 0.3, 3000, 0.25, 0.02),
    SqueezeVariant(1.8, 1., 3000, 0.25, 0.02),
    SqueezeVariant(1.9, 1., 3000, 0.5, 0.02),
    SqueezeVariant(1.9, 1., 3000, 1., 0.02),
    SqueezeVariant(1.9, 0.3, 3000, 0.5, 0.02),
];

pub(crate) fn baseline_squeeze() -> SqueezeOptions {
    VARIANTS[0].options()
}

type Engine = fn(&Instance, &StripJob) -> Result<StripResult, String>;
/// Lanes that start from one tile often end within microns of each other.
const SAME_TILE_MM: f64 = 0.1;
/// Starts closer than this share their tiles and jam at the same length.
const SAME_START_MM: f64 = 0.5;

type SqueezeJob =
    fn(&Instance, &Solution, f64, &SqueezeOptions, &dyn Fn() -> bool) -> SqueezeResult;

enum SqueezeTarget {
    Won,
    Jammed,
    Stopped,
}

fn squeeze_jobs(starts: &[usize]) -> Vec<(usize, usize)> {
    let mut jobs = Vec::new();
    if starts.first() == Some(&0) {
        jobs.extend((0..VARIANTS.len()).map(|v| (0, v)));
    }
    for v in 0..VARIANTS.len() {
        jobs.extend(starts.iter().filter(|&&s| s != 0).map(|&s| (s, v)));
    }
    jobs
}

fn round_sizes(
    round: u64,
    max_k: usize,
    unit: usize,
    bound: usize,
    items: usize,
) -> Vec<(usize, usize)> {
    for large in [round % 2 == 1, round % 2 == 0] {
        let offset = if large { max_k } else { 0 };
        let sizes: Vec<_> = (1..=max_k)
            .filter_map(|i| {
                let j = offset + i;
                let k = j.checked_mul(unit)?;
                (k <= bound && k.checked_mul(items)? <= 480).then_some((j, k))
            })
            .collect();
        if !sizes.is_empty() {
            return sizes;
        }
    }
    Vec::new()
}

const PERIOD_CERT: Duration = Duration::from_secs(2);

fn weave_target(l: f64, period: f64, n: usize, limit: usize, max: f64) -> Option<usize> {
    let pitch = period / 2.;
    let target = (((l - 60.) / pitch).floor() as usize).clamp(n + 1, limit);
    (target as f64 * pitch <= l * (1. + max)).then_some(target)
}

// A sheet lane always runs to its cutoff. Bank n + 1 with half of the time
// before a jump, because a missed jump leaves nothing behind.
fn weave_targets(n: usize, target: usize) -> Vec<usize> {
    let mut targets = vec![n + 1, target];
    targets.dedup();
    targets
}

fn weave_patterns(
    threads: usize,
    end: Instant,
    run: impl Fn(u64) -> Result<wrap::Outcome, String> + Sync,
) -> Vec<wrap::Outcome> {
    thread::scope(|scope| {
        let run = &run;
        let handles: Vec<_> = (0..threads)
            .take_while(|_| Instant::now() < end)
            .map(|lane| scope.spawn(move || run(6000 + lane as u64)))
            .collect();
        // Join in lane order. Stable sorting preserves that order on ties.
        let mut patterns: Vec<_> = handles
            .into_iter()
            .filter_map(|h| h.join().ok()?.ok())
            .collect();
        patterns.sort_by(|a, b| a.jam_period.total_cmp(&b.jam_period));
        patterns
    })
}

#[derive(Default)]
struct WeaveResult {
    winner: Option<(usize, Solution)>,
    extras: BTreeMap<usize, Vec<(f64, Solution)>>,
}

// Keep all speculative layouts private until the scoped lanes have joined.
// Only a strict, full-target hit can win. Yield per second still needs host trials.
impl WeaveResult {
    fn search(
        inst: &Instance,
        opts: &Options,
        n: usize,
        limit: usize,
        start: Instant,
        end: Instant,
        deadline: Instant,
    ) -> Self {
        let mut result = Self::default();
        let debug = std::env::var_os("HPFN_DEBUG").is_some();
        let threads = opts.threads;
        let secs = (opts.weave_secs * opts.weave_share).min((end - start).as_secs_f64());
        let patterns = weave_patterns(threads, end, |seed| {
            wrap::search_until(inst, 2, secs, seed, true, start, Some(deadline))
        });
        let ok = patterns.len();
        if debug {
            let period = |i| {
                patterns
                    .get(i)
                    .map_or(f64::NAN, |p: &wrap::Outcome| p.jam_period)
            };
            let median = if ok == 0 {
                f64::NAN
            } else {
                period((ok - 1) / 2).midpoint(period(ok / 2))
            };
            eprintln!(
                "hpfn-debug: weave patterns lanes={threads} ok={ok} best={} median={median} secs={:.3}",
                period(0),
                start.elapsed().as_secs_f64()
            );
        }
        let Some(pattern) = patterns.into_iter().next() else {
            return result;
        };
        let period = pattern.jam_period;
        let Some(target) = weave_target(inst.l, period, n, limit, opts.squeeze_max) else {
            if debug {
                eprintln!("hpfn-debug: weave skip reason=pattern-too-long");
            }
            return result;
        };
        let targets = weave_targets(n, target);

        for (attempt, &t) in targets.iter().enumerate() {
            let now = Instant::now();
            let mut left = end.saturating_duration_since(now);
            if left.is_zero() {
                break;
            }
            if attempt + 1 < targets.len() {
                left /= 2;
            }
            let mut fits = false;
            let options = weave::Options {
                period,
                sets: 2,
                target: t as u32,
                secs: left.as_secs_f64(),
                threads,
                start: weave::Start::Pattern,
                cuts: match threads {
                    1 => 0,
                    2..=7 => 1,
                    _ => 2,
                },
                seed: StripJob::default().seed,
                end_mm: 220.,
                squeeze_max: opts.squeeze_max,
                squeeze_secs: 0.,
            };
            let (_, sheets) = weave::sheets_from(
                inst,
                &pattern.solution,
                &options,
                now,
                now + left,
                Some(deadline),
            )
            .unwrap_or_default();
            let [length, left, right] = sheets
                .first()
                .map_or([f64::NAN; 3], |s| [s.length, s.left, s.right]);
            for sheet in sheets {
                if Instant::now() >= deadline {
                    return result;
                }
                if sheet.length <= inst.l {
                    if !fits
                        && let Ok(hit) = checked(inst, sheet.solution)
                        && hit.0 == t
                    {
                        fits = true;
                        result.winner = Some(hit);
                    }
                } else if sheet.length <= inst.l * (1. + opts.squeeze_max) {
                    let extras = result.extras.entry(t).or_default();
                    extras.push((sheet.length, sheet.solution));
                    if extras.len() == 3 {
                        break;
                    }
                }
            }
            if debug {
                let extra = result.extras.get(&t).map_or(0, Vec::len);
                eprintln!(
                    "hpfn-debug: weave sheet target={t} length={length} left={left} right={right} fits={fits} extra={extra} secs={:.3}",
                    now.elapsed().as_secs_f64()
                );
            }
            if !fits {
                break;
            }
        }
        result
    }
}

struct Search<'a> {
    inst: Arc<Instance>,
    opts: &'a Options,
    cells: Arc<Cells>,
    extra_starts: BTreeMap<usize, Vec<(f64, Solution)>>,
    jammed_starts: BTreeSet<(usize, String)>,
    squeeze_job: SqueezeJob,
    engine: Engine,
    live_lanes: LiveLanes,
    cancel: Arc<AtomicBool>,
    attempt: Arc<Mutex<Arc<AtomicBool>>>,
    stop: Instant,
    reach_end: Option<Instant>,
    drain_until: Instant,
}

// Callers drop their sender first. Discard late results until the last lane
// exits, leaving the I/O reserve intact even if a worker ignores cancellation.
fn drain<T>(rx: &mpsc::Receiver<T>, until: Instant) {
    while let Some(wait) = until.checked_duration_since(Instant::now()) {
        if rx.recv_timeout(wait).is_err() {
            break;
        }
    }
}

impl Search<'_> {
    fn stopped(&self) -> bool {
        self.cancel.load(Ordering::Acquire) || Instant::now() >= self.stop
    }

    // Refill a slot only after its engine call exits. Drain a winning race
    // before dispatching another, so even cancelled jobs count against budget.
    fn batch(
        &self,
        count: usize,
        check_region: bool,
        dispatch_cutoff: Option<(Instant, f64)>,
        make: impl Fn(usize) -> StripJob,
        mut receive: impl FnMut(usize, StripResult) -> Result<(), String>,
    ) -> Result<bool, String> {
        let (tx, rx) = mpsc::channel();
        let mut next = 0;
        let mut running = 0;
        let mut rejected = false;
        let error = 'batch: loop {
            while next < count && running < self.opts.lanes() && !self.stopped() {
                let i = next;
                next += 1;
                let mut job = make(i);
                job.range_step_deg = self.opts.range_step_deg;
                if let Err(error) = job.check_sampling(&self.inst) {
                    break 'batch error;
                }
                if let Some((end, round_secs)) = dispatch_cutoff {
                    let left = end.saturating_duration_since(Instant::now()).as_secs_f64();
                    let Some(secs) = reach_job_secs(round_secs, Some(left)) else {
                        next = count;
                        break;
                    };
                    // The two f32 ratios sum to slightly more than one in f64.
                    let explore = f64::from(DEFAULT_EXPLORE_TIME_RATIO);
                    let compress = f64::from(DEFAULT_COMPRESS_TIME_RATIO);
                    job.explore_secs = secs * (explore / (explore + compress));
                    job.compress_secs = secs - job.explore_secs;
                }
                let inst = self.inst.clone();
                let engine = self.engine;
                let sender = tx.clone();
                let lane = self.live_lanes.0.clone();
                thread::spawn(move || {
                    let result = catch_unwind(|| {
                        let strip = engine(&inst, &job)?;
                        if check_region {
                            checked_double(&inst, job.n_sets as usize, strip)
                        } else {
                            Ok(strip)
                        }
                    })
                    .unwrap_or_else(|_| Err("lane panicked".into()));
                    // Receiving the last result must also observe the lane as idle.
                    drop(lane);
                    let _ = sender.send((i, job.symmetric, result));
                });
                running += 1;
            }
            if running == 0 {
                return Ok(rejected);
            }
            let wait = self.drain_until.saturating_duration_since(Instant::now());
            let Ok((i, symmetric, result)) = rx.recv_timeout(wait) else {
                eprintln!("hpfn: {running} lane(s) still draining at I/O cutoff");
                self.cancel.store(true, Ordering::Release);
                return Ok(rejected);
            };
            running -= 1;
            match result {
                Ok(strip) => {
                    if let Err(error) = receive(i, strip) {
                        break 'batch error;
                    }
                }
                Err(e) if symmetric => {
                    if std::env::var_os("HPFN_DEBUG").is_some() {
                        eprintln!("hpfn-debug: cell lane={i} symmetric=true skipped: {e}");
                    }
                }
                Err(e) => {
                    rejected |= e.starts_with("warm start:");
                    eprintln!("hpfn: lane {i}: {e}");
                }
            }
        };
        self.cancel.store(true, Ordering::Release);
        self.attempt.lock().unwrap().store(true, Ordering::Release);
        drop(tx);
        drain(&rx, self.drain_until);
        Err(error)
    }

    // Opt-in experiment pending benchmarks. Keep every improvement for the
    // tilers, but only the latest winner can seed the next level.
    fn double_cells(&self, cells: &mut Cells, levels: usize) -> Result<(), String> {
        self.double_round(cells, 0, levels)
    }

    fn double_round(&self, cells: &mut Cells, round: u64, levels: usize) -> Result<(), String> {
        let original = cells.weights.len();
        let Some(mut src) = double_source(&cells.weights) else {
            return Ok(());
        };
        let secs = self.opts.double_secs;
        for level in 1..=levels {
            let Some(k) = cells.weights[src].1.checked_mul(2) else {
                break;
            };
            if k > self.inst.n_max() || k > u32::MAX as usize || self.stopped() {
                break;
            }
            let warm = tile(&self.inst, &cells.solutions, &[src, src]);
            let (lo, hi) = extent(&self.inst, &warm);
            let width = hi - lo;
            let left = self.stop.saturating_duration_since(Instant::now());
            if width > self.inst.l || !double_has_time(left, secs) {
                break;
            }

            let mut results = Vec::new();
            let dispatched = std::cell::Cell::new(false);
            self.batch(
                self.opts.lanes(),
                true,
                None,
                |lane| {
                    dispatched.set(true);
                    StripJob {
                        n_sets: k as u32,
                        angles: self.opts.cell_angles.clone(),
                        warm_start: Some(warm.placements.clone()),
                        stall_secs: self.opts.stall_secs,
                        explore_secs: secs * f64::from(DEFAULT_EXPLORE_TIME_RATIO),
                        compress_secs: secs * f64::from(DEFAULT_COMPRESS_TIME_RATIO),
                        workers: self.opts.lane_workers,
                        seed: 10_000 * round + lane as u64 + 1 + 100 * level as u64,
                        cancel: self.cancel.clone(),
                        target_length: None,
                        ..Default::default()
                    }
                },
                |lane, strip| {
                    results.push((lane, strip));
                    Ok(())
                },
            )?;
            if self.opts.keep_going && self.stopped() {
                break;
            }
            let winner = double_winner(&self.inst, results);
            let accepted = winner
                .as_ref()
                .is_some_and(|w| double_improves(width, w.width));
            if dispatched.get() && std::env::var_os("HPFN_DEBUG").is_some() {
                let (best, per_set, last_improve, elapsed) = match &winner {
                    Some(w) => (
                        w.width.to_string(),
                        (w.width / k as f64).to_string(),
                        w.last_improve_secs.to_string(),
                        w.elapsed_secs.to_string(),
                    ),
                    None => ("none".into(), "none".into(), "none".into(), "none".into()),
                };
                eprintln!(
                    "hpfn-debug: double level={level} k={k} warm={width} best={best} per_set={per_set} accepted={accepted} last_improve={last_improve} elapsed={elapsed}"
                );
            }
            let Some(winner) = winner.filter(|_| accepted) else {
                break;
            };
            if self.opts.tile_keep > 1 {
                cells.keep(&self.inst, k, winner.region, self.opts.tile_keep);
                src = cells
                    .weights
                    .iter()
                    .position(|&(_, count)| count == k)
                    .unwrap();
                continue;
            }
            src = cells.weights.len();
            cells.add(&self.inst, k, winner.region);
        }
        if self.opts.tile_keep == 1 && self.opts.keep_going && cells.weights.len() > original {
            // Finish the chain with its own winners before resolving duplicate sizes.
            let weights = cells.weights.split_off(original);
            let solutions = cells.solutions.split_off(original);
            for ((_, k), tile) in weights.into_iter().zip(solutions) {
                cells.merge(&self.inst, k, tile);
            }
        }
        Ok(())
    }

    /// With the period stage on, a tile search that ends early leaves the rest of
    /// its own budget to doubling. File 000575 at 0/180 degrees ended after 2 of
    /// 20 s and two levels gave 28 sets instead of 26 (2026-12-25).
    fn double_levels(&self, spent: Duration) -> usize {
        let opts = self.opts;
        match opts.period_cell_budget {
            Some(budget) if opts.period_secs > 0. && opts.double == 0 && opts.double_secs > 0. => {
                (((budget - spent.as_secs_f64()) / opts.double_secs).max(0.) as usize).min(2)
            }
            _ => opts.double,
        }
    }

    fn cells(&mut self) -> Result<Option<(usize, Solution)>, String> {
        let start = Instant::now();
        let mut cells = Cells::default();
        let max_k = self.opts.max_k;
        let n_max = self.inst.n_max();
        let items = self.inst.types().iter().map(|t| t.qty as usize).sum();
        let unit = tile_unit(self.opts.tile_unit, n_max, items, max_k);
        let debug = std::env::var_os("HPFN_DEBUG").is_some();
        if debug {
            eprintln!("hpfn-debug: tile unit={unit} n_max={n_max} items={items}");
        }
        let jobs = self.opts.cell_jobs(&self.inst, unit);
        if debug {
            let symmetric = jobs.iter().filter(|job| job.symmetric).count();
            let waves = jobs.len().div_ceil(self.opts.lanes());
            eprintln!("hpfn-debug: first pass symmetric_cells={symmetric} waves={waves}");
        }
        let secs = self.opts.tile_secs_for(jobs.len());
        self.batch(
            jobs.len(),
            false,
            None,
            |i| StripJob {
                n_sets: jobs[i].k as u32,
                symmetric: jobs[i].symmetric,
                angles: jobs[i].angles.clone(),
                stall_secs: self.opts.stall_secs,
                explore_secs: secs * f64::from(DEFAULT_EXPLORE_TIME_RATIO),
                compress_secs: secs * f64::from(DEFAULT_COMPRESS_TIME_RATIO),
                workers: self.opts.lane_workers,
                seed: jobs[i].seed,
                cancel: self.cancel.clone(),
                ..Default::default()
            },
            |i, strip| {
                if self.opts.keep_going && self.stopped() {
                    return Ok(());
                }
                let CellJob {
                    k,
                    seed,
                    angles,
                    symmetric,
                } = jobs[i];
                let cell = Solution {
                    placements: strip.placements,
                };
                // Replacing in place preserves the first arrival order, including ties.
                let width = debug.then(|| {
                    let (lo, hi) = extent(&self.inst, &cell);
                    hi - lo
                });
                let kept = if self.opts.tile_keep > 1 || jobs.len() > max_k {
                    cells.keep(&self.inst, k, cell, self.opts.tile_keep)
                } else {
                    cells.add(&self.inst, k, cell);
                    true
                };
                if let Some(width) = width {
                    let j = k / unit;
                    let angles = match angles {
                        Angles::Continuous => "continuous".to_owned(),
                        Angles::Discrete(values) => values
                            .iter()
                            .map(f64::to_string)
                            .collect::<Vec<_>>()
                            .join(","),
                    };
                    eprintln!(
                        "hpfn-debug: cell j={j} k={k} seed={seed} angles={angles} width={width} kept={kept} last_improve={} elapsed={} symmetric={symmetric}",
                        strip.last_improve_secs, strip.elapsed_secs
                    );
                }
                Ok(())
            },
        )?;
        let levels = self.double_levels(start.elapsed());
        if levels > 0 {
            self.double_cells(&mut cells, levels)?;
        }
        if self.opts.keep_going {
            return self.evaluate_pool(&cells);
        }
        let winner = cells.best_tiling(
            &self.inst,
            self.opts.pitch,
            self.drain_until,
            &self.live_lanes,
        )?;
        if self.opts.warm == Warm::Tiling
            || self.opts.shrink
            || self.opts.reach_secs > 0.
            || self.opts.squeeze_secs > 0.
        {
            self.cells = Arc::new(cells);
        }
        Ok(winner)
    }

    // Pitch appends rotations and may time out while owning its input. Keep
    // the reusable pool intact and expose only a complete cache to squeeze.
    fn evaluate_pool(&mut self, pool: &Cells) -> Result<Option<(usize, Solution)>, String> {
        let mut copy = pool.boxed_copy();
        let winner = copy.best_tiling(
            &self.inst,
            self.opts.pitch,
            self.drain_until,
            &self.live_lanes,
        )?;
        self.cells = Arc::new(if copy.weights.is_empty() {
            pool.boxed_copy()
        } else {
            copy
        });
        Ok(winner)
    }

    // None means neither range can supply a tile. Some(false) is a valid
    // round that left every incumbent tile unchanged.
    fn round_tiles(&self, pool: &mut Cells, round: u64, left: f64) -> Result<Option<bool>, String> {
        let opts = self.opts;
        let bound = self.inst.n_max();
        let items = self.inst.types().iter().map(|t| t.qty as usize).sum();
        let unit = tile_unit(opts.tile_unit, bound, items, opts.max_k);
        let sizes = round_sizes(round, opts.max_k, unit, bound, items);
        if sizes.is_empty() {
            return Ok(None);
        }
        let count = sizes.len().div_ceil(opts.lanes()) * opts.lanes();
        // tile_secs already divides a configured total by waves, or uses
        // cell_secs per wave. Apply the remaining-time cap on the same basis.
        let secs = opts.tile_secs().min(0.6 * left / opts.waves() as f64);
        let mut changed = false;
        self.batch(
            count,
            false,
            None,
            |i| {
                let (j, k) = sizes[i % sizes.len()];
                let extra = i / sizes.len();
                let angles = if extra == 0 {
                    &opts.cell_angles
                } else {
                    opts.seed_angles.as_ref().unwrap_or(&opts.cell_angles)
                };
                StripJob {
                    n_sets: k as u32,
                    angles: angles.clone(),
                    stall_secs: opts.stall_secs,
                    explore_secs: secs * f64::from(DEFAULT_EXPLORE_TIME_RATIO),
                    compress_secs: secs * f64::from(DEFAULT_COMPRESS_TIME_RATIO),
                    workers: opts.lane_workers,
                    seed: 10_000 * round + 100 * extra as u64 + j as u64,
                    cancel: self.cancel.clone(),
                    ..Default::default()
                }
            },
            |i, strip| {
                if !self.stopped() {
                    let (_, k) = sizes[i % sizes.len()];
                    changed |= pool.keep(
                        &self.inst,
                        k,
                        Solution {
                            placements: strip.placements,
                        },
                        opts.tile_keep,
                    );
                }
                Ok(())
            },
        )?;
        Ok(Some(changed))
    }

    fn rounds(
        &mut self,
        best: &BestStore,
        squeeze_budget: Duration,
        mut failed: Option<usize>,
    ) -> Result<&'static str, String> {
        let first_end = Instant::now();
        let mut pool = self.cells.boxed_copy();
        let mut round = 1;
        loop {
            // before() and squeeze can send just before dropping their lane.
            while self.live_lanes.count() != 0 && !self.stopped() {
                thread::sleep(Duration::from_millis(1));
            }
            let (n, last_gain) = {
                let best = best.0.lock().unwrap();
                (best.n, best.last_gain.max(first_end))
            };
            if n >= self.inst.n_max() {
                return Ok("stop_bound");
            }
            let left = self.stop.saturating_duration_since(Instant::now());
            if self.stopped() || left < Duration::from_secs(ROUND_MIN_SECS) {
                return Ok("stop_time");
            }
            if self
                .opts
                .patience
                .is_some_and(|s| last_gain.elapsed().as_secs_f64() >= s)
            {
                return Ok("stop_patience");
            }
            self.opts.publish("cells", n);
            let Some(changed) = self.round_tiles(&mut pool, round, left.as_secs_f64())? else {
                return Ok("stop_time");
            };
            if changed && !self.stopped() {
                failed = None;
                if self.opts.double > 0 {
                    self.double_round(&mut pool, round, self.opts.double)?;
                }
                if let Some(candidate) = self.evaluate_pool(&pool)? {
                    best.offer("cells", candidate);
                }
            }
            let current = best.0.lock().unwrap().n;
            if !squeeze_budget.is_zero()
                && !self.stopped()
                && current < self.inst.n_max()
                && failed != Some(current + 1)
            {
                failed = self.squeeze(best, squeeze_budget);
            }
            best.mark("round_end");
            round += 1;
        }
    }

    // Opt-in pending benchmark results. Only a checked gain advances the
    // private boxed plan. The race keeps the original tiling and pitch cache.
    fn shrink(&self, cells: &Cells, best: &BestStore) -> Result<(), String> {
        let mut work = cells.boxed_copy();
        let mut round = 0;
        let debug = std::env::var_os("HPFN_DEBUG").is_some();
        let limit = self.inst.n_max().min(PLAN_CAP);
        loop {
            let n = best.0.lock().unwrap().n;
            let target = n + 1;
            let skip = |reason: &str| {
                if debug {
                    eprintln!("hpfn-debug: shrink skip target={target} reason={reason}");
                }
                Ok(())
            };
            if self.stopped() {
                return skip("stopped");
            }
            if n >= limit {
                return skip("at-limit");
            }
            let Some((choice, count)) =
                select_shrink_plan(&work.weights, target, self.inst.l, self.opts.shrink_plan)
            else {
                return skip("no-plan");
            };
            let mut plan = choice.plan;
            let debug_suffix = || match self.opts.shrink_plan {
                ShrinkPlan::Shortest => String::new(),
                ShrinkPlan::MinNeed => {
                    let kind = if choice.alt { "alt" } else { "shortest" };
                    format!(" plan={kind} cands={count}")
                }
            };
            let retile = |cells: &Cells, plan: &[usize]| {
                let inst = self.inst.clone();
                let sol = tile(&inst, &cells.solutions, plan);
                let Some(Ok(candidate)) = before(self.drain_until, &self.live_lanes, move || {
                    checked(&inst, sol)
                }) else {
                    return false;
                };
                candidate.0 == target && !self.stopped() && best.offer("shrink", candidate)
            };
            if choice.total <= self.inst.l {
                let accepted = retile(&work, &plan);
                if debug {
                    eprintln!(
                        "hpfn-debug: shrink direct target={target} accepted={accepted}{}",
                        debug_suffix()
                    );
                }
                if !accepted {
                    return Ok(());
                }
                self.opts.publish("shrink", target);
                continue;
            }

            let (t, m) = (choice.source, choice.repeats);
            let (width, k) = work.weights[t];
            let need = choice.need;
            if need > 0.03 * width {
                return skip("need-too-large");
            }
            let source = &work.solutions[t];
            let (lo, _) = extent(&self.inst, source);
            let left = self.stop.saturating_duration_since(Instant::now());
            let Some(secs) = shrink_time(self.opts, left) else {
                return skip("no-time");
            };
            let cancel = Arc::new(AtomicBool::new(false));
            *self.attempt.lock().unwrap() = cancel.clone();
            let mut winner = None;
            let dispatched = std::cell::Cell::new(false);
            self.batch(
                self.opts.lanes(),
                true,
                None,
                |lane| {
                    dispatched.set(true);
                    StripJob {
                        n_sets: k as u32,
                        warm_start: Some(source.placements.clone()),
                        target_length: Some(lo + width - need),
                        explore_secs: secs,
                        compress_secs: 0.,
                        workers: self.opts.lane_workers,
                        seed: lane as u64 + 1 + 1000 * round,
                        cancel: cancel.clone(),
                        ..Default::default()
                    }
                },
                |_, strip| {
                    if winner.is_none() {
                        let region = Solution {
                            placements: strip.placements,
                        };
                        let (lo, hi) = extent(&self.inst, &region);
                        if hi - lo <= width - need + 1e-9 {
                            winner = Some(region);
                            cancel.store(true, Ordering::Release);
                        }
                    }
                    Ok(())
                },
            )?;
            if !dispatched.get() {
                return skip("stopped");
            }
            round += 1;
            let qualified = winner.is_some();
            let accepted = winner.is_some_and(|region| {
                if self.stopped() {
                    return false;
                }
                let mut next = work.boxed_copy();
                let index = next.weights.len();
                next.add(&self.inst, k, region);
                for i in &mut plan {
                    if *i == t {
                        *i = index;
                    }
                }
                if !retile(&next, &plan) {
                    return false;
                }
                work = next;
                true
            });
            if debug {
                eprintln!(
                    "hpfn-debug: shrink target={target} k={k} m={m} width={width} need={need} qualified={qualified} accepted={accepted}{}",
                    debug_suffix()
                );
            }
            if !accepted {
                return Ok(());
            }
            self.opts.publish("shrink", target);
        }
    }

    // Compress existing tiles only near the next set. Opt-in pending bench v7.
    // Confidence is high in checked retiling. Tune reach_gate from the three-round
    // bench before drawing conclusions about the time spent per extra set.
    fn reach(&self, best: &BestStore) -> Result<(), String> {
        let opts = self.opts;
        let debug = std::env::var_os("HPFN_DEBUG").is_some();
        let mut work = self.cells.boxed_copy();
        let mut round = 0;
        loop {
            round += 1;
            let skip = |reason: &str| {
                if debug {
                    eprintln!("hpfn-debug: reach skip round={round} reason={reason}");
                }
                Ok(())
            };
            if self.stopped() {
                return skip("stopped");
            }
            if work.weights.is_empty() {
                return skip("no-cells");
            }
            let (n, gap) = {
                let b = best.0.lock().unwrap();
                (b.n, reach_shortfall(&self.inst, &b.solution, b.n))
            };
            let Some((short, used)) = gap.filter(|&(short, used)| short <= opts.reach_gate * used)
            else {
                return skip("far");
            };
            let now = Instant::now();
            let left = |end: Instant| end.saturating_duration_since(now).as_secs_f64();
            let Some(secs) =
                reach_round_secs(opts.reach_secs, self.reach_end.map(left), left(self.stop))
            else {
                return skip("no-time");
            };

            opts.publish("reach", n);
            let mut improvements = Vec::new();
            self.batch(
                work.weights.len(),
                true,
                self.reach_end.map(|end| (end, secs)),
                |i| StripJob {
                    n_sets: work.weights[i].1 as u32,
                    angles: opts.cell_angles.clone(),
                    warm_start: Some(work.solutions[i].placements.clone()),
                    stall_secs: opts.stall_secs,
                    explore_secs: secs * f64::from(DEFAULT_EXPLORE_TIME_RATIO),
                    compress_secs: secs * f64::from(DEFAULT_COMPRESS_TIME_RATIO),
                    workers: opts.lane_workers,
                    seed: 5000 + 100 * round + i as u64,
                    cancel: self.cancel.clone(),
                    target_length: None,
                    ..Default::default()
                },
                |i, strip| {
                    let region = Solution {
                        placements: strip.placements,
                    };
                    let (lo, hi) = extent(&self.inst, &region);
                    let width = hi - lo;
                    if double_improves(work.weights[i].0, width) {
                        improvements.push((i, width, region));
                    }
                    Ok(())
                },
            )?;

            let improved = improvements.len();
            for (i, width, region) in improvements {
                work.weights[i].0 = width;
                work.solutions[i] = region;
            }
            let mut n2 = 0;
            let mut accepted = false;
            if improved > 0 {
                // Pitch adds rotations without weight indices. Keep work boxed for the next round.
                let mut eval = work.boxed_copy();
                if let Some(candidate) =
                    eval.best_tiling(&self.inst, opts.pitch, self.drain_until, &self.live_lanes)?
                    && !self.stopped()
                {
                    n2 = candidate.0;
                    accepted = best.offer("reach", candidate);
                }
            }
            if debug {
                eprintln!(
                    "hpfn-debug: reach round={round} n={n} short={short:.1} used={used:.1} secs={secs:.1} improved={improved} offered={n2} accepted={accepted}"
                );
            }
            if improved == 0 {
                return skip("no-gain");
            }
        }
    }

    // Opt-in pending benchmarks. All lanes share one incumbent per round.
    // Only a checked gain cancels siblings and changes the next round's cuts.
    fn tail(&self, best: &BestStore, budget: Duration) -> Result<(), String> {
        let end = Instant::now()
            .checked_add(budget)
            .unwrap_or(self.stop)
            .min(self.stop);
        let limit = self.inst.n_max().min(PLAN_CAP);
        let debug = std::env::var_os("HPFN_DEBUG").is_some();
        let mut round = 0;
        self.opts.publish("tail", best.0.lock().unwrap().n);
        while !self.stopped() && Instant::now() < end {
            let (n, sets) = {
                let incumbent = best.0.lock().unwrap();
                if incumbent.n >= limit || incumbent.n < 2 {
                    break;
                }
                (incumbent.n, tail_sets(&self.inst, &incumbent.solution))
            };
            let cuts: Vec<_> = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
                .into_iter()
                .filter_map(|s| split_tail(&self.inst, &sets, s))
                .take(self.opts.lanes())
                .collect();
            let secs = end.saturating_duration_since(Instant::now()).as_secs_f64();
            if cuts.is_empty() || secs == 0. {
                break;
            }
            let cancel = Arc::new(AtomicBool::new(false));
            *self.attempt.lock().unwrap() = cancel.clone();
            let mut won = false;
            self.batch(
                cuts.len(),
                false,
                None,
                |lane| {
                    let cut = &cuts[lane];
                    if debug {
                        eprintln!("hpfn-debug: tail round={round} s={} target={}", cut.s, cut.target);
                    }
                    StripJob {
                        n_sets: cut.s as u32 + 1,
                        workers: self.opts.lane_workers,
                        seed: 7000 + 1000 * round + lane as u64,
                        explore_secs: secs,
                        compress_secs: 0.,
                        target_length: Some(cut.target),
                        cancel: cancel.clone(),
                        angles: self.opts.cell_angles.clone(),
                        warm_start: None,
                        ..Default::default()
                    }
                },
                |lane, strip| {
                    if won && !debug {
                        return Ok(());
                    }
                    let cut = &cuts[lane];
                    let (width, merged) = cut.merge(&self.inst, strip);
                    let mut accepted = false;
                    let mut count = n;
                    if !won && let Some(sol) = merged {
                        let inst = self.inst.clone();
                        let check = move || checked(&inst, sol);
                        if let Some(candidate) = before(self.drain_until, &self.live_lanes, check) {
                            let candidate = candidate?;
                            count = candidate.0;
                            accepted = best.offer("tail", candidate);
                            if accepted {
                                won = true;
                                cancel.store(true, Ordering::Release);
                                self.opts.publish("tail", count);
                            }
                        }
                    }
                    if debug {
                        eprintln!("hpfn-debug: tail round={round} s={} width={width} accepted={accepted} n={count}", cut.s);
                    }
                    Ok(())
                },
            )?;
            if !won {
                break;
            }
            round += 1;
        }
        best.mark("tail_end");
        Ok(())
    }

    // Rebuild from scratch for each count, advancing only on a checked win.
    fn lattice(&self, best: &BestStore, budget: Duration) -> Result<(), String> {
        let end = Instant::now()
            .checked_add(budget)
            .unwrap_or(self.stop)
            .min(self.stop);
        let limit = self.inst.n_max().min(PLAN_CAP);
        let debug = std::env::var_os("HPFN_DEBUG").is_some();
        let mut round = 0;
        self.opts.publish("lattice", best.0.lock().unwrap().n);
        while !self.stopped() && Instant::now() < end {
            let n = best.0.lock().unwrap().n + 1;
            if n > limit {
                break;
            }
            let cancel = Arc::new(AtomicBool::new(false));
            *self.attempt.lock().unwrap() = cancel.clone();
            let job = StripJob {
                n_sets: n as u32,
                workers: self.opts.threads.saturating_sub(1).max(1),
                seed: 9000 + round,
                range_step_deg: self.opts.range_step_deg,
                cancel,
                angles: self.opts.cell_angles.clone(),
                ..Default::default()
            };
            let inst = self.inst.clone();
            let work = move || -> Result<_, String> {
                let warm = crate::lattice::build(&inst, &job, 14000., end)?;
                let mut solution = warm.solution;
                let mut final_len = warm.length;
                let secs = end.saturating_duration_since(Instant::now()).as_secs_f64();
                if warm.length > inst.l && secs > 0. {
                    let explore_secs = (secs * 0.08).min(4.);
                    let finish = StripJob {
                        warm_start: Some(solution.placements),
                        target_length: Some(inst.l),
                        explore_secs,
                        compress_secs: secs - explore_secs,
                        ..job
                    };
                    let result = solve_strip(&inst, &finish)?;
                    final_len = result.length;
                    solution.placements = result.placements;
                }
                Ok((solution, warm.length, final_len, warm.lattice_secs))
            };
            let Some(result) = before(self.drain_until, &self.live_lanes, work) else {
                break;
            };
            let (solution, warm_len, final_len, lattice_secs) = match result {
                Ok(result) => result,
                Err(err) => {
                    if debug {
                        eprintln!("hpfn-debug: lattice round={round} n={n} error={err}");
                    }
                    break;
                }
            };
            let mut accepted = false;
            if final_len <= self.inst.l {
                let inst = self.inst.clone();
                let check = move || checked(&inst, solution);
                let Some(candidate) = before(self.drain_until, &self.live_lanes, check) else {
                    break;
                };
                accepted = best.offer("lattice", candidate?);
            }
            if debug {
                eprintln!(
                    "hpfn-debug: lattice round={round} n={n} warm_len={warm_len:.3} final_len={final_len:.3} accepted={accepted} lattice_secs={lattice_secs:.3}"
                );
            }
            if !accepted {
                break;
            }
            self.opts.publish("lattice", n);
            round += 1;
        }
        best.mark("lattice_end");
        Ok(())
    }

    // Opt-in until host measurements establish the yield. Only complete
    // checked strips can win, and near misses stay private until certification.
    fn period_budget(
        &self,
        n: usize,
        limit: usize,
        start: Instant,
    ) -> Result<period::PeriodOptions, &'static str> {
        let opts = self.opts;
        if opts.period_secs == 0. {
            return Err("disabled");
        }
        if opts.strategy == Strategy::A {
            return Err("strategy-a");
        }
        if self.stopped() {
            return Err("stopped");
        }
        if n >= limit {
            return Err("limit");
        }
        let left = self.stop.saturating_duration_since(start).as_secs_f64();
        let usable = (left - opts.squeeze_secs - PERIOD_CERT.as_secs_f64()).max(0.);
        let (cell, ends) = (opts.period_secs, opts.period_ends_secs);
        // Normalize first so even two finite budgets whose sum overflows scale together.
        let (cell_s, cap_s) = if cell + ends > usable {
            let max = cell.max(ends);
            let unit = usable / (cell / max + ends / max);
            (unit * (cell / max), unit * (ends / max))
        } else {
            (cell, ends)
        };
        if cell_s < cell.min(3.) {
            return Err("no-time");
        }
        Ok(period::PeriodOptions::new(opts.threads, cell_s, cap_s))
    }

    fn period(&mut self, best: &BestStore) {
        let start = Instant::now();
        let n = best.0.lock().unwrap().n;
        let limit = self.inst.n_max().min(PLAN_CAP);
        let debug = std::env::var_os("HPFN_DEBUG").is_some();
        let budget = match self.period_budget(n, limit, start) {
            Ok(budget) => budget,
            Err(reason) => {
                if debug {
                    eprintln!("hpfn-debug: period skip reason={reason}");
                }
                return;
            }
        };
        self.opts.publish("period", n);
        let end = start + Duration::from_secs_f64(budget.cell_s + budget.cap_s);
        let deadline = (end + PERIOD_CERT).min(self.stop);
        let inst = self.inst.clone();
        let cancel = self.cancel.clone();
        let max_length = inst.l * (1. + self.opts.squeeze_max);
        // The worker has no store reference. Late certification cannot replace
        // the incumbent or leave partial starts for squeeze.
        let result = before(deadline, &self.live_lanes, move || {
            let clock = period::Clock {
                end,
                cancel: &cancel,
            };
            let repeat = period::find(&inst, &budget, StripJob::default().seed, clock)?;
            let expired = || cancel.load(Ordering::Acquire) || Instant::now() >= deadline;
            let fit = repeat.count(inst.l, limit);
            let mut winner = None;
            for m in (n + 1..=fit).rev() {
                if expired() {
                    return None;
                }
                if repeat.length(m) <= inst.l
                    && let Some((_, sol)) = repeat.solution(&inst, m)
                    && let Some(hit) = period_winner(&inst, sol, m)
                {
                    winner = Some(hit);
                    break;
                }
            }
            let after = winner.as_ref().map_or(n, |w| w.0);
            let mut extras = Vec::new();
            for m in fit + 1..=(fit + 2).min(limit) {
                if expired() {
                    return None;
                }
                let length = repeat.length(m);
                if m > after
                    && length > inst.l
                    && length <= max_length
                    && let Some(strip) = repeat.solution(&inst, m)
                {
                    extras.push((m, strip));
                }
            }
            Some((repeat.period(), repeat.extra(), fit, winner, extras))
        });
        let mut stats = None;
        match result {
            None => self.cancel.store(true, Ordering::Release),
            Some(Some((period, ends, fit, winner, extras))) if !self.stopped() => {
                stats = Some((period, ends, fit, extras.len()));
                if let Some(hit) = winner {
                    best.offer("period", hit);
                }
                for (target, strip) in extras {
                    self.extra_starts.entry(target).or_default().push(strip);
                }
            }
            _ => {}
        }
        best.mark("period_end");
        if debug {
            let (period, [left, right], fit, extra) =
                stats.unwrap_or((f64::NAN, [f64::NAN; 2], 0, 0));
            let after = best.0.lock().unwrap().n;
            eprintln!(
                "hpfn-debug: period period_mm={period:.3} ends=[{left:.3},{right:.3}] fit={fit} n_before={n} n_after={after} extra={extra} secs={:.3}",
                start.elapsed().as_secs_f64()
            );
        }
    }

    fn weave_skip(&self, n: usize, limit: usize) -> Option<&'static str> {
        if self.opts.weave_secs == 0. {
            Some("disabled")
        } else if self.opts.strategy == Strategy::A {
            Some("strategy-a")
        } else if self.stopped() {
            Some("stopped")
        } else if n >= limit {
            Some("limit")
        } else if self.inst.has_limits() {
            Some("rotation-limits")
        } else if self.opts.cell_angles != Angles::Continuous {
            Some("cell-angles")
        } else {
            None
        }
    }

    fn weave(&mut self, best: &BestStore) {
        let start = Instant::now();
        let n = best.0.lock().unwrap().n;
        let limit = self.inst.n_max().min(PLAN_CAP);
        if let Some(reason) = self.weave_skip(n, limit) {
            if self.opts.weave_secs > 0. && std::env::var_os("HPFN_DEBUG").is_some() {
                eprintln!("hpfn-debug: weave skip reason={reason}");
            }
            return;
        }
        self.opts.publish("weave", n);
        let inst = self.inst.clone();
        let opts = self.opts.clone();
        let end = Duration::try_from_secs_f64(opts.weave_secs)
            .ok()
            .and_then(|budget| start.checked_add(budget))
            .unwrap_or(self.stop)
            .min(self.stop);
        let deadline = end
            .checked_add(Duration::from_secs(3))
            .unwrap_or(self.stop)
            .min(self.stop);
        // Bound even non-cancellable certification. A late worker owns no store
        // reference and cannot publish after the cutoff or overlap a new race.
        let Some(result) = before(deadline, &self.live_lanes, move || {
            WeaveResult::search(&inst, &opts, n, limit, start, end, deadline)
        }) else {
            self.cancel.store(true, Ordering::Release);
            return;
        };
        for (target, starts) in result.extras {
            self.extra_starts.entry(target).or_default().extend(starts);
        }
        if let Some(hit) = result.winner {
            best.offer("weave", hit);
        }
    }

    fn offer_squeeze(
        &self,
        best: &BestStore,
        cancel: &AtomicBool,
        cutoff: Instant,
        solution: Solution,
    ) -> bool {
        let inst = self.inst.clone();
        let check = move || checked(&inst, solution);
        let Some(Ok(candidate)) = before(cutoff, &self.live_lanes, check) else {
            return false;
        };
        let count = candidate.0;
        if !best.offer("squeeze", candidate) {
            return false;
        }
        cancel.store(true, Ordering::Release);
        self.opts.publish("squeeze", count);
        true
    }

    fn squeeze_target(
        &mut self,
        best: &BestStore,
        target: usize,
        end: Instant,
        cancel: Arc<AtomicBool>,
        debug: bool,
    ) -> SqueezeTarget {
        let inst = self.inst.clone();
        let cells = self.cells.clone();
        let limit = self.opts.squeeze_starts;
        let max = self.opts.squeeze_max;
        let extras = self.extra_starts.get(&target).cloned().unwrap_or_default();
        // A single pitch DP or layout emission can outlast the budget.
        let Some(starts) = before(end, &self.live_lanes, move || {
            let mut starts = Vec::new();
            for plan in cells.squeeze_plans(target, 4 * limit, end) {
                if Instant::now() >= end {
                    break;
                }
                let sol = cells.materialize(&inst, &plan);
                let len = extent(&inst, &sol).1;
                if extras.is_empty() && starts.len() == limit {
                    break;
                }
                if starts
                    .iter()
                    .any(|s: &(f64, Solution, _, bool)| (s.0 - len).abs() < SAME_START_MM)
                {
                    continue;
                }
                if (starts.is_empty() && extras.is_empty())
                    || len <= inst.l
                    || (len - inst.l) / len <= max
                {
                    let key = (target, emit(&inst, &sol));
                    starts.push((len, sol, key, false));
                }
            }
            if !extras.is_empty() {
                for (len, sol) in extras {
                    if (len - inst.l) / len <= max {
                        let key = (target, emit(&inst, &sol));
                        starts.push((len, sol, key, true));
                    }
                }
                // Stable sort leaves tilings first on ties. Do not collapse a
                // different sheet just because its length matches a tiling.
                starts.sort_by(|a, b| a.0.total_cmp(&b.0));
                starts.truncate(limit);
            } else if starts.len() > 1 {
                starts[1..].sort_by(|a, b| a.0.total_cmp(&b.0));
            }
            starts
        }) else {
            return SqueezeTarget::Stopped;
        };
        if debug {
            let lengths: Vec<_> = starts.iter().map(|s| s.0).collect();
            let suffix = self.squeeze_debug_extra(starts.iter().filter(|s| s.3).count());
            eprintln!(
                "hpfn-debug: squeeze target={target} starts={} lengths={lengths:?}{suffix}",
                starts.len()
            );
        }
        let Some((len, warm, _, _)) = starts.first() else {
            return SqueezeTarget::Stopped;
        };
        if *len <= self.inst.l {
            return if self.offer_squeeze(best, &cancel, end, warm.clone()) {
                SqueezeTarget::Won
            } else {
                SqueezeTarget::Stopped
            };
        }
        if (len - self.inst.l) / len > max {
            return SqueezeTarget::Stopped;
        }

        let fresh: Vec<_> = (0..starts.len())
            .filter(|&s| !self.jammed_starts.contains(&starts[s].2))
            .collect();
        let jobs = squeeze_jobs(&fresh);
        let lanes = self.opts.threads.saturating_sub(1).max(1).min(jobs.len());
        let queue = Arc::new(Mutex::new(jobs.into_iter()));
        let starts = Arc::new(starts);
        let (tx, rx) = mpsc::channel();
        for _ in 0..lanes {
            if self.stopped() || Instant::now() >= end {
                break;
            }
            let queue = queue.clone();
            let starts = starts.clone();
            let inst = self.inst.clone();
            let job = self.squeeze_job;
            let cancel = cancel.clone();
            let global = self.cancel.clone();
            let lane = self.live_lanes.0.clone();
            let sender = tx.clone();
            thread::spawn(move || {
                let stop = || {
                    cancel.load(Ordering::Acquire)
                        || global.load(Ordering::Acquire)
                        || Instant::now() >= end
                };
                while !stop() {
                    let Some((s, v)) = queue.lock().unwrap().next() else {
                        break;
                    };
                    let result = catch_unwind(|| {
                        job(&inst, &starts[s].1, inst.l, &VARIANTS[v].options(), &stop)
                    });
                    let Ok(result) = result else {
                        eprintln!("hpfn: squeeze target={target} start={s} variant={v} panicked");
                        continue;
                    };
                    let finished = !stop();
                    if debug {
                        eprintln!(
                            "hpfn-debug: squeeze target={target} start={s} variant={v} len={} reached={}",
                            result.len, result.reached
                        );
                    }
                    if !finished
                        || sender
                            .send((s, result.reached.then_some(result.solution)))
                            .is_err()
                    {
                        break;
                    }
                }
                drop(lane);
                drop(sender);
            });
        }
        drop(tx);
        // Only this receiver can offer. Drain even after a win, and give
        // every target a private channel so a late sender cannot cross rounds.
        let mut won = false;
        let mut jams = vec![0; starts.len()];
        loop {
            let wait = end.saturating_duration_since(Instant::now());
            let (s, solution) = match rx.recv_timeout(wait) {
                Ok(message) if Instant::now() < end => message,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
                Ok(_) | Err(mpsc::RecvTimeoutError::Timeout) => {
                    cancel.store(true, Ordering::Release);
                    drain(&rx, self.drain_until);
                    break;
                }
            };
            if let Some(solution) = solution {
                if !won && !self.stopped() {
                    won = self.offer_squeeze(best, &cancel, end, solution);
                }
            } else {
                jams[s] += 1;
            }
        }
        if won {
            return SqueezeTarget::Won;
        }
        let mut all_jammed = true;
        for s in fresh {
            if jams[s] == VARIANTS.len() {
                if limit > 1 {
                    self.jammed_starts.insert(starts[s].2.clone());
                }
            } else {
                all_jammed = false;
            }
        }
        if all_jammed {
            SqueezeTarget::Jammed
        } else {
            SqueezeTarget::Stopped
        }
    }

    fn squeeze_debug_extra(&self, count: usize) -> String {
        if self.opts.weave_secs > 0. || self.opts.period_secs > 0. {
            format!(" extra={count}")
        } else {
            String::new()
        }
    }

    // On in the contest preset since 2026-12-18. Share the cached plan across lanes,
    // but drain every sibling before building a plan for the next count.
    fn squeeze(&mut self, best: &BestStore, budget: Duration) -> Option<usize> {
        let mut failed = None;
        let end = Instant::now()
            .checked_add(budget)
            .unwrap_or(self.stop)
            .min(self.stop);
        let limit = self.inst.n_max().min(PLAN_CAP);
        let lanes = self.opts.threads.saturating_sub(1).clamp(1, VARIANTS.len());
        let debug = std::env::var_os("HPFN_DEBUG").is_some();
        self.opts.publish("squeeze", best.0.lock().unwrap().n);
        for round in 0.. {
            let n = best.0.lock().unwrap().n;
            if n >= limit || self.stopped() || Instant::now() >= end {
                break;
            }
            let cancel = Arc::new(AtomicBool::new(false));
            *self.attempt.lock().unwrap() = cancel.clone();
            let target = n + 1;
            if self.opts.squeeze_starts > 1
                || self.opts.tile_keep > 1
                || self
                    .extra_starts
                    .get(&target)
                    .is_some_and(|v| !v.is_empty())
            {
                match self.squeeze_target(best, target, end, cancel, debug) {
                    SqueezeTarget::Won => continue,
                    SqueezeTarget::Jammed => failed = Some(target),
                    SqueezeTarget::Stopped => {}
                }
                break;
            }
            let Some(warm) = self.cells.warm_tiling(&self.inst, target) else {
                if debug {
                    eprintln!(
                        "hpfn-debug: squeeze skip target={target} reason=no-plan ratio=NaN starts=0 lengths=[]{}",
                        self.squeeze_debug_extra(0)
                    );
                }
                break;
            };
            let len = extent(&self.inst, &warm).1;
            let need = len - self.inst.l;
            let ratio = need / len;
            if need > 0. && ratio > self.opts.squeeze_max {
                if debug {
                    eprintln!(
                        "hpfn-debug: squeeze skip target={target} reason=too-long ratio={ratio} starts=1 lengths=[{len}]{}",
                        self.squeeze_debug_extra(0)
                    );
                }
                break;
            }
            if self.stopped() || Instant::now() >= end {
                break;
            }
            let offer = |solution| self.offer_squeeze(best, &cancel, self.drain_until, solution);
            let lanes = if need > 0. { lanes } else { 0 };
            if debug {
                eprintln!(
                    "hpfn-debug: squeeze round={round} target={target} len={len} need={need} ratio={ratio} lanes={lanes} starts=1 lengths=[{len}]{}",
                    self.squeeze_debug_extra(0)
                );
            }
            if need <= 0. {
                if offer(warm) {
                    continue;
                }
                break;
            }

            let warm = Arc::new(warm);
            let (tx, rx) = mpsc::channel();
            for (i, variant) in VARIANTS.iter().take(lanes).enumerate() {
                let job = self.squeeze_job;
                let inst = self.inst.clone();
                let warm = warm.clone();
                let cancel = cancel.clone();
                let global = self.cancel.clone();
                let lane = self.live_lanes.0.clone();
                let sender = tx.clone();
                thread::spawn(move || {
                    let start = Instant::now();
                    let stop = || {
                        cancel.load(Ordering::Acquire)
                            || global.load(Ordering::Acquire)
                            || Instant::now() >= end
                    };
                    let result =
                        catch_unwind(|| job(&inst, &warm, inst.l, &variant.options(), &stop));
                    let _ = sender.send((i, result, start.elapsed().as_secs_f64()));
                    drop(lane);
                });
            }
            drop(tx);
            let mut won = false;
            let mut jammed = 0;
            for remaining in (1..=lanes).rev() {
                let wait = self.drain_until.saturating_duration_since(Instant::now());
                let Ok((i, result, secs)) = rx.recv_timeout(wait) else {
                    eprintln!("hpfn: {remaining} squeeze lane(s) still draining at I/O cutoff");
                    self.cancel.store(true, Ordering::Release);
                    break;
                };
                let Ok(result) = result else {
                    eprintln!("hpfn: squeeze lane {i} panicked");
                    continue;
                };
                // A reached layout that fails the strict check must not block a sibling's.
                jammed += usize::from(!result.reached);
                let accepted = result.reached && !won && offer(result.solution);
                won |= accepted;
                if debug {
                    eprintln!(
                        "hpfn-debug: squeeze round={round} lane={i} start=0 variant={i} len={} reached={} steps_ok={} steps_failed={} sweeps={} secs={secs} accepted={accepted} n={}",
                        result.len,
                        result.reached,
                        result.steps_ok,
                        result.steps_failed,
                        result.sweeps,
                        best.0.lock().unwrap().n
                    );
                }
            }
            if !won {
                if jammed == lanes || Instant::now() >= end {
                    failed = Some(target);
                }
                break;
            }
        }
        best.mark("squeeze_end");
        failed
    }

    fn race(&self, best: &BestStore, shelf: Solution) -> Result<u64, String> {
        let limit = self.inst.n_max().min(PLAN_CAP);
        let shelf = Arc::new(shelf);
        let mut attempts = 0;
        let mut jump = 0;
        let mut retry_cold = false;
        while !self.stopped() {
            let (n, incumbent) = {
                let best = best.0.lock().unwrap();
                (best.n, best.solution.clone())
            };
            if n >= limit {
                break;
            }
            let target = jump.max(n + 1);
            jump = 0;
            let warm = if retry_cold {
                retry_cold = false;
                None
            } else {
                let inst = self.inst.clone();
                let cells = self.cells.clone();
                let mode = self.opts.warm;
                let shelf = shelf.clone();
                let Some(warm) = before(self.stop, &self.live_lanes, move || {
                    let stack = || warm_start(&inst, &incumbent, &shelf, n, target);
                    let squeezed = || {
                        let placements = stack()?;
                        squeeze(&inst, Solution { placements })
                    };
                    match mode {
                        Warm::Stack => stack(),
                        Warm::Squeeze => squeezed(),
                        Warm::Tiling => cells
                            .warm_tiling(&inst, target)
                            .and_then(|sol| squeeze(&inst, sol))
                            .or_else(squeezed),
                    }
                }) else {
                    break;
                };
                warm
            };
            let cancel = Arc::new(AtomicBool::new(false));
            *self.attempt.lock().unwrap() = cancel.clone();
            if self.stopped() {
                break;
            }
            let mut secs = self
                .stop
                .saturating_duration_since(Instant::now())
                .as_secs_f64();
            if let Some(cap) = self.opts.race_secs {
                secs = secs.min(cap);
            }
            if target > n + 1 {
                secs = secs.min(self.opts.jump_secs);
            }
            let mut returned = false;
            let mut won = false;
            let rejected = self.batch(
                self.opts.lanes(),
                false,
                None,
                |lane| StripJob {
                    n_sets: target as u32,
                    workers: self.opts.lane_workers,
                    seed: lane as u64 + 1000 * attempts,
                    explore_secs: secs,
                    compress_secs: 0.,
                    cancel: cancel.clone(),
                    target_length: Some(self.inst.l),
                    warm_start: warm.clone(),
                    ..Default::default()
                },
                |_, strip| {
                    returned = true;
                    if !won && strip.length <= self.inst.l {
                        let inst = self.inst.clone();
                        let check = move || {
                            checked(
                                &inst,
                                Solution {
                                    placements: strip.placements,
                                },
                            )
                        };
                        let Some(candidate) = before(self.drain_until, &self.live_lanes, check)
                        else {
                            return Ok(());
                        };
                        let candidate = candidate?;
                        let count = candidate.0;
                        if best.offer("race", candidate) {
                            self.opts.publish("race", count);
                            won = true;
                            cancel.store(true, Ordering::Release);
                            let predicted =
                                (count as f64 * self.inst.l / strip.length).floor() as usize;
                            if predicted > count + 1 && self.opts.jump_secs > 0. {
                                jump = predicted.min(limit);
                            }
                        }
                    }
                    Ok(())
                },
            )?;
            attempts += 1;
            // Drain all siblings first. A winner supersedes any rejection.
            if rejected && warm.is_some() && !won {
                jump = target;
                retry_cold = true;
                continue;
            }
            if target == n + 1 && (!returned || (self.opts.race_secs.is_some() && !won)) {
                break;
            }
        }
        Ok(attempts)
    }
}

pub fn solve(inst: &Instance, opts: &Options) -> Result<Outcome, String> {
    solve_from(inst, opts, Instant::now())
}

/// Include CLI parsing and input I/O in the deadline when given process start.
pub fn solve_from(inst: &Instance, opts: &Options, start: Instant) -> Result<Outcome, String> {
    run(inst, opts, start, solve_strip)
}

fn cutoffs(start: Instant, budget: Duration) -> Result<(Instant, Instant), String> {
    let until = |offset| start.checked_add(offset).ok_or("deadline out of range");
    if budget.is_zero() {
        // Legacy shelf-only mode stops search immediately.
        return Ok((start, until(Duration::from_millis(100))?));
    }
    // Keep the full reserves on long runs without starving short ones.
    let stop = until(budget - Duration::from_millis(1500).min(budget / 2))?;
    let drain_until = until(budget - Duration::from_millis(300).min(budget / 4))?;
    Ok((stop, drain_until))
}

fn run(inst: &Instance, opts: &Options, start: Instant, engine: Engine) -> Result<Outcome, String> {
    run_tracked(inst, opts, start, engine, LiveLanes::default())
}

pub(crate) fn run_tracked(
    inst: &Instance,
    opts: &Options,
    start: Instant,
    engine: Engine,
    live_lanes: LiveLanes,
) -> Result<Outcome, String> {
    crate::engine::check_range_step(opts.range_step_deg)?;
    if let SymmetricCells::Fixed(n) = opts.symmetric_cells
        && n > MAX_SYMMETRIC_CELLS
    {
        return Err(format!(
            "--symmetric-cells must be in 0..={MAX_SYMMETRIC_CELLS}"
        ));
    }
    if !(1..=8).contains(&opts.max_k) {
        return Err("max-k must be in 1..=8".into());
    }
    for (name, levels) in [
        ("double", opts.double),
        ("period-double", opts.period_double),
    ] {
        if levels > 4 {
            return Err(format!("{name} must be in 0..=4"));
        }
    }
    if opts.threads == 0 || opts.lane_workers == 0 {
        return Err("threads and lane workers must be positive".into());
    }
    if opts.cell_seeds == 0 {
        return Err("cell seeds must be positive".into());
    }
    if !(1..=4).contains(&opts.tile_keep) {
        return Err("tile-keep must be in 1..=4".into());
    }
    if !(1..=8).contains(&opts.squeeze_starts) {
        return Err("squeeze-starts must be in 1..=8".into());
    }
    if opts.tile_keep > 1 && opts.shrink {
        return Err("--tile-keep above 1 is incompatible with --shrink true".into());
    }
    if opts.tile_keep > 1 && opts.reach_secs > 0. {
        return Err("--tile-keep above 1 is incompatible with positive --reach-secs".into());
    }
    if let TileUnit::Fixed(n) = opts.tile_unit {
        if n == 0 {
            return Err("tile unit must be positive".into());
        }
        if n > u32::MAX as usize / opts.max_k {
            return Err("tile set count exceeds u32".into());
        }
    }
    for angles in std::iter::once(&opts.cell_angles).chain(&opts.seed_angles) {
        if matches!(angles, Angles::Discrete(values) if values.is_empty()) {
            return Err("angles must not be empty".into());
        }
    }
    let duration = |s| Duration::try_from_secs_f64(s).map_err(|e| format!("invalid time: {e}"));
    let budget = duration(opts.deadline)?;
    if opts.patience.is_some_and(|s| !s.is_finite() || s <= 0.) {
        return Err("patience must be finite and positive".into());
    }
    if !opts.stall_secs.is_finite() || opts.stall_secs < 0. {
        return Err("stall-secs must be finite and nonnegative".into());
    }
    if !opts.period_secs.is_finite() || opts.period_secs < 0. {
        return Err("period-secs must be finite and nonnegative".into());
    }
    if !opts.period_ends_secs.is_finite() || opts.period_ends_secs <= 0. {
        return Err("period-ends-secs must be finite and positive".into());
    }
    if opts
        .period_cell_budget
        .is_some_and(|secs| !secs.is_finite() || secs <= 0.)
    {
        return Err("period-cell-budget must be finite and positive".into());
    }
    if !opts.weave_secs.is_finite() || opts.weave_secs < 0. {
        return Err("weave-secs must be finite and nonnegative".into());
    }
    if !(opts.weave_share > 0. && opts.weave_share < 1.) {
        return Err("weave-share must be in (0, 1)".into());
    }
    if let Some(secs) = opts.cell_budget {
        if secs <= 0. {
            return Err("invalid time: cell-budget must be positive".into());
        }
        duration(secs)?;
    } else {
        duration(opts.cell_secs)?;
    }
    duration(opts.double_secs)?;
    duration(opts.shrink_secs)?;
    duration(opts.reach_secs)?;
    let reach_end = if let Some(secs) = opts.reach_until {
        if !secs.is_finite() || secs <= 0. || secs > opts.deadline {
            return Err("reach-until must be in (0, deadline]".into());
        }
        Some(
            start
                .checked_add(duration(secs)?)
                .ok_or("reach-until out of range")?,
        )
    } else {
        None
    };
    if !opts.reach_gate.is_finite() || opts.reach_gate <= 0. || opts.reach_gate > 1. {
        return Err("reach-gate must be in (0, 1]".into());
    }
    let tail_budget = duration(opts.tail_secs)?;
    let lattice_budget = duration(opts.lattice_secs)?;
    duration(opts.squeeze_secs)?;
    if let Some(split) = opts.free_split {
        for secs in [split.cells, split.cell, split.ends] {
            if duration(secs)?.is_zero() {
                return Err(
                    "invalid time: free split tiles, cell and ends must be positive".into(),
                );
            }
        }
        duration(split.squeeze)?;
    }
    if !opts.squeeze_max.is_finite() || opts.squeeze_max <= 0. || opts.squeeze_max > 1. {
        return Err("squeeze-max must be in (0, 1]".into());
    }
    duration(opts.jump_secs)?;
    if let Some(secs) = opts.race_secs {
        duration(secs)?;
    }
    sparrow_overrides()?;
    if inst.sheet().is_some() {
        return crate::outline::solve(inst, opts, start, budget, live_lanes);
    }
    let (stop, drain_until) = cutoffs(start, budget)?;
    let schedule = opts.period_schedule(inst);
    let cannot_serve = opts.period_secs > 0. && schedule.period_secs == 0.;
    let opts = &*schedule;
    let squeeze_budget = duration(opts.squeeze_secs)?;
    let cancel = Arc::new(AtomicBool::new(false));
    let attempt = Arc::new(Mutex::new(cancel.clone()));
    let mut search = Search {
        inst: Arc::new(inst.clone()),
        opts,
        cells: Arc::new(Cells::default()),
        extra_starts: BTreeMap::new(),
        jammed_starts: BTreeSet::new(),
        squeeze_job: crate::squeeze::squeeze,
        engine,
        live_lanes,
        stop,
        reach_end,
        cancel: cancel.clone(),
        attempt: attempt.clone(),
        drain_until,
    };
    let (done, wait) = mpsc::channel::<()>();
    let watchdog = thread::spawn(move || {
        let _ = wait.recv_timeout(stop.saturating_duration_since(Instant::now()));
        cancel.store(true, Ordering::Release);
        attempt.lock().unwrap().store(true, Ordering::Release);
    });

    opts.publish("shelf", 0);
    let shelf_inst = search.inst.clone();
    let (shelf_n, shelf) = before(drain_until, &search.live_lanes, move || {
        let sol = shelf::solve_until(&shelf_inst, Some(drain_until));
        (Instant::now() < drain_until).then(|| checked(&shelf_inst, sol))
    })
    .flatten()
    .unwrap_or_else(|| checked(inst, Solution::default()))?;
    let best = BestStore::new(start, shelf_n, shelf.clone());
    let mut b_n = 0;
    if opts.strategy != Strategy::A && !search.stopped() {
        opts.publish("cells", shelf_n);
        if let Some(b) = search.cells()? {
            b_n = b.0;
            best.offer("cells", b);
        }
        best.mark("cells_end");
    }
    if cannot_serve {
        if std::env::var_os("HPFN_DEBUG").is_some() {
            eprintln!("hpfn-debug: period skip reason=cannot-serve");
        }
    } else if opts.period_secs > 0. || std::env::var_os("HPFN_DEBUG").is_some() {
        search.period(&best);
    }
    if opts.weave_secs > 0. {
        search.weave(&best);
    }
    if opts.shrink && opts.strategy != Strategy::A {
        search.shrink(&search.cells, &best)?;
        best.mark("shrink_end");
    }
    if opts.reach_secs > 0. && opts.strategy != Strategy::A && !search.stopped() {
        search.reach(&best)?;
        best.mark("reach_end");
    }
    if opts.tail_secs > 0. && opts.strategy != Strategy::A && !search.stopped() {
        search.tail(&best, tail_budget)?;
    }
    if opts.lattice_secs > 0.
        && opts.strategy != Strategy::A
        && !search.stopped()
        && !inst.has_limits()
    {
        search.lattice(&best, lattice_budget)?;
    }
    let mut failed = None;
    if opts.squeeze_secs > 0. && opts.strategy != Strategy::A && !search.stopped() {
        failed = search.squeeze(&best, squeeze_budget);
    }
    let stop_reason = if opts.keep_going && opts.strategy != Strategy::A && !search.stopped() {
        Some(search.rounds(&best, squeeze_budget, failed)?)
    } else {
        None
    };
    let attempts = if opts.strategy != Strategy::B
        && opts.race_secs != Some(0.)
        && stop_reason != Some("stop_patience")
    {
        #[cfg(test)]
        if opts.strategy == Strategy::Ab
            && (opts.double > 0 || opts.weave_secs > 0. || opts.period_secs > 0.)
            && !search.stopped()
        {
            // `before()` workers are counted too and may still be exiting after
            // sending their result; engine lanes would stay alive for seconds.
            let waited = Instant::now();
            while search.live_lanes.count() > 0 && waited.elapsed() < Duration::from_millis(200) {
                thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(search.live_lanes.count(), 0, "cell lane alive before race");
        }
        let current = best.0.lock().unwrap().n;
        opts.publish("race", current);
        let attempts = search.race(&best, shelf)?;
        best.mark("race_end");
        attempts
    } else {
        0
    };
    if opts.keep_going {
        let bound = best.0.lock().unwrap().n >= inst.n_max();
        best.mark(if bound {
            "stop_bound"
        } else {
            stop_reason.unwrap_or("stop_time")
        });
    }
    drop(done);
    watchdog.join().map_err(|_| "watchdog panicked")?;
    let Best {
        n: final_n,
        solution,
        trace,
        ..
    } = best.0.into_inner().unwrap();
    // Counts only increase, so the first match always precedes any end marker.
    let best_ms = trace.iter().find(|event| event.n == final_n).unwrap().ms;
    opts.publish("validate", final_n);
    Ok(Outcome {
        solution,
        shelf_n,
        b_n,
        final_n,
        attempts,
        best_ms,
        trace,
        live_lanes: search.live_lanes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::{parse_instance, read_instance};
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn timed_presets_and_interpolation() {
        let contest = Options::contest();
        assert!(!contest.keep_going && !Options::default().keep_going);
        assert_eq!(contest.patience, None);
        for (secs, budget, levels, double, sq, max_k, repeat) in [
            (10., 3.3333333333, 1, 1.1111111111, 1.7777777778, 2, false),
            (22.5, 7.5, 1, 2.5, 4., 2, false),
            (45., 15., 1, 5., 8., 2, false),
            (77.5, 50.5, 1, 5., 9., 2, false),
            (78., 51.0461538462, 2, 5., 9.0153846154, 2, false),
            (110., 86., 2, 5., 10., 2, false),
            (125., 97.7272727273, 2, 5., 11.3636363636, 2, true),
            (220., 150., 2, 5., 40., 4, true),
            (290., 220., 2, 5., 40., 4, true),
            (300., 230., 2, 5., 40., 4, true),
        ] {
            let o = Options::timed(secs).unwrap();
            assert_eq!(o.symmetric_cells, SymmetricCells::Auto);
            assert_eq!(o.max_k, max_k);
            assert_eq!((o.deadline, o.double, o.keep_going), (secs, levels, repeat));
            assert!((o.cell_budget.unwrap() - budget).abs() < 1e-9);
            assert!((o.double_secs - double).abs() < 1e-9);
            assert!((o.squeeze_secs - sq).abs() < 1e-9);
            assert_eq!(o.race_secs, Some(0.));
            let pool = if secs >= 220. { (3, 4) } else { (1, 1) };
            assert_eq!((o.tile_keep, o.squeeze_starts), pool);
        }
        assert_eq!(
            format!("{:?}", Options::timed(110.).unwrap()),
            format!("{contest:?}")
        );
        for secs in [9.9, 300.1, f64::NAN, f64::INFINITY] {
            assert!(Options::timed(secs).is_err(), "{secs}");
        }
        for secs in [0., f64::NAN, -1., f64::INFINITY] {
            let opts = Options {
                patience: Some(secs),
                ..Default::default()
            };
            assert!(
                solve(&rectangles(), &opts)
                    .unwrap_err()
                    .contains("patience")
            );
        }
    }

    #[test]
    fn contest_options_override_only_the_bench_settings() {
        let contest = Options::contest();
        let defaults = Options::default();

        assert_eq!(contest.deadline, 110.0);
        assert_eq!(contest.double, 2);
        assert_eq!(contest.race_secs, Some(0.0));
        assert_eq!(contest.cell_budget, Some(86.));

        assert_eq!(contest.progress.is_some(), defaults.progress.is_some());
        assert_eq!(contest.threads, defaults.threads);
        assert_eq!(contest.lane_workers, defaults.lane_workers);
        assert_eq!(contest.cell_secs, defaults.cell_secs);
        assert_eq!(defaults.stall_secs, 0.);
        assert_eq!(contest.stall_secs, 0.);
        assert_eq!(defaults.reach_until, None);
        assert_eq!(contest.reach_until, None);
        assert_eq!(contest.cell_seeds, 1);
        assert_eq!(contest.symmetric_cells, SymmetricCells::Auto);
        assert_eq!((contest.tile_keep, contest.squeeze_starts), (1, 1));
        assert_eq!(contest.max_k, 2);
        assert_eq!(contest.double_secs, 5.);
        assert_eq!(contest.shrink, defaults.shrink);
        assert_eq!(contest.shrink_plan, defaults.shrink_plan);
        assert_eq!(contest.shrink_secs, defaults.shrink_secs);
        assert_eq!(contest.reach_secs, 0.);
        assert_eq!(contest.reach_gate, 0.025);
        assert_eq!(defaults.tail_secs, 0.);
        assert_eq!(contest.tail_secs, 0.);
        assert_eq!(defaults.lattice_secs, 0.);
        assert_eq!(contest.lattice_secs, 0.);
        assert_eq!(defaults.squeeze_secs, 0.);
        assert_eq!(contest.squeeze_secs, 10.);
        assert_eq!(defaults.squeeze_max, 0.02);
        assert_eq!(contest.pitch, defaults.pitch);
        assert_eq!(contest.warm, defaults.warm);
        assert_eq!(contest.jump_secs, defaults.jump_secs);
        assert_eq!(contest.strategy, defaults.strategy);
    }

    #[test]
    fn cell_budget_is_divided_by_waves_and_overrides_cell_secs() {
        for (threads, expected) in [(16, 70.), (8, 35.), (2, 17.5), (12, 70.)] {
            let opts = Options {
                threads,
                lane_workers: 2,
                max_k: 4,
                cell_budget: Some(70.),
                cell_secs: 25.,
                ..Default::default()
            };
            assert_eq!(opts.tile_secs(), expected, "{threads} threads");
        }
    }

    #[test]
    fn cell_secs_applies_without_a_cell_budget() {
        for threads in [16, 8, 2, 12] {
            let opts = Options {
                threads,
                cell_secs: 35.,
                ..Default::default()
            };
            assert_eq!(opts.cell_budget, None);
            assert_eq!(opts.tile_secs(), 35., "{threads} threads");
        }
    }

    #[test]
    fn cell_budget_must_be_finite_and_positive() {
        let inst = rectangles();
        let mut opts = Options {
            deadline: 0.,
            ..Default::default()
        };
        for secs in [0., -1., f64::NAN, f64::INFINITY] {
            opts.cell_budget = Some(secs);
            assert!(
                solve(&inst, &opts)
                    .unwrap_err()
                    .starts_with("invalid time:")
            );
        }
        opts.cell_budget = Some(70.);
        opts.cell_secs = f64::NAN;
        solve(&inst, &opts).unwrap();
    }

    #[test]
    fn cell_seeds_must_be_positive() {
        let opts = Options {
            deadline: 0.,
            cell_seeds: 0,
            ..Default::default()
        };
        assert_eq!(
            solve(&rectangles(), &opts).unwrap_err(),
            "cell seeds must be positive"
        );
    }

    #[test]
    fn tile_unit_parses_auto_or_positive_counts() {
        assert_eq!(parse_tile_unit("auto"), Ok(TileUnit::Auto));
        assert_eq!(parse_tile_unit("3"), Ok(TileUnit::Fixed(3)));
        for value in ["0", "-1", "a"] {
            assert!(parse_tile_unit(value).is_err(), "{value}");
        }
    }

    #[test]
    fn tile_unit_floors_the_area_bound_and_caps_the_item_count() {
        assert_eq!(tile_unit(TileUnit::Auto, 44, 12, 4), 1);
        assert_eq!(tile_unit(TileUnit::Auto, 79, 3, 4), 1);
        assert_eq!(tile_unit(TileUnit::Auto, 80, 3, 4), 2);
        assert_eq!(tile_unit(TileUnit::Auto, 515, 3, 4), 12);
        assert_eq!(tile_unit(TileUnit::Auto, 1_000_000, 3, 4), 40);
        assert_eq!(tile_unit(TileUnit::Auto, 1000, 200, 4), 1);
        assert_eq!(tile_unit(TileUnit::Fixed(12), 44, 200, 4), 12);
    }

    #[test]
    fn library_rejects_zero_unit_and_empty_angle_lists() {
        let mut opts = Options {
            deadline: 0.,
            tile_unit: TileUnit::Fixed(0),
            ..Default::default()
        };
        let inst = rectangles();
        assert_eq!(
            solve(&inst, &opts).unwrap_err(),
            "tile unit must be positive"
        );
        opts.tile_unit = TileUnit::Fixed(usize::MAX);
        assert_eq!(
            solve(&inst, &opts).unwrap_err(),
            "tile set count exceeds u32"
        );
        opts.tile_unit = TileUnit::Auto;
        opts.cell_angles = Angles::Discrete(vec![]);
        assert_eq!(solve(&inst, &opts).unwrap_err(), "angles must not be empty");
        opts.cell_angles = Angles::Continuous;
        opts.seed_angles = Some(Angles::Discrete(vec![]));
        assert_eq!(solve(&inst, &opts).unwrap_err(), "angles must not be empty");
    }

    fn training() -> Instance {
        read_instance("data/train/set_000000.json").unwrap()
    }

    fn check_short_deadline(deadline: f64) {
        let inst = training();
        let opts = Options {
            deadline,
            ..Default::default()
        };
        let start = Instant::now();
        let out = solve(&inst, &opts).unwrap();
        let elapsed = start.elapsed();
        let report = validate(&inst, &emit(&inst, &out.solution), Mode::Strict).unwrap();
        eprintln!(
            "deadline={deadline} elapsed={elapsed:?} shelf={} final={} Ne={}",
            out.shelf_n, out.final_n, report.ne
        );
        assert!(elapsed <= Duration::from_secs_f64(deadline) + Duration::from_millis(250));
        assert!(out.shelf_n >= 1 && out.final_n >= out.shelf_n);
        assert_eq!((report.ne, report.n_valid), (0, out.final_n));
    }

    #[test]
    fn short_deadline_zero() {
        check_short_deadline(0.);
    }

    #[test]
    fn short_deadline_100ms() {
        check_short_deadline(0.1);
    }

    #[test]
    fn short_deadline_300ms() {
        check_short_deadline(0.3);
    }

    #[test]
    fn short_deadline_500ms() {
        check_short_deadline(0.5);
    }

    #[test]
    fn search_and_drain_cutoffs_scale_independently() {
        let start = Instant::now();
        let ms = Duration::from_millis;
        for (budget, stop, drain) in [
            (0, 0, 100),
            (100, 50, 75),
            (400, 200, 300),
            (2000, 1000, 1700),
            (100_000, 98_500, 99_700),
        ] {
            assert_eq!(
                cutoffs(start, ms(budget)).unwrap(),
                (start + ms(stop), start + ms(drain)),
                "budget={budget}ms"
            );
        }
    }

    #[test]
    fn before_counts_late_workers_until_return_or_panic() {
        let live = LiveLanes::default();
        for panic in [false, true] {
            let (release, wait) = mpsc::channel();
            let cutoff = Instant::now() + Duration::from_millis(100);
            let result = before(cutoff, &live, move || {
                wait.recv().unwrap();
                assert!(!panic, "simulated late worker panic");
            });
            assert!(result.is_none());
            assert_eq!(live.count(), 1);
            release.send(()).unwrap();
            let returned = Instant::now();
            while live.count() != 0 {
                assert!(returned.elapsed() < Duration::from_secs(2));
                thread::sleep(Duration::from_millis(5));
            }
        }
    }

    // Four horizontal rectangles fit on the shelf. Rotating gives seven,
    // and a five-set success predicts floor(5 * 44 / 29.04) = 7.
    fn rectangles() -> Instance {
        parse_instance(
            r#"{"L":44,"W":11,"pieces":[
            {"id":"p","quantity":1,"vertices":[[0,0],[10,0],[10,5],[0,5]]}
        ]}"#,
        )
        .unwrap()
    }

    fn rectangles_with_qty(qty: u32) -> Instance {
        let inst = rectangles();
        let mut types = inst.types().to_vec();
        types[0].qty = qty;
        Instance::new(inst.l, inst.w, inst.gap, types)
    }

    fn rotated(n: u32) -> StripResult {
        let placements = (1..=n)
            .map(|set_id| Placement {
                type_idx: 0,
                set_id,
                theta: std::f64::consts::FRAC_PI_2,
                tx: 5. + f64::from(set_id - 1) * 6.01,
                ty: 0.,
            })
            .collect();
        StripResult {
            length: 5. + f64::from(n - 1) * 6.01,
            placements,
            density: 0.,
            elapsed_secs: 0.,
            last_improve_secs: 0.,
        }
    }

    #[test]
    fn trace_uses_run_start_and_first_time_at_final_count() {
        let opts = Options {
            max_k: 1,
            threads: 1,
            ..Default::default()
        };
        let start = Instant::now() - Duration::from_millis(100);
        let out = run(&rectangles(), &opts, start, |_, job| {
            if job.n_sets == 1 {
                return Ok(rotated(1));
            }
            thread::sleep(Duration::from_millis(20));
            Err("no improvement".into())
        })
        .unwrap();
        let events: Vec<_> = out.trace.iter().map(|e| (e.phase, e.n)).collect();
        assert_eq!(
            events,
            [
                ("shelf", 4),
                ("cells", 7),
                ("cells_end", 7),
                ("race_end", 7)
            ]
        );
        assert!(out.trace[0].ms >= 100);
        assert!(out.trace.windows(2).all(|w| w[0].ms <= w[1].ms));
        assert_eq!(out.best_ms, out.trace[1].ms);
        assert!(out.best_ms < out.trace[3].ms);
        assert!(u128::from(out.best_ms) <= start.elapsed().as_millis());
    }

    #[test]
    fn concurrent_offers_trace_only_accepted_counts_in_order() {
        let best = BestStore::new(Instant::now(), 4, Solution::default());
        let accepted = AtomicUsize::new(0);
        thread::scope(|scope| {
            for n in [5, 6, 5, 4, 7, 6, 7] {
                let best = &best;
                let accepted = &accepted;
                scope.spawn(move || {
                    if best.offer("race", (n, Solution::default())) {
                        accepted.fetch_add(1, Ordering::Relaxed);
                    }
                });
            }
        });
        let best = best.0.into_inner().unwrap();
        assert_eq!(best.trace.len(), 1 + accepted.into_inner());
        assert_eq!(best.trace.last().unwrap().n, 7);
        assert!(
            best.trace
                .windows(2)
                .all(|w| w[0].n < w[1].n && w[0].ms <= w[1].ms)
        );
    }

    #[test]
    fn trace_format_is_csv_safe() {
        let trace = [
            TraceEvent {
                ms: 800,
                phase: "shelf",
                n: 25,
            },
            TraceEvent {
                ms: 41000,
                phase: "cells",
                n: 31,
            },
        ];
        assert_eq!(format_trace(&trace), "shelf:25@800;cells:31@41000");
    }

    fn capped_race(secs: f64) -> Options {
        Options {
            strategy: Strategy::A,
            threads: 1,
            deadline: 5.,
            race_secs: Some(secs),
            jump_secs: 0.,
            ..Default::default()
        }
    }

    #[test]
    fn zero_race_secs_skips_the_race() {
        let start = Instant::now();
        let out = run(&rectangles(), &capped_race(0.), start, |_, _| {
            Err("miss".into())
        })
        .unwrap();
        assert!(start.elapsed() < Duration::from_secs(1));
        assert_eq!((out.attempts, out.final_n), (0, out.shelf_n));
        assert_eq!(out.trace.len(), 1);
        assert_eq!(out.trace[0].phase, "shelf");
        assert_eq!(out.best_ms, out.trace[0].ms);
    }

    #[test]
    fn capped_race_stops_on_a_returned_miss_but_continues_after_a_win() {
        static JOBS: Mutex<Vec<(u32, f64)>> = Mutex::new(Vec::new());
        fn fake<const WIN: bool>(_: &Instance, job: &StripJob) -> Result<StripResult, String> {
            JOBS.lock().unwrap().push((job.n_sets, job.explore_secs));
            if WIN && job.n_sets == 5 {
                return Ok(rotated(5));
            }
            thread::sleep(Duration::from_secs_f64(job.explore_secs));
            Ok(rotated(8)) // too long, but the lane returned successfully
        }
        for win in [false, true] {
            let engine: Engine = if win { fake::<true> } else { fake::<false> };
            let start = Instant::now();
            let out = run(&rectangles(), &capped_race(0.5), start, engine).unwrap();
            assert!(start.elapsed() < Duration::from_secs_f64(2.5));
            let jobs = std::mem::take(&mut *JOBS.lock().unwrap());
            assert_eq!(out.attempts, 1 + u64::from(win));
            assert_eq!(out.final_n, out.shelf_n + usize::from(win));
            assert_eq!(jobs, &[(5, 0.5), (6, 0.5)][..out.attempts as usize]);
            assert_eq!(out.trace.last().unwrap().phase, "race_end");
            assert_eq!(out.best_ms, out.trace[usize::from(win)].ms);
            if win {
                assert_eq!(out.trace[1].phase, "race");
            }
        }
    }

    #[test]
    fn remaining_time_limits_both_modes_but_only_capped_race_stops_on_a_miss() {
        static JOBS: Mutex<Vec<f64>> = Mutex::new(Vec::new());
        for (race_secs, attempts) in [(None, 2), (Some(10.), 1)] {
            let opts = Options {
                strategy: Strategy::A,
                threads: 1,
                deadline: 5.,
                race_secs,
                ..Default::default()
            };
            let start = Instant::now();
            let (stop, _) = cutoffs(start, Duration::from_secs_f64(opts.deadline)).unwrap();
            let out = run(&rectangles(), &opts, start, |_, job| {
                JOBS.lock().unwrap().push(job.explore_secs);
                if job.seed == 0 {
                    Ok(rotated(8))
                } else {
                    Err("done".into())
                }
            })
            .unwrap();
            let jobs = std::mem::take(&mut *JOBS.lock().unwrap());
            assert_eq!(out.attempts, attempts);
            assert_eq!(jobs.len(), attempts as usize);
            for secs in jobs {
                assert!(secs <= (stop - start).as_secs_f64());
                assert!(secs >= stop.saturating_duration_since(Instant::now()).as_secs_f64());
            }
        }
    }

    #[test]
    fn capped_race_retries_rejected_warm_start_and_falls_back_after_jump() {
        static JOBS: Mutex<Vec<(u32, bool, f64)>> = Mutex::new(Vec::new());
        for jump_secs in [0.25, 1.] {
            let opts = Options {
                jump_secs,
                ..capped_race(0.5)
            };
            let out = run(&rectangles(), &opts, Instant::now(), |_, job| {
                let warm = job.warm_start.is_some();
                JOBS.lock()
                    .unwrap()
                    .push((job.n_sets, warm, job.explore_secs));
                match (job.n_sets, warm) {
                    (5, true) => Err("warm start: rejected".into()),
                    (5, false) => Ok(rotated(5)),
                    _ => Err("miss".into()),
                }
            })
            .unwrap();
            assert_eq!((out.attempts, out.final_n), (4, 5));
            assert_eq!(
                std::mem::take(&mut *JOBS.lock().unwrap()),
                [
                    (5, true, 0.5),
                    (5, false, 0.5),
                    (7, true, jump_secs.min(0.5)),
                    (6, true, 0.5)
                ]
            );
        }
    }

    #[test]
    fn invalid_race_secs_are_errors() {
        for secs in [-1., f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err = run(&rectangles(), &capped_race(secs), Instant::now(), |_, _| {
                Err("miss".into())
            })
            .unwrap_err();
            assert!(err.starts_with("invalid time:"));
        }
    }

    #[test]
    fn failed_jump_retries_one_more_from_the_last_winner() {
        static JOBS: Mutex<Vec<(u32, u64)>> = Mutex::new(Vec::new());
        let opts = Options {
            strategy: Strategy::A,
            threads: 1,
            jump_secs: 0.25,
            ..Default::default()
        };
        let r = run(&rectangles(), &opts, Instant::now(), |_, job| {
            JOBS.lock().unwrap().push((job.n_sets, job.seed));
            if job.n_sets == 7 && job.explore_secs == 0.25 {
                return Ok(rotated(8)); // wider than the sheet
            }
            if job.n_sets >= 7 {
                return Err("no further improvement".into());
            }
            Ok(rotated(job.n_sets))
        })
        .unwrap();
        assert_eq!(
            *JOBS.lock().unwrap(),
            [(5, 0), (7, 1000), (6, 2000), (7, 3000)]
        );
        assert_eq!((r.final_n, r.attempts), (6, 4));
    }

    #[test]
    fn progress_only_publishes_checked_winners() {
        static SNAPSHOT: Mutex<Option<Arc<Mutex<Progress>>>> = Mutex::new(None);
        let progress = Arc::new(Mutex::new(Progress::default()));
        *SNAPSHOT.lock().unwrap() = Some(progress.clone());
        let opts = Options {
            threads: 1,
            progress: Some(progress.clone()),
            ..Default::default()
        };
        let result = run(&rectangles(), &opts, Instant::now(), |_, job| {
            let state = SNAPSHOT.lock().unwrap();
            let snapshot = state.as_ref().unwrap().lock().unwrap();
            if job.n_sets <= 4 {
                assert_eq!((snapshot.phase, snapshot.best_n), ("cells", 4));
                Ok(rotated(job.n_sets))
            } else {
                assert_eq!((snapshot.phase, snapshot.best_n), ("race", 7));
                Err("finished".into())
            }
        })
        .unwrap();
        assert_eq!((result.final_n, result.attempts), (7, 1));
        assert_eq!(progress.lock().unwrap().best_n, 7);
    }

    #[test]
    fn cells_queue_and_only_ab_races_the_best_tiling() {
        static JOBS: Mutex<Vec<u32>> = Mutex::new(Vec::new());
        for strategy in [Strategy::B, Strategy::Ab] {
            let opts = Options {
                strategy,
                threads: 1,
                ..Default::default()
            };
            let r = run(&rectangles(), &opts, Instant::now(), |_, job| {
                JOBS.lock().unwrap().push(job.n_sets);
                match job.n_sets {
                    1 => Ok(rotated(1)),
                    2 => panic!("simulated lane panic"),
                    _ => Err("no candidate".into()),
                }
            })
            .unwrap();
            assert_eq!((r.shelf_n, r.b_n, r.final_n), (4, 7, 7));
            let mut expected = vec![1, 2, 3, 4];
            if strategy == Strategy::Ab {
                expected.push(8);
            }
            assert_eq!(std::mem::take(&mut *JOBS.lock().unwrap()), expected);
        }
    }

    #[test]
    fn repaired_tiling_cannot_displace_better_shelf() {
        let opts = Options {
            strategy: Strategy::B,
            ..Default::default()
        };
        let r = run(&rectangles(), &opts, Instant::now(), |_, job| {
            let mut bad = rotated(job.n_sets);
            for p in &mut bad.placements {
                p.ty = -2.;
            }
            Ok(bad)
        })
        .unwrap();
        assert_eq!((r.shelf_n, r.b_n, r.final_n), (4, 0, 4));
    }

    #[test]
    fn winning_lane_cancels_siblings_but_not_next_attempt() {
        static CANCELLED: AtomicUsize = AtomicUsize::new(0);
        static FRESH: AtomicUsize = AtomicUsize::new(0);
        let opts = Options {
            strategy: Strategy::A,
            threads: 8,
            deadline: 5.,
            jump_secs: 0.,
            ..Default::default()
        };
        let r = run(&rectangles(), &opts, Instant::now(), |_, job| {
            if job.n_sets == 6 {
                if !job.cancel.load(Ordering::Acquire) && CANCELLED.load(Ordering::Acquire) == 2 {
                    FRESH.fetch_add(1, Ordering::Release);
                }
                return Err("end race".into());
            }
            if job.seed == 1 {
                return Ok(rotated(5));
            }
            let start = Instant::now();
            while !job.cancel.load(Ordering::Acquire) {
                if start.elapsed() > Duration::from_secs(1) {
                    return Err("sibling was not cancelled".into());
                }
                thread::sleep(Duration::from_millis(1));
            }
            CANCELLED.fetch_add(1, Ordering::Release);
            Err("cancelled".into())
        })
        .unwrap();
        assert_eq!((r.final_n, r.attempts), (5, 2));
        assert_eq!(FRESH.load(Ordering::Acquire), 3);
    }

    #[test]
    fn rejected_warm_start_preserves_the_shelf_when_retry_fails() {
        let opts = Options {
            strategy: Strategy::A,
            threads: 1,
            deadline: 2.,
            ..Default::default()
        };
        let result = run(&rectangles(), &opts, Instant::now(), |_, _| {
            Err("warm start: simulated import failure".into())
        })
        .unwrap();
        assert_eq!((result.shelf_n, result.final_n), (4, 4));
    }

    #[test]
    fn rejected_warm_start_retries_once_cold_and_keeps_the_winner() {
        static JOBS: Mutex<Vec<(u32, bool)>> = Mutex::new(Vec::new());
        let opts = Options {
            strategy: Strategy::A,
            threads: 1,
            deadline: 2.,
            jump_secs: 0.,
            ..Default::default()
        };
        let result = run(&rectangles(), &opts, Instant::now(), |_, job| {
            let warm = job.warm_start.is_some();
            JOBS.lock().unwrap().push((job.n_sets, warm));
            if job.n_sets == 5 && !warm {
                Ok(rotated(5))
            } else {
                Err("warm start: rejected".into())
            }
        })
        .unwrap();
        assert_eq!(
            *JOBS.lock().unwrap(),
            [(5, true), (5, false), (6, true), (6, false)]
        );
        assert_eq!(result.final_n, 5);
    }

    #[test]
    fn rejected_warm_start_does_not_retry_a_winning_batch() {
        static COLD: AtomicUsize = AtomicUsize::new(0);
        let opts = Options {
            strategy: Strategy::A,
            deadline: 2.,
            threads: 3,
            lane_workers: 1,
            jump_secs: 0.,
            ..Default::default()
        };
        let result = run(&rectangles(), &opts, Instant::now(), |_, job| {
            if job.warm_start.is_none() {
                COLD.fetch_add(1, Ordering::Relaxed);
            }
            match (job.n_sets, job.seed) {
                (5, 0) => Err("warm start: rejected".into()),
                (5, 1) => Ok(rotated(5)),
                _ => Err("end race".into()),
            }
        })
        .unwrap();
        assert_eq!(COLD.load(Ordering::Relaxed), 0);
        assert_eq!((result.final_n, result.attempts), (5, 2));
    }

    #[test]
    fn rejected_warm_start_after_stop_cannot_launch_a_retry() {
        let opts = Options {
            strategy: Strategy::A,
            threads: 1,
            deadline: 2.,
            ..Default::default()
        };
        let result = run(&rectangles(), &opts, Instant::now(), |_, job| {
            while !job.cancel.load(Ordering::Acquire) {
                thread::sleep(Duration::from_millis(1));
            }
            Err("warm start: rejected".into())
        })
        .unwrap();
        assert_eq!((result.attempts, result.final_n), (1, 4));
    }

    #[test]
    fn failed_cold_retry_preserves_better_cells() {
        let opts = Options {
            strategy: Strategy::Ab,
            max_k: 1,
            deadline: 2.,
            threads: 1,
            ..Default::default()
        };
        let result = run(&rectangles(), &opts, Instant::now(), |_, job| {
            if job.target_length.is_none() {
                Ok(rotated(1))
            } else if job.warm_start.is_some() {
                Err("warm start: rejected".into())
            } else {
                Err("no candidate".into())
            }
        })
        .unwrap();
        assert_eq!((result.shelf_n, result.b_n, result.final_n), (4, 7, 7));
        assert_eq!(result.attempts, 2);
    }

    #[test]
    fn boxed_rectangle_does_not_pay_for_the_strip_margin() {
        let inst = parse_instance(
            r#"{"L":6000,"W":1500,"pieces":[
                {"id":"p","quantity":1,"vertices":[[0,0],[2999,0],[2999,1400],[0,1400]]}
            ]}"#,
        )
        .unwrap();
        let opts = Options {
            strategy: Strategy::B,
            max_k: 1,
            pitch: false,
            deadline: 2.,
            threads: 1,
            lane_workers: 1,
            cell_secs: 0.,
            ..Default::default()
        };
        assert_eq!(solve(&inst, &opts).unwrap().b_n, 2);
    }

    #[test]
    fn pitch_deadline_keeps_the_checked_boxed_polygon() {
        let inst = rectangles();
        let mut types = inst.types().to_vec();
        types[0].verts = (0..96)
            .map(|i| {
                let (s, c) = (f64::from(i) * std::f64::consts::PI / 48.).sin_cos();
                [700. + (690. * c).round(), 700. + (690. * s).round()]
            })
            .collect();
        let inst = Instance::new(6000., 1500., inst.gap, types);
        let opts = Options {
            strategy: Strategy::B,
            max_k: 8,
            deadline: 2.,
            threads: 3,
            lane_workers: 1,
            cell_secs: 0.,
            ..Default::default()
        };
        let start = Instant::now();
        let out = solve(&inst, &opts).unwrap();
        assert!(
            start.elapsed() < Duration::from_millis(2500),
            "{:?}",
            start.elapsed()
        );
        assert_eq!(out.b_n, 4);
        let report = validate(&inst, &emit(&inst, &out.solution), Mode::Strict).unwrap();
        assert_eq!((report.ne, report.n_valid), (0, 4));
    }

    #[test]
    fn real_cells_compare_checked_tilings_from_the_same_runs() {
        static STRIPS: Mutex<Vec<(usize, Solution)>> = Mutex::new(Vec::new());
        let inst = training();
        let opts = Options {
            strategy: Strategy::B,
            threads: 4,
            deadline: 10.,
            cell_secs: 2.,
            ..Default::default()
        };
        assert!(opts.pitch);
        let out = run(&inst, &opts, Instant::now(), |inst, job| {
            let strip = solve_strip(inst, job)?;
            STRIPS.lock().unwrap().push((
                job.n_sets as usize,
                Solution {
                    placements: strip.placements.clone(),
                },
            ));
            Ok(strip)
        })
        .unwrap();
        let mut cells = Cells::default();
        for (k, sol) in STRIPS.lock().unwrap().drain(..) {
            cells.add(&inst, k, sol);
        }
        assert!(!cells.solutions.is_empty());
        let cutoff = Instant::now() + Duration::from_secs(10);
        let boxed = checked(&inst, cells.boxed(&inst, cutoff).unwrap()).unwrap();
        cells.prepare_pitch(&inst, cutoff).unwrap();
        let pitched = checked(&inst, cells.pitched(&inst, cutoff).unwrap()).unwrap();
        eprintln!(
            "boxed={}, pitched={}, selected={}",
            boxed.0, pitched.0, out.b_n
        );
        assert!(pitched.0 >= boxed.0 && pitched.0 > 0);
        assert_eq!(out.b_n, pitched.0);
        if out.b_n > out.shelf_n {
            assert_eq!(emit(&inst, &out.solution), emit(&inst, &pitched.1));
        }
        let report = validate(&inst, &emit(&inst, &out.solution), Mode::Strict).unwrap();
        assert_eq!((report.ne, report.n_valid), (0, out.final_n));
    }

    #[test]
    fn pitch_switch_controls_both_the_cells_and_the_exact_warm_start() {
        let inst = parse_instance(
            r#"{"L":22,"W":20,"pieces":[
                {"id":"t","quantity":1,"vertices":[[0,0],[20,0],[0,20]]}
            ]}"#,
        )
        .unwrap();
        let triangle = Solution {
            placements: vec![Placement {
                type_idx: 0,
                set_id: 1,
                theta: 0.,
                tx: 0.,
                ty: 0.,
            }],
        };
        for (pitch, expected) in [(false, 1), (true, 2)] {
            let mut cells = Cells::default();
            cells.weights.push((20., 1));
            cells.solutions.push(triangle.clone());
            let end = Instant::now() + Duration::from_secs(2);
            let winner = cells
                .best_tiling(&Arc::new(inst.clone()), pitch, end, &LiveLanes::default())
                .unwrap()
                .unwrap();
            assert_eq!(winner.0, expected);
            let warm = cells.warm_tiling(&inst, 2).unwrap();
            assert_eq!(warm.placements.len(), 2);
            assert_eq!(extent(&inst, &warm).1 <= inst.l, pitch);
            assert_eq!(!cells.pitches.is_empty(), pitch);
        }
    }

    #[test]
    fn pitched_layout_wins_a_valid_count_tie() {
        let mut inst = rectangles();
        inst.l = 12.;
        let mut cells = Cells::default();
        cells.weights.push((5., 1));
        cells.solutions.push(Solution {
            placements: rotated(1).placements,
        });
        let end = Instant::now() + Duration::from_secs(2);
        let boxed = checked(&inst, cells.boxed(&inst, end).unwrap()).unwrap();
        let winner = cells
            .best_tiling(&Arc::new(inst.clone()), true, end, &LiveLanes::default())
            .unwrap()
            .unwrap();
        assert_eq!((boxed.0, winner.0), (2, 2));
        // Only the original tiler adds the extra rounding allowance.
        assert!(extent(&inst, &winner.1).1 < extent(&inst, &boxed.1).1);
    }

    #[test]
    fn invalid_pitched_sets_cannot_displace_a_checked_boxed_tiling() {
        let mut cells = Cells::default();
        // The second strip has a short actual x extent but violates the y border.
        let mut bad = rotated(2).placements;
        for p in &mut bad {
            p.ty = -2.;
            p.tx -= f64::from(p.set_id - 1);
        }
        cells.weights = vec![(5., 1), (44., 2)];
        cells.solutions = vec![
            Solution {
                placements: rotated(1).placements,
            },
            Solution { placements: bad },
        ];
        let inst = rectangles();
        let end = Instant::now() + Duration::from_secs(2);
        let winner = cells
            .best_tiling(&Arc::new(inst.clone()), true, end, &LiveLanes::default())
            .unwrap()
            .unwrap();
        assert_eq!(winner.0, 7);
        assert!(
            checked(&inst, cells.pitched(&inst, end).unwrap())
                .unwrap()
                .0
                < winner.0
        );
    }

    #[test]
    fn expired_cutoff_discards_even_a_feasible_shelf() {
        let inst = rectangles();
        let opts = Options {
            deadline: 1.,
            ..Default::default()
        };
        let start = Instant::now() - Duration::from_secs(2);
        let out = solve_from(&inst, &opts, start).unwrap();
        assert_eq!((out.shelf_n, out.final_n, out.attempts), (0, 0, 0));
        assert!(out.solution.placements.is_empty());
        assert_eq!(checked(&inst, out.solution).unwrap().0, 0);
    }

    #[test]
    fn plans_cap_counts_without_truncating_exact_requests() {
        let cells = [(1., 1)];
        let variants = [(1, 1.)];
        let pitches = [vec![1. + boxed_gap()]];
        for limit in [2, PLAN_CAP, PLAN_CAP + 1, usize::MAX] {
            let expected = limit.min(PLAN_CAP);
            assert_eq!(knapsack(&cells, f64::INFINITY, limit).len(), expected);
            assert_eq!(
                pitch::plan(&variants, &pitches, f64::INFINITY, limit).len(),
                expected
            );
            let exact = (limit == expected).then_some(expected);
            assert_eq!(exact_plan(&cells, limit).map(|v| v.len()), exact);
            assert_eq!(
                pitch::exact_plan(&variants, &pitches, limit).map(|v| v.len()),
                exact
            );
        }
        assert!(plan_table(1, usize::MAX, 0usize).is_none());
        assert!(plan_table(0, usize::MAX, 0usize).is_none());
    }

    #[test]
    fn tiny_circle_keeps_its_area_bound_and_has_a_valid_timed_answer() {
        let inst = parse_instance(
            r#"{"L":100,"W":100,"pieces":[{"id":"c","quantity":1,"radius":0.001}]}"#,
        )
        .unwrap();
        assert_eq!(inst.n_max(), 3_183_098_861);
        // A diameter of 0.002 plus the boxed gap fits 99 times, not 100.
        assert_eq!(
            knapsack(&[(0.002, 1)], inst.l + boxed_gap(), inst.n_max()).len(),
            99
        );
        let opts = Options {
            deadline: 0.5,
            threads: 1,
            ..Default::default()
        };
        let out = solve(&inst, &opts).unwrap();
        let report = validate(&inst, &emit(&inst, &out.solution), Mode::Strict).unwrap();
        assert_eq!((report.ne, report.n_valid), (0, out.final_n));
    }

    #[test]
    fn race_jump_is_capped_then_retries_the_next_count() {
        static JOBS: Mutex<Vec<u32>> = Mutex::new(Vec::new());
        // Too short for a shelf with padding. The first strip predicts 50,000 sets.
        let inst = parse_instance(
            r#"{"L":100,"W":0.5,"pieces":[{"id":"c","quantity":1,"vertices":[[-0.001,-0.001],[0.001,-0.001],[0.001,0.001],[-0.001,0.001]]}]}"#,
        )
        .unwrap();
        let opts = Options {
            strategy: Strategy::A,
            threads: 1,
            deadline: 3.,
            ..Default::default()
        };
        let out = run(&inst, &opts, Instant::now(), |_, job| {
            JOBS.lock().unwrap().push(job.n_sets);
            if job.n_sets != 1 {
                return Err("no larger layout".into());
            }
            let mut strip = rotated(1);
            strip.placements[0].tx = 0.001;
            strip.placements[0].ty = 0.001;
            strip.length = 0.002;
            Ok(strip)
        })
        .unwrap();
        assert_eq!(*JOBS.lock().unwrap(), [1, PLAN_CAP as u32, 2]);
        assert_eq!(out.final_n, 1);
    }

    #[test]
    fn double_options_and_limits() {
        let mut opts = Options {
            deadline: 0.,
            ..Default::default()
        };
        assert_eq!((opts.double, opts.double_secs), (0, 10.));
        for levels in [0, 4] {
            opts.double = levels;
            solve(&rectangles(), &opts).unwrap();
        }
        opts.double = 5;
        assert_eq!(
            solve(&rectangles(), &opts).unwrap_err(),
            "double must be in 0..=4"
        );
        opts.double = 0;
        for secs in [f64::NAN, -1., f64::INFINITY] {
            opts.double_secs = secs;
            assert!(
                solve(&rectangles(), &opts)
                    .unwrap_err()
                    .starts_with("invalid time:")
            );
        }
    }

    #[test]
    fn double_off_and_strategy_a_keep_the_original_jobs() {
        // Race time depends on the clock. Record both durations for cell jobs.
        type JobSig = (u32, u64, bool, bool, usize, Option<(f64, f64)>);
        static JOBS: Mutex<Vec<JobSig>> = Mutex::new(Vec::new());
        for (strategy, double, cell_budget) in [
            (Strategy::B, 0, None),
            (Strategy::B, 0, Some(15.)),
            (Strategy::Ab, 0, None),
            (Strategy::A, 2, None),
        ] {
            let opts = Options {
                strategy,
                double,
                threads: 1,
                lane_workers: 3,
                cell_secs: 7.,
                cell_budget,
                max_k: 2,
                ..Default::default()
            };
            run(&rectangles(), &opts, Instant::now(), |_, job| {
                let target = job.target_length.is_some();
                JOBS.lock().unwrap().push((
                    job.n_sets,
                    job.seed,
                    job.warm_start.is_some(),
                    target,
                    job.workers,
                    (!target).then_some((job.explore_secs, job.compress_secs)),
                ));
                if target {
                    Err("race over".into())
                } else {
                    Ok(rotated(job.n_sets))
                }
            })
            .unwrap();
            let mut expected = Vec::new();
            if strategy != Strategy::A {
                let tile_secs = opts.tile_secs();
                let secs = Some((
                    tile_secs * f64::from(DEFAULT_EXPLORE_TIME_RATIO),
                    tile_secs * f64::from(DEFAULT_COMPRESS_TIME_RATIO),
                ));
                for k in 1..=2 {
                    expected.push((k, StripJob::default().seed, false, false, 3, secs));
                }
            }
            if strategy != Strategy::B {
                let target = if strategy == Strategy::A { 5 } else { 8 };
                expected.push((target, 0, true, true, 3, None));
            }
            assert_eq!(std::mem::take(&mut *JOBS.lock().unwrap()), expected);
        }
    }

    #[test]
    fn double_source_uses_width_per_set_then_larger_k() {
        for (single, pair, expected) in [(100., 199., 2), (100., 200., 2), (90., 199., 1)] {
            for weights in [[(single, 1), (pair, 2)], [(pair, 2), (single, 1)]] {
                assert_eq!(weights[double_source(&weights).unwrap()].1, expected);
            }
        }
        assert_eq!(double_source(&[]), None);
    }

    #[test]
    fn double_strict_improvement_and_time_reserve() {
        let warm = 1001.01;
        for (gain, accepted) in [
            (1.1e-6, true),
            (1e-6, false),
            (0.9e-6, false),
            (0., false),
            (-1., false),
        ] {
            assert_eq!(double_improves(warm, warm - gain), accepted);
        }
        let required = Duration::from_millis(17_500);
        assert!(!double_has_time(required - Duration::from_nanos(1), 2.5));
        assert!(double_has_time(required, 2.5));
        assert!(double_has_time(required + Duration::from_nanos(1), 2.5));
        let fractional = Duration::from_millis(16_060);
        assert!(double_has_time(fractional, 1.06));
        assert!(!double_has_time(fractional - Duration::from_nanos(1), 1.06));
    }

    #[test]
    fn double_knapsack_reuses_the_merged_cell() {
        let capacity = 400. + boxed_gap();
        assert_eq!(knapsack(&[(100., 1), (190., 2)], capacity, 10), [1, 1]);
        assert_eq!(knapsack(&[(100., 1)], capacity, 10), [0, 0, 0]);
    }

    // Horizontal 10 x 5 rectangles, with controllable margins and spacing.
    fn row(n: u32, left: f64, right: f64) -> StripResult {
        let mut strip = rotated(n);
        let step = (right - left - 10.) / f64::from((n - 1).max(1));
        for p in &mut strip.placements {
            p.theta = 0.;
            p.tx = left + f64::from(p.set_id - 1) * step;
        }
        strip.length = right;
        strip
    }

    fn tail_incumbent() -> Solution {
        Solution {
            placements: row(3, 0., 34.).placements,
        }
    }

    #[test]
    fn tail_split_uses_prefix_edges_and_skips_empty_targets() {
        let inst = rectangles();
        let mut sol = tail_incumbent();
        sol.placements.reverse();
        let sets = tail_sets(&inst, &sol);
        for (s, start, target) in [(1, 23.01, 20.99), (2, 11.01, 32.99)] {
            let cut = split_tail(&inst, &sets, s).unwrap();
            assert!((cut.region_start - start).abs() < 1e-9);
            assert!((cut.target - target).abs() < 1e-9);
        }
        assert!(split_tail(&inst, &sets, 3).is_none());
        // The two rightmost sets share an x range but occupy different rows.
        sol.placements[0].tx = 33.;
        sol.placements[0].ty = 6.;
        sol.placements[1].tx = 33.;
        let sets = tail_sets(&inst, &sol);
        assert!(split_tail(&inst, &sets, 1).is_none());
        assert!(split_tail(&inst, &sets, 2).is_some());
    }

    #[test]
    fn tail_split_groups_whole_sets_and_breaks_left_edge_ties_by_id() {
        let inst = rectangles_with_qty(2);
        let mut sol = Solution::default();
        for (set_id, ty, right) in [(7, 6., 34.), (2, 0., 22.)] {
            for mut p in row(2, 0., right).placements {
                p.set_id = set_id;
                p.ty = ty;
                sol.placements.push(p);
            }
        }
        let sets = tail_sets(&inst, &sol);
        let cut = split_tail(&inst, &sets, 1).unwrap();
        assert!((cut.region_start - 23.01).abs() < 1e-9);
        assert_eq!(cut.prefix.len(), 1);
        assert_eq!(cut.prefix[0].pieces.placements.len(), 2);
        assert_eq!(cut.prefix[0].pieces.placements[0].set_id, 2);
    }

    #[test]
    fn tail_merge_normalizes_strip_and_offsets_ids() {
        let inst = rectangles();
        let sets = tail_sets(&inst, &tail_incumbent());
        let cut = split_tail(&inst, &sets, 1).unwrap();
        for offset in [0., 100.] {
            let mut strip = rotated(2);
            strip.length += offset;
            for p in &mut strip.placements {
                p.tx += offset;
            }
            let (width, merged) = cut.merge(&inst, strip);
            assert!((width - 11.01).abs() < 1e-9);
            let merged = merged.unwrap();
            for (p, id, left, right) in [
                (&merged.placements[2], 3, 23.01, 28.01),
                (&merged.placements[3], 4, 29.02, 34.02),
            ] {
                assert_eq!(p.set_id, id);
                let b = bounds(&inst, p);
                assert!((p.tx + b.lo[0] - left).abs() < 1e-9);
                assert!((p.tx + b.hi[0] - right).abs() < 1e-9);
            }
            assert_eq!(checked(&inst, merged).unwrap().0, 4);
        }
    }

    #[test]
    fn invalid_stall_secs_and_reach_until_are_errors_even_when_disabled() {
        for stall_secs in [-1., f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let opts = Options {
                stall_secs,
                ..Default::default()
            };
            assert!(
                solve(&rectangles(), &opts)
                    .unwrap_err()
                    .contains("stall-secs")
            );
        }
        for until in [-1., 0., 11., f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let opts = Options {
                deadline: 10.,
                reach_until: Some(until),
                ..Default::default()
            };
            assert!(
                solve(&rectangles(), &opts)
                    .unwrap_err()
                    .contains("reach-until")
            );
        }
    }

    #[test]
    fn reach_round_obeys_both_reserves_and_the_three_second_minimum() {
        for (until, stop, expected) in [
            (Some(10.), 20., Some(9.5)),
            (Some(3.2), 20., None),
            (None, 20., Some(15.)),
            (None, 5., None),
            (None, 6., Some(3.)),
            (Some(14.), 12., Some(9.)),
            (Some(3.5), 20., Some(3.)),
        ] {
            assert_eq!(reach_round_secs(15., until, stop), expected);
        }
    }

    #[test]
    fn reach_until_counts_time_before_run() {
        static JOBS: AtomicUsize = AtomicUsize::new(0);
        let opts = Options {
            reach_until: Some(10.),
            reach_gate: 1.,
            ..reach_options()
        };
        let start = Instant::now() - Duration::from_secs(7);
        run(&rectangles(), &opts, start, |_, job| {
            JOBS.fetch_add(1, Ordering::Relaxed);
            Ok(rotated(job.n_sets))
        })
        .unwrap();
        assert_eq!(JOBS.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn reach_dispatch_rechecks_the_remaining_budget() {
        let opts = reach_options();
        let search = double_search(&rectangles(), &opts, |_, job| {
            let mut result = rotated(1);
            result.elapsed_secs = job.explore_secs + job.compress_secs;
            result.last_improve_secs = job.explore_secs;
            Ok(result)
        });
        let mut received = Vec::new();
        for left in [3, 8, 30] {
            let end = Instant::now() + Duration::from_secs(left);
            search
                .batch(
                    1,
                    false,
                    Some((end, 12.)),
                    |_| StripJob::default(),
                    |_, strip| {
                        received.push((strip.elapsed_secs, strip.last_improve_secs));
                        Ok(())
                    },
                )
                .unwrap();
        }
        assert_eq!(received.len(), 2);
        assert!((3.0..=7.5).contains(&received[0].0));
        assert_eq!(received[1].0, 12.);
        for (total, explore) in received {
            assert!((explore / total - 0.8).abs() < 1e-9);
        }
    }

    #[test]
    fn invalid_reach_secs_are_errors() {
        for reach_secs in [-1., f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let opts = Options {
                reach_secs,
                ..Default::default()
            };
            let err = solve(&rectangles(), &opts).unwrap_err();
            assert!(err.starts_with("invalid time:"), "{err}");
        }
    }

    #[test]
    fn invalid_reach_gates_are_errors_even_when_disabled() {
        for reach_gate in [0., -0.1, 1.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let opts = Options {
                reach_gate,
                ..Default::default()
            };
            assert_eq!(
                solve(&rectangles(), &opts).unwrap_err(),
                "reach-gate must be in (0, 1]"
            );
        }
    }

    #[test]
    fn reach_shortfall_uses_the_right_edge_and_current_count() {
        let mut inst = rectangles();
        inst.l = 6000.;
        for (n, right, expected, pass) in [
            (15, 5644., 21.2667, true),
            (18, 5987., 320.6111, false),
            (9, 5500., 112.1111, true),
        ] {
            let sol = Solution {
                placements: row(n, 20., right).placements,
            };
            let (short, used) = reach_shortfall(&inst, &sol, n as usize).unwrap();
            assert!((used - right).abs() < 1e-9);
            // The worked examples use a 1 mm gap. The engine adds a safety margin.
            let at_one_mm = short - (StripJob::default().min_sep - 1.);
            assert!((at_one_mm - expected).abs() < 1e-3, "{at_one_mm}");
            assert_eq!(short <= Options::default().reach_gate * used, pass);
        }
        assert_eq!(reach_shortfall(&inst, &tail_incumbent(), 0), None);
        assert_eq!(reach_shortfall(&inst, &Solution::default(), 1), None);
    }

    fn reach_options() -> Options {
        Options {
            strategy: Strategy::B,
            threads: 1,
            max_k: 1,
            reach_secs: 4.,
            ..Default::default()
        }
    }

    #[test]
    fn reach_far_incumbent_skips_all_jobs() {
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        let out = run(&rectangles(), &reach_options(), Instant::now(), |_, job| {
            if job.warm_start.is_some() {
                CALLS.fetch_add(1, Ordering::Relaxed);
            }
            Ok(rotated(job.n_sets))
        })
        .unwrap();
        assert_eq!(CALLS.load(Ordering::Relaxed), 0);
        assert_eq!((out.b_n, out.final_n), (7, 7));
        assert!(!out.trace.iter().any(|e| e.phase == "reach"));
        assert_eq!(out.trace.last().unwrap().phase, "reach_end");
    }

    #[test]
    fn reach_retiles_narrower_cells_and_rechecks_the_gate_after_a_win() {
        static JOBS: Mutex<Vec<StripJob>> = Mutex::new(Vec::new());
        let mut inst = rectangles();
        inst.l = 53.9; // Four horizontal sets leave a shortfall under 1 mm.
        let opts = Options {
            pitch: false,
            cell_angles: Angles::Discrete(vec![0., 90.]),
            lane_workers: 3,
            stall_secs: 2.,
            ..reach_options()
        };
        let out = run(&inst, &opts, Instant::now(), |_, job| {
            JOBS.lock().unwrap().push(job.clone());
            if job.warm_start.is_none() {
                Ok(row(1, 0., 10.))
            } else {
                let mut strip = rotated(1);
                strip.placements[0].tx += 100.;
                strip.length = 105.;
                Ok(strip)
            }
        })
        .unwrap();
        assert_eq!((out.b_n, out.final_n), (4, 9));
        assert!(out.trace.iter().any(|e| (e.phase, e.n) == ("reach", 9)));
        let jobs = JOBS.lock().unwrap();
        assert_eq!(jobs.len(), 2);
        let job = &jobs[1];
        assert_eq!((job.n_sets, job.seed, job.workers), (1, 5100, 3));
        assert!(jobs.iter().all(|job| job.stall_secs == opts.stall_secs));
        assert_eq!(job.warm_start.as_ref().unwrap()[0].theta, 0.);
        assert_eq!(job.angles, opts.cell_angles);
        assert_eq!(job.target_length, None);
        assert!(Arc::ptr_eq(&jobs[0].cancel, &job.cancel));
        assert_eq!(job.explore_secs, 4. * f64::from(DEFAULT_EXPLORE_TIME_RATIO));
        assert_eq!(
            job.compress_secs,
            4. * f64::from(DEFAULT_COMPRESS_TIME_RATIO)
        );
    }

    #[test]
    fn reach_keeps_compressed_cells_across_count_ties_without_rotated_jobs() {
        static JOBS: Mutex<Vec<StripJob>> = Mutex::new(Vec::new());
        let opts = Options {
            tile_unit: TileUnit::Fixed(2),
            reach_gate: 1.,
            ..reach_options()
        };
        let out = run(&rectangles(), &opts, Instant::now(), |_, job| {
            JOBS.lock().unwrap().push(job.clone());
            match job.seed {
                1 => Ok(row(2, 0., 21.01)),
                5100 => {
                    let mut strip = rotated(2);
                    strip.placements[1].tx = 19.;
                    Ok(strip)
                }
                _ => Ok(rotated(2)),
            }
        })
        .unwrap();
        let jobs = JOBS.lock().unwrap();
        let seeds: Vec<_> = jobs.iter().map(|j| j.seed).collect();
        assert_eq!(seeds, [1, 5100, 5200, 5300]);
        assert!(jobs.iter().all(|j| j.n_sets == 2));
        assert_eq!(jobs[2].warm_start.as_ref().unwrap()[1].tx, 19.);
        assert_eq!((out.b_n, out.final_n), (4, 6));
    }

    #[test]
    fn reach_equal_and_wider_cells_stop_after_one_round() {
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        let opts = Options {
            max_k: 2,
            reach_gate: 1.,
            ..reach_options()
        };
        let out = run(&rectangles(), &opts, Instant::now(), |_, job| {
            if job.warm_start.is_some() {
                CALLS.fetch_add(1, Ordering::Relaxed);
                if job.n_sets == 2 {
                    return Ok(row(2, 0., 30.));
                }
            }
            Ok(rotated(job.n_sets))
        })
        .unwrap();
        assert_eq!(CALLS.load(Ordering::Relaxed), opts.max_k);
        assert_eq!((out.b_n, out.final_n), (7, 7));
        assert!(!out.trace.iter().any(|e| e.phase == "reach"));
    }

    #[test]
    fn reach_rejects_narrower_region_with_wrong_set_count() {
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        let opts = Options {
            tile_unit: TileUnit::Fixed(2),
            reach_gate: 1.,
            ..reach_options()
        };
        let out = run(&rectangles(), &opts, Instant::now(), |_, job| {
            if job.warm_start.is_some() {
                CALLS.fetch_add(1, Ordering::Relaxed);
                Ok(rotated(1))
            } else {
                Ok(row(2, 0., 21.01))
            }
        })
        .unwrap();
        assert_eq!(CALLS.load(Ordering::Relaxed), 1);
        assert_eq!((out.b_n, out.final_n), (4, 4));
        assert!(!out.trace.iter().any(|e| e.phase == "reach"));
    }

    #[test]
    fn reach_skips_zero_budget_strategy_a_and_stopped_search() {
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        for (strategy, reach_secs, deadline) in [
            (Strategy::Ab, 0., 20.),
            (Strategy::A, 4., 20.),
            (Strategy::B, 4., 0.),
        ] {
            let opts = Options {
                strategy,
                reach_secs,
                deadline,
                race_secs: Some(0.),
                reach_gate: 1.,
                ..reach_options()
            };
            let out = run(&rectangles(), &opts, Instant::now(), |_, job| {
                if job.warm_start.is_some() {
                    CALLS.fetch_add(1, Ordering::Relaxed);
                }
                Ok(rotated(job.n_sets))
            })
            .unwrap();
            assert_eq!(CALLS.load(Ordering::Relaxed), 0);
            assert!(!out.trace.iter().any(|e| e.phase.starts_with("reach")));
        }
    }

    #[test]
    fn reach_skips_empty_pool_and_reserves_three_seconds() {
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        let inst = rectangles();
        let opts = Options {
            reach_gate: 1.,
            progress: Some(Arc::new(Mutex::new(Progress::default()))),
            ..reach_options()
        };
        let best = BestStore::new(Instant::now(), 3, tail_incumbent());
        let mut search = double_search(&inst, &opts, |_, job| {
            CALLS.fetch_add(1, Ordering::Relaxed);
            Ok(rotated(job.n_sets))
        });
        search.reach(&best).unwrap();
        let mut cells = Cells::default();
        cells.add(&inst, 3, tail_incumbent());
        search.cells = Arc::new(cells);
        search.stop = Instant::now() + Duration::from_millis(5900);
        search.reach(&best).unwrap();
        assert_eq!(CALLS.load(Ordering::Relaxed), 0);
        assert_eq!(opts.progress.as_ref().unwrap().lock().unwrap().phase, "");
        assert_eq!(best.0.lock().unwrap().n, 3);
    }

    #[test]
    fn reach_drains_lanes_before_reusing_cells_and_preserves_the_pitch_cache() {
        static FINISHED: Mutex<Vec<u64>> = Mutex::new(Vec::new());
        let inst = rectangles();
        let opts = Options {
            threads: 3,
            lane_workers: 1,
            max_k: 2,
            reach_gate: 1.,
            progress: Some(Arc::new(Mutex::new(Progress::default()))),
            ..reach_options()
        };
        let mut search = double_search(&inst, &opts, |_, job| {
            if job.warm_start.is_none() {
                return Ok(row(job.n_sets, 0., 21.01));
            }
            if job.seed == 5101 {
                thread::sleep(Duration::from_millis(20));
            }
            FINISHED.lock().unwrap().push(job.seed);
            Ok(rotated(job.n_sets))
        });
        let (n, sol) = search.cells().unwrap().unwrap();
        let best = BestStore::new(Instant::now(), n, sol);
        let weights = search.cells.weights.clone();
        let pitches = search.cells.pitches.clone();
        search.reach(&best).unwrap();
        let mut finished = FINISHED.lock().unwrap();
        assert_eq!(finished.len(), 4);
        finished[..2].sort_unstable();
        finished[2..].sort_unstable();
        assert_eq!(*finished, [5100, 5101, 5200, 5201]);
        assert_eq!(search.cells.weights, weights);
        assert_eq!(search.cells.pitches, pitches);
        assert_eq!(best.0.lock().unwrap().n, 7);
        let progress = opts.progress.as_ref().unwrap().lock().unwrap();
        assert_eq!((progress.phase, progress.best_n), ("reach", 7));
    }

    #[test]
    fn reach_runs_between_shrink_and_tail_before_race() {
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        let opts = Options {
            strategy: Strategy::Ab,
            shrink: true,
            reach_gate: 1.,
            tail_secs: 1.,
            race_secs: Some(1.),
            ..reach_options()
        };
        let out = run(&rectangles(), &opts, Instant::now(), |_, job| {
            if job.seed == 5100 {
                CALLS.fetch_add(1, Ordering::Relaxed);
            }
            if job.target_length.is_some() {
                return Err("miss".into());
            }
            Ok(rotated(job.n_sets))
        })
        .unwrap();
        assert_eq!(CALLS.load(Ordering::Relaxed), 1);
        let phases: Vec<_> = out.trace.iter().map(|e| e.phase).collect();
        assert!(phases.ends_with(&["shrink_end", "reach_end", "tail_end", "race_end"]));
    }

    fn tail_run(engine: Engine) -> Best {
        let inst = rectangles();
        let opts = Options {
            threads: 1,
            tail_secs: 2.,
            ..Default::default()
        };
        let best = BestStore::new(Instant::now(), 3, tail_incumbent());
        let search = double_search(&inst, &opts, engine);
        search
            .tail(&best, Duration::from_secs_f64(opts.tail_secs))
            .unwrap();
        best.0.into_inner().unwrap()
    }

    #[test]
    fn tail_repeats_with_the_checked_winner_until_a_miss() {
        static JOBS: Mutex<Vec<StripJob>> = Mutex::new(Vec::new());
        let best = tail_run(|_, job| {
            JOBS.lock().unwrap().push(job.clone());
            Ok(rotated(job.n_sets))
        });
        let jobs = JOBS.lock().unwrap();
        assert_eq!(jobs.len(), 3);
        for (i, target) in [20.99, 14.98, 8.97].into_iter().enumerate() {
            assert_eq!((jobs[i].n_sets, jobs[i].seed), (2, 7000 + i as u64 * 1000));
            assert!((jobs[i].target_length.unwrap() - target).abs() < 1e-9);
            assert!(jobs[i].explore_secs > 0. && jobs[i].explore_secs <= 2.);
        }
        assert_eq!(best.n, 5);
        let inst = rectangles();
        let report = validate(&inst, &emit(&inst, &best.solution), Mode::Strict).unwrap();
        assert_eq!((report.n_valid, report.ne), (5, 0));
        let trace: Vec<_> = best.trace.iter().map(|e| (e.phase, e.n)).collect();
        assert_eq!(
            trace,
            [("shelf", 3), ("tail", 4), ("tail", 5), ("tail_end", 5)]
        );
    }

    #[test]
    fn tail_drains_cancelled_lanes_before_rebuilding_the_cuts() {
        static DRAINED: AtomicBool = AtomicBool::new(false);
        static JOBS: Mutex<Vec<StripJob>> = Mutex::new(Vec::new());
        let inst = rectangles();
        let opts = Options {
            threads: 7,
            lane_workers: 3,
            cell_angles: Angles::Discrete(vec![90.]),
            tail_secs: 90.,
            ..Default::default()
        };
        let search = double_search(&inst, &opts, |_, job| {
            if job.seed >= 8000
                && (!DRAINED.load(Ordering::Acquire) || job.cancel.load(Ordering::Acquire))
            {
                return Err("started before drain or reused cancellation".into());
            }
            JOBS.lock().unwrap().push(job.clone());
            if job.seed == 7001 {
                let start = Instant::now();
                while !job.cancel.load(Ordering::Acquire)
                    && start.elapsed() < Duration::from_secs(2)
                {
                    thread::sleep(Duration::from_millis(1));
                }
                DRAINED.store(job.cancel.load(Ordering::Acquire), Ordering::Release);
            }
            if job.seed < 8000 {
                Ok(rotated(job.n_sets))
            } else {
                Ok(row(job.n_sets, 0., 50.))
            }
        });
        let best = BestStore::new(Instant::now(), 3, tail_incumbent());
        search
            .tail(&best, Duration::from_secs_f64(opts.tail_secs))
            .unwrap();
        assert_eq!(best.0.lock().unwrap().n, 4);
        let mut jobs = JOBS.lock().unwrap();
        jobs.sort_by_key(|j| j.seed);
        assert_eq!(jobs.len(), 4);
        for (job, (seed, n)) in jobs
            .iter()
            .zip([(7000, 2), (7001, 3), (8000, 2), (8001, 3)])
        {
            assert_eq!((job.seed, job.n_sets), (seed, n));
            assert_eq!(job.angles, opts.cell_angles);
            assert_eq!(job.workers, opts.lane_workers);
            assert!(job.warm_start.is_none());
            assert_eq!(job.compress_secs, 0.);
            assert!(job.explore_secs > 0. && job.explore_secs <= 60.);
        }
        assert!((jobs[3].target_length.unwrap() - 20.99).abs() < 1e-9);
    }

    #[test]
    fn tail_runs_between_shrink_and_race() {
        static TARGETS: AtomicUsize = AtomicUsize::new(0);
        let opts = Options {
            threads: 1,
            max_k: 1,
            shrink: true,
            tail_secs: 1.,
            race_secs: Some(1.),
            ..Default::default()
        };
        let out = run(&rectangles(), &opts, Instant::now(), |inst, job| {
            if job.target_length.is_none() {
                return Ok(rotated(job.n_sets));
            }
            if job.target_length.unwrap() < inst.l {
                TARGETS.fetch_add(1, Ordering::Relaxed);
            }
            Ok(row(job.n_sets, 0., 50.))
        })
        .unwrap();
        assert_eq!(TARGETS.load(Ordering::Relaxed), 1);
        let phases: Vec<_> = out.trace.iter().map(|e| e.phase).collect();
        assert!(phases.ends_with(&["shrink_end", "tail_end", "race_end"]));
    }

    #[test]
    fn tail_rejects_excess_width_even_with_a_short_reported_length() {
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        fn wide(n: u32, target: f64) -> StripResult {
            let mut strip = row(n, 0., target + 1.);
            strip.length = 1.;
            strip
        }
        let inst = rectangles();
        let sets = tail_sets(&inst, &tail_incumbent());
        let cut = split_tail(&inst, &sets, 1).unwrap();
        assert!(cut.merge(&inst, wide(2, cut.target)).1.is_none());
        let best = tail_run(|_, job| {
            CALLS.fetch_add(1, Ordering::Relaxed);
            Ok(wide(job.n_sets, job.target_length.unwrap()))
        });
        assert_eq!(CALLS.load(Ordering::Relaxed), 1);
        assert_eq!(best.n, 3);
        assert_eq!(best.trace.last().unwrap().phase, "tail_end");
        assert_eq!(best.solution.placements[2].tx, 24.);
    }

    #[test]
    fn tail_repair_losing_sets_preserves_the_incumbent() {
        fn invalid(n: u32) -> StripResult {
            let mut strip = rotated(n);
            for p in &mut strip.placements {
                p.ty = -2.;
            }
            strip
        }
        let inst = rectangles();
        let sets = tail_sets(&inst, &tail_incumbent());
        let cut = split_tail(&inst, &sets, 1).unwrap();
        let (_, merged) = cut.merge(&inst, invalid(2));
        assert_eq!(checked(&inst, merged.unwrap()).unwrap().0, 2);
        let best = tail_run(|_, job| Ok(invalid(job.n_sets)));
        assert_eq!(best.n, 3);
        assert_eq!(best.solution.placements[2].tx, 24.);
        assert_eq!(best.trace.last().unwrap().phase, "tail_end");
    }

    #[test]
    fn tail_skips_zero_budget_strategy_a_and_stopped_search() {
        static TARGETS: AtomicUsize = AtomicUsize::new(0);
        for (strategy, tail_secs, deadline) in [
            (Strategy::Ab, 0., 5.),
            (Strategy::A, 1., 5.),
            (Strategy::B, 1., 0.),
        ] {
            let opts = Options {
                strategy,
                tail_secs,
                deadline,
                race_secs: Some(0.),
                max_k: 1,
                ..Default::default()
            };
            let out = run(&rectangles(), &opts, Instant::now(), |_, job| {
                if job.target_length.is_some() {
                    TARGETS.fetch_add(1, Ordering::Relaxed);
                }
                Ok(rotated(job.n_sets))
            })
            .unwrap();
            assert_eq!(TARGETS.load(Ordering::Relaxed), 0);
            assert!(!out.trace.iter().any(|e| e.phase == "tail_end"));
        }
    }

    #[test]
    fn invalid_tail_secs_are_errors() {
        for tail_secs in [-1., f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let opts = Options {
                tail_secs,
                ..Default::default()
            };
            let err = solve(&rectangles(), &opts).unwrap_err();
            assert!(err.starts_with("invalid time"), "{err}");
        }
    }

    #[test]
    fn invalid_lattice_secs_are_errors() {
        for lattice_secs in [-1., f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let opts = Options {
                lattice_secs,
                ..Default::default()
            };
            let err = solve(&rectangles(), &opts).unwrap_err();
            assert!(err.starts_with("invalid time"), "{err}");
        }
    }

    #[test]
    fn lattice_preserves_the_checked_incumbent_or_improves_it() {
        let inst = rectangles();
        let mut opts = Options {
            deadline: 4.,
            strategy: Strategy::B,
            threads: 1,
            max_k: 1,
            cell_secs: 0.,
            ..Default::default()
        };
        let baseline = solve(&inst, &opts).unwrap();
        assert!(!baseline.trace.iter().any(|e| e.phase == "lattice_end"));
        opts.lattice_secs = 0.5;
        let out = solve(&inst, &opts).unwrap();
        assert_eq!(out.trace.last().unwrap().phase, "lattice_end");
        assert!(out.final_n >= baseline.final_n);
        assert_eq!(checked(&inst, out.solution).unwrap().0, out.final_n);
    }

    #[test]
    fn lattice_repeats_after_a_checked_win() {
        // Above the big-area threshold, two squares fit in a single row.
        let inst = parse_instance(
            r#"{"L":310,"W":155,"pieces":[
            {"id":"p","quantity":1,"vertices":[[0,0],[150,0],[150,150],[0,150]]}
        ]}"#,
        )
        .unwrap();
        let opts = Options {
            threads: 1,
            ..Default::default()
        };
        let best = BestStore::new(Instant::now(), 0, Solution::default());
        double_search(&inst, &opts, solve_strip)
            .lattice(&best, Duration::from_secs(3))
            .unwrap();
        let best = best.0.into_inner().unwrap();
        let trace: Vec<_> = best.trace.iter().map(|e| (e.phase, e.n)).collect();
        assert_eq!(
            trace,
            [
                ("shelf", 0),
                ("lattice", 1),
                ("lattice", 2),
                ("lattice_end", 2)
            ]
        );
        assert_eq!(checked(&inst, best.solution).unwrap().0, 2);
    }

    #[test]
    fn lattice_budget_is_bounded_by_the_solve_deadline() {
        let inst = rectangles();
        let opts = Options {
            deadline: 1.,
            strategy: Strategy::B,
            threads: 1,
            max_k: 1,
            cell_secs: 0.,
            lattice_secs: 30.,
            ..Default::default()
        };
        let start = Instant::now();
        let out = solve(&inst, &opts).unwrap();
        assert!(start.elapsed() < Duration::from_secs_f64(opts.deadline + 1.));
        assert_eq!(out.trace.last().unwrap().phase, "lattice_end");
    }

    fn weave_fixture() -> Instance {
        // Seven 290 mm boxes + six 1.01 mm gaps use 2036.06 mm. Eight need
        // 2327.07. At a 45 degree join, 1.01 mm normal clearance costs
        // sqrt(2)*1.01 horizontally. Eight interlocked pieces need only
        // 290 + 7*251.43 = 2050.01 mm. floor((2085-60)/251.43) = 8.
        parse_instance(
            r#"{"L":2085,"W":40.1,"pieces":[{"id":"p","quantity":1,
            "vertices":[[0,0],[250,0],[290,40],[40,40]]}]}"#,
        )
        .unwrap()
    }

    fn period_options() -> Options {
        Options {
            strategy: Strategy::B,
            max_k: 1,
            pitch: false,
            cell_secs: 0.15,
            threads: 2,
            lane_workers: 1,
            period_secs: 4.,
            period_ends_secs: 2.,
            ..Default::default()
        }
    }

    #[test]
    fn period_beats_boxed_tiles() {
        for (name, inst) in [
            ("weave_fixture", weave_fixture()),
            ("triangle_and_l", period::triangle_and_l()),
        ] {
            let out = solve(&inst, &period_options()).unwrap();
            eprintln!("{name}: {}", format_trace(&out.trace));
            let at = |phase| out.trace.iter().find(|e| e.phase == phase).unwrap().n;
            let (before, after) = (at("cells_end"), at("period_end"));
            assert!(after >= before);
            assert_eq!(after, out.final_n);
            if name == "weave_fixture" {
                assert_eq!((before, after), (7, 8));
            }
            if after > before {
                assert_eq!(at("period"), after);
            }
            let report = validate(&inst, &emit(&inst, &out.solution), Mode::Strict).unwrap();
            assert_eq!((report.ne, report.n_valid), (0, after));
        }
    }

    #[test]
    fn period_free_split_wins_a_checked_set() {
        let inst = weave_fixture();
        let mut opts = period_options();
        opts.free_split = Some(FreeSplit {
            cells: opts.cell_secs,
            cell: opts.period_secs,
            ends: opts.period_ends_secs,
            squeeze: opts.squeeze_secs,
        });
        opts.squeeze_secs = 10.;
        assert_eq!(opts.period_schedule(&inst).max_k, 1);
        let out = solve(&inst, &opts).unwrap();
        let at = |phase| out.trace.iter().find(|e| e.phase == phase).unwrap().n;
        assert_eq!((at("cells_end"), at("period"), at("period_end")), (7, 8, 8));
        assert_eq!(out.final_n, 8);
        assert!(!out.trace.iter().any(|e| e.phase == "squeeze_end"));
        let report = validate(&inst, &emit(&inst, &out.solution), Mode::Strict).unwrap();
        assert_eq!((report.ne, report.n_valid), (0, 8));
    }

    #[test]
    fn period_limited_weave_keeps_the_original_split() {
        let mut inst = weave_fixture();
        inst.set_rotation(0, crate::types::Rot::List(vec![0., 180.]));
        assert!(period::serves(&inst));
        for secs in [45., 110., 220., 290.] {
            let raw = Options::timed(secs).unwrap();
            let o = raw.period_schedule(&inst);
            assert_eq!(o.cell_budget, raw.period_cell_budget);
            assert_eq!(o.period_cell_budget, raw.period_cell_budget);
            assert_eq!(o.period_secs, raw.period_secs);
            assert_eq!(o.period_ends_secs, raw.period_ends_secs);
            assert_eq!(o.squeeze_secs, raw.squeeze_secs);
            assert_eq!((o.max_k, o.double), (raw.max_k, raw.period_double));
        }
    }

    #[test]
    fn period_winner_refuses_invalid_or_missing_sets() {
        let inst = rectangles();
        let good = rotated(3).placements;
        let win = |placements, m| period_winner(&inst, Solution { placements }, m);
        assert_eq!(win(good.clone(), 3).unwrap().0, 3);
        assert!(win(good.clone(), 4).is_none());
        // The third piece leaves the sheet, lies on the second, or misses the gap.
        for tx in [44.5, good[1].tx, good[1].tx + 5.9] {
            let mut bad = good.clone();
            bad[2].tx = tx;
            assert!(win(bad, 3).is_none(), "tx {tx}");
        }
    }

    #[test]
    fn period_options_and_presets() {
        use clap::Parser;
        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            opts: Options,
        }
        let cli = Cli::try_parse_from(["solve", "--period-secs", "4", "--period-ends-secs", "2"])
            .unwrap();
        assert_eq!((cli.opts.period_secs, cli.opts.period_ends_secs), (4., 2.));
        let o = Options::default();
        assert_eq!((o.period_secs, o.period_ends_secs), (0., 12.));
        assert_eq!((o.period_cell_budget, o.period_double), (None, 0));
        for (secs, tiles, cell, ends, levels) in [
            (22.5, 4.5, 9., 3., 0),
            (45., 9., 18., 6., 0),
            (77.5, 14.5, 41., 9., 0),
            (110., 20., 64., 12., 0),
            (200., 40., 112., 16., 0),
            (290., 60., 160., 20., 2),
            (300., 60., 160., 20., 2),
        ] {
            let o = Options::timed(secs).unwrap();
            assert_eq!((o.period_secs, o.period_ends_secs), (cell, ends));
            assert_eq!(
                (o.period_cell_budget, o.period_double),
                (Some(tiles), levels)
            );
        }
        for (secs, k, levels) in [(219.99, 2, 0), (220., 4, 2)] {
            let o = Options::timed(secs).unwrap();
            assert_eq!((o.max_k, o.period_double), (k, levels));
        }
        for secs in [45., 110.] {
            let a = Options::timed(secs - 0.01).unwrap();
            let b = Options::timed(secs + 0.01).unwrap();
            assert!((a.period_cell_budget.unwrap() - b.period_cell_budget.unwrap()).abs() < 0.1);
            assert!((a.period_secs - b.period_secs).abs() < 0.1);
            assert!((a.period_ends_secs - b.period_ends_secs).abs() < 0.1);
        }
        for v in [-1., f64::NAN, f64::INFINITY, 0.] {
            let mut opts = period_options();
            if v != 0. {
                opts.period_secs = v;
                assert!(
                    solve(&weave_fixture(), &opts)
                        .unwrap_err()
                        .contains("period-secs")
                );
            }
            opts.period_secs = 0.;
            opts.period_ends_secs = v;
            assert!(
                solve(&weave_fixture(), &opts)
                    .unwrap_err()
                    .contains("period-ends-secs")
            );
        }
    }

    #[test]
    fn period_presets_leave_time_for_search() {
        for secs in [10., 45., 77.5, 110., 150., 220., 290., 300.] {
            let o = Options::timed(secs).unwrap();
            let reserved = o.period_cell_budget.unwrap()
                + o.period_double as f64 * o.double_secs
                + o.period_ends_secs
                + o.squeeze_secs
                + 3.5;
            if secs == 10. {
                // With two seconds spent on tiles the scaled search can skip for no-time.
                let inst = rectangles();
                let opts = Options {
                    threads: 2,
                    lane_workers: 1,
                    ..o
                };
                let mut search = double_search(&inst, &opts, solve_strip);
                let start = Instant::now();
                search.stop = cutoffs(start, Duration::from_secs(10)).unwrap().0;
                assert_eq!(
                    search
                        .period_budget(7, inst.n_max(), start + Duration::from_secs(2))
                        .unwrap_err(),
                    "no-time"
                );
                let out = solve(&inst, &opts).unwrap();
                assert!(start.elapsed() <= Duration::from_secs(10));
                assert!(out.b_n > 0 && out.final_n >= out.b_n);
                let report = validate(&inst, &emit(&inst, &out.solution), Mode::Strict).unwrap();
                assert_eq!((report.ne, report.n_valid), (0, out.final_n));
            } else {
                assert!(reserved + o.period_secs.min(3.) <= secs, "{secs}");
            }
        }
    }

    #[test]
    fn period_free_presets_fit_and_blend() {
        let inst = weave_fixture();
        assert_eq!(Options::default().free_split, None);
        for (secs, cells, cell, ends, squeeze) in [
            (22.5, 2.5, 11., 3.5, 3.5),
            (45., 5., 22., 7., 7.),
            (77.5, 6.5, 48., 10.5, 8.5),
            (110., 8., 74., 14., 10.),
            (200., 9., 149.5, 22., 12.5),
            (290., 10., 225., 30., 15.),
            (300., 10., 225., 30., 15.),
        ] {
            let raw = Options::timed(secs).unwrap();
            assert_eq!(
                raw.free_split,
                Some(FreeSplit {
                    cells,
                    cell,
                    ends,
                    squeeze
                })
            );
        }
        for secs in [45., 77.5, 110., 150., 200., 290., 300.] {
            let raw = Options::timed(secs).unwrap();
            let split = raw.free_split.unwrap();
            let o = raw.period_schedule(&inst);
            assert_eq!(o.cell_budget, Some(split.cells));
            assert_eq!(o.period_cell_budget, o.cell_budget);
            assert_eq!(
                (o.period_secs, o.period_ends_secs),
                (split.cell, split.ends)
            );
            assert_eq!(o.squeeze_secs, split.squeeze);
            assert_eq!((o.max_k, o.double), (2, 0));
            let total =
                o.cell_budget.unwrap() + o.period_secs + o.period_ends_secs + o.squeeze_secs;
            assert!(total + 3.5 <= secs, "{secs}");
        }
        for secs in [45., 110.] {
            let a = Options::timed(secs - 0.01).unwrap().free_split.unwrap();
            let b = Options::timed(secs + 0.01).unwrap().free_split.unwrap();
            assert!((a.cells - b.cells).abs() < 0.1);
            assert!((a.cell - b.cell).abs() < 0.1);
            assert!((a.ends - b.ends).abs() < 0.1);
            assert!((a.squeeze - b.squeeze).abs() < 0.1);
        }
    }

    #[test]
    fn period_short_free_presets_reserve_effective_squeeze() {
        let inst = weave_fixture();
        for secs in [10., 19.99] {
            let raw = Options::timed(secs).unwrap();
            assert_eq!(raw.free_split, None);
            let o = raw.period_schedule(&inst);
            assert_eq!(o.cell_budget, raw.period_cell_budget);
            assert_eq!(
                (o.period_secs, o.period_ends_secs),
                (raw.period_secs, raw.period_ends_secs)
            );
            assert_eq!(
                (o.squeeze_secs, o.double),
                (raw.squeeze_secs, raw.period_double)
            );
        }
        for secs in [20., 22.5] {
            let raw = Options::timed(secs).unwrap();
            let cells = raw.free_split.unwrap().cells;
            let o = raw.period_schedule(&inst);
            assert_ne!(o.squeeze_secs, raw.squeeze_secs);
            let mut search = double_search(&inst, &o, solve_strip);
            let start = Instant::now();
            search.stop = cutoffs(start, Duration::from_secs_f64(o.deadline))
                .unwrap()
                .0;
            let at = start + Duration::from_secs_f64(cells);
            let b = search.period_budget(7, inst.n_max(), at).unwrap();
            if secs == 22.5 {
                assert!((b.cell_s - 9.862069).abs() < 1e-6);
                assert!((b.cap_s - 3.137931).abs() < 1e-6);
            }
            let used = Duration::from_secs_f64(b.cell_s + b.cap_s + o.squeeze_secs);
            assert!(used + PERIOD_CERT <= search.stop - at);
        }
    }

    #[test]
    fn period_validates_raw_squeeze_and_free_split_durations() {
        let mut opts = Options {
            deadline: 0.,
            ..Options::contest()
        };
        let inst = weave_fixture();
        let valid = opts.free_split.unwrap();
        opts.squeeze_secs = f64::NAN;
        assert!(solve(&inst, &opts).unwrap_err().contains("invalid time"));
        opts.squeeze_secs = 0.;
        for split in [
            FreeSplit { cells: 0., ..valid },
            FreeSplit { cell: -1., ..valid },
            FreeSplit { ends: 0., ..valid },
            FreeSplit {
                cells: f64::MAX,
                ..valid
            },
            FreeSplit {
                cell: f64::NAN,
                ..valid
            },
            FreeSplit {
                ends: f64::INFINITY,
                ..valid
            },
            FreeSplit {
                squeeze: -1.,
                ..valid
            },
        ] {
            opts.free_split = Some(split);
            assert!(solve(&inst, &opts).is_err(), "{split:?}");
        }
    }

    #[test]
    fn period_contest_schedule_and_phase_order() {
        let mut inst = rectangles();
        let contest = Options::contest();
        let eligible = contest.period_schedule(&inst);
        assert_eq!((eligible.cell_budget, eligible.double), (Some(8.), 0));
        let mut limited = inst.clone();
        limited.set_rotation(0, crate::types::Rot::List(vec![0., 180.]));
        assert!(period::serves(&limited));
        let served = contest.period_schedule(&limited);
        assert_eq!((served.cell_budget, served.double), (Some(20.), 0));
        let opts = Options {
            threads: 2,
            lane_workers: 1,
            deadline: 8.,
            free_split: None,
            period_cell_budget: Some(0.3),
            period_secs: 0.5,
            period_ends_secs: 0.2,
            squeeze_secs: 0.2,
            ..Options::contest()
        };
        let out = solve(&inst, &opts).unwrap();
        let markers: Vec<_> = out
            .trace
            .iter()
            .map(|e| e.phase)
            .filter(|p| *p == "shelf" || p.ends_with("_end"))
            .collect();
        assert_eq!(markers, ["shelf", "cells_end", "period_end", "squeeze_end"]);

        inst.set_rotation(0, crate::types::Rot::Range { min: 0., max: 180. });
        assert!(!period::serves(&inst));
        let fallback = contest.period_schedule(&inst);
        assert_eq!((fallback.cell_budget, fallback.double), (Some(86.), 2));
        assert_eq!(fallback.period_secs, 0.);
    }

    #[test]
    fn fallback_searches_larger_blocks_without_half_turns() {
        use crate::types::Rot;
        let max_k = |rot: Option<Rot>, opts: Options| {
            let mut inst = rectangles();
            if let Some(rot) = rot {
                inst.set_rotation(0, rot);
            }
            opts.period_schedule(&inst).max_k
        };
        let narrow = || Some(Rot::Range { min: -3., max: 3. });
        for secs in [45., 110.] {
            assert_eq!(max_k(narrow(), Options::timed(secs).unwrap()), 4);
            assert_eq!(
                max_k(Some(Rot::List(vec![0.])), Options::timed(secs).unwrap()),
                4
            );
            assert_eq!(max_k(None, Options::timed(secs).unwrap()), 2);
            let off = Options {
                period_secs: 0.,
                ..Options::timed(secs).unwrap()
            };
            assert_eq!(max_k(narrow(), off), 4);
        }
        // Half-turns keep the symmetric lanes, and other settings stay as given.
        assert_eq!(
            max_k(Some(Rot::Range { min: 0., max: 180. }), Options::contest()),
            2
        );
        let plain = Options {
            max_k: 1,
            limited_max_k: None,
            ..Options::contest()
        };
        assert_eq!(max_k(narrow(), plain), 1);
    }

    #[test]
    fn period_schedule_validates_even_when_off() {
        let mut opts = Options {
            threads: 2,
            ..Default::default()
        };
        for v in [0., -1., f64::NAN, f64::INFINITY] {
            opts.period_cell_budget = Some(v);
            assert!(
                solve(&rectangles(), &opts)
                    .unwrap_err()
                    .contains("period-cell-budget")
            );
        }
        opts.period_cell_budget = None;
        opts.period_double = 5;
        assert!(
            solve(&rectangles(), &opts)
                .unwrap_err()
                .contains("period-double")
        );
    }

    #[test]
    fn period_budget_and_double_follow_eligibility() {
        use clap::Parser;
        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            opts: Options,
        }
        static JOBS: Mutex<Vec<(u32, f64)>> = Mutex::new(Vec::new());
        for (enabled, limited, override_budget, ordinary, period, seconds, doubled) in [
            (true, false, true, "1", "0", 7., false),
            (true, false, true, "0", "1", 7., true),
            (true, false, false, "1", "0", 30., true),
            (true, true, true, "1", "0", 30., true),
            (false, false, true, "1", "0", 30., true),
        ] {
            let mut inst = rectangles();
            if limited {
                inst.set_rotation(0, crate::types::Rot::Range { min: 0., max: 180. });
            }
            let mut args = vec![
                "solve",
                "--cell-budget",
                "30",
                "--double",
                ordinary,
                "--period-double",
                period,
            ];
            if override_budget {
                args.extend(["--period-cell-budget", "7"]);
            }
            let opts = Options {
                strategy: Strategy::B,
                threads: 1,
                lane_workers: 1,
                max_k: 1,
                pitch: false,
                period_secs: if enabled { 0.15 } else { 0. },
                period_ends_secs: 0.1,
                ..Cli::try_parse_from(args).unwrap().opts
            };
            let out = run(&inst, &opts, Instant::now(), |_, job| {
                JOBS.lock()
                    .unwrap()
                    .push((job.n_sets, job.explore_secs + job.compress_secs));
                Ok(rotated(job.n_sets))
            })
            .unwrap();
            let jobs = std::mem::take(&mut *JOBS.lock().unwrap());
            assert!((jobs[0].1 - seconds).abs() < 1e-4, "{jobs:?}");
            assert_eq!(jobs.len(), 1 + usize::from(doubled), "{jobs:?}");
            if doubled {
                assert_eq!(jobs[1].0, 2);
            }
            assert_eq!(
                out.trace.iter().any(|e| e.phase == "period_end"),
                enabled && !limited
            );
            let report = validate(&inst, &emit(&inst, &out.solution), Mode::Strict).unwrap();
            assert_eq!((report.ne, report.n_valid), (0, out.final_n));
        }
    }

    #[test]
    fn period_schedule_doubles_only_in_unused_tile_time() {
        static JOBS: Mutex<Vec<u32>> = Mutex::new(Vec::new());
        static WAIT_MS: AtomicUsize = AtomicUsize::new(0);
        for (wait, enabled, doubled) in [(0, true, true), (250, true, false), (0, false, false)] {
            let opts = Options {
                strategy: Strategy::B,
                threads: 1,
                lane_workers: 1,
                max_k: 1,
                pitch: false,
                double: 0,
                double_secs: 0.2,
                cell_budget: Some(0.4),
                period_cell_budget: Some(0.4),
                period_secs: if enabled { 0.15 } else { 0. },
                period_ends_secs: 0.1,
                ..Default::default()
            };
            let inst = rectangles();
            let start = Instant::now();
            WAIT_MS.store(wait, Ordering::Relaxed);
            let out = run(&inst, &opts, start, |_, job| {
                JOBS.lock().unwrap().push(job.n_sets);
                thread::sleep(Duration::from_millis(WAIT_MS.load(Ordering::Relaxed) as u64));
                Ok(rotated(job.n_sets))
            })
            .unwrap();
            let jobs = std::mem::take(&mut *JOBS.lock().unwrap());
            assert_eq!(jobs.len() > 1, doubled, "{jobs:?}");
            let report = validate(&inst, &emit(&inst, &out.solution), Mode::Strict).unwrap();
            assert_eq!((report.ne, report.n_valid), (0, out.final_n));
        }
    }

    #[test]
    fn period_skip_reasons_preserve_the_incumbent() {
        let inst = weave_fixture();
        for reason in ["disabled", "strategy-a", "stopped", "limit", "no-time"] {
            let mut opts = period_options();
            match reason {
                "disabled" => opts.period_secs = 0.,
                "strategy-a" => opts.strategy = Strategy::A,
                "no-time" => opts.squeeze_secs = 58.,
                _ => {}
            }
            let mut search = double_search(&inst, &opts, solve_strip);
            if reason == "stopped" {
                search.cancel.store(true, Ordering::Release);
            }
            let n = if reason == "limit" { inst.n_max() } else { 6 };
            let best = BestStore::new(Instant::now(), n, Solution::default());
            assert_eq!(
                search
                    .period_budget(n, inst.n_max(), Instant::now())
                    .unwrap_err(),
                reason
            );
            search.period(&best);
            let best = best.0.lock().unwrap();
            assert_eq!((best.n, best.trace.len()), (n, 1));
            assert!(search.extra_starts.is_empty());
            assert_eq!(search.live_lanes.count(), 0);
        }
    }

    #[test]
    fn period_scales_both_budgets_and_reserves_certification_and_squeeze() {
        let inst = weave_fixture();
        let mut opts = Options {
            squeeze_secs: 5.,
            period_secs: 12.,
            period_ends_secs: 4.,
            ..period_options()
        };
        let search = double_search(&inst, &opts, solve_strip);
        let budget = search
            .period_budget(7, 8, search.stop - Duration::from_secs(15))
            .unwrap();
        assert_eq!((budget.cell_s, budget.cap_s), (6., 2.));
        opts.period_secs = 1.;
        let search = double_search(&inst, &opts, solve_strip);
        assert!(
            search
                .period_budget(7, 8, search.stop - Duration::from_secs(12))
                .is_ok()
        );
        assert_eq!(
            search
                .period_budget(7, 8, search.stop - Duration::from_secs(11))
                .unwrap_err(),
            "no-time"
        );
    }

    #[test]
    fn period_deadline_and_cancel() {
        let inst = weave_fixture();
        for deadline in [6., 8.] {
            let opts = Options {
                deadline,
                cell_budget: Some(0.3),
                period_secs: 60.,
                ..period_options()
            };
            let start = Instant::now();
            let out = solve(&inst, &opts).unwrap();
            assert!(start.elapsed() <= Duration::from_secs_f64(deadline + 0.25));
            let ran = out.trace.iter().any(|e| e.phase == "period_end");
            let incumbent = out.trace.iter().find(|e| e.phase == "cells_end").unwrap().n;
            assert!(incumbent < inst.n_max());
            if deadline == 6. {
                let mut search = double_search(&inst, &opts, solve_strip);
                let now = Instant::now();
                search.stop = cutoffs(now, Duration::from_secs(6)).unwrap().0;
                assert_eq!(
                    search
                        .period_budget(incumbent, inst.n_max(), now + Duration::from_millis(300))
                        .unwrap_err(),
                    "no-time"
                );
                assert!(!ran);
                assert_eq!(out.final_n, incumbent);
            } else {
                assert!(ran);
                assert!(out.final_n >= incumbent);
            }
            let report = validate(&inst, &emit(&inst, &out.solution), Mode::Strict).unwrap();
            assert_eq!((report.ne, report.n_valid), (0, out.final_n));
        }

        let progress = Arc::new(Mutex::new(Progress::default()));
        let opts = Options {
            progress: Some(progress.clone()),
            ..period_options()
        };
        let mut search = double_search(&inst, &opts, solve_strip);
        let cancel = search.cancel.clone();
        let best = BestStore::new(Instant::now(), 7, Solution::default());
        let start = Instant::now();
        let trigger = thread::spawn(move || {
            while progress.lock().unwrap().phase != "period" {
                assert!(start.elapsed() < Duration::from_secs(1));
                thread::sleep(Duration::from_millis(1));
            }
            thread::sleep(Duration::from_millis(150));
            cancel.store(true, Ordering::Release);
        });
        search.period(&best);
        trigger.join().unwrap();
        assert!(start.elapsed() < Duration::from_secs(2));
        assert_eq!(best.0.lock().unwrap().n, 7);
        assert!(search.extra_starts.is_empty());
    }

    #[test]
    fn period_starts_survive_weave() {
        let mut inst = weave_fixture();
        inst.l = 2045.;
        let opts = Options {
            period_secs: 1.,
            period_ends_secs: 0.5,
            weave_secs: 1.,
            ..period_options()
        };
        let mut search = double_search(&inst, &opts, solve_strip);
        let best = BestStore::new(Instant::now(), 7, Solution::default());
        search.period(&best);
        let initial = &search.extra_starts[&8];
        assert_eq!(initial.len(), 1);
        let first = emit(&inst, &initial[0].1);
        assert!(initial[0].0 > inst.l && initial[0].0 <= inst.l * (1. + opts.squeeze_max));
        let empty = Options {
            weave_secs: 1e-9,
            ..opts.clone()
        };
        search.opts = &empty;
        search.weave(&best);
        assert_eq!(search.extra_starts[&8].len(), 1);
        search.opts = &opts;
        search.weave(&best);
        let starts = &search.extra_starts[&8];
        assert_eq!(starts.len(), 2);
        assert_eq!(emit(&inst, &starts[0].1), first);
        assert_eq!(starts[1].1.placements.len(), 8);
    }

    #[test]
    fn weave_beats_boxed_tiles_and_is_silent_when_off() {
        use clap::Parser;
        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            opts: Options,
        }
        let inst = weave_fixture();
        for (args, expected) in [
            (vec!["solve"], 7),
            (vec!["solve", "--weave-secs", "0"], 7),
            (
                vec!["solve", "--weave-secs", "1", "--weave-share", "0.5"],
                8,
            ),
        ] {
            let opts = Options {
                max_k: 1,
                cell_secs: 0.15,
                threads: 2,
                lane_workers: 1,
                pitch: false,
                race_secs: Some(0.),
                ..Cli::try_parse_from(args).unwrap().opts
            };
            let out = solve(&inst, &opts).unwrap();
            assert_eq!((out.b_n, out.final_n), (7, expected));
            let r = validate(&inst, &emit(&inst, &out.solution), Mode::Strict).unwrap();
            assert_eq!((r.ne, r.n_valid), (0, expected));
            let phases: Vec<_> = out.trace.iter().map(|e| e.phase).collect();
            if expected == 7 {
                assert_eq!(phases, ["shelf", "cells", "cells_end"]);
            } else {
                assert_eq!(phases[3], "weave");
            }
            assert_eq!(out.live_lanes.count(), 0);
        }
    }

    #[test]
    fn weave_presets_and_invalid_options() {
        for opts in [
            Options::default(),
            Options::contest(),
            Options::timed(300.).unwrap(),
        ] {
            assert_eq!((opts.weave_secs, opts.weave_share), (0., 0.5));
        }
        for secs in [-1., f64::NAN, f64::INFINITY] {
            let opts = Options {
                weave_secs: secs,
                ..Default::default()
            };
            assert!(
                solve(&rectangles(), &opts)
                    .unwrap_err()
                    .contains("weave-secs")
            );
        }
        for share in [-0.1, 0., 1., 1.1, f64::NAN, f64::INFINITY] {
            let opts = Options {
                weave_share: share,
                ..Default::default()
            };
            assert!(
                solve(&rectangles(), &opts)
                    .unwrap_err()
                    .contains("weave-share")
            );
        }
    }

    #[test]
    fn weave_skip_reasons_preserve_the_incumbent() {
        for reason in [
            "disabled",
            "strategy-a",
            "stopped",
            "limit",
            "rotation-limits",
            "cell-angles",
        ] {
            let mut inst = weave_fixture();
            let mut opts = Options {
                weave_secs: 1.,
                ..Default::default()
            };
            match reason {
                "disabled" => opts.weave_secs = 0.,
                "strategy-a" => opts.strategy = Strategy::A,
                "rotation-limits" => inst.set_rotation(0, crate::types::Rot::List(vec![0.])),
                "cell-angles" => opts.cell_angles = Angles::Discrete(vec![0.]),
                _ => {}
            }
            let mut search = double_search(&inst, &opts, solve_strip);
            if reason == "stopped" {
                search.stop = Instant::now();
            }
            let n = if reason == "limit" { inst.n_max() } else { 6 };
            let best = BestStore::new(Instant::now(), n, Solution::default());
            assert_eq!(search.weave_skip(n, inst.n_max()), Some(reason));
            search.weave(&best);
            assert_eq!(best.0.lock().unwrap().trace.len(), 1);
            assert!(search.extra_starts.is_empty());
            assert_eq!(search.live_lanes.count(), 0);
        }
    }

    #[test]
    fn weave_target_and_pattern_too_long() {
        assert_eq!(weave_targets(31, 32), [32]);
        assert_eq!(weave_targets(33, 35), [34, 35]);
        // P=200 gives 100 per set. Subtract 60 before flooring, then
        // the incumbent and the plan cap take precedence in turn.
        assert_eq!(weave_target(1050., 200., 6, 12, 0.02), Some(9));
        assert_eq!(weave_target(1050., 200., 9, 12, 0.02), Some(10));
        assert_eq!(weave_target(1050., 200., 6, 8, 0.02), Some(8));
        // At 2% the last admissible length is 1020, not 1000/0.98.
        assert_eq!(weave_target(1000., 204., 9, 12, 0.02), Some(10));
        assert_eq!(weave_target(1000., 204.04, 9, 12, 0.02), None);
    }

    #[test]
    fn weave_lanes_isolate_failures_and_break_period_ties_by_lane() {
        let patterns = weave_patterns(5, Instant::now() + Duration::from_secs(5), |seed| {
            let jam_period = match seed {
                6000 => 201.,
                6001 => return Err("no pattern".into()),
                6002 => {
                    thread::sleep(Duration::from_millis(10));
                    200.
                }
                6003 => panic!("one failed lane"),
                6004 => 200.,
                _ => unreachable!(),
            };
            Ok(wrap::Outcome {
                solution: Solution::default(),
                period: 300.,
                jam_period,
                box_len: 310.,
                density: 0.5,
                evals: seed as usize,
            })
        });
        assert_eq!(
            patterns.iter().map(|p| p.evals).collect::<Vec<_>>(),
            [6002, 6004, 6000]
        );
    }

    #[test]
    fn weave_sheet_reaches_squeeze_as_an_extra_start() {
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        let mut inst = weave_fixture();
        // The eight-set sheet needs about 2050 mm including the end overhang.
        // The periodic lower bound (8*251.43) still passes the pattern gate.
        inst.l = 2045.;
        let opts = Options {
            weave_secs: 1.,
            threads: 2,
            ..Default::default()
        };
        let mut search = double_search(&inst, &opts, solve_strip);
        let best = BestStore::new(Instant::now(), 7, Solution::default());
        search.weave(&best);
        let extras = &search.extra_starts[&8];
        assert_eq!(extras.len(), 1);
        assert!((2045.0..=2085.9).contains(&extras[0].0));
        assert_eq!(extras[0].1.placements.len(), 8);
        search.squeeze_job = |inst, sol, len, opts, _| {
            if sol.placements.len() == 8 {
                CALLS.fetch_add(1, Ordering::Relaxed);
            }
            crate::squeeze::squeeze(inst, sol, len, opts, &|| true)
        };
        search.squeeze(&best, Duration::from_secs(2));
        assert_eq!(CALLS.load(Ordering::Relaxed), VARIANTS.len());
        assert_eq!(best.0.lock().unwrap().n, 7);
    }

    #[test]
    fn weave_deadline_and_race_drain() {
        for (secs, deadline, race) in [(40., 0.6, false), (0.4, 5., true)] {
            let opts = Options {
                max_k: 1,
                threads: 2,
                pitch: false,
                weave_secs: secs,
                deadline,
                race_secs: Some(0.1),
                ..Default::default()
            };
            let mut inst = weave_fixture();
            inst.l = 2300.; // area bound 9, weave targets 8, race still has work.
            let start = Instant::now();
            let out = run(
                &inst,
                &opts,
                start,
                |_, _| Err("no tile or race win".into()),
            )
            .unwrap();
            assert!(start.elapsed().as_secs_f64() <= deadline + 0.25);
            assert_eq!(out.attempts > 0, race);
            let drain = Instant::now();
            while out.live_lanes.count() != 0 && drain.elapsed() < Duration::from_secs(2) {
                thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(out.live_lanes.count(), 0);
        }
    }

    fn squeeze_sheet() -> Instance {
        // Tile edges are normalized, so put the slack between two rotated 5x10
        // rectangles per set. Three 12 mm tiles use 38.02 mm, four use 51.03.
        // Closing the gaps needs only 8*5 + 7*1.0003 = 47.0021 mm on a 48 mm sheet.
        let mut inst = rectangles_with_qty(2);
        inst.l = 48.;
        inst.w = 10.3;
        inst
    }

    fn loose_tile(_: &Instance, _: &StripJob) -> Result<StripResult, String> {
        let mut tile = rotated(2);
        tile.placements[1].set_id = 1;
        tile.placements[1].tx = 12.;
        tile.length = 12.;
        Ok(tile)
    }

    fn squeeze_options() -> Options {
        Options {
            max_k: 1,
            threads: 1,
            pitch: false,
            race_secs: Some(0.),
            squeeze_secs: 10.,
            squeeze_max: 0.5,
            ..Default::default()
        }
    }

    #[test]
    fn default_tile_seeds_replay() {
        use clap::Parser;
        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            opts: Options,
        }
        static JOBS: Mutex<Vec<(u32, u64)>> = Mutex::new(Vec::new());
        let replay = |args: &[&str]| {
            let opts = Options {
                strategy: Strategy::B,
                threads: 3,
                lane_workers: 1,
                max_k: 2,
                pitch: false,
                deadline: 10.,
                ..Cli::try_parse_from(args).unwrap().opts
            };
            let inst = rectangles();
            let out = run(&inst, &opts, Instant::now(), |_, job| {
                JOBS.lock().unwrap().push((job.n_sets, job.seed));
                Ok(rotated(job.n_sets))
            })
            .unwrap();
            let mut jobs = std::mem::take(&mut *JOBS.lock().unwrap());
            jobs.sort_unstable();
            let trace: Vec<_> = out.trace.iter().map(|e| (e.phase, e.n)).collect();
            // Equal lengths may stack in arrival order: compare to 1e-6 mm.
            let layout: Vec<_> = out
                .solution
                .placements
                .iter()
                .map(|p| [p.tx, p.ty, p.theta].map(|x| (x * 1e6).round() as i64))
                .collect();
            (jobs, trace, layout)
        };
        let legacy = replay(&["solve"]);
        assert_eq!(legacy.0, [(1, 1), (2, 1)]);
        assert_eq!(replay(&["solve"]), legacy);
    }

    #[test]
    fn squeeze_pool_limits_and_refusals() {
        use clap::Parser;
        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            opts: Options,
        }
        let defaults = Cli::try_parse_from(["solve"]).unwrap().opts;
        assert_eq!((defaults.tile_keep, defaults.squeeze_starts), (1, 1));
        let max = Cli::try_parse_from(["solve", "--tile-keep", "4", "--squeeze-starts", "8"])
            .unwrap()
            .opts;
        assert_eq!((max.tile_keep, max.squeeze_starts), (4, 8));
        for (flag, value) in [
            ("--tile-keep", "0"),
            ("--tile-keep", "5"),
            ("--squeeze-starts", "0"),
            ("--squeeze-starts", "9"),
        ] {
            assert!(Cli::try_parse_from(["solve", flag, value]).is_err());
        }
        for (keep, starts, shrink, reach, message) in [
            (0, 1, false, 0., "tile-keep"),
            (5, 1, false, 0., "tile-keep"),
            (1, 0, false, 0., "squeeze-starts"),
            (1, 9, false, 0., "squeeze-starts"),
            (2, 1, true, 0., "shrink"),
            (2, 1, false, 0.01, "reach-secs"),
        ] {
            let opts = Options {
                tile_keep: keep,
                squeeze_starts: starts,
                shrink,
                reach_secs: reach,
                deadline: 0.,
                ..Default::default()
            };
            let err = solve(&rectangles(), &opts).err().unwrap();
            assert!(err.contains(message), "{err}");
        }
    }

    #[test]
    fn squeeze_pool_orders_distinct_widths_and_preserves_single_merge() {
        let inst = rectangles();
        let mut pool = Cells::default();
        let mut single = Cells::default();
        let mut legacy = Cells::default();
        for (k, width, changed) in [
            (2, 100., true),
            (3, 150., true),
            (2, 99., true),
            (2, 98.95, true),
            (2, 99.04, false),
            (2, 101., false),
            (2, 99.5, true),
            (2, 99.5, false),
        ] {
            let tile = Solution {
                placements: row(k, 0., width).placements,
            };
            assert_eq!(pool.keep(&inst, k as usize, tile.clone(), 2), changed);
            assert_eq!(
                single.keep(&inst, k as usize, tile.clone(), 1),
                legacy.merge(&inst, k as usize, tile)
            );
            assert_eq!(single.weights, legacy.weights);
        }
        // The shorter twin replaces its tile in the same slot.
        assert_eq!(pool.weights, [(98.95, 2), (99.5, 2), (150., 3)]);
        for (&(width, _), sol) in pool.weights.iter().zip(&pool.solutions) {
            assert_eq!(extent(&inst, sol), (0., width));
        }
        assert_eq!(double_source(&pool.weights), Some(0));
    }

    #[test]
    fn narrower_twin_changes_pool_once() {
        let inst = squeeze_sheet();
        let mut pool = Cells::default();
        assert!(pool.keep(&inst, 1, loose_cell(12.), 2));
        assert!(pool.keep(&inst, 1, loose_cell(11.95), 2));
        for width in [11.95, 11.97] {
            let mut other = loose_cell(width);
            other.placements[0].ty = 0.1;
            assert!(!pool.keep(&inst, 1, other, 2));
            assert_eq!(pool.weights, [(11.95, 1)]);
            assert_eq!(extent(&inst, &pool.solutions[0]), (0., 11.95));
            assert_eq!(pool.solutions[0].placements[0].ty, 0.);
        }
    }

    #[test]
    fn squeeze_pool_keeps_cold_runners_up_and_the_doubling_winner() {
        let inst = rectangles();
        let opts = Options {
            tile_keep: 2,
            cell_seeds: 2,
            threads: 3,
            lane_workers: 1,
            ..squeeze_options()
        };
        let mut search = double_search(&inst, &opts, |_, job| {
            Ok(if job.seed == 1 {
                row(1, 0., 10.)
            } else {
                rotated(1)
            })
        });
        search.cells().unwrap();
        assert_eq!(search.cells.weights.len(), 2);
        assert_eq!(search.cells.weights[0].1, 1);
        assert_eq!(search.cells.weights[1], (10., 1));
        let mut pool = Cells::default();
        pool.add(
            &inst,
            1,
            Solution {
                placements: row(1, 0., 10.).placements,
            },
        );
        let opts = Options { double: 1, ..opts };
        let search = double_search(&inst, &opts, |_, job| {
            let mut strip = rotated(2);
            strip.placements[1].tx += (job.seed - 101) as f64;
            Ok(strip)
        });
        search
            .double_round(&mut pool, 0, search.opts.double)
            .unwrap();
        // Lanes of one doubling share their source, so only the winner stays.
        assert_eq!(pool.weights.len(), 2);
        assert_eq!(pool.weights[1].1, 2);
        assert!((pool.weights[1].0 - 11.01).abs() < 1e-8);
    }

    #[test]
    fn squeeze_plans_chain_exclusions_and_forbid_both_orientations() {
        let mut cells = Cells {
            weights: vec![(100., 2), (101., 2), (52., 1)],
            ..Default::default()
        };
        let end = Instant::now() + Duration::from_secs(1);
        let expected = vec![vec![0, 0], vec![1, 1], vec![2, 2, 2, 2]];
        assert_eq!(cells.squeeze_plans(4, 8, end), expected);
        assert_eq!(cells.squeeze_plans(4, 2, end), expected[..2]);
        assert!(cells.squeeze_plans(4, 8, Instant::now()).is_empty());
        cells.variants = cells
            .weights
            .iter()
            .cycle()
            .take(6)
            .map(|&(w, k)| (k, w))
            .collect();
        cells.pitches = cells
            .variants
            .iter()
            .map(|&(_, w)| vec![w + 2.; 6])
            .collect();
        assert_eq!(cells.squeeze_plans(4, 8, end), expected);
    }

    #[test]
    fn squeeze_queue_prioritizes_first_variants() {
        let jobs = squeeze_jobs(&[0, 1, 2]);
        assert_eq!(
            &jobs[..8],
            &[
                (0, 0),
                (0, 1),
                (0, 2),
                (0, 3),
                (0, 4),
                (0, 5),
                (1, 0),
                (2, 0)
            ]
        );
        assert_eq!(jobs.len(), 18);
        for i in 0..3 {
            for v in 0..6 {
                assert!(jobs.contains(&(i, v)));
            }
        }
    }

    fn loose_cell(width: f64) -> Solution {
        let mut placements = rotated(2).placements;
        placements[1].set_id = 1;
        placements[1].tx = width;
        Solution { placements }
    }

    fn squeeze_fixture<'a>(opts: &'a Options, widths: &[f64]) -> (Search<'a>, BestStore) {
        let inst = squeeze_sheet();
        let mut search = double_search(&inst, opts, |inst, job| {
            let mut strip = loose_tile(inst, job)?;
            strip.placements[1].tx = 13.;
            Ok(strip)
        });
        let mut pool = Cells::default();
        for &width in widths {
            pool.add(&inst, 1, loose_cell(width));
        }
        let sol = pool.warm_tiling(&inst, 3).unwrap();
        let (n, sol) = checked(&inst, sol).unwrap();
        assert_eq!(n, 3);
        search.cells = Arc::new(pool);
        (search, BestStore::new(Instant::now(), n, sol))
    }

    #[test]
    fn weave_starts_merge_by_length_then_source_for_this_target_only() {
        static SEEN: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
        let opts = Options {
            squeeze_starts: 3,
            ..squeeze_options()
        };
        let (mut search, best) = squeeze_fixture(&opts, &[12., 13.]);
        let warm = search.cells.warm_tiling(&search.inst, 4).unwrap();
        let tie = extent(&search.inst, &warm).1;
        // Two tilings (51.03, 55.03) compete with 50, 51.03 and 52.
        // A two-piece marker distinguishes the extra on the exact tie.
        search.extra_starts.insert(5, vec![(49., loose_cell(49.))]);
        search.extra_starts.insert(
            4,
            vec![
                (50., loose_cell(50.)),
                (tie, loose_cell(tie)),
                (52., loose_cell(52.)),
            ],
        );
        search.squeeze_job = |inst, sol, len, opts, _| {
            SEEN.lock()
                .unwrap()
                .push((extent(inst, sol).1 as usize, sol.placements.len()));
            crate::squeeze::squeeze(inst, sol, len, opts, &|| true)
        };
        search.squeeze(&best, Duration::from_secs(3));
        let seen = SEEN.lock().unwrap();
        assert_eq!(&seen[..VARIANTS.len()], &[(50, 2); VARIANTS.len()]);
        assert_eq!(
            &seen[VARIANTS.len()..],
            &[(51, 8), (51, 2)].repeat(VARIANTS.len())
        );
        assert_eq!(
            extent(
                &search.inst,
                &search.cells.warm_tiling(&search.inst, 4).unwrap()
            )
            .1,
            tie
        );
    }

    #[test]
    fn weave_near_miss_squeezes_without_a_plan_even_in_single_start_mode() {
        for (starts, target, max, expected) in [
            (1, 4, 0.1, 4),
            (2, 4, 0.1, 4),
            (1, 5, 0.1, 3),
            (1, 4, 0.01, 3),
        ] {
            let opts = Options {
                squeeze_starts: starts,
                squeeze_max: max,
                ..squeeze_options()
            };
            let (mut search, best) = squeeze_fixture(&opts, &[12.]);
            let sol = search.cells.warm_tiling(&search.inst, 4).unwrap();
            search.cells = Arc::new(Cells::default());
            search
                .extra_starts
                .insert(target, vec![(extent(&search.inst, &sol).1, sol)]);
            search.squeeze(&best, Duration::from_secs(3));
            assert_eq!(best.0.lock().unwrap().n, expected);
        }
    }

    #[test]
    fn squeeze_start_one_wins_after_start_zero_jams() {
        for (starts, expected) in [(1, 3), (2, 4)] {
            let opts = Options {
                squeeze_starts: starts,
                ..squeeze_options()
            };
            let (mut search, best) = squeeze_fixture(&opts, &[12., 13.]);
            search.squeeze_job = |inst, sol, len, opts, stop| {
                if extent(inst, sol).1 < 54. {
                    return crate::squeeze::squeeze(inst, sol, len, opts, &|| true);
                }
                crate::squeeze::squeeze(inst, sol, len, opts, stop)
            };
            search.squeeze(&best, Duration::from_secs(3));
            assert_eq!(best.0.lock().unwrap().n, expected);
        }
    }

    #[test]
    fn squeeze_rejects_invalid_reached_jobs_and_survives_a_panic() {
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        let opts = Options {
            squeeze_starts: 2,
            ..squeeze_options()
        };
        let (mut search, best) = squeeze_fixture(&opts, &[12., 13.]);
        search.squeeze_job = |inst, sol, len, opts, _| {
            if CALLS.fetch_add(1, Ordering::SeqCst) == 0 {
                panic!("simulated job panic");
            }
            let mut result = crate::squeeze::squeeze(inst, sol, len, opts, &|| true);
            result.reached = true;
            for p in &mut result.solution.placements {
                p.tx = 5.;
            }
            result
        };
        search.squeeze(&best, Duration::from_secs(2));
        assert_eq!(best.0.lock().unwrap().n, 3);
        assert_eq!(CALLS.load(Ordering::SeqCst), 12);
    }

    #[test]
    fn squeeze_skips_jams_by_layout_and_retries_only_new_runner_up() {
        static LENGTHS: Mutex<Vec<u32>> = Mutex::new(Vec::new());
        let opts = Options {
            keep_going: true,
            tile_keep: 3,
            squeeze_starts: 3,
            ..squeeze_options()
        };
        let (mut search, best) = squeeze_fixture(&opts, &[12., 14.]);
        search.squeeze_job = |inst, sol, len, opts, _| {
            LENGTHS
                .lock()
                .unwrap()
                .push(extent(inst, sol).1.floor() as u32);
            crate::squeeze::squeeze(inst, sol, len, opts, &|| true)
        };
        let budget = Duration::from_secs(2);
        search.squeeze(&best, budget);
        search.squeeze(&best, budget);
        assert_eq!(LENGTHS.lock().unwrap().len(), 12);
        let mut pool = search.cells.boxed_copy();
        assert_eq!(search.round_tiles(&mut pool, 2, 30.).unwrap(), Some(true));
        assert_eq!(search.round_tiles(&mut pool, 4, 30.).unwrap(), Some(false));
        search.evaluate_pool(&pool).unwrap();
        search.squeeze(&best, budget);
        assert_eq!(
            *LENGTHS.lock().unwrap(),
            [[51; 6], [59; 6], [55; 6]].concat()
        );
    }

    #[test]
    fn squeeze_starts_keep_warm_first_then_sort_and_filter() {
        static LENGTHS: Mutex<Vec<u32>> = Mutex::new(Vec::new());
        let opts = Options {
            squeeze_starts: 8,
            squeeze_max: 0.15,
            ..squeeze_options()
        };
        let (mut search, best) = squeeze_fixture(&opts, &[12.5]);
        let pool = Arc::get_mut(&mut search.cells).unwrap();
        for (k, width) in [(3, 36.), (2, 27.5), (4, 59.)] {
            let mut placements = rotated(2 * k).placements;
            for p in &mut placements {
                p.tx = 5. + (width - 5.) * f64::from(p.set_id - 1) / f64::from(2 * k - 1);
                p.set_id = p.set_id.div_ceil(2);
            }
            pool.add(&search.inst, k as usize, Solution { placements });
        }
        // Forbidding the single first gives 56 mm. Forbidding the triple
        // gives 53 mm. The 59 mm tile is outside the 15% limit.
        search.squeeze_job = |inst, sol, len, opts, _| {
            LENGTHS
                .lock()
                .unwrap()
                .push(extent(inst, sol).1.floor() as u32);
            crate::squeeze::squeeze(inst, sol, len, opts, &|| true)
        };
        search.squeeze(&best, Duration::from_secs(2));
        let lengths = LENGTHS.lock().unwrap();
        assert_eq!(lengths.len(), 18);
        assert_eq!(&lengths[..6], &[49; 6]);
        assert_eq!(&lengths[6..], &[53, 56].repeat(6));
    }

    #[test]
    fn squeeze_timeout_drains_slow_jobs_without_recording_jams() {
        static STARTED: AtomicBool = AtomicBool::new(false);
        let opts = Options {
            squeeze_starts: 2,
            ..squeeze_options()
        };
        let (mut search, best) = squeeze_fixture(&opts, &[12., 13.]);
        search.squeeze_job = |inst, sol, len, opts, stop| {
            STARTED.store(true, Ordering::Release);
            while !stop() {
                thread::sleep(Duration::from_millis(1));
            }
            thread::sleep(Duration::from_millis(200));
            crate::squeeze::squeeze(inst, sol, len, opts, stop)
        };
        assert_eq!(search.squeeze(&best, Duration::from_millis(300)), None);
        assert!(STARTED.load(Ordering::Acquire));
        assert_eq!(search.live_lanes.count(), 0);
        assert!(search.attempt.lock().unwrap().load(Ordering::Acquire));
        assert!(search.jammed_starts.is_empty());
        assert_eq!(best.0.lock().unwrap().n, 3);
    }

    #[test]
    fn squeeze_drains_cancelled_jobs_before_next_target() {
        static JOBS: AtomicUsize = AtomicUsize::new(0);
        static DRAINED: AtomicUsize = AtomicUsize::new(0);
        static OVERLAP: AtomicBool = AtomicBool::new(false);
        let opts = Options {
            squeeze_starts: 2,
            threads: 3,
            ..squeeze_options()
        };
        let inst = squeeze_sheet();
        let mut search = double_search(&inst, &opts, loose_tile);
        let pool = Arc::get_mut(&mut search.cells).unwrap();
        for width in [16., 17.] {
            pool.add(&inst, 1, loose_cell(width));
        }
        let best = BestStore::new(Instant::now(), 2, pool.warm_tiling(&inst, 2).unwrap());
        search.squeeze_job = |inst, sol, len, opts, stop| {
            let mut result = crate::squeeze::squeeze(inst, sol, len, opts, &|| true);
            if sol.placements.len() == 8 {
                if DRAINED.load(Ordering::Acquire) + 1 != JOBS.load(Ordering::Acquire) {
                    OVERLAP.store(true, Ordering::Release);
                }
                return result;
            }
            let first = JOBS.fetch_add(1, Ordering::SeqCst) == 0;
            if first {
                while JOBS.load(Ordering::SeqCst) < 2 && !stop() {
                    thread::yield_now();
                }
            } else {
                while !stop() {
                    thread::yield_now();
                }
                thread::sleep(Duration::from_millis(10));
                DRAINED.fetch_add(1, Ordering::Release);
            }
            // A late sibling claims four valid sets after the three-set win.
            result.solution.placements = rotated(if first { 6 } else { 8 }).placements;
            for p in &mut result.solution.placements {
                p.set_id = p.set_id.div_ceil(2);
            }
            result.reached = true;
            result
        };
        assert_eq!(search.squeeze(&best, Duration::from_secs(2)), Some(4));
        assert_eq!(best.0.lock().unwrap().n, 3);
        // The free lane may claim a third job during strict validation.
        let jobs = JOBS.load(Ordering::SeqCst);
        assert!((2..=3).contains(&jobs));
        assert_eq!(DRAINED.load(Ordering::Acquire), jobs - 1);
        assert!(!OVERLAP.load(Ordering::Acquire));
    }

    #[test]
    fn squeeze_skips_starts_of_nearly_the_same_length() {
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        let opts = Options {
            squeeze_starts: 2,
            ..squeeze_options()
        };
        // Real case: four starts of 6052.8 to 6053.0 mm all jammed together.
        for (widths, starts) in [([12., 12.05, 12.1], 1), ([12., 12.05, 14.], 2)] {
            let (mut search, best) = squeeze_fixture(&opts, &widths);
            search.squeeze_job = |inst, sol, len, opts, _| {
                CALLS.fetch_add(1, Ordering::SeqCst);
                crate::squeeze::squeeze(inst, sol, len, opts, &|| true)
            };
            search.squeeze(&best, Duration::from_secs(2));
            assert_eq!(CALLS.swap(0, Ordering::SeqCst), starts * VARIANTS.len());
        }
    }

    #[test]
    fn squeeze_eight_starts_stop_at_budget_or_search_cutoff() {
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        let opts = Options {
            squeeze_starts: 8,
            ..squeeze_options()
        };
        for stop_first in [false, true] {
            let (mut search, best) = squeeze_fixture(&opts, &[12., 13., 14., 15.]);
            let pool = Arc::get_mut(&mut search.cells).unwrap();
            for width in [25.9, 28., 30.1, 32.2] {
                let mut tile = loose_cell(12.);
                for mut p in loose_cell(12.).placements {
                    p.set_id = 2;
                    p.tx += width - 12.;
                    tile.placements.push(p);
                }
                pool.add(&search.inst, 2, tile);
            }
            let short = Duration::from_millis(100);
            assert_eq!(pool.squeeze_plans(4, 8, search.stop).len(), 8);
            search.squeeze_job = |inst, sol, len, opts, _| {
                CALLS.fetch_add(1, Ordering::SeqCst);
                crate::squeeze::squeeze(inst, sol, len, opts, &|| true)
            };
            search.squeeze(&best, Duration::from_secs(2));
            assert_eq!(CALLS.swap(0, Ordering::SeqCst), 48);
            search.jammed_starts.clear();
            search.squeeze_job = |inst, sol, len, opts, stop| {
                CALLS.fetch_add(1, Ordering::SeqCst);
                while !stop() {
                    thread::sleep(Duration::from_millis(1));
                }
                crate::squeeze::squeeze(inst, sol, len, opts, stop)
            };
            let start = Instant::now();
            if stop_first {
                search.stop = start + short;
            }
            search.squeeze(
                &best,
                if stop_first {
                    Duration::from_secs(2)
                } else {
                    short
                },
            );
            assert!(start.elapsed() < Duration::from_millis(500));
            assert_eq!(CALLS.swap(0, Ordering::SeqCst), 1);
        }
    }

    #[test]
    fn squeeze_wins_one_checked_set_from_cached_tiles() {
        let inst = squeeze_sheet();
        for (threads, pitch) in [(1, false), (8, true)] {
            let opts = Options {
                threads,
                pitch,
                ..squeeze_options()
            };
            let out = run(&inst, &opts, Instant::now(), loose_tile).unwrap();
            assert_eq!((out.b_n, out.final_n), (3, 4));
            let report = validate(&inst, &emit(&inst, &out.solution), Mode::Strict).unwrap();
            assert_eq!((report.ne, report.n_valid), (0, 4));
            let trace: Vec<_> = out.trace.iter().map(|e| (e.phase, e.n)).collect();
            assert!(trace.ends_with(&[("cells_end", 3), ("squeeze", 4), ("squeeze_end", 4)]));
        }
    }

    #[test]
    fn squeeze_skips_too_long_tiling() {
        let opts = Options {
            squeeze_max: 0.01,
            ..squeeze_options()
        };
        let out = run(&squeeze_sheet(), &opts, Instant::now(), loose_tile).unwrap();
        assert_eq!((out.b_n, out.final_n), (3, 3));
        assert_eq!(out.trace.last().unwrap().phase, "squeeze_end");
        assert!(!out.trace.iter().any(|e| e.phase == "squeeze"));
    }

    #[test]
    fn squeeze_jam_preserves_checked_incumbent() {
        let mut inst = squeeze_sheet();
        inst.l = 52.; // Area permits five sets, but ten rectangles need at least 59 mm.
        assert_eq!(inst.n_max(), 5);
        let out = run(&inst, &squeeze_options(), Instant::now(), loose_tile).unwrap();
        assert_eq!((out.b_n, out.final_n), (4, 4));
        assert_eq!(out.trace.last().unwrap().phase, "squeeze_end");
        assert!(!out.trace.iter().any(|e| e.phase == "squeeze"));
        let report = validate(&inst, &emit(&inst, &out.solution), Mode::Strict).unwrap();
        assert_eq!((report.ne, report.n_valid), (0, 4));
    }

    #[test]
    fn squeeze_disabled_preserves_cells_trace() {
        let opts = Options {
            squeeze_secs: 0.,
            ..squeeze_options()
        };
        let out = run(&squeeze_sheet(), &opts, Instant::now(), loose_tile).unwrap();
        assert_eq!((out.b_n, out.final_n), (3, 3));
        assert_eq!(out.trace.last().unwrap().phase, "cells_end");
        assert!(!out.trace.iter().any(|e| e.phase.starts_with("squeeze")));
    }

    #[test]
    fn squeeze_skips_strategy_a_and_stopped_search() {
        for (strategy, deadline) in [(Strategy::A, 5.), (Strategy::B, 0.)] {
            let opts = Options {
                strategy,
                deadline,
                ..squeeze_options()
            };
            let out = run(&squeeze_sheet(), &opts, Instant::now(), loose_tile).unwrap();
            assert_eq!(out.final_n, out.shelf_n);
            assert!(!out.trace.iter().any(|e| e.phase.starts_with("squeeze")));
        }
    }

    #[test]
    fn squeeze_missing_plan_keeps_shelf() {
        let out = run(
            &squeeze_sheet(),
            &squeeze_options(),
            Instant::now(),
            |_, _| Err("no tile".into()),
        )
        .unwrap();
        assert_eq!(out.final_n, out.shelf_n);
        assert_eq!(out.trace.last().unwrap().phase, "squeeze_end");
        assert!(!out.trace.iter().any(|e| e.phase == "squeeze"));
    }

    #[test]
    fn invalid_squeeze_options_are_errors() {
        for squeeze_secs in [-1., f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let opts = Options {
                squeeze_secs,
                ..squeeze_options()
            };
            let err = solve(&rectangles(), &opts).unwrap_err();
            assert!(err.starts_with("invalid time"), "{err}");
        }
        for squeeze_max in [0., -0.1, 1.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let opts = Options {
                squeeze_max,
                ..Default::default()
            };
            assert_eq!(
                solve(&rectangles(), &opts).unwrap_err(),
                "squeeze-max must be in (0, 1]"
            );
        }
    }

    #[test]
    fn squeeze_expired_search_keeps_the_winnable_incumbent() {
        let inst = squeeze_sheet();
        let opts = squeeze_options();
        let mut search = double_search(&inst, &opts, loose_tile);
        let (n, sol) = search.cells().unwrap().unwrap();
        let best = BestStore::new(Instant::now(), n, sol);
        search.stop = Instant::now();
        search.squeeze(&best, Duration::from_secs_f64(opts.squeeze_secs));
        assert_eq!(best.0.lock().unwrap().n, 3);
        assert!(Arc::ptr_eq(&search.attempt.lock().unwrap(), &search.cancel));
    }

    #[test]
    fn squeeze_repeats_after_an_already_fitting_plan() {
        let inst = squeeze_sheet();
        let opts = Options {
            // The 3.03 mm excess is below 6% of 51.03 mm, above 6% of 48 mm.
            squeeze_max: 0.06,
            ..squeeze_options()
        };
        let mut search = double_search(&inst, &opts, loose_tile);
        search.cells().unwrap().unwrap();
        let sol = search.cells.warm_tiling(&inst, 2).unwrap();
        let best = BestStore::new(Instant::now(), 2, sol);
        search.squeeze(&best, Duration::from_secs_f64(opts.squeeze_secs));
        let best = best.0.into_inner().unwrap();
        let trace: Vec<_> = best.trace.iter().map(|e| (e.phase, e.n)).collect();
        assert!(trace.ends_with(&[("squeeze", 3), ("squeeze", 4), ("squeeze_end", 4)]));
    }

    #[test]
    fn squeeze_runs_between_tail_and_race() {
        let opts = Options {
            tail_secs: 1.,
            race_secs: Some(1.),
            ..squeeze_options()
        };
        let out = run(&squeeze_sheet(), &opts, Instant::now(), |inst, job| {
            if job.target_length.is_some() {
                return Err("miss".into());
            }
            loose_tile(inst, job)
        })
        .unwrap();
        let phases: Vec<_> = out.trace.iter().map(|e| e.phase).collect();
        assert!(phases.ends_with(&["tail_end", "squeeze", "squeeze_end", "race_end"]));
    }

    fn double_search<'a>(inst: &Instance, opts: &'a Options, engine: Engine) -> Search<'a> {
        let stop = Instant::now() + Duration::from_secs(60);
        let cancel = Arc::new(AtomicBool::new(false));
        Search {
            inst: Arc::new(inst.clone()),
            opts,
            cells: Arc::new(Cells::default()),
            extra_starts: BTreeMap::new(),
            jammed_starts: BTreeSet::new(),
            squeeze_job: crate::squeeze::squeeze,
            engine,
            live_lanes: LiveLanes::default(),
            attempt: Arc::new(Mutex::new(cancel.clone())),
            cancel,
            stop,
            reach_end: None,
            drain_until: stop,
        }
    }

    #[test]
    fn batch_drains_on_sampling_error() {
        let mut inst = rectangles();
        inst.set_rotation(0, crate::types::Rot::Range { min: 0., max: 36. });
        let opts = Options {
            threads: 6,
            lane_workers: 1,
            max_k: 1,
            cell_seeds: 2,
            cell_angles: Angles::Discrete(vec![0.]),
            seed_angles: Some(Angles::Continuous),
            range_step_deg: 0.01,
            ..Default::default()
        };
        let mut search = double_search(&inst, &opts, wait_for_batch_cancel);
        let error = search.cells().unwrap_err();
        assert_eq!(error, "p: rotation needs more than 3600 samples");
        assert_eq!(search.live_lanes.count(), 0);
        assert!(search.cancel.load(Ordering::Acquire));
    }

    fn wait_for_batch_cancel(_: &Instance, job: &StripJob) -> Result<StripResult, String> {
        let start = Instant::now();
        while !job.cancel.load(Ordering::Acquire) && start.elapsed() < Duration::from_secs(3) {
            thread::sleep(Duration::from_millis(1));
        }
        thread::sleep(Duration::from_millis(50));
        Ok(rotated(1))
    }

    #[test]
    fn batch_drains_on_receive_error() {
        let opts = Options {
            threads: 3,
            lane_workers: 1,
            ..Default::default()
        };
        let search = double_search(&rectangles(), &opts, |inst, job| {
            if job.seed == 0 {
                Ok(rotated(1))
            } else {
                wait_for_batch_cancel(inst, job)
            }
        });
        let cancel = Arc::new(AtomicBool::new(false));
        *search.attempt.lock().unwrap() = cancel.clone();
        let mut received = Vec::new();
        let error = search.batch(
            3,
            false,
            None,
            |i| StripJob {
                seed: i as u64,
                cancel: cancel.clone(),
                ..Default::default()
            },
            |i, _| {
                received.push(i);
                Err("bad placement".into())
            },
        );
        assert_eq!(error, Err("bad placement".into()));
        assert_eq!(search.live_lanes.count(), 0);
        assert!(cancel.load(Ordering::Acquire));
        assert_eq!(received, [0]);
    }

    #[test]
    fn round_schedule_fills_spare_lanes_and_caps_time() {
        static JOBS: Mutex<Vec<(u32, u64, u64)>> = Mutex::new(Vec::new());
        let mut opts = Options {
            threads: 4,
            lane_workers: 1,
            max_k: 4,
            tile_unit: TileUnit::Fixed(1),
            cell_secs: 5.,
            keep_going: true,
            ..Default::default()
        };
        for (r, left, expected) in [
            (
                1,
                100.,
                vec![
                    (5, 10005),
                    (6, 10006),
                    (7, 10007),
                    (8, 10008),
                    (5, 10105),
                    (6, 10106),
                ],
            ),
            (
                2,
                20.,
                vec![
                    (1, 20001),
                    (2, 20002),
                    (3, 20003),
                    (4, 20004),
                    (1, 20101),
                    (2, 20102),
                ],
            ),
        ] {
            if r == 2 {
                opts.cell_budget = Some(30.);
            }
            let search = double_search(&rectangles(), &opts, |_, job| {
                let secs = job.explore_secs + job.compress_secs;
                JOBS.lock()
                    .unwrap()
                    .push((job.n_sets, job.seed, (secs * 1000.).round() as u64));
                Ok(rotated(job.n_sets))
            });
            assert_eq!(
                search.round_tiles(&mut Cells::default(), r, left).unwrap(),
                Some(true)
            );
            let mut actual = std::mem::take(&mut *JOBS.lock().unwrap());
            actual.sort_by_key(|j| j.1);
            let ms = if r == 1 { 5000 } else { 6000 };
            assert_eq!(
                actual,
                expected
                    .into_iter()
                    .map(|(k, seed)| (k, seed, ms))
                    .collect::<Vec<_>>()
            );
            assert_eq!(search.live_lanes.count(), 0);
        }
    }

    #[test]
    fn round_sizes_filter_and_fall_back() {
        assert_eq!(
            round_sizes(1, 4, 2, 9, 60),
            vec![(1, 2), (2, 4), (3, 6), (4, 8)]
        );
        assert_eq!(round_sizes(1, 4, 2, 20, 40), vec![(5, 10), (6, 12)]);
        assert!(round_sizes(2, 4, 2, 20, usize::MAX).is_empty());
        assert!(round_sizes(1, 4, usize::MAX, 20, 1).is_empty());
    }

    #[test]
    fn round_pool_keeps_first_narrowest_tile() {
        let inst = rectangles();
        let tile = |left, width| Solution {
            placements: row(2, left, left + width).placements,
        };
        for (width, kept) in [(99., true), (100., false), (101., false)] {
            let mut pool = Cells::default();
            assert!(pool.merge(&inst, 2, tile(0., 100.)));
            assert_eq!(pool.merge(&inst, 2, tile(2., width)), kept);
            assert_eq!(pool.weights, [(width.min(100.), 2)]);
            assert_eq!(
                pool.solutions[0].placements[0].tx,
                if kept { 2. } else { 0. }
            );
        }
    }

    #[test]
    fn round_doubling_merges_duplicates_and_refreshes_pitch() {
        static SEEDS: Mutex<Vec<u64>> = Mutex::new(Vec::new());
        let opts = Options {
            keep_going: true,
            threads: 1,
            double: 1,
            ..Default::default()
        };
        let inst = rectangles();
        for round in [1, 2] {
            let mut search = double_search(&inst, &opts, |_, job| {
                SEEDS.lock().unwrap().push(job.seed);
                Ok(rotated(job.n_sets))
            });
            let mut pool = Cells::default();
            pool.add(
                &inst,
                1,
                Solution {
                    placements: row(1, 0., 10.).placements,
                },
            );
            pool.add(
                &inst,
                2,
                Solution {
                    placements: row(2, 0., 24.).placements,
                },
            );
            search.evaluate_pool(&pool).unwrap().unwrap();
            assert_eq!(search.cells.variants[1], (2, 24.));
            search
                .double_round(&mut pool, round, search.opts.double)
                .unwrap();
            assert_eq!(pool.weights.len(), 2);
            assert!((pool.weights[1].0 - 11.01).abs() < 1e-9);
            search.evaluate_pool(&pool).unwrap().unwrap();
            assert_eq!(pool.solutions.len(), 2);
            assert_eq!(search.cells.solutions.len(), 4);
            assert!((search.cells.variants[1].1 - 11.01).abs() < 1e-9);
            search.drain_until = Instant::now();
            assert!(search.evaluate_pool(&pool).unwrap().is_none());
            assert_eq!(search.cells.weights, pool.weights);
        }
        assert_eq!(*SEEDS.lock().unwrap(), [10101, 20101]);
    }

    #[test]
    fn period_effective_squeeze_runs_on_first_pass_and_rounds() {
        let opts = Options {
            deadline: 30.,
            keep_going: true,
            patience: Some(0.1),
            period_secs: 1.,
            squeeze_secs: 0.,
            // Reserve all remaining time for squeeze so period cannot win first.
            free_split: Some(FreeSplit {
                cells: 1.,
                cell: 1.,
                ends: 1.,
                squeeze: 30.,
            }),
            ..squeeze_options()
        };
        let mut inst = squeeze_sheet();
        assert!(period::serves(&inst));
        let first = Options {
            keep_going: false,
            ..opts.clone()
        };
        let out = run(&inst, &first, Instant::now(), loose_tile).unwrap();
        assert!(out.trace.iter().any(|e| e.phase == "squeeze" && e.n == 4));

        inst.l = 52.;
        let opts = Options {
            squeeze_max: 0.01,
            ..opts
        };
        let out = run(&inst, &opts, Instant::now(), |inst, job| {
            if job.seed == 1 {
                return loose_tile(inst, job);
            }
            thread::sleep(Duration::from_millis(150));
            Err("no new tile".into())
        })
        .unwrap();
        assert_eq!(
            out.trace
                .iter()
                .filter(|e| e.phase == "squeeze_end")
                .count(),
            2
        );
    }

    #[test]
    fn round_skips_jammed_squeeze_but_retries_cheap_checks() {
        let mut inst = squeeze_sheet();
        inst.l = 52.;
        for (squeeze_max, expected) in [(0.5, 1), (0.01, 2)] {
            let opts = Options {
                keep_going: true,
                patience: Some(0.1),
                squeeze_max,
                ..squeeze_options()
            };
            let out = run(&inst, &opts, Instant::now(), |inst, job| {
                if job.seed == 1 {
                    return loose_tile(inst, job);
                }
                thread::sleep(Duration::from_millis(150));
                Err("no new tile".into())
            })
            .unwrap();
            assert_eq!(
                out.trace
                    .iter()
                    .filter(|e| e.phase == "squeeze_end")
                    .count(),
                expected
            );
            assert_eq!(out.trace.last().unwrap().phase, "stop_patience");
        }
    }

    #[test]
    fn round_two_beats_a_losing_round_and_stops_at_bound() {
        let inst = squeeze_sheet();
        let opts = Options {
            keep_going: true,
            squeeze_secs: 0.,
            patience: Some(1.),
            ..squeeze_options()
        };
        let out = run(&inst, &opts, Instant::now(), |inst, job| match job.seed {
            1 => loose_tile(inst, job),
            10002 => Ok(row(2, 0., 100.)),
            20001 => {
                let mut tile = rotated(2);
                tile.placements[1].set_id = 1;
                Ok(tile)
            }
            _ => panic!("unexpected round"),
        })
        .unwrap();
        let rounds: Vec<_> = out
            .trace
            .iter()
            .filter(|e| e.phase == "round_end")
            .map(|e| e.n)
            .collect();
        assert_eq!(rounds, [3, 4]);
        assert_eq!(out.final_n, inst.n_max());
        assert_eq!(out.trace.last().unwrap().phase, "stop_bound");
        assert_eq!(checked(&inst, out.solution).unwrap().0, 4);
        assert_eq!(out.live_lanes.count(), 0);
    }

    #[test]
    fn rounds_need_time_and_an_eligible_size() {
        for (deadline, unit) in [(13., 1), (30., 10)] {
            let opts = Options {
                deadline,
                keep_going: true,
                tile_unit: TileUnit::Fixed(unit),
                squeeze_secs: 0.,
                ..squeeze_options()
            };
            let out = run(&squeeze_sheet(), &opts, Instant::now(), loose_tile).unwrap();
            assert!(!out.trace.iter().any(|e| e.phase == "round_end"));
            assert_eq!(out.trace.last().unwrap().phase, "stop_time");
        }
    }

    #[test]
    fn patience_starts_after_first_pass_and_restarts_after_gain() {
        let opts = Options {
            keep_going: true,
            patience: Some(0.15),
            squeeze_secs: 0.,
            ..squeeze_options()
        };
        let mut inst = rectangles();
        inst.l = 100.;
        let out = run(&inst, &opts, Instant::now(), |_, job| {
            thread::sleep(Duration::from_millis(200));
            Ok(if job.seed == 1 {
                row(1, 0., 10.)
            } else {
                rotated(job.n_sets)
            })
        })
        .unwrap();
        let counts: Vec<_> = out
            .trace
            .iter()
            .filter(|e| e.phase == "round_end")
            .map(|e| e.n)
            .collect();
        assert_eq!(counts.len(), 2);
        assert!(counts[0] > out.b_n);
        assert_eq!(counts[0], counts[1]);
        assert_eq!(out.trace.last().unwrap().phase, "stop_patience");
    }

    #[test]
    fn round_waits_for_previous_lane_and_discards_late_result() {
        static DRAINED: AtomicBool = AtomicBool::new(false);
        static OVERLAP: AtomicBool = AtomicBool::new(false);
        let opts = Options {
            keep_going: true,
            squeeze_secs: 0.,
            ..squeeze_options()
        };
        let mut search = double_search(&rectangles(), &opts, |_, _| {
            OVERLAP.store(!DRAINED.load(Ordering::Acquire), Ordering::Release);
            thread::sleep(Duration::from_millis(500));
            Ok(rotated(2))
        });
        let lane = search.live_lanes.0.clone();
        let start = Instant::now();
        let best = BestStore::new(start, 0, Solution::default());
        thread::spawn(move || {
            thread::sleep(Duration::from_millis(50));
            DRAINED.store(true, Ordering::Release);
            drop(lane);
        });
        search.drain_until = start + Duration::from_millis(250);
        assert_eq!(
            search.rounds(&best, Duration::ZERO, None).unwrap(),
            "stop_time"
        );
        assert!(start.elapsed() < Duration::from_millis(450));
        assert_eq!(search.live_lanes.count(), 1);
        assert!(!OVERLAP.load(Ordering::Acquire));
        while search.live_lanes.count() != 0 {
            assert!(start.elapsed() < Duration::from_secs(3));
            thread::sleep(Duration::from_millis(5));
        }
        assert!(search.cells.weights.is_empty());
        assert_eq!(best.0.lock().unwrap().n, 0);
    }

    #[test]
    fn auto_symmetric_cells_fill_free_lanes_after_seeds() {
        let inst = rectangles();
        let contest = Options::contest().deadline;
        for (threads, secs, seeds, total, symmetric) in [
            (12, contest, 1, 5, 3),
            (12, SLOW_DEADLINE, 1, 10, 6),
            (16, contest, 1, 7, 5),
            (16, SLOW_DEADLINE, 1, 14, 10),
            (8, SLOW_DEADLINE, 1, 6, 2), // Second server job on 16 threads.
            (9, contest, 1, 4, 2),
            (9, SLOW_DEADLINE, 1, 8, 4),
            (4, contest, 1, 2, 0),
            (64, contest, 1, 18, 16),
            (12, SLOW_DEADLINE, 2, 10, 5),
            (12, 219.99, 1, 5, 3),
            (12, 220., 1, 5, 1),
            (12, 242., 1, 10, 6), // 172 s covers two ordinary contest budgets.
            (12, QUICK_DEADLINE, 1, 5, 3),
        ] {
            let opts = Options {
                threads,
                lane_workers: 2,
                cell_seeds: seeds,
                ..Options::timed(secs).unwrap()
            };
            let jobs = opts.cell_jobs(&inst, 1);
            let count = jobs.iter().filter(|j| j.symmetric).count();
            assert_eq!((jobs.len(), count), (total, symmetric), "{opts:?}");
            let waves = total.div_ceil(opts.lanes());
            assert_eq!(
                opts.tile_secs_for(total),
                opts.cell_budget.unwrap() / waves as f64
            );
        }
    }

    #[test]
    fn auto_symmetric_cells_use_the_budget_and_scheduled_sizes() {
        let inst = rectangles();
        let mut opts = Options {
            threads: 12,
            lane_workers: 2,
            symmetric_cells: SymmetricCells::Auto,
            ..Default::default()
        };
        assert_eq!(opts.cell_jobs(&inst, 1).len(), 5);
        assert_eq!(opts.tile_secs_for(5), opts.cell_secs);
        opts.cell_budget = Some(3. * CONTEST_CELL_BUDGET);
        assert_eq!(opts.cell_jobs(&inst, 1).len(), 10);
        opts.max_k = 1;
        for mode in [SymmetricCells::Auto, SymmetricCells::Fixed(6)] {
            opts.symmetric_cells = mode;
            let odd = opts.cell_jobs(&inst, 1);
            assert_eq!(odd.len(), 1);
            assert_eq!(opts.tile_secs_for(odd.len()), opts.cell_budget.unwrap());
            let unit = 2 * (inst.n_max() + 1);
            let even = opts.cell_jobs(&inst, unit);
            assert_eq!(
                even.len(),
                if mode == SymmetricCells::Auto { 10 } else { 7 }
            );
            assert!(even[1..].iter().all(|j| j.symmetric && j.k == unit));
        }
    }

    #[test]
    fn symmetric_cells_schedule_and_budget() {
        let inst = rectangles();
        let mut opts = Options {
            threads: 6,
            lane_workers: 1,
            cell_budget: Some(130.),
            cell_secs: 7.,
            seed_angles: Some(Angles::Discrete(vec![0., 180.])),
            ..Default::default()
        };
        let schedule = |opts: &Options, unit| {
            opts.cell_jobs(&inst, unit)
                .iter()
                .map(|j| (j.k, j.seed, j.symmetric))
                .collect::<Vec<_>>()
        };
        let normal = [(1, 1, false), (2, 1, false), (3, 1, false), (4, 1, false)];
        assert_eq!(schedule(&opts, 1), normal);
        assert_eq!(opts.tile_secs_for(normal.len()), 130.);
        opts.symmetric_cells = SymmetricCells::Fixed(6);
        let jobs = schedule(&opts, 1);
        // batch dispatches in list order, so lane five starts seed 5000 in wave one.
        assert_eq!(&jobs[..4], &normal);
        assert_eq!(
            &jobs[4..],
            &[
                (2, 5000, true),
                (4, 5001, true),
                (2, 5002, true),
                (4, 5003, true),
                (2, 5004, true),
                (4, 5005, true),
            ]
        );
        assert_eq!(jobs.len().div_ceil(opts.lanes()), 2);
        assert_eq!(opts.tile_secs_for(jobs.len()), 65.);
        assert_eq!(opts.tile_secs(), 130.); // Later rounds still have one wave.
        opts.cell_seeds = 3;
        opts.symmetric_cells = SymmetricCells::Fixed(0);
        let mut expected = normal.to_vec();
        expected.push((4, 2004, false));
        assert_eq!(schedule(&opts, 1), expected);
        opts.symmetric_cells = SymmetricCells::Fixed(6);
        expected.extend_from_slice(&jobs[4..]);
        assert_eq!(schedule(&opts, 1), expected);
        let with_extra = opts.cell_jobs(&inst, 1);
        assert_eq!(with_extra[4].angles, opts.seed_angles.as_ref().unwrap());
        assert!(
            with_extra[5..]
                .iter()
                .all(|j| *j.angles == Angles::Continuous)
        );
        assert_eq!(opts.tile_secs_for(with_extra.len()), 130. / 3.);
        opts.cell_budget = None;
        assert_eq!(opts.tile_secs_for(jobs.len()), 7.);
        opts.cell_seeds = 1;
        opts.max_k = 1;
        opts.symmetric_cells = SymmetricCells::Fixed(2);
        assert_eq!(schedule(&opts, 1), [(1, 1, false)]);
        assert_eq!(
            schedule(&opts, 2),
            [(2, 1, false), (2, 5000, true), (2, 5001, true)]
        );
    }

    #[test]
    fn two_full_tile_waves_leave_the_squeeze_its_budget() {
        static JOBS: Mutex<Vec<(bool, f64)>> = Mutex::new(Vec::new());
        let opts = Options {
            threads: 5,
            lane_workers: 2,
            max_k: 3,
            symmetric_cells: Options::contest().symmetric_cells,
            cell_budget: Some(0.4),
            squeeze_secs: 0.3,
            deadline: 2.,
            ..squeeze_options()
        };
        let start = Instant::now();
        let out = run(&squeeze_sheet(), &opts, start, |_, job| {
            let secs = job.explore_secs + job.compress_secs;
            thread::sleep(Duration::from_secs_f64(secs));
            JOBS.lock().unwrap().push((job.symmetric, secs));
            // Repeat the loose one-set tile so three sets fit and four need squeezing.
            let mut tile = rotated(2 * job.n_sets);
            for (i, p) in tile.placements.iter_mut().enumerate() {
                p.set_id = (i / 2 + 1) as u32;
                p.tx = 5. + 7. * (i % 2) as f64 + 13.01 * (i / 2) as f64;
            }
            tile.length = tile.placements.last().unwrap().tx;
            Ok(tile)
        })
        .unwrap();
        assert!(start.elapsed().as_secs_f64() < opts.deadline);
        let jobs = JOBS.lock().unwrap();
        assert_eq!(jobs.len(), 4);
        assert_eq!(jobs.iter().filter(|j| j.0).count(), 1);
        assert!(jobs.iter().all(|j| (j.1 - 0.2).abs() < 1e-6));
        let cells = out.trace.iter().find(|e| e.phase == "cells_end").unwrap();
        let (stop, _) = cutoffs(start, Duration::from_secs_f64(opts.deadline)).unwrap();
        assert!(cells.ms >= 400);
        assert!(
            start + Duration::from_millis(cells.ms) + Duration::from_secs_f64(opts.squeeze_secs)
                <= stop
        );
        assert_eq!((out.b_n, out.final_n), (3, 4));
        assert!(out.trace.iter().any(|e| e.phase == "squeeze" && e.n == 4));
    }

    #[test]
    fn symmetric_cells_only_change_first_pass_timing() {
        static JOBS: Mutex<Vec<StripJob>> = Mutex::new(Vec::new());
        let opts = Options {
            threads: 6,
            lane_workers: 1,
            cell_budget: Some(130.),
            symmetric_cells: SymmetricCells::Fixed(6),
            keep_going: true,
            pitch: false,
            ..Default::default()
        };
        let mut search = double_search(&rectangles(), &opts, |_, job| {
            JOBS.lock().unwrap().push(job.clone());
            Ok(rotated(job.n_sets))
        });
        search.cells().unwrap();
        let first = std::mem::take(&mut *JOBS.lock().unwrap());
        assert_eq!(first.len(), 10);
        assert_eq!(first.iter().filter(|j| j.symmetric).count(), 6);
        search.round_tiles(&mut Cells::default(), 1, 300.).unwrap();
        let later = std::mem::take(&mut *JOBS.lock().unwrap());
        assert_eq!(later.len(), 5);
        assert!(later.iter().all(|j| !j.symmetric && j.seed >= 10000));
        for (jobs, secs) in [(first, 65.), (later, 130.)] {
            for job in jobs {
                assert_eq!(
                    job.explore_secs,
                    secs * f64::from(DEFAULT_EXPLORE_TIME_RATIO)
                );
                assert_eq!(
                    job.compress_secs,
                    secs * f64::from(DEFAULT_COMPRESS_TIME_RATIO)
                );
            }
        }
    }

    #[test]
    fn symmetric_cells_unpaired_limits_restore_normal_schedule() {
        use SymmetricCells::{Auto, Fixed};
        for (piece, cell, mode) in [
            (false, false, Fixed(0)),
            (true, false, Auto),
            (false, true, Auto),
            (true, true, Auto),
            (true, false, Fixed(6)),
            (false, true, Fixed(6)),
            (true, true, Fixed(6)),
        ] {
            let mut inst = rectangles();
            if piece {
                inst.set_rotation(0, crate::types::Rot::List(vec![0.]));
            }
            let mut opts = Options {
                threads: 6,
                lane_workers: 1,
                cell_seeds: 2,
                symmetric_cells: mode,
                ..Options::timed(SLOW_DEADLINE).unwrap()
            };
            if cell {
                opts.cell_angles = Angles::Discrete(vec![0., 90.]);
            }
            let jobs = opts.cell_jobs(&inst, 1);
            let schedule: Vec<_> = jobs.iter().map(|j| (j.k, j.seed)).collect();
            assert_eq!(schedule, [(1, 1), (2, 1), (3, 1), (4, 1), (4, 2004)]);
            assert!(
                jobs.iter()
                    .all(|j| !j.symmetric && j.angles == &opts.cell_angles)
            );
            assert_eq!(opts.tile_secs_for(jobs.len()), opts.tile_secs());
            assert_eq!(opts.tile_secs(), opts.cell_budget.unwrap());
        }
    }

    #[test]
    fn symmetric_cells_compete_by_extent() {
        for tile_keep in [1, 2] {
            let opts = Options {
                threads: 2,
                lane_workers: 1,
                max_k: 1,
                tile_unit: TileUnit::Fixed(2),
                symmetric_cells: SymmetricCells::Fixed(2),
                tile_keep,
                pitch: false,
                warm: Warm::Tiling,
                ..Default::default()
            };
            let mut search = double_search(&rectangles(), &opts, |_, job| {
                let width = match (job.symmetric, job.seed) {
                    (false, 1) => 25.,
                    (true, 5000) => 22.,
                    (true, 5001) => 28.,
                    _ => return Err("unexpected job".into()),
                };
                Ok(row(2, 0., width))
            });
            search.cells().unwrap();
            assert_eq!(search.cells.weights, &[(22., 2), (25., 2)][..tile_keep]);
        }
    }

    #[test]
    fn symmetric_cells_failure_preserves_normal_result() {
        static FAILURES: AtomicUsize = AtomicUsize::new(0);
        let inst = rectangles();
        let mut opts = Options {
            strategy: Strategy::B,
            threads: 2,
            lane_workers: 1,
            max_k: 1,
            tile_unit: TileUnit::Fixed(2),
            pitch: false,
            ..Default::default()
        };
        let engine: Engine = |_, job| {
            if job.symmetric {
                FAILURES.fetch_add(1, Ordering::Relaxed);
                return Err("symmetric construction failed".into());
            }
            Ok(rotated(job.n_sets))
        };
        let normal = run(&inst, &opts, Instant::now(), engine).unwrap();
        opts.symmetric_cells = SymmetricCells::Fixed(1);
        let actual = run(&inst, &opts, Instant::now(), engine).unwrap();
        assert_eq!(FAILURES.load(Ordering::Relaxed), 1);
        assert!(normal.b_n > normal.shelf_n);
        assert_eq!(actual.b_n, normal.b_n);
        assert_eq!(emit(&inst, &actual.solution), emit(&inst, &normal.solution));
    }

    #[test]
    fn symmetric_cells_defaults_range() {
        use clap::Parser;
        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            opts: Options,
        }
        let off = SymmetricCells::Fixed(0);
        assert_eq!(Options::default().symmetric_cells, off);
        assert_eq!(Cli::parse_from(["solve"]).opts.symmetric_cells, off);
        assert_eq!(Options::contest().symmetric_cells, SymmetricCells::Auto);
        for secs in [QUICK_DEADLINE, 90., SLOW_DEADLINE] {
            assert_eq!(
                Options::timed(secs).unwrap().symmetric_cells,
                SymmetricCells::Auto
            );
        }
        for (n, error) in [
            (0, None),
            (16, None),
            (17, Some("0..=16")),
            (usize::MAX, Some("0..=16")),
        ] {
            let parsed = Cli::try_parse_from(["solve", "--symmetric-cells", &n.to_string()]);
            assert_eq!(parsed.is_err(), error.is_some());
            let opts = Options {
                symmetric_cells: SymmetricCells::Fixed(n),
                deadline: 0.,
                ..Default::default()
            };
            let result = solve(&rectangles(), &opts);
            if let Some(msg) = error {
                let err = result.unwrap_err();
                assert!(
                    err.contains("--symmetric-cells") && err.contains(msg),
                    "{err}"
                );
            } else {
                result.unwrap();
            }
        }
    }

    #[test]
    fn default_tile_jobs_keep_the_original_sizes_seeds_and_angles() {
        static JOBS: Mutex<Vec<(u32, u64, Angles)>> = Mutex::new(Vec::new());
        let opts = Options::default();
        for inst in [rectangles(), training()] {
            let mut search = double_search(&inst, &opts, |_, job| {
                JOBS.lock()
                    .unwrap()
                    .push((job.n_sets, job.seed, job.angles.clone()));
                Err("record only".into())
            });
            search.cells().unwrap();
            let mut jobs = std::mem::take(&mut *JOBS.lock().unwrap());
            jobs.sort_by_key(|job| job.0);
            assert_eq!(
                jobs,
                [
                    (1, 1, Angles::Continuous),
                    (2, 1, Angles::Continuous),
                    (3, 1, Angles::Continuous),
                    (4, 1, Angles::Continuous),
                ]
            );
        }
    }

    #[test]
    fn auto_tile_dispatch_counts_piece_quantities() {
        static JOBS: Mutex<Vec<u32>> = Mutex::new(Vec::new());
        let mut inst = rectangles_with_qty(12);
        inst.l = 6000.;
        inst.w = 1500.;
        let opts = Options::default();
        let mut search = double_search(&inst, &opts, |_, job| {
            JOBS.lock().unwrap().push(job.n_sets);
            Err("record only".into())
        });
        search.cells().unwrap();
        let mut jobs = std::mem::take(&mut *JOBS.lock().unwrap());
        jobs.sort_unstable();
        assert_eq!(jobs, [10, 20, 30, 40]);
    }

    #[test]
    fn fixed_tile_unit_scales_weights_but_keeps_slot_seeds() {
        static JOBS: Mutex<Vec<(u32, u64)>> = Mutex::new(Vec::new());
        let mut inst = rectangles();
        inst.l = 320.;
        let opts = Options {
            threads: 16,
            lane_workers: 2,
            max_k: 4,
            cell_seeds: 2,
            tile_unit: TileUnit::Fixed(12),
            pitch: false,
            warm: Warm::Tiling,
            ..Default::default()
        };
        let mut search = double_search(&inst, &opts, |_, job| {
            JOBS.lock().unwrap().push((job.n_sets, job.seed));
            Ok(rotated(job.n_sets))
        });
        search.cells().unwrap();
        let mut jobs = std::mem::take(&mut *JOBS.lock().unwrap());
        jobs.sort_unstable();
        assert_eq!(
            jobs,
            [
                (12, 1),
                (24, 1),
                (24, 2002),
                (36, 1),
                (36, 2003),
                (48, 1),
                (48, 2004)
            ]
        );
        let mut weights: Vec<_> = search.cells.weights.iter().map(|&(_, k)| k).collect();
        weights.sort_unstable();
        assert_eq!(weights, [12, 24, 36, 48]);
    }

    #[test]
    fn extra_seed_angles_override_only_the_spare_jobs() {
        static JOBS: Mutex<Vec<StripJob>> = Mutex::new(Vec::new());
        let inst = rectangles();
        let four = Angles::Discrete(vec![0., 90., 180., 270.]);
        for (cell, seed) in [(vec![0., 180.], Some(four)), (vec![0., 90.], None)] {
            let opts = Options {
                threads: 16,
                lane_workers: 2,
                cell_seeds: 2,
                cell_angles: Angles::Discrete(cell),
                seed_angles: seed,
                double: 1,
                pitch: false,
                ..Default::default()
            };
            let mut search = double_search(&inst, &opts, |_, job| {
                JOBS.lock().unwrap().push(job.clone());
                Ok(rotated(job.n_sets))
            });
            search.cells().unwrap();
            let jobs = std::mem::take(&mut *JOBS.lock().unwrap());
            assert_eq!(jobs.len(), 14);
            assert_eq!(jobs.iter().filter(|j| j.warm_start.is_some()).count(), 7);
            assert_eq!(jobs.iter().filter(|j| j.seed >= 2000).count(), 3);
            for job in jobs {
                let expected = if job.seed >= 2000 {
                    opts.seed_angles.as_ref().unwrap_or(&opts.cell_angles)
                } else {
                    &opts.cell_angles
                };
                assert_eq!(&job.angles, expected, "seed {}", job.seed);
            }
        }
    }

    #[test]
    fn cell_seed_jobs_fill_only_spare_slots() {
        static JOBS: Mutex<Vec<StripJob>> = Mutex::new(Vec::new());
        let inst = rectangles();
        let mut opts = Options {
            lane_workers: 2,
            max_k: 4,
            cell_budget: Some(70.),
            pitch: false,
            ..Default::default()
        };
        let one_wave = [(4, 2004), (3, 2003), (2, 2002)];
        assert_eq!(opts.cell_seeds, 1);
        for (threads, seeds, seconds, extras) in [
            (16, 1, 70., &[][..]),
            (16, 2, 70., &one_wave[..]),
            (16, 3, 70., &one_wave[..]),
            (8, 3, 35., &one_wave[..2]),
            (2, 3, 17.5, &[][..]),
            (
                24,
                usize::MAX,
                70.,
                &[
                    (4, 2004),
                    (3, 2003),
                    (2, 2002),
                    (1, 2001),
                    (4, 3004),
                    (3, 3003),
                    (2, 3002),
                ][..],
            ),
        ] {
            opts.threads = threads;
            opts.cell_seeds = seeds;
            let mut search = double_search(&inst, &opts, |_, job| {
                JOBS.lock().unwrap().push(job.clone());
                Ok(rotated(job.n_sets))
            });
            search.cells().unwrap();
            let jobs = std::mem::take(&mut *JOBS.lock().unwrap());
            let mut actual: Vec<_> = jobs.iter().map(|job| (job.n_sets, job.seed)).collect();
            let mut expected = vec![(1, 1), (2, 1), (3, 1), (4, 1)];
            expected.extend_from_slice(extras);
            actual.sort_unstable();
            expected.sort_unstable();
            assert_eq!(actual, expected, "{threads} threads, {seeds} seeds");
            for job in jobs {
                assert_eq!(job.workers, 2);
                assert_eq!(
                    job.explore_secs,
                    seconds * f64::from(DEFAULT_EXPLORE_TIME_RATIO)
                );
                assert_eq!(
                    job.compress_secs,
                    seconds * f64::from(DEFAULT_COMPRESS_TIME_RATIO)
                );
                assert!(Arc::ptr_eq(&job.cancel, &search.cancel));
            }
        }
    }

    #[test]
    fn cell_seeds_keep_only_the_shortest_extent_per_k() {
        let inst = rectangles();
        let opts = Options {
            threads: 16,
            lane_workers: 2,
            max_k: 4,
            cell_seeds: 2,
            pitch: false,
            warm: Warm::Tiling,
            ..Default::default()
        };
        let mut search = double_search(&inst, &opts, |_, job| {
            let mut strip = match (job.n_sets, job.seed) {
                (4, 1) => row(4, 0., 60.),
                (4, 2004) => row(4, 0., 43.),
                (k, _) => rotated(k),
            };
            // Deliberately rank the two k=4 strips differently by length.
            strip.length = if job.seed == 2004 { 80. } else { 0. };
            Ok(strip)
        });
        search.cells().unwrap();
        assert_eq!(search.cells.weights.len(), 4);
        assert_eq!(
            search
                .cells
                .weights
                .iter()
                .filter(|&&(_, k)| k == 4)
                .copied()
                .collect::<Vec<_>>(),
            [(43., 4)]
        );
    }

    #[test]
    fn cell_seed_ties_keep_the_first_arrival() {
        static EXTRA_RECEIVED: (Mutex<bool>, std::sync::Condvar) =
            (Mutex::new(false), std::sync::Condvar::new());
        let inst = rectangles();
        let opts = Options {
            threads: 8,
            lane_workers: 2,
            max_k: 4,
            cell_seeds: 3,
            pitch: false,
            warm: Warm::Tiling,
            ..Default::default()
        };
        let mut search = double_search(&inst, &opts, |_, job| {
            let (received, refill) = &EXTRA_RECEIVED;
            match (job.n_sets, job.seed) {
                (3 | 4, 1) => {
                    // With three lanes, the last extra can start only after
                    // the k=4 extra finishes while these two jobs are blocked.
                    let (received, _) = refill
                        .wait_timeout_while(
                            received.lock().unwrap(),
                            Duration::from_secs(5),
                            |ready| !*ready,
                        )
                        .unwrap();
                    assert!(*received);
                    Ok(row(job.n_sets, 0., 43.))
                }
                (4, 2004) => Ok(row(4, 10., 53.)),
                (3, 2003) => {
                    *received.lock().unwrap() = true;
                    refill.notify_all();
                    Ok(rotated(3))
                }
                (k, _) => Ok(rotated(k)),
            }
        });
        search.cells().unwrap();
        let winners: Vec<_> = search
            .cells
            .weights
            .iter()
            .zip(&search.cells.solutions)
            .filter(|&(&(_, k), _)| k == 4)
            .map(|(_, cell)| extent(&inst, cell))
            .collect();
        assert_eq!(winners, [(10., 53.)]);
    }

    #[test]
    fn double_winner_uses_extent_and_breaks_ties_by_lane() {
        let mut inst = rectangles();
        inst.l = 100.;
        for (other, expected_left) in [(95., 10.), (90., 10.), (89., 0.)] {
            for reverse in [false, true] {
                let mut results = vec![(0, row(2, 10., 100.)), (1, row(2, 0., other))];
                results[0].1.last_improve_secs = 3.;
                results[0].1.elapsed_secs = 5.;
                if reverse {
                    results.reverse();
                }
                let winner = double_winner(&inst, results).unwrap();
                assert_eq!(winner.width, other.min(90.));
                assert_eq!(extent(&inst, &winner.region).0, expected_left);
                let timings = (winner.last_improve_secs, winner.elapsed_secs);
                assert_eq!(timings, if other >= 90. { (3., 5.) } else { (0., 0.) });
            }
        }
    }

    #[test]
    fn double_ab_drains_slow_lane_before_race() {
        static ACTIVE: AtomicUsize = AtomicUsize::new(0);
        static PEAK: AtomicUsize = AtomicUsize::new(0);
        static RACE: AtomicUsize = AtomicUsize::new(0);
        let opts = Options {
            strategy: Strategy::Ab,
            max_k: 1,
            threads: 3,
            lane_workers: 1,
            pitch: false,
            deadline: 18.,
            double: 1,
            double_secs: 0.1,
            ..Default::default()
        };
        let out = run(&rectangles(), &opts, Instant::now(), |_, job| {
            let active = ACTIVE.fetch_add(1, Ordering::SeqCst) + 1;
            PEAK.fetch_max(active, Ordering::SeqCst);
            let result = if job.target_length.is_some() {
                RACE.fetch_add(1, Ordering::SeqCst);
                Err("race over".into())
            } else if job.warm_start.is_none() {
                Ok(row(1, 0., 10.))
            } else if job.seed == 101 {
                // Past the former 11.5 s cutoff, still before stop at 16.5 s.
                thread::sleep(Duration::from_secs(12));
                Ok(rotated(2))
            } else {
                Err("no improvement".into())
            };
            ACTIVE.fetch_sub(1, Ordering::SeqCst);
            result
        })
        .unwrap();
        assert_eq!((out.b_n, out.attempts), (6, 1));
        assert_eq!(RACE.load(Ordering::SeqCst), opts.lanes());
        assert!(PEAK.load(Ordering::SeqCst) <= opts.lanes());
        assert_eq!(out.live_lanes.count(), 0);
    }

    #[test]
    fn double_global_cancel_before_dispatch_preserves_cells() {
        static JOBS: AtomicUsize = AtomicUsize::new(0);
        let inst = rectangles();
        let opts = Options {
            double: 1,
            ..Default::default()
        };
        let search = double_search(&inst, &opts, |_, _| {
            JOBS.fetch_add(1, Ordering::SeqCst);
            Ok(rotated(2))
        });
        let mut cells = Cells::default();
        let cold = Solution {
            placements: row(1, 0., 10.).placements,
        };
        cells.add(&inst, 1, cold.clone());
        search.cancel.store(true, Ordering::Release);
        search.double_cells(&mut cells, search.opts.double).unwrap();
        assert_eq!(JOBS.load(Ordering::SeqCst), 0);
        assert_eq!(cells.weights, [(10., 1)]);
        assert_eq!(cells.solutions.len(), 1);
        assert_eq!(emit(&inst, &cells.solutions[0]), emit(&inst, &cold));
    }

    #[test]
    fn double_running_lane_observes_global_cancel() {
        static STARTED: AtomicBool = AtomicBool::new(false);
        static CANCELLED: AtomicBool = AtomicBool::new(false);
        let opts = Options {
            max_k: 1,
            threads: 1,
            pitch: false,
            warm: Warm::Tiling,
            double: 2,
            ..Default::default()
        };
        let mut search = double_search(&rectangles(), &opts, |_, job| {
            if job.warm_start.is_none() {
                return Ok(row(1, 0., 10.));
            }
            STARTED.store(true, Ordering::Release);
            let start = Instant::now();
            while !job.cancel.load(Ordering::Acquire) && start.elapsed() < Duration::from_secs(2) {
                thread::sleep(Duration::from_millis(5));
            }
            CANCELLED.store(job.cancel.load(Ordering::Acquire), Ordering::Release);
            Err("cancelled".into())
        });
        let cancel = search.cancel.clone();
        thread::scope(|scope| {
            scope.spawn(|| {
                let start = Instant::now();
                while !STARTED.load(Ordering::Acquire) {
                    assert!(start.elapsed() < Duration::from_secs(2));
                    thread::sleep(Duration::from_millis(5));
                }
                cancel.store(true, Ordering::Release);
            });
            assert_eq!(search.cells().unwrap().unwrap().0, 4);
        });
        assert!(CANCELLED.load(Ordering::Acquire));
        assert_eq!(search.live_lanes.count(), 0);
        assert_eq!(search.cells.weights, [(10., 1)]);
    }

    #[test]
    fn double_normalizes_offset_lane_before_validation_and_ranking() {
        let opts = Options {
            max_k: 1,
            threads: 3,
            lane_workers: 1,
            pitch: false,
            warm: Warm::Tiling,
            double: 1,
            ..Default::default()
        };
        let mut search = double_search(&rectangles(), &opts, |inst, job| {
            let Some(placements) = &job.warm_start else {
                return Ok(row(1, 0., 10.));
            };
            let warm = Solution {
                placements: placements.clone(),
            };
            let (lo, hi) = extent(inst, &warm);
            assert_eq!(lo, 0.);
            assert!((hi - 21.01).abs() < 1e-8);
            let mut strip = rotated(2);
            if job.seed == 101 {
                for p in &mut strip.placements {
                    p.tx += 34.;
                }
                strip.length += 34.; // 34..45.01 extends past the 44-wide sheet.
            } else {
                strip.placements[1].tx = 18.;
                strip.length = 18.;
            }
            Ok(strip)
        });
        search.cells().unwrap().unwrap();
        let (lo, hi) = extent(&search.inst, &search.cells.solutions[1]);
        assert_eq!(lo, 0.);
        assert!((hi - 11.01).abs() < 1e-9, "winning right edge: {hi}");
    }

    #[test]
    fn double_skips_invalid_and_incomplete_results_before_ranking() {
        let opts = Options {
            max_k: 1,
            threads: 4,
            lane_workers: 1,
            pitch: false,
            warm: Warm::Tiling,
            double: 1,
            ..Default::default()
        };
        let mut search = double_search(&rectangles(), &opts, |_, job| {
            match job.seed {
                1 => Ok(row(1, 0., 10.)),
                101 => Ok(rotated(1)), // valid, but only one set
                102 => {
                    let mut invalid = rotated(3);
                    invalid.placements[2].ty = -1.; // two valid sets plus a violation
                    Ok(invalid)
                }
                _ => {
                    let mut valid = rotated(2);
                    valid.placements[1].tx = 18.;
                    valid.length = 18.;
                    Ok(valid)
                }
            }
        });
        search.cells().unwrap().unwrap();
        assert_eq!(search.cells.weights, [(10., 1), (18., 2)]);
    }

    #[test]
    fn double_chains_the_winning_region_and_keeps_both_levels() {
        static JOBS: Mutex<Vec<StripJob>> = Mutex::new(Vec::new());
        let mut inst = rectangles();
        inst.l = 2100.;
        let opts = Options {
            tile_unit: TileUnit::Fixed(1), // The fake engine starts the chain at two sets.
            max_k: 2,
            double: 2,
            double_secs: 3.5,
            stall_secs: 1.5,
            threads: 10,
            lane_workers: 3,
            pitch: false,
            warm: Warm::Tiling,
            ..Default::default()
        };
        let mut search = double_search(&inst, &opts, |_, job| {
            JOBS.lock().unwrap().push(job.clone());
            match job.seed {
                1 if job.n_sets == 2 => Ok(row(2, 20., 520.)),
                101 => Ok(row(4, 0., 990.)),
                102 => Ok(row(4, 20., 1005.)), // shortest despite the right margin
                103 => Ok(row(4, 0., 1000. + boxed_gap())),
                201..=203 => Ok(row(8, 0., 1900.)),
                _ => Err("no cell".into()),
            }
        });
        search.cells().unwrap().unwrap();
        assert_eq!(search.cells.weights, [(500., 2), (985., 4), (1900., 8)]);
        for (region, n) in search.cells.solutions[1..].iter().zip([4, 8]) {
            let ids: Vec<_> = region.placements.iter().map(|p| p.set_id).collect();
            assert_eq!(ids, (1..=n).collect::<Vec<_>>());
            assert!(region.placements.iter().all(|p| p.type_idx == 0));
        }
        let mut jobs = std::mem::take(&mut *JOBS.lock().unwrap());
        jobs.sort_by_key(|j| j.seed);
        assert_eq!(jobs.len(), 8);
        assert!(jobs.iter().all(|job| job.stall_secs == opts.stall_secs));
        for (i, job) in jobs[2..].iter().enumerate() {
            let level = i / 3 + 1;
            let (n, width, step) = if level == 1 {
                (4, 500., 490.)
            } else {
                (8, 985., 325.)
            };
            assert_eq!(job.n_sets, n);
            let poses = job.warm_start.as_ref().unwrap();
            // One horizontal rectangle per set. Check both copies independently
            // of the tiler, including their IDs and the winner's internal spacing.
            assert_eq!(poses.len(), n as usize);
            let half = n as usize / 2;
            for (index, p) in poses.iter().enumerate() {
                let x =
                    (index / half) as f64 * (width + boxed_gap()) + (index % half) as f64 * step;
                assert_eq!(p.set_id, index as u32 + 1);
                assert_eq!((p.type_idx, p.theta, p.ty), (0, 0., 0.));
                assert!((p.tx - x).abs() < 1e-9);
            }
            assert_eq!(job.seed, (100 * level + i % 3 + 1) as u64);
            assert_eq!(job.workers, 3);
            assert_eq!(job.target_length, None);
            assert!(Arc::ptr_eq(&job.cancel, &search.cancel));
            assert_eq!(
                job.explore_secs,
                3.5 * f64::from(DEFAULT_EXPLORE_TIME_RATIO)
            );
            assert_eq!(
                job.compress_secs,
                3.5 * f64::from(DEFAULT_COMPRESS_TIME_RATIO)
            );
        }
    }

    #[test]
    fn double_improves_boxed_count_and_reaches_pitch_and_warm_tiling() {
        fn engine(_: &Instance, job: &StripJob) -> Result<StripResult, String> {
            Ok(if job.warm_start.is_none() {
                row(1, 0., 10.)
            } else {
                rotated(2)
            })
        }
        let inst = rectangles();
        let mut opts = Options {
            strategy: Strategy::B,
            warm: Warm::Tiling,
            pitch: false,
            max_k: 1,
            threads: 1,
            ..Default::default()
        };
        let cold = run(&inst, &opts, Instant::now(), engine).unwrap();
        opts.double = 1;
        let merged = run(&inst, &opts, Instant::now(), engine).unwrap();
        assert_eq!((cold.b_n, merged.b_n), (4, 6));
        for pitch in [false, true] {
            opts.pitch = pitch;
            let mut search = double_search(&inst, &opts, engine);
            search.cells().unwrap().unwrap();
            let cells = &search.cells;
            assert_eq!(cells.weights.len(), 2);
            if pitch {
                assert_eq!(cells.variants.len(), 4);
                for i in [1, 3] {
                    let (k, width) = cells.variants[i];
                    assert_eq!(k, 2);
                    assert!((width - 11.01).abs() < 1e-9);
                }
            }
            let warm = cells.warm_tiling(&inst, 2).unwrap();
            assert!((extent(&inst, &warm).1 - 11.01).abs() < 1e-9);
        }
    }

    #[test]
    fn double_checks_area_bound_before_dispatch() {
        static JOBS: Mutex<Vec<u64>> = Mutex::new(Vec::new());
        // A synthetic narrow cold pair isolates the area guard from the
        // width guard. A valid pair fitting twice would also fit by area.
        for (length, limit, dispatch) in [(35., 3, false), (40., 4, true)] {
            let mut inst = rectangles();
            inst.l = length;
            inst.w = 5.;
            assert_eq!(inst.n_max(), limit);
            let opts = Options {
                threads: 1,
                double: 1,
                ..Default::default()
            };
            let search = double_search(&inst, &opts, |_, job| {
                JOBS.lock().unwrap().push(job.seed);
                Err("no improvement".into())
            });
            let mut cells = Cells::default();
            cells.add(
                &inst,
                2,
                Solution {
                    placements: rotated(2).placements,
                },
            );
            search.double_cells(&mut cells, search.opts.double).unwrap();
            let jobs = std::mem::take(&mut *JOBS.lock().unwrap());
            assert_eq!(jobs, if dispatch { vec![101] } else { vec![] });
            assert_eq!(cells.weights.len(), 1);
        }
    }

    #[test]
    fn double_stops_before_dispatch_and_preserves_accepted_cells() {
        static JOBS: Mutex<Vec<u64>> = Mutex::new(Vec::new());
        let merged = Solution {
            placements: rotated(2).placements,
        };
        let exact = extent(&rectangles(), &tile(&rectangles(), &[merged], &[0, 0])).1;
        for (case, l, levels, next) in [
            ("level limit", 44., 1, false),
            ("cancelled", 44., 2, false),
            ("reserve", 44., 2, false),
            ("too wide", exact - 1e-6, 2, false),
            ("exact fit", exact, 2, true),
        ] {
            let mut inst = rectangles();
            inst.l = l;
            let opts = Options {
                threads: 1,
                max_k: 1,
                double: levels,
                double_secs: if case == "reserve" { 56. } else { 1. },
                warm: Warm::Tiling,
                pitch: false,
                ..Default::default()
            };
            static CANCEL: AtomicBool = AtomicBool::new(false);
            CANCEL.store(case == "cancelled", Ordering::Release);
            let mut search = double_search(&inst, &opts, |_, job| {
                JOBS.lock().unwrap().push(job.seed);
                match job.seed {
                    1 => Ok(row(1, 0., 10.)),
                    101 => {
                        if CANCEL.load(Ordering::Acquire) {
                            job.cancel.store(true, Ordering::Release);
                        }
                        Ok(rotated(2))
                    }
                    _ => Err("no further improvement".into()),
                }
            });
            search.cells().unwrap().unwrap();
            let mut expected = vec![1];
            if case != "reserve" {
                expected.push(101);
            }
            if next {
                expected.push(201);
            }
            assert_eq!(
                std::mem::take(&mut *JOBS.lock().unwrap()),
                expected,
                "{case}"
            );
            assert_eq!(search.cells.weights.len(), expected.len().min(2), "{case}");
        }
    }

    #[test]
    fn double_does_not_fall_back_to_another_cold_cell() {
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        let mut inst = rectangles();
        inst.l = 39.;
        let opts = Options {
            threads: 1,
            max_k: 2,
            double: 2,
            pitch: false,
            warm: Warm::Tiling,
            ..Default::default()
        };
        for empty in [true, false] {
            let engine: Engine = if empty {
                |_, _| {
                    CALLS.fetch_add(1, Ordering::Relaxed);
                    Err("no cold result".into())
                }
            } else {
                |_, job| {
                    CALLS.fetch_add(1, Ordering::Relaxed);
                    // The better pair spans 19, so only the single can double.
                    Ok(match job.n_sets {
                        1 => row(1, 0., 10.),
                        _ => row(2, 40., 59.),
                    })
                }
            };
            let mut search = double_search(&inst, &opts, engine);
            search.cells().unwrap().unwrap();
            assert_eq!(CALLS.swap(0, Ordering::Relaxed), 2);
            assert_eq!(search.cells.weights.len(), if empty { 0 } else { 2 });
        }
    }

    #[test]
    fn double_skips_failed_lanes_without_retry_and_stops_on_rejection() {
        static JOBS: Mutex<Vec<u64>> = Mutex::new(Vec::new());
        static CASE: Mutex<&str> = Mutex::new("");
        let opts = Options {
            max_k: 1,
            threads: 3,
            lane_workers: 1,
            double: 3,
            pitch: false,
            warm: Warm::Tiling,
            ..Default::default()
        };
        for (case, accepted) in [
            ("all fail", false),
            ("all reject", false),
            ("unchanged", false),
            ("mixed reject", true),
            ("panic", true),
        ] {
            *CASE.lock().unwrap() = case;
            let mut search = double_search(&rectangles(), &opts, |_, job| {
                JOBS.lock().unwrap().push(job.seed);
                let case = *CASE.lock().unwrap();
                match (job.seed, case) {
                    (1, _) => Ok(row(1, 0., 10.)),
                    (101, "panic") => panic!("simulated merge panic"),
                    (101, "mixed reject") | (101 | 102, "all reject") => {
                        Err("warm start: rejected".into())
                    }
                    (102, "mixed reject" | "panic") => Ok(rotated(2)),
                    (_, "all fail") => Err("engine failed".into()),
                    _ => Ok(StripResult {
                        placements: job.warm_start.clone().unwrap(),
                        ..rotated(job.n_sets)
                    }),
                }
            });
            search.cells().unwrap().unwrap();
            let mut jobs = std::mem::take(&mut *JOBS.lock().unwrap());
            jobs.sort_unstable();
            let mut expected = vec![1, 101, 102];
            if accepted {
                expected.extend([201, 202]);
            }
            assert_eq!(jobs, expected, "{case}");
            assert_eq!(
                search.cells.weights.len(),
                1 + usize::from(accepted),
                "{case}"
            );
        }
    }

    mod shrink_tests {
        use super::*;
        use clap::Parser;

        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            opts: Options,
        }

        #[test]
        fn flags_and_disabled_validation() {
            let mut opts = Cli::parse_from(["test"]).opts;
            assert_eq!((opts.shrink, opts.shrink_secs), (false, 20.));
            assert_eq!(opts.shrink_plan, ShrinkPlan::Shortest);
            assert_eq!(
                Cli::parse_from(["test", "--shrink-plan", "min-need"])
                    .opts
                    .shrink_plan,
                ShrinkPlan::MinNeed
            );
            assert!(Cli::try_parse_from(["test", "--shrink-plan", "other"]).is_err());
            assert!(!Cli::parse_from(["test", "--shrink", "false"]).opts.shrink);
            let enabled =
                Cli::parse_from(["test", "--shrink", "true", "--shrink-secs", "5.5"]).opts;
            assert_eq!((enabled.shrink, enabled.shrink_secs), (true, 5.5));
            opts.deadline = 0.;
            for secs in [f64::NAN, -1., f64::INFINITY] {
                opts.shrink_secs = secs;
                assert!(
                    solve(&rectangles(), &opts)
                        .unwrap_err()
                        .starts_with("invalid time:")
                );
            }
        }

        #[test]
        fn min_need_counts_only_constructed_plans_including_duplicates() {
            for (q, copies) in [
                (0, vec![]),
                (1, vec![1]),
                (2, vec![1, 2]),
                (3, vec![1, 2, 3]),
                (4, vec![2, 3, 4]),
            ] {
                assert_eq!(shrink_copies(q).collect::<Vec<_>>(), copies);
            }
            let weights = [(100., 2), (160., 3), (10., 7)];
            // T=6: one 2-set cell leaves four (two more copies), two leave
            // two, three leave zero. One or two 3-set cells also work.
            let (pick, count) = select_shrink_plan(&weights, 6, 300., ShrinkPlan::MinNeed).unwrap();
            assert_eq!(count, 6);
            assert_eq!((pick.plan, pick.alt), (vec![0; 3], false));
            // T=4: one 3-set cell leaves an unreachable remainder.
            let (_, count) = select_shrink_plan(&weights, 4, 200., ShrinkPlan::MinNeed).unwrap();
            assert_eq!(count, 3);
            assert!(select_shrink_plan(&weights, 1, 100., ShrinkPlan::MinNeed).is_none());
        }

        #[test]
        fn min_need_ranks_complete_plans_by_relative_shrink() {
            let weights = [(100., 1), (395., 4)];
            let (short, count) =
                select_shrink_plan(&weights, 6, 590., ShrinkPlan::Shortest).unwrap();
            assert_eq!(
                (short.alt, count, short.source, short.repeats),
                (false, 1, 0, 2)
            );
            assert!((short.need - 3.51).abs() < 1e-8);
            let (pick, count) = select_shrink_plan(&weights, 6, 590., ShrinkPlan::MinNeed).unwrap();
            // The first winning prefix has four copies. The remainder reuses A twice.
            assert_eq!(
                (pick.alt, count, pick.source, pick.repeats),
                (true, 5, 0, 6)
            );
            assert_eq!(pick.plan, [0; 6]);
            assert!((pick.need - 15.05 / 6.).abs() < 1e-8);

            let weights = [(100., 1), (150., 2)];
            let (pick, count) = select_shrink_plan(&weights, 7, 550., ShrinkPlan::MinNeed).unwrap();
            assert_eq!(
                (pick.alt, count, pick.source, pick.repeats),
                (false, 7, 1, 3)
            );
            assert!((pick.need - 1.01).abs() < 1e-8);
            assert_eq!(pick.plan, exact_plan(&weights, 7).unwrap());

            let weights = [(1000., 8), (100., 3), (801. - 2. * boxed_gap(), 2)];
            // Forcing F leaves two As, which dominate F as the shrink source.
            let mut plan = vec![2];
            plan.extend(exact_plan(&weights, 6).unwrap());
            let alt = ShrinkCandidate::new(&weights, plan, 995., true);
            assert_eq!((alt.source, alt.repeats), (1, 2));
            assert!((alt.need - 3.).abs() < 1e-9);
            // W needs 5/1000, beating 3/100. At L=1100 both fit and W
            // still wins on total despite the more negative score of 2A+F.
            for length in [995., 1000., 1100.] {
                let (pick, _) =
                    select_shrink_plan(&weights, 8, length, ShrinkPlan::MinNeed).unwrap();
                assert_eq!((pick.plan, pick.alt), (vec![0], false));
                assert!((pick.need - (1000. - length)).abs() < 1e-9);
            }
        }

        #[test]
        fn min_need_breaks_ties_by_total_source_then_generation_order() {
            let weights = [(100., 1), (150., 2)];
            // At L=200, (3A-L)/300 == (A+B-L)/150. The shorter plan
            // wins even though its source has the higher index.
            let short = ShrinkCandidate::new(&weights, vec![0, 1], 200., false);
            let long = ShrinkCandidate::new(&weights, vec![0; 3], 200., true);
            assert_eq!(short.need / 150., long.need / 100.);
            assert!(short.precedes(&long, &weights, 200.));
            let (pick, _) =
                select_shrink_plan(&weights, 3, 200. - 1e-10, ShrinkPlan::MinNeed).unwrap();
            assert_eq!(pick.plan, [0; 3]); // A tiny score advantage still wins.

            let weights = [(100., 1), (100., 1)];
            for length in [99., 101.] {
                let first = ShrinkCandidate::new(&weights, vec![1], length, false);
                let later = ShrinkCandidate::new(&weights, vec![0], length, true);
                assert!(later.precedes(&first, &weights, length));
                assert!(!first.precedes(&later, &weights, length));
            }

            // Forcing two As leaves B+A in exact_plan order. Forcing three
            // As produces the same score, total and source, but a different order.
            let weights = [(110., 1), (200., 2), (399., 4)];
            let (pick, _) = select_shrink_plan(&weights, 7, 698., ShrinkPlan::MinNeed).unwrap();
            assert_eq!(pick.plan, [1, 1, 0, 1]);
        }

        #[test]
        fn admission_and_source_priority() {
            let weights = [(60., 2), (100., 3), (90., 3)];
            assert_eq!(shrink_source(&weights, &[1, 0, 0]), (0, 2));
            assert_eq!(shrink_source(&weights, &[0, 0, 1]), (0, 2));
            assert_eq!(shrink_source(&weights, &[0, 1]), (1, 1));
            assert_eq!(shrink_source(&weights, &[1, 0]), (1, 1));
            assert_eq!(shrink_source(&weights, &[2, 1]), (1, 1));
            assert_eq!(shrink_source(&weights, &[1, 2]), (1, 1));
            for (strategy, reserve) in [(Strategy::B, 0), (Strategy::Ab, 10)] {
                let mut opts = options();
                opts.strategy = strategy;
                let min = Duration::from_secs(reserve + 3);
                assert_eq!(shrink_time(&opts, min - Duration::from_nanos(1)), None);
                assert_eq!(shrink_time(&opts, min), Some(3.));
                assert_eq!(shrink_time(&opts, min + Duration::from_secs(1)), Some(4.));
                assert_eq!(
                    shrink_time(&opts, Duration::from_secs(60)),
                    Some(opts.shrink_secs)
                );
            }
        }

        fn options() -> Options {
            Options {
                strategy: Strategy::B,
                shrink: true,
                shrink_secs: 5.5,
                threads: 1,
                lane_workers: 3,
                progress: Some(Arc::default()),
                ..Default::default()
            }
        }

        fn pair(left: f64, width: f64) -> StripResult {
            let mut strip = row(2, left, left + width);
            strip.placements[1].set_id = 1;
            strip
        }

        fn upright_pair(width: f64) -> StripResult {
            let mut cell = rotated(2);
            cell.length = width;
            cell.placements[1].tx = width;
            cell
        }

        fn two_sets(width: f64) -> StripResult {
            let mut strip = pair(0., 60.);
            for mut p in pair(width - 60., 60.).placements {
                p.set_id = 2;
                strip.placements.push(p);
            }
            strip.length = width;
            strip
        }

        fn region(strip: StripResult) -> Solution {
            Solution {
                placements: strip.placements,
            }
        }

        fn fixture(length: f64, n: usize) -> (Instance, Cells, BestStore) {
            let mut inst = rectangles_with_qty(2);
            inst.l = length;
            let mut cells = Cells::default();
            cells.add(&inst, 1, region(pair(0., 100.)));
            let initial = tile(&inst, &[region(pair(0., 50.))], &vec![0; n]);
            let incumbent = checked(&inst, initial).unwrap();
            assert_eq!(incumbent.0, n);
            (inst, cells, BestStore::new(Instant::now(), n, incumbent.1))
        }

        fn assert_best(inst: &Instance, best: &BestStore, n: usize, width: f64) {
            let best = best.0.lock().unwrap();
            assert_eq!(best.n, n);
            let report = validate(inst, &emit(inst, &best.solution), Mode::Strict).unwrap();
            assert_eq!((report.ne, report.n_valid), (0, n));
            let (lo, hi) = extent(inst, &best.solution);
            assert!(
                lo.abs() < 1e-9 && (hi - width).abs() < 1e-7,
                "extent {lo}..{hi}"
            );
        }

        #[test]
        fn shrink_plan_paths() {
            static JOBS: Mutex<Vec<(u32, f64)>> = Mutex::new(Vec::new());
            for mode in [ShrinkPlan::Shortest, ShrinkPlan::MinNeed] {
                let mut opts = options();
                opts.shrink_plan = mode;
                let (inst, mut cells, best) = fixture(489.5, 4);
                cells.add(&inst, 2, region(two_sets(200.)));
                let original = cells
                    .solutions
                    .iter()
                    .map(|s| emit(&inst, s))
                    .collect::<Vec<_>>();
                let search = double_search(&inst, &opts, |_, job| {
                    JOBS.lock()
                        .unwrap()
                        .push((job.n_sets, job.target_length.unwrap()));
                    Ok(pair(0., 97.))
                });
                search.shrink(&cells, &best).unwrap();
                let jobs = std::mem::take(&mut *JOBS.lock().unwrap());
                if mode == ShrinkPlan::Shortest {
                    assert!(jobs.is_empty());
                    assert_best(&inst, &best, 4, 203.03);
                } else {
                    assert_eq!(jobs.len(), 1);
                    assert_eq!(jobs[0].0, 1);
                    assert!((jobs[0].1 - 97.092).abs() < 1e-8);
                    assert_best(&inst, &best, 5, 489.04);
                    let winner = best.0.lock().unwrap();
                    for set in winner.solution.placements.as_chunks::<2>().0 {
                        assert!((set[1].tx - set[0].tx - 87.).abs() < 1e-8);
                    }
                }
                assert_eq!(cells.weights, [(100., 1), (200., 2)]);
                assert_eq!(cells.solutions.len(), original.len());
                for (cell, before) in cells.solutions.iter().zip(original) {
                    assert_eq!(emit(&inst, cell), before);
                }

                // Exercise baseline dispatch and direct retile without time admission.
                let total = 4. * (100. + boxed_gap()) - boxed_gap();
                for length in [total - 4., total] {
                    let (inst, cells, best) = fixture(length, 3);
                    if length == total {
                        opts.shrink_secs = 0.;
                    }
                    let search = double_search(&inst, &opts, |_, _| Err("miss".into()));
                    search.shrink(&cells, &best).unwrap();
                    assert_eq!(
                        best.0.lock().unwrap().n,
                        if length == total { 4 } else { 3 }
                    );
                }
            }
        }

        #[test]
        fn shrink_plan_debug_suffix_only_on_min_need_dispatch_and_direct() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "solve::tests::shrink_tests::shrink_plan_paths",
                    "--nocapture",
                ])
                .env("HPFN_DEBUG", "1")
                .output()
                .unwrap();
            let log = String::from_utf8_lossy(&output.stderr);
            assert!(output.status.success(), "{log}");
            let lines: Vec<_> = log
                .lines()
                .filter(|s| s.starts_with("hpfn-debug: shrink"))
                .collect();
            let dispatch = "hpfn-debug: shrink target=4 k=1 m=4 width=100 need=1 qualified=false accepted=false";
            let direct = "hpfn-debug: shrink direct target=4 accepted=true";
            let skip = "hpfn-debug: shrink skip target=5 reason=need-too-large";
            let gap = boxed_gap();
            let need = ((0..5).map(|_| 100. + gap).sum::<f64>() - gap - 489.5) / 5.;
            assert_eq!(
                lines,
                [
                    skip,
                    dispatch,
                    direct,
                    skip,
                    &format!(
                        "hpfn-debug: shrink target=5 k=1 m=5 width=100 need={need} qualified=true accepted=true plan=alt cands=6"
                    ),
                    "hpfn-debug: shrink skip target=6 reason=need-too-large",
                    &format!("{dispatch} plan=shortest cands=4"),
                    &format!("{direct} plan=shortest cands=4"),
                    skip,
                ]
            );
        }

        #[test]
        fn leverage_offsets_and_chaining_keep_the_pitch_cache_private() {
            static JOBS: Mutex<Vec<StripJob>> = Mutex::new(Vec::new());
            for (length, n, left) in [
                (400., 3, 0.),
                (400., 3, 20.),
                (4100., 40, 0.),
                (4100., 40, 20.),
            ] {
                let (inst, mut cells, best) = fixture(length, n);
                cells.solutions[0] = region(pair(left, 100.));
                let opts = options();
                let mut search = double_search(&inst, &opts, |_, job| {
                    JOBS.lock().unwrap().push(job.clone());
                    let origin = job.warm_start.as_ref().unwrap()[0].tx;
                    if job.target_length.unwrap() - origin >= 99. {
                        Ok(pair(if origin == 0. { 0. } else { 70. }, 99.))
                    } else {
                        Err("target too short".into())
                    }
                });
                cells.prepare_pitch(&inst, search.stop).unwrap();
                let pitches = cells.pitches.clone();
                let warm = emit(&inst, &cells.warm_tiling(&inst, 2).unwrap());
                search.cells = Arc::new(cells);
                search.shrink(&search.cells, &best).unwrap();
                let jobs = std::mem::take(&mut *JOBS.lock().unwrap());
                assert_eq!(jobs.len(), if n == 3 { 1 } else { 2 });
                for (round, job) in jobs.iter().enumerate() {
                    let m = (n + 1 + round) as f64;
                    let origin = if round == 0 { left } else { 0. };
                    let width = if round == 0 { 100. } else { 99. };
                    let target = origin + (length - (m - 1.) * boxed_gap()) / m;
                    assert!((job.target_length.unwrap() - target).abs() < 1e-9);
                    assert_eq!(
                        (job.n_sets, job.seed, job.workers),
                        (1, 1 + 1000 * round as u64, 3)
                    );
                    assert_eq!((job.explore_secs, job.compress_secs), (5.5, 0.));
                    let poses = job.warm_start.as_ref().unwrap();
                    assert_eq!(
                        (poses.len(), poses[0].tx, poses[1].tx),
                        (2, origin, origin + width - 10.)
                    );
                }
                if n == 3 {
                    assert!((jobs[0].target_length.unwrap() - left - 99.2425).abs() < 1e-8);
                    assert_best(&inst, &best, 4, 399.03);
                } else {
                    assert_best(&inst, &best, 41, 4099.4);
                    assert!(!Arc::ptr_eq(&jobs[0].cancel, &jobs[1].cancel));
                    assert!(!jobs[1].cancel.load(Ordering::Acquire));
                }
                assert!(jobs[0].cancel.load(Ordering::Acquire));
                let progress = opts.progress.as_ref().unwrap().lock().unwrap();
                assert_eq!((progress.phase, progress.best_n), ("shrink", n + 1));
                assert_eq!(search.cells.weights, [(100., 1)]);
                assert_eq!(search.cells.solutions.len(), 2);
                assert_eq!(search.cells.pitches, pitches);
                assert_eq!(
                    emit(&inst, &search.cells.warm_tiling(&inst, 2).unwrap()),
                    warm
                );
            }
        }

        #[test]
        fn skips_and_three_percent_boundary() {
            static JOBS: Mutex<Vec<(f64, Option<f64>)>> = Mutex::new(Vec::new());
            for case in ["exact", "above", "cancel", "time", "no-plan", "area", "cap"] {
                let (mut inst, mut cells, best) = fixture(400., 3);
                let mut opts = options();
                match case {
                    "exact" | "above" => {
                        inst.l = 4. * (100. + boxed_gap()) - boxed_gap() - 12.;
                        if case == "above" {
                            inst.l -= 1e-7;
                        }
                        opts.shrink_secs = 3.;
                    }
                    "time" => opts.shrink_secs = 2.999,
                    "no-plan" => cells.weights[0].1 = 3,
                    "area" => {
                        inst.w = 0.8;
                        assert_eq!(inst.n_max(), 3);
                    }
                    "cap" => {
                        inst.l = 2_000_000.;
                        assert!(inst.n_max() > PLAN_CAP);
                        best.0.lock().unwrap().n = PLAN_CAP;
                    }
                    _ => {}
                }
                let search = double_search(&inst, &opts, |_, job| {
                    JOBS.lock()
                        .unwrap()
                        .push((job.explore_secs, job.target_length));
                    Err("miss".into())
                });
                if case == "cancel" {
                    search.cancel.store(true, Ordering::Release);
                }
                let initial = best.0.lock().unwrap().n;
                search.shrink(&cells, &best).unwrap();
                let jobs = std::mem::take(&mut *JOBS.lock().unwrap());
                if case == "exact" {
                    assert_eq!(jobs, [(3., Some(97.))]);
                } else {
                    assert!(jobs.is_empty(), "{case}");
                }
                assert_eq!(best.0.lock().unwrap().n, initial);
            }
        }

        #[test]
        fn plan_cap_reports_at_limit_before_planning() {
            // Both the cap guard and exact_plan can stop without dispatching.
            // Capture the real reason without changing other tests' environment.
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "solve::tests::shrink_tests::skips_and_three_percent_boundary",
                    "--nocapture",
                ])
                .env("HPFN_DEBUG", "1")
                .output()
                .unwrap();
            let log = String::from_utf8_lossy(&output.stderr);
            assert!(output.status.success(), "{log}");
            let expected = format!(
                "hpfn-debug: shrink skip target={} reason=at-limit",
                PLAN_CAP + 1
            );
            assert!(log.lines().any(|line| line == expected), "{log}");
        }

        #[test]
        fn direct_retile_and_cutoff_do_not_consume_a_round() {
            static SEEDS: Mutex<Vec<u64>> = Mutex::new(Vec::new());
            for case in ["zero", "negative", "cutoff", "chain"] {
                let n = if case == "chain" { 40 } else { 3 };
                let length = (0..=n).map(|_| 100. + boxed_gap()).sum::<f64>() - boxed_gap();
                let (inst, cells, best) = fixture(length + f64::from(case == "negative"), n);
                let opts = options();
                let mut search = double_search(&inst, &opts, |_, job| {
                    SEEDS.lock().unwrap().push(job.seed);
                    Err("no further gain".into())
                });
                if case == "cutoff" {
                    search.drain_until = Instant::now();
                }
                search.shrink(&cells, &best).unwrap();
                let seeds = std::mem::take(&mut *SEEDS.lock().unwrap());
                assert_eq!(seeds, if case == "chain" { vec![1] } else { vec![] });
                if case == "cutoff" {
                    assert_best(&inst, &best, 3, 152.02);
                } else {
                    assert_best(&inst, &best, n + 1, length);
                }
            }
        }

        #[test]
        fn repair_losing_one_set_rejects_both_retile_paths() {
            static CALLS: AtomicUsize = AtomicUsize::new(0);
            for (direct, shrink_plan) in [
                (true, ShrinkPlan::Shortest),
                (false, ShrinkPlan::Shortest),
                (true, ShrinkPlan::MinNeed),
                (false, ShrinkPlan::MinNeed),
            ] {
                let (inst, mut cells, best) = fixture(if direct { 405. } else { 400. }, 4);
                cells.solutions[0].placements[0].ty = -2.;
                cells.add(&inst, 2, region(two_sets(150.)));
                let opts = Options {
                    shrink_plan,
                    ..options()
                };
                let search = double_search(&inst, &opts, |_, _| {
                    CALLS.fetch_add(1, Ordering::Relaxed);
                    Ok(two_sets(148.))
                });
                let plan = exact_plan(&cells.weights, 5).unwrap();
                let mut retiled = cells.solutions.clone();
                if !direct {
                    retiled[1] = region(two_sets(148.));
                }
                let repaired = checked(&inst, tile(&inst, &retiled, &plan)).unwrap();
                assert_eq!(repaired.0, 4);
                search.shrink(&cells, &best).unwrap();
                assert_eq!(CALLS.swap(0, Ordering::Relaxed), usize::from(!direct));
                assert_eq!(
                    search.attempt.lock().unwrap().load(Ordering::Acquire),
                    !direct
                );
                assert_best(&inst, &best, 4, 203.03);
            }
        }

        #[test]
        fn strategies_doubling_and_disabled_job_lists() {
            for args in [vec!["test"], vec!["test", "--shrink-plan", "shortest"]] {
                check_job_lists(Cli::parse_from(args).opts.shrink_plan);
            }
        }

        fn check_job_lists(shrink_plan: ShrinkPlan) {
            type JobSig = (u32, u64, bool, Option<f64>, usize, Option<(f64, f64)>);
            static JOBS: Mutex<Vec<JobSig>> = Mutex::new(Vec::new());
            let mut inst = rectangles();
            inst.l = 49.5;
            for pitch in [false, true] {
                for strategy in [Strategy::A, Strategy::B, Strategy::Ab] {
                    for (shrink, double) in [(false, 0), (false, 1), (true, 0), (true, 1)] {
                        let opts = Options {
                            strategy,
                            pitch,
                            shrink,
                            shrink_plan,
                            double,
                            max_k: 1,
                            ..options()
                        };
                        let out = run(&inst, &opts, Instant::now(), |inst, job| {
                            let race = job.target_length == Some(inst.l);
                            JOBS.lock().unwrap().push((
                                job.n_sets,
                                job.seed,
                                job.warm_start.is_some(),
                                job.target_length,
                                job.workers,
                                (!race).then_some((job.explore_secs, job.compress_secs)),
                            ));
                            if race {
                                return Err("done".into());
                            }
                            if job.n_sets == 1 {
                                return Ok(row(1, 0., 10.));
                            }
                            Ok(upright_pair(if job.target_length.is_none() {
                                16.
                            } else {
                                15.5
                            }))
                        })
                        .unwrap();
                        let mut expected = Vec::new();
                        let times = |secs| {
                            Some((
                                secs * f64::from(DEFAULT_EXPLORE_TIME_RATIO),
                                secs * f64::from(DEFAULT_COMPRESS_TIME_RATIO),
                            ))
                        };
                        let mut b = 0;
                        if strategy != Strategy::A {
                            b = 4;
                            expected.push((
                                1,
                                StripJob::default().seed,
                                false,
                                None,
                                3,
                                times(opts.tile_secs()),
                            ));
                            if double > 0 {
                                b = 5;
                                expected.push((2, 101, true, None, 3, times(opts.double_secs)));
                            }
                            if shrink && double > 0 {
                                let target = (inst.l - 2. * boxed_gap()) / 3.;
                                expected.push((2, 1, true, Some(target), 3, Some((5.5, 0.))));
                            }
                        }
                        let n = if shrink && double > 0 && strategy != Strategy::A {
                            6
                        } else {
                            b.max(4)
                        };
                        if strategy != Strategy::B {
                            expected.push((n as u32 + 1, 0, true, Some(inst.l), 3, None));
                        }
                        let jobs = std::mem::take(&mut *JOBS.lock().unwrap());
                        assert_eq!(jobs.len(), expected.len(), "{strategy:?} {pitch} {jobs:?}");
                        for (mut job, want) in jobs.into_iter().zip(expected) {
                            if let (Some(a), Some(b)) = (job.3, want.3) {
                                assert!((a - b).abs() < 1e-9);
                                job.3 = Some(b);
                            }
                            assert_eq!(job, want);
                        }
                        assert_eq!((out.shelf_n, out.b_n, out.final_n), (4, b, n));
                        assert_eq!(out.attempts, u64::from(strategy != Strategy::B));
                    }
                }
            }
        }

        #[test]
        fn shelf_beats_cells_and_sets_the_target() {
            let mut inst = rectangles();
            inst.l = 40.;
            let opts = Options {
                pitch: false,
                max_k: 2,
                ..options()
            };
            let out = run(&inst, &opts, Instant::now(), |_, job| {
                if job.n_sets != 2 {
                    Err("only pairs available".into())
                } else if job.target_length.is_none() {
                    Ok(upright_pair(20.))
                } else {
                    Ok(rotated(2))
                }
            })
            .unwrap();
            assert_eq!(
                (out.shelf_n, out.b_n, out.final_n, out.attempts),
                (3, 2, 4, 0)
            );
        }

        // Block engines on individual replies. Wait for the first lane to drop its
        // job after sending to batch, so the sibling cannot overtake that result.
        type Reply = mpsc::Sender<Result<StripResult, String>>;
        type Request = (StripJob, Reply);

        fn wait_for(ready: impl Fn() -> bool) {
            let until = Instant::now() + Duration::from_secs(5);
            while !ready() {
                assert!(Instant::now() < until, "lane did not reach expected state");
                thread::yield_now();
            }
        }

        fn request(rx: &mpsc::Receiver<Request>) -> Request {
            rx.recv_timeout(Duration::from_secs(5)).unwrap()
        }

        fn controlled(
            job: &StripJob,
            tx: &Mutex<Option<mpsc::Sender<Request>>>,
        ) -> Result<StripResult, String> {
            let (reply, rx) = mpsc::channel();
            tx.lock()
                .unwrap()
                .as_ref()
                .unwrap()
                .send((job.clone(), reply))
                .unwrap();
            rx.recv_timeout(Duration::from_secs(6)).unwrap()
        }

        fn two_lanes(rx: &mpsc::Receiver<Request>, seed: u64) -> [Request; 2] {
            let mut lanes = [request(rx), request(rx)];
            lanes.sort_by_key(|(job, _)| job.seed);
            let [(a, _), (b, _)] = &lanes;
            assert_eq!((a.seed, b.seed), (seed, seed + 1));
            assert!(Arc::ptr_eq(&a.cancel, &b.cancel));
            assert!(!a.cancel.load(Ordering::Acquire));
            lanes
        }

        #[test]
        fn invalid_result_then_error_leaves_attempt_uncancelled() {
            static TX: Mutex<Option<mpsc::Sender<Request>>> = Mutex::new(None);
            let (tx, rx) = mpsc::channel();
            *TX.lock().unwrap() = Some(tx);
            let (inst, cells, best) = fixture(400., 3);
            let opts = Options {
                threads: 7,
                ..options()
            };
            let search = double_search(&inst, &opts, |_, job| controlled(job, &TX));
            thread::scope(|scope| {
                let handle = scope.spawn(|| search.shrink(&cells, &best));
                let [(slow, second), (fast, first)] = two_lanes(&rx, 1);
                let refs = Arc::strong_count(&fast.cancel);
                first.send(Ok(pair(0., 11.))).unwrap(); // Overlapping rectangles.
                wait_for(|| Arc::strong_count(&fast.cancel) < refs);
                second.send(Err("miss".into())).unwrap();
                handle.join().unwrap().unwrap();
                // Neither reply can legitimately cancel, even after both are received.
                assert!(Arc::ptr_eq(&slow.cancel, &search.attempt.lock().unwrap()));
                assert!(!slow.cancel.load(Ordering::Acquire));
                assert_best(&inst, &best, 3, 152.02);
            });
        }

        #[test]
        fn receive_order_strict_hits_failures_and_tolerance() {
            static TX: Mutex<Option<mpsc::Sender<Request>>> = Mutex::new(None);
            let opts = Options {
                threads: 7,
                ..options()
            };
            for case in [
                "empty",
                "incomplete",
                "invalid",
                "extra-incomplete",
                "wide",
                "over",
                "equal",
                "first",
                "warm",
                "panic",
                "fail",
            ] {
                let (inst, cells, best) = fixture(400., 3);
                let (tx, rx) = mpsc::channel();
                *TX.lock().unwrap() = Some(tx);
                let search = double_search(&inst, &opts, |_, job| controlled(job, &TX));
                thread::scope(|scope| {
                    let handle = scope.spawn(|| search.shrink(&cells, &best));
                    let [(slow, second), (fast, first)] = two_lanes(&rx, 1);
                    assert!(Arc::ptr_eq(&slow.cancel, &search.attempt.lock().unwrap()));
                    let limit = fast.target_length.unwrap() + 1e-9;
                    let refs = Arc::strong_count(&fast.cancel);
                    let mut strip = pair(0., 99.);
                    match case {
                        "empty" => strip.placements.clear(),
                        "incomplete" => strip.placements.truncate(1),
                        "invalid" => strip.placements[1].tx = 1.,
                        "extra-incomplete" => {
                            let mut extra = strip.placements[0].clone();
                            extra.set_id = 2;
                            extra.tx = 40.;
                            strip.placements.push(extra);
                        }
                        "wide" => strip = pair(0., 100.),
                        "over" => strip = pair(0., limit + 1e-10),
                        "equal" => strip = pair(0., limit),
                        _ => {}
                    }
                    match case {
                        "warm" | "fail" => first.send(Err("warm start: rejected".into())).unwrap(),
                        "panic" => drop(first),
                        _ => first.send(Ok(strip)).unwrap(),
                    }
                    wait_for(|| Arc::strong_count(&fast.cancel) < refs);
                    if matches!(case, "first" | "equal") {
                        wait_for(|| slow.cancel.load(Ordering::Acquire));
                    } else {
                        assert!(!slow.cancel.load(Ordering::Acquire), "{case}");
                    }
                    assert!(!handle.is_finished());
                    if case == "fail" {
                        second.send(Err("miss".into())).unwrap();
                    } else {
                        second.send(Ok(pair(0., 98.))).unwrap();
                    }
                    handle.join().unwrap().unwrap();
                    assert!(rx.try_recv().is_err());
                    assert_eq!(slow.cancel.load(Ordering::Acquire), case != "fail");
                    match case {
                        // At tolerance, four copies overshoot the strict border by 4e-9.
                        "fail" | "equal" => assert_best(&inst, &best, 3, 152.02),
                        "first" => assert_best(&inst, &best, 4, 399.03),
                        _ => assert_best(&inst, &best, 4, 395.03),
                    }
                });
            }
        }

        #[test]
        fn cancelled_siblings_drain_before_next_round_and_race() {
            static TX: Mutex<Option<mpsc::Sender<Request>>> = Mutex::new(None);
            let (tx, rx) = mpsc::channel();
            *TX.lock().unwrap() = Some(tx);
            let (inst, cells, best) = fixture(4100., 40);
            let opts = Options {
                strategy: Strategy::Ab,
                threads: 7,
                ..options()
            };
            let search = double_search(&inst, &opts, |_, job| controlled(job, &TX));
            thread::scope(|scope| {
                let handle = scope.spawn(|| {
                    search.shrink(&cells, &best).unwrap();
                    search.race(&best, Solution::default()).unwrap()
                });
                let mut previous = search.cancel.clone();
                for (seed, width) in [(1, 99.), (1001, 96.)] {
                    let [(slow, second), (fast, first)] = two_lanes(&rx, seed);
                    assert!(!Arc::ptr_eq(&previous, &fast.cancel));
                    previous = fast.cancel;
                    first.send(Ok(pair(0., width))).unwrap();
                    wait_for(|| slow.cancel.load(Ordering::Acquire));
                    assert!(rx.recv_timeout(Duration::from_millis(30)).is_err());
                    assert_eq!(search.live_lanes.count(), 1);
                    second.send(Ok(pair(0., 95.))).unwrap();
                }
                // 43 copies of width 96 still fit the 3% admission rule.
                let [(a, first), (_, second)] = two_lanes(&rx, 2001);
                assert!(!Arc::ptr_eq(&previous, &a.cancel));
                first.send(Err("miss".into())).unwrap();
                second.send(Err("miss".into())).unwrap();
                for (job, reply) in two_lanes(&rx, 0) {
                    assert!(!Arc::ptr_eq(&a.cancel, &job.cancel));
                    assert_eq!((job.n_sets, job.target_length), (43, Some(inst.l)));
                    reply.send(Err("done".into())).unwrap();
                }
                assert_eq!(handle.join().unwrap(), 1);
                assert_eq!(search.live_lanes.count(), 0);
                assert_best(&inst, &best, 42, 4073.41);
            });
        }

        #[test]
        fn ab_race_publishes_the_new_best_after_draining_the_winner() {
            static TX: Mutex<Option<mpsc::Sender<Request>>> = Mutex::new(None);
            let (tx, rx) = mpsc::channel();
            *TX.lock().unwrap() = Some(tx);
            let mut inst = rectangles();
            inst.l = 40.;
            let opts = Options {
                strategy: Strategy::Ab,
                pitch: false,
                max_k: 2,
                threads: 7,
                ..options()
            };
            thread::scope(|scope| {
                let handle = scope.spawn(|| {
                    run(&inst, &opts, Instant::now(), |_, job| {
                        if job.target_length.is_some() {
                            controlled(job, &TX)
                        } else if job.n_sets == 2 {
                            Ok(upright_pair(20.))
                        } else {
                            Err("no single".into())
                        }
                    })
                });
                let [(slow, second), (_, first)] = two_lanes(&rx, 1);
                first.send(Ok(rotated(2))).unwrap();
                wait_for(|| slow.cancel.load(Ordering::Acquire));
                assert!(rx.recv_timeout(Duration::from_millis(30)).is_err());
                second.send(Err("cancelled".into())).unwrap();
                for (job, reply) in two_lanes(&rx, 0) {
                    let progress = opts.progress.as_ref().unwrap().lock().unwrap();
                    assert_eq!((progress.phase, progress.best_n), ("race", 4));
                    assert_eq!((job.n_sets, job.target_length), (5, Some(40.)));
                    assert!(!Arc::ptr_eq(&slow.cancel, &job.cancel));
                    reply.send(Err("done".into())).unwrap();
                }
                let out = handle.join().unwrap().unwrap();
                assert_eq!((out.b_n, out.final_n, out.attempts), (2, 4, 1));
                let events: Vec<_> = out.trace.iter().map(|e| (e.phase, e.n)).collect();
                assert_eq!(
                    events,
                    [
                        ("shelf", out.shelf_n),
                        ("cells_end", out.shelf_n),
                        ("shrink", 4),
                        ("shrink_end", 4),
                        ("race_end", 4)
                    ]
                );
                assert_eq!(out.best_ms, out.trace[2].ms);
            });
        }

        #[test]
        fn deadline_and_late_lane_preserve_the_incumbent() {
            static TX: Mutex<Option<mpsc::Sender<Request>>> = Mutex::new(None);
            for late in [false, true] {
                let (tx, rx) = mpsc::channel();
                *TX.lock().unwrap() = Some(tx);
                let (inst, cells, best) = fixture(4100., 40);
                let opts = options();
                let mut search = double_search(&inst, &opts, |_, job| controlled(job, &TX));
                search.stop = Instant::now() + Duration::from_millis(3250);
                search.drain_until = search.stop + Duration::from_millis(500);
                thread::scope(|scope| {
                    let handle = scope.spawn(|| search.shrink(&cells, &best));
                    let (job, reply) = request(&rx);
                    thread::sleep(search.stop.saturating_duration_since(Instant::now()));
                    search.cancel.store(true, Ordering::Release);
                    search
                        .attempt
                        .lock()
                        .unwrap()
                        .store(true, Ordering::Release);
                    assert!(job.cancel.load(Ordering::Acquire));
                    if late {
                        handle.join().unwrap().unwrap();
                        assert_eq!(search.live_lanes.count(), 1);
                        reply.send(Ok(pair(0., 99.))).unwrap();
                        wait_for(|| search.live_lanes.count() == 0);
                    } else {
                        reply.send(Ok(pair(0., 99.))).unwrap();
                        handle.join().unwrap().unwrap();
                    }
                    assert!(rx.try_recv().is_err());
                    assert_best(&inst, &best, 40, 2039.39);
                });
            }
        }
    }

    #[test]
    fn shortest_cell_greedy_loses_one_set() {
        let plan = knapsack(&[(300., 1), (590., 2)], 6001.01, 30);
        assert_eq!(plan, vec![1; 10]);
        assert!(knapsack(&[(300., 1)], 301., 1).is_empty());
    }

    #[test]
    fn experiment_defaults_and_cell_limits() {
        let opts = Options::default();
        assert_eq!((opts.max_k, opts.warm), (4, Warm::Stack));
        for max_k in [0, 9] {
            let opts = Options {
                max_k,
                deadline: 0.,
                ..Default::default()
            };
            assert!(solve(&rectangles(), &opts).unwrap_err().contains("max-k"));
        }
    }

    #[test]
    fn exact_plan_reuses_the_shortest_combination() {
        let cells = [(100., 1), (190., 2), (290., 3)];
        assert_eq!(exact_plan(&cells, 4), Some(vec![1, 1]));
        // Two shorter singles cost more once each cell pays its gap.
        assert_eq!(exact_plan(&[(100., 1), (200.5, 2)], 2), Some(vec![1]));
        assert_eq!(exact_plan(&[(190., 2)], 3), None);
    }

    fn assert_inside(inst: &Instance, poses: &[Placement]) {
        for p in poses {
            let b = bounds(inst, p);
            assert!(p.tx + b.lo[0] >= 0. && p.tx + b.hi[0] <= inst.l);
            assert!(p.ty + b.lo[1] >= 0. && p.ty + b.hi[1] <= inst.w);
        }
    }

    #[test]
    fn squeeze_scales_translations_and_clamps_rotated_edges() {
        let inst = rectangles();
        let mut poses = rotated(2).placements;
        poses[1].tx = 22.;
        poses.push(Placement {
            type_idx: 0,
            set_id: 3,
            theta: 0.,
            tx: 78.,
            ty: 2.,
        });
        // Right edge 88 gives scale 1/2. Both outer pieces need clamping.
        let result = squeeze(&inst, Solution { placements: poses }).unwrap();
        assert_inside(&inst, &result);
        assert_eq!([result[0].tx, result[1].tx, result[2].tx], [5., 11., 34.]);
        assert_eq!(result[0].theta, std::f64::consts::FRAC_PI_2);
        assert_eq!(result[2].ty, 2.);
        let fitting = Solution { placements: result };
        let before = emit(&inst, &fitting);
        let placements = squeeze(&inst, fitting).unwrap();
        assert_eq!(emit(&inst, &Solution { placements }), before);
    }

    #[test]
    fn squeeze_rejects_poses_that_cannot_fit_by_shifting_x() {
        let mut inst = rectangles();
        let mut sol = Solution {
            placements: rotated(1).placements,
        };
        sol.placements[0].ty = 2.;
        assert!(squeeze(&inst, sol.clone()).is_none());
        sol.placements[0].ty = 0.;
        inst.l = 4.;
        assert!(squeeze(&inst, sol).is_none());
    }

    #[test]
    fn race_uses_exact_tiling_or_squeezes_the_stack() {
        static JOBS: Mutex<Vec<u32>> = Mutex::new(Vec::new());
        static WARM: Mutex<Option<Vec<Placement>>> = Mutex::new(None);
        let inst = rectangles();
        for (strategy, max_k, warm) in [
            (Strategy::A, 4, Warm::Tiling),  // cells skipped
            (Strategy::Ab, 1, Warm::Tiling), // no successful cells
            (Strategy::Ab, 2, Warm::Tiling), // only pairs, target seven
            (Strategy::Ab, 5, Warm::Stack),
            (Strategy::Ab, 5, Warm::Squeeze),
            (Strategy::Ab, 5, Warm::Tiling),
        ] {
            let opts = Options {
                strategy,
                max_k,
                warm,
                threads: 1,
                ..Default::default()
            };
            let out = run(&inst, &opts, Instant::now(), |_, job| {
                if job.target_length.is_some() {
                    *WARM.lock().unwrap() = job.warm_start.clone();
                } else {
                    JOBS.lock().unwrap().push(job.n_sets);
                    if matches!(job.n_sets, 2 | 5) {
                        return Ok(rotated(job.n_sets));
                    }
                }
                Err("no candidate".into())
            })
            .unwrap();
            let count = if strategy == Strategy::A { 0 } else { max_k };
            let jobs = std::mem::take(&mut *JOBS.lock().unwrap());
            assert_eq!(jobs, (1..=count as u32).collect::<Vec<_>>());
            let poses = WARM.lock().unwrap().take().unwrap();
            let target = out.final_n + 1;
            assert_eq!(poses.len(), target);
            for (i, p) in poses.iter().enumerate() {
                assert_eq!(p.set_id as usize, i + 1);
            }
            if warm != Warm::Stack {
                assert_inside(&inst, &poses);
            }
            if warm == Warm::Tiling && max_k == 5 {
                // The eight-set plan repeats pairs. Stacking adds a horizontal piece.
                assert_eq!(target, 8);
                assert!(poses.iter().all(|p| p.theta == std::f64::consts::FRAC_PI_2));
            } else {
                let shelf = shelf::solve(&inst);
                let placements =
                    warm_start(&inst, &out.solution, &shelf, out.final_n, target).unwrap();
                let expected = if warm == Warm::Stack {
                    placements
                } else {
                    squeeze(&inst, Solution { placements }).unwrap()
                };
                let render = |placements| emit(&inst, &Solution { placements });
                assert_eq!(render(poses), render(expected));
            }
        }
    }

    #[test]
    fn actual_edges_and_ids_across_offset_cells() {
        let inst = parse_instance(
            r#"{"L":6000,"W":1500,"pieces":[
            {"id":"p","quantity":1,"vertices":[[100,300],[140,300],[140,310],[100,310]]}
        ]}"#,
        )
        .unwrap();
        let cell = |tx| Solution {
            placements: vec![Placement {
                type_idx: 0,
                set_id: 1,
                theta: 0.,
                tx,
                ty: 0.,
            }],
        };
        let sol = tile(&inst, &[cell(25.), cell(-99.)], &[0, 1]);
        let r = validate(&inst, &emit(&inst, &sol), Mode::Strict).unwrap();
        assert_eq!((r.n_valid, r.ne), (2, 0));
        assert!((1.01..1.010001).contains(&r.min_gap));
    }

    #[test]
    fn extra_sets_are_complete_and_within_height() {
        let mut inst = training();
        let shelf = shelf::solve(&inst);
        for target in [26, 28] {
            inst.l = 6000.;
            let placements = warm_start(&inst, &shelf, &shelf, 25, target).unwrap();
            let sol = Solution { placements };
            let (_, right) = extent(&inst, &sol);
            assert!(right > inst.l);
            inst.l = right.ceil();
            let r = validate(&inst, &emit(&inst, &sol), Mode::Strict).unwrap();
            assert_eq!((r.n_valid, r.ne), (target, 0));
        }
    }

    #[test]
    fn lane_budget() {
        let mut opts = Options {
            threads: 8,
            ..Default::default()
        };
        assert_eq!(opts.lanes(), 3);
        opts.threads = 1;
        assert_eq!(opts.lanes(), 1);
    }

    #[test]
    fn watchdog_returns_shelf_even_if_lane_ignores_cancel() {
        static STARTED: AtomicBool = AtomicBool::new(false);
        let opts = Options {
            strategy: Strategy::A,
            deadline: 2.,
            threads: 1,
            ..Default::default()
        };
        let inst = training();
        let start = Instant::now();
        let r = run(&inst, &opts, start, |_, _| {
            STARTED.store(true, Ordering::Release);
            thread::sleep(Duration::from_secs(3));
            panic!("simulated late lane panic")
        })
        .unwrap();
        assert!(STARTED.load(Ordering::Acquire));
        assert!(start.elapsed() < Duration::from_millis(2500));
        assert_eq!(r.final_n, 25);
        assert_eq!(r.live_lanes.count(), 1);
        let returned = Instant::now();
        while r.live_lanes.count() != 0 {
            assert!(returned.elapsed() < Duration::from_secs(2));
            thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn real_lanes_quiesce_within_two_seconds_of_return() {
        static ACTIVE: AtomicUsize = AtomicUsize::new(0);
        static STARTED: AtomicUsize = AtomicUsize::new(0);
        for strategy in [Strategy::B, Strategy::Ab] {
            let opts = Options {
                strategy,
                threads: 8,
                deadline: if strategy == Strategy::B { 2.5 } else { 11.5 },
                cell_secs: 2.,
                ..Default::default()
            };
            let inst = read_instance("data/train/set_000020.json").unwrap();
            let start = Instant::now();
            let outcome = run(&inst, &opts, start, |inst, job| {
                STARTED.fetch_add(1, Ordering::SeqCst);
                assert!(ACTIVE.fetch_add(1, Ordering::SeqCst) < 3);
                let r = solve_strip(inst, job);
                ACTIVE.fetch_sub(1, Ordering::SeqCst);
                r
            })
            .unwrap();
            let returned = Instant::now();
            let started = STARTED.swap(0, Ordering::SeqCst);
            if strategy == Strategy::B {
                assert_eq!(started, 3);
            } else {
                assert!(started >= 7 && outcome.attempts > 0);
            }
            let live_at_return = ACTIVE.load(Ordering::SeqCst);
            while ACTIVE.load(Ordering::SeqCst) != 0 {
                assert!(
                    returned.elapsed() < Duration::from_secs(2),
                    "{strategy:?} still active"
                );
                thread::sleep(Duration::from_millis(5));
            }
            eprintln!(
                "{strategy:?}: {started} jobs, returned at {:?}, idle at {:?}",
                returned - start,
                start.elapsed()
            );
            if strategy == Strategy::Ab {
                assert_eq!(live_at_return, 0, "race overlapped the next bench file");
            }
        }
    }
}
