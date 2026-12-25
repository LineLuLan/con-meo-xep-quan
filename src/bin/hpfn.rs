use clap::{CommandFactory, FromArgMatches, Parser, Subcommand, ValueEnum, parser::ValueSource};
use hpfn::{
    Instance, Solution, cell,
    engine::{Angles, StripJob, parse_angles, solve_strip},
    geom::Point,
    io::{emit, read_instance},
    lattice,
    sheet::Shape,
    shelf,
    solve::{LiveLanes, Options, format_trace, solve_from},
    squeeze::{SqueezeOptions, read_layout, squeeze},
    validate::{Mode, Report, repair, validate},
};
use serde::Deserialize;
use sparrow::consts::{DEFAULT_COMPRESS_TIME_RATIO, DEFAULT_EXPLORE_TIME_RATIO};
use std::{
    collections::{HashMap, HashSet},
    fs,
    io::{ErrorKind, Write},
    num::NonZeroUsize,
    path::{Path, PathBuf},
    process::{self, ExitCode},
    thread,
    time::{Duration, Instant},
};

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    action: Action,
}

#[derive(clap::Args)]
struct Timing {
    /// Use a time preset between 10 and 300 seconds.
    #[arg(long, value_name = "SECS", conflicts_with_all = ["deadline", "cell_budget", "squeeze_secs", "double", "double_secs"])]
    time: Option<f64>,
}

impl Cli {
    fn resolve(matches: &clap::ArgMatches) -> clap::error::Result<Self> {
        let mut cli = Self::from_arg_matches(matches)?;
        if let Action::Solve {
            timing, options, ..
        }
        | Action::Bench {
            timing, options, ..
        } = &mut cli.action
            && let Some(secs) = timing.time
        {
            let preset = Options::timed(secs).map_err(|message| {
                Self::command().error(clap::error::ErrorKind::ValueValidation, message)
            })?;
            let (_, args) = matches.subcommand().unwrap();
            let typed = |id| args.value_source(id) == Some(ValueSource::CommandLine);
            // The five conflicting fields belong to the preset.
            options.deadline = preset.deadline;
            options.cell_budget = preset.cell_budget;
            options.squeeze_secs = preset.squeeze_secs;
            options.double = preset.double;
            options.double_secs = preset.double_secs;
            if ![
                "period_secs",
                "period_ends_secs",
                "period_cell_budget",
                "period_double",
                "max_k",
            ]
            .into_iter()
            .any(typed)
            {
                options.free_split = preset.free_split;
            }
            if !typed("max_k") {
                options.max_k = preset.max_k;
                options.limited_max_k = preset.limited_max_k;
            }
            if !typed("period_secs") {
                options.period_secs = preset.period_secs;
            }
            if !typed("period_ends_secs") {
                options.period_ends_secs = preset.period_ends_secs;
            }
            if !typed("period_cell_budget") {
                options.period_cell_budget = preset.period_cell_budget;
            }
            if !typed("period_double") {
                options.period_double = preset.period_double;
            }
            if !typed("keep_going") {
                options.keep_going = preset.keep_going;
            }
            if !typed("race_secs") {
                options.race_secs = preset.race_secs;
            }
            if !typed("symmetric_cells") {
                options.symmetric_cells = preset.symmetric_cells;
            }
            if !typed("tile_keep") && !options.shrink && options.reach_secs <= 0. {
                options.tile_keep = preset.tile_keep;
            }
            if !typed("squeeze_starts") {
                options.squeeze_starts = preset.squeeze_starts;
            }
        }
        Ok(cli)
    }
}

#[derive(Subcommand)]
enum Action {
    /// Build per-type lattice blocks and finish a fixed number of sets.
    Bytype(BytypeArgs),
    /// Fill a sheet with a certified periodic middle and two searched ends.
    Weave {
        input: PathBuf,
        pattern: PathBuf,
        #[command(flatten)]
        options: hpfn::weave::Options,
        #[arg(short)]
        output: PathBuf,
    },
    /// Search one repeating block with optional end walls.
    Wrap {
        input: PathBuf,
        #[arg(long)]
        sets: u32,
        #[arg(long)]
        secs: f64,
        #[arg(long, default_value_t = StripJob::default().seed)]
        seed: u64,
        #[arg(long)]
        symmetric: bool,
        /// Limit the inflated block length to the period plus MM.
        #[arg(long, value_name = "MM", allow_hyphen_values = true)]
        slack: Option<f32>,
        #[arg(short)]
        output: PathBuf,
    },
    Strip {
        input: PathBuf,
        #[arg(long)]
        sets: u32,
        #[arg(long)]
        secs: f64,
        #[arg(long, default_value_t = StripJob::default().workers)]
        workers: usize,
        #[arg(long, default_value_t = StripJob::default().seed)]
        seed: u64,
        #[arg(long, default_value = "continuous", value_parser = parse_angles)]
        angles: Angles,
        /// Pair sets by a half-turn about the block centre.
        #[arg(long)]
        symmetric: bool,
        #[arg(short)]
        output: PathBuf,
    },
    Solve {
        input: PathBuf,
        #[arg(short)]
        output: PathBuf,
        #[command(flatten)]
        timing: Timing,
        #[command(flatten)]
        options: Options,
    },
    Bench {
        dir: PathBuf,
        #[arg(long, default_value = "20")]
        step: NonZeroUsize,
        #[arg(long)]
        limit: Option<usize>,
        #[arg(long)]
        csv: PathBuf,
        /// Save each layout as a contest JSON file in this directory.
        #[arg(long)]
        out_dir: Option<PathBuf>,
        /// Reuse saved layouts that pass strict validation.
        #[arg(long, requires = "out_dir")]
        resume: bool,
        #[command(flatten)]
        timing: Timing,
        #[command(flatten)]
        options: Options,
    },
    /// Compact a saved contest layout against a moving right wall.
    Squeeze(SqueezeArgs),
    /// Compact a repeating block under periodic horizontal boundaries.
    Cell {
        input: PathBuf,
        layout: PathBuf,
        #[arg(long)]
        secs: f64,
        #[arg(long)]
        seed: u64,
        #[arg(long, default_value_t = 1)]
        workers: usize,
        #[arg(short)]
        output: PathBuf,
    },
    Validate {
        input: PathBuf,
        output: PathBuf,
        #[arg(long, value_enum, default_value = "checker")]
        mode: Mode,
        #[arg(long)]
        json: bool,
    },
    /// Render a contest layout as an SVG image.
    Svg {
        input: PathBuf,
        output: PathBuf,
        #[arg(short = 'o', value_name = "FILE")]
        svg: PathBuf,
    },
    Batch {
        dir: PathBuf,
        #[arg(short)]
        output: PathBuf,
        #[arg(long)]
        csv: PathBuf,
    },
}

#[derive(clap::Args)]
struct BytypeArgs {
    input: PathBuf,
    #[arg(long)]
    sets: u32,
    #[arg(long)]
    secs: f64,
    #[arg(long, default_value_t = StripJob::default().workers)]
    workers: usize,
    #[arg(long, default_value_t = StripJob::default().seed)]
    seed: u64,
    #[arg(long, default_value_t = 14000.)]
    big_area: f64,
    #[arg(long, value_enum, default_value = "sparrow")]
    finish: Finish,
    #[arg(long)]
    lattice_only: bool,
    /// Force the original full-width lattice blocks.
    #[arg(long)]
    plain: bool,
    #[arg(short)]
    output: PathBuf,
}

#[derive(Clone, Copy, ValueEnum)]
enum Finish {
    Sparrow,
    Squeeze,
}

fn run_bytype(args: BytypeArgs, start: Instant) -> Result<bool, String> {
    let budget = Duration::try_from_secs_f64(args.secs).map_err(|e| format!("--secs: {e}"))?;
    let end = start.checked_add(budget).ok_or("deadline out of range")?;
    let stop = end - Duration::from_millis(750).min(budget / 5);
    let n = args.sets;
    let inst = read_instance(args.input)?;
    inst.require_rectangle()?;
    // Strip optimization polls between strikes. Bound the wait as well as
    // its internal timers. Only the main thread may write the output file.
    let (tx, rx) = std::sync::mpsc::channel();
    let work = move || -> Result<_, String> {
        let job = StripJob {
            n_sets: n,
            workers: args.workers,
            seed: args.seed,
            ..Default::default()
        };
        let build = if args.plain {
            lattice::build_plain
        } else {
            lattice::build
        };
        let warm = build(&inst, &job, args.big_area, stop)?;
        for ((i, l), block) in warm.lattices.iter().zip(&warm.blocks) {
            let kind = if l.alternating {
                "alternating"
            } else {
                "single"
            };
            println!(
                "lattice: id={} kind={kind} angle_deg={:.4} per_column={:.2} py={:.4} col_pitch={:.4} interior={:.2}% in_sheet={:.2}%",
                inst.types()[*i].id,
                l.angle.to_degrees(),
                l.per_column,
                l.py,
                l.col_pitch(),
                100. * l.interior,
                100. * l.in_sheet,
            );
            let fillers = block
                .fillers
                .iter()
                .map(|&(j, count)| format!("{}x{count}", inst.types()[j].id))
                .collect::<Vec<_>>()
                .join(",");
            println!(
                "block: id={} rows={} main={} leftover_mm={:.3} fillers={fillers} small_sets={}",
                inst.types()[*i].id,
                block.rows,
                block.main,
                block.leftover_mm,
                block.small_sets
            );
        }
        let warm_len = warm.length;
        let mut solution = warm.solution;
        let mut final_len = warm_len;
        if !args.lattice_only && warm_len > inst.l && Instant::now() < stop {
            match args.finish {
                Finish::Sparrow => {
                    // Allow initial wall advances but limit disruptive exploration.
                    let secs = stop.saturating_duration_since(Instant::now()).as_secs_f64();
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
                Finish::Squeeze => {
                    let result = squeeze(
                        &inst,
                        &solution,
                        inst.l,
                        &SqueezeOptions::default(),
                        &|| Instant::now() >= stop,
                    );
                    final_len = result.len;
                    solution = result.solution;
                }
            }
        }
        let fits = final_len <= inst.l;
        let output = if fits && !args.lattice_only {
            let (text, report) = checked_output(&inst, solution)?;
            if report.n_valid != n as usize {
                return Err(format!(
                    "strict validation retained only {} of {n} sets",
                    report.n_valid
                ));
            }
            Some((text, report))
        } else {
            None
        };
        Ok((
            warm_len,
            final_len,
            fits,
            warm.lattice_secs,
            warm.plan,
            output,
        ))
    };
    thread::spawn(move || {
        let _ = tx.send(work());
    });
    let (warm_len, final_len, fits, lattice_secs, plan, output) = rx
        .recv_timeout(end.saturating_duration_since(Instant::now()))
        .map_err(|e| format!("bytype: {e}"))??;
    if let Some((text, _)) = &output {
        write(&args.output, text)?;
    }
    println!(
        "bytype: n={n} plan={plan} warm_len={warm_len:.3} final_len={final_len:.3} fits={fits} lattice_secs={lattice_secs:.3} secs={:.3}",
        start.elapsed().as_secs_f64()
    );
    if let Some((_, report)) = output {
        print_report(&report);
    }
    Ok(fits)
}

#[derive(clap::Args)]
struct SqueezeArgs {
    input: PathBuf,
    layout: PathBuf,
    #[arg(short)]
    output: PathBuf,
    #[arg(long, default_value_t = 0.)]
    target_len: f64,
    #[arg(long, default_value_t = 20.)]
    secs: f64,
    #[arg(long)]
    max_set: Option<u32>,
    #[arg(long, default_value_t = SqueezeOptions::default().step)]
    step: f64,
    #[arg(long, default_value_t = SqueezeOptions::default().min_step)]
    min_step: f64,
    #[arg(long, default_value_t = SqueezeOptions::default().max_sweeps)]
    max_sweeps: usize,
    #[arg(long, default_value_t = SqueezeOptions::default().rot_scale)]
    rot_scale: f64,
    #[arg(long, default_value_t = SqueezeOptions::default().relax)]
    relax: f64,
    #[arg(long, default_value_t = SqueezeOptions::default().skin)]
    skin: f64,
    #[arg(long, default_value_t = SqueezeOptions::default().gap_margin)]
    gap_margin: f64,
}

fn run_squeeze(args: SqueezeArgs) -> Result<bool, String> {
    let budget = Duration::try_from_secs_f64(args.secs).map_err(|e| format!("--secs: {e}"))?;
    for (name, value) in [
        ("target-len", args.target_len),
        ("rot-scale", args.rot_scale),
        ("skin", args.skin),
        ("gap-margin", args.gap_margin),
    ] {
        if !value.is_finite() || value < 0. {
            return Err(format!("--{name} must be finite and nonnegative"));
        }
    }
    for (name, value) in [
        ("step", args.step),
        ("min-step", args.min_step),
        ("relax", args.relax),
    ] {
        if !value.is_finite() || value <= 0. {
            return Err(format!("--{name} must be finite and positive"));
        }
    }
    let inst = read_instance(&args.input)?;
    inst.require_rectangle()?;
    let text =
        fs::read_to_string(&args.layout).map_err(|e| format!("{}: {e}", args.layout.display()))?;
    let mut sol = read_layout(&inst, &text)?;
    if let Some(k) = args.max_set {
        sol.placements.retain(|p| p.set_id <= k);
    }
    let opts = SqueezeOptions {
        step: args.step,
        min_step: args.min_step,
        max_sweeps: args.max_sweeps,
        rot_scale: args.rot_scale,
        relax: args.relax,
        skin: args.skin,
        gap_margin: args.gap_margin,
        ..Default::default()
    };
    let start = Instant::now();
    let r = squeeze(&inst, &sol, args.target_len, &opts, &|| {
        start.elapsed() >= budget
    });
    let secs = start.elapsed().as_secs_f64();
    let output = emit(&inst, &r.solution);
    let report = validate(&inst, &output, Mode::Strict)?;
    let gain = r.start_len - r.len;
    let pct = if r.start_len > 0. {
        100. * gain / r.start_len
    } else {
        0.
    };
    println!(
        "squeeze: pieces={} sets={} start_len={:.3} len={:.3} gain_mm={:.3} gain_pct={:.3} steps_ok={} steps_failed={} sweeps={} rebuilds={} secs={:.2} reached={}",
        r.solution.placements.len(),
        report.n_total,
        r.start_len,
        r.len,
        gain,
        pct,
        r.steps_ok,
        r.steps_failed,
        r.sweeps,
        r.rebuilds,
        secs,
        r.reached
    );
    print_report(&report);
    if inst.has_limits() && report.ne != 0 {
        return Ok(false);
    }
    write(&args.output, &output)?;
    Ok(report.ne == 0)
}

fn print_report(r: &Report) {
    println!(
        "N = {}, Nf = {}, Ne = {}, WA = {:.10}, min_gap = {:.10}",
        r.n_total, r.n_valid, r.ne, r.wa, r.min_gap
    );
    for (id, reasons) in &r.violations {
        println!("set {id}: {reasons:?}");
    }
}

fn checked_output(inst: &Instance, sol: Solution) -> Result<(String, Report), String> {
    let mut text = emit(inst, &sol);
    let mut strict = validate(inst, &text, Mode::Strict)?;
    if strict.ne != 0 {
        let fixed = repair(inst, &sol, Mode::Strict)?;
        text = emit(inst, &fixed);
        strict = validate(inst, &text, Mode::Strict)?;
    }
    if strict.ne != 0 {
        return Err(format!("strict validation failed: {:?}", strict.violations));
    }
    Ok((text, strict))
}

fn write(path: &Path, text: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
}

fn write_bench_output(path: &Path, text: &str) -> Result<(), String> {
    let mut suffix = 0;
    let (temp, mut file) = loop {
        let temp = path.with_file_name(format!(".hpfn-{}-{suffix}.tmp", process::id()));
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp)
        {
            Ok(file) => break (temp, file),
            Err(e) if e.kind() == ErrorKind::AlreadyExists => suffix += 1,
            Err(e) => return Err(format!("{}: {e}", temp.display())),
        }
    };
    // Publish only after the complete layout is synced and the handle is closed.
    let written = file
        .write_all(text.as_bytes())
        .and_then(|()| file.sync_all());
    drop(file);
    let result = written.and_then(|()| fs::rename(&temp, path));
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result.map_err(|e| format!("{}: {e}", path.display()))
}

fn resume_output(inst: &Instance, path: &Path) -> Option<(usize, usize)> {
    let text = fs::read_to_string(path).ok()?;
    let strict = validate(inst, &text, Mode::Strict).ok()?;
    if strict.ne != 0 {
        return None;
    }
    let checker = validate(inst, &text, Mode::Checker).ok()?;
    Some((strict.n_valid, checker.ne))
}

#[derive(Deserialize)]
struct SvgLayout {
    placements: Vec<SvgPlacement>,
}

#[derive(Deserialize)]
struct SvgPlacement {
    set_id: u32,
    piece_id: String,
    vertices: Option<Vec<Point>>,
    center: Option<Point>,
}

fn render_svg(inst: &Instance, layout: &str, name: &str) -> Result<String, String> {
    use std::fmt::Write as _;

    let layout: SvgLayout = serde_json::from_str(layout).map_err(|e| e.to_string())?;
    let radii: HashMap<_, _> = inst
        .types()
        .iter()
        .map(|p| (p.id.as_str(), p.radius))
        .collect();
    let (l, w) = (inst.l, inst.w);
    let mut svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {l} {w}\">\n\
         <rect x=\"0\" y=\"0\" width=\"{l}\" height=\"{w}\" fill=\"white\" stroke=\"#263238\" stroke-width=\"2\" vector-effect=\"non-scaling-stroke\"/>\n\
         <g transform=\"translate(0 {w}) scale(1 -1)\">\n"
    );
    if let Some(sheet) = inst.sheet() {
        for shape in sheet.forbidden() {
            match shape {
                Shape::Circle([x, y], r) => {
                    let _ = writeln!(
                        svg,
                        "<circle cx=\"{x}\" cy=\"{y}\" r=\"{r}\" fill=\"grey\"/>"
                    );
                }
                Shape::Polygon(points) => {
                    svg.push_str("<polygon points=\"");
                    for (i, [x, y]) in points.iter().enumerate() {
                        if i > 0 {
                            svg.push(' ');
                        }
                        let _ = write!(svg, "{x},{y}");
                    }
                    svg.push_str("\" fill=\"grey\"/>\n");
                }
            }
        }
    }
    let mut sets = HashSet::new();
    for SvgPlacement {
        set_id,
        piece_id,
        vertices,
        center,
    } in layout.placements
    {
        let radius = radii
            .get(piece_id.as_str())
            .ok_or_else(|| format!("set {set_id}: unknown piece id {piece_id:?}"))?;
        match (radius, vertices, center) {
            (Some(r), None, Some([x, y])) => {
                let _ = write!(svg, "<circle cx=\"{x}\" cy=\"{y}\" r=\"{r}\"");
            }
            (None, Some(vertices), None) if vertices.len() >= 3 => {
                svg.push_str("<polygon points=\"");
                for (i, [x, y]) in vertices.into_iter().enumerate() {
                    if i > 0 {
                        svg.push(' ');
                    }
                    let _ = write!(svg, "{x},{y}");
                }
                svg.push('"');
            }
            _ => {
                return Err(format!(
                    "set {set_id}: invalid geometry for piece {piece_id:?}"
                ));
            }
        }

        sets.insert(set_id);
        // Match the web layout palette keyed by set ID.
        let hue = (f64::from(set_id) * 137.508 + 30.) % 360.;
        let _ = writeln!(
            svg,
            " fill=\"hsl({hue:.3} 58% 67%)\" stroke=\"hsl({hue:.3} 60% 31%)\" stroke-width=\"0.65\" vector-effect=\"non-scaling-stroke\"/>"
        );
    }
    let name = name
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;");
    let n = sets.len();
    let area = inst.usable_area();
    let density = if area == 0. {
        0.
    } else {
        100. * n as f64 * inst.set_area() / area
    };
    let font_size = w * 0.035;
    let _ = writeln!(
        svg,
        "</g>\n<text x=\"{}\" y=\"{}\" font-family=\"sans-serif\" font-size=\"{font_size}\" fill=\"#263238\" stroke=\"white\" stroke-width=\"{}\" paint-order=\"stroke\">{name} | {n} sets | density {density:.2}%</text>\n</svg>",
        font_size * 0.5,
        font_size * 1.2,
        font_size * 0.1,
    );
    Ok(svg)
}

fn inputs(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut paths = Vec::new();
    for entry in fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))? {
        let path = entry.map_err(|e| format!("{}: {e}", dir.display()))?.path();
        if path.extension().is_some_and(|ext| ext == "json") && path.is_file() {
            paths.push(path);
        }
    }
    paths.sort();
    Ok(paths)
}

fn csv_name(name: &str) -> String {
    if name.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", name.replace('"', "\"\""))
    } else {
        name.to_owned()
    }
}

// Check every selected job before creating directories, truncating a CSV,
// or accepting a resumed layout. Use the same instances for execution.
fn selected_jobs(
    paths: impl Iterator<Item = PathBuf>,
    rectangles_only: bool,
) -> Result<Vec<(PathBuf, Instance)>, String> {
    paths
        .map(|path| {
            let inst = read_instance(&path)?;
            if rectangles_only {
                inst.require_rectangle()?;
            }
            Ok((path, inst))
        })
        .collect()
}

fn batch(dir: &Path, outdir: &Path, csv: &Path) -> Result<(), String> {
    let paths = inputs(dir)?;
    let mut rows = String::from("file,n_max,n,density,ms,valid_checker,valid_strict,min_gap\n");
    for (path, inst) in selected_jobs(paths.into_iter(), true)? {
        let name = path
            .file_name()
            .and_then(|v| v.to_str())
            .ok_or_else(|| format!("invalid filename: {}", path.display()))?;
        let start = Instant::now();
        let (text, strict) =
            checked_output(&inst, shelf::solve(&inst)).map_err(|e| format!("{name}: {e}"))?;
        let checker = validate(&inst, &text, Mode::Checker).map_err(|e| format!("{name}: {e}"))?;
        let ms = start.elapsed().as_secs_f64() * 1000.;
        if checker.ne != 0 {
            return Err(format!("{name}: checker rejected {} sets", checker.ne));
        }
        write(&outdir.join(name), &text)?;
        let n = strict.n_valid;
        let density = n as f64 * inst.set_area() / inst.usable_area();
        let field = csv_name(name);
        let row = format!(
            "{field},{},{n},{density:.10},{ms:.10},{},{},{:.10}",
            inst.n_max(),
            checker.ne == 0,
            strict.ne == 0,
            strict.min_gap
        );
        println!("{row}");
        rows.push_str(&row);
        rows.push('\n');
    }
    write(csv, &rows)
}

fn wait_for_lanes(pending: &mut Vec<LiveLanes>) {
    const TIMEOUT: Duration = Duration::from_secs(10);
    let live = || pending.iter().map(LiveLanes::count).sum::<usize>();
    let initial = live();
    if initial == 0 {
        pending.clear();
        return;
    }
    let start = Instant::now();
    let mut remaining = initial;
    while remaining > 0 && start.elapsed() < TIMEOUT {
        let left = TIMEOUT.saturating_sub(start.elapsed());
        thread::sleep(left.min(Duration::from_millis(5)));
        remaining = live();
    }
    eprintln!(
        "hpfn: waited {} ms for {initial} draining lane(s)",
        start.elapsed().as_millis()
    );
    if remaining > 0 {
        eprintln!(
            "hpfn: warning: {remaining} lane(s) still draining after {TIMEOUT:?}, continuing"
        );
    }
    // A timed-out lane can still compete with later files.
    pending.retain(|lanes| lanes.count() > 0);
}

fn bench(
    dir: &Path,
    step: NonZeroUsize,
    limit: Option<usize>,
    csv: &Path,
    out_dir: Option<&Path>,
    resume: bool,
    opts: &Options,
) -> Result<(), String> {
    let paths = inputs(dir)?
        .into_iter()
        .step_by(step.get())
        .take(limit.unwrap_or(usize::MAX));
    let jobs = selected_jobs(paths, false)?;
    if let Some(out_dir) = out_dir {
        fs::create_dir_all(out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;
    }
    let csv_error = |e| format!("{}: {e}", csv.display());
    write(
        csv,
        "file,n_max,shelf_n,b_n,final_n,ms,ne_checker,strategy,attempts,best_ms,trace\n",
    )?;
    let mut file = fs::OpenOptions::new()
        .append(true)
        .open(csv)
        .map_err(csv_error)?;
    let strategy = opts.strategy.to_possible_value().unwrap();
    let mut pending = Vec::new();
    let (mut total, mut upper, mut ratios, mut count, mut max_ms) = (0, 0, 0., 0usize, 0);
    for (path, inst) in jobs {
        wait_for_lanes(&mut pending);
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| format!("invalid filename: {}", path.display()))?;
        let start = Instant::now();
        let output = out_dir.map(|dir| dir.join(name));
        let existing = output
            .as_deref()
            .filter(|_| resume)
            .and_then(|path| resume_output(&inst, path));
        let (shelf_n, b_n, n, ms, ne_checker, row_strategy, attempts, best_ms, trace) =
            if let Some((n, ne_checker)) = existing {
                (0, 0, n, 0, ne_checker, "resumed", 0, 0, "resumed".into())
            } else {
                let result = solve_from(&inst, opts, start).map_err(|e| format!("{name}: {e}"))?;
                pending.push(result.live_lanes);
                let text = emit(&inst, &result.solution);
                let checker = validate(&inst, &text, Mode::Checker)?;
                let ms = start.elapsed().as_millis();
                if let Some(output) = output {
                    write_bench_output(&output, &text)?;
                }
                (
                    result.shelf_n,
                    result.b_n,
                    result.final_n,
                    ms,
                    checker.ne,
                    strategy.get_name(),
                    result.attempts,
                    result.best_ms,
                    format_trace(&result.trace),
                )
            };
        let n_max = inst.n_max();
        writeln!(
            file,
            "{},{n_max},{shelf_n},{b_n},{n},{ms},{ne_checker},{row_strategy},{attempts},{best_ms},{trace}",
            csv_name(name),
        )
        .map_err(csv_error)?;
        total += n;
        upper += n_max;
        max_ms = max_ms.max(ms);
        if n_max > 0 {
            ratios += n as f64 / n_max as f64;
            count += 1;
        }
    }
    println!(
        "sum_n_max={upper} sum_final_n={total} mean_final_n/n_max={:.6} max_ms={max_ms}",
        ratios / count.max(1) as f64
    );
    Ok(())
}

fn run(action: Action, start: Instant) -> Result<bool, String> {
    match action {
        Action::Bytype(args) => return run_bytype(args, start),
        Action::Weave {
            input,
            pattern,
            options,
            output,
        } => {
            let inst = read_instance(input);
            if let Ok(inst) = &inst {
                inst.require_rectangle()?;
            }
            let result = (|| -> Result<_, String> {
                let inst = inst?;
                let text = fs::read_to_string(&pattern)
                    .map_err(|e| format!("{}: {e}", pattern.display()))?;
                let cell = read_layout(&inst, &text)?;
                hpfn::weave::search_from(&inst, &cell, &options, start)
            })();
            let empty = hpfn::weave::Outcome::default();
            let r = result.as_ref().unwrap_or(&empty);
            let [length, left, right] = r.lengths.map_or_else(
                || ["-"; 3].map(String::from),
                |values| values.map(|x| format!("{x:.6}")),
            );
            let squeezed = r.squeezed.map_or_else(|| "-".into(), |x| format!("{x:.6}"));
            println!(
                "weave: target={} middle={} lanes={} length={length} left={left} right={right} squeezed={squeezed} fits={} elapsed={:.3} cuts={}",
                options.target,
                r.middle,
                options.threads,
                r.output.is_some(),
                start.elapsed().as_secs_f64(),
                options.cuts
            );
            if let Some(text) = result?.output {
                write(&output, &text)?;
            } else {
                process::exit(3);
            }
        }
        Action::Wrap {
            input,
            sets,
            secs,
            seed,
            symmetric,
            slack,
            output,
        } => {
            let inst = read_instance(input)?;
            let r = hpfn::wrap::search_from(&inst, sets, secs, seed, symmetric, slack, start)?;
            write(&output, &emit(&inst, &r.solution))?;
            println!(
                "wrap: sets={sets} period={} jam_period={} box={:.6} density={:.6} evals={} elapsed={:.3}",
                r.period,
                r.jam_period,
                r.box_len,
                r.density,
                r.evals,
                start.elapsed().as_secs_f64()
            );
        }
        Action::Strip {
            input,
            sets,
            symmetric,
            secs,
            workers,
            seed,
            angles,
            output,
        } => {
            let inst = read_instance(input)?;
            let job = StripJob {
                n_sets: sets,
                symmetric,
                angles,
                explore_secs: secs * f64::from(DEFAULT_EXPLORE_TIME_RATIO),
                compress_secs: secs * f64::from(DEFAULT_COMPRESS_TIME_RATIO),
                workers,
                seed,
                ..Default::default()
            };
            let result = solve_strip(&inst, &job)?;
            let fits = result.length <= inst.l;
            println!(
                "n={sets} length={:.6} density={:.6} elapsed={:.3} fits={fits}",
                result.length, result.density, result.elapsed_secs
            );
            if fits {
                let (text, report) = checked_output(
                    &inst,
                    Solution {
                        placements: result.placements,
                    },
                )?;
                write(&output, &text)?;
                print_report(&report);
            }
        }
        Action::Solve {
            input,
            output,
            options,
            ..
        } => {
            let inst = read_instance(&input)?;
            let result = solve_from(&inst, &options, start)?;
            write(&output, &emit(&inst, &result.solution))?;
            if let Some(stop) = result.trace.last().filter(|e| e.phase.starts_with("stop_")) {
                let rounds = result
                    .trace
                    .iter()
                    .filter(|e| e.phase == "round_end")
                    .count();
                println!("stop={} rounds={rounds}", stop.phase);
            }
            println!(
                "n={} shelf_n={} b_n={} attempts={} ms={} best_ms={}",
                result.final_n,
                result.shelf_n,
                result.b_n,
                result.attempts,
                start.elapsed().as_millis(),
                result.best_ms
            );
        }
        Action::Bench {
            dir,
            step,
            limit,
            csv,
            out_dir,
            resume,
            options,
            ..
        } => bench(
            &dir,
            step,
            limit,
            &csv,
            out_dir.as_deref(),
            resume,
            &options,
        )?,
        Action::Squeeze(args) => return run_squeeze(args),
        Action::Cell {
            input,
            layout,
            secs,
            seed,
            workers,
            output,
        } => {
            let inst = read_instance(input)?;
            inst.require_rectangle()?;
            let text =
                fs::read_to_string(&layout).map_err(|e| format!("{}: {e}", layout.display()))?;
            let block = read_layout(&inst, &text)?;
            let opts = cell::Options {
                secs,
                seed,
                workers,
                move_limit: None,
            };
            let r = cell::search_from(&inst, &block, &opts, start)?;
            write(&output, &emit(&inst, &r.solution))?;
            println!(
                "cell: sets={} box={:.3} start_period={:.3} jam_period={:.3} final_period={:.3} tries={} accepted={} misses={} secs={:.3}",
                r.sets,
                r.box_len,
                r.start_period,
                r.jam_period,
                r.final_period,
                r.tries,
                r.accepted,
                r.misses,
                start.elapsed().as_secs_f64()
            );
        }
        Action::Validate {
            input,
            output,
            mode,
            json,
        } => {
            let inst = read_instance(input)?;
            let text =
                fs::read_to_string(&output).map_err(|e| format!("{}: {e}", output.display()))?;
            let r =
                validate(&inst, &text, mode).map_err(|e| format!("{}: {e}", output.display()))?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string(&r).map_err(|e| format!("report: {e}"))?
                );
            } else {
                print_report(&r);
            }
            return Ok(r.ne == 0);
        }
        Action::Svg { input, output, svg } => {
            let inst = read_instance(&input)?;
            let name = input
                .file_name()
                .and_then(|v| v.to_str())
                .ok_or_else(|| format!("invalid filename: {}", input.display()))?;
            let layout =
                fs::read_to_string(&output).map_err(|e| format!("{}: {e}", output.display()))?;
            let image = render_svg(&inst, &layout, name)
                .map_err(|e| format!("{}: {e}", output.display()))?;
            write(&svg, &image)?;
        }
        Action::Batch { dir, output, csv } => batch(&dir, &output, &csv)?,
    }
    Ok(true)
}

fn main() -> ExitCode {
    let start = Instant::now();
    let cli = Cli::resolve(&Cli::command().get_matches()).unwrap_or_else(|e| e.exit());
    match run(cli.action, start) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("hpfn: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::render_svg;
    use hpfn::io::parse_instance;

    #[test]
    fn timed_cli_uses_presets_and_only_explicit_overrides() {
        use super::*;
        let parse = |args: &[&str]| {
            let matches = Cli::command().try_get_matches_from(args)?;
            Cli::resolve(&matches)
        };
        let Action::Solve { options, .. } = parse(&[
            "hpfn",
            "solve",
            "input",
            "-o",
            "out",
            "--time",
            "125",
            "--threads",
            "3",
            "--range-step",
            "5",
        ])
        .unwrap()
        .action
        else {
            unreachable!()
        };
        assert_eq!((options.threads, options.range_step_deg), (3, 5.));
        assert!(options.keep_going);
        assert_eq!(options.race_secs, Some(0.));
        let timed = Options::timed(125.).unwrap();
        assert_eq!(options.cell_budget, timed.cell_budget);
        assert_eq!(options.squeeze_secs, timed.squeeze_secs);
        let Action::Bench { options, .. } = parse(&[
            "hpfn",
            "bench",
            "dir",
            "--csv",
            "out",
            "--time",
            "45",
            "--race-secs",
            "2",
            "--keep-going",
            "--patience",
            "4",
        ])
        .unwrap()
        .action
        else {
            unreachable!()
        };
        assert_eq!((options.deadline, options.double), (45., 1));
        assert_eq!(options.race_secs, Some(2.));
        assert!(options.keep_going);
        assert_eq!(options.patience, Some(4.));
        for flag in [
            "--deadline",
            "--cell-budget",
            "--squeeze-secs",
            "--double",
            "--double-secs",
        ] {
            let result = parse(&[
                "hpfn", "solve", "in", "-o", "out", "--time", "45", flag, "1",
            ]);
            assert_eq!(
                result.err().unwrap().kind(),
                clap::error::ErrorKind::ArgumentConflict
            );
        }
    }

    #[test]
    fn timed_cli_tile_overrides_for_solve_and_bench() {
        use super::*;
        use hpfn::solve::SymmetricCells::{Auto, Fixed};
        let inst =
            parse_instance(r#"{"L":40,"W":20,"pieces":[{"id":"p","quantity":1,"radius":2}]}"#)
                .unwrap();
        for (action, output) in [("solve", "-o"), ("bench", "--csv")] {
            let parse = |flags: &[&str]| {
                let args = ["hpfn", action, "in", output, "out"];
                let matches = Cli::command()
                    .try_get_matches_from(args.into_iter().chain(flags.iter().copied()))
                    .unwrap();
                match Cli::resolve(&matches).unwrap().action {
                    Action::Solve { options, .. } | Action::Bench { options, .. } => options,
                    _ => unreachable!(),
                }
            };
            let settings = |o: Options| (o.symmetric_cells, o.tile_keep, o.squeeze_starts);
            assert_eq!(settings(parse(&[])), settings(Options::default()));
            let preset = Options::timed(110.).unwrap();
            assert!(preset.free_split.is_some());
            for (flag, value) in [
                ("--period-secs", "3"),
                ("--period-ends-secs", "7"),
                ("--period-cell-budget", "11"),
                ("--period-double", "1"),
                ("--max-k", "3"),
            ] {
                let opts = parse(&["--time", "110", flag, value]);
                assert_eq!(opts.free_split, None, "{action} {flag}");
                let mut expected = preset.clone();
                expected.free_split = None;
                match flag {
                    "--period-secs" => expected.period_secs = 3.,
                    "--period-ends-secs" => expected.period_ends_secs = 7.,
                    "--period-cell-budget" => expected.period_cell_budget = Some(11.),
                    "--period-double" => expected.period_double = 1,
                    "--max-k" => {
                        expected.max_k = 3;
                        expected.limited_max_k = None;
                    }
                    _ => unreachable!(),
                }
                assert_eq!(format!("{opts:?}"), format!("{expected:?}"));
            }
            let other = parse(&["--time", "110", "--tile-keep", "2"]);
            assert_eq!(other.free_split, preset.free_split);
            for secs in ["45", "110", "290"] {
                let expected = Options::timed(secs.parse().unwrap()).unwrap();
                let actual = parse(&["--time", secs]);
                assert_eq!(
                    format!("{actual:?}"),
                    format!("{expected:?}"),
                    "{action} {secs}"
                );
                let explicit = parse(&[
                    "--time",
                    secs,
                    "--max-k",
                    "3",
                    "--period-secs",
                    "0",
                    "--period-ends-secs",
                    "7",
                    "--period-cell-budget",
                    "11",
                    "--period-double",
                    "1",
                ]);
                assert_eq!((explicit.max_k, explicit.limited_max_k), (3, None));
                assert_eq!((explicit.period_secs, explicit.period_ends_secs), (0., 7.));
                assert_eq!(explicit.period_cell_budget, Some(11.));
                assert_eq!(explicit.period_double, 1);
            }
            for secs in ["45", "110", "219.99"] {
                assert_eq!(settings(parse(&["--time", secs])), (Auto, 1, 1));
            }
            for (secs, flag, value, expected) in [
                ("45", "--symmetric-cells", "6", (Fixed(6), 1, 1)),
                ("45", "--tile-keep", "3", (Auto, 3, 1)),
                ("45", "--squeeze-starts", "4", (Auto, 1, 4)),
                ("290", "--symmetric-cells", "0", (Fixed(0), 3, 4)),
                ("290", "--tile-keep", "1", (Auto, 1, 4)),
                ("290", "--squeeze-starts", "1", (Auto, 3, 1)),
            ] {
                assert_eq!(settings(parse(&["--time", secs, flag, value])), expected);
            }
            for secs in ["220", "290", "300"] {
                assert_eq!(settings(parse(&["--time", secs])), (Auto, 3, 4));
                for (flag, value) in [("--shrink", "true"), ("--reach-secs", "0.01")] {
                    let mut opts = parse(&["--time", secs, flag, value]);
                    assert_eq!((opts.tile_keep, opts.squeeze_starts), (1, 4));
                    opts.deadline = 0.;
                    hpfn::solve::solve(&inst, &opts).unwrap();
                    let mut explicit = parse(&["--time", secs, flag, value, "--tile-keep", "3"]);
                    assert_eq!(explicit.tile_keep, 3);
                    explicit.deadline = 0.;
                    let err = hpfn::solve::solve(&inst, &explicit).unwrap_err();
                    assert!(err.contains("--tile-keep") && err.contains(flag), "{err}");
                }
                let opts = parse(&["--time", secs, "--shrink", "false", "--reach-secs", "0"]);
                assert_eq!(opts.tile_keep, 3);
            }
        }
    }

    #[test]
    fn squeeze_handler_writes_and_checks_filtered_layout() {
        use super::*;
        use hpfn::{Placement, squeeze::read_layout};

        let dir = std::env::temp_dir().join(format!("hpfn-squeeze-{}", process::id()));
        fs::create_dir(&dir).unwrap();
        let input = dir.join("input.json");
        let layout = dir.join("layout.json");
        let out = dir.join("out.json");
        write(&input, r#"{"L":100,"W":12,"pieces":[{"id":"s","quantity":2,"vertices":[[0,0],[10,0],[10,10],[0,10]]}]}"#).unwrap();
        let inst = read_instance(&input).unwrap();
        let mut sol = Solution {
            placements: [0.5, 20., 40., 60.]
                .into_iter()
                .enumerate()
                .map(|(j, tx)| Placement {
                    type_idx: 0,
                    set_id: 1 + j as u32 / 2,
                    tx,
                    ty: 1.,
                    theta: 0.,
                })
                .collect(),
        };
        let invoke = || {
            let cli = Cli::try_parse_from([
                "hpfn",
                "squeeze",
                input.to_str().unwrap(),
                layout.to_str().unwrap(),
                "-o",
                out.to_str().unwrap(),
                "--max-set",
                "1",
                "--target-len",
                "25",
                "--rot-scale",
                "0",
            ])
            .unwrap();
            run(cli.action, Instant::now()).unwrap()
        };
        write(&layout, &emit(&inst, &sol)).unwrap();
        assert!(invoke());
        let text = fs::read_to_string(&out).unwrap();
        let report = validate(&inst, &text, Mode::Strict).unwrap();
        assert_eq!((report.ne, report.n_valid), (0, 1));
        let poses = read_layout(&inst, &text).unwrap().placements;
        assert_eq!(poses.len(), 2);
        assert!(poses.iter().all(|p| p.set_id == 1));
        assert!((14.0..=15.).contains(&poses[1].tx));

        sol.placements[1].tx = 5.;
        write(&layout, &emit(&inst, &sol)).unwrap();
        assert!(!invoke());
        let text = fs::read_to_string(&out).unwrap();
        assert_eq!(validate(&inst, &text, Mode::Strict).unwrap().ne, 1);
        for file in [input, layout, out] {
            fs::remove_file(file).unwrap();
        }
        fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn svg_renders_submitted_geometry_and_counts_distinct_sets() {
        let inst = parse_instance(
            r#"{"L":40,"W":20,"pieces":[{"id":"round","quantity":2,"radius":2},
                {"id":"triangle","quantity":1,"vertices":[[0,0],[4,0],[0,4]]}]}"#,
        )
        .unwrap();
        let svg = render_svg(
            &inst,
            r#"{"placements":[{"set_id":3,"piece_id":"round","center":[7,11]},
                {"set_id":3,"piece_id":"round","center":[12,11]},
                {"set_id":3,"piece_id":"triangle","vertices":[[3,4],[7,4],[3,8]]},
                {"set_id":8,"piece_id":"round","center":[9,3]},
                {"set_id":8,"piece_id":"round","center":[18,3]},
                {"set_id":8,"piece_id":"triangle","vertices":[[23,4],[27,4],[23,8]]}]}"#,
            "A&B<layout>.json",
        )
        .unwrap();

        assert!(svg.contains("viewBox=\"0 0 40 20\""));
        assert!(svg.contains("translate(0 20) scale(1 -1)"));
        assert!(svg.contains("<rect x=\"0\" y=\"0\" width=\"40\" height=\"20\""));
        assert!(svg.contains("<circle cx=\"7\" cy=\"11\" r=\"2\""));
        assert!(svg.contains("<polygon points=\"3,4 7,4 3,8\""));
        assert_eq!(svg.matches("fill=\"hsl(82.524 58% 67%)\"").count(), 3);
        assert_eq!(svg.matches("fill=\"hsl(50.064 58% 67%)\"").count(), 3);
        assert!(svg.contains("A&amp;B&lt;layout&gt;.json | 2 sets | density 8.28%"));
    }

    #[test]
    fn svg_reports_unknown_piece_ids() {
        let inst =
            parse_instance(r#"{"L":40,"W":20,"pieces":[{"id":"p","quantity":1,"radius":2}]}"#)
                .unwrap();
        let error = render_svg(
            &inst,
            r#"{"placements":[{"set_id":1,"piece_id":"unknown","center":[7,11]}]}"#,
            "layout.json",
        )
        .unwrap_err();

        assert!(error.contains("unknown piece id"));
    }
}
