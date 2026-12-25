use hpfn::{
    engine::{Angles, StripJob, solve_strip},
    io::parse_instance,
    validate::{Mode, validate},
};
use jagua_rs::probs::spp::entities::SPSolution;
use jagua_rs::{
    geometry::DTransformation,
    io::{
        ext_repr::{ExtItem, ExtOrientation, ExtRotation, ExtSPolygon, ExtShape},
        import::Importer,
    },
    probs::spp::{
        entities::{SPInstance, SPPlacement, SPProblem},
        io::{
            ext_repr::{ExtItem as Demand, ExtSPInstance},
            import_instance,
        },
    },
};
use rand::RngExt;
use rand::{SeedableRng, rngs::Xoshiro256PlusPlus};
use sparrow::{config::DEFAULT_SPARROW_CONFIG, optimizer::separator::Separator};
use sparrow::{
    consts::LBF_SAMPLE_CONFIG,
    eval::{
        sample_eval::{SampleEval, SampleEvaluator},
        sep_evaluator::SeparationEvaluator,
    },
    optimizer::{
        lbf::LBFBuilder,
        optimize,
        separator::{image, partner, symmetry_error},
    },
    util::{
        listener::{ReportType, SolutionListener},
        terminator::Terminator,
    },
};
use std::{
    cell::Cell,
    f32::consts::PI,
    time::{Duration, Instant},
};
use std::{fs, process::Command};

fn instance() -> SPInstance {
    rectangles(20., 0.)
}

fn rectangles(strip_height: f32, min_item_separation: f32) -> SPInstance {
    let items = [12., 8., 6.]
        .into_iter()
        .enumerate()
        .map(|(i, w)| Demand {
            demand: 2,
            base: ExtItem {
                id: i as u64,
                orientation: ExtOrientation {
                    rotation: ExtRotation::Discrete {
                        angles: vec![0., 180.],
                    },
                    reflection_axes: vec![],
                },
                shape: ExtShape::SimplePolygon(ExtSPolygon(vec![
                    (0., 0.),
                    (w, 0.),
                    (w, 8.),
                    (0., 8.),
                ])),
                min_quality: None,
            },
        })
        .collect();
    import_instance(
        &Importer::new(DEFAULT_SPARROW_CONFIG.cde_config, None, None),
        &ExtSPInstance {
            name: "three".into(),
            items,
            strip_height,
            min_item_separation,
        },
    )
    .unwrap()
}

fn rng() -> Xoshiro256PlusPlus {
    Xoshiro256PlusPlus::seed_from_u64(71)
}

#[test]
fn disabled_matches_pre_change_three_iterations() {
    assert!(!StripJob::default().symmetric);
    assert!(!DEFAULT_SPARROW_CONFIG.expl_cfg.separator_config.symmetric);
    assert!(!DEFAULT_SPARROW_CONFIG.cmpr_cfg.separator_config.symmetric);
    let mut prob = SPProblem::new(instance()).unwrap();
    prob.change_strip_width(26.).unwrap();
    for i in 0..6 {
        prob.place_item(SPPlacement {
            item_idx: i / 2,
            d_transf: DTransformation::new(0., (6. + i as f32, 7.)),
        });
    }
    let mut cfg = DEFAULT_SPARROW_CONFIG.expl_cfg.separator_config;
    cfg.n_workers = 1;
    let mut sep = Separator::new(prob, rng(), cfg);
    let worker = &mut sep.workers[0];
    for _ in 0..3 {
        worker.move_items();
        worker.ct.update_weights();
    }
    let bits = worker
        .prob
        .layout()
        .placed_items()
        .values()
        .map(|p| {
            let dt = p.d_transf();
            let (x, y) = dt.translation();
            [dt.rotation().to_bits(), x.to_bits(), y.to_bits()]
        })
        .collect::<Vec<_>>();
    // Recorded before introducing the separator flag, seed 71.
    assert_eq!(
        bits,
        [
            [0, 1100647721, 1082519414],
            [0, 1086327240, 1082137054],
            [0, 1083913198, 1098901519],
            [0, 1085976471, 1090496932],
            [0, 1099338573, 1094908480],
            [0, 1102486897, 1097037771],
        ]
    );
}

const THREE: &str = r#"{"L":100,"W":10.2,"pieces":[
    {"id":"a","quantity":1,"vertices":[[0,0],[12,0],[12,10],[0,10]],"angles":[0,180]},
    {"id":"b","quantity":1,"vertices":[[0,0],[8,0],[8,10],[0,10]]},
    {"id":"c","quantity":1,"vertices":[[0,0],[6,0],[6,10],[0,10]]}
]}"#;

#[test]
fn symmetric_command_passes_strict_validation() {
    let base = std::env::temp_dir().join(format!("hpfn-symmetric-{}", std::process::id()));
    let input = base.with_extension("input.json");
    let output = base.with_extension("output.json");
    fs::write(&input, THREE).unwrap();
    let run = Command::new(env!("CARGO_BIN_EXE_hpfn"))
        .env("HPFN_DEBUG", "1")
        .arg("strip")
        .arg(&input)
        .args([
            "--sets",
            "2",
            "--secs",
            "0.15",
            "--angles",
            "0,180",
            "--symmetric",
            "-o",
        ])
        .arg(&output)
        .output()
        .unwrap();
    fs::remove_file(input).unwrap();
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "{stderr}");
    let text = fs::read_to_string(&output).unwrap();
    fs::remove_file(output).unwrap();
    let report = validate(&parse_instance(THREE).unwrap(), &text, Mode::Strict).unwrap();
    assert_eq!((report.n_valid, report.ne), (2, 0), "{report:?}");
    assert!(
        stderr.contains("symmetry_error=") && stderr.contains("moves/s="),
        "{stderr}"
    );
}

#[test]
fn symmetric_cells_help_and_range() {
    for action in ["solve", "bench"] {
        let run = Command::new(env!("CARGO_BIN_EXE_hpfn"))
            .args([action, "--help"])
            .output()
            .unwrap();
        assert!(run.status.success());
        assert!(String::from_utf8_lossy(&run.stdout).contains("--symmetric-cells <auto|N>"));
    }
    for value in ["-1", "17", "unknown"] {
        let run = Command::new(env!("CARGO_BIN_EXE_hpfn"))
            .args([
                "solve",
                "in",
                "-o",
                "out",
                &format!("--symmetric-cells={value}"),
            ])
            .output()
            .unwrap();
        assert_eq!(run.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&run.stderr).contains("--symmetric-cells"));
    }
}

#[test]
fn symmetric_cells_deadline_and_rotation_fallbacks() {
    let base = std::env::temp_dir().join(format!("hpfn-solve-sym-{}", std::process::id()));
    let input = base.with_extension("input.json");
    let output = base.with_extension("output.json");
    let free = THREE.replace(r#","angles":[0,180]"#, "");
    let limited = |angles: &str| {
        free.replace(
            r#""quantity":1"#,
            &format!(r#""quantity":1,"angles":[{angles}]"#),
        )
    };
    let halves = limited("0,180");
    let quarters = limited("0,90,180,270");
    let fixed = THREE.replace("[0,180]", "[0]");
    let unpaired = THREE.replace("[0,180]", "[0,90]");
    for (text, angles, mode, count, waves) in [
        (free.as_str(), "continuous", "6", 6, 2),
        (&free, "continuous", "auto", 1, 1),
        (&free, "continuous", "0", 0, 1),
        (THREE, "continuous", "auto", 1, 1),
        (&free, "0,180", "6", 6, 2),
        (THREE, "0,180", "6", 6, 2),
        (&halves, "continuous", "6", 6, 2),
        (&quarters, "continuous", "6", 6, 2),
        (&fixed, "continuous", "auto", 0, 1),
        (&unpaired, "continuous", "6", 0, 1),
        (&fixed, "0,180", "6", 0, 1),
        (&free, "0,90", "6", 0, 1),
    ] {
        fs::write(&input, text).unwrap();
        let start = Instant::now();
        let run = Command::new(env!("CARGO_BIN_EXE_hpfn"))
            .env("HPFN_DEBUG", "1")
            .arg("solve")
            .arg(&input)
            .arg("-o")
            .arg(&output)
            .args(["--strategy", "b", "--deadline", "2", "--cell-budget", "0.4"])
            .args(["--threads", "6", "--lane-workers", "1", "--max-k", "4"])
            .args(["--symmetric-cells", mode, "--cell-angles", angles])
            .output()
            .unwrap();
        let elapsed = start.elapsed();
        fs::remove_file(&input).unwrap();
        let stderr = String::from_utf8_lossy(&run.stderr);
        assert!(run.status.success(), "{stderr}");
        let layout = fs::read_to_string(&output).unwrap();
        fs::remove_file(&output).unwrap();
        let report = validate(&parse_instance(text).unwrap(), &layout, Mode::Strict).unwrap();
        assert!(report.ne == 0 && report.n_valid > 0, "{report:?}");
        assert!(elapsed <= Duration::from_secs(2), "{elapsed:?}");
        assert!(stderr.contains("symmetric=false"), "{stderr}");
        let symmetric = stderr
            .lines()
            .any(|l| l.contains("cell j=") && l.contains("symmetric=true"));
        assert_eq!(symmetric, count > 0, "{stderr}");
        let summary = format!("first pass symmetric_cells={count} waves={waves}");
        assert_eq!(
            stderr.matches("first pass symmetric_cells=").count(),
            1,
            "{stderr}"
        );
        assert!(stderr.contains(&summary), "{stderr}");
        assert_eq!(
            stderr.matches("--symmetric-cells disabled").count(),
            usize::from(count == 0 && mode != "0"),
            "{stderr}"
        );
    }
}

fn job() -> StripJob {
    StripJob {
        symmetric: true,
        n_sets: 2,
        angles: Angles::Discrete(vec![0., 180.]),
        explore_secs: 0.,
        compress_secs: 0.,
        workers: 1,
        ..Default::default()
    }
}

#[test]
fn refuses_odd_sets() {
    assert!(
        solve_strip(
            &parse_instance(THREE).unwrap(),
            &StripJob { n_sets: 3, ..job() }
        )
        .unwrap_err()
        .contains("even")
    );
}

#[test]
fn refuses_warm_start() {
    assert!(
        solve_strip(
            &parse_instance(THREE).unwrap(),
            &StripJob {
                warm_start: Some(vec![]),
                ..job()
            }
        )
        .unwrap_err()
        .contains("warm start")
    );
}

#[test]
fn refuses_unpaired_rotations_but_accepts_circles() {
    let inst = parse_instance(&THREE.replace("[0,180]", "[0,90]")).unwrap();
    assert!(solve_strip(&inst, &job()).unwrap_err().contains("180"));
    let inst = parse_instance(
        r#"{"L":100,"W":50,"pieces":[{"id":"c","quantity":1,"radius":5,"angles":[0]}]}"#,
    )
    .unwrap();
    assert_eq!(
        solve_strip(
            &inst,
            &StripJob {
                angles: Angles::Discrete(vec![0.]),
                ..job()
            }
        )
        .unwrap()
        .placements
        .len(),
        2
    );
}

#[test]
fn half_turns_only() {
    let result = solve_strip(
        &parse_instance(THREE).unwrap(),
        &StripJob {
            explore_secs: 0.25,
            compress_secs: 0.1,
            ..job()
        },
    )
    .unwrap();
    for p in &result.placements {
        assert!(p.theta.sin().abs() < 1e-5);
        assert!(
            result
                .placements
                .iter()
                .any(|q| p.type_idx == q.type_idx && (p.theta - q.theta).cos() < -0.99999)
        );
    }
}

#[test]
fn image_twice_is_identity() {
    let strip = instance().base_strip;
    let dt = DTransformation::new(0.72, (3.2, -4.7));
    let other = image(dt, &strip);
    assert_eq!(
        other.translation(),
        (strip.width - 3.2, strip.fixed_height + 4.7)
    );
    let back = image(other, &strip);
    assert!((back.rotation() - dt.rotation()).abs() < 1e-6);
    assert!((back.translation().0 - 3.2).abs() < 1e-5 && (back.translation().1 + 4.7).abs() < 1e-5);
}

#[test]
fn stopped_symmetric_start_does_not_retry_a_collision() {
    // This seed collides on the first half-turn in touching_halves_still_start.
    let inst = hpfn::io::read_instance("data/train/set_000150.json").unwrap();
    let stopped = StripJob {
        angles: Angles::Continuous,
        seed: 1,
        ..job()
    };
    stopped
        .cancel
        .store(true, std::sync::atomic::Ordering::Release);
    assert_eq!(
        solve_strip(&inst, &stopped).err().as_deref(),
        Some("strip optimization: symmetric construction stopped")
    );
}

#[test]
fn doubled_start_is_clear() {
    let budget = Budget(Cell::new(1));
    let start =
        LBFBuilder::construct_symmetric(instance(), rng(), LBF_SAMPLE_CONFIG, &budget).unwrap();
    assert_eq!(budget.0.get(), 1, "first attempt must not poll");
    assert_eq!(start.n_placed_items(), 6);
    assert!(start.layout().is_collision_free());
    assert!(symmetry_error(&start.save()) < 1e-5);
}

/// Pieces that touch within f32 rounding can collide once turned. These file
/// and seed pairs failed before the construction was allowed to start again.
#[test]
fn touching_halves_still_start() {
    for (file, seed) in [("000150", 1), ("000150", 2), ("000100", 1), ("000025", 2)] {
        let inst = hpfn::io::read_instance(format!("data/train/set_{file}.json")).unwrap();
        let job = StripJob {
            angles: Angles::Continuous,
            explore_secs: 1.,
            seed,
            ..job()
        };
        if let Err(e) = solve_strip(&inst, &job) {
            panic!("{file} seed {seed}: {e}");
        }
    }
}

fn separator() -> Separator {
    let mut prob = SPProblem::new(instance()).unwrap();
    prob.change_strip_width(60.).unwrap();
    for (item_idx, x) in [8., 19., 27.].into_iter().enumerate() {
        let dt = DTransformation::new(0., (x, 6.));
        for d_transf in [dt, image(dt, prob.strip())] {
            prob.place_item(SPPlacement { item_idx, d_transf });
        }
    }
    let mut config = DEFAULT_SPARROW_CONFIG.expl_cfg.separator_config;
    config.n_workers = 1;
    config.symmetric = true;
    Separator::new(prob, rng(), config)
}

#[test]
#[should_panic(expected = "missing symmetric partner")]
fn missing_partner_is_an_error() {
    let mut sep = separator();
    let pk = sep.prob.layout().placed_items().keys().next().unwrap();
    sep.prob.remove_item(partner(&sep.prob, pk));
    partner(&sep.prob, pk);
}

#[test]
fn off_centre_split_shifts_three_regions() {
    for split in [15., 45.] {
        let mut sep = separator();
        sep.change_strip_width(56., Some(split)).unwrap();
        let mut xs = sep
            .prob
            .layout()
            .placed_items()
            .values()
            .map(|p| p.d_transf().translation().0)
            .collect::<Vec<_>>();
        xs.sort_by(f32::total_cmp);
        assert_eq!(xs, [8., 17., 25., 31., 39., 48.]);
        assert!(symmetry_error(&sep.prob.save()) < 1e-5);
    }
}

#[test]
fn worker_rejects_an_increase_and_commits_both_poses() {
    let mut sep = separator();
    let pk = sep.prob.layout().placed_items().keys().next().unwrap();
    let pk = sep.move_item(pk, DTransformation::new(0., (30., 10.)));
    let worker = &mut sep.workers[0];
    worker.load(&sep.prob.save(), &sep.ct);
    let before = worker.ct.get_total_weighted_loss();
    let rejected = worker.move_item(pk, DTransformation::new(0., (-10000., 0.)));
    assert_eq!(pk, rejected);
    assert_eq!(worker.ct.get_total_weighted_loss(), before);
    let moved = worker.move_item(pk, DTransformation::new(0., (8., 6.)));
    assert_ne!(pk, moved);
    assert!(worker.ct.get_total_weighted_loss() < before);
    assert!(symmetry_error(&worker.prob.save()) < 1e-5);
}

#[test]
fn paired_score_matches_tracker_including_self_and_container() {
    let mut sep = separator();
    let mut rng = rng();
    let mut pk = sep.prob.layout().placed_items().keys().next().unwrap();
    // Give the centre pair a non-unit weight.
    pk = sep.move_item(pk, DTransformation::new(0., (30., 10.)));
    sep.ct.update_weights();
    for i in 0..100 {
        let xy = if i == 0 {
            (30., 10.)
        } else {
            (rng.random_range(-3.0..63.), rng.random_range(-1.0..21.))
        };
        let angle = if i == 0 {
            0.
        } else {
            rng.random_range(-PI..PI)
        };
        let dt = DTransformation::new(angle, xy);
        let mate = partner(&sep.prob, pk);
        let other_loss = sep.ct.get_total_weighted_loss()
            - sep.ct.get_weighted_loss(pk)
            - sep.ct.get_weighted_loss(mate)
            + sep.ct.get_pair_loss(pk, mate) * sep.ct.get_pair_weight(pk, mate);
        let mut eval = SeparationEvaluator::for_pair(&sep.prob, pk, mate, &sep.ct);
        let score = eval.evaluate_sample(dt, None);
        let loss = match score {
            SampleEval::Clear { .. } => 0.,
            SampleEval::Collision { loss } => loss,
            SampleEval::Invalid => panic!(),
        };
        if i == 0 {
            assert!(loss > 0.);
        }
        assert_eq!(
            eval.evaluate_sample(dt, Some(SampleEval::Collision { loss: loss + 0.01 })),
            score
        );
        if loss > 0. {
            assert_eq!(
                eval.evaluate_sample(dt, Some(SampleEval::Collision { loss: loss * 0.49 })),
                SampleEval::Invalid
            );
        }
        pk = sep.move_item(pk, dt);
        let actual = sep.ct.get_total_weighted_loss();
        assert!(
            (actual - other_loss - loss).abs() < 0.001 + actual * 1e-5,
            "{dt:?} {loss} {other_loss} {actual}"
        );
    }
}

struct Budget(Cell<usize>);
impl Terminator for Budget {
    fn kill(&self) -> bool {
        let n = self.0.get();
        self.0.set(n.saturating_sub(1));
        n == 0
    }
    fn new_timeout(&mut self, _: Duration) {
        self.0.set(32);
    }
    fn timeout_at(&self) -> Option<Instant> {
        None
    }
}
#[derive(Default)]
struct Trace {
    failed: usize,
    shrinks: usize,
}
impl SolutionListener for Trace {
    fn report(&mut self, r: ReportType, s: &SPSolution) {
        assert!(symmetry_error(s) < 1e-5);
        if r == ReportType::ExplInfeas {
            self.failed += 1;
        }
    }
    fn report_compression_progress(&mut self, _: f32) {
        self.shrinks += 1;
    }
}

fn short_search() -> sparrow::config::SparrowConfig {
    let mut cfg = DEFAULT_SPARROW_CONFIG;
    for sep in [
        &mut cfg.expl_cfg.separator_config,
        &mut cfg.cmpr_cfg.separator_config,
    ] {
        sep.symmetric = true;
        sep.iter_no_imprv_limit = 1;
        sep.strike_limit = 1;
        sep.n_workers = 1;
    }
    cfg.cmpr_cfg.shrink_decay = sparrow::config::ShrinkDecayStrategy::FailureBased(0.7);
    cfg
}

#[test]
fn three_piece_optimum() {
    let mut cfg = short_search();
    cfg.expl_cfg.shrink_step = 0.0014;
    let sol = optimize(
        rectangles(10.2, 1.01),
        rng(),
        &mut Trace::default(),
        &mut Budget(Cell::new(0)),
        &cfg.expl_cfg,
        &cfg.cmpr_cfg,
        None,
    )
    .unwrap();
    // Six rectangles in a single row, five gaps and both container margins.
    let optimum = 2. * (12. + 8. + 6.) + 7. * 1.01;
    assert!(
        (sol.strip_width() - optimum).abs() < 0.05,
        "{}",
        sol.strip_width()
    );
    assert!(jagua_rs::entities::Layout::from_snapshot(sol.layout_snapshot()).is_collision_free());
}

#[test]
fn full_search_keeps_symmetry_through_swaps_and_shrinks() {
    let mut cfg = short_search();
    cfg.expl_cfg.shrink_step = 0.08;
    cfg.expl_cfg.large_item_ch_area_cutoff_percentile = 1.;
    let mut trace = Trace::default();
    let sol = optimize(
        instance(),
        rng(),
        &mut trace,
        &mut Budget(Cell::new(0)),
        &cfg.expl_cfg,
        &cfg.cmpr_cfg,
        None,
    )
    .unwrap();
    assert!(
        trace.failed > 1 && trace.shrinks > 0,
        "{} {}",
        trace.failed,
        trace.shrinks
    );
    assert!(symmetry_error(&sol) < 1e-5);
}
