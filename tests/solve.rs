use hpfn::{
    Solution,
    engine::{StripJob, solve_strip},
    io::{emit, read_instance},
    solve::{Options, Strategy, solve},
    validate::{Mode, validate},
};
use std::{
    sync::atomic::Ordering,
    time::{Duration, Instant},
};

#[test]
fn feasible_target_stops_this_job_only() {
    let inst = read_instance("data/train/set_000000.json").unwrap();
    let job = StripJob {
        explore_secs: 10.,
        compress_secs: 5.,
        target_length: Some(inst.l),
        ..Default::default()
    };
    let result = solve_strip(&inst, &job).unwrap();
    assert!(result.elapsed_secs < 2.);
    assert!(!job.cancel.load(Ordering::Acquire));
    let sol = Solution {
        placements: result.placements,
    };
    let report = validate(&inst, &emit(&inst, &sol), Mode::Strict).unwrap();
    assert_eq!((report.n_valid, report.ne), (1, 0));
}

#[test]
fn exhausted_deadline_preserves_shelf_in_every_mode() {
    let inst = read_instance("data/train/set_000000.json").unwrap();
    for strategy in [Strategy::A, Strategy::B, Strategy::Ab] {
        let opts = Options {
            strategy,
            deadline: 0.,
            ..Default::default()
        };
        let result = solve(&inst, &opts).unwrap();
        assert_eq!(
            (result.shelf_n, result.final_n, result.attempts),
            (25, 25, 0)
        );
    }
}

#[test]
fn invalid_worker_and_time_budgets_are_errors() {
    let inst = read_instance("data/train/set_000000.json").unwrap();
    for opts in [
        Options {
            threads: 0,
            ..Default::default()
        },
        Options {
            lane_workers: 0,
            ..Default::default()
        },
        Options {
            deadline: -1.,
            ..Default::default()
        },
        Options {
            cell_secs: f64::INFINITY,
            ..Default::default()
        },
        Options {
            jump_secs: f64::NAN,
            ..Default::default()
        },
    ] {
        assert!(solve(&inst, &opts).is_err());
    }
}

#[test]
fn whole_sheet_race_accepts_overlength_warm_start() {
    let inst = read_instance("data/train/set_000000.json").unwrap();
    let opts = Options {
        strategy: Strategy::A,
        deadline: 2.5,
        threads: 1,
        ..Default::default()
    };
    let start = Instant::now();
    let result = solve(&inst, &opts).unwrap();
    assert!(start.elapsed() < Duration::from_secs(3));
    assert!(result.attempts > 0);
    assert!(result.final_n >= result.shelf_n);
    let report = validate(&inst, &emit(&inst, &result.solution), Mode::Strict).unwrap();
    assert_eq!((report.n_valid, report.ne), (result.final_n, 0));
}
