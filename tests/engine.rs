use hpfn::{
    Instance, Solution,
    engine::{Angles, StripJob, StripResult, solve_strip},
    io::{emit, parse_instance, read_instance},
    validate::{Mode, validate},
};
use std::{
    sync::atomic::Ordering,
    thread,
    time::{Duration, Instant},
};

fn check(inst: &Instance, result: &StripResult, n: u32) {
    let text = emit(
        inst,
        &Solution {
            placements: result.placements.clone(),
        },
    );
    let report = validate(inst, &text, Mode::Strict).unwrap();
    println!(
        "n={n} length={} Ne={} min_gap={}",
        result.length, report.ne, report.min_gap
    );
    assert_eq!((report.n_valid, report.ne), (n as usize, 0), "{report:?}");

    // Independently measure the coordinates the contest actually receives.
    let json: serde_json::Value = serde_json::from_str(&text).unwrap();
    let mut right: f64 = 0.;
    let mut counts = vec![0; inst.types().len()];
    for (p, item) in result
        .placements
        .iter()
        .zip(json["placements"].as_array().unwrap())
    {
        assert_eq!(p.set_id, counts[p.type_idx] % n + 1);
        counts[p.type_idx] += 1;
        if let Some(radius) = inst.types()[p.type_idx].radius {
            right = right.max(item["center"][0].as_f64().unwrap() + radius);
        } else {
            for v in item["vertices"].as_array().unwrap() {
                right = right.max(v[0].as_f64().unwrap());
            }
        }
    }
    assert!((result.length - right).abs() < 1e-9);
    assert!((result.density - inst.set_area() * f64::from(n) / (right * inst.w)).abs() < 1e-9);
}

fn training() -> Instance {
    read_instance("data/train/set_000000.json").unwrap()
}

#[test]
fn two_training_sets_then_resume() {
    let inst = training();
    let mut job = StripJob {
        n_sets: 2,
        explore_secs: 4.,
        compress_secs: 1.,
        workers: 2,
        ..Default::default()
    };
    let first = solve_strip(&inst, &job).unwrap();
    check(&inst, &first, 2);
    assert!(first.length < 600.);
    job.warm_start = Some(first.placements);
    job.explore_secs = 0.2;
    job.compress_secs = 0.1;
    let next = solve_strip(&inst, &job).unwrap();
    check(&inst, &next, 2);
    assert!(next.length <= first.length + 0.01);
}

#[test]
fn quarter_turn_uses_original_offset_coordinates() {
    let inst = parse_instance(
        r#"{"L":6000,"W":1500,"pieces":[
        {"id":"p","quantity":2,"vertices":[[100,300],[140,300],[140,310],[100,310]]}
    ]}"#,
    )
    .unwrap();
    let job = StripJob {
        n_sets: 2,
        angles: Angles::Discrete(vec![90.]),
        explore_secs: 0.,
        compress_secs: 0.,
        ..Default::default()
    };
    let result = solve_strip(&inst, &job).unwrap();
    for p in &result.placements {
        assert!((p.theta.sin() - 1.).abs() < 1e-8);
        assert!(p.tx >= 310.);
    }
    check(&inst, &result, 2);
}

#[test]
fn circle_centres_and_true_extents() {
    let inst = parse_instance(
        r#"{"L":6000,"W":1500,"pieces":[
        {"id":"c","quantity":2,"radius":45}
    ]}"#,
    )
    .unwrap();
    let job = StripJob {
        n_sets: 2,
        explore_secs: 0.,
        compress_secs: 0.,
        ..Default::default()
    };
    assert_eq!(job.min_sep, 1.01);
    check(&inst, &solve_strip(&inst, &job).unwrap(), 2);
}

#[test]
fn cancellation_returns_complete_solution() {
    check_cancellation(2, 2, 400);
}

fn check_cancellation(n_sets: u32, workers: usize, delay_ms: u64) {
    let mut inst = training();
    let job = StripJob {
        n_sets,
        workers,
        explore_secs: 48.,
        compress_secs: 12.,
        ..Default::default()
    };
    let cancel = job.cancel.clone();
    let signal = thread::spawn(move || {
        thread::sleep(Duration::from_millis(delay_ms));
        let sent = Instant::now();
        cancel.store(true, Ordering::Release);
        sent
    });
    let result = solve_strip(&inst, &job).unwrap();
    let returned = Instant::now();
    let latency = returned
        .checked_duration_since(signal.join().unwrap())
        .unwrap();
    println!("cancel after {delay_ms} ms, latency {latency:?}");
    assert!(latency < Duration::from_secs(1));
    // A cancelled strip can be wider than the contest sheet.
    inst.l = inst.l.max(result.length.ceil());
    check(&inst, &result, n_sets);
}

#[test]
#[ignore = "timing check for the full release workload"]
fn whole_sheet_cancellation() {
    check_cancellation(28, 6, 0);
    check_cancellation(28, 6, 2000);
}

#[test]
fn invalid_jobs_return_errors() {
    let inst = training();
    for job in [
        StripJob {
            n_sets: 0,
            ..Default::default()
        },
        StripJob {
            workers: 0,
            ..Default::default()
        },
        StripJob {
            explore_secs: -1.,
            ..Default::default()
        },
        StripJob {
            compress_secs: f64::NAN,
            ..Default::default()
        },
        StripJob {
            min_sep: -1.,
            ..Default::default()
        },
        StripJob {
            angles: Angles::Discrete(vec![]),
            ..Default::default()
        },
        StripJob {
            warm_start: Some(vec![]),
            ..Default::default()
        },
    ] {
        assert!(solve_strip(&inst, &job).is_err());
    }
}
