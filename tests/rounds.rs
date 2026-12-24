use hpfn::{
    io::{emit, read_instance},
    solve::{Options, format_trace, solve},
    validate::{Mode, validate},
};
use std::time::{Duration, Instant};

#[test]
#[ignore = "real 125 second search"]
fn timed_rounds_are_strict_and_bounded() {
    let inst = read_instance("data/train/set_000050.json").unwrap();
    let opts = Options {
        cell_budget: Some(20.),
        squeeze_secs: 10.,
        ..Options::timed(125.).unwrap()
    };
    let start = Instant::now();
    let out = solve(&inst, &opts).unwrap();
    let elapsed = start.elapsed();
    println!(
        "sets={} elapsed={elapsed:?} trace={}",
        out.final_n,
        format_trace(&out.trace)
    );
    let report = validate(&inst, &emit(&inst, &out.solution), Mode::Strict).unwrap();
    assert_eq!((report.ne, report.n_valid), (0, out.final_n));
    assert!(out.trace.iter().any(|e| e.phase == "round_end"));
    assert!(elapsed <= Duration::from_secs(126));
}
