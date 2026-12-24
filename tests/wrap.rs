use hpfn::{
    io::parse_instance,
    validate::{Mode, validate},
};
use std::{fs, process::Command, time::Instant};

const RECT: &str = r#"{"L":500,"W":40.02,"pieces":[{"id":"r","quantity":1,"vertices":[[0,0],[100,0],[100,40],[0,40]],"angles":[0]}]}"#;
const SLANT: &str = r#"{"L":500,"W":40.02,"pieces":[{"id":"p","quantity":1,"vertices":[[0,0],[100,0],[140,40],[40,40]],"angles":[0]}]}"#;
const TRI: &str = r#"{"L":500,"W":40.02,"pieces":[{"id":"t","quantity":2,"vertices":[[0,0],[100,0],[0,40]],"angles":[0,180]}]}"#;

fn run(
    input: &str,
    sets: &str,
    secs: &str,
    symmetric: bool,
    error: Option<&str>,
    overrides: &[(&str, &str)],
) -> (String, String) {
    run_wrap(input, sets, secs, symmetric, error, overrides, None)
}

fn run_wrap(
    input: &str,
    sets: &str,
    secs: &str,
    symmetric: bool,
    error: Option<&str>,
    overrides: &[(&str, &str)],
    slack: Option<&str>,
) -> (String, String) {
    let base = std::env::temp_dir().join(format!(
        "hpfn-wrap-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let src = base.with_extension("input.json");
    let dst = base.with_extension("output.json");
    fs::write(&src, input).unwrap();
    fs::write(&dst, "untouched").unwrap();
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_hpfn"));
    cmd.envs(overrides.iter().copied());
    cmd.arg("wrap")
        .arg(&src)
        .args(["--sets", sets, "--secs", secs, "--seed", "1", "-o"])
        .arg(&dst);
    if symmetric {
        cmd.arg("--symmetric");
    }
    if let Some(mm) = slack {
        cmd.args(["--slack", mm]);
    }
    let start = Instant::now();
    let out = cmd.output().unwrap();
    let elapsed = start.elapsed().as_secs_f64();
    let text = fs::read_to_string(&dst).unwrap();
    fs::remove_file(src).unwrap();
    fs::remove_file(dst).unwrap();
    let stderr = String::from_utf8(out.stderr).unwrap();
    let line = String::from_utf8(out.stdout).unwrap();
    if let Some(error) = error {
        assert!(!out.status.success() && stderr.contains(error), "{stderr}");
        assert_eq!(text, "untouched");
        assert!(line.is_empty());
    } else {
        assert!(out.status.success(), "{stderr}");
        assert!(elapsed <= secs.parse::<f64>().unwrap() + 3., "{elapsed}");
        assert_eq!(line.lines().count(), 1);
        assert!(line.starts_with(&format!("wrap: sets={sets} ")), "{line}");
        let keys: Vec<_> = line
            .split_whitespace()
            .skip(1)
            .map(|field| field.split_once('=').unwrap().0)
            .collect();
        assert_eq!(
            keys,
            [
                "sets",
                "period",
                "jam_period",
                "box",
                "density",
                "evals",
                "elapsed"
            ]
        );
        let report = validate(&parse_instance(input).unwrap(), &text, Mode::Strict).unwrap();
        assert_eq!(
            (report.n_valid, report.ne),
            (sets.parse().unwrap(), 0),
            "{report:?}"
        );
    }
    (line, text)
}

fn value(line: &str, key: &str) -> f64 {
    line.split_whitespace()
        .find_map(|s| s.strip_prefix(key)?.strip_prefix('=')?.parse().ok())
        .unwrap()
}

fn worked(input: &str, sym: bool, range: std::ops::RangeInclusive<f64>) -> (f64, f64) {
    let (line, text) = run(input, "1", "1", sym, None, &[]);
    let jam = value(&line, "jam_period");
    let period = value(&line, "period");
    assert!(range.contains(&jam) && range.contains(&period), "{line}");
    assert!(
        value(&line, "evals") > 0. && value(&line, "elapsed") <= 4.,
        "{line}"
    );
    let inst = parse_instance(input).unwrap();
    assert!((value(&line, "density") - inst.set_area() / (inst.w * jam)).abs() < 1e-6);
    let mut layout: serde_json::Value = serde_json::from_str(&text).unwrap();
    let poses = layout["placements"].as_array_mut().unwrap();
    let block = poses.clone();
    assert_eq!(poses.len(), if sym { 2 } else { 1 });
    for k in 1..3 {
        for mut p in block.clone() {
            p["set_id"] = (k + 1).into();
            for v in p["vertices"].as_array_mut().unwrap() {
                v[0] = (v[0].as_f64().unwrap() + k as f64 * jam).into();
            }
            poses.push(p);
        }
    }
    let r = validate(&inst, &layout.to_string(), Mode::Strict).unwrap();
    assert_eq!((r.n_valid, r.ne), (3, 0), "{r:?}");
    (period, value(&line, "box"))
}

#[test]
fn rectangle_self_contact() {
    // One full-height rectangle meets its next copy at 100 + 1 mm.
    worked(RECT, false, 100.99..=101.5);
}

#[test]
fn slant_period_below_box() {
    // A 1 mm normal gap on a 45 degree edge costs sqrt(2) horizontally.
    let (period, width) = worked(SLANT, false, 101.4..=102.5);
    assert!((width - 140.).abs() < 1e-5 && period < width);
}

#[test]
fn slant_slack_limits_period_before_exact_shrink() {
    // Parallel sides x-y=100 and x-y=P are (P-100)/sqrt(2) apart.
    // At Sparrow's 1.01 gap P >= 101.42836. The 140 mm span also needs
    // P+s >= 140+1.01, so the wall limits are 141.01 and 121.01.
    // From s=40 on, self-contact dominates. The exact pass is unwalled.
    for (mm, expected) in [
        ("0", 141.01),
        ("20", 121.01),
        ("40", 101.42836),
        ("80", 101.42836),
    ] {
        let (line, _) = run_wrap(SLANT, "1", "1", false, None, &[], Some(mm));
        let period = value(&line, "period");
        let width = value(&line, "box");
        assert!((period - expected).abs() < 0.5, "{line}");
        assert!((width - 140.).abs() < 1e-5, "{line}");
        assert!(width - period <= mm.parse::<f64>().unwrap(), "{line}");
    }
}

#[test]
fn invalid_slack_preserves_output() {
    for mm in ["-1", "NaN", "inf", "-inf"] {
        run_wrap(RECT, "1", "1", false, Some("slack"), &[], Some(mm));
    }
}

#[test]
fn slack_limits_neighbor_overlap_in_exported_block() {
    let paired = SLANT.replace("[0]", "[0,180]");
    for sym in [false, true] {
        for mm in ["0", "30", "200"] {
            let (line, text) = run_wrap(&paired, "2", "0.3", sym, None, &[], Some(mm));
            let layout: serde_json::Value = serde_json::from_str(&text).unwrap();
            let poses = layout["placements"].as_array().unwrap();
            assert_eq!(poses.len(), 2);
            let xs = poses
                .iter()
                .flat_map(|p| p["vertices"].as_array().unwrap())
                .map(|v| v[0].as_f64().unwrap());
            let width =
                xs.clone().fold(f64::NEG_INFINITY, f64::max) - xs.fold(f64::INFINITY, f64::min);
            assert!((value(&line, "box") - width).abs() < 1e-5, "{line}");
            assert!(
                width - value(&line, "period") <= mm.parse::<f64>().unwrap(),
                "{line}"
            );
        }
    }
}

#[test]
fn triangle_odd_sets_even_demand() {
    // The vertical gap costs 1 and the diagonal costs hypot(100,40)/40.
    // Thus 100 + 1 + sqrt(7.25) = 103.69, with only one free pose.
    worked(TRI, true, 103.6..=106.);
}

#[test]
fn both_search_phases_can_reduce_the_period() {
    // A 90% shrink would go below the area floor (4000 / 42.03).
    // Disable each phase in turn that way. Only the other phase can
    // improve the 140 mm box before f64 compression runs.
    for (explore, compress) in [("0.9", "0.005,0.001"), ("0.005", "0.9,0.9")] {
        let (line, _) = run(
            SLANT,
            "1",
            "1",
            false,
            None,
            &[("HPFN_SHRINK_STEP", explore), ("HPFN_CMPR_RANGE", compress)],
        );
        assert!((101.4..102.5).contains(&value(&line, "period")), "{line}");
    }
}

#[test]
fn exports_every_set_in_both_modes() {
    let paired = RECT.replace("[0]", "[0,180]");
    for sym in [false, true] {
        let (line, _) = run(&paired, "2", "0.25", sym, None, &[]);
        // Two 100 mm rectangles and a 1 mm gap at both joins.
        assert!(
            (202.0..202.5).contains(&value(&line, "jam_period")),
            "{line}"
        );
    }
}

#[test]
fn refusals_leave_output_untouched() {
    for (input, sets, secs, sym, reason) in [
        (RECT, "0", "1", false, "sets"),
        (RECT, "1", "0", false, "secs"),
        (RECT, "1", "NaN", false, "secs"),
        (RECT, "1", "inf", false, "secs"),
        (RECT, "1", "1", true, "even"),
        (RECT, "2", "1", true, "180"),
    ] {
        run(input, sets, secs, sym, Some(reason), &[]);
    }
}
