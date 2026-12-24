use hpfn::{
    io::parse_instance,
    validate::{Mode, validate},
};
use std::{fs, process::Command, time::Instant};

const SLANT: &str = r#"{"L":550,"W":40.02,"pieces":[{"id":"p","quantity":1,"vertices":[[0,0],[100,0],[140,40],[40,40]],"angles":[0]}]}"#;
const CELL: &str = r#"{"placements":[{"set_id":1,"piece_id":"p","vertices":[[0,0.01],[100,0.01],[140,40.01],[40,40.01]]}]}"#;

fn run(
    input: &str,
    cell: &str,
    period: &str,
    target: u32,
    end: &str,
    code: i32,
    reason: &str,
) -> String {
    let base = std::env::temp_dir().join(format!(
        "hpfn-weave-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let src = base.with_extension("input.json");
    let pattern = base.with_extension("pattern.json");
    let dst = base.with_extension("output.json");
    fs::write(&src, input).unwrap();
    fs::write(&pattern, cell).unwrap();
    fs::write(&dst, "untouched").unwrap();
    let start = Instant::now();
    let out = Command::new(env!("CARGO_BIN_EXE_hpfn"))
        .env("HPFN_DEBUG", "1")
        .arg("weave")
        .arg(&src)
        .arg(&pattern)
        .args([
            "--period",
            period,
            "--sets",
            "1",
            "--target",
            &target.to_string(),
            "--end-mm",
            end,
            "--threads",
            "2",
            "--secs",
            "0.6",
            "--squeeze-secs",
            "0.5",
            "-o",
        ])
        .arg(&dst)
        .output()
        .unwrap();
    assert!(start.elapsed().as_secs_f64() < 6.1);
    let text = fs::read_to_string(&dst).unwrap();
    for path in [src, pattern, dst] {
        fs::remove_file(path).unwrap();
    }
    let line = String::from_utf8(out.stdout).unwrap();
    let err = String::from_utf8(out.stderr).unwrap();
    assert_eq!(out.status.code(), Some(code), "{line} {err}");
    assert!(err.contains(reason), "{err}");
    assert_eq!(line.lines().count(), 1, "{line}");
    assert!(
        line.starts_with(&format!("weave: target={target} ")),
        "{line}"
    );
    assert!(line.contains(&format!(" fits={} ", code == 0)), "{line}");
    if code != 1 {
        let lanes: Vec<_> = err.lines().filter(|l| l.contains("cut=")).collect();
        assert_eq!(lanes.len(), 2, "{err}");
        assert!(lanes[0].contains("lane=0") && lanes[1].contains("lane=1"));
        assert!(line.contains(" lanes=2 "));
    }
    if code == 0 {
        let r = validate(&parse_instance(input).unwrap(), &text, Mode::Strict).unwrap();
        assert_eq!((r.n_valid, r.ne), (target as usize, 0), "{r:?}");
        let json: serde_json::Value = serde_json::from_str(&text).unwrap();
        let poses = json["placements"].as_array().unwrap();
        for id in 1..=target {
            for t in parse_instance(input).unwrap().types() {
                assert_eq!(
                    poses
                        .iter()
                        .filter(|p| p["set_id"] == id && p["piece_id"] == t.id)
                        .count(),
                    t.qty as usize
                );
            }
        }
    } else {
        assert_eq!(text, "untouched");
    }
    line
}

fn number(line: &str, key: &str) -> f64 {
    line.split_whitespace()
        .find_map(|s| s.strip_prefix(key)?.strip_prefix('=')?.parse().ok())
        .unwrap()
}

#[test]
fn slanted_edges_and_half_turns() {
    // A 1.01 mm normal gap adds sqrt(2)*1.01 horizontally. The first
    // box costs 140, then four pitches of ~101.43 give 545.72, not 507.
    // 100 mm per end reserves ceil(200/101.43)=2 sets across both ends.
    for angles in ["[0]", "[0,180]"] {
        let line = run(
            &SLANT.replace("[0]", angles),
            CELL,
            "101.43",
            5,
            "100",
            0,
            "",
        );
        assert!(
            line.contains("middle=3 ") && line.contains("squeezed=- "),
            "{line}"
        );
        let length = number(&line, "length");
        assert!((545.5..546.).contains(&length), "{line}");
        assert!(
            (length - number(&line, "left") - number(&line, "right") - 3. * 101.43).abs() < 1e-5
        );
    }
}

#[test]
fn overlength_preserves_destination() {
    // 140 + 5*101.43 = 647.15, beyond even the 2% squeeze window.
    let line = run(SLANT, CELL, "101.43", 6, "100", 3, "");
    assert!((646.9..647.5).contains(&number(&line, "length")), "{line}");
    assert!(line.contains("squeezed=- "));
}

#[test]
fn asymmetric_right_edge_and_complete_mixed_sets() {
    // Two 10 mm rectangles and a 30 mm trapezoid fit one 53.1 mm
    // pitch with three 1.03 mm gaps. The trapezoid cannot turn on
    // the sheet. Its right-end search must therefore use 180 degrees.
    let input = r#"{"L":180,"W":40.02,"pieces":[
        {"id":"a","quantity":1,"vertices":[[0,0],[30,0],[15,40],[0,40]],"angles":[0]},
        {"id":"b","quantity":2,"vertices":[[0,0],[10,0],[10,40],[0,40]],"angles":[0]}]}"#;
    let pattern = r#"{"placements":[
        {"set_id":1,"piece_id":"a","vertices":[[0,0.01],[30,0.01],[15,40.01],[0,40.01]]},
        {"set_id":1,"piece_id":"b","vertices":[[31.03,0.01],[41.03,0.01],[41.03,40.01],[31.03,40.01]]},
        {"set_id":1,"piece_id":"b","vertices":[[42.06,0.01],[52.06,0.01],[52.06,40.01],[42.06,40.01]]}]}"#;
    let line = run(input, pattern, "53.1", 3, "50", 0, "");
    assert!(line.contains("middle=1 "), "{line}");
}

#[test]
fn long_piece_and_empty_end() {
    // ceil(400/471.1)=1 odd piece. The empty end still pays the overhang.
    let input = SLANT
        .replace("550", "1500")
        .replace("100", "470")
        .replace("140", "470")
        .replace("[40,40]", "[0,40]");
    let pattern = CELL
        .replace("100", "470")
        .replace("140", "470")
        .replace("[40,40.01]", "[0,40.01]");
    let line = run(&input, &pattern, "471.1", 3, "200", 0, "");
    assert!(
        line.contains("middle=2 ") && number(&line, "length") >= 1412.,
        "{line}"
    );
}

#[test]
fn circles_and_squeeze() {
    // Two middle joins at 11.5 and two free joins at ~11.01 give
    // 10 + 23 + 22.02 = 55.02. Squeeze can reach 54.7 (minimum ~54).
    let input = r#"{"L":54.7,"W":10.1,"pieces":[{"id":"c","quantity":1,"radius":5}]}"#;
    let cell = r#"{"placements":[{"piece_id":"c","set_id":1,"center":[5,5.05]}]}"#;
    let line = run(input, cell, "11.5", 5, "10", 0, "");
    assert!(
        number(&line, "length") > 54.7 && number(&line, "squeezed") <= 54.7,
        "{line}"
    );
}

#[test]
fn uncertified_period() {
    run(SLANT, CELL, "101", 5, "100", 1, "period");
}
#[test]
fn zero_target() {
    run(SLANT, CELL, "101.43", 0, "100", 1, "target");
}
#[test]
fn no_middle() {
    run(SLANT, CELL, "101.43", 5, "350", 1, "middle");
}
#[test]
fn incomplete_pattern() {
    run(
        &SLANT.replace("quantity\":1", "quantity\":2"),
        CELL,
        "101.43",
        5,
        "100",
        1,
        "counts",
    );
}
