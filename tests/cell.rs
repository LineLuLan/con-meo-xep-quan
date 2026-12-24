use hpfn::{
    Instance, Placement, Solution,
    cell::{Options, search},
    io::{emit, parse_instance},
    squeeze::{SqueezeOptions, read_layout, squeeze},
    validate::{Mode, validate},
};
use std::{fs, process::Command, time::Instant};

const ROWS: &str = r#"{"L":28,"W":21.1,"pieces":[
    {"id":"a","quantity":1,"vertices":[[0,0],[13,0],[13,10],[0,10]],"angles":[0,180]},
    {"id":"b","quantity":1,"vertices":[[0,0],[9,0],[9,10],[0,10]],"angles":[0]}
]}"#;

fn rows() -> (Instance, Solution) {
    let mut placements = Vec::new();
    for (type_idx, stride) in [14.01, 10.01].into_iter().enumerate() {
        for set_id in 1..=2 {
            placements.push(Placement {
                type_idx,
                set_id,
                theta: 0.,
                tx: 1. + stride * f64::from(set_id - 1),
                ty: 0.01 + type_idx as f64 * 11.02,
            });
        }
    }
    (parse_instance(ROWS).unwrap(), Solution { placements })
}

#[test]
fn cli_one_copy_one_line_and_deadline() {
    let (inst, layout) = rows();
    let dir = std::env::temp_dir().join(format!("hpfn-cell-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    fs::write(dir.join("in.json"), ROWS).unwrap();
    fs::write(dir.join("layout.json"), emit(&inst, &layout)).unwrap();
    let run = || {
        Command::new(env!("CARGO_BIN_EXE_hpfn"))
            .current_dir(&dir)
            .args([
                "cell",
                "in.json",
                "layout.json",
                "--secs",
                "0.15",
                "--seed",
                "42",
                "--workers",
                "2",
                "-o",
                "out.json",
            ])
            .output()
            .unwrap()
    };
    let start = Instant::now();
    let out = run();
    let elapsed = start.elapsed().as_secs_f64();
    let saved = fs::read_to_string(dir.join("out.json"));
    if saved.is_ok() {
        fs::remove_file(dir.join("out.json")).unwrap();
    }
    fs::write(dir.join("layout.json"), r#"{"placements":[]}"#).unwrap();
    let bad = run();
    let wrote_bad = dir.join("out.json").exists();
    fs::remove_dir_all(dir).unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(elapsed <= 2.15);
    assert!(!bad.status.success() && !wrote_bad);
    let line = String::from_utf8(out.stdout).unwrap();
    assert_eq!(line.lines().count(), 1);
    let fields: Vec<_> = line.split_whitespace().collect();
    assert_eq!(&fields[..2], &["cell:", "sets=2"]);
    assert_eq!(fields.len(), 10);
    for (field, name) in fields[2..].iter().zip([
        "box",
        "start_period",
        "jam_period",
        "final_period",
        "tries",
        "accepted",
        "misses",
        "secs",
    ]) {
        let (key, value) = field.split_once('=').unwrap();
        assert_eq!(key, name);
        if matches!(key, "tries" | "accepted" | "misses") {
            let n = value.parse::<usize>().unwrap();
            if key == "tries" {
                assert!(n > 0);
            }
        } else {
            assert_eq!(value.split_once('.').unwrap().1.len(), 3);
        }
    }
    let saved = read_layout(&inst, &saved.unwrap()).unwrap();
    assert_eq!(saved.placements.len(), 4);
    let left = saved
        .placements
        .iter()
        .map(|p| {
            let x = if p.type_idx == 0 { 13. } else { 9. };
            p.tx + (x * p.theta.cos()).min(0.)
        })
        .fold(f64::INFINITY, f64::min);
    assert!(left.abs() < 1e-8);
}

fn options(moves: usize) -> Options {
    Options {
        secs: 15.,
        seed: 42,
        workers: 1,
        move_limit: Some(moves),
    }
}

#[test]
fn parallelogram_beats_flat_walls() {
    let inst = parse_instance(
        r#"{"L":40,"W":10.01,"pieces":[
        {"id":"p","quantity":1,"vertices":[[0,0],[8,0],[18,10],[10,10]],"angles":[0]}]}"#,
    )
    .unwrap();
    let sol = Solution {
        placements: vec![Placement {
            type_idx: 0,
            set_id: 1,
            tx: 3.,
            ty: 0.005,
            theta: 0.,
        }],
    };
    let r = search(&inst, &sol, &options(0)).unwrap();
    // 8 + 1/sin(45 degrees) = 9.414213562 mm.
    assert!((r.final_period - 9.414213562).abs() < 0.05, "{r:?}");
    assert!((r.box_len - 18.).abs() < 1e-8);
    let flat = squeeze(&inst, &sol, 9.42, &SqueezeOptions::default(), &|| false);
    assert!(!flat.reached && flat.len >= 18. - 1e-6);
}

#[test]
fn swap_balances_rows_and_preserves_allowed_angles() {
    let (inst, layout) = rows();
    // A single exchange leaves a 13 and a 9 in each row. No rotation
    // or single-piece relocation can change both rows' widths this way.
    let r = (0..32)
        .map(|seed| search(&inst, &layout, &Options { seed, ..options(1) }).unwrap())
        .find(|r| r.final_period < 24.05)
        .expect("one exchange should balance the two rows");
    assert!(r.jam_period >= 28. && r.final_period < 24.05, "{r:?}");
    assert_eq!((r.tries, r.accepted), (1, 1));
    for p in r.solution.placements {
        assert!(inst.types()[p.type_idx].rot.allows(p.theta));
    }
}

#[test]
fn three_strict_copies_and_replay() {
    let (mut inst, layout) = rows();
    inst.l = 120.;
    let run = || {
        let r = search(&inst, &layout, &options(16)).unwrap();
        assert_eq!((r.tries, r.sets), (16, 2));
        let mut copies = Solution { placements: vec![] };
        for i in 0..3 {
            for mut p in r.solution.placements.clone() {
                p.set_id += i * 2;
                p.tx += f64::from(i) * r.final_period;
                copies.placements.push(p);
            }
        }
        let report = validate(&inst, &emit(&inst, &copies), Mode::Strict).unwrap();
        assert_eq!((report.n_valid, report.ne), (6, 0));
        (
            emit(&inst, &r.solution),
            r.final_period,
            r.accepted,
            r.misses,
        )
    };
    assert_eq!(run(), run());
}

#[test]
fn rejects_missing_piece() {
    let (inst, mut layout) = rows();
    layout.placements.pop();
    assert!(
        search(&inst, &layout, &options(0))
            .unwrap_err()
            .contains("Incomplete")
    );
}

#[test]
fn rejects_bad_input_rotation() {
    let (inst, mut layout) = rows();
    layout.placements[2].theta = std::f64::consts::PI;
    layout.placements[2].tx += 9.;
    layout.placements[2].ty += 10.;
    assert!(
        search(&inst, &layout, &options(0))
            .unwrap_err()
            .contains("Rotation")
    );
}

#[test]
fn rejects_overlapping_input() {
    let (inst, mut layout) = rows();
    layout.placements[1].tx = 2.;
    assert!(
        search(&inst, &layout, &options(0))
            .unwrap_err()
            .contains("Gap")
    );
}

#[test]
fn rejects_bad_pose() {
    let (inst, mut layout) = rows();
    layout.placements[0].type_idx = usize::MAX;
    assert!(search(&inst, &layout, &options(0)).is_err());
    layout.placements[0].type_idx = 0;
    layout.placements[0].ty = f64::NAN;
    assert!(search(&inst, &layout, &options(0)).is_err());
}

#[test]
fn rejects_bad_time() {
    let (inst, layout) = rows();
    assert!(
        search(
            &inst,
            &layout,
            &Options {
                secs: -1.,
                ..options(0)
            }
        )
        .is_err()
    );
}

#[test]
fn rejects_zero_workers() {
    let (inst, layout) = rows();
    assert!(
        search(
            &inst,
            &layout,
            &Options {
                workers: 0,
                ..options(0)
            }
        )
        .is_err()
    );
}
