use hpfn::{
    Placement, Solution,
    engine::{Angles, StripJob, solve_strip},
    io::{emit, parse_instance},
    shelf,
    solve::{Options, Strategy, solve},
    validate::{Mode, Violation, repair, validate},
};
use serde_json::{Value, json};
use std::{fs, path::Path, process::Command};

fn input(shape: &str, limit: &str) -> String {
    format!(r#"{{"L":80,"W":40,"pieces":[{{"id":"grain","quantity":1,{shape},{limit}}}]}}"#)
}

const POLY: &str = r#""vertices":[[0,0],[10,0],[0,6]]"#;
const DISK: &str = r#""radius":5"#;

#[test]
fn sampling_errors_reach_the_solver() {
    let inst = parse_instance(&input(POLY, r#""rotation":{"min":0,"max":36}"#)).unwrap();
    let mut opts = Options {
        strategy: Strategy::B,
        max_k: 1,
        cell_secs: 0.,
        deadline: 2.,
        range_step_deg: 0.01,
        ..Default::default()
    };
    let err = solve(&inst, &opts).err().expect("3601 samples");
    assert!(err.contains("grain") && err.contains("3600"), "{err}");
    opts.cell_angles = Angles::Discrete(vec![0.]);
    assert!(solve(&inst, &opts).is_ok());
}

#[test]
fn strip_uses_individual_limits_and_preserves_free_hints() {
    let inst = parse_instance(
        r#"{"L":400,"W":100,"pieces":[
        {"id":"a","quantity":1,"vertices":[[0,0],[40,0],[0,20]],"angles":[180]},
        {"id":"b","quantity":1,"vertices":[[0,0],[40,0],[0,20]],"rotation":{"min":-5,"max":5}},
        {"id":"c","quantity":1,"vertices":[[0,0],[40,0],[0,20]]}
    ]}"#,
    )
    .unwrap();
    let job = StripJob {
        angles: Angles::Discrete(vec![90.]),
        explore_secs: 0.,
        compress_secs: 0.,
        range_step_deg: 10.,
        ..Default::default()
    };
    let strip = solve_strip(&inst, &job).unwrap();
    assert_eq!(strip.placements.len(), 3);
    for pose in strip.placements {
        let theta = pose.theta.sin().atan2(pose.theta.cos()).to_degrees();
        assert!((theta.abs() - [180., 5., 90.][pose.type_idx]).abs() < 1e-3);
    }
}

#[test]
fn malformed_limits_name_the_piece() {
    for shape in [POLY, DISK] {
        for limit in [
            r#""angles":[0],"rotation":{"min":0,"max":1}"#,
            r#""rotation":{"min":4,"max":3}"#,
            r#""rotation":{"min":0,"max":1e999}"#,
            r#""angles":[1e999]"#,
            r#""angles":[]"#,
            r#""angles":null"#,
            r#""rotation":{"min":0}"#,
            r#""rotation":[0,90]"#,
            r#""rotation":{"min":"0","max":90}"#,
        ] {
            let err = parse_instance(&input(shape, limit)).unwrap_err();
            assert!(err.contains("grain"), "{limit}: {err}");
        }
    }
}

#[test]
fn signed_fit_controls_validation_and_repair() {
    let inst = parse_instance(&input(POLY, r#""rotation":{"min":-5,"max":5}"#)).unwrap();
    let pose = |set_id, deg: f64| Placement {
        set_id,
        type_idx: 0,
        theta: deg.to_radians(),
        tx: 20. * set_id as f64,
        ty: 15.,
    };
    let sol = Solution {
        placements: vec![pose(1, 355.), pose(2, 10.), pose(3, 3.)],
    };
    for mode in [Mode::Strict, Mode::Checker] {
        let report = validate(&inst, &emit(&inst, &sol), mode).unwrap();
        assert_eq!((report.n_valid, report.ne), (2, 1));
        assert!(report.violations[&2].contains(&Violation::Rotation));
        assert_eq!(repair(&inst, &sol, mode).unwrap().placements.len(), 2);
    }
}

#[test]
fn shelf_obeys_polygon_limits_and_ignores_circle_limits() {
    for limit in [r#""angles":[90]"#, r#""rotation":{"min":90,"max":91}"#] {
        for shape in [POLY, DISK] {
            let inst = parse_instance(&input(shape, limit)).unwrap();
            assert_eq!(inst.has_limits(), shape == POLY);
            assert!(!inst.types()[0].rot.allows(0.));
            let sol = shelf::solve(&inst);
            assert!(!sol.placements.is_empty());
            let report = validate(&inst, &emit(&inst, &sol), Mode::Strict).unwrap();
            assert_eq!(report.ne, 0);
        }
    }
    let inst = parse_instance(&input(POLY, r#""rotation":{"min":-5,"max":355}"#)).unwrap();
    assert!(!inst.has_limits());
}

// Measure the turn of the longest vector from vertex zero, independently of fit and Rot.
fn vector(vertices: &Value, i: usize) -> [f64; 2] {
    [0, 1].map(|k| vertices[i][k].as_f64().unwrap() - vertices[0][k].as_f64().unwrap())
}

fn check_angles(problem: &Value, layout: &Value, list: bool) -> usize {
    let mut count = 0;
    for pose in layout["placements"].as_array().unwrap() {
        let piece = problem["pieces"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["id"] == pose["piece_id"])
            .unwrap();
        if piece["radius"].is_number() {
            continue;
        }
        let v = &piece["vertices"];
        let i = (1..v.as_array().unwrap().len())
            .max_by(|&i, &j| {
                let len = |k| {
                    let [x, y] = vector(v, k);
                    x.hypot(y)
                };
                len(i).total_cmp(&len(j))
            })
            .unwrap();
        let [x, y] = vector(v, i);
        let [u, w] = vector(&pose["vertices"], i);
        let angle = (x * w - y * u).atan2(x * u + y * w).abs();
        let error = if list {
            angle.min(std::f64::consts::PI - angle)
        } else {
            angle - 5_f64.to_radians()
        };
        assert!(
            error <= 1e-4,
            "{} at {} degrees",
            pose["piece_id"],
            angle.to_degrees()
        );
        count += 1;
    }
    count
}

#[test]
fn independent_angle_check_counts_null_radius_polygons() {
    let vertices = json!([[0, 0], [10, 0], [0, 6]]);
    let problem = json!({"pieces":[
        {"id":"poly","vertices":vertices,"radius":null},
        {"id":"disk","radius":5}
    ]});
    let layout = json!({"placements":[
        {"piece_id":"poly","vertices":vertices},
        {"piece_id":"disk","center":[20,20]}
    ]});
    assert_eq!(check_angles(&problem, &layout, true), 1);
}

#[test]
#[ignore = "six 60-second solver runs on training data"]
fn constrained_training_layouts() {
    let train = Path::new("data/train");
    let dir = Path::new("target/flex-fixtures");
    fs::create_dir_all(dir).unwrap();
    let last = fs::read_dir(train)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
        .max()
        .unwrap();
    for source in [
        train.join("set_000000.json"),
        train.join("set_000500.json"),
        last,
    ] {
        for key in ["angles", "rotation"] {
            let name = format!("{}-{key}", source.file_stem().unwrap().to_str().unwrap());
            let path = dir.join(format!("{name}.json"));
            let out = dir.join(format!("{name}.out.json"));
            let mut problem: Value = serde_json::from_slice(&fs::read(&source).unwrap()).unwrap();
            for piece in problem["pieces"].as_array_mut().unwrap() {
                piece[key] = if key == "angles" {
                    json!([0, 180])
                } else {
                    json!({"min":-5,"max":5})
                };
            }
            fs::write(&path, serde_json::to_vec(&problem).unwrap()).unwrap();
            // A stale layout from an earlier run must not pass for this one.
            let _ = fs::remove_file(&out);
            let solve = Command::new(env!("CARGO_BIN_EXE_hpfn"))
                .arg("solve")
                .arg(&path)
                .args(["--deadline", "60", "-o"])
                .arg(&out)
                .output()
                .unwrap();
            assert!(solve.status.success(), "{name}: {solve:?}");
            let check = Command::new(env!("CARGO_BIN_EXE_hpfn"))
                .arg("validate")
                .arg(&path)
                .arg(&out)
                .args(["--mode", "checker", "--json"])
                .output()
                .unwrap();
            assert!(check.status.success(), "{name}: {check:?}");
            let report: Value = serde_json::from_slice(&check.stdout).unwrap();
            let sets = report["n_valid"].as_u64().unwrap();
            assert!(sets > 0 && report["ne"] == 0, "{name}: {report}");
            let layout = serde_json::from_slice(&fs::read(out).unwrap()).unwrap();
            let polygons = check_angles(&problem, &layout, key == "angles");
            assert!(polygons > 0);
            println!("{name}: {sets} sets, {polygons} polygon angles, ne=0");
        }
    }
}

#[test]
fn limits_under_another_name_are_refused() {
    let parse = |top: &str, piece: &str| {
        hpfn::io::parse_instance(&format!(
            r#"{{"L":100,"W":50{top},"pieces":[{{"id":"a","quantity":1,"vertices":[[0,0],[9,0],[0,9]]{piece}}}]}}"#
        ))
    };
    for ok in [
        "",
        r#","rotation":{"min":0,"max":5}"#,
        r#","angles":[0]"#,
        r#","name":"x""#,
    ] {
        parse("", ok).unwrap();
    }
    for name in [
        "rectangle",
        "triangle_count",
        "protocol_version",
        "area",
        "saturn",
    ] {
        let field = format!(r#","{name}":1"#);
        parse(&field, &field).unwrap();
    }
    parse(r#","metadata":1e999"#, r#","note":1e999"#).unwrap();
    for name in [
        "allowed_rotations",
        "allowedrotation",
        "Angle",
        "maxAngle",
        "grainline",
        "orientations",
        "theta_min",
        "ROTATION",
        "MAX_ANGLE",
        "ANGLES",
        "pieceTHETA",
        "maxCWAngle",
    ] {
        let field = format!(r#","{name}":[0,180]"#);
        assert!(parse("", &field).unwrap_err().contains(name));
        assert!(parse(&field, "").unwrap_err().contains(name));
    }
    assert!(parse(r#","rotation":180"#, "").is_err());
    for extra in [r#""step":90"#, r#""allowed_rotations":[0]"#] {
        let limit = format!(r#","rotation":{{"min":0,"max":360,{extra}}}"#);
        assert!(parse("", &limit).is_err());
    }
    assert!(hpfn::io::parse_instance(r#"[100,50,[["b",1,null,2]]]"#).is_err());
    // A positional piece does not hide the names of the others, and every
    // skipped field can be reported.
    let mixed = r#"{"L":100,"W":50,"tilt":1,"pieces":[["b",1,null,2],
        {"id":"a","quantity":1,"radius":3,"swing":[0]}]}"#;
    hpfn::io::parse_instance(mixed).unwrap();
    assert_eq!(hpfn::io::unknown_fields(mixed), ["swing", "tilt"]);
    assert!(hpfn::io::parse_instance(&mixed.replace("swing", "allowed_rotations")).is_err());
}
