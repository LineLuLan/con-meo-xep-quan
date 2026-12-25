use hpfn::{
    Instance, Placement, Solution,
    geom::{Point, area},
    io::{emit, parse_instance},
    sheet::Shape,
    shelf,
    validate::{Mode, Violation, repair, validate},
};
use serde_json::{Value, json};
use std::{fs, path::PathBuf, process::Command, time::Instant};

const REFUSAL: &str = "sheet outline and holes are not supported here yet";
const MODES: [Mode; 2] = [Mode::Checker, Mode::Strict];

fn rect(x: f64, y: f64, w: f64, h: f64) -> [Point; 4] {
    [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
}
fn square() -> Value {
    json!({"vertices":rect(0.,0.,10.,10.)})
}
fn l_shape() -> Value {
    json!([[0, 0], [100, 0], [100, 30], [60, 30], [60, 50], [0, 50]])
}
fn job(sheet: Value, mut piece: Value) -> String {
    piece["id"] = json!("p");
    piece["quantity"] = json!(1);
    json!({"L":100,"W":50,"pieces":[piece],"sheet":sheet}).to_string()
}
fn parse(sheet: Value) -> Instance {
    parse_instance(&job(sheet, square())).unwrap()
}
fn pose(tx: f64, ty: f64) -> Placement {
    Placement {
        type_idx: 0,
        set_id: 1,
        theta: 0.,
        tx,
        ty,
    }
}
fn layout(p: Placement) -> Solution {
    Solution {
        placements: vec![p],
    }
}

#[test]
fn rectangle_baseline() {
    let inst = parse_instance(include_str!(
        "../dashboard/src/lib/fixtures/set_000023.json"
    ))
    .unwrap();
    assert!(inst.sheet().is_none());
    let bytes = emit(&inst, &shelf::solve(&inst));
    // Captured from the pre-sheet CLI with --deadline 0.
    let checksum = bytes
        .bytes()
        .fold(0u64, |h, c| h.wrapping_mul(31).wrapping_add(c.into()));
    assert_eq!((bytes.len(), checksum), (406088, 8848931724985124723));
    for mode in MODES {
        let r = validate(&inst, &bytes, mode).unwrap();
        assert_eq!((r.n_valid, r.ne, r.wa), (18, 0, 3348132.9311339995));
    }
}

#[test]
fn sheet_forms() {
    for (sheet, present) in [
        (json!({}), false),
        (json!({"holes":[]}), false),
        (json!({"outline":rect(0.,0.,100.,50.)}), true),
        (json!({"holes":[square()]}), true),
        (json!({"holes":[{"center":[-4,55],"radius":1}]}), true),
        (
            json!({"outline":l_shape(),"holes":[square(),{"center":[60,30],"radius":8}]}),
            true,
        ),
    ] {
        assert_eq!(parse(sheet).sheet().is_some(), present);
    }
    let snapped = parse(json!({"outline":[[-1e-9,0],[99.9999999995,0],[100,50],[0,50]]}));
    assert!(snapped.sheet().unwrap().forbidden().is_empty());
    let mut input: Value = serde_json::from_str(&job(json!({}), square())).unwrap();
    for key in ["L", "W"] {
        let old = input.as_object_mut().unwrap().remove(key).unwrap();
        assert!(
            parse_instance(&input.to_string())
                .unwrap_err()
                .contains(key)
        );
        input[key] = old;
    }
}

#[test]
fn parser_refusals() {
    for (bad, reason) in [
        (json!([[0, 0], [100, 50]]), "vertices"),
        (json!(vec![[0, 0]; 2049]), "vertices"),
        (json!([[0, 0], [50, 25], [100, 50]]), "area"),
        (json!([[0, 0], [100, 50], [0, 50], [60, 0]]), "intersect"),
        (
            json!([[0, 0], [100, 0], [100, 50], [50, 0], [0, 50]]),
            "intersect",
        ),
    ] {
        for sheet in [json!({"outline":bad}), json!({"holes":[{"vertices":bad}]})] {
            let err = parse_instance(&job(sheet, square())).unwrap_err();
            assert!(err.contains(reason), "{err}");
        }
    }
    for (bad, reason) in [
        (json!(null), "sheet"),
        (json!([]), "sheet"),
        (json!({"holes":null}), "sheet"),
        (json!({"outline":null}), "sheet"),
        (json!({"extra":1}), "unknown field"),
        (
            json!({"holes":[{"center":[1,1],"radius":1,"extra":1}]}),
            "unknown field",
        ),
        (json!({"holes":[{}]}), "hole"),
        (json!({"holes":[{"center":[1,1]}]}), "hole"),
        (json!({"holes":[{"radius":3}]}), "hole"),
        (
            json!({"holes":[{"vertices":rect(0.,0.,1.,1.),"center":[1,1],"radius":2}]}),
            "hole",
        ),
        (
            json!({"holes":[{"vertices":null,"center":[1,1],"radius":2}]}),
            "hole",
        ),
        (json!({"holes":[{"center":[1,1],"radius":0}]}), "radius"),
        (json!({"holes":[{"center":[1,1],"radius":-1}]}), "radius"),
        (json!({"outline":rect(-2e-9,0.,100.,50.)}), "outside"),
        (json!({"outline":rect(0.,0.,100.,50.01)}), "outside"),
        (json!({"outline":rect(0.,0.,99.,50.)}), "right"),
        (json!({"outline":rect(1.,0.,99.,50.)}), "left"),
        (json!({"outline":rect(0.,1.,100.,49.)}), "bottom"),
        (json!({"outline":rect(0.,0.,100.,49.)}), "top"),
        (
            json!({"outline":[[0,0],[100,0],[100,50],[50,1e-10],[0,50]]}),
            "intersect",
        ),
    ] {
        let err = parse_instance(&job(bad.clone(), square())).unwrap_err();
        assert!(err.contains(reason), "{bad}: {err}");
    }
    for bad in [
        json!({"outline":[[0,0],[12345,0],[100,50]]}),
        json!({"holes":[{"vertices":[[0,0],[12345,0],[100,50]]}]}),
        json!({"holes":[{"center":[12345,0],"radius":1}]}),
        json!({"holes":[{"center":[0,0],"radius":12345}]}),
    ] {
        let err = parse_instance(&job(bad, square()).replace("12345", "1e999")).unwrap_err();
        assert!(err.contains("range") || err.contains("finite"), "{err}");
    }
}

#[test]
fn pockets_in_either_winding() {
    for (outline, n, missing) in [
        (json!(rect(0., 0., 100., 50.)), 0, 0.),
        (l_shape(), 1, 800.),
        (json!([[0, 0], [100, 0], [100, 30], [0, 50]]), 1, 1000.),
        (
            json!([
                [10, 0],
                [90, 0],
                [100, 10],
                [100, 40],
                [90, 50],
                [10, 50],
                [0, 40],
                [0, 10]
            ]),
            4,
            200.,
        ),
        (
            json!([
                [0, 0],
                [100, 0],
                [100, 50],
                [60, 50],
                [60, 30],
                [40, 30],
                [40, 50],
                [0, 50]
            ]),
            1,
            400.,
        ),
        (json!([[0, 0], [70, 10], [100, 50], [30, 40]]), 2, 2500.),
    ] {
        let mut v: Vec<Point> = serde_json::from_value(outline).unwrap();
        for _ in 0..2 {
            let inst = parse(json!({"outline":v}));
            let pockets = inst.sheet().unwrap().forbidden();
            assert_eq!(pockets.len(), n, "{v:?}");
            let total: f64 = pockets
                .iter()
                .map(|p| match p {
                    Shape::Polygon(v) => area(v),
                    _ => panic!(),
                })
                .sum();
            assert_eq!(total, missing);
            assert_eq!(total + area(&v), 5000.);
            assert_eq!(inst.usable_area(), area(&v));
            v.reverse();
        }
    }
}

#[test]
fn clipped_union_and_bound() {
    let hole = |x| json!({"vertices":rect(x,0.,10.,10.)});
    for (sheet, expected) in [
        (json!({"holes":[hole(0.),hole(5.)]}), 4850.),
        (json!({"holes":[hole(-5.)]}), 4950.),
        (json!({"holes":[hole(105.)]}), 5000.),
        (
            json!({"outline":l_shape(),"holes":[{"vertices":rect(50.,20.,20.,20.)}]}),
            3900.,
        ),
        (
            json!({"holes":[{"vertices":[[0,0],[100,0],[100,50]]},{"vertices":[[0,50],[100,0],[100,50]]}]}),
            1250.,
        ),
        (json!({"holes":[{"vertices":rect(-1.,-1.,102.,52.)}]}), 0.),
    ] {
        let i = parse(sheet);
        assert_eq!(i.usable_area(), expected);
        assert_eq!(i.n_max(), (expected / 100.).floor() as usize);
        assert_eq!(
            validate(&i, r#"{"placements":[]}"#, Mode::Strict)
                .unwrap()
                .wa,
            expected
        );
    }
    let covered = parse(json!({"holes":[{"center":[50,25],"radius":50_f64.hypot(25.)}]}));
    assert_eq!(covered.usable_area(), 0.);
    let disk = json!({"center":[25,25],"radius":10});
    let exact = 5000. - 100. * std::f64::consts::PI;
    let i = parse_instance(&job(
        json!({"holes":[disk,disk]}),
        json!({"vertices":rect(0.,0.,exact/50.,50.)}),
    ))
    .unwrap();
    assert!((exact..=exact + 1e-5 * 5000.).contains(&i.usable_area()));
    assert_eq!(i.n_max(), 1);
}

fn check(i: &Instance, p: Placement, mode: Mode, out: bool) {
    let bytes = emit(i, &layout(p));
    let r = validate(i, &bytes, mode).unwrap();
    assert_eq!(
        r.violations
            .get(&1)
            .is_some_and(|v| v.contains(&Violation::OutOfSheet)),
        out,
        "{mode:?} {bytes} {r:?}"
    );
    assert_eq!(r.n_valid, usize::from(!out), "{r:?}");
}

#[test]
fn boundaries_containment_and_crossings() {
    let disk = json!({"radius":5});
    let poly = json!({"vertices":rect(10.,10.,10.,10.)});
    let round = json!({"center":[15,15],"radius":5});
    for mode in MODES {
        let b = match mode {
            Mode::Checker => 1e-6,
            Mode::Strict => 1e-9,
        };
        let i = parse(json!({"holes":[poly]}));
        for (k, out) in [(0., false), (0.5, false), (6., true)] {
            check(&i, pose(k * b, k * b), mode, out);
        }
        check(&i, pose(10., 10.), mode, true);
        let mut rotated = pose(10., 10.);
        rotated.theta = std::f64::consts::FRAC_PI_4;
        check(&i, rotated, mode, true);
        for (hole, piece, x, y) in [
            (poly.clone(), square(), 0., 10.),
            (poly.clone(), disk.clone(), 5., 15.),
            (round.clone(), square(), 0., 10.),
            (round.clone(), disk.clone(), 5., 15.),
        ] {
            let i = parse_instance(&job(json!({"holes":[hole]}), piece)).unwrap();
            check(&i, pose(x, y), mode, false);
            check(&i, pose(x + 0.01, y), mode, true);
        }
        for (x, y, w, h, out) in [
            (5., 0., 10., 10., true),
            (2., 2., 1., 1., true),
            (2., 2., 1., b * 0.8, false),
        ] {
            check(
                &parse(json!({"holes":[{"vertices":rect(x,y,w,h)}]})),
                pose(0., 0.),
                mode,
                out,
            );
        }
        let thin = parse_instance(&job(
            json!({"holes":[poly]}),
            json!({"vertices":rect(0.,0.,30.,0.01)}),
        ))
        .unwrap();
        check(&thin, pose(0., 14.), mode, true);
        let l = parse(json!({"outline":l_shape()}));
        check(&l, pose(65., 20.), mode, false);
        check(&l, pose(65., 20.01), mode, true);
        check(&l, pose(65., 35.), mode, true);
    }
}

#[test]
fn repair_preserves_only_fabric_sets() {
    let i = parse(json!({"outline":l_shape(),"holes":[square()]}));
    let mut s = Solution {
        placements: vec![pose(0., 0.), pose(20., 0.), pose(70., 32.), pose(40., 30.)],
    };
    for (j, p) in s.placements.iter_mut().enumerate() {
        p.set_id = 10 + j as u32;
    }
    for m in MODES {
        let fixed = repair(&i, &s, m).unwrap();
        assert_eq!(
            fixed
                .placements
                .iter()
                .map(|p| (p.set_id, p.tx))
                .collect::<Vec<_>>(),
            [(1, 20.), (2, 40.)]
        );
        assert_eq!(validate(&i, &emit(&i, &fixed), m).unwrap().wa, 3900.);
    }
}

#[test]
fn seeded_grid_witnesses_and_separating_lines() {
    use rand::{RngExt, SeedableRng, rngs::Xoshiro256PlusPlus};
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(197);
    let mut witnesses = 0;
    for j in 0..300 {
        // The outline removes a triangle in the upper right corner.
        // Both forbidden shapes are strictly right of x=30.
        let a = rng.random_range(40.0..80.);
        let b = rng.random_range(10.0..40.);
        let hx = rng.random_range(45.0..85.);
        let hy = rng.random_range(12.0..38.);
        let r = rng.random_range(4.0..11.);
        let circle = j % 2 == 0;
        let hole = if circle {
            json!({"center":[hx,hy],"radius":r})
        } else {
            json!({"vertices":rect(hx-r,hy-r,2.*r,2.*r)})
        };
        let sheet = json!({"outline":[[0,0],[100,0],[100,b],[a,50],[0,50]],"holes":[hole]});
        let disk = j % 4 < 2;
        let piece = if disk {
            json!({"radius":5})
        } else {
            json!({"vertices":rect(-4.,-3.,8.,6.)})
        };
        let inst = parse_instance(&job(sheet, piece)).unwrap();
        let separated = j % 3 == 0;
        let mut p = pose(
            if separated {
                rng.random_range(6.0..24.)
            } else {
                rng.random_range(35.0..94.)
            },
            rng.random_range(6.0..44.),
        );
        p.theta = rng.random_range(0.0..std::f64::consts::TAU);
        let (s, c) = p.theta.sin_cos();
        let witness = (-19..=19).any(|u| {
            (-19..=19).any(|v| {
                let (dx, dy) = (f64::from(u) / 4., f64::from(v) / 4.);
                let inside = if disk {
                    dx.hypot(dy) < 5.
                } else {
                    (dx * c + dy * s).abs() < 4. && (dy * c - dx * s).abs() < 3.
                };
                let (x, y) = (p.tx + dx, p.ty + dy);
                let distance = if circle {
                    (x - hx).hypot(y - hy)
                } else {
                    (x - hx).abs().max((y - hy).abs())
                };
                let slope = (50. - b) / (100. - a);
                let depth = (y - 50. + slope * (x - a)) / slope.hypot(1.);
                inside && (r - distance > 0.05 || depth.min(100. - x).min(50. - y) > 0.05)
            })
        });
        if witness {
            witnesses += 1;
        }
        if separated || witness {
            for mode in MODES {
                check(&inst, p.clone(), mode, witness);
            }
        }
    }
    assert!(witnesses > 20);
}

#[test]
fn library_refuses_before_search() {
    let inst = parse(json!({"holes":[square()]}));
    let s = Solution::default();
    let now = Instant::now();
    let job = hpfn::engine::StripJob::default();
    assert!(shelf::solve(&inst).placements.is_empty());
    assert!(shelf::solve_until(&inst, None).placements.is_empty());
    let weave = hpfn::weave::Options {
        period: 10.,
        sets: 1,
        target: 2,
        secs: 1.,
        threads: 1,
        start: hpfn::weave::Start::Mix,
        cuts: 0,
        seed: 1,
        end_mm: 1.,
        squeeze_max: 0.,
        squeeze_secs: 0.,
    };
    for err in [
        hpfn::lattice::build(&inst, &job, 1., now).err(),
        hpfn::lattice::build_plain(&inst, &job, 1., now).err(),
        hpfn::engine::solve_strip(&inst, &job).err(),
        hpfn::squeeze::read_layout(&inst, "{}").err(),
        hpfn::wrap::search_from(&inst, 1, 1., 1, false, None, now).err(),
        hpfn::cell::search(
            &inst,
            &s,
            &hpfn::cell::Options {
                secs: 1.,
                workers: 1,
                seed: 1,
                move_limit: None,
            },
        )
        .err(),
        hpfn::weave::search_from(&inst, &s, &weave, now).err(),
    ] {
        assert_eq!(err.as_deref(), Some(REFUSAL));
    }
}

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("hpfn-sheet-{}", rand::random::<u128>()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn cli(&self, args: &str) -> std::process::Output {
        Command::new(env!("CARGO_BIN_EXE_hpfn"))
            .current_dir(&self.0)
            .args(args.split_whitespace())
            .output()
            .unwrap()
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn rectangle_commands_refuse_before_writing() {
    let root = Temp::new();
    let dir = &root.0;
    fs::create_dir(dir.join("inputs")).unwrap();
    fs::write(dir.join("inputs/a.json"), job(json!({}), square())).unwrap();
    fs::write(
        dir.join("inputs/b.json"),
        job(json!({"holes":[square()]}), square()),
    )
    .unwrap();
    fs::create_dir(dir.join("saved")).unwrap();
    let saved = r#"{ "placements": [] }"#;
    fs::write(dir.join("saved/b.json"), saved).unwrap();
    for command in [
        "bytype inputs/b.json --secs 1 --sets 1 -o out",
        "strip inputs/b.json --secs 1 --sets 1 -o out",
        "wrap inputs/b.json --secs 1 --sets 1 -o out",
        "cell inputs/b.json missing --secs 1 --seed 1 -o out",
        "weave inputs/b.json missing --period 20 --secs 1 --sets 1 --target 1 -o out",
        "squeeze inputs/b.json missing -o out",
        "batch inputs --csv file.csv -o out",
    ] {
        let r = root.cli(command);
        assert!(
            !r.status.success() && String::from_utf8_lossy(&r.stderr).contains(REFUSAL),
            "{command}: {r:?}"
        );
        assert!(r.stdout.is_empty(), "{command}: {r:?}");
        for path in ["out", "file.csv", "saved/a.json"] {
            assert!(!dir.join(path).exists(), "{command} {path}");
        }
        assert_eq!(fs::read_to_string(dir.join("saved/b.json")).unwrap(), saved);
    }
}

#[test]
fn solve_bench_and_resume_shaped_sheet() {
    let root = Temp::new();
    let dir = &root.0;
    fs::create_dir(dir.join("inputs")).unwrap();
    let input = job(json!({"holes":[square()]}), square());
    fs::write(dir.join("inputs/b.json"), &input).unwrap();
    for command in [
        "solve inputs/b.json --deadline 0 -o out",
        "bench inputs --step 1 --csv file.csv --out-dir saved --deadline 0",
        "bench inputs --step 1 --csv file.csv --out-dir saved --resume --deadline 0",
    ] {
        let r = root.cli(command);
        assert!(r.status.success(), "{command}: {r:?}");
        if command.starts_with("bench") {
            let csv = fs::read_to_string(dir.join("file.csv")).unwrap();
            assert_eq!(csv.contains("resumed"), command.contains("--resume"));
        }
    }
    for path in ["out", "saved/b.json"] {
        let text = fs::read_to_string(dir.join(path)).unwrap();
        let r = validate(&parse_instance(&input).unwrap(), &text, Mode::Strict).unwrap();
        assert_eq!(r.ne, 0);
        assert!(r.n_valid > 0);
    }
}

#[test]
fn svg_layers_and_zero_density() {
    let root = Temp::new();
    for (sheet, density) in [
        (
            json!({"outline":l_shape(),"holes":[{"center":[30,30],"radius":5}]}),
            "2.43%",
        ),
        (
            json!({"holes":[{"vertices":rect(0.,0.,100.,50.)}]}),
            "0.00%",
        ),
        (
            json!({"holes":[{"center":[20,40],"radius":50}, {"center":[80,40],"radius":50}]}),
            "0.00%",
        ),
    ] {
        let input = job(sheet, square());
        fs::write(root.0.join("input"), &input).unwrap();
        fs::write(
            root.0.join("layout"),
            emit(&parse_instance(&input).unwrap(), &layout(pose(0., 0.))),
        )
        .unwrap();
        let r = root.cli("svg input layout -o image");
        assert!(r.status.success(), "{r:?}");
        let svg = fs::read_to_string(root.0.join("image")).unwrap();
        assert!(svg.contains(&format!("density {density}")), "{svg}");
        let under = svg.split_once("fill=\"hsl").unwrap().0;
        assert!(under.contains("fill=\"grey\""));
        if density != "0.00%" {
            assert!(under.contains("<polygon"));
            assert!(under.contains(r#"<circle cx="30" cy="30" r="5" fill="grey""#));
        }
    }
}

#[test]
fn server_publishes_checked_sheet_counts_and_download() {
    use std::{
        io::{BufRead, BufReader},
        process::{Child, Stdio},
        time::Duration,
    };
    struct Server(Child);
    impl Drop for Server {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    let root = Temp::new();
    let mut server = Server(
        Command::new(env!("CARGO_BIN_EXE_hpfn-server"))
            .current_dir(&root.0)
            .args(["--bind", "127.0.0.1:0"])
            .env("HPFN_KEEP", "1")
            .env("HPFN_DEADLINE_SECS", "2")
            .stdout(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let url = BufReader::new(server.0.stdout.take().unwrap())
        .lines()
        .next()
        .unwrap()
        .unwrap();
    let client = reqwest::blocking::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(5))
        .build()
        .unwrap();
    let response = client
        .post(format!("{url}/jobs"))
        .body(job(json!({"outline":l_shape()}), square()))
        .send()
        .unwrap()
        .json::<Value>()
        .unwrap();
    let status = format!("{url}/jobs/{}", response["id"].as_str().unwrap());
    let start = Instant::now();
    let mut best = 0;
    loop {
        let r = client.get(&status).send().unwrap().json::<Value>().unwrap();
        let n = r["best_n"].as_u64().unwrap();
        assert!(n >= best);
        best = n;
        if r["phase"] == "sheet_base" {
            assert_eq!(best, 0);
        }
        if r["state"] != "running" {
            assert_eq!(r["state"], "done", "{r}");
            assert!(r["error"].is_null());
            break;
        }
        assert!(start.elapsed() < Duration::from_secs(5));
        std::thread::sleep(Duration::from_millis(10));
    }
    let text = client
        .get(format!("{status}/result"))
        .send()
        .unwrap()
        .text()
        .unwrap();
    let r = validate(&parse(json!({"outline":l_shape()})), &text, Mode::Strict).unwrap();
    assert_eq!((r.ne, r.n_valid), (0, best as usize));
    assert!(best > 0);
    assert!(root.0.join("results").exists());
}

#[test]
fn sweep_rounding_stays_inside_the_slack() {
    // One hole per column, so the exact usable area is a plain sum.
    let mut state = 7u64;
    let mut draw = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut worst = 0_f64;
    for _ in 0..200 {
        let (l, w) = (100. + 9900. * draw(), 50. + 2000. * draw());
        let columns = 1 + (40. * draw()) as usize;
        let step = l / columns as f64;
        let (mut holes, mut taken) = (Vec::new(), 0.);
        for c in 0..columns {
            let (x, h) = (c as f64 * step, w * draw());
            if draw() < 0.5 {
                holes.push(json!({"vertices":rect(x, 0., step * 0.9, h)}));
                taken += step * 0.9 * h;
            } else {
                holes.push(json!({"vertices":[[x, 0.], [x + step * 0.9, 0.], [x, h]]}));
                taken += step * 0.45 * h;
            }
        }
        let mut piece = square();
        piece["id"] = json!("p");
        piece["quantity"] = json!(1);
        let text = json!({"L":l,"W":w,"pieces":[piece],"sheet":{"holes":holes}}).to_string();
        let error = parse_instance(&text).unwrap().usable_area() - (l * w - taken);
        worst = worst.max(error.abs() / (l * w));
    }
    assert!(worst < 1e-11, "relative error {worst:e}");
}

#[test]
fn an_exact_fit_is_not_rounded_away() {
    let sheet = json!({"holes":[{"vertices":rect(0., 0., 100., 49.7)}]});
    let text = job(sheet, json!({"vertices":rect(0., 0., 100., 0.3)}));
    assert_eq!(parse_instance(&text).unwrap().n_max(), 1);
}

#[test]
#[should_panic(expected = "sheet built for other dimensions")]
fn a_resized_instance_cannot_use_the_old_sheet() {
    let mut inst = parse(json!({"holes":[{"vertices":rect(0., 0., 100., 50.)}]}));
    inst.l = 200.;
    inst.usable_area();
}

#[test]
fn circles_that_cover_the_sheet_together_leave_nothing() {
    let sheet = |holes: Value| parse(json!({ "holes": holes }));
    let both = sheet(json!([{"center":[20,40],"radius":50}, {"center":[80,40],"radius":50}]));
    assert_eq!((both.usable_area(), both.n_max()), (0., 0));
    let mut dot = json!({"radius":0.001});
    dot["id"] = json!("p");
    dot["quantity"] = json!(1);
    let covered =
        json!({"L":100,"W":50,"pieces":[dot],"sheet":{"holes":[{"center":[50,25],"radius":60}]}});
    assert_eq!(parse_instance(&covered.to_string()).unwrap().n_max(), 0);
    // Tangent from outside at the left side: nothing is lost.
    let tangent = sheet(json!([{"center":[-1400,25],"radius":1400}]));
    assert!((5000. - tangent.usable_area()).abs() < 1e-9);
}

#[test]
fn circle_area_error_is_small_and_only_large() {
    // Half disks: center on the bottom side, fully inside otherwise.
    for r in [0.5_f64, 5., 20., 49.] {
        let i = parse(json!({"holes":[{"center":[50, 0],"radius":r}]}));
        let exact = 5000. - std::f64::consts::PI * r * r / 2.;
        let error = i.usable_area() - exact;
        assert!((-1e-8..=1e-5 * 5000.).contains(&error), "r {r}: {error:e}");
    }
}

#[test]
fn snapping_accepts_the_whole_tolerance_and_far_holes_are_refused() {
    let edge = 100.000000001;
    let i = parse(json!({"outline":[[0, 0], [edge, 0], [edge, 50], [0, 50]]}));
    assert!(i.sheet().unwrap().forbidden().is_empty());
    for hole in [
        json!({"center":[-1e20, 25],"radius":1e20}),
        json!({"center":[50, 25],"radius":1501}),
        json!({"center":[1501, 25],"radius":1}),
        json!({"vertices":[[0, 0], [1501, 0], [0, 10]]}),
    ] {
        let error = parse_instance(&job(json!({"holes":[hole]}), square())).unwrap_err();
        assert!(error.contains("larger or farther"), "{error}");
    }
}

#[test]
fn sheet_size_limit_keeps_border_contacts_apart() {
    let job = |l: f64, outline: Value| {
        json!({"L":l,"W":50,"pieces":[{"id":"p","quantity":1,"vertices":rect(0., 0., 0.1, 0.1)}],
            "sheet":{"outline":outline}})
        .to_string()
    };
    let error = parse_instance(&job(1.1e6, json!([[0, 0], [1.1e6, 0], [1, 50]]))).unwrap_err();
    assert!(error.contains("1e6 mm"), "{error}");
    // Contacts 2e-9 mm from a corner, at the limit: both pockets survive.
    let i = parse_instance(&job(1e6, json!([[0, 0], [1e6, 0], [2e-9, 50]]))).unwrap();
    assert_eq!(i.sheet().unwrap().forbidden().len(), 2);
    let i = parse_instance(&job(1e6, json!([[0, 0], [1e6, 0], [1, 50]]))).unwrap();
    check(&i, pose(0.2, 40.), Mode::Strict, true);
    check(&i, pose(0.5, 10.), Mode::Strict, false);
}

#[test]
fn degenerate_polygons_and_every_size_limit_are_refused() {
    let refuse = |text: String, word: &str| {
        let error = parse_instance(&text).unwrap_err();
        assert!(error.contains(word), "{error}");
    };
    let hole = |v: Value| job(json!({"holes":[{ "vertices": v }]}), square());
    refuse(hole(json!([[-4, -12], [0, 0], [0.27, 0.81]])), "area");
    refuse(
        hole(json!([
            [-4, -12],
            [4, 12],
            [0.29, 0.81],
            [0.27, 0.81],
            [0, -1]
        ])),
        "self-intersection",
    );
    for (l, w, sheet) in [
        (100., 1.1e6, json!({"outline":rect(0., 0., 100., 1.1e6)})),
        (1.1e6, 50., json!({"holes":[{"center":[5, 5],"radius":1}]})),
        (100., 1.1e6, json!({"holes":[{"center":[5, 5],"radius":1}]})),
    ] {
        let text = json!({"L":l,"W":w,"sheet":sheet,
            "pieces":[{"id":"p","quantity":1,"radius":1}]});
        refuse(text.to_string(), "1e6 mm");
    }
}
