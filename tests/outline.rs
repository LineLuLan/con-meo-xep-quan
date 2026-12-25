use hpfn::{
    Instance,
    io::{emit, parse_instance},
    solve::{Options, solve},
    validate::{Mode, validate},
};
use serde_json::{Value, json};
use std::time::Instant;

fn squares(sheet: Value, angles: Value) -> Instance {
    parse_instance(
        &json!({"L":400,"W":300,"sheet":sheet,"pieces":[
            {"id":"p","quantity":1,"angles":angles,"vertices":[[0,0],[60,0],[60,60],[0,60]]}
        ]})
        .to_string(),
    )
    .unwrap()
}

#[test]
fn rectangle_bits() {
    let inst = squares(json!({}), json!([0]));
    let result = solve(
        &inst,
        &Options {
            threads: 1,
            lane_workers: 1,
            max_k: 1,
            deadline: 2.,
            cell_secs: 0.1,
            race_secs: Some(0.),
            ..Options::default()
        },
    )
    .unwrap();
    let hash = result
        .solution
        .placements
        .iter()
        .flat_map(|p| {
            [
                p.tx.to_bits(),
                p.ty.to_bits(),
                p.theta.to_bits(),
                p.set_id as u64,
            ]
        })
        .fold(0u64, |acc, v| acc.wrapping_mul(31).wrapping_add(v));
    assert_eq!((result.final_n, hash), (24, 14163568651460628168));
    assert!(result.trace.iter().all(|e| !e.phase.starts_with("sheet_")));
}

fn fixture(name: &str, inst: Instance, minimum: usize) {
    let start = Instant::now();
    let result = solve(
        &inst,
        &Options {
            threads: 1,
            deadline: 3.,
            ..Options::default()
        },
    )
    .unwrap();
    let elapsed = start.elapsed().as_secs_f64();
    let cut = result
        .trace
        .iter()
        .find(|t| t.phase == "sheet_cut")
        .unwrap()
        .n;
    // All fixtures have one copy per set. Repairing the unshifted shelf
    // gives a floor for the cut, independently of the view ranking.
    let rect = Instance::new(inst.l, inst.w, inst.gap, inst.types().to_vec());
    let shelf = hpfn::validate::repair(&inst, &hpfn::shelf::solve(&rect), Mode::Strict)
        .unwrap()
        .placements
        .len();
    eprintln!(
        "{name} shelf {shelf} cut {cut} final {} in {elapsed:.3}s",
        result.final_n
    );
    assert!(cut >= shelf);
    if name == "empty" || name == "collapsed" {
        assert_eq!(result.final_n, cut);
    }
    if name == "empty" {
        assert_eq!(result.final_n, 0);
    }
    if name == "collapsed" {
        assert!(result.attempts > 0);
    }
    assert!(elapsed < 4.5);
    assert_eq!(
        (result.trace[0].phase, result.trace[0].n),
        ("sheet_base", 0)
    );
    assert!(result.trace.windows(2).all(|w| w[0].n <= w[1].n));
    assert!(result.final_n >= cut.max(minimum));
    let report = validate(&inst, &emit(&inst, &result.solution), Mode::Strict).unwrap();
    assert_eq!((report.ne, report.n_valid), (0, result.final_n));
}

#[test]
fn l_shape() {
    fixture(
        "L",
        squares(
            json!({"outline":[[0,0],[400,0],[400,123],[213,123],[213,300],[0,300]]}),
            json!([0]),
        ),
        16,
    );
}
#[test]
fn disk() {
    fixture(
        "disk",
        squares(
            json!({"holes":[{"center":[200,150],"radius":40}]}),
            json!([0, 180]),
        ),
        16,
    );
}
#[test]
fn slope() {
    fixture(
        "slope",
        squares(
            json!({"outline":[[0,0],[400,0],[400,200],[0,300]]}),
            json!([0, 90, 180]),
        ),
        18,
    );
}
#[test]
fn ring() {
    fixture(
        "ring",
        squares(
            json!({"holes":[{"vertices":[[70,70],[330,70],[330,230],[70,230]]}]}),
            json!([0]),
        ),
        12,
    );
}
#[test]
fn empty() {
    fixture(
        "empty",
        squares(
            json!({"holes":[{"vertices":[[0,0],[400,0],[400,299],[0,299]]}]}),
            json!([0]),
        ),
        0,
    );
}
#[test]
fn circles() {
    let inst = parse_instance(r#"{"L":400,"W":300,"pieces":[{"id":"c","quantity":1,"radius":30}],"sheet":{"holes":[{"center":[200,150],"radius":40}]}}"#).unwrap();
    fixture("circles", inst, 16);
}
#[test]
fn collapsed_hole() {
    fixture(
        "collapsed",
        squares(
            json!({"holes":[{"vertices":[[150,0],[150.000001,0],[150.000001,300],[150,300]]}]}),
            json!([0]),
        ),
        16,
    );
}

fn pose(type_idx: usize, tx: f64) -> hpfn::Placement {
    hpfn::Placement {
        type_idx,
        set_id: 1,
        tx,
        ty: 1.,
        theta: 0.,
    }
}

#[test]
fn sparse_ids_and_invalid_geometry() {
    use hpfn::engine::{Angles, separate_on_sheet};
    use sparrow::util::terminator::BasicTerminator;
    let mut types = squares(json!({}), json!([0])).types().to_vec();
    for id in ["unused", "last"] {
        let mut p = types[0].clone();
        p.id = id.to_string();
        types.push(p);
    }
    let rect = Instance::new(400., 300., 1., types);
    let run = |inst: &Instance, poses: &[hpfn::Placement]| {
        separate_on_sheet(
            inst,
            poses,
            &Angles::Continuous,
            1.,
            71,
            1,
            &BasicTerminator::new(),
        )
    };
    use hpfn::sheet::Shape;
    let inst = rect
        .clone()
        .with_sheet(
            None,
            vec![
                Shape::Circle([200., 150.], 40.),
                Shape::Circle([6000., 100.], 5000.),
            ],
        )
        .unwrap();
    assert!(run(&inst, &[]).unwrap().unwrap().is_empty());
    let mut poses = [pose(0, 1.), pose(2, 100.)];
    let out = run(&inst, &poses).unwrap().unwrap();
    let mut ids = out.iter().map(|p| p.type_idx).collect::<Vec<_>>();
    ids.sort();
    assert_eq!(ids, [0, 2]);
    assert!((out.iter().find(|p| p.type_idx == 2).unwrap().tx - 100.).abs() < 0.001);
    for hole in [
        Shape::Circle([100., 100.], 5000.),
        Shape::Polygon(vec![
            [150., 0.],
            [150.000001, 0.],
            [150.000001, 300.],
            [150., 300.],
        ]),
    ] {
        let bad = rect.clone().with_sheet(None, vec![hole]).unwrap();
        assert!(run(&bad, &poses).is_err());
    }
    for x in [1e30, f64::MAX] {
        poses[0].tx = x;
        assert!(run(&inst, &poses).is_err());
    }
}

#[test]
fn a_cancelled_separation_returns_nothing() {
    use hpfn::engine::{Angles, separate_on_sheet};
    use sparrow::util::terminator::Terminator;
    use std::{cell::Cell, time::Duration};
    // Two copies cannot fit. Cancel on the next inner poll after one
    // pass (three shifted poses, outer strike and first iteration).
    struct Cancel(Cell<usize>);
    impl Terminator for Cancel {
        fn kill(&self) -> bool {
            self.0.set(self.0.get() + 1);
            self.0.get() >= 6
        }
        fn timeout_at(&self) -> Option<Instant> {
            None
        }
        fn new_timeout(&mut self, _: Duration) {}
    }
    let inst = parse_instance(
        r#"{
        "L":130,"W":62,"pieces":[{"id":"p","quantity":1,"angles":[0],
        "vertices":[[0,0],[60,0],[60,60],[0,60]]}],
        "sheet":{"holes":[{"vertices":[[63,0],[130,0],[130,62],[63,62]]}]}
    }"#,
    )
    .unwrap();
    let poses = [pose(0, 1.), pose(0, 64.)];
    let stop = Cancel(Cell::new(0));
    let start = Instant::now();
    let trial = separate_on_sheet(&inst, &poses, &Angles::Continuous, 1., 71, 1, &stop).unwrap();
    assert!(trial.is_none());
    assert!(stop.0.get() >= 6);
    assert!(start.elapsed() < Duration::from_secs(1));
}

#[test]
fn preflight_respects_deadline_for_large_polygons() {
    let mut types = Vec::new();
    for i in 0..30 {
        let verts = (0..2000)
            .map(|j| {
                let (s, c) = (std::f64::consts::TAU * j as f64 / 2000.).sin_cos();
                [10. * c, 10. * s]
            })
            .collect();
        types.push(hpfn::PieceType {
            id: i.to_string(),
            qty: 1,
            verts,
            radius: None,
            rot: hpfn::types::Rot::Free,
        });
    }
    let inst = Instance::new(400., 300., 1., types)
        .with_sheet(None, vec![hpfn::sheet::Shape::Circle([200., 150.], 20.)])
        .unwrap();
    assert!(inst.n_max() > 0);
    let opts = Options {
        deadline: 0.1,
        threads: 1,
        ..Options::default()
    };
    let start = Instant::now();
    let out = solve(&inst, &opts).unwrap();
    let elapsed = start.elapsed().as_secs_f64();
    eprintln!("large preflight {elapsed:.3}s");
    assert!(elapsed <= opts.deadline + 1.5);
    let report = validate(&inst, &emit(&inst, &out.solution), Mode::Strict).unwrap();
    assert_eq!((report.ne, report.n_valid), (0, out.final_n));
}

#[test]
fn unused_range_does_not_consume_samples() {
    use hpfn::engine::{Angles, separate_on_sheet};
    use sparrow::util::terminator::BasicTerminator;
    let mut types = squares(json!({}), json!([0])).types().to_vec();
    for id in ["unused", "last"] {
        let mut piece = types[0].clone();
        piece.id = id.into();
        types.push(piece);
    }
    types[1].rot = hpfn::types::Rot::Range { min: 0., max: 36. };
    let inst = Instance::new(400., 300., 1., types)
        .with_sheet(None, vec![hpfn::sheet::Shape::Circle([200., 150.], 40.)])
        .unwrap();
    let run = |poses: &[hpfn::Placement]| {
        separate_on_sheet(
            &inst,
            poses,
            &Angles::Continuous,
            0.01,
            71,
            1,
            &BasicTerminator::new(),
        )
    };
    let mut poses = vec![pose(0, 1.), pose(2, 100.)];
    let result = run(&poses).unwrap().unwrap();
    let mut ids: Vec<_> = result.iter().map(|p| p.type_idx).collect();
    ids.sort();
    assert_eq!(ids, [0, 2]);
    poses.push(pose(1, 200.));
    assert!(
        run(&poses)
            .unwrap_err()
            .contains("unused: rotation needs more")
    );
}

#[test]
fn shifted_polygons_must_remain_simple_and_have_area() {
    use hpfn::engine::{Angles, separate_on_sheet};
    use sparrow::util::terminator::BasicTerminator;
    let mut p = pose(0, 1.);
    p.ty = 900_000.;
    // No consecutive vertices coincide. Rounding flattens the triangle
    // and brings the notch of the second polygon onto the opposite edge.
    for (verts, reason) in [
        (vec![[0., 0.], [10., 0.], [20., 0.01]], "area"),
        (
            vec![[0., 0.], [20., 0.], [20., 10.], [10., 0.01], [0., 10.]],
            "self-intersection",
        ),
    ] {
        let mut types = squares(json!({}), json!([0])).types().to_vec();
        types[0].verts = verts;
        let inst = Instance::new(100., 1_000_000., 1., types)
            .with_sheet(None, vec![hpfn::sheet::Shape::Circle([50., 50.], 10.)])
            .unwrap();
        let err = separate_on_sheet(
            &inst,
            std::slice::from_ref(&p),
            &Angles::Continuous,
            1.,
            71,
            1,
            &BasicTerminator::new(),
        )
        .unwrap_err();
        assert!(err.contains("shifted") && err.contains(reason), "{err}");
    }
}
