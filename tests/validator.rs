use Mode::{Checker, Strict};
use hpfn::{
    Instance, PieceType, Placement, Solution,
    io::emit,
    shelf,
    validate::{Mode, Report, Violation, repair, validate},
};
use serde_json::json;

fn polygon(id: &str, verts: Vec<[f64; 2]>) -> PieceType {
    PieceType {
        id: id.into(),
        qty: 1,
        verts,
        radius: None,
        rot: Default::default(),
    }
}
fn square() -> PieceType {
    polygon("A", vec![[0., 0.], [10., 0.], [10., 10.], [0., 10.]])
}
fn circle(r: f64) -> PieceType {
    PieceType {
        id: "B".into(),
        qty: 1,
        verts: vec![],
        radius: Some(r),
        rot: Default::default(),
    }
}
fn sheet(types: Vec<PieceType>) -> Instance {
    Instance::new(6000., 1500., 1., types)
}
fn at(set_id: u32, type_idx: usize, tx: f64, ty: f64) -> Placement {
    Placement {
        set_id,
        type_idx,
        theta: 0.,
        tx,
        ty,
    }
}
fn solution(placements: Vec<Placement>) -> Solution {
    Solution { placements }
}

#[test]
fn grid_finds_one_conflict_among_1400_circles() {
    let i = sheet(vec![circle(1.)]);
    let mut s = solution(
        (1..=1400)
            .map(|id| at(id, 0, 4. * f64::from(id), 2.))
            .collect(),
    );
    s.placements[1399].tx -= 1.5;
    let r = both(&i, &emit(&i, &s), [false, false]);
    assert_eq!((r.n_valid, r.ne, r.min_gap), (1398, 2, 0.5));
    assert_eq!(
        r.violations.keys().copied().collect::<Vec<_>>(),
        [1399, 1400]
    );
}

#[test]
fn excess_quantity_and_unknown_type_invalidate_only_their_sets() {
    let i = sheet(vec![square()]);
    let s = solution(vec![
        at(1, 0, 0., 0.),
        at(1, 0, 20., 0.),
        at(2, 0, 40., 0.),
        at(3, 0, 60., 0.),
    ]);
    let mut output: serde_json::Value = serde_json::from_str(&emit(&i, &s)).unwrap();
    output["placements"][2]["piece_id"] = json!("unknown");
    let r = both(&i, &output.to_string(), [false, false]);
    assert_eq!((r.n_valid, r.ne), (1, 2));
    for id in [1, 2] {
        assert!(r.violations[&id].contains(&Violation::Incomplete));
    }
}

fn both(i: &Instance, text: &str, expected: [bool; 2]) -> Report {
    let a = validate(i, text, Checker).unwrap();
    let b = validate(i, text, Strict).unwrap();
    assert_eq!([a.ne == 0, b.ne == 0], expected, "{a:?} {b:?}");
    a
}

fn rigid(q: Vec<[f64; 2]>, ok: bool) {
    let i = sheet(vec![polygon(
        "L",
        vec![[0., 0.], [4., 0.], [4., 1.], [1., 1.], [1., 3.], [0., 3.]],
    )]);
    let text = json!({"placements":[{"piece_id":"L","set_id":1,"vertices":q}]}).to_string();
    for mode in [Checker, Strict] {
        let r = validate(&i, &text, mode).unwrap();
        assert_eq!(r.ne == 0, ok);
        if !ok {
            assert!(r.violations[&1].contains(&Violation::Rigid));
        }
    }
}
#[test]
fn rigid_rotation_ok() {
    rigid(
        vec![
            [100., 200.],
            [100., 204.],
            [99., 204.],
            [99., 201.],
            [97., 201.],
            [97., 200.],
        ],
        true,
    );
}
#[test]
fn rigid_mirror_rejected() {
    rigid(
        vec![
            [0., 0.],
            [-4., 0.],
            [-4., 1.],
            [-1., 1.],
            [-1., 3.],
            [0., 3.],
        ],
        false,
    );
}
#[test]
fn rigid_cyclic_shift_rejected() {
    rigid(
        vec![[4., 0.], [4., 1.], [1., 1.], [1., 3.], [0., 3.], [0., 0.]],
        false,
    );
}
#[test]
fn vertex_count_mismatch() {
    rigid(
        vec![[0., 0.], [4., 0.], [4., 1.], [1., 1.], [1., 3.]],
        false,
    );
}

fn gap(d: f64, ok: [bool; 2]) {
    let i = sheet(vec![square()]);
    let s = solution(vec![at(1, 0, 0., 0.), at(2, 0, 10. + d, 0.)]);
    let r = both(&i, &emit(&i, &s), ok);
    assert!((r.min_gap - d).abs() < 1e-10);
    if !ok[0] {
        assert_eq!(r.ne, 2);
        assert!(r.violations[&1].contains(&Violation::Gap(2)));
    }
}
#[test]
fn gap_09999_fails() {
    gap(0.9999, [false, false]);
}
#[test]
fn gap_exact_1() {
    gap(1., [true, false]);
}
#[test]
fn gap_10000005() {
    gap(1.0000005, [true, false]);
}
#[test]
fn gap_100002() {
    gap(1.00002, [true, true]);
}

fn bounds(x: f64, ok: [bool; 2]) {
    let i = sheet(vec![square()]);
    both(&i, &emit(&i, &solution(vec![at(1, 0, x, 0.)])), ok);
}
#[test]
fn bounds_touch_ok() {
    bounds(0., [true, true]);
}
#[test]
fn bounds_out_1e7() {
    bounds(-1e-7, [true, false]);
}
#[test]
fn bounds_out_1e5() {
    bounds(-1e-5, [false, false]);
}

#[test]
fn checks_fitted_bounds_instead_of_raw_vertices() {
    let i = sheet(vec![square()]);
    let text = r#"{"placements":[{"set_id":1,"piece_id":"A","vertices":[[-0.00000002,0],[10.00000002,0],[10.00000002,10],[-0.00000002,10]]}]}"#;
    both(&i, text, [true, true]);
    both(&i, &text.replace("00000002", "0000005"), [true, false]);
}

#[test]
fn circle_touch_border_ok() {
    let i = sheet(vec![circle(50.)]);
    both(
        &i,
        &emit(&i, &solution(vec![at(1, 0, 50., 50.)])),
        [true, true],
    );
    both(
        &i,
        &emit(&i, &solution(vec![at(1, 0, 49., 50.)])),
        [false, false],
    );
}
#[test]
fn circle_polygon_gap() {
    let i = sheet(vec![square(), circle(10.)]);
    for (x, d, ok) in [(25., 5., true), (20.5, 0.5, false)] {
        let s = solution(vec![at(1, 0, 0., 0.), at(1, 1, x, 10.)]);
        let r = both(&i, &emit(&i, &s), [ok, ok]);
        assert_eq!(r.min_gap, d);
    }
}
#[test]
fn intra_set_polygon_violations() {
    for (p, d) in [
        (vec![[5., 10.5], [7., 20.], [3., 20.]], 0.5),
        (vec![[2., 2.], [4., 2.], [4., 4.], [2., 4.]], 0.),
    ] {
        let i = sheet(vec![square(), polygon("B", p)]);
        let s = solution(vec![at(1, 0, 0., 0.), at(1, 1, 0., 0.)]);
        let r = both(&i, &emit(&i, &s), [false, false]);
        assert_eq!(r.min_gap, d);
        assert!(repair(&i, &s, Strict).unwrap().placements.is_empty());
    }
}
#[test]
fn incomplete_set_dropped() {
    let mut a = square();
    a.qty = 2;
    let i = sheet(vec![a, circle(2.)]);
    let s = solution(vec![
        at(1, 0, 0., 0.),
        at(1, 0, 20., 0.),
        at(1, 1, 40., 5.),
        at(2, 0, 60., 0.),
        at(2, 0, 80., 0.),
    ]);
    let r = both(&i, &emit(&i, &s), [false, false]);
    assert_eq!(
        (r.n_valid, r.ne, r.wa),
        (1, 1, 9_000_000. - 200. - 4. * std::f64::consts::PI)
    );
    assert_eq!(repair(&i, &s, Strict).unwrap().placements.len(), 3);
}
fn repaired_chain() -> Solution {
    let i = sheet(vec![square()]);
    let s = solution(vec![at(1, 0, 0., 0.), at(2, 0, 8., 0.), at(3, 0, 16., 0.)]);
    let fixed = repair(&i, &s, Strict).unwrap();
    assert_eq!(both(&i, &emit(&i, &fixed), [true, true]).n_valid, 2);
    fixed
}
#[test]
fn repair_min_drop() {
    let s = repaired_chain();
    assert_eq!(
        s.placements.iter().map(|p| p.set_id).collect::<Vec<_>>(),
        [1, 2]
    );
}
#[test]
fn repair_renumber_order() {
    let s = repaired_chain();
    assert_eq!(s.placements.iter().find(|p| p.set_id == 2).unwrap().tx, 16.);
}
#[test]
fn repair_tie_drops_higher_id_after_out_of_sheet() {
    let i = sheet(vec![square()]);
    let s = solution(vec![at(8, 0, 10., 0.), at(3, 0, 0., 0.), at(1, 0, -5., 0.)]);
    let fixed = repair(&i, &s, Strict).unwrap();
    assert_eq!(fixed.placements.len(), 1);
    assert_eq!(fixed.placements[0].tx, 0.);
}
#[test]
fn emit_ten_decimals() {
    let i = sheet(vec![polygon("a\"b", vec![[0., 0.], [1., 0.], [0., 1.]])]);
    let text = emit(&i, &solution(vec![at(1, 0, 1., 2.)]));
    assert!(text.contains("[1.0000000000,2.0000000000]"));
    both(&i, &text, [true, true]);
}
#[test]
fn shelf_infeasible_piece() {
    let i = sheet(vec![polygon(
        "A",
        vec![[0., 0.], [7000., 0.], [7000., 10.], [0., 10.]],
    )]);
    let s = shelf::solve(&i);
    assert!(s.placements.is_empty());
    assert_eq!(both(&i, &emit(&i, &s), [true, true]).n_total, 0);
}
#[test]
fn shelf_real_file() {
    let i = hpfn::io::read_instance("data/train/set_000000.json").unwrap();
    let r = both(&i, &emit(&i, &shelf::solve(&i)), [true, true]);
    assert!((1..=i.n_max()).contains(&r.n_valid));
}
