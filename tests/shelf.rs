use hpfn::{
    io::{emit, parse_instance},
    shelf::solve,
    validate::{Mode, validate},
};
use serde_json::json;

#[test]
fn circles_use_square_boxes_and_keep_complete_sets() {
    let i =
        parse_instance(r#"{"L":23,"W":23,"pieces":[{"id":"C","quantity":2,"radius":5}]}"#).unwrap();
    let s = solve(&i);
    let r = validate(&i, &emit(&i, &s), Mode::Strict).unwrap();
    assert_eq!((r.n_valid, r.ne), (2, 0));
    assert!((r.min_gap - 1.001).abs() < 1e-10);
    assert_eq!(s.placements[1].tx, 5.);
}

#[test]
fn staggered_rows_improve_complete_set_counts() {
    for (l, w, radius, qty, expected) in [
        (6000, 1500, 60, &[1][..], 686), // 14 rows of 49.
        (6000, 1500, 110, &[1], 188),    // Eight rows alternating 24 and 23.
        (20, 12, 2, &[1], 9),            // Three rows of three with widened spacing.
        (23, 12, 2, &[2, 1], 3),         // Eleven circles fit, nine form complete sets.
    ] {
        let pieces: Vec<_> = qty
            .iter()
            .enumerate()
            .map(|(id, q)| json!({"id":id.to_string(),"quantity":q,"radius":radius}))
            .collect();
        let i = parse_instance(&json!({"L":l,"W":w,"pieces":pieces}).to_string()).unwrap();
        let s = solve(&i);
        let r = validate(&i, &emit(&i, &s), Mode::Strict).unwrap();
        assert_eq!(
            (r.n_valid, r.ne),
            (expected, 0),
            "{l} x {w}, radius {radius}"
        );
        let ids: std::collections::BTreeSet<_> = s.placements.iter().map(|p| p.set_id).collect();
        assert!(ids.into_iter().eq(1..=expected as u32));
    }
}

#[test]
fn rounding_at_extreme_radii_keeps_the_plain_shelf() {
    // Rounding loses the 1 mm gap in 2r + gap at 2^53 and in the centers at 2^51.
    for (r, l, w) in [
        (2_f64.powi(53), 3.75 * 2_f64.powi(53), 3. * 2_f64.powi(53)),
        (2_f64.powi(51), 8444249301319680., 6755399441055754.),
    ] {
        let i = parse_instance(
            &json!({"L":l,"W":w,"pieces":[{"id":"C","quantity":1,"radius":r}]}).to_string(),
        )
        .unwrap();
        assert!(solve(&i).placements.len() <= 1);
    }
}

#[test]
fn different_radii_and_mixed_shapes_keep_the_shelf_placements() {
    let square = r#""vertices":[[0,0],[2,0],[2,2],[0,2]],"angles":[0]"#;
    let step = 5.0009999999999994;
    for (b, x, y) in [(r#""radius":1"#, 1., 1. + step), (square, 0., step)] {
        let i = parse_instance(&format!(
            r#"{{"L":14,"W":8,"pieces":[{{"id":"A","quantity":1,"radius":2}},{{"id":"B","quantity":1,{b}}}]}}"#
        ))
        .unwrap();
        let s = solve(&i);
        let r = validate(&i, &emit(&i, &s), Mode::Strict).unwrap();
        assert_eq!((r.n_valid, r.ne), (2, 0));
        let pose = |p: &hpfn::Placement| (p.set_id, p.type_idx, p.theta, p.tx, p.ty);
        let expected = [
            (1, 0, 0., 2., 2.),
            (2, 0, 0., 2. + step, 2.),
            (1, 1, 0., x, y),
            (2, 1, 0., x + step, y),
        ];
        assert_eq!(s.placements.iter().map(pose).collect::<Vec<_>>(), expected);
    }
}

#[test]
fn rotated_rectangle_with_collinear_point_and_offset_origin() {
    // Edge lengths 15 and 5. Its original 15 x 13 box cannot fit.
    let i=parse_instance(r#"{"L":17,"W":7,"pieces":[{"id":"A","quantity":1,"vertices":[[20,30],[24,33],[32,39],[29,43],[17,34]]}]}"#).unwrap();
    assert_eq!(i.set_area(), 75.);
    let s = solve(&i);
    let r = validate(&i, &emit(&i, &s), Mode::Strict).unwrap();
    assert_eq!((r.n_valid, r.ne), (1, 0));
}

#[test]
fn tall_sheet_uses_quarter_turn() {
    let i=parse_instance(r#"{"L":6,"W":20,"pieces":[{"id":"A","quantity":1,"vertices":[[0,0],[17,0],[17,3],[0,3]]}]}"#).unwrap();
    assert_eq!(solve(&i).placements.len(), 1);
}

#[test]
fn range_uses_allowed_hull_edges_across_turns() {
    for (min, max) in [(45, 135), (405, 495), (-315, -225)] {
        let inst = parse_instance(&format!(
            r#"{{"L":4,"W":12,"pieces":[{{"id":"A","quantity":1,
            "vertices":[[0,0],[10,0],[10,2],[0,2]],"rotation":{{"min":{min},"max":{max}}}}}]}}"#
        ))
        .unwrap();
        let sol = solve(&inst);
        assert_eq!(sol.placements.len(), 1, "{min}..{max}");
        assert!((sol.placements[0].theta.sin() - 1.).abs() < 1e-10);
        let report = validate(&inst, &emit(&inst, &sol), Mode::Strict).unwrap();
        assert_eq!((report.n_valid, report.ne), (1, 0));
    }
}

#[test]
fn range_prefers_smaller_box_then_earlier_angle() {
    // The long edge (8, 6) is vertical after a turn of atan2(8, 6).
    let inst = parse_instance(
        r#"{"L":12,"W":12,"pieces":[{"id":"A","quantity":1,
        "vertices":[[0,0],[8,6],[6.8,7.6],[-1.2,1.6]],"rotation":{"min":30,"max":70}}]}"#,
    )
    .unwrap();
    let theta = solve(&inst).placements[0].theta;
    assert!((theta - 8_f64.atan2(6.)).abs() < 1e-10, "{theta}");
    // Both quarter turns fit with equal area. The lower endpoint comes first.
    let inst = parse_instance(
        r#"{"L":4,"W":12,"pieces":[{"id":"A","quantity":1,
        "vertices":[[0,0],[10,0],[10,2],[0,2]],"rotation":{"min":-90,"max":90}}]}"#,
    )
    .unwrap();
    assert_eq!(
        solve(&inst).placements[0].theta,
        -std::f64::consts::FRAC_PI_2
    );
}

#[test]
fn rejects_ambiguous_piece() {
    assert!(parse_instance(r#"{"L":6,"W":20,"pieces":[{"id":"A","quantity":1,"radius":1,"vertices":[[0,0],[1,0],[0,1]]}]}"#).is_err());
}

#[test]
fn training_set_count() {
    let mut total = 0;
    for k in 0..1000 {
        let i = hpfn::io::read_instance(format!("data/train/set_{k:06}.json")).unwrap();
        let s = solve(&i);
        total += s.placements.iter().map(|p| p.set_id).max().unwrap_or(0);
    }
    println!("training sets = {total}");
    assert!(total >= 14800);
}

#[test]
fn expired_deadline_preserves_a_valid_empty_answer() {
    let i =
        parse_instance(r#"{"L":20,"W":12,"pieces":[{"id":"C","quantity":1,"radius":2}]}"#).unwrap();
    let s = hpfn::shelf::solve_until(&i, Some(std::time::Instant::now()));
    let report = validate(&i, &emit(&i, &s), Mode::Strict).unwrap();
    assert_eq!((report.n_total, report.ne), (0, 0));
}
