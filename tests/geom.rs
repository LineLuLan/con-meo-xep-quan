use hpfn::geom::{circle_distance, circle_polygon_distance, fit, polygon_distance};

#[test]
fn vertex_to_edge_distance() {
    let a = [[0., 0.], [10., 0.], [10., 10.], [0., 10.]];
    let b = [[5., 10.5], [7., 20.], [3., 20.]];
    assert_eq!(polygon_distance(&a, &b), 0.5);
}

#[test]
fn nested_piece() {
    let a = [[0., 0.], [100., 0.], [100., 100.], [0., 100.]];
    let b = [[40., 40.], [60., 40.], [60., 60.], [40., 60.]];
    assert_eq!(polygon_distance(&a, &b), 0.);
    assert_eq!(polygon_distance(&b, &a), 0.);
    assert_eq!(circle_polygon_distance([50., 50.], 1., &a), 0.);
    assert_eq!(circle_polygon_distance([35., 50.], 30., &b), 0.);
}

#[test]
fn crossing_without_contained_vertices() {
    let a = [[0., 1.], [10., 1.], [10., 2.], [0., 2.]];
    let b = [[4., 0.], [5., 0.], [5., 3.], [4., 3.]];
    assert_eq!(polygon_distance(&a, &b), 0.);
}

#[test]
fn circle_distance_clamps_overlap() {
    assert_eq!(circle_distance([0., 0.], 2., [3., 4.], 2.), 1.);
    assert_eq!(circle_distance([0., 0.], 10., [3., 4.], 2.), 0.);
}

#[test]
fn fitted_angle_uses_centered_vertices() {
    let p = [[0., 0.], [4., 0.], [4., 1.], [1., 1.], [1., 3.], [0., 3.]];
    let q = [
        [100., 200.],
        [100., 204.],
        [99., 204.],
        [99., 201.],
        [97., 201.],
        [97., 200.],
    ];
    let fitted = fit(&p, &q).unwrap();
    assert!((fitted.theta - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
    assert!(fitted.deviation < 1e-12);
}
