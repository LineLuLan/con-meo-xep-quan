// HPFN: opt-in exploration shakes; default keeps upstream behaviour.
// Plan against an unchanged layout. Each orbit yields at most one move,
// so even coincident poses cannot change a later partner lookup.
use crate::{config::Shake, sample::uniform_sampler::convert_sample_to_closest_feasible};
use jagua_rs::{
    entities::{Layout, PItemKey, PlacedItem},
    geometry::{
        DTransformation as Dt,
        geo_traits::{CollidesWith, Transformable},
        normalize_rotation,
        primitives::{Point, Rect},
    },
};
use rand::{Rng, RngExt};
use std::f32::consts::{PI, TAU};

pub(super) enum Action {
    Turn,
    Jump { rotation: f32, x: f32, y: f32 },
    Flip { radius: f32 },
}

// None goes straight to the original swap without consuming any RNG state.
pub(super) fn draw(mode: Shake, height: f32, rng: &mut impl Rng) -> Option<Action> {
    let mode = if mode == Shake::Mix {
        [Shake::Swap, Shake::Turn, Shake::Jump, Shake::Flip][rng.random_range(0..4)]
    } else {
        mode
    };
    match mode {
        Shake::Swap => None,
        Shake::Turn => Some(Action::Turn),
        Shake::Jump => Some(Action::Jump {
            rotation: rng.random_range(0.0..TAU),
            x: rng.random(),
            y: rng.random(),
        }),
        Shake::Flip => Some(Action::Flip { radius: height * rng.random_range(0.15..=0.35) }),
        Shake::Mix => unreachable!(),
    }
}

// Clamp the translation using the box at the snapped rotation. A box
// wider than the available interval has just one target, its midpoint.
fn axis(lo: f32, hi: f32, target: f32) -> f32 {
    if lo < hi { target.clamp(lo, hi) } else { lo.midpoint(hi) }
}

fn same_angle(a: f32, b: f32) -> bool {
    let delta = normalize_rotation(a - b);
    delta.min(TAU - delta) < 1e-6
}

fn pose(p: &PlacedItem, rotation: f32, region: Rect, target: Target) -> Dt {
    let sample = Dt::new(rotation, (0., 0.)).with_reflection(p.d_transf().reflected);
    let dt = convert_sample_to_closest_feasible(sample, p.item());
    let b = p.item().shape_cd().transform_clone(&dt.compose()).bbox();
    let c = b.centroid();
    let (x, y) = match target {
        Target::Turn => {
            let old = p.shape().bbox().centroid();
            let t = (old.0 - c.0, old.1 - c.1);
            // A periodic box may already straddle the seam. Only a snapped
            // angle other than a half-turn can change the box dimensions.
            if same_angle(rotation, dt.rotation()) {
                return Dt::new(dt.rotation(), t).with_reflection(dt.reflected);
            }
            t
        }
        Target::Center(Point(x, y)) => (x - c.0, y - c.1),
        Target::Translation(t) => t,
        Target::Uniform(x, y) => (
            region.x_min - b.x_min + x * (region.width() - b.width()),
            region.y_min - b.y_min + y * (region.height() - b.height()),
        ),
    };
    let x = axis(region.x_min - b.x_min, region.x_max - b.x_max, x);
    let y = axis(region.y_min - b.y_min, region.y_max - b.y_max, y);
    Dt::new(dt.rotation(), (x, y)).with_reflection(dt.reflected)
}

enum Target {
    Turn,
    Center(Point),
    Translation((f32, f32)),
    Uniform(f32, f32),
}

// K is the pre-resolved mate in a strip, or the permanent row in a window.
// An empty plan means all requested half-turns snapped back to their old angles.
pub(super) fn plan<K>(
    layout: &Layout,
    seed: PItemKey,
    action: Action,
    region: Rect,
    orbits: impl Iterator<Item = impl Iterator<Item = (PItemKey, K)>>,
) -> Vec<(PItemKey, K, Dt)> {
    let items = layout.placed_items();
    let piece = &items[seed];
    let center = piece.shape().bbox().centroid();
    let jump = if let Action::Jump { rotation, x, y } = action {
        let dt = pose(piece, rotation, region, Target::Uniform(x, y));
        let shape = piece.item().shape_cd().transform_clone(&dt.compose());
        let back = dt.compose().inverse().transform(&piece.d_transf().compose());
        Some((dt, shape, back))
    } else {
        None
    };

    let mut moves = Vec::new();
    for orbit in orbits {
        let mut selected = None;
        for (pk, key) in orbit {
            // The seed takes precedence over any of its own copies.
            if pk == seed {
                selected = Some((pk, key));
                break;
            }
            if selected.is_some() {
                continue;
            }
            let shape = items[pk].shape();
            let inside = match action {
                Action::Turn => false,
                Action::Flip { radius } => {
                    let c = shape.bbox().centroid();
                    (c.0 - center.0).hypot(c.1 - center.1) <= radius
                }
                Action::Jump { .. } => jump.as_ref().unwrap().1.collides_with(&shape.poi().center),
            };
            if inside {
                selected = Some((pk, key));
            }
        }
        let Some((pk, key)) = selected else { continue };
        let p = &items[pk];
        let old = p.d_transf();
        let dt = if let Some((dt, _, back)) = &jump {
            if pk == seed {
                *dt
            } else {
                // Swap step 4, in the jumping piece's old coordinate frame.
                let moved = old.compose().transform(back).decompose();
                pose(p, moved.rotation(), region, Target::Translation(moved.translation()))
            }
        } else if matches!(action, Action::Turn) {
            pose(p, (old.rotation() + PI).rem_euclid(TAU), region, Target::Turn)
        } else {
            let c = p.shape().bbox().centroid();
            let target = Point(2. * center.0 - c.0, 2. * center.1 - c.1);
            pose(p, (old.rotation() + PI).rem_euclid(TAU), region, Target::Center(target))
        };
        moves.push((pk, key, dt));
    }
    if jump.is_none() && moves.iter().all(|(pk, _, dt)| {
        same_angle(dt.rotation(), items[*pk].d_transf().rotation())
    }) {
        moves.clear();
    }
    moves
}

#[cfg(test)]
pub(super) mod tests {
    use crate::config::{DEFAULT_SPARROW_CONFIG, Shake};
    use jagua_rs::{
        entities::PlacedItem,
        geometry::DTransformation as Dt,
        io::{ext_repr::*, import::Importer},
        probs::spp::{
            entities::SPInstance,
            io::{ext_repr::{ExtItem as Demand, ExtSPInstance}, import_instance},
        },
    };

    pub const TYPES: [usize; 6] = [0, 1, 2, 0, 1, 2];
    pub const WIDTH: f32 = 720.;

    pub const MODES: [Shake; 5] = [Shake::Swap, Shake::Turn, Shake::Jump, Shake::Flip, Shake::Mix];

    pub fn fixture(sym: bool, angles: Option<&[f32]>) -> (SPInstance, Vec<Dt>) {
        let items = [100., 48., 76.].into_iter().enumerate().map(|(i, w)| Demand {
            demand: if sym { 4 } else { 2 },
            base: ExtItem {
                id: i as u64,
                orientation: ExtOrientation {
                    rotation: match angles {
                        Some(a) => ExtRotation::Discrete { angles: a.to_vec() },
                        None => ExtRotation::Continuous {},
                    },
                    reflection_axes: vec![],
                },
                shape: ExtShape::SimplePolygon(ExtSPolygon(vec![
                    (0., 0.), (w, 0.), (w, 20.), (0., 40.),
                ])),
                min_quality: None,
            },
        }).collect();
        let inst = import_instance(
            &Importer::new(DEFAULT_SPARROW_CONFIG.cde_config, None, None),
            &ExtSPInstance {
                name: "shake".into(), items, strip_height: 500., min_item_separation: 0.,
            },
        ).unwrap();
        let poses = TYPES.into_iter().zip([100., 160., 260., 380., 490., 590.])
            .map(|(i, x)| {
                let c = inst.item(i).shape_cd().bbox().centroid();
                Dt::new(0., (x - c.0, 100. - c.1))
            }).collect();
        (inst, poses)
    }

    pub fn check_example(seed: &PlacedItem, other: &PlacedItem, x0: f32, flip: bool) {
        // t = (50,80). Check the actual vertices, including the tall side.
        for (x, y) in [(150., 120.), (50., 120.), (50., 100.), (150., 80.)] {
            assert!(seed.shape().vertices().iter().any(|p|
                (p.0 - x0 - x).abs() < 1e-3 && (p.1 - y).abs() < 1e-3));
        }
        let c = other.shape().bbox().centroid();
        assert!((c.0 - x0 - if flip { 40. } else { 160. }).abs() < 1e-3);
        assert!((c.1 - 100.).abs() < 1e-3);
        for (p, degrees) in [(seed, 180.), (other, if flip { 180. } else { 0. })] {
            assert!((p.d_transf().rotation().to_degrees() - degrees).abs() < 1e-3);
            assert!(!p.d_transf().reflected);
        }
    }

    pub fn check_loss(actual: f32, rebuilt: f32) {
        assert!((actual - rebuilt).abs() <= 1e-3 * rebuilt, "{actual} vs {rebuilt}");
    }

    #[test]
    fn jump_moves_contained_piece_back_and_centers_oversized_axis() {
        use super::{Action, Rect, plan};
        use jagua_rs::probs::spp::entities::{SPPlacement, SPProblem};
        let (inst, poses) = fixture(false, None);
        let mut prob = SPProblem::new(inst).unwrap();
        prob.change_strip_width(WIDTH).unwrap();
        let keys = [0, 1].map(|item_idx| prob.place_item(SPPlacement {
            item_idx, d_transf: poses[item_idx],
        }));
        for (x_min, x_max, u, back) in [
            // Jump to 160 and carry the contained piece back to 100.
            (0., 320., 0.5, 100.),
            // Centre the 100-wide seed in an 80-wide box. Clamp the other to 120 + 24.
            (120., 200., 0.1, 144.),
        ] {
            let region = Rect { x_min, x_max, y_min: 0., y_max: 200. };
            let action = Action::Jump { rotation: 0., x: u, y: 0.5 };
            let orbits = keys.into_iter().map(|pk| std::iter::once((pk, ())));
            let moves = plan(prob.layout(), keys[0], action, region, orbits);
            assert_eq!(moves.len(), 2);
            for ((pk, _, dt), x) in moves.into_iter().zip([160., back]) {
                let moved = PlacedItem::new(prob.layout().placed_items()[pk].item(), dt);
                let c = moved.shape().bbox().centroid();
                assert!((c.0 - x).abs() < 1e-3 && (c.1 - 100.).abs() < 1e-3);
            }
        }
    }
}
