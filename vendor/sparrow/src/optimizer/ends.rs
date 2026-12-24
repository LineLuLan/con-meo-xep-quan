//! Close a periodic edge against a straight wall. The frozen suffix has
//! independent GLS rows, but only the free prefix participates in moves.
//! Exact acceptance stays with HPFN. Check packing quality on the host corpus.
use super::{
    lbf::LBFBuilder,
    wrap::{self, Search},
};
use crate::{
    config::SparrowConfig,
    consts::LBF_SAMPLE_CONFIG,
    eval::{
        sample_eval::{SampleEval, SampleEvaluator},
        sep_evaluator::SeparationEvaluator,
    },
};
use jagua_rs::{
    geometry::{DTransformation as Dt, geo_traits::TransformableFrom},
    probs::spp::entities::SPInstance,
};
use rand::{Rng, SeedableRng, rngs::Xoshiro256PlusPlus as Generator};
use std::time::Instant;

pub(super) struct Edge {
    pub frozen: Vec<(usize, Dt)>,
    pub diameter: f32,
}

pub(super) struct Evaluator<'a> {
    inner: SeparationEvaluator<'a>,
    limit: f32,
}

impl<'a> Evaluator<'a> {
    pub fn new(s: &'a Search, i: usize) -> Self {
        let key = s.keys[i][0].0;
        Self {
            inner: SeparationEvaluator::new(
                &s.layout,
                s.layout.placed_items()[key].item(),
                key,
                &s.ct,
            ),
            limit: s.window.period + s.edge.as_ref().unwrap().diameter,
        }
    }
}

impl SampleEvaluator for Evaluator<'_> {
    fn evaluate_sample(&mut self, dt: Dt, bound: Option<SampleEval>) -> SampleEval {
        // Focused sampling and coordinate descent can leave search_in's rectangle.
        if dt.translation().0 > self.limit {
            return SampleEval::Invalid;
        }
        self.inner.evaluate_sample(dt, bound)
    }

    fn n_evals(&self) -> usize {
        self.inner.n_evals()
    }
}

pub fn diameter(inst: &SPInstance) -> f32 {
    inst.items
        .iter()
        .map(|(item, _)| item.shape_cd().diameter())
        .fold(0., f32::max)
}

/// Both lists use cut-relative x and regular strip y. None selects LBF.
pub struct Images {
    pub frozen: Vec<(usize, Dt)>,
    pub pattern: Option<Vec<(usize, Dt)>>,
}

fn shifted(dt: Dt, width: f32) -> Dt {
    let (x, y) = dt.translation();
    Dt::new(dt.rotation(), (width + x, y)).with_reflection(dt.reflected)
}

// Search the ordered bits of nonnegative f32 widths. Testing the translated
// proxy accounts for rounding both at the cut and at the wall.
fn pattern_width(inst: &SPInstance, free: &[(usize, Dt)], floor: f32) -> f32 {
    let wall = inst.base_strip.shape_modify_config.offset.unwrap_or(0.);
    let mut width = floor;
    for &(idx, dt) in free {
        let original = inst.item(idx).shape_cd().as_ref();
        let mut shape = original.clone();
        let mut clear = |x| {
            shape
                .transform_from(original, &shifted(dt, x).compose())
                .bbox()
                .x_min
                > wall
        };
        if !clear(width) {
            let mut lo = width.to_bits();
            let mut hi = (wall + original.diameter() - dt.translation().0)
                .max(width)
                .next_up()
                .to_bits();
            while hi - lo > 1 {
                let mid = lo.midpoint(hi);
                if clear(f32::from_bits(mid)) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            width = f32::from_bits(hi);
        }
    }
    width
}

/// The returned period is the cut coordinate in the strip frame of the free poses.
pub fn optimize(
    mut inst: SPInstance,
    Images { frozen, pattern }: Images,
    floor: f32,
    cfg: &SparrowConfig,
    mut rng: Generator,
    start: Instant,
    end: Instant,
) -> anyhow::Result<wrap::ResultBlock> {
    let diameter = diameter(&inst);
    // A long piece can exceed the width inferred from the free area.
    inst.base_strip.width = inst.base_strip.width.max(diameter * 2.);
    let (width, indices, poses): (_, Vec<_>, Vec<_>) = if let Some(free) = pattern {
        let width = pattern_width(&inst, &free, floor);
        let (indices, poses) = free
            .into_iter()
            .map(|(i, dt)| (i, shifted(dt, width)))
            .unzip();
        (width, indices, poses)
    } else {
        let mut left = 0_f32;
        for &(idx, dt) in &frozen {
            let original = inst.item(idx).shape_cd().as_ref();
            let mut shape = original.clone();
            left = left.min(shape.transform_from(original, &dt.compose()).bbox().x_min);
        }
        let initial = LBFBuilder::new(
            inst.clone(),
            Generator::seed_from_u64(rng.next_u64()),
            LBF_SAMPLE_CONFIG,
        )?
        .construct_until(|| Instant::now() >= end)?
        .prob;
        let items = initial.layout().placed_items();
        let indices = items.values().map(|p| p.item().idx()).collect();
        let poses = items.values().map(|p| p.d_transf()).collect();
        (initial.strip_width() - left, indices, poses)
    };
    let mut s = Search::with_edge(inst, width, indices, Edge { frozen, diameter })?;
    s.reset(width, &poses, false);
    let transition = (start + cfg.expl_cfg.time_limit).min(end);
    wrap::refine(s, cfg, rng, transition, end, floor)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::sample_eval::{SampleEval, SampleEvaluator};
    use crate::quantify::{quantify_collision_poly_container, quantify_collision_poly_poly};
    use jagua_rs::geometry::geo_traits::{CollidesWith, TransformableFrom};
    use rand::RngExt;

    fn fixture() -> Search {
        let inst = super::super::wrap::tests::fixture(false).inst;
        // A recess between staggered neighbours. The duplicated frozen
        // obstacle also proves that frozen-frozen loss is excluded.
        let mut s = Search::with_edge(
            inst,
            35.,
            vec![0, 0],
            Edge {
                frozen: vec![
                    (0, Dt::new(0., (0., 6.))),
                    (0, Dt::new(0., (15., 22.))),
                    (0, Dt::new(0., (0., 6.))),
                ],
                diameter: 27.,
            },
        )
        .unwrap();
        s.reset(
            35.,
            &[Dt::new(0., (10., 6.)), Dt::new(0., (21., 20.))],
            false,
        );
        s.ct.update_weights();
        s
    }

    #[test]
    fn wrap_pattern_width_is_first_clear_float() {
        let mut s = fixture();
        let free = [
            (0, Dt::new(0.31, (-41.3, 11.))),
            (0, Dt::new(0., (-12., 19.))),
        ];
        let width = pattern_width(&s.inst, &free, 1.);
        let wall = s.layout.container().outer_cd().bbox().x_min;
        for x in [width, width.next_down()] {
            s.reset(x, &free.map(|(_, dt)| shifted(dt, x)), false);
            let clear = s.keys[..2]
                .iter()
                .all(|keys| s.layout.placed_items()[keys[0].0].shape().bbox().x_min > wall);
            assert_eq!(clear, x == width);
        }
    }

    #[test]
    fn wrap_end_scalar_oracle_in_pocket_and_at_wall() {
        let s = fixture();
        let mut eval = Evaluator::new(&s, 0);
        let mut rng = Generator::seed_from_u64(9);
        let wall = s.layout.container().outer_cd().bbox();
        let item = s.inst.item(0).shape_cd().as_ref();
        let mut a = item.clone();
        for k in 0..150 {
            let dt = match k {
                0 => Dt::new(0., (36., 18.)),
                1 => Dt::new(0., (2., 6.)),
                _ => Dt::new(
                    rng.random_range(-3.0..3.),
                    (rng.random_range(-3.0..60.), rng.random_range(-2.0..32.)),
                ),
            };
            a.transform_from(item, &dt.compose());
            let b = a.bbox();
            let mut expected =
                if b.x_min <= wall.x_min || b.y_min <= wall.y_min || b.y_max >= wall.y_max {
                    quantify_collision_poly_container(&a, wall)
                        * s.ct.container_collisions[0].weight
                } else {
                    0.
                };
            for j in 1..s.keys.len() {
                let other = s.layout.placed_items()[s.keys[j][0].0].shape();
                if a.edge_iter()
                    .any(|e| other.edge_iter().any(|f| e.collides_with(&f)))
                    || a.collides_with(&other.vertex(0))
                    || other.collides_with(&a.vertex(0))
                {
                    expected += quantify_collision_poly_poly(other, &a)
                        * s.ct.pair_collisions[(0, j)].weight;
                }
            }
            let actual = match eval.evaluate_sample(dt, None) {
                SampleEval::Clear { loss } | SampleEval::Collision { loss } => loss,
                SampleEval::Invalid => panic!("unbounded {dt}"),
            };
            assert!(
                (expected - actual).abs() <= 0.001 * expected,
                "{dt} {expected} {actual}"
            );
        }
        assert_eq!(
            eval.evaluate_sample(Dt::new(0., (63., 15.)), None),
            SampleEval::Invalid
        );
    }

    #[test]
    fn wrap_end_moves_rollbacks_and_cut_shifts_match_rebuild() {
        let mut s = fixture();
        let mut rebuilt = fixture();
        let mut accepted = 0;
        let mut rng = Generator::seed_from_u64(13);
        for k in 0..50 {
            if k % 7 == 0 {
                s.shrink(s.window.period * 0.98, 15.);
            }
            s.ct.update_weights();
            let dt = Dt::new(0., (rng.random_range(1.0..43.), rng.random_range(2.0..27.)));
            accepted += usize::from(s.try_move(k % 2, dt));
            rebuilt.reset(s.window.period, &s.poses, false);
            assert_eq!(rebuilt.ct.get_total_loss(), s.ct.get_total_loss());
            for i in 0..s.keys.len() {
                assert_eq!(
                    rebuilt.ct.container_collisions[i].loss,
                    s.ct.container_collisions[i].loss
                );
                for j in i..s.keys.len() {
                    let loss = s.ct.pair_collisions[(i, j)].loss;
                    assert_eq!(loss, rebuilt.ct.pair_collisions[(i, j)].loss);
                    if i >= 2 {
                        assert_eq!(loss, 0.);
                    }
                }
            }
        }
        assert!(accepted > 0 && accepted < 50);
    }
}
