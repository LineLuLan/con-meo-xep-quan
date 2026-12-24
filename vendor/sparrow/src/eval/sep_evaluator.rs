use crate::eval::collision_loss::CollisionLossEvaluator;
use crate::eval::sample_eval::{SampleEval, SampleEvaluator};
use crate::quantify::tracker::CollisionTracker;
use jagua_rs::collision_detection::hazards::collector::BasicHazardCollector;
use jagua_rs::collision_detection::hazards::filter::NoFilter;
use jagua_rs::collision_detection::hazards::{BasicHazardEntity, HazKey};
use jagua_rs::entities::{Item, Layout, PItemKey};
use jagua_rs::geometry::geo_traits::{CollidesWith, TransformableFrom};
use jagua_rs::probs::spp::entities::{SPProblem, Strip};
use crate::optimizer::separator::image;
use crate::quantify::quantify_collision_poly_poly;
use jagua_rs::geometry::primitives::SPolygon;
use jagua_rs::geometry::DTransformation;

pub struct SeparationEvaluator<'a> {
    layout: &'a Layout,
    item: &'a Item,
    collector: BasicHazardCollector,
    current_hazard: (HazKey, BasicHazardEntity),
    loss_evaluator: CollisionLossEvaluator<'a>,
    shape_buff: SPolygon,
    n_evals: usize,
    pair: Option<Box<PairSample>>,
}

struct PairSample {
    hazard: (HazKey, BasicHazardEntity),
    weight: f32,
    strip: Strip,
    buffer: SPolygon,
}

impl PairSample {
    fn self_loss(&mut self, item: &Item, shape: &SPolygon, dt: DTransformation) -> f32 {
        // Reject distant images before transforming a second polygon. Near
        // the centre use both actual boxes to account for f32 rotation error.
        let b = shape.bbox();
        let pad = 8.0 * f32::EPSILON * (shape.diameter() + self.strip.width.max(self.strip.fixed_height));
        if b.x_min > self.strip.width * 0.5 + pad || b.x_max < self.strip.width * 0.5 - pad
            || b.y_min > self.strip.fixed_height * 0.5 + pad || b.y_max < self.strip.fixed_height * 0.5 - pad {
            return 0.0;
        }
        let other = self.buffer.transform_from(item.shape_cd().as_ref(), &image(dt, &self.strip).compose());
        if !b.collides_with(&other.bbox()) {
            return 0.0;
        }
        if shape.collides_with(&other.poi().center) || other.collides_with(&shape.poi().center)
            || shape.edge_iter().any(|a| other.edge_iter().any(|b| a.collides_with(&b))) {
            self.weight * quantify_collision_poly_poly(other, shape)
        } else {
            0.0
        }
    }
}

impl<'a> SeparationEvaluator<'a> {
    pub fn for_pair(prob: &'a SPProblem, pk: PItemKey, mate: PItemKey, ct: &'a CollisionTracker) -> Self {
        let layout = prob.layout();
        let item = layout.placed_items()[pk].item();
        let entity = BasicHazardEntity::from((mate, &layout.placed_items()[mate]));
        let mut evaluator = Self::new(layout, item, pk, ct);
        evaluator.pair = Some(Box::new(PairSample {
            hazard: (layout.cde().haz_key(&entity).expect("partner hazard"), entity),
            weight: ct.get_pair_weight(pk, mate),
            strip: *prob.strip(),
            buffer: item.shape_cd().as_ref().clone(),
        }));
        evaluator
    }

    pub fn new(
        layout: &'a Layout,
        item: &'a Item,
        current_pk: PItemKey,
        ct: &'a CollisionTracker,
    ) -> Self {
        let current_entity = BasicHazardEntity::from((current_pk, &layout.placed_items()[current_pk]));
        let current_haz_key = layout
            .cde()
            .haz_key(&current_entity)
            .expect("placed item should be registered in the CDE");
        let current_hazard = (current_haz_key, current_entity);

        Self {
            layout,
            item,
            collector: BasicHazardCollector::with_capacity(layout.placed_items().len() + 1),
            current_hazard,
            loss_evaluator: CollisionLossEvaluator::new(layout, ct, current_pk),
            shape_buff: item.shape_cd().as_ref().clone(),
            n_evals: 0,
            pair: None,
        }
    }
}

impl<'a> SampleEvaluator for SeparationEvaluator<'a> {
    /// Evaluates a transformation. An upper bound can be provided to early terminate the process.
    /// Algorithm 7 from https://doi.org/10.48550/arXiv.2509.13329
    fn evaluate_sample(&mut self, dt: DTransformation, upper_bound: Option<SampleEval>) -> SampleEval {
        self.n_evals += 1;
        let cde = self.layout.cde();

        // Calculate an upper bound of quantification, above which samples are guaranteed to be rejected (because they are dominated by previous ones).
        let loss_bound = match upper_bound {
            Some(SampleEval::Collision { loss }) => loss,
            Some(SampleEval::Clear { .. }) => 0.0,
            _ => f32::INFINITY,
        };
        let shape = self
            .shape_buff
            .transform_from(self.item.shape_cd().as_ref(), &dt.compose());
        self.collector.clear();
        // Mark the moving item's existing hazard as already collected so traversal skips it.
        self.collector.insert(self.current_hazard.0, self.current_hazard.1);
        if let Some(pair) = &self.pair {
            self.collector.insert(pair.hazard.0, pair.hazard.1);
        }
        let n_ignored_hazards = self.collector.len();
        // Self loss is non-negative. Half the original bound is safe until
        // both collision passes finish and we add the self interaction once.
        let bound = if self.pair.is_some() { loss_bound * 0.5 } else { loss_bound };
        self.loss_evaluator.reload(bound, shape);

        let mut should_stop = |hazard| self.loss_evaluator.add(hazard, shape);
        let stopped_during_surrogate_check = cde.collect_surrogate_collisions_until(
            shape,
            &NoFilter,
            &mut self.collector,
            &mut should_stop,
        );

        match stopped_during_surrogate_check {
            true => SampleEval::Invalid,
            false => {
                let stopped_during_precise_check = cde.collect_poly_collisions_until(
                    shape,
                    &NoFilter,
                    &mut self.collector,
                    &mut should_stop,
                );

                match (stopped_during_precise_check, &mut self.pair) {
                    (true, _) => SampleEval::Invalid,
                    (false, Some(pair)) => {
                        let loss = 2.0 * self.loss_evaluator.loss() + pair.self_loss(self.item, shape, dt);
                        if loss > loss_bound {
                            SampleEval::Invalid
                        } else if loss == 0.0 {
                            SampleEval::Clear { loss }
                        } else {
                            SampleEval::Collision { loss }
                        }
                    }
                    (false, None) if self.collector.len() == n_ignored_hazards => {
                        SampleEval::Clear { loss: 0.0 }
                    }
                    (false, None) => SampleEval::Collision {
                        loss: self.loss_evaluator.loss(),
                    },
                }
            }
        }
    }

    fn n_evals(&self) -> usize {
        self.n_evals
    }
}
