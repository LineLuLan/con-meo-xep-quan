use super::{
    collision_loss::CollisionLossEvaluator,
    sample_eval::{SampleEval, SampleEvaluator},
};
use crate::optimizer::wrap::{Search, overlap};
use jagua_rs::{
    collision_detection::hazards::{
        BasicHazardEntity, HazKey, collector::BasicHazardCollector, filter::NoFilter,
    },
    entities::Item,
    geometry::{DTransformation, geo_traits::TransformableFrom, primitives::SPolygon},
};

pub(crate) struct WrapEvaluator<'a> {
    search: &'a Search,
    item: &'a Item,
    ignored: Vec<(HazKey, BasicHazardEntity)>,
    collector: BasicHazardCollector,
    loss: CollisionLossEvaluator<'a>,
    weight: f32,
    shape: SPolygon,
    other: SPolygon,
    evals: usize,
}

impl<'a> WrapEvaluator<'a> {
    pub fn new(search: &'a Search, i: usize) -> Self {
        let layout = &search.layout;
        let pk = search.keys[i][0].0;
        let item = layout.placed_items()[pk].item();
        let mut ignored: Vec<_> = search.keys[i]
            .iter()
            .map(|&(key, _)| {
                let entity = BasicHazardEntity::from((key, &layout.placed_items()[key]));
                (
                    layout
                        .cde()
                        .haz_key(&entity)
                        .expect("registered wrap image"),
                    entity,
                )
            })
            .collect();
        if search.window.slack.is_some() {
            // The smaller box replaces the layout exterior on both axes.
            let exterior = BasicHazardEntity::Exterior;
            ignored.push((
                layout.cde().haz_key(&exterior).expect("strip exterior"),
                exterior,
            ));
        }
        Self {
            search,
            item,
            ignored,
            collector: BasicHazardCollector::with_capacity(layout.placed_items().len() + 1),
            loss: CollisionLossEvaluator::new(layout, &search.ct, pk),
            weight: search.ct.get_pair_weight(pk, pk),
            shape: item.shape_cd().as_ref().clone(),
            other: item.shape_cd().as_ref().clone(),
            evals: 0,
        }
    }
}

impl SampleEvaluator for WrapEvaluator<'_> {
    fn evaluate_sample(&mut self, dt: DTransformation, bound: Option<SampleEval>) -> SampleEval {
        self.evals += 1;
        let bound = match bound {
            Some(SampleEval::Clear { .. }) => 0.,
            Some(SampleEval::Collision { loss }) => loss,
            _ => f32::INFINITY,
        };
        let window = self.search.window;
        let dt = window.wrap(dt);
        let original = self.item.shape_cd().as_ref();
        let shape = self.shape.transform_from(original, &dt.compose());
        self.loss.reload(bound, shape);
        if window.slack.is_some()
            && (!window.covers(shape.bbox())
                || self.loss.add_container(self.search.wall_loss(shape)))
        {
            return SampleEval::Invalid;
        }
        self.collector.clear();
        // Suppress every stored copy. The diagonal depends on the proposed
        // pose on both sides, including when it crosses several periods.
        for &(key, entity) in &self.ignored {
            self.collector.insert(key, entity);
        }
        let cde = self.search.layout.cde();
        let mut stop = |h| self.loss.add(h, shape);
        if cde.collect_surrogate_collisions_until(shape, &NoFilter, &mut self.collector, &mut stop)
            || cde.collect_poly_collisions_until(shape, &NoFilter, &mut self.collector, &mut stop)
            || window.images(dt, shape.bbox(), Some(shape.bbox()), |copy, factor| {
                let other = self.other.transform_from(original, &copy.compose());
                overlap(shape, other) && self.loss.add_image(other, shape, self.weight * factor)
            })
        {
            return SampleEval::Invalid;
        }
        let loss = self.loss.loss();
        if loss == 0. {
            SampleEval::Clear { loss }
        } else {
            SampleEval::Collision { loss }
        }
    }
    fn n_evals(&self) -> usize {
        self.evals
    }
}
