use crate::eval::lbf_evaluator::LBFEvaluator;
use crate::eval::sample_eval::SampleEval;
use crate::sample::search::{search_placement, SampleConfig};
use crate::util::terminator::Terminator;
use itertools::Itertools;
use jagua_rs::probs::spp::entities::{SPInstance, SPPlacement, SPProblem};
use jagua_rs::Instant;
use log::debug;
use ordered_float::OrderedFloat;
use std::cmp::Reverse;
use std::iter;
use rand::rngs::Xoshiro256PlusPlus;
use rand::{Rng, SeedableRng};

/// The initial-placement heuristic could not construct a solution.
/// This is not a proof that the instance is infeasible.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConstructionError {
    /// The item's ID in the input instance.
    pub external_id: u64,
}

impl std::fmt::Display for ConstructionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "could not construct an initial placement for item {}", self.external_id)
    }
}

impl std::error::Error for ConstructionError {}

pub struct LBFBuilder {
    pub instance: SPInstance,
    pub prob: SPProblem,
    pub rng: Xoshiro256PlusPlus,
    pub sample_config: SampleConfig,
}

impl LBFBuilder {
    pub(super) fn half_instance(mut half: SPInstance) -> anyhow::Result<SPInstance> {
        for (_, demand) in &mut half.items {
            anyhow::ensure!(*demand % 2 == 0, "symmetric construction requires even demand");
            *demand /= 2;
        }
        let separation = 2.0 * half.base_strip.shape_modify_config.offset.unwrap_or(0.0);
        half.base_strip.width = separation + (half.base_strip.width - separation) * 0.5;
        Ok(half)
    }

    /// Construct one half at the usual initial density, then rotate copies
    /// into the empty half. Keep the original instance and demand in the result.
    pub fn construct_symmetric(
        instance: SPInstance, mut rng: Xoshiro256PlusPlus, sample_config: SampleConfig,
        terminator: &impl Terminator,
    ) -> anyhow::Result<SPProblem> {
        let half = Self::half_instance(instance.clone())?;
        // Two pieces of the half can touch within f32 rounding: clear as
        // placed, colliding once turned. Start again with other samples.
        for attempt in 0..64 {
            let rng = if attempt == 0 {
                rng.clone()
            } else {
                anyhow::ensure!(!terminator.kill(), "symmetric construction stopped");
                Xoshiro256PlusPlus::seed_from_u64(rng.next_u64())
            };
            let start = Self::new(half.clone(), rng, sample_config)?.construct()?.prob;
            let mut prob = SPProblem::new(instance.clone())?;
            prob.change_strip_width(2.0 * start.strip_width())?;
            for item in start.layout().placed_items().values() {
                let dt = item.d_transf();
                for d_transf in [dt, super::separator::image(dt, prob.strip())] {
                    prob.place_item(SPPlacement { item_idx: item.item().idx(), d_transf });
                }
            }
            if prob.layout().is_collision_free() {
                return Ok(prob);
            }
        }
        anyhow::bail!("collision in symmetric construction")
    }

    pub fn new(
        instance: SPInstance,
        rng: Xoshiro256PlusPlus,
        sample_config: SampleConfig,
    ) -> anyhow::Result<Self> {
        let prob = SPProblem::new(instance.clone())?;

        Ok(Self {
            instance,
            prob,
            rng,
            sample_config,
        })
    }

    /// Builds a complete initial placement.
    ///
    /// Returns an error if strip growth reaches the heuristic limit.
    pub fn construct(self) -> anyhow::Result<Self> {
        self.construct_until(|| false)
    }

    pub(super) fn construct_until(mut self, stop: impl Fn() -> bool) -> anyhow::Result<Self> {
        let start = Instant::now();
        let n_items = self.instance.items.len();
        let sorted_item_indices = (0..n_items)
            .sorted_by_cached_key(|id| {
                let item_shape = self.instance.item(*id).shape_cd().as_ref();
                let convex_hull_area = item_shape.surrogate().convex_hull_area;
                let diameter = item_shape.diameter();
                Reverse(OrderedFloat(convex_hull_area * diameter))
            })
            .flat_map(|id| {
                let missing_qty = self.prob.item_demand_qtys()[id];
                iter::repeat_n(id, missing_qty)
            })
            .collect_vec();

        debug!("[CONSTR] placing items in order: {:?}",sorted_item_indices);

        for item_idx in sorted_item_indices {
            self.place_item(item_idx, &stop)?;
        }

        self.prob.fit_strip()?;
        debug!("[CONSTR] placed all items in width: {:.3} (in {:?})",self.prob.strip_width(), start.elapsed());
        Ok(self)
    }

    fn place_item(&mut self, item_idx: usize, stop: &impl Fn() -> bool) -> anyhow::Result<()> {
        loop {
            anyhow::ensure!(!stop(), "deadline during construction");
            if let Some(placement) = self.find_placement(item_idx) {
                self.prob.place_item(placement);
                debug!("[CONSTR] placing item {}/{} with idx {} at [{}]", self.prob.layout().placed_items().len(), self.instance.total_item_qty(), placement.item_idx, placement.d_transf);
                return Ok(());
            }

            let next_width = self.prob.strip_width() * 1.2;
            // Retain the existing heuristic ceiling, without treating it as infeasibility.
            let width_limit = 2.0 * self.instance.items.iter()
                .map(|(item, qty)| item.shape_cd().diameter() * *qty as f32)
                .sum::<f32>();
            if next_width >= width_limit {
                let external_id = self.instance.item(item_idx).external_id();
                return Err(ConstructionError { external_id }.into());
            }
            debug!("[CONSTR] failed to place item with idx {}, expanding strip width", item_idx);
            self.prob.change_strip_width(next_width)?;
        }
    }

    fn find_placement(&mut self, item_idx: usize) -> Option<SPPlacement> {
        let layout = self.prob.layout();
        let item = self.instance.item(item_idx);
        let evaluator = LBFEvaluator::new(layout, item);

        let (best_sample, _) = search_placement(layout, item, None, evaluator, self.sample_config, &mut self.rng);

        match best_sample {
            Some((d_transf, SampleEval::Clear { .. })) => {
                Some(SPPlacement { item_idx, d_transf })
            }
            _ => None
        }
    }
}
