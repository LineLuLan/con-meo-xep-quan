use crate::optimizer::worker::{SepStats, SeparatorWorker};
use crate::optimizer::Terminator;
use crate::quantify::tracker::{CTSnapshot, CollisionTracker};
use crate::sample::search::SampleConfig;
use crate::util::assertions::tracker_matches_layout;
use crate::util::listener::{ReportType, SeparationProgress, SeparationResult, SolutionListener};
use crate::FMT;
use itertools::Itertools;
use jagua_rs::entities::{PItemKey, PlacedItem};
use jagua_rs::geometry::DTransformation;
use jagua_rs::probs::spp::entities::{SPPlacement, SPProblem, SPSolution, Strip};
use slotmap::{SecondaryMap, SlotMap};
use std::f32::consts::{PI, TAU};
use jagua_rs::Instant;
use log::{debug, error, log, Level};
use ordered_float::OrderedFloat;
use rand::{Rng, RngExt, SeedableRng};
use rand::rngs::Xoshiro256PlusPlus;
use rayon::iter::IntoParallelRefMutIterator;
use rayon::iter::ParallelIterator;
use rayon::ThreadPool;

#[derive(Debug, Clone, Copy)]
pub struct SeparatorConfig {
    pub symmetric: bool,
    /// HPFN: imported item indices from here on are fixed obstacles.
    pub pinned_from: Option<usize>,
    pub iter_no_imprv_limit: usize,
    pub strike_limit: usize,
    pub n_workers: usize,
    pub log_level: Level,
    pub sample_config: SampleConfig,
}

pub struct Separator {
    pub rng: Xoshiro256PlusPlus,
    pub prob: SPProblem,
    pub ct: CollisionTracker,
    pub total_evals: usize,
    pub workers: Vec<SeparatorWorker>,
    pub config: SeparatorConfig,
    pub thread_pool: Option<ThreadPool>,
}

/// Half-turn of the entire pose, including its local origin.
pub fn image(dt: DTransformation, strip: &Strip) -> DTransformation {
    let (x, y) = dt.translation();
    let r = dt.rotation().rem_euclid(TAU);
    let rotation = if r >= PI { r - PI } else { r + PI };
    DTransformation::new(rotation, (strip.width - x, strip.fixed_height - y))
        .with_reflection(dt.reflected)
}

// Match from geometry each time. Allow two relative f32 epsilons per axis
// (at least 1e-5 strip units) and 2e-6 radians, including angle wraparound.
fn find_image(
    items: &SlotMap<PItemKey, PlacedItem>, strip: &Strip, pk: PItemKey,
    available: impl Fn(PItemKey) -> bool,
) -> (PItemKey, f32) {
    let item = &items[pk];
    let expected = image(item.d_transf(), strip);
    let (x, y) = expected.translation();
    let tolerance = |size: f32| (2.0 * f32::EPSILON * size).max(1e-5);
    items.iter().filter_map(|(key, other)| {
        if key == pk || item.item().idx() != other.item().idx() || !available(key) {
            return None;
        }
        let dt = other.d_transf();
        let (ox, oy) = dt.translation();
        let (dx, dy) = ((ox - x).abs(), (oy - y).abs());
        let dr = (dt.rotation() - expected.rotation()).rem_euclid(TAU);
        let dr = dr.min(TAU - dr);
        (dt.reflected == expected.reflected && dx <= tolerance(strip.width)
            && dy <= tolerance(strip.fixed_height) && dr <= 2e-6)
            .then_some((key, dx.max(dy).max(dr)))
    }).min_by_key(|&(_, error)| OrderedFloat(error))
        .unwrap_or_else(|| panic!("missing symmetric partner for {pk:?} at {}", item.d_transf()))
}

pub fn partner(prob: &SPProblem, pk: PItemKey) -> PItemKey {
    find_image(prob.layout().placed_items(), prob.strip(), pk, |_| true).0
}

// A transient matching for operations over a frozen layout. Discard before
// moving anything. Coincident copies must each consume a distinct partner.
// HPFN: opt-in exploration shakes; default keeps upstream behaviour.
pub(super) fn pairs(items: &SlotMap<PItemKey, PlacedItem>, strip: &Strip) -> Vec<(PItemKey, PItemKey)> {
    let mut used = SecondaryMap::new();
    let mut result = Vec::with_capacity(items.len() / 2);
    for pk in items.keys() {
        if !used.contains_key(pk) {
            let (mate, _) = find_image(items, strip, pk, |k| !used.contains_key(k));
            used.insert(pk, ());
            used.insert(mate, ());
            result.push((pk, mate));
        }
    }
    result
}

/// Maximum absolute pose residual (strip units or radians).
pub fn symmetry_error(sol: &SPSolution) -> f32 {
    let items = sol.layout_snapshot().placed_items();
    items.keys().map(|pk| find_image(items, sol.strip(), pk, |_| true).1).fold(0.0, f32::max)
}

pub(super) fn move_pair(
    prob: &mut SPProblem, ct: &mut CollisionTracker, pk: PItemKey, mate: PItemKey, dt: DTransformation,
) -> (PItemKey, PItemKey) {
    let other = image(dt, prob.strip());
    let mut place = |key, d_transf| {
        let item_idx = prob.remove_item(key).item_idx;
        let new_key = prob.place_item(SPPlacement { item_idx, d_transf });
        ct.register_item_move(prob.layout(), key, new_key);
        new_key
    };
    (place(pk, dt), place(mate, other))
}

pub(super) const SUBSTANTIAL_IMPROVEMENT: f32 = 0.98;

impl Separator {
    pub fn new(prob: SPProblem, rng: Xoshiro256PlusPlus, config: SeparatorConfig) -> Self {
        Self::try_new(prob, rng, config).expect("invalid separator configuration")
    }

    // HPFN: symmetric moves require a movable partner for every item.
    pub fn try_new(prob: SPProblem, mut rng: Xoshiro256PlusPlus, config: SeparatorConfig) -> anyhow::Result<Self> {
        anyhow::ensure!(!config.symmetric || config.pinned_from.is_none(),
            "pinned obstacles are incompatible with symmetric separation");
        if config.symmetric {
            // Fail even for a collision-free layout with no move candidates.
            pairs(prob.layout().placed_items(), prob.strip());
        }
        let ct = CollisionTracker::with_pins(prob.layout(), config.pinned_from);
        let workers = (0..config.n_workers).map(|_|
            SeparatorWorker {
                symmetric: config.symmetric,
                prob: prob.clone(),
                ct: ct.clone(),
                rng: Xoshiro256PlusPlus::seed_from_u64(rng.random()),
                sample_config: config.sample_config,
            }).collect();

        let pool = if cfg!(target_arch = "wasm32") {
            // On wasm32, only the global thread pool is available
            None
        } else {
            // Create a local thread pool to keep using the same threads for the same optimization (helps the OS scheduler)
            Some(rayon::ThreadPoolBuilder::new().num_threads(config.n_workers).build().unwrap())
        };

        Ok(Self {
            prob,
            rng,
            ct,
            total_evals: 0,
            workers,
            config,
            thread_pool: pool,
        })
    }

    /// Algorithm 9 from https://doi.org/10.48550/arXiv.2509.13329
    pub fn separate(&mut self, term: &impl Terminator, sol_listener: &mut impl SolutionListener) -> (SPSolution, CTSnapshot) {
        let mut min_loss_sol = (self.prob.save(), self.ct.save());
        let mut min_loss = self.ct.get_total_loss();
        let strip_width = self.prob.strip_width();
        let density = self.prob.density() * 100.0;
        let progress = |iteration, min_loss| SeparationProgress { strip_width, density, iteration, min_loss };
        sol_listener.report_separation_progress(progress(0, min_loss));
        log!(self.config.log_level,"[SEP] separating at width: {:.3} and loss: {} ", self.prob.strip_width(), FMT().fmt2(min_loss));

        let mut n_strikes = 0;
        let mut n_iter = 0;
        let mut sep_stats = SepStats { total_moves: 0, total_evals: 0 };
        let start = Instant::now();

        // As long as the strike limit is not reached, and the solution is not yet separated.
        'outer: while n_strikes < self.config.strike_limit && !term.kill() {
            let mut n_iter_no_improvement = 0;

            let initial_strike_loss = self.ct.get_total_loss();
            debug!("[SEP] [s:{n_strikes},i:{n_iter}]     init_l: {}",FMT().fmt2(initial_strike_loss));

            while n_iter_no_improvement < self.config.iter_no_imprv_limit {
                // HPFN: a single strike on a full sheet can exhaust the budget.
                if self.config.pinned_from.is_some() && term.kill() {
                    self.rollback(&min_loss_sol.0, Some(&min_loss_sol.1));
                    break 'outer;
                }
                let (loss_before, w_loss_before) = (self.ct.get_total_loss(), self.ct.get_total_weighted_loss(),);
                sep_stats += self.move_items_multi();
                let (loss, w_loss) = (self.ct.get_total_loss(), self.ct.get_total_weighted_loss(),);

                debug!("[SEP] [s:{n_strikes},i:{n_iter}] ( ) l: {} -> {}, wl: {} -> {}, (min l: {})", FMT().fmt2(loss_before), FMT().fmt2(loss), FMT().fmt2(w_loss_before), FMT().fmt2(w_loss), FMT().fmt2(min_loss));
                debug_assert!(w_loss <= w_loss_before * 1.001, "weighted loss should not increase: {} -> {}", FMT().fmt2(w_loss), FMT().fmt2(w_loss_before));

                if loss == 0.0 {
                    //All collisions are resolved
                    log!(self.config.log_level,"[SEP] [s:{n_strikes},i:{n_iter}] (S)  min_l: {}",FMT().fmt2(loss));
                    min_loss_sol = (self.prob.save(), self.ct.save());
                    sol_listener.report_separation_progress(progress(n_iter + 1, loss));
                    break 'outer;
                } else if loss < min_loss {
                    //Not all collisions are resolved, but we found a new 'best' solution
                    log!(self.config.log_level,"[SEP] [s:{n_strikes},i:{n_iter}] (*) min_l: {}",FMT().fmt2(loss));
                    sol_listener.report(ReportType::ExplImproving, &self.prob.save());
                    if loss < min_loss * SUBSTANTIAL_IMPROVEMENT {
                        //Reset the `iter_no_improvement` counter if the best solution is a substantial improvement
                        n_iter_no_improvement = 0;
                    }
                    min_loss_sol = (self.prob.save(), self.ct.save());
                    min_loss = loss;
                } else {
                    // No improvement this iteration
                    n_iter_no_improvement += 1;
                }

                sol_listener.report_separation_progress(progress(n_iter + 1, min_loss));
                // Update the GLS weights
                self.ct.update_weights();
                if self.config.symmetric {
                    let pairs = pairs(self.prob.layout().placed_items(), self.prob.strip());
                    self.ct.tie_weights(&pairs);
                }
                n_iter += 1;
            }

            if initial_strike_loss * SUBSTANTIAL_IMPROVEMENT <= min_loss {
                // No substantial improvement during this attempt, add a strike
                n_strikes += 1;
            } else {
                // Substantial improvement, reset strike counter
                n_strikes = 0;
            }
            self.rollback(&min_loss_sol.0, Some(&min_loss_sol.1));
        }
        let secs = start.elapsed().as_secs_f32();
        self.total_evals += sep_stats.total_evals;
        log!(self.config.log_level, "[SEP] finished, evals/s: {} K, evals/move: {}, moves/s: {}, iter/s: {}, #workers: {}, total {:.3}s",
            (sep_stats.total_evals as f32/ (1000.0 * secs)) as usize,
            FMT().fmt2(sep_stats.total_evals as f32 / sep_stats.total_moves as f32),
            FMT().fmt2(sep_stats.total_moves as f32 / secs),
            FMT().fmt2(n_iter as f32 / secs),
            self.workers.len(),
            FMT().fmt2(secs),
        );
        sol_listener.report_separation_result(SeparationResult {
            success: self.ct.get_total_loss() == 0.0,
            elapsed_seconds: secs,
            total_evals: sep_stats.total_evals,
            total_moves: sep_stats.total_moves,
            iterations: n_iter,
        });

        // Return the best solution found: a feasible one if separation was successful, otherwise the 'least' infeasible one
        (min_loss_sol.0, min_loss_sol.1)
    }

    /// Algorithm 10 from https://doi.org/10.48550/arXiv.2509.13329
    fn move_items_multi(&mut self) -> SepStats {
        let master_sol = self.prob.save();

        // Define the parallel execution closure
        let mut separate_multi = || -> SepStats {
            self.workers.par_iter_mut().map(|worker| {
                // Sync the workers with the master
                worker.load(&master_sol, &self.ct);
                // Let all of them run `move_items` with unique random orderings in which the items are moved
                worker.move_items()
            }).sum()
        };

        // Execute the parallel separation either using the local thread pool or the global one
        let sep_report = match self.thread_pool.as_mut() {
            Some(pool) => pool.install(&mut separate_multi),
            None => separate_multi(),
        };

        debug!("[MOD] optimizers w_o's: {:?}",self.workers.iter().map(|opt| opt.ct.get_total_weighted_loss()).collect_vec());

        // Check what run yielded the best solution (lowest collision quantification)
        let (best_sol, best_ct) = self.workers.iter_mut()
            .min_by_key(|opt| OrderedFloat(opt.ct.get_total_weighted_loss()))
            .map(|opt| (opt.prob.save(), &opt.ct))
            .unwrap();

        // Load this 'best' solution into the master, effectively throwing away all other work.
        self.prob.restore(&best_sol);
        self.ct = best_ct.clone();

        sep_report
    }

    pub fn rollback(&mut self, sol: &SPSolution, ots: Option<&CTSnapshot>) {
        debug_assert!(sol.strip_width() == self.prob.strip_width());
        self.prob.restore(sol);

        match ots {
            Some(ots) => {
                //if a snapshot of the tracker was provided, restore it
                self.ct.restore_but_keep_weights(ots, self.prob.layout());
            }
            None => {
                //otherwise, rebuild it
                self.ct = CollisionTracker::with_pins(self.prob.layout(), self.config.pinned_from);
            }
        }
    }

    pub fn move_item(&mut self, pk: PItemKey, d_transf: DTransformation) -> PItemKey {
        if self.ct.pinned(&self.prob.layout().placed_items()[pk]) { return pk; }
        if self.config.symmetric {
            let mate = partner(&self.prob, pk);
            return move_pair(&mut self.prob, &mut self.ct, pk, mate, d_transf).0;
        }
        debug_assert!(tracker_matches_layout(&self.ct, self.prob.layout()));

        let item_idx = self.prob.layout().placed_items()[pk].item().idx();

        let old_loss = self.ct.get_loss(pk);
        let old_weighted_loss = self.ct.get_weighted_loss(pk);

        //Remove the item from the problem
        self.prob.remove_item(pk);

        //Place the item again but with a new transformation
        let new_pk = self.prob.place_item(SPPlacement{d_transf,item_idx});

        self.ct.register_item_move(self.prob.layout(), pk, new_pk);

        let new_loss = self.ct.get_loss(new_pk);
        let new_weighted_loss = self.ct.get_weighted_loss(new_pk);

        debug!("[MV] moved item {} from from l: {}, wl: {} to l+1: {}, wl+1: {}"
            ,item_idx,FMT().fmt2(old_loss),FMT().fmt2(old_weighted_loss),FMT().fmt2(new_loss),FMT().fmt2(new_weighted_loss));

        debug_assert!(tracker_matches_layout(&self.ct, self.prob.layout()));

        new_pk
    }

    pub fn change_strip_width(&mut self, new_width: f32, split_position: Option<f32>) -> anyhow::Result<()> {
        //if no split position is provided, use the center of the strip
        let split_position = split_position.unwrap_or(self.prob.strip_width() / 2.0);
        let delta = new_width - self.prob.strip_width();

        let items = self.prob.layout().placed_items();
        let mut paired_shifts = Vec::new();
        if self.config.symmetric {
            let width = self.prob.strip_width();
            let s = split_position.min(width - split_position);
            for (a, b) in pairs(items, self.prob.strip()) {
                // Decide once for both, even at a split or an exact centre tie.
                let (left, right) = if items[a].shape().centroid().0 <= items[b].shape().centroid().0 {
                    (a, b)
                } else {
                    (b, a)
                };
                let mut dt = items[left].d_transf();
                if items[left].shape().centroid().0 > s {
                    let (x, y) = dt.translation();
                    dt = DTransformation::new(dt.rotation(), (x + delta * 0.5, y))
                        .with_reflection(dt.reflected);
                }
                paired_shifts.push((left, right, dt));
            }
        }
        let items_to_shift = items.iter()
            .filter(|(_, pi)| !self.config.symmetric && !self.ct.pinned(pi))
            .filter(|(_, pi)| pi.shape().centroid().0 > split_position)
            .map(|(k, pi)| (k, pi.d_transf()))
            .collect_vec();

        self.prob.change_strip_width(new_width)
            .inspect_err(|error| error!("[SEP] unexpected resize failure at width {new_width:.3}: {error:#}"))?;

        // The tracker still describes the old container; rebuild it after all shifts.
        for (left, right, dt) in paired_shifts {
            for (key, d_transf) in [(left, dt), (right, image(dt, self.prob.strip()))] {
                let item_idx = self.prob.remove_item(key).item_idx;
                self.prob.place_item(SPPlacement { item_idx, d_transf });
            }
        }
        for (pik, dtransf) in items_to_shift {
            let existing_transf = dtransf.compose();
            let new_transf = existing_transf.translate((delta, 0.0));
            let placement = self.prob.remove_item(pik);
            self.prob.place_item(SPPlacement {
                item_idx: placement.item_idx,
                d_transf: new_transf.decompose(),
            });
        }

        //rebuild the collision tracker
        self.ct = CollisionTracker::with_pins(self.prob.layout(), self.config.pinned_from);

        //rebuild the workers
        self.workers.iter_mut().for_each(|opt| {
            *opt = SeparatorWorker {
                symmetric: self.config.symmetric,
                prob: self.prob.clone(),
                ct: self.ct.clone(),
                rng: Xoshiro256PlusPlus::seed_from_u64(self.rng.random()),
                sample_config: self.config.sample_config,
            };
        });
        debug!("[SEP] changed strip width to {:.3}", new_width);
        Ok(())
    }
}

#[cfg(test)]
mod pinned {
    use super::*;
    use crate::{config::DEFAULT_SPARROW_CONFIG, util::{listener::DummySolListener, terminator::BasicTerminator}};
    use jagua_rs::{
        io::{ext_repr::{ExtItem, ExtOrientation, ExtRotation, ExtSPolygon, ExtShape}, import::Importer},
        probs::spp::io::{ext_repr::{ExtItem as Demand, ExtSPInstance}, import_instance},
    };

    fn problem(placements: &[(usize, f32)]) -> SPProblem {
        let items = (0..3).map(|id| Demand {
            demand: if id == 0 { 2 } else { 1 },
            base: ExtItem {
                id,
                orientation: ExtOrientation {
                    rotation: ExtRotation::Discrete { angles: vec![0.] },
                    reflection_axes: vec![],
                },
                shape: ExtShape::SimplePolygon(ExtSPolygon(vec![
                    (0.,0.), (10.,0.), (10.,10.), (0.,10.),
                ])),
                min_quality: None,
            },
        }).collect();
        let inst = import_instance(
            &Importer::new(DEFAULT_SPARROW_CONFIG.cde_config, None, None),
            &ExtSPInstance { name: "pins".into(), items, strip_height: 14., min_item_separation: 0. },
        ).unwrap();
        let mut prob = SPProblem::new(inst).unwrap();
        prob.change_strip_width(70.).unwrap();
        for &(item_idx, x) in placements {
            prob.place_item(SPPlacement { item_idx, d_transf: DTransformation::new(0., (x, 7.)) });
        }
        prob
    }

    fn bits(prob: &SPProblem) -> Vec<[u32; 3]> {
        prob.layout().placed_items().values().map(|pi| {
            let dt = pi.d_transf();
            let (x,y) = dt.translation();
            [dt.rotation().to_bits(), x.to_bits(), y.to_bits()]
        }).collect()
    }

    #[test]
    fn ordinary_separation() {
        let mut cfg = DEFAULT_SPARROW_CONFIG.expl_cfg.separator_config;
        cfg.n_workers = 1;
        let prob = problem(&[(1,35.), (0,34.), (0,36.), (2,38.)]);
        let mut sep = Separator::new(prob, Xoshiro256PlusPlus::seed_from_u64(71), cfg);
        sep.separate(&BasicTerminator::new(), &mut DummySolListener);
        assert_eq!(cfg.pinned_from, None);
        assert_eq!(bits(&sep.prob), [
            [0, 1102884758, 1088235422], [0, 1115729191, 1091193393],
            [0, 1108344832, 1088421888], [0, 1094120465, 1090605470],
        ]);
    }

    fn fixed(prob: SPProblem) -> Separator {
        let mut cfg = DEFAULT_SPARROW_CONFIG.expl_cfg.separator_config;
        cfg.n_workers = 1;
        cfg.pinned_from = Some(1);
        let rng = Xoshiro256PlusPlus::seed_from_u64(71);
        cfg.symmetric = true;
        assert!(Separator::try_new(prob.clone(), rng.clone(), cfg).is_err());
        cfg.symmetric = false;
        Separator::try_new(prob, rng, cfg).unwrap()
    }

    #[test]
    fn fixed_middle() {
        let prob = problem(&[(1,35.), (0,34.), (0,36.)]);
        let obstacle = bits(&prob)[0];
        let mut sep = fixed(prob);
        assert!(sep.ct.get_total_loss() > 0.);
        sep.separate(&BasicTerminator::new(), &mut DummySolListener);
        assert_eq!(sep.ct.get_total_loss(), 0.);
        assert_eq!(bits(&sep.prob)[0], obstacle);
        assert!(sep.prob.layout().is_collision_free());
    }

    #[test]
    fn overlapping_and_exterior() {
        let mut sep = fixed(problem(&[(2,3.), (1,9.)]));
        assert!(!sep.prob.layout().is_collision_free());
        assert_eq!(sep.ct.get_total_loss(), 0.);
        sep.separate(&BasicTerminator::new(), &mut DummySolListener);
        let mut sep = fixed(problem(&[(2,3.), (0,7.), (1,9.)]));
        let k = sep.prob.layout().placed_items().keys().collect_vec();
        let (sol, ct) = (sep.prob.save(), sep.ct.save());
        sep.ct.update_weights();
        sep.rollback(&sol, Some(&ct));
        for i in [0, 2] {
            assert!(sep.ct.get_pair_loss(k[i], k[1]) > 0.);
            assert!(sep.ct.get_pair_weight(k[i], k[1]) > 1.);
            assert_eq!(sep.ct.get_container_weight(k[i]), 1.);
        }
        assert_eq!(sep.ct.get_pair_weight(k[0], k[2]), 1.);
        sep.rollback(&sol, None);
        sep.separate(&BasicTerminator::new(), &mut DummySolListener);
        assert_eq!(sep.ct.get_total_loss(), 0.);
        assert!(!sep.prob.layout().is_collision_free());
    }

    #[test]
    fn stops_inside_strike() {
        struct Stop(std::cell::Cell<usize>);
        impl Terminator for Stop {
            fn kill(&self) -> bool {
                self.0.set(self.0.get() + 1);
                self.0.get() >= 3
            }
            fn new_timeout(&mut self, _: std::time::Duration) {}
            fn timeout_at(&self) -> Option<Instant> { None }
        }
        let mut prob = problem(&[(1,7.), (0,7.)]);
        prob.change_strip_width(14.).unwrap();
        let mut sep = fixed(prob);
        let stop = Stop(std::cell::Cell::new(0));
        let start = Instant::now();
        sep.separate(&stop, &mut DummySolListener);
        assert!(start.elapsed().as_secs_f64() < 1.);
        assert_eq!(stop.0.get(), 3);
        assert!(sep.total_evals > 0);
        assert!(sep.ct.get_total_loss() > 0.);
    }
}
