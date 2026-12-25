use crate::config::ExplorationConfig;
use crate::optimizer::separator::{Separator, SeparatorConfig, move_pair, partner};
use crate::sample::uniform_sampler::convert_sample_to_closest_feasible;
use crate::util::listener::{ReportType, SolutionListener};
use crate::util::terminator::Terminator;
use crate::FMT;
use float_cmp::approx_eq;
use itertools::Itertools;
use jagua_rs::collision_detection::hazards::collector::BasicHazardCollector;
use jagua_rs::collision_detection::hazards::BasicHazardEntity;
use jagua_rs::collision_detection::hazards::filter::NoFilter;
use jagua_rs::entities::{Layout, PItemKey};
use jagua_rs::geometry::geo_traits::CollidesWith;
use jagua_rs::probs::spp::entities::SPSolution;
use jagua_rs::Instant;
use log::{debug, info, warn};
use ordered_float::OrderedFloat;
use rand::prelude::{Distribution, IteratorRandom};
use rand_distr::Normal;
use std::cmp::Reverse;
use std::time::Duration;

/// Algorithm 12 from https://doi.org/10.48550/arXiv.2509.13329
pub fn exploration_phase(sep: &mut Separator, sol_listener: &mut impl SolutionListener, term: &impl Terminator, config: &ExplorationConfig) -> Vec<SPSolution> {
    exploration_phase_from(sep, sol_listener, term, config, Instant::now())
}

pub fn exploration_phase_from(
    sep: &mut Separator,
    sol_listener: &mut impl SolutionListener,
    term: &impl Terminator,
    config: &ExplorationConfig,
    start: Instant,
) -> Vec<SPSolution> {
    // HPFN: opt-in stall hand-off; default keeps upstream behaviour.
    let stall_limit = config.stall_handoff.map(|f| config.time_limit.mul_f32(f));
    let mut last_best = start;
    let mut have_feasible = stall_limit.is_none() || sep.prob.layout().is_collision_free();
    let initial_eval_count = sep.total_evals;
    let width_lower_bound = super::strip_width_lower_bound(&sep.prob);
    let mut current_width = sep.prob.strip_width();
    let mut best_width = current_width;

    let mut feasible_sols = vec![sep.prob.save()];

    if have_feasible {
        sol_listener.report(ReportType::ExplFeas, &feasible_sols[0]);
    }
    info!("[EXPL] starting optimization with initial width: {:.3} ({:.3}%)",current_width,sep.prob.density() * 100.0);

    let mut infeas_sol_pool: Vec<(SPSolution, f32)> = vec![];
    let mut shakes = 0;

    while !term.kill() {
        // Attempt to separate the current layout
        let local_best = sep.separate(term, sol_listener);
        let total_loss = local_best.1.get_total_loss();

        let mut repaired_seed = false;
        if let Some(limit) = stall_limit {
            if total_loss == 0.0 {
                repaired_seed = !have_feasible && current_width == best_width;
                have_feasible = true;
            }
            if total_loss == 0.0 && (current_width < best_width || repaired_seed) {
                last_best = Instant::now();
            } else if stall_should_break(have_feasible, last_best.elapsed(), limit) {
                break;
            }
        }

        if total_loss == 0.0 {
            // If successfully separated
            if current_width < best_width || repaired_seed {
                info!("[EXPL] feasible solution found! (width: {:.3}, dens: {:.3}%)",current_width,sep.prob.density() * 100.0);
                best_width = current_width;
                feasible_sols.push(local_best.0.clone());
                sol_listener.report(ReportType::ExplFeas, &local_best.0);
            }
            // Shrink the strip width and clear the infeasible solution pool
            let next_width = current_width * (1.0 - config.shrink_step);
            if next_width < width_lower_bound || next_width >= current_width {
                info!("[EXPL] stopping at strip width lower bound: {:.3}", width_lower_bound);
                break;
            }
            info!("[EXPL] shrinking strip by {}%: {:.3} -> {:.3}", config.shrink_step * 100.0, current_width, next_width);
            if sep.change_strip_width(next_width, None).is_err() {
                break;
            }
            current_width = next_width;
            infeas_sol_pool.clear();
        } else {
            info!("[EXPL] unable to reach feasibility (width: {:.3}, dens: {:.3}%, min loss: {})", current_width, sep.prob.density() * 100.0, FMT().fmt2(total_loss));
            sol_listener.report(ReportType::ExplInfeas, &local_best.0);

            // Separation was not successful add it to the pool of infeasible solutions
            match infeas_sol_pool.binary_search_by(|(_, o)| o.partial_cmp(&total_loss).unwrap()) {
                Ok(idx) | Err(idx) => infeas_sol_pool.insert(idx, (local_best.0.clone(), total_loss)),
            }

            if infeas_sol_pool.len() >= config.max_conseq_failed_attempts.unwrap_or(usize::MAX) {
                info!("[EXPL] max consecutive failed attempts ({}), terminating", infeas_sol_pool.len());
                break;
            }

            // Restore to a random solution from the pool, with better solutions having more chance to be selected
            let selected_sol = {
                // Sample a value in range [0.0, 1.0[ from a normal distribution
                let distribution = Normal::new(0.0, config.solution_pool_distribution_stddev).unwrap();
                let sample = distribution.sample(&mut sep.rng).abs().min(0.999);
                // Map it to an index in the infeasible solution pool (better solutions are at the start of the pool)
                let selected_idx = (sample * infeas_sol_pool.len() as f32) as usize;

                let (selected_sol, loss) = &infeas_sol_pool[selected_idx];
                info!("[EXPL] starting solution {}/{} selected from solution pool (l: {}) to disrupt", selected_idx, infeas_sol_pool.len(), FMT().fmt2(*loss));
                selected_sol
            };

            // Rollback to this solution and disrupt it.
            sep.rollback(selected_sol, None);
            disrupt_solution(sep, config);
            shakes += 1;
        }
    }

    let elapsed_seconds = start.elapsed().as_secs_f64();
    // HPFN: diagnostic only.
    if std::env::var_os("HPFN_DEBUG").is_some() {
        eprintln!("hpfn-debug: explore shakes={shakes} feasible={} secs={elapsed_seconds:.1}", feasible_sols.len());
    }
    let total_evals = sep.total_evals - initial_eval_count;
    info!("[EXPL] finished, best feasible solution: width: {:.3} ({:.3}%), evals/s: {}, elapsed: {:.3}s",best_width,feasible_sols.last().unwrap().density() * 100.0, FMT().fmt2(total_evals as f64 / elapsed_seconds), elapsed_seconds);

    feasible_sols
}

fn stall_should_break(have_feasible: bool, since_best: Duration, limit: Duration) -> bool {
    have_feasible && since_best >= limit
}

pub(super) fn large_cutoff(instance: &jagua_rs::probs::spp::entities::SPInstance, config: &ExplorationConfig) -> f32 {
    // The general idea is to disrupt a solution by swapping two 'large' items in the layout.
    // 'Large' items are those whose convex hull area falls within a certain top percentile
    // of the total convex hull area of all items in the layout.

    // Step 1: Define what constitutes a 'large' item.

    // Calculate the total convex hull area of all items, considering quantities.
    let total_convex_hull_area: f32 = instance
        .items
        .iter()
        .map(|(item, quantity)| item.shape_cd().surrogate().convex_hull_area * (*quantity as f32))
        .sum();

    let cutoff_threshold_area = total_convex_hull_area * config.large_item_ch_area_cutoff_percentile;

    // Sort items by convex hull area in descending order.
    let sorted_items_by_ch_area = instance
        .items
        .iter()
        .sorted_by_key(|(item, _)| Reverse(OrderedFloat(item.shape_cd().surrogate().convex_hull_area)))
        .peekable();

    let mut cumulative_ch_area = 0.0;
    let mut ch_area_cutoff = 0.0;

    // Iterate through items, accumulating their convex hull areas until the cumulative sum
    // exceeds the cutoff_threshold_area. The convex hull area of the item that causes
    // this excess becomes the ch_area_cutoff.
    for (item, quantity) in sorted_items_by_ch_area {
        let item_ch_area = item.shape_cd().surrogate().convex_hull_area;
        cumulative_ch_area += item_ch_area * (*quantity as f32);
        if cumulative_ch_area > cutoff_threshold_area {
            ch_area_cutoff = item_ch_area;
            debug!("[DSRP] cutoff ch area: {}, for item idx: {}, bbox: {:?}",ch_area_cutoff, item.idx(), item.shape_cd().bbox());
            break;
        }
    }

    ch_area_cutoff
}

fn disrupt_solution(sep: &mut Separator, config: &ExplorationConfig) {
    if sep.prob.layout().placed_items().len() < 2 {
        warn!("[DSRP] cannot disrupt solution with less than 2 items");
        return;
    }
    let ch_area_cutoff = large_cutoff(sep.prob.instance(), config);
    // Step 2: Select two 'large' items and 'swap' them.

    let large_items = sep.prob.layout().placed_items().iter()
        .filter(|(_, pi)| pi.shape().surrogate().convex_hull_area >= ch_area_cutoff);

    //Choose a first item with a large enough convex hull
    let (pk1, pi1) = large_items.clone().choose(&mut sep.rng).expect("[DSRP] failed to choose first item");

    // HPFN: opt-in exploration shakes; default keeps upstream behaviour.
    let strip = sep.prob.strip();
    if let Some(action) = super::shake::draw(config.shake, strip.fixed_height, &mut sep.rng) {
        let layout = sep.prob.layout();
        let items = layout.placed_items();
        let region = layout.container().outer_cd().bbox();
        let moves = if sep.config.symmetric {
            let orbits = super::separator::pairs(items, strip).into_iter().map(|(a, b)| {
                [(a, Some(b)), (b, Some(a))].into_iter()
            });
            super::shake::plan(layout, pk1, action, region, orbits)
        } else {
            let singles = items.keys().map(|pk| std::iter::once((pk, None)));
            super::shake::plan(layout, pk1, action, region, singles)
        };
        if !moves.is_empty() {
            for (pk, mate, dt) in moves {
                if let Some(other) = mate {
                    move_pair(&mut sep.prob, &mut sep.ct, pk, other, dt);
                } else {
                    sep.move_item(pk, dt);
                }
            }
            return;
        }
        // No allowed rotation changed. Keep the same seed for the swap.
    }

    //Choose a second item with a large enough convex hull and different enough from the first.
    //If no such item is found, choose a random one.
    let (pk2, pi2) = large_items.clone()
        .filter(|(_, pi)|
            // Ensure the second item is different from the first
            !approx_eq!(f32, pi.shape().area(),pi1.shape().area(), epsilon = pi1.shape().area() * 0.01) &&
                !approx_eq!(f32, pi.shape().diameter(), pi1.shape().diameter(), epsilon = pi1.shape().diameter() * 0.01)
        )
        .choose(&mut sep.rng)
        .or_else(|| {
            sep.prob.layout().placed_items().iter()
                .filter(|(pk, _)| *pk != pk1) // Ensure the second item is not the same as the first
                .choose(&mut sep.rng)
        }) // As a fallback, choose any item
        .expect("[EXPL] failed to choose second item for disruption");

    // Step 3: Swap the two items' positions in the layout.

    let dt1_old = pi1.d_transf();
    let dt2_old = pi2.d_transf();

    // Make sure the swaps do not violate feasibility (rotation).
    let dt1_new = convert_sample_to_closest_feasible(dt2_old, pi1.item());
    let dt2_new = convert_sample_to_closest_feasible(dt1_old, pi2.item());

    info!("[EXPL] disrupting by swapping two large items (id: {} <-> {})", pi1.item().idx(), pi2.item().idx());

    let (pk1, pk2, mates) = if sep.config.symmetric {
        // Resolve both before swapping. The first move can temporarily put
        // two copies of one type at exactly the same pose.
        let m1 = partner(&sep.prob, pk1);
        if m1 == pk2 {
            return;
        }
        let m2 = partner(&sep.prob, pk2);
        if m2 == pk1 || m1 == m2 {
            return;
        }
        let (a, ma) = move_pair(&mut sep.prob, &mut sep.ct, pk1, m1, dt1_new);
        let (b, mb) = move_pair(&mut sep.prob, &mut sep.ct, pk2, m2, dt2_new);
        (a, b, Some([ma, mb]))
    } else {
        (sep.move_item(pk1, dt1_new), sep.move_item(pk2, dt2_new), None)
    };


    // Step 4: Move all items that are practically contained by one of the swapped items to the "empty space" created by the moved item.
    //         This is particularly important when huge items are swapped with smaller items. 
    //         The huge item will create a large empty space and many of the items which previously 
    //         surrounded the smaller one will be contained by the huge one.
    {
        // transformation to convert the contained items' position (relative to the old and new positions of the swapped items)
        let converting_transformation = dt1_new.compose().inverse()
            .transform(&dt1_old.compose());

        for c1_pk in practically_contained_items(sep.prob.layout(), pk1).into_iter().filter(|c1_pk| *c1_pk != pk2) {
            if mates.is_some_and(|m| m.contains(&c1_pk) || !sep.ct.pk_idx_map.contains_key(c1_pk)) {
                continue;
            }
            let c1_pi = &sep.prob.layout().placed_items()[c1_pk];

            let new_dt = c1_pi.d_transf()
                .compose()
                .transform(&converting_transformation)
                .decompose();

            //Ensure the sure the new position is feasible
            let new_feasible_dt = convert_sample_to_closest_feasible(new_dt, c1_pi.item());
            sep.move_item(c1_pk, new_feasible_dt);
        }
    }

    // Do the same for the second item, but using the second transformation
    {
        let converting_transformation = dt2_new.compose().inverse()
            .transform(&dt2_old.compose());

        for c2_pk in practically_contained_items(sep.prob.layout(), pk2).into_iter().filter(|c2_pk| *c2_pk != pk1) {
            if mates.is_some_and(|m| m.contains(&c2_pk) || !sep.ct.pk_idx_map.contains_key(c2_pk)) {
                continue;
            }
            let c2_pi = &sep.prob.layout().placed_items()[c2_pk];
            let new_dt = c2_pi.d_transf()
                .compose()
                .transform(&converting_transformation)
                .decompose();

            //make sure the new position is feasible
            let new_feasible_dt = convert_sample_to_closest_feasible(new_dt, c2_pi.item());
            sep.move_item(c2_pk, new_feasible_dt);
        }
    }
}

/// Collects all items which point of inaccessibility (POI) is contained by pk_c's shape.
fn practically_contained_items(layout: &Layout, pk_c: PItemKey) -> Vec<PItemKey> {
    let pi_c = &layout.placed_items()[pk_c];
    // Detect all collisions with the item pk_c's shape.
    let mut collector = BasicHazardCollector::new();
    layout.cde().collect_poly_collisions(pi_c.shape(), &NoFilter, &mut collector);

    // Filter out the items that have their POI contained by pk_c's shape.
    collector.iter()
        .filter_map(|(_,he)| {
            match he {
                BasicHazardEntity::PlacedItem { pk, .. } => Some(*pk),
                _ => None
            }
        })
        .filter(|pk| *pk != pk_c) // Ensure we don't include the item itself
        .filter(|pk| {
            // Check if the POI of the item is contained by pk_c's shape
            let poi = layout.placed_items()[*pk].shape().poi();
            pi_c.shape().collides_with(&poi.center)
        })
        .collect_vec()
}

#[cfg(test)]
mod tests {
    use super::*;
    // HPFN: opt-in exploration shakes; default keeps upstream behaviour.
    use super::super::{separator::{image, symmetry_error}, shake::tests::*};
    use crate::{config::{DEFAULT_SPARROW_CONFIG, Shake}, quantify::tracker::CollisionTracker};
    use jagua_rs::probs::spp::entities::{SPPlacement, SPProblem};
    use rand::{Rng, SeedableRng, rngs::Xoshiro256PlusPlus};

    fn walled(sym: bool, angles: Option<&[f32]>, n: usize) -> Separator {
        let (inst, poses) = fixture(sym, angles);
        let mut prob = SPProblem::new(inst).unwrap();
        prob.change_strip_width(WIDTH).unwrap();
        for (item_idx, d_transf) in TYPES.into_iter().zip(poses).take(n) {
            prob.place_item(SPPlacement { item_idx, d_transf });
            if sym {
                prob.place_item(SPPlacement { item_idx, d_transf: image(d_transf, prob.strip()) });
            }
        }
        let mut cfg = DEFAULT_SPARROW_CONFIG.expl_cfg.separator_config;
        cfg.n_workers = 1;
        cfg.symmetric = sym;
        Separator::new(prob, Xoshiro256PlusPlus::seed_from_u64(71), cfg)
    }

    #[test]
    fn walled_swap_draw_sequence() {
        // Seed 71, pre-change swapped slots and next RNG word at each iteration.
        for mode in [DEFAULT_SPARROW_CONFIG.expl_cfg.shake, Shake::Swap] {
            let mut sep = walled(false, None, 6);
            let mut expected = fixture(false, None).1;
            let cfg = ExplorationConfig { shake: mode, ..DEFAULT_SPARROW_CONFIG.expl_cfg };
            for (a, b, next) in [
                (3, 5, 10806719323084909428), (2, 3, 18364570816918604190),
                (0, 2, 453278409752936176), (0, 5, 1387518030769906932),
                (3, 5, 14724117148897472422), (0, 5, 10611216019894896870),
                (3, 5, 5992624375688127516), (0, 2, 16079629467803397944),
            ] {
                disrupt_solution(&mut sep, &cfg);
                expected.swap(a, b);
                assert_eq!(sep.rng.clone().next_u64(), next);
                assert!(sep.prob.layout().placed_items().values().map(|p| p.d_transf()).eq(expected.iter().copied()));
            }
        }
    }

    #[test]
    fn walled_turn_and_flip_examples() {
        for shake in [Shake::Turn, Shake::Flip] {
            let mut sep = walled(false, Some(&[0., 180.]), 2);
            let mut cfg = DEFAULT_SPARROW_CONFIG.expl_cfg;
            cfg.shake = shake;
            cfg.large_item_ch_area_cutoff_percentile = 0.;
            disrupt_solution(&mut sep, &cfg);
            let p = sep.prob.layout().placed_items().values().collect_vec();
            check_example(p[0], p[1], 0., shake == Shake::Flip);
        }
    }

    #[test]
    fn walled_fixed_rotation_falls_back_to_swap() {
        for shake in [Shake::Turn, Shake::Flip] {
            let mut sep = walled(false, Some(&[0.]), 2);
            let before = sep.prob.layout().placed_items().values().map(|p| p.d_transf()).collect_vec();
            disrupt_solution(&mut sep, &ExplorationConfig { shake, ..DEFAULT_SPARROW_CONFIG.expl_cfg });
            assert!(sep.prob.layout().placed_items().values().map(|p| p.d_transf()).eq(before.into_iter().rev()));
        }
    }

    #[test]
    fn walled_shakes_preserve_orbits_and_tracker() {
        for sym in [false, true] {
            let mut sep = walled(sym, None, 6);
            for shake in MODES.into_iter().cycle().take(400) {
                disrupt_solution(&mut sep, &ExplorationConfig { shake, ..DEFAULT_SPARROW_CONFIG.expl_cfg });
                let layout = sep.prob.layout();
                let rebuilt = CollisionTracker::new(layout);
                check_loss(sep.ct.get_total_loss(), rebuilt.get_total_loss());
                let mut counts = [0; 3];
                for (pk, p) in layout.placed_items() {
                    counts[p.item().idx()] += 1;
                    check_loss(sep.ct.get_loss(pk), rebuilt.get_loss(pk));
                }
                assert_eq!(counts, [if sym { 4 } else { 2 }; 3]);
                if sym {
                    assert!(symmetry_error(&sep.prob.save()) < 1e-3);
                }
            }
        }
    }

    #[test]
    fn stall_requires_a_feasible_layout_and_the_full_interval() {
        let secs = Duration::from_secs;
        assert!(!stall_should_break(false, secs(15), secs(14)));
        assert!(stall_should_break(true, secs(15), secs(14)));
        assert!(stall_should_break(true, secs(14), secs(14)));
        assert!(!stall_should_break(true, secs(13), secs(14)));
    }
}
