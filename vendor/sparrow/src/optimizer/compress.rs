use crate::config::{CompressionConfig, ShrinkDecayStrategy, SplitMode};
use crate::optimizer::separator::Separator;
use crate::util::listener::{ReportType, SolutionListener};
use crate::util::terminator::Terminator;
use jagua_rs::probs::spp::entities::SPSolution;
use jagua_rs::Instant;
use log::info;
use rand::{Rng, RngExt};

/// Algorithm 13 from https://doi.org/10.48550/arXiv.2509.13329
pub fn compression_phase(
    sep: &mut Separator,
    init_sol: &SPSolution,
    sol_listener: &mut impl SolutionListener,
    term: &impl Terminator,
    config: &CompressionConfig
) -> SPSolution {
    let width_lower_bound = super::strip_width_lower_bound(&sep.prob);
    let mut best_sol = init_sol.clone();
    let start = Instant::now();
    let mut n_failed_attempts = 0;
    // HPFN: opt-in golden splits; default keeps upstream behaviour.
    let mut splits = SplitSequence::new(config.split_mode, &mut sep.rng);

    // Create the function to calculate the shrink step size.
    let shrink_step_size = |n_failed_attempts: i32| -> f32 {
        match config.shrink_decay {
            ShrinkDecayStrategy::TimeBased => {
                let range = config.shrink_range.1 - config.shrink_range.0;
                let elapsed = start.elapsed();
                let ratio = elapsed.as_secs_f32() / config.time_limit.as_secs_f32();
                config.shrink_range.0 + ratio * range
            }
            ShrinkDecayStrategy::FailureBased(r) => {
                config.shrink_range.0 * r.powi(n_failed_attempts)
            }
        }
    };

    // As long as the shrink step size is above the minimum, keep attempting to compress
    while !term.kill() && let step = shrink_step_size(n_failed_attempts) && step >= config.shrink_range.1 {
        let width = best_sol.strip_width();
        let next_width = width * (1.0 - step);
        if next_width < width_lower_bound || next_width >= width {
            info!("[CMPR] stopping at strip width lower bound: {:.3}", width_lower_bound);
            break;
        }
        sol_listener.report_compression_progress(step);
        let result = attempt_to_compress(sep, &best_sol, step, term, sol_listener, &splits);
        splits.attempt += 1;
        match result {
            Some(compacted_sol) => {
                info!("[CMPR] success at {:.3}% ({:.3} | {:.3}%)", step * 100.0, compacted_sol.strip_width(), compacted_sol.density() * 100.0);
                sol_listener.report(ReportType::CmprFeas, &compacted_sol);
                best_sol = compacted_sol;
            }
            None => {
                info!("[CMPR] failed at {:.3}%", step * 100.0);
                n_failed_attempts += 1;
            }
        }
    }
    info!("[CMPR] finished, compressed from {:.3}% to {:.3}% (+{:.3}%)", init_sol.density() * 100.0, best_sol.density() * 100.0, (best_sol.density() - init_sol.density()) * 100.0);
    best_sol
}

pub(super) struct SplitSequence {
    mode: SplitMode,
    pub(super) attempt: usize,
    pub(super) u0: f32,
}

impl SplitSequence {
    pub(super) fn new(mode: SplitMode, rng: &mut impl Rng) -> Self {
        let u0 = match mode {
            SplitMode::Random => 0.0,
            SplitMode::Golden => rng.random(),
        };
        Self {
            mode,
            attempt: 0,
            u0,
        }
    }
}

fn golden_split_fraction(u0: f32, i: usize) -> f32 {
    // Keep the fractional part precise, then guard against rounding up to 1.0.
    let fraction = (f64::from(u0) + i as f64 * 0.6180339887).fract();
    (fraction as f32).min(1.0_f32.next_down())
}

pub(super) fn split_position(mode: SplitMode, rng: &mut impl Rng, attempt: usize, u0: f32, width: f32) -> f32 {
    match mode {
        SplitMode::Random => rng.random_range(0.0..width),
        SplitMode::Golden => golden_split_fraction(u0, attempt) * width,
    }
}

fn attempt_to_compress(
    sep: &mut Separator,
    init_sol: &SPSolution,
    r_shrink: f32,
    term: &impl Terminator,
    sol_listener: &mut impl SolutionListener,
    splits: &SplitSequence,
) -> Option<SPSolution> {
    // Restore to the initial solution and width
    sep.change_strip_width(init_sol.strip_width(), None).ok()?;
    sep.rollback(init_sol, None);

    // Shrink the container at the current attempt's split position.
    let new_width = init_sol.strip_width() * (1.0 - r_shrink);
    let split_pos = split_position(
        splits.mode,
        &mut sep.rng,
        splits.attempt,
        splits.u0,
        sep.prob.strip_width(),
    );
    sep.change_strip_width(new_width, Some(split_pos)).ok()?;

    // Try to separate layout, if all collisions are eliminated, return the solution
    let (compacted_sol, ot) = sep.separate(term, sol_listener);
    match ot.get_total_loss() == 0.0 {
        true => Some(compacted_sol),
        false => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{SeedableRng, rngs::Xoshiro256PlusPlus};

    #[test]
    fn random_splits_keep_the_upstream_draw_sequence() {
        let mut a = Xoshiro256PlusPlus::seed_from_u64(29);
        let mut b = Xoshiro256PlusPlus::seed_from_u64(29);
        let splits = SplitSequence::new(SplitMode::Random, &mut a);
        for i in 0..5 {
            let width = 1000.0 - i as f32;
            assert_eq!(
                split_position(SplitMode::Random, &mut a, i, splits.u0, width),
                b.random_range(0.0..width)
            );
        }
    }

    #[test]
    fn golden_splits_wrap_from_the_initial_offset() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(29);
        for (i, expected) in [0.5, 0.1180, 0.7361].into_iter().enumerate() {
            assert!((golden_split_fraction(0.5, i) - expected).abs() < 1e-4);
            let pos = split_position(SplitMode::Golden, &mut rng, i, 0.5, 1000.0);
            assert!((pos - expected * 1000.0).abs() < 0.1);
        }
    }

    #[test]
    fn golden_fractions_stay_below_one() {
        for i in 0..10_000 {
            assert!((0.0..1.0).contains(&golden_split_fraction(0.999, i)));
        }
    }
}
