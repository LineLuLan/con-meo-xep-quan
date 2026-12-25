//! Periodic guided local search. A row belongs to an orbit, never to a
//! transient layout key. Keep this research path independent of optimize().
//! Exact acceptance belongs to HPFN. Check throughput on larger blocks
//! before integration, especially when many translations fit in the window.
use super::{
    compress::{SplitSequence, split_position},
    ends::{Edge, Evaluator},
    lbf::LBFBuilder,
    separator::{SeparatorConfig, image},
};
use crate::{
    config::{ExplorationConfig, ShrinkDecayStrategy, SparrowConfig},
    consts::LBF_SAMPLE_CONFIG,
    eval::wrap_evaluator::WrapEvaluator,
    quantify::{
        quantify_collision_poly_container, quantify_collision_poly_poly, tracker::CollisionTracker,
    },
    sample::{search::search_in, uniform_sampler::convert_sample_to_closest_feasible},
};
use jagua_rs::{
    entities::{Layout, PItemKey},
    geometry::{
        DTransformation as Dt,
        geo_traits::{CollidesWith, TransformableFrom},
        primitives::{Rect, SPolygon},
    },
    probs::spp::entities::{SPInstance, SPPlacement, SPProblem, SPSolution, Strip},
};
use rand::{
    Rng, SeedableRng,
    prelude::{Distribution, IteratorRandom, SliceRandom},
    rngs::Xoshiro256PlusPlus as Generator,
};
use rand_distr::Normal;
use std::time::Instant;

#[derive(Clone, Copy)]
pub(crate) struct Window {
    pub x0: f32,
    pub period: f32,
    pub symmetric: bool,
    pub slack: Option<f32>,
    mirror: Strip,
    radius: f32,
}

fn at_x(dt: Dt, x: f32) -> Dt {
    Dt::new(dt.rotation(), (x, dt.translation().1)).with_reflection(dt.reflected)
}

impl Window {
    fn bounds(self) -> (f32, f32) {
        match self.slack {
            Some(mm) => {
                let half = (self.period + mm) * 0.5;
                (self.x0 - half, self.x0 + half)
            }
            None => (self.x0, self.x0 + self.period),
        }
    }

    // Focused sampling and descent can take the origin one radius
    // beyond either wall. Include another radius for the sample itself.
    fn image_range(self) -> (f32, f32) {
        let (lo, hi) = self.bounds();
        let reach = if self.slack.is_some() {
            2. * self.radius
        } else {
            self.radius
        };
        (lo - reach, hi + reach)
    }

    pub fn covers(self, b: Rect) -> bool {
        let (lo, hi) = self.image_range();
        b.x_min >= lo && b.x_max <= hi
    }

    pub fn wrap(self, dt: Dt) -> Dt {
        if self.slack.is_some() {
            return dt;
        }
        let x = dt.translation().0;
        if x >= self.x0 && x < self.x0 + self.period {
            return dt;
        }
        let wrapped = self.x0 + (x - self.x0).rem_euclid(self.period);
        at_x(
            dt,
            if wrapped < self.x0 + self.period {
                wrapped
            } else {
                self.x0
            },
        )
    }

    // Solve [lo, hi] intersect [left + mP, right + mP]. A small pad
    // covers the rounding of the rotated box and the final translation.
    // The factor is used only on the diagonal. Negative translations
    // duplicate positive ones, while a half-turn is its own inverse.
    pub fn images(
        self,
        dt: Dt,
        b: Rect,
        query: Option<Rect>,
        mut visit: impl FnMut(Dt, f32) -> bool,
    ) -> bool {
        let (lo, hi) = query.map_or_else(|| self.image_range(), |q| (q.x_min, q.x_max));
        let pad = 8. * f32::EPSILON * (self.x0 + self.period + self.mirror.fixed_height);
        for turn in [false, true] {
            if turn && !self.symmetric {
                break;
            }
            let (base, left, right) = if turn {
                let w = self.mirror.width;
                if let Some(q) = query
                    && (self.mirror.fixed_height - b.y_max > q.y_max + pad
                        || self.mirror.fixed_height - b.y_min < q.y_min - pad)
                {
                    continue;
                }
                (image(dt, &self.mirror), w - b.x_max, w - b.x_min)
            } else {
                (dt, b.x_min, b.x_max)
            };
            let mut first = ((lo - right - pad) / self.period).ceil() as i32;
            if !turn && query.is_some() {
                first = first.max(1);
            }
            let last = ((hi - left + pad) / self.period).floor() as i32;
            for m in first..=last {
                let factor = if turn {
                    0.5
                } else if m > 0 {
                    1.
                } else {
                    0.
                };
                let copy = at_x(base, base.translation().0 + m as f32 * self.period);
                if visit(copy, factor) {
                    return true;
                }
            }
        }
        false
    }
}

pub(crate) fn overlap(a: &SPolygon, b: &SPolygon) -> bool {
    a.bbox().collides_with(&b.bbox())
        && (a.collides_with(&b.poi().center)
            || b.collides_with(&a.poi().center)
            || a.edge_iter()
                .any(|e| b.edge_iter().any(|f| e.collides_with(&f))))
}

pub(crate) struct Search {
    pub(super) inst: SPInstance,
    pub(super) edge: Option<Edge>,
    pub layout: Layout,
    pub window: Window,
    indices: Vec<usize>,
    pub(super) poses: Vec<Dt>,
    // The unshifted representative is always first.
    pub keys: Vec<Vec<(PItemKey, f32)>>,
    pub ct: CollisionTracker,
    evals: usize,
}

impl Search {
    fn new(
        inst: SPInstance,
        period: f32,
        symmetric: bool,
        indices: Vec<usize>,
        slack: Option<f32>,
    ) -> anyhow::Result<Self> {
        let radius = inst
            .items
            .iter()
            .flat_map(|(item, _)| item.shape_cd().vertices())
            .map(|p| p.0.hypot(p.1))
            .fold(0., f32::max);
        // Query corners reach one radius beyond the window. A touching
        // image can extend another diameter, regardless of its orientation.
        let mut mirror = inst.base_strip;
        let mut x0 = 4. * radius + mirror.shape_modify_config.offset.unwrap_or(0.);
        if let Some(mm) = slack {
            anyhow::ensure!(mm.is_finite() && mm >= 0., "invalid slack");
            // Keep the mirror fixed at the initial box centre even as P
            // shrinks. Leave room for the extra radius in image_range.
            x0 += (period + mm) * 0.5 + radius;
            anyhow::ensure!(
                x0.is_finite() && x0 > (period + mm) * 0.5,
                "slack out of range"
            );
        }
        mirror.width = 2. * x0;
        let window = Window {
            x0,
            period,
            symmetric,
            slack,
            mirror,
            radius,
        };
        let layout = Layout::new(
            Strip {
                width: if slack.is_some() {
                    mirror.width
                } else {
                    period + 2. * x0
                },
                ..mirror
            }
            .try_into()?,
        );
        let n = indices.len();
        Ok(Self {
            inst,
            edge: None,
            layout,
            window,
            indices,
            poses: vec![Dt::empty(); n],
            keys: vec![vec![]; n],
            ct: CollisionTracker::empty(n),
            evals: 0,
        })
    }

    pub(super) fn with_edge(
        inst: SPInstance,
        width: f32,
        indices: Vec<usize>,
        edge: Edge,
    ) -> anyhow::Result<Self> {
        let free = indices.len();
        let mut s = Self::new(inst, width, false, indices, None)?;
        s.window.x0 = 0.;
        s.indices.extend(edge.frozen.iter().map(|&(idx, _)| idx));
        s.keys.resize(free + edge.frozen.len(), vec![]);
        s.edge = Some(edge);
        Ok(s)
    }

    fn place(&mut self, i: usize, dt: Dt) {
        let dt = if self.edge.is_some() {
            dt
        } else {
            self.window.wrap(dt)
        };
        if i < self.poses.len() {
            self.poses[i] = dt;
        }
        let keys = &mut self.keys[i];
        for (pk, _) in keys.drain(..) {
            self.ct.pk_idx_map.remove(pk);
            self.layout.remove_item(pk);
        }
        let item = self.inst.item(self.indices[i]);
        let pk = self.layout.place_item(item, dt);
        keys.push((pk, 0.));
        self.ct.pk_idx_map.insert(pk, i);
        if self.edge.is_some() {
            return;
        }
        let b = self.layout.placed_items()[pk].shape().bbox();
        self.window.images(dt, b, None, |copy, factor| {
            if copy != dt {
                let key = self.layout.place_item(item, copy);
                keys.push((key, factor));
                self.ct.pk_idx_map.insert(key, i);
            }
            false
        });
    }

    fn region(&self) -> Rect {
        let (x_min, x_max) = self.window.bounds();
        Rect {
            x_min,
            x_max,
            ..self.layout.container().outer_cd().bbox()
        }
    }

    pub fn wall_loss(&self, a: &SPolygon) -> f32 {
        let boxed = self.window.slack.is_some();
        let wall = if boxed {
            self.region()
        } else {
            self.layout.container().outer_cd().bbox()
        };
        if a.bbox().y_min <= wall.y_min
            || a.bbox().y_max >= wall.y_max
            || ((boxed || self.edge.is_some()) && a.bbox().x_min <= wall.x_min)
            || (boxed && a.bbox().x_max >= wall.x_max)
        {
            quantify_collision_poly_container(a, wall)
        } else {
            0.
        }
    }

    // Fix the direction by row index, even when moving the other member.
    // Reversing the pair at f32 contact can change a collision into a miss.
    fn row(&mut self, i: usize, first: usize) {
        let shapes = self.layout.placed_items();
        let a = shapes[self.keys[i][0].0].shape();
        self.ct.container_collisions[i].loss = self.wall_loss(a);
        for j in first..self.ct.size {
            let (u, v) = (i.min(j), i.max(j));
            let a = shapes[self.keys[u][0].0].shape();
            let mut loss = 0.;
            for &(pk, factor) in &self.keys[v] {
                let factor = if u == v { factor } else { 1. };
                let b = shapes[pk].shape();
                if factor > 0. && overlap(a, b) {
                    loss += factor * quantify_collision_poly_poly(b, a);
                }
            }
            self.ct.pair_collisions[(u, v)].loss = loss;
        }
    }

    pub(super) fn reset(&mut self, period: f32, poses: &[Dt], keep_weights: bool) {
        self.window.period = period;
        if !keep_weights {
            self.ct = CollisionTracker::empty(self.indices.len());
        }
        for (i, &dt) in poses.iter().enumerate() {
            self.place(i, dt);
        }
        // Only free rows contribute loss. Register each frozen image
        // separately so different neighbours have independent weights.
        for i in poses.len()..self.indices.len() {
            let dt = self.edge.as_ref().unwrap().frozen[i - poses.len()].1;
            self.place(i, at_x(dt, period + dt.translation().0));
        }
        for i in 0..poses.len() {
            self.row(i, i);
        }
    }

    pub(super) fn try_move(&mut self, i: usize, dt: Dt) -> bool {
        let old = self.poses[i];
        let before = self.ct.get_weighted_loss(self.keys[i][0].0);
        self.place(i, dt);
        self.row(i, 0);
        if self.ct.get_weighted_loss(self.keys[i][0].0) > before {
            self.place(i, old);
            self.row(i, 0);
            return false;
        }
        true
    }

    pub(super) fn shrink(&mut self, next: f32, split: f32) {
        let w = self.window;
        let delta = w.period - next;
        let s = split.min(w.period - split);
        let mut poses = self.poses.clone();
        for dt in &mut poses {
            let x = dt.translation().0;
            let u = x - w.x0;
            let shift = if w.slack.is_some() {
                // Recenter the split in the period. Move the two outer
                // groups with their walls, leaving the symmetric core fixed.
                let cut = split - w.period * 0.5;
                if w.symmetric && u.abs() <= cut.abs() {
                    0.
                } else if u > cut {
                    delta * 0.5
                } else {
                    -delta * 0.5
                }
            } else if !w.symmetric {
                if u > split { delta } else { 0. }
            } else if u <= s {
                0.
            } else if u < w.period - s {
                delta * 0.5
            } else {
                delta
            };
            *dt = at_x(*dt, x - shift);
        }
        self.reset(next, &poses, false);
    }

    fn separate(&mut self, cfg: &SeparatorConfig, rng: &mut Generator, end: Instant) -> f32 {
        use super::separator::SUBSTANTIAL_IMPROVEMENT;
        let mut best = self.poses.clone();
        let mut min = self.ct.get_total_loss();
        let mut strikes = 0;
        while min > 0. && strikes < cfg.strike_limit && Instant::now() < end {
            let initial = min;
            let mut stale = 0;
            while stale < cfg.iter_no_imprv_limit && Instant::now() < end {
                let mut candidates: Vec<_> = (0..self.poses.len())
                    .filter(|&i| self.ct.get_loss(self.keys[i][0].0) > 0.)
                    .collect();
                candidates.shuffle(rng);
                for i in candidates {
                    if Instant::now() >= end {
                        break;
                    }
                    let pk = self.keys[i][0].0;
                    if self.ct.get_loss(pk) == 0. {
                        continue;
                    }
                    let region = self.region();
                    let item = self.inst.item(self.indices[i]);
                    let (sample, count) = if let Some(edge) = &self.edge {
                        search_in(
                            &self.layout,
                            item,
                            Some(pk),
                            Evaluator::new(self, i),
                            cfg.sample_config,
                            rng,
                            Rect {
                                x_max: region.x_max + edge.diameter,
                                ..region
                            },
                        )
                    } else {
                        search_in(
                            &self.layout,
                            item,
                            Some(pk),
                            WrapEvaluator::new(self, i),
                            cfg.sample_config,
                            rng,
                            region,
                        )
                    };
                    self.evals += count;
                    if let Some((dt, _)) = sample {
                        self.try_move(i, dt);
                    }
                }
                let loss = self.ct.get_total_loss();
                if loss == 0. {
                    return 0.;
                }
                if loss < min {
                    if loss < min * SUBSTANTIAL_IMPROVEMENT {
                        stale = 0;
                    }
                    min = loss;
                    best.clone_from(&self.poses);
                } else {
                    stale += 1;
                }
                self.ct.update_weights();
            }
            if initial * SUBSTANTIAL_IMPROVEMENT <= min {
                strikes += 1;
            } else {
                strikes = 0;
            }
            self.reset(self.window.period, &best, true);
        }
        min
    }

    // HPFN: opt-in exploration shakes; default keeps upstream behaviour.
    fn shake(&mut self, cfg: &ExplorationConfig, cutoff: f32, rng: &mut Generator) {
        let Some(action) = super::shake::draw(cfg.shake, self.window.mirror.fixed_height, rng) else {
            return self.swap(cutoff, rng);
        };
        let Some(seed) = (0..self.poses.len())
            .filter(|&i| self.inst.item(self.indices[i]).shape_cd().surrogate().convex_hull_area >= cutoff)
            .choose(rng) else { return };
        // Only free rows participate. Test every image, but place each row once.
        let orbits = self.keys[..self.poses.len()].iter().enumerate()
            .map(|(i, keys)| keys.iter().map(move |&(pk, _)| (pk, i)));
        let moves = super::shake::plan(
            &self.layout, self.keys[seed][0].0, action, self.region(), orbits,
        );
        if moves.is_empty() {
            return self.swap(cutoff, rng);
        }
        for (_, i, dt) in moves {
            self.place(i, dt);
            self.row(i, 0);
        }
    }

    fn swap(&mut self, cutoff: f32, rng: &mut Generator) {
        if self.poses.len() < 2 {
            return;
        }
        let shape = |i: usize| self.inst.item(self.indices[i]).shape_cd();
        let large =
            (0..self.poses.len()).filter(|&i| shape(i).surrogate().convex_hull_area >= cutoff);
        let Some(a) = large.clone().choose(rng) else {
            return;
        };
        let different = |x: f32, y: f32| !float_cmp::approx_eq!(f32, x, y, epsilon = x * 0.01);
        let b = large
            .filter(|&i| {
                different(shape(a).area(), shape(i).area())
                    && different(shape(a).diameter(), shape(i).diameter())
            })
            .choose(rng)
            .or_else(|| (0..self.poses.len()).filter(|&i| i != a).choose(rng))
            .unwrap();
        self.poses.swap(a, b);
        for i in [a, b] {
            self.place(
                i,
                convert_sample_to_closest_feasible(self.poses[i], self.inst.item(self.indices[i])),
            );
            self.row(i, 0);
        }
    }

    fn explore(
        &mut self,
        cfg: &ExplorationConfig,
        rng: &mut Generator,
        end: Instant,
        floor: f32,
    ) -> anyhow::Result<(f32, Vec<Dt>)> {
        let cutoff = super::explore::large_cutoff(&self.inst, cfg);
        let distribution = Normal::new(0., cfg.solution_pool_distribution_stddev)?;
        let mut pool: Vec<(f32, Vec<Dt>)> = Vec::new();
        let mut best = None;
        let mut improved = Instant::now();
        let stall = cfg.stall_handoff.map(|f| cfg.time_limit.mul_f32(f));
        loop {
            let period = self.window.period;
            let loss = self.separate(&cfg.separator_config, rng, end);
            if loss == 0. {
                best = Some((period, self.poses.clone()));
                improved = Instant::now();
                pool.clear();
                let next = period * (1. - cfg.shrink_step);
                if next < floor || next >= period || Instant::now() >= end {
                    break;
                }
                self.shrink(next, period * 0.5);
            } else {
                if Instant::now() >= end
                    || (best.is_some() && stall.is_some_and(|limit| improved.elapsed() >= limit))
                {
                    break;
                }
                let index = pool
                    .binary_search_by(|entry| entry.0.total_cmp(&loss))
                    .unwrap_or_else(|i| i);
                pool.insert(index, (loss, self.poses.clone()));
                if pool.len() >= cfg.max_conseq_failed_attempts.unwrap_or(usize::MAX) {
                    break;
                }
                let draw = distribution.sample(rng).abs().min(0.999);
                self.reset(period, &pool[(draw * pool.len() as f32) as usize].1, false);
                // HPFN: opt-in exploration shakes; default keeps upstream behaviour.
                self.shake(cfg, cutoff, rng);
            }
        }
        best.ok_or_else(|| anyhow::anyhow!("no feasible periodic layout"))
    }

    fn solution(&self, poses: &[Dt]) -> anyhow::Result<SPSolution> {
        // Keep the padding through export so engine's left-edge clamp cannot
        // move a seam-crossing piece independently. Normalize the block once.
        let mut prob = SPProblem::new(self.inst.clone())?;
        prob.change_strip_width(self.window.mirror.width + self.window.period)?;
        for (&dt, &item_idx) in poses.iter().zip(&self.indices) {
            prob.place_item(SPPlacement {
                item_idx,
                d_transf: dt,
            });
            if self.window.symmetric {
                prob.place_item(SPPlacement {
                    item_idx,
                    d_transf: self.window.wrap(image(dt, &self.window.mirror)),
                });
            }
        }
        Ok(prob.save())
    }
}

pub struct ResultBlock {
    pub solution: SPSolution,
    pub period: f32,
    pub evals: usize,
}

pub fn optimize(
    inst: SPInstance,
    cfg: &SparrowConfig,
    mut rng: Generator,
    start: Instant,
    slack: Option<f32>,
) -> anyhow::Result<ResultBlock> {
    let expl = &cfg.expl_cfg;
    let cmpr = &cfg.cmpr_cfg;
    let transition = start
        .checked_add(expl.time_limit)
        .ok_or_else(|| anyhow::anyhow!("deadline out of range"))?;
    let end = transition
        .checked_add(cmpr.time_limit)
        .ok_or_else(|| anyhow::anyhow!("deadline out of range"))?;
    let sym = expl.separator_config.symmetric;
    let seed = if sym {
        LBFBuilder::half_instance(inst.clone())?
    } else {
        inst.clone()
    };
    let initial = LBFBuilder::new(
        seed,
        Generator::seed_from_u64(rng.next_u64()),
        LBF_SAMPLE_CONFIG,
    )?
    .construct_until(|| Instant::now() >= end)?
    .prob;
    let period = initial.strip_width() * if sym { 2. } else { 1. };
    let floor = inst.item_area() / inst.base_strip.fixed_height;
    let items = initial.layout().placed_items();
    let indices = items.values().map(|p| p.item().idx()).collect();
    let mut s = Search::new(inst, period, sym, indices, slack)?;
    let origin = if slack.is_some() {
        s.window.x0 - period * 0.5
    } else {
        s.window.x0
    };
    let poses: Vec<_> = items
        .values()
        .map(|p| {
            let dt = p.d_transf();
            at_x(dt, origin + dt.translation().0)
        })
        .collect();
    s.reset(period, &poses, false);
    refine(s, cfg, rng, transition, end, floor)
}

pub(super) fn refine(
    mut s: Search,
    cfg: &SparrowConfig,
    mut rng: Generator,
    transition: Instant,
    end: Instant,
    floor: f32,
) -> anyhow::Result<ResultBlock> {
    let expl = &cfg.expl_cfg;
    let cmpr = &cfg.cmpr_cfg;
    let (mut period, mut best) = s.explore(expl, &mut rng, transition, floor)?;
    let now = Instant::now();
    let budget = if expl.stall_handoff.is_some() {
        end.saturating_duration_since(now)
    } else {
        cmpr.time_limit
    };
    let until = (now + budget).min(end);
    let mut splits = SplitSequence::new(cmpr.split_mode, &mut rng);
    let mut failed = 0;
    while Instant::now() < until {
        let (high, low) = cmpr.shrink_range;
        let step = match cmpr.shrink_decay {
            ShrinkDecayStrategy::TimeBased => {
                high + now.elapsed().as_secs_f32() / budget.as_secs_f32() * (low - high)
            }
            ShrinkDecayStrategy::FailureBased(r) => high * r.powi(failed),
        };
        let next = period * (1. - step);
        if step < low || next < floor || next >= period {
            break;
        }
        let split = split_position(cmpr.split_mode, &mut rng, splits.attempt, splits.u0, period);
        splits.attempt += 1;
        s.window.period = period;
        s.poses.clone_from(&best);
        s.shrink(next, split);
        if s.separate(&cmpr.separator_config, &mut rng, until) == 0. {
            period = next;
            best.clone_from(&s.poses);
        } else {
            failed += 1;
        }
    }
    s.window.period = period;
    Ok(ResultBlock {
        solution: s.solution(&best)?,
        period,
        evals: s.evals,
    })
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::config::DEFAULT_SPARROW_CONFIG;
    use crate::eval::sample_eval::{SampleEval, SampleEvaluator};
    use jagua_rs::io::{ext_repr::*, import::Importer};
    use jagua_rs::probs::spp::io::{
        ext_repr::{ExtItem as Demand, ExtSPInstance},
        import_instance,
    };
    use rand::RngExt;

    // HPFN: opt-in exploration shakes; default keeps upstream behaviour.
    use super::super::shake::tests::{fixture as pieces, TYPES, WIDTH, MODES, check_example, check_loss};
    use crate::config::Shake;

    fn disrupt(s: &mut Search, cfg: &ExplorationConfig, rng: &mut Generator) {
        s.shake(cfg, super::super::explore::large_cutoff(&s.inst, cfg), rng);
    }

    fn periodic(sym: bool, angles: Option<&[f32]>, n: usize) -> Search {
        let (inst, mut poses) = pieces(sym, angles);
        let mut s = Search::new(inst, WIDTH, sym, TYPES[..n].to_vec(), None).unwrap();
        for dt in &mut poses {
            *dt = at_x(*dt, dt.translation().0 + s.window.x0);
        }
        s.reset(WIDTH, &poses[..n], false);
        s
    }

    #[test]
    fn wrap_swap_draw_sequence() {
        // Seed 71, pre-change swapped rows and next RNG word at each iteration.
        for mode in [DEFAULT_SPARROW_CONFIG.expl_cfg.shake, Shake::Swap] {
            let mut s = periodic(false, None, 6);
            let mut expected = s.poses.clone();
            let mut rng = Generator::seed_from_u64(71);
            let cfg = ExplorationConfig { shake: mode, ..DEFAULT_SPARROW_CONFIG.expl_cfg };
            for (a, b, next) in [
                (3, 5, 5423522695325379629), (0, 5, 10106530784212278358),
                (2, 3, 17412595359648114545), (0, 5, 15403844782087696998),
                (0, 5, 4878454194881831710), (0, 5, 11826153807522580152),
                (2, 3, 4292791016198503838), (2, 3, 9818624061706076137),
            ] {
                disrupt(&mut s, &cfg, &mut rng);
                expected.swap(a, b);
                assert_eq!(rng.clone().next_u64(), next);
                assert_eq!(s.poses, expected);
            }
        }
    }

    #[test]
    fn wrap_turn_and_flip_examples() {
        for shake in [Shake::Turn, Shake::Flip] {
            let mut s = periodic(false, Some(&[0., 180.]), 2);
            let mut cfg = DEFAULT_SPARROW_CONFIG.expl_cfg;
            cfg.shake = shake;
            cfg.large_item_ch_area_cutoff_percentile = 0.;
            disrupt(&mut s, &cfg, &mut Generator::seed_from_u64(71));
            let p = s.layout.placed_items();
            check_example(&p[s.keys[0][0].0], &p[s.keys[1][0].0], s.window.x0, shake == Shake::Flip);
        }
    }

    #[test]
    fn wrap_turn_keeps_a_seam_crossing_box() {
        let mut s = periodic(false, None, 1);
        let x = s.window.x0 + 20.;
        s.reset(WIDTH, &[Dt::new(0., (x, 100.))], false);
        let before = s.layout.placed_items()[s.keys[0][0].0].shape().bbox();
        assert!(before.x_min < s.window.x0);
        let cfg = ExplorationConfig { shake: Shake::Turn, ..DEFAULT_SPARROW_CONFIG.expl_cfg };
        disrupt(&mut s, &cfg, &mut Generator::seed_from_u64(71));
        let after = s.layout.placed_items()[s.keys[0][0].0].shape().bbox();
        assert!((before.x_min - after.x_min).abs() < 1e-3);
        assert!((before.x_max - after.x_max).abs() < 1e-3);
        assert!((s.poses[0].rotation() - std::f32::consts::PI).abs() < 1e-6);
    }

    #[test]
    fn wrap_fixed_rotation_falls_back_to_swap() {
        for shake in [Shake::Turn, Shake::Flip] {
            let mut s = periodic(false, Some(&[0.]), 2);
            let before = s.poses.clone();
            let cfg = ExplorationConfig { shake, ..DEFAULT_SPARROW_CONFIG.expl_cfg };
            disrupt(&mut s, &cfg, &mut Generator::seed_from_u64(71));
            assert!(s.poses.into_iter().eq(before.into_iter().rev()));
        }
    }

    #[test]
    fn wrap_shakes_preserve_orbits_and_tracker() {
        for sym in [false, true] {
            let mut s = periodic(sym, None, 6);
            let mut rebuilt = periodic(sym, None, 6);
            let mut rng = Generator::seed_from_u64(71);
            for shake in MODES.into_iter().cycle().take(400) {
                let cfg = ExplorationConfig { shake, ..DEFAULT_SPARROW_CONFIG.expl_cfg };
                disrupt(&mut s, &cfg, &mut rng);
                rebuilt.reset(WIDTH, &s.poses, false);
                check_loss(s.ct.get_total_loss(), rebuilt.ct.get_total_loss());
                assert_eq!(s.ct.pk_idx_map.len(), s.layout.placed_items().len());
                let items = s.layout.placed_items();
                for (i, keys) in s.keys.iter().enumerate() {
                    let p = &items[keys[0].0];
                    assert_eq!(p.item().idx(), TYPES[i]);
                    check_loss(s.ct.get_loss(keys[0].0), rebuilt.ct.get_loss(rebuilt.keys[i][0].0));
                    if sym {
                        let mate = s.window.wrap(image(p.d_transf(), &s.window.mirror));
                        assert!(keys[1..].iter().any(|&(pk, _)| {
                            let dt = items[pk].d_transf();
                            let (x, y) = dt.translation();
                            (x - mate.translation().0).abs() < 1e-3
                                && (y - mate.translation().1).abs() < 1e-3
                                && (dt.rotation() - mate.rotation()).abs() < 1e-3
                                && items[pk].item().idx() == TYPES[i]
                        }));
                    }
                }
            }
        }
    }

    pub(in crate::optimizer) fn fixture(sym: bool) -> Search {
        fixture_with_slack(sym, None)
    }

    fn fixture_with_slack(sym: bool, slack: Option<f32>) -> Search {
        let inst = import_instance(
            &Importer::new(DEFAULT_SPARROW_CONFIG.cde_config, None, None),
            &ExtSPInstance {
                name: "wrap".into(),
                strip_height: 30.,
                min_item_separation: 1.01,
                items: vec![Demand {
                    demand: if sym { 6 } else { 3 },
                    base: ExtItem {
                        id: 0,
                        orientation: ExtOrientation {
                            rotation: ExtRotation::Continuous {},
                            reflection_axes: vec![],
                        },
                        shape: ExtShape::SimplePolygon(ExtSPolygon(vec![
                            (0., 0.),
                            (19., 0.),
                            (24., 7.),
                            (0., 10.),
                        ])),
                        min_quality: None,
                    },
                }],
            },
        )
        .unwrap();
        let p = 9.;
        let mut s = Search::new(inst, p, sym, vec![0; 3], slack).unwrap();
        let x = s.window.x0;
        s.reset(
            p,
            &[
                Dt::new(0., (x, 15.)),
                Dt::new(0.31, (x + 8., 21.)),
                Dt::new(1.7, (x + 5., 6.)),
            ],
            false,
        );
        s.ct.update_weights();
        s
    }

    // No layout indices, cached images, SIMD, or CDE. Even at P=9, eight
    // translations each way cover two diameters and both reflected offsets.
    fn brute(s: &Search, i: usize, dt: Dt) -> f32 {
        let item = s.inst.item(0).shape_cd().as_ref();
        let mut a = item.clone();
        let mut b = item.clone();
        a.transform_from(item, &dt.compose());
        let mut wall = s.layout.container().outer_cd().bbox();
        if let Some(mm) = s.window.slack {
            let half = (s.window.period + mm) / 2.;
            wall.x_min = s.window.x0 - half;
            wall.x_max = s.window.x0 + half;
        }
        let mut value = if a.bbox().y_min <= wall.y_min
            || a.bbox().y_max >= wall.y_max
            || a.bbox().x_min <= wall.x_min
            || a.bbox().x_max >= wall.x_max
        {
            quantify_collision_poly_container(&a, wall) * s.ct.container_collisions[i].weight
        } else {
            0.
        };
        for (j, &pose) in s.poses.iter().enumerate() {
            let pose = if i == j { dt } else { pose };
            for turn in [false, true] {
                if turn && !s.window.symmetric {
                    continue;
                }
                for m in -8..=8 {
                    if i == j && !turn && m <= 0 {
                        continue;
                    }
                    let (x, y) = pose.translation();
                    let (x, y, r) = if turn {
                        (
                            2. * s.window.x0 - x,
                            30. - y,
                            pose.rotation() + std::f32::consts::PI,
                        )
                    } else {
                        (x, y, pose.rotation())
                    };
                    let image = Dt::new(r, (x + m as f32 * s.window.period, y));
                    b.transform_from(item, &image.compose());
                    if a.edge_iter()
                        .any(|e| b.edge_iter().any(|f| e.collides_with(&f)))
                        || a.collides_with(&b.vertex(0))
                        || b.collides_with(&a.vertex(0))
                    {
                        let factor = if i == j && turn { 0.5 } else { 1. };
                        value += factor
                            * s.ct.pair_collisions[(i, j)].weight
                            * quantify_collision_poly_poly(&a, &b);
                    }
                }
            }
        }
        value
    }

    #[test]
    fn scalar_oracle_at_seams_and_self_overlaps() {
        let mut rng = Generator::seed_from_u64(31);
        for sym in [false, true] {
            let s = fixture(sym);
            for i in 0..3 {
                let mut eval = WrapEvaluator::new(&s, i);
                for k in 0..100 {
                    let u = match k {
                        0 => 0.,
                        1 => 8.9999,
                        _ => rng.random_range(0.0..9.),
                    };
                    let dt = Dt::new(
                        rng.random_range(-3.0..3.),
                        (s.window.x0 + u, rng.random_range(-3.0..33.)),
                    );
                    let expected = brute(&s, i, dt);
                    let SampleEval::Collision { loss } = eval.evaluate_sample(dt, None) else {
                        panic!("uncounted overlap")
                    };
                    assert!(
                        (loss - expected).abs() < 0.001 * expected,
                        "{dt} {sym} {loss} {expected}"
                    );
                    assert_eq!(
                        eval.evaluate_sample(dt, Some(SampleEval::Collision { loss: loss * 0.5 })),
                        SampleEval::Invalid
                    );
                }
            }
        }
    }

    #[test]
    fn slack_scalar_oracle_at_walls_and_corners() {
        for sym in [false, true] {
            let mut s = fixture_with_slack(sym, Some(30.));
            let x = s.window.x0;
            let half = (s.window.period + 30.) / 2.;
            // P=9, so even the samples just outside the walls need images
            // several periods away. A corner pays exactly one wall penalty.
            for (dx, y) in [
                (0., 15.),
                (-half - 1., 15.),
                (half, 15.),
                (0., 1.),
                (-half, 1.),
                (half + 1., 29.),
            ] {
                let dt = Dt::new(0., (x + dx, y));
                s.place(0, dt);
                s.row(0, 0);
                s.ct.update_weights();
                assert_eq!(s.poses[0], dt);
                let expected = brute(&s, 0, dt);
                let tracked = s.ct.get_weighted_loss(s.keys[0][0].0);
                let mut eval = WrapEvaluator::new(&s, 0);
                let SampleEval::Collision { loss } = eval.evaluate_sample(dt, None) else {
                    panic!("missing self-contact");
                };
                for actual in [loss, tracked] {
                    assert!(
                        (actual - expected).abs() < 0.001 * expected,
                        "{dt} {sym} {actual} {expected}"
                    );
                }
                assert_eq!(
                    eval.evaluate_sample(dt, Some(SampleEval::Clear { loss: 0. })),
                    SampleEval::Invalid
                );
            }
        }
    }

    #[test]
    fn incremental_matches_rebuild_and_rejects_increases() {
        for slack in [None, Some(0.), Some(30.)] {
            replay(slack);
        }
    }

    fn replay(slack: Option<f32>) {
        let mut rng = Generator::seed_from_u64(45);
        for sym in [false, true] {
            let mut s = fixture_with_slack(sym, slack);
            let saved = s.poses.clone();
            let mut rebuilt = fixture_with_slack(sym, slack);
            let mut accepted = 0;
            for k in 0..60 {
                let i = k % 3;
                if k % 13 == 0 {
                    s.reset(9., &saved, true);
                }
                if k % 7 == 0 {
                    s.shrink(s.window.period * 0.97, 2.);
                }
                s.ct.update_weights();
                let total = s.ct.get_total_weighted_loss();
                let dt = Dt::new(
                    rng.random_range(-3.0..3.),
                    (
                        s.window.x0 + rng.random_range(-2.0..11.),
                        rng.random_range(-2.0..32.),
                    ),
                );
                if s.try_move(i, dt) {
                    accepted += 1;
                }
                assert!(s.ct.get_total_weighted_loss() <= total * 1.001);
                rebuilt.reset(s.window.period, &s.poses, false);
                for (a, b) in
                    s.ct.pair_collisions
                        .data
                        .iter()
                        .chain(&s.ct.container_collisions)
                        .zip(
                            rebuilt
                                .ct
                                .pair_collisions
                                .data
                                .iter()
                                .chain(&rebuilt.ct.container_collisions),
                        )
                {
                    assert!((a.loss - b.loss).abs() <= 0.001 * b.loss);
                }
                assert_eq!(s.ct.pk_idx_map.len(), s.layout.placed_items().len());
            }
            assert!(accepted > 0 && accepted < 60);
            if slack.is_none() {
                // Seed 45, 60 proposals, recorded before introducing walls.
                assert_eq!(accepted, if sym { 27 } else { 29 });
                let expected = if sym { 16.695734 } else { 14.744127 };
                assert_eq!(s.poses[2].translation().1, expected);
            }
        }
    }

    #[test]
    fn split_uses_pose_and_mirrored_boundaries() {
        for (sym, split, expected) in [
            (false, 2., [2., 3., 6.]),
            (true, 2., [2., 3.5, 6.]),
            (true, 7., [2., 3.5, 6.]),
        ] {
            let mut s = fixture(sym);
            let x = s.window.x0;
            s.reset(9., &[2., 4., 7.].map(|u| Dt::new(0., (x + u, 12.))), false);
            s.shrink(8., split);
            for (dt, u) in s.poses.iter().zip(expected) {
                // Adding the window offset can round at a power of two.
                assert!((dt.translation().0 - (x + u)).abs() <= f32::EPSILON * (x + u));
            }
        }
    }
}
