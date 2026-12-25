//! Experimental bytype warm starts. Compare certified lattice blocks with
//! the same search over shorter heights and fill the resulting bands.
//! Isolated from solve. Geometry is certified, savings are heuristic.
//! Next check on new inputs is utilization of partial small-piece strips.
use crate::{
    Instance, Placement, Solution,
    engine::{StripJob, solve_strip},
    geom::{self, Bounds, Point},
    pitch, solve,
};
use std::{f64::consts::PI, thread, time::Instant};

// Keep contact rounding and the f32 strip import away from exact tangencies.
const PAD: f64 = 0.002;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lattice {
    pub angle: f64,
    pub alternating: bool,
    pub py: f64,
    pub dx: [f64; 2],
    shift: [f64; 2],
    phase: f64,
    pub per_column: f64,
    pub interior: f64,
    pub in_sheet: f64,
}

impl Lattice {
    pub fn col_pitch(&self) -> f64 {
        (self.dx[0] + self.dx[1]) * 0.5
    }

    fn theta(&self, parity: usize) -> f64 {
        self.angle
            + if self.alternating && parity == 1 {
                PI
            } else {
                0.
            }
    }
}

fn rotated(poly: &[Point], theta: f64) -> Vec<Point> {
    let rot = theta.sin_cos();
    poly.iter().map(|&v| geom::rotate(v, rot)).collect()
}

// Coordinates relative to the box center. The half-turned polygon is -p.
// Cache the right-facing tangent of each edge swept by a disk of radius g.
struct Profile {
    vertices: Vec<Point>,
    edges: Vec<(Point, Point, f64)>,
}

impl Profile {
    fn new(p: Vec<Point>, g: f64) -> Self {
        let mut edges = Vec::new();
        for (mut a, mut b) in geom::edges(&p) {
            if a[1] > b[1] {
                std::mem::swap(&mut a, &mut b);
            }
            let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
            if dy == 0. {
                continue;
            }
            let r = g / (dx * dx + dy * dy).sqrt();
            let tangent = |[x, y]: Point| [x + r * dy, y - r * dx];
            edges.push((tangent(a), tangent(b), dx / dy));
        }
        let mut vertices = p;
        vertices.sort_unstable_by(|a, b| b[0].total_cmp(&a[0]));
        Self { vertices, edges }
    }

    // Rightmost x at height y of (self + other) expanded by the gap.
    // At last contact either two vertices or a vertex and a side touch.
    // Only propose this outer contact, without assuming inner gaps are blocked.
    fn contact(&self, other: &Self, y: f64, g: f64, mut x: f64) -> f64 {
        for &[u, v] in &self.vertices {
            if u + other.vertices[0][0] + g <= x {
                break;
            }
            for &[a, b] in &other.vertices {
                if u + a + g <= x {
                    break;
                }
                let dy = y - v - b;
                if dy.abs() <= g {
                    x = x.max(u + a + (g * g - dy * dy).sqrt());
                }
            }
        }
        let sides = |a: &Self, b: &Self, mut x: f64| {
            for &(lo, hi, slope) in &a.edges {
                let max = lo[0].max(hi[0]);
                for &[u, v] in &b.vertices {
                    if max + u <= x {
                        break;
                    }
                    let h = y - v;
                    if h >= lo[1] && h <= hi[1] {
                        x = x.max(u + lo[0] + (h - lo[1]) * slope);
                    }
                }
            }
            x
        };
        x = sides(self, other, x);
        if !std::ptr::eq(self, other) {
            x = sides(other, self, x);
        }
        x
    }

    fn pitch(&self, other: &Self, shift: f64, py: f64, reach: f64, g: f64) -> f64 {
        let mut x: f64 = 0.;
        let mut y = shift - ((reach + shift) / py).floor() * py;
        while y <= reach {
            x = self.contact(other, y, g, x);
            y += py;
        }
        x
    }
}

// Compare both parity representatives with every column to their right,
// including their own column. Row translations and the two-column period
// generate all other pairs. No early exit on a clear intermediate neighbor.
fn valid(poly: &[Point], l: &Lattice, gap: f64) -> bool {
    let shapes = [0, 1].map(|k| {
        let mut p = rotated(poly, l.theta(k));
        let b = Bounds::of(p.iter().copied());
        for v in &mut p {
            v[0] -= b.lo[0];
            v[1] -= b.lo[1];
        }
        (p, b.size())
    });
    let mut moved = Vec::with_capacity(poly.len());
    for start in 0..2 {
        let (p, [w, h]) = &shapes[start];
        let mut k = start;
        let (mut x, mut y) = (0., 0.);
        while x < w + gap {
            let (q, size) = &shapes[k];
            let mut dy = if x == 0. {
                l.py
            } else {
                y - ((size[1] + gap + y) / l.py).floor() * l.py
            };
            while dy < h + gap {
                moved.clear();
                moved.extend(q.iter().map(|&[u, v]| [x + u, dy + v]));
                if geom::polygon_distance(p, &moved) < gap {
                    return false;
                }
                dy += l.py;
            }
            x += l.dx[k];
            y += l.shift[k];
            k ^= 1;
        }
    }
    true
}

fn better(a: &Lattice, b: &Lattice) -> bool {
    (a.in_sheet, a.interior) > (b.in_sheet, b.interior)
}

// For m columns each has either floor(space/py) rows or one extra.
// The extra survives if its bottom phase lies in [0, slack]. Slide this
// interval around the phase circle, anchoring its start at a column.
// This is a common translation: rephasing columns independently could
// destroy the certified clearances.
fn capacity(phases: &mut Vec<f64>, m: usize, shift: [f64; 2], space: f64, py: f64) -> (usize, f64) {
    let base = (space / py).floor() as usize;
    let slack = space - base as f64 * py;
    phases.clear();
    for j in 0..m {
        phases.push(offset(j, shift).rem_euclid(py));
    }
    phases.sort_unstable_by(f64::total_cmp);
    let (mut best, mut phase, mut end) = (0, 0., 0);
    for i in 0..m {
        while end < i + m {
            let y = phases[end % m] + if end >= m { py } else { 0. };
            if y - phases[i] > slack {
                break;
            }
            end += 1;
        }
        if end - i > best {
            best = end - i;
            phase = -phases[i];
            if best == m {
                break;
            }
        }
    }
    (base * m + best, phase)
}

fn offset(j: usize, steps: [f64; 2]) -> f64 {
    (j / 2) as f64 * (steps[0] + steps[1]) + if j % 2 == 1 { steps[0] } else { 0. }
}

fn at_angle(
    poly: &[Point],
    sheet: f64,
    gap: f64,
    copies: usize,
    alternating: bool,
    angle: f64,
) -> Option<Lattice> {
    let mut p = rotated(poly, angle);
    let bounds = Bounds::of(p.iter().copied());
    let [w, h] = bounds.size();
    let space = sheet - h - 2. * PAD;
    if space < 0. {
        return None;
    }
    for v in &mut p {
        v[0] -= bounds.lo[0] + w * 0.5;
        v[1] -= bounds.lo[1] + h * 0.5;
    }
    let g = gap + PAD;
    let vertical = Profile::new(p.iter().map(|&[x, y]| [y, x]).collect(), g);
    let below = Profile::new(p.iter().map(|&[x, y]| [-y, -x]).collect(), g);
    let py = vertical.contact(&below, 0., g, 0.);
    let back = Profile::new(p.iter().map(|&[x, y]| [-x, -y]).collect(), g);
    let front = Profile::new(p, g);
    let reach = h + g;
    let full = (space / py).floor() as usize + 1;
    let slack = space - (full - 1) as f64 * py;
    let area = geom::area(poly);
    let mut best: Option<Lattice> = None;
    let mut phases = Vec::new();

    let mut probe = |best: &mut Option<Lattice>, turn: bool, shift: [f64; 2], mut dx: [f64; 2]| {
        // A third column can overlap the first even after both adjacent
        // steps are clear. Bound the two-step pitch at the true net shift.
        if dx[0] + dx[1] < w + g {
            let repeat = front.pitch(&back, (shift[0] + shift[1]).rem_euclid(py), py, reach, g);
            let extra = (repeat - dx[0] - dx[1]).max(0.) * 0.5;
            dx[0] += extra;
            dx[1] += extra;
        }
        for first in 0..=usize::from(turn) {
            let steps = [dx[first], dx[first ^ 1]];
            let shifts = [shift[first], shift[first ^ 1]];
            // Charge both end boxes and any unused rows in the last column.
            for m in copies.div_ceil(full)..=copies {
                let length = w + offset(m - 1, steps);
                let in_sheet = copies as f64 * area / (sheet * length);
                if best.as_ref().is_some_and(|b| b.in_sheet > in_sheet) {
                    break;
                }
                let (count, phase) = capacity(&mut phases, m, shifts, space, py);
                if count < copies {
                    continue;
                }
                let l = Lattice {
                    angle: angle + first as f64 * PI,
                    alternating: turn,
                    py,
                    dx: steps,
                    shift: shifts,
                    phase,
                    per_column: count as f64 / m as f64,
                    interior: 2. * area / (py * (steps[0] + steps[1])),
                    in_sheet,
                };
                if best.as_ref().is_none_or(|b| better(&l, b)) {
                    *best = Some(l);
                }
                break;
            }
        }
    };
    let pitch = |a: &Profile, b: &Profile, s: f64| a.pitch(b, s, py, reach, g).max(PAD);
    let grid = (0..32)
        .map(|i| py * i as f64 / 32.)
        .chain([slack, py - slack]);
    let mut pairs = Vec::new();
    for s in grid {
        let d = pitch(&front, &back, s);
        probe(&mut best, false, [s; 2], [d; 2]);
        if alternating {
            pairs.push((s, pitch(&front, &front, s), pitch(&back, &back, s)));
        }
    }
    for &(s, a, _) in &pairs {
        for &(t, _, b) in &pairs {
            probe(&mut best, true, [s, t], [a, b]);
        }
    }
    let mut l = best?;
    let mut delta = py / 64.;
    for _ in 0..8 {
        let [a, b] = if l.angle >= PI {
            [l.shift[1], l.shift[0]]
        } else {
            l.shift
        };
        for i in [-delta, 0., delta] {
            let s = (a + i).rem_euclid(py);
            if l.alternating {
                let dx = pitch(&front, &front, s);
                for j in [-delta, 0., delta] {
                    let t = (b + j).rem_euclid(py);
                    probe(&mut best, true, [s, t], [dx, pitch(&back, &back, t)]);
                }
            } else {
                probe(&mut best, false, [s; 2], [pitch(&front, &back, s); 2]);
            }
        }
        l = best?;
        delta *= 0.5;
    }
    Some(l)
}

fn search(
    poly: &[Point],
    sheet: f64,
    gap: f64,
    copies: usize,
    alternating: bool,
) -> Option<Lattice> {
    grid_search(poly, sheet, gap, copies, alternating, 1, 6)
}

fn grid_search(
    poly: &[Point],
    sheet: f64,
    gap: f64,
    copies: usize,
    alternating: bool,
    step: usize,
    refine: usize,
) -> Option<Lattice> {
    let evaluate = |a: f64| at_angle(poly, sheet, gap, copies, alternating, a.rem_euclid(PI));
    let mut grid: Vec<_> = (0..180)
        .step_by(step)
        .filter_map(|i| evaluate(PI * i as f64 / 180.))
        .collect();
    grid.sort_by(|a, b| b.in_sheet.total_cmp(&a.in_sheet));
    let mut best = None;
    for mut l in grid.into_iter().take(refine) {
        let mut delta = step as f64 * PI / 360.;
        for _ in 0..9 {
            let center = l.angle;
            for a in [center - delta, center + delta] {
                if let Some(trial) = evaluate(a)
                    && better(&trial, &l)
                {
                    l = trial;
                }
            }
            delta *= 0.5;
        }
        if best.as_ref().is_none_or(|b| better(&l, b)) && valid(poly, &l, gap) {
            best = Some(l);
        }
    }
    best
}

#[derive(Debug, PartialEq)]
pub struct Block {
    pub rows: usize,
    pub main: usize,
    pub leftover_mm: f64,
    pub fillers: Vec<(usize, usize)>,
    pub small_sets: u32,
    pub small: Vec<(usize, usize)>,
}

pub struct Warm {
    pub solution: Solution,
    pub lattices: Vec<(usize, Lattice)>,
    pub blocks: Vec<Block>,
    pub plan: &'static str,
    pub lattice_secs: f64,
    pub length: f64,
}

// A prefix is a legal cut even through a partial column. Keep the actual
// right edge for every cut so the planner pays for whole columns and seams.
struct Run {
    index: usize,
    lattice: Lattice,
    slots: Vec<Placement>,
    widths: Vec<f64>,
    top: f64,
    rows: usize,
}

impl Run {
    fn new(
        inst: &Instance,
        index: usize,
        count: usize,
        l: Lattice,
        sheet: f64,
        limit: f64,
    ) -> Self {
        let poly = &inst.types()[index].verts;
        let bounds = [0, 1].map(|k| Bounds::of(rotated(poly, l.theta(k))));
        let [w, h] = bounds[0].size();
        let mut slots = Vec::with_capacity(count);
        let mut widths = vec![0.];
        let mut rows = 0;
        let mut top: f64 = 0.;
        for j in 0.. {
            let k = j % 2;
            let x = offset(j, l.dx);
            if x + w > limit {
                break;
            }
            let y = (offset(j, l.shift).rem_euclid(l.py) + l.phase).rem_euclid(l.py) + PAD;
            let mut row = 0;
            while y + row as f64 * l.py + h <= sheet && slots.len() < count {
                let bottom = y + row as f64 * l.py;
                slots.push(Placement {
                    type_idx: index,
                    set_id: 0,
                    theta: l.theta(k),
                    tx: x - bounds[k].lo[0],
                    ty: bottom - bounds[k].lo[1],
                });
                widths.push(x + w);
                top = top.max(bottom + h);
                row += 1;
            }
            rows = rows.max(row);
            if slots.len() == count {
                break;
            }
        }
        Self {
            index,
            lattice: l,
            slots,
            widths,
            top,
            rows,
        }
    }

    fn place(&self, solution: &mut Solution, count: usize, x: f64, y: f64) {
        solution
            .placements
            .extend(self.slots[..count].iter().cloned().map(|mut p| {
                p.tx += x;
                p.ty += y;
                p
            }));
    }
}

struct Candidate {
    main: Run,
    band: f64,
    fillers: Vec<Run>,
}

// Dynamic assignment balances narrow, often empty band searches. Reduce
// by task index, including ties, independently of thread scheduling.
fn parallel<T: Send>(n: usize, workers: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let next = AtomicUsize::new(0);
    thread::scope(|scope| {
        let mut lanes = Vec::new();
        for _ in 0..workers.min(n) {
            lanes.push(scope.spawn(|| {
                let mut results = Vec::new();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        return results;
                    }
                    results.push((i, f(i)));
                }
            }));
        }
        let mut results: Vec<_> = lanes.into_iter().flat_map(|l| l.join().unwrap()).collect();
        results.sort_unstable_by_key(|r| r.0);
        results.into_iter().map(|(_, x)| x).collect()
    })
}

fn candidates(inst: &Instance, job: &StripJob, big_area: f64, plain: bool) -> Vec<Vec<Candidate>> {
    let big: Vec<_> = inst
        .types()
        .iter()
        .enumerate()
        .filter_map(|(i, t)| (t.radius.is_none() && geom::area(&t.verts) >= big_area).then_some(i))
        .collect();
    let count = |i: usize| inst.types()[i].qty as usize * job.n_sets as usize;
    let gap = job.min_sep;
    // Shorter search heights expose different row counts and orientations.
    // Keep the exact step-one grid for the full sheet.
    let heights = [
        1., 0.96, 0.92, 0.91, 0.90, 0.88, 0.86, 0.84, 0.83, 0.82, 0.815, 0.80, 0.76, 0.72,
    ];
    let levels = if plain { 1 } else { heights.len() };
    let mains = parallel(big.len() * levels, job.workers, |task| {
        let i = big[task % big.len()];
        let level = task / big.len();
        let sheet = inst.w * heights[level];
        let poly = &inst.types()[i].verts;
        let l = if level == 0 {
            search(poly, sheet, gap, count(i), true)
        } else {
            grid_search(poly, sheet, gap, count(i), true, 4, 2)
        }?;
        let limit = count(i) as f64 * geom::area(poly) / (sheet * l.in_sheet) + PAD;
        let run = Run::new(inst, i, count(i), l, sheet, limit);
        (run.slots.len() == count(i)).then_some(run)
    });
    let mut all: Vec<Vec<Candidate>> = inst.types().iter().map(|_| Vec::new()).collect();
    for (task, main) in mains.into_iter().enumerate() {
        let Some(main) = main else { continue };
        let choices = &mut all[main.index];
        if task >= big.len()
            && (choices.is_empty()
                || choices
                    .iter()
                    .any(|c| c.main.top <= main.top && c.main.widths.last() <= main.widths.last()))
        {
            continue;
        }
        choices.push(Candidate {
            band: (inst.w - main.top - gap - PAD).max(0.),
            main,
            fillers: Vec::new(),
        });
    }
    if plain {
        return all;
    }
    let mut tasks = Vec::new();
    for &i in &big {
        for (k, c) in all[i].iter().enumerate() {
            let area = c.band * c.main.widths[count(i)];
            for &j in &big {
                let max = (area / geom::area(&inst.types()[j].verts)) as usize;
                if max > 0 && !all[j].is_empty() {
                    tasks.push((i, k, j, max.min(count(j))));
                }
            }
        }
    }
    let fillers = parallel(tasks.len(), job.workers, |task| {
        let (i, k, j, max) = tasks[task];
        let band = all[i][k].band;
        let poly = &inst.types()[j].verts;
        let expected = (max * 3 / 4).max(1);
        let width = all[i][k].main.widths[count(i)];
        let l = grid_search(poly, band, gap, expected, true, 2, 3)?;
        let run = Run::new(inst, j, max, l, band, width);
        // Finishing a type here eliminates an entire block. Search for
        // the exact final column parity as well as a typical partial run.
        if max == count(j)
            && run.slots.len() < max
            && run.slots.len() * 4 >= max * 3
            && let Some(full) = search(poly, band, gap, max, true)
        {
            let other = Run::new(inst, j, max, full, band, width);
            if other.slots.len() > run.slots.len() {
                return Some(other);
            }
        }
        Some(run)
    });
    for ((i, k, _, _), run) in tasks.into_iter().zip(fillers) {
        if let Some(run) = run {
            all[i][k].fillers.push(run);
        }
    }
    all
}

fn append(inst: &Instance, prefix: &mut Solution, mut next: Solution, gap: f64, flip: bool) {
    let left = if prefix.placements.is_empty() {
        PAD
    } else {
        // Keep filled bands at the top. Plain blocks and the tail can
        // still try both ends against the entire prefix.
        let mut step = pitch::pitch(inst, prefix, &next, gap + PAD);
        if flip {
            let flipped = pitch::rotate_cell(inst, &next);
            let b = pitch::pitch(inst, prefix, &flipped, gap + PAD);
            if b < step {
                next = flipped;
                step = b;
            }
        }
        solve::extent(inst, prefix).0 + step
    };
    let shift = left - solve::extent(inst, &next).0;
    for p in &mut next.placements {
        p.tx += shift;
    }
    prefix.placements.extend(next.placements);
}

struct Small {
    index: usize,
    area: f64,
    height: f64,
}

fn small_types(inst: &Instance, all: &[Vec<Candidate>], gap: f64) -> Vec<Small> {
    let mut small = Vec::new();
    for (index, t) in inst.types().iter().enumerate() {
        if !all[index].is_empty() {
            continue;
        }
        // Require a witnessed orientation with clearance for the strip
        // importer. An area or diagonal bound alone cannot prove fit.
        let (area, height) = if let Some(r) = t.radius {
            (PI * r * r, 2. * r)
        } else {
            let height = (0..180)
                .map(|a| Bounds::of(rotated(&t.verts, a as f64 * PI / 180.)).size()[1])
                .fold(f64::INFINITY, f64::min);
            (geom::area(&t.verts), height)
        };
        small.push(Small {
            index,
            area,
            height: height + 2. * (gap + PAD),
        });
    }
    small
}

struct Choice<'a> {
    candidate: &'a Candidate,
    main: usize,
    runs: Vec<(&'a Run, usize)>,
    score: f64,
}

// Price a prefix by the length still needed for the other types. Filling a
// band with e.g. two copies can save a column where one saves nothing.
// Small parts get credit only where there is usable area left after runs.
fn choose<'a>(
    choices: &'a [Candidate],
    remaining: &[usize],
    costs: &[Vec<f64>],
    small: &[Small],
    sheet: f64,
    gap: f64,
) -> Choice<'a> {
    let i = choices[0].main.index;
    let count = remaining[i];
    let mut best = Choice {
        candidate: &choices[0],
        main: count,
        runs: Vec::new(),
        score: f64::INFINITY,
    };
    for c in choices {
        let small_area: f64 = small
            .iter()
            .filter(|s| s.height <= c.band)
            .map(|s| s.area * remaining[s.index] as f64)
            .sum();
        let credit = |width: f64| {
            // A short remainder loses more pieces at the strip cut.
            let area = width.max(0.) * width.min(c.band);
            (area * 0.64).min(small_area) / (sheet * 0.79)
        };
        let own = c.fillers.iter().find(|r| r.index == i);
        let limit = own.map_or(0, |r| r.slots.len()).min(count - 1);
        for moved in 0..=limit {
            let main = count - moved;
            let length = c.main.widths[main];
            let mut free = length;
            let mut runs = Vec::new();
            if moved > 0 {
                let run = own.unwrap();
                if run.widths[moved] > free {
                    break;
                }
                runs.push((run, moved));
                free -= run.widths[moved] + gap;
            }
            let mut score = length;
            loop {
                let mut next = None;
                let mut benefit = 0.;
                for run in &c.fillers {
                    let j = run.index;
                    if j == i || runs.iter().any(|(r, _)| r.index == j) {
                        continue;
                    }
                    let n = remaining[j];
                    for k in 1..=n.min(run.slots.len()) {
                        let w = run.widths[k];
                        if w > free {
                            break;
                        }
                        let saved = costs[j][n] - costs[j][n - k];
                        let gain = saved - (credit(free) - credit(free - w - gap));
                        if gain > benefit {
                            next = Some((run, k, saved));
                            benefit = gain;
                        }
                    }
                }
                let Some((run, k, saved)) = next else { break };
                score -= saved;
                free -= run.widths[k] + gap;
                runs.push((run, k));
            }
            score -= credit(free);
            if score < best.score {
                best = Choice {
                    candidate: c,
                    main,
                    runs,
                    score,
                };
            }
        }
    }
    best
}

// The same strict export check applies to bands and the final strip.
// Quantities in a partial strip are absolute, set IDs are assigned globally.
fn strip(
    inst: &Instance,
    job: &StripJob,
    counts: &[(usize, usize)],
    height: f64,
    secs: f64,
    target: Option<f64>,
) -> Result<Solution, String> {
    let sets = if counts
        .iter()
        .all(|&(i, n)| n == inst.types()[i].qty as usize * job.n_sets as usize)
    {
        job.n_sets
    } else {
        1
    };
    let mut types = Vec::with_capacity(counts.len());
    for &(i, count) in counts {
        let mut t = inst.types()[i].clone();
        t.qty = (count / sets as usize)
            .try_into()
            .map_err(|_| "too many small pieces")?;
        types.push(t);
    }
    let mut sub = Instance::new(inst.l, height, job.min_sep, types);
    let cold = StripJob {
        n_sets: sets,
        range_step_deg: job.range_step_deg,
        workers: job.workers,
        seed: job.seed,
        min_sep: job.min_sep + PAD,
        explore_secs: secs * 0.7,
        compress_secs: secs * 0.3,
        target_length: target,
        ..Default::default()
    };

    let result = solve_strip(&sub, &cold)
        .map_err(|e| format!("small strip height={height} counts={counts:?}: {e}"))?;

    let mut tail = Solution {
        placements: result.placements,
    };
    sub.l = result.length + PAD;
    let report = crate::validate::validate(
        &sub,
        &crate::io::emit(&sub, &tail),
        crate::validate::Mode::Strict,
    )?;
    if report.ne != 0 {
        return Err(format!("small block: {:?}", report.violations));
    }
    for p in &mut tail.placements {
        p.type_idx = counts[p.type_idx].0;
    }
    Ok(tail)
}

fn fill_small(
    inst: &Instance,
    job: &StripJob,
    small: &[Small],
    remaining: &mut [usize],
    cell: &mut Solution,
    band: Bounds,
) -> Result<(u32, Vec<(usize, usize)>), String> {
    let [width, height] = band.size();
    let mut counts = Vec::new();
    for s in small {
        let i = s.index;
        if height >= s.height && width >= s.height && remaining[i] > 0 {
            let max = (width * height / s.area) as usize;
            if max > 0 {
                counts.push((i, remaining[i].min(max)));
            }
        }
    }
    if counts.is_empty() {
        return Ok((0, Vec::new()));
    }
    // Stop at Sparrow's seeded initial feasible strip. Cutting this fixed
    // strip at the right edge keeps allocations independent of time limits.
    let packed = strip(inst, job, &counts, height, 0., Some(f64::MAX))?;
    let mut taken = vec![0; remaining.len()];
    for mut p in packed.placements {
        let t = &inst.types()[p.type_idx];
        let right = t
            .radius
            .unwrap_or_else(|| Bounds::of(rotated(&t.verts, p.theta)).hi[0]);
        if p.tx + right <= width {
            taken[p.type_idx] += 1;
            remaining[p.type_idx] -= 1;
            p.tx += band.lo[0];
            p.ty += band.lo[1];
            cell.placements.push(p);
        }
    }
    // Count complete sets of the eligible types, with partial sets carried
    // forward piece by piece into later bands or the tail.

    let sets = counts
        .iter()
        .map(|&(i, _)| taken[i] / inst.types()[i].qty as usize)
        .min()
        .unwrap_or(0);
    let pieces = taken
        .into_iter()
        .enumerate()
        .filter(|&(_, n)| n > 0)
        .collect();
    Ok((sets as u32, pieces))
}

fn assemble(
    inst: &Instance,
    job: &StripJob,
    all: &[Vec<Candidate>],
    compound: bool,
    end: Instant,
    lattice_secs: f64,
) -> Result<Warm, String> {
    let gap = job.min_sep + PAD;
    let small = small_types(inst, all, job.min_sep);
    let mut remaining: Vec<_> = inst
        .types()
        .iter()
        .map(|t| t.qty as usize * job.n_sets as usize)
        .collect();
    let mut order: Vec<_> = (0..all.len()).filter(|&i| !all[i].is_empty()).collect();
    let mut costs = vec![Vec::new(); all.len()];
    for &i in &order {
        costs[i] = (0..=remaining[i])
            .map(|n| {
                all[i]
                    .iter()
                    .map(|c| c.main.widths[n])
                    .fold(f64::INFINITY, f64::min)
            })
            .collect();
    }
    if compound {
        // Give long bands first choice of the types still outstanding.
        order.sort_by(|&a, &b| costs[b][remaining[b]].total_cmp(&costs[a][remaining[a]]));
    }
    let mut solution = Solution::default();
    let mut lattices = Vec::new();
    let mut blocks = Vec::new();
    for i in order {
        if remaining[i] == 0 {
            continue;
        }
        let choice = if compound {
            choose(&all[i], &remaining, &costs, &small, inst.w, gap)
        } else {
            Choice {
                candidate: &all[i][0],
                main: remaining[i],
                runs: Vec::new(),
                score: 0.,
            }
        };
        let c = choice.candidate;
        let mut cell = Solution::default();
        c.main.place(&mut cell, choice.main, 0., 0.);
        remaining[i] -= choice.main;
        let width = c.main.widths[choice.main];
        let y = inst.w - c.band;
        let mut x = 0.;
        let mut fillers = Vec::new();
        for (run, n) in choice.runs {
            run.place(&mut cell, n, x, y);
            x += run.widths[n] + gap;
            remaining[run.index] -= n;
            fillers.push((run.index, n));
        }
        let (small_sets, pieces) = if compound && x < width {
            let band = Bounds {
                lo: [x, y],
                hi: [width, inst.w],
            };
            fill_small(inst, job, &small, &mut remaining, &mut cell, band)?
        } else {
            (0, Vec::new())
        };
        let mut l = c.main.lattice;
        l.in_sheet = choice.main as f64 * geom::area(&inst.types()[i].verts) / (inst.w * width);
        lattices.push((i, l));
        blocks.push(Block {
            rows: c.main.rows,
            main: choice.main,
            leftover_mm: c.band,
            fillers,
            small_sets,
            small: pieces,
        });
        let flip = cell.placements.len() == choice.main;
        append(inst, &mut solution, cell, job.min_sep, flip);
    }
    let tail: Vec<_> = small
        .iter()
        .map(|s| (s.index, remaining[s.index]))
        .filter(|&(_, n)| n > 0)
        .collect();
    if !tail.is_empty() {
        // Keep step one's slice for plain. When a large residual strip
        // dominates the remaining waste, spend more time on it directly.
        let fraction = if compound
            && tail.iter().map(|&(_, n)| n).sum::<usize>() > solution.placements.len()
        {
            0.5
        } else {
            0.2
        };
        let secs = end.saturating_duration_since(Instant::now()).as_secs_f64() * fraction;
        let packed = strip(inst, job, &tail, inst.w, secs, None)?;
        append(inst, &mut solution, packed, job.min_sep, true);
    }
    let mut counts = vec![0; inst.types().len()];
    for p in &mut solution.placements {
        let n = &mut counts[p.type_idx];
        p.set_id = *n % job.n_sets + 1;
        *n += 1;
    }
    if inst
        .types()
        .iter()
        .zip(counts)
        .any(|(t, n)| t.qty.checked_mul(job.n_sets) != Some(n))
    {
        return Err("incomplete bytype layout".into());
    }
    let length = solve::extent(inst, &solution).1;
    Ok(Warm {
        solution,
        lattices,
        blocks,
        plan: if compound { "compound" } else { "plain" },
        lattice_secs,
        length,
    })
}

pub fn build_plain(
    inst: &Instance,
    job: &StripJob,
    big_area: f64,
    end: Instant,
) -> Result<Warm, String> {
    build_best(inst, job, big_area, end, true)
}

pub fn build(inst: &Instance, job: &StripJob, big_area: f64, end: Instant) -> Result<Warm, String> {
    build_best(inst, job, big_area, end, false)
}

fn build_best(
    inst: &Instance,
    job: &StripJob,
    big_area: f64,
    end: Instant,
    plain_only: bool,
) -> Result<Warm, String> {
    inst.require_rectangle()?;
    if job.n_sets == 0 || job.workers == 0 {
        return Err("sets and workers must be positive".into());
    }
    if !big_area.is_finite() || big_area < 0. {
        return Err("invalid --big-area".into());
    }
    if inst.has_limits() {
        return Err("lattice searches unrestricted rotations".into());
    }
    let started = Instant::now();
    let all = candidates(inst, job, big_area, plain_only);
    let secs = started.elapsed().as_secs_f64();
    let plain = assemble(inst, job, &all, false, end, secs)?;
    if plain_only || plain.blocks.is_empty() {
        return Ok(plain);
    }
    let compound = assemble(inst, job, &all, true, end, secs)?;
    Ok(if compound.length < plain.length {
        compound
    } else {
        plain
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::read_instance;
    use std::time::Duration;

    fn translated(poly: &[Point], theta: f64, tx: f64, ty: f64) -> Vec<Point> {
        poly.iter()
            .map(|&p| {
                let [x, y] = geom::rotate(p, theta.sin_cos());
                [x + tx, y + ty]
            })
            .collect()
    }

    fn best(poly: &[Point], alternating: bool) -> Lattice {
        search(poly, 1500., 1., 28, alternating).unwrap()
    }

    fn rectangle() -> Instance {
        crate::io::parse_instance(
            r#"{"L":5000,"W":1000,"pieces":[{"id":"a","quantity":1,
                "vertices":[[0,0],[100,0],[100,430],[0,430]]}]}"#,
        )
        .unwrap()
    }

    fn check_layout(inst: &Instance, job: &StripJob, warm: &Warm) {
        let mut counts = vec![vec![0; inst.types().len()]; job.n_sets as usize];
        let mut placed: Vec<Vec<Point>> = Vec::new();
        for p in &warm.solution.placements {
            assert!((1..=job.n_sets).contains(&p.set_id));
            counts[p.set_id as usize - 1][p.type_idx] += 1;
            let poly = translated(&inst.types()[p.type_idx].verts, p.theta, p.tx, p.ty);
            for &[x, y] in &poly {
                assert!((0. ..=warm.length + 1e-8).contains(&x) && (0. ..=inst.w).contains(&y));
            }
            for q in &placed {
                let d = geom::polygon_distance(&poly, q);
                assert!(d >= job.min_sep, "{p:?} gap {d}");
            }
            placed.push(poly);
        }
        for row in counts {
            assert_eq!(row, inst.types().iter().map(|t| t.qty).collect::<Vec<_>>());
        }
    }

    #[test]
    fn compound_chooses_upright_over_denser_plain_lattice() {
        let inst = rectangle();
        let job = StripJob {
            n_sets: 90,
            min_sep: 1.,
            ..Default::default()
        };
        let end = Instant::now() + Duration::from_secs(10);
        let warm = build(&inst, &job, 14000., end).unwrap();
        assert!(warm.length <= 4150., "{}", warm.length);
        check_layout(&inst, &job, &warm);
        assert_eq!(warm.plan, "compound");
        assert!(!warm.blocks[0].fillers.is_empty());
        let plain = build_plain(&inst, &job, 14000., end).unwrap();
        assert!(plain.length >= 4300., "{}", plain.length);
        assert!(plain.blocks[0].leftover_mm < 100.);
        assert!(
            search(
                &inst.types()[0].verts,
                plain.blocks[0].leftover_mm,
                job.min_sep,
                1,
                true
            )
            .is_none()
        );
    }

    #[test]
    fn compound_is_complete_separated_repeatable_and_no_longer_than_plain() {
        let inst = read_instance("data/train/set_000701.json").unwrap();
        let mut job = StripJob {
            n_sets: 6,
            workers: 4,
            ..Default::default()
        };
        let deadline = || Instant::now() + Duration::from_secs(12);
        let a = build(&inst, &job, 14000., deadline()).unwrap();
        assert_eq!(a.plan, "compound");
        assert!(a.blocks.iter().any(|b| !b.small.is_empty()));
        assert!(a.blocks.iter().any(|b| !b.fillers.is_empty()));
        check_layout(&inst, &job, &a);
        let mut rest = a.solution.placements.as_slice();
        for block in &a.blocks {
            let (main, next) = rest.split_at(block.main);
            let n: usize = block
                .fillers
                .iter()
                .chain(&block.small)
                .map(|&(_, n)| n)
                .sum();
            let (band, next) = next.split_at(n);
            rest = next;
            let vertices =
                |p: &Placement| translated(&inst.types()[p.type_idx].verts, p.theta, p.tx, p.ty);
            let b = Bounds::of(main.iter().flat_map(vertices));
            for [x, y] in band.iter().flat_map(vertices) {
                assert!(x >= b.lo[0] - 1e-8 && x <= b.hi[0] + 1e-8);
                assert!(y >= b.hi[1] + job.min_sep && y <= inst.w);
            }
        }
        let plain = build_plain(&inst, &job, 14000., deadline()).unwrap();
        assert!(a.length <= plain.length, "{} > {}", a.length, plain.length);
        job.workers = 3;
        let b = build(&inst, &job, 14000., deadline()).unwrap();
        assert_eq!(a.blocks, b.blocks);
        assert_eq!(a.lattices, b.lattices);
    }

    #[test]
    fn plain_wins_when_the_only_column_leaves_no_room() {
        let inst = rectangle();
        let job = StripJob {
            n_sets: 9,
            min_sep: 1.,
            ..Default::default()
        };
        let warm = build(
            &inst,
            &job,
            14000.,
            Instant::now() + Duration::from_secs(10),
        )
        .unwrap();
        assert_eq!(warm.plan, "plain");
        assert!(warm.blocks[0].leftover_mm < 100.);
        assert!(warm.blocks[0].fillers.is_empty());
        check_layout(&inst, &job, &warm);
    }

    #[test]
    fn short_band_leaves_oversize_small_piece_for_tail() {
        let inst = rectangle();
        let mut types = inst.types().to_vec();
        types[0].qty = 9;
        types.push(crate::PieceType {
            id: "b".into(),
            rot: Default::default(),
            qty: 1,
            verts: vec![[0., 0.], [160., 0.], [160., 160.], [0., 160.]],
            radius: None,
        });
        let job = StripJob {
            n_sets: 10,
            ..Default::default()
        };
        let inst = Instance::new(inst.l, inst.w, inst.gap, types);
        let end = Instant::now() + Duration::from_secs(10);
        let warm = build(&inst, &job, 30000., end).unwrap();
        assert!(Instant::now() < end);
        assert_eq!(warm.plan, "compound");
        assert!(warm.blocks[0].leftover_mm < 160.);
        assert_eq!(warm.blocks[0].small_sets, 0);
        assert!(warm.blocks[0].small.is_empty());
        assert!(
            warm.solution
                .placements
                .iter()
                .rev()
                .take(10)
                .all(|p| p.type_idx == 1)
        );
        check_layout(&inst, &job, &warm);
    }

    #[test]
    fn rectangle_pays_one_gap_not_zero_or_two() {
        let p = [[0., 0.], [100., 0.], [100., 50.], [0., 50.]];
        let l = best(&p, true);
        assert!((l.interior - 5000. / (51. * 101.)).abs() < 0.002, "{l:?}");
    }

    #[test]
    fn triangle_needs_a_half_turn_to_beat_the_translation_bound() {
        let p = [[0., 0.], [100., 0.], [0., 100.]];
        let single = best(&p, false);
        let both = best(&p, true);
        assert!(single.interior <= 0.667, "{single:?}");
        assert!(both.alternating && both.interior >= 0.95, "{both:?}");
    }

    #[test]
    fn nested_el_checks_beyond_the_nearest_neighbor() {
        let p = [
            [0., 0.],
            [100., 0.],
            [100., 20.],
            [20., 20.],
            [20., 80.],
            [0., 80.],
        ];
        let l = best(&p, true);
        let mut copies = Vec::new();
        let (mut x, mut y) = (0., 0.);
        for col in 0..7 {
            let theta = l.angle
                + if l.alternating && col % 2 == 1 {
                    PI
                } else {
                    0.
                };
            let v = translated(&p, theta, 0., 0.);
            let b = Bounds::of(v.iter().copied());
            for row in 0..7 {
                copies.push(translated(
                    &p,
                    theta,
                    x - b.lo[0],
                    y + row as f64 * l.py - b.lo[1],
                ));
            }
            x += l.dx[col % 2];
            y += l.shift[col % 2];
        }
        for (i, p) in copies.iter().enumerate() {
            for q in &copies[..i] {
                assert!(geom::polygon_distance(p, q) >= 1., "{l:?}");
            }
        }
        // Adjacent columns clear vertically, but column two hits column zero.
        let trap = Lattice {
            angle: 0.,
            alternating: false,
            py: 180.,
            shift: [90.; 2],
            dx: [25.; 2],
            ..l
        };
        assert!(!valid(&p, &trap, 1.));
    }

    #[test]
    fn phase_wrap_keeps_extra_rows_across_the_period_boundary() {
        // Phases 0, 9, 1, 0 fit a common two-unit window on a period of ten.
        let (count, phase) = capacity(&mut Vec::new(), 4, [9., 2.], 22., 10.);
        assert_eq!((count, phase), (12, -9.));
    }

    #[test]
    fn shifted_columns_cannot_drop_top_copies_or_mix_set_ids() {
        let inst = read_instance("data/train/set_000701.json").unwrap();
        let job = StripJob {
            n_sets: 3,
            workers: 2,
            ..Default::default()
        };
        let warm = build(
            &inst,
            &job,
            14000.,
            Instant::now() + Duration::from_secs(10),
        )
        .unwrap();
        assert_eq!(warm.lattices.len(), 3);
        let mut counts = vec![vec![0; inst.types().len()]; 3];
        let mut copies: Vec<Vec<Point>> = Vec::new();
        for p in &warm.solution.placements {
            assert!((1..=3).contains(&p.set_id));
            counts[p.set_id as usize - 1][p.type_idx] += 1;
            let v = translated(&inst.types()[p.type_idx].verts, p.theta, p.tx, p.ty);
            assert!(
                v.iter()
                    .all(|&[x, y]| x >= 0. && (0. ..=inst.w).contains(&y))
            );
            for q in &copies {
                let d = geom::polygon_distance(&v, q);
                assert!(d >= job.min_sep, "gap {d} at {p:?}");
            }
            copies.push(v);
        }
        for row in counts {
            assert_eq!(row, inst.types().iter().map(|t| t.qty).collect::<Vec<_>>());
        }
    }

    #[test]
    fn search_does_not_depend_on_scheduling_or_rng() {
        let inst = read_instance("data/train/set_000701.json").unwrap();
        let run = || best(&inst.types()[0].verts, true);
        let (a, b) = (run(), run());
        assert_eq!(a, b);
        let bits = |l: Lattice| {
            [
                l.angle, l.py, l.dx[0], l.dx[1], l.shift[0], l.shift[1], l.phase,
            ]
            .map(f64::to_bits)
        };
        assert_eq!(bits(a), bits(b));
    }
}
