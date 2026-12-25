//! Fabric is the bounding rectangle minus the union of pockets and holes.
//! Parsing builds these once. Validation and drawing use exact shapes, while
//! the area sweep and Sparrow use separate polygon approximations.
use crate::geom::{self, Point, cross, edges, signed_area, sub};

#[derive(Clone, Debug)]
pub enum Shape {
    Polygon(Vec<Point>),
    Circle(Point, f64),
}

#[derive(Clone, Debug)]
pub struct Sheet {
    outline: Option<Vec<Point>>,
    forbidden: Vec<Shape>,
    pocket_count: usize,
    usable_area: f64,
    size: Point,
}

impl Sheet {
    pub(crate) fn new(
        l: f64,
        w: f64,
        mut outline: Option<Vec<Point>>,
        mut holes: Vec<Shape>,
    ) -> Result<Self, String> {
        // Snapped contacts are at least 1e-9 mm apart. Up to 1e6 mm their
        // perimeter positions differ by 1e-15, above the 4.4e-16 spacing of
        // f64 below 4, so no contact can round onto a corner.
        if l.max(w) > 1e6 {
            return Err("a sheet with an outline or holes is limited to 1e6 mm per side".into());
        }
        let mut forbidden = Vec::new();
        if let Some(v) = &mut outline {
            const SNAP: f64 = 1e-9;
            for p in v.iter_mut() {
                for (x, limit) in p.iter_mut().zip([l, w]) {
                    if !x.is_finite() || *x < -SNAP || *x > limit + SNAP {
                        return Err("sheet outline vertex outside the bounding rectangle".into());
                    }
                    // Same bounds as the test above, so every accepted value snaps.
                    if *x <= SNAP {
                        *x = 0.;
                    } else if *x >= limit - SNAP {
                        *x = limit;
                    }
                }
            }
            check_polygon(v, "sheet outline")?;
            forbidden = pockets(v, l, w)?;
        }
        let pocket_count = forbidden.len();
        // Larger or farther holes only add rounding error to the area.
        let reach = 10. * (l + w);
        for hole in &mut holes {
            match hole {
                Shape::Polygon(v) => check_polygon(v, "sheet hole")?,
                Shape::Circle(c, r) => {
                    if !c.iter().all(|x| x.is_finite()) || !r.is_finite() || *r <= 0. {
                        return Err(
                            "sheet hole requires a finite center and positive finite radius".into(),
                        );
                    }
                }
            }
        }
        let far = |h: &Shape| match h {
            Shape::Polygon(v) => v.iter().flatten().any(|x| x.abs() > reach),
            Shape::Circle(c, r) => *r > reach || c.iter().any(|x| x.abs() > reach),
        };
        if holes.iter().any(far) {
            return Err("sheet hole larger or farther than 10 (L + W)".into());
        }
        forbidden.extend(holes);
        // An upper bound: circles are inscribed, so many of them add up to a
        // little extra. It only stops the search and feeds the displayed
        // density; validity never depends on it. Near nothing counts as empty.
        const EMPTY: f64 = 1e-5;
        let usable_area = match sweep(l, w, &forbidden) {
            a if a <= EMPTY * l * w => 0.,
            a => a,
        };
        Ok(Self {
            outline,
            forbidden,
            pocket_count,
            usable_area,
            size: [l, w],
        })
    }

    pub fn outline(&self) -> Option<&[Point]> {
        self.outline.as_deref()
    }
    pub fn holes(&self) -> &[Shape] {
        &self.forbidden[self.pocket_count..]
    }
    pub fn forbidden(&self) -> &[Shape] {
        &self.forbidden
    }
    pub fn usable_area(&self) -> f64 {
        self.usable_area
    }
    /// Rectangle that the pockets and the area were built for.
    pub(crate) fn size(&self) -> Point {
        self.size
    }
}

pub(crate) fn check_polygon(v: &mut [Point], name: &str) -> Result<(), String> {
    if !(3..=2048).contains(&v.len()) {
        return Err(format!("{name}: expected 3 to 2048 vertices"));
    }
    if !v.iter().flatten().all(|x| x.is_finite()) {
        return Err(format!("{name}: coordinates must be finite"));
    }
    // Closer than the rounding of the coordinates means touching.
    let touch = 16. * f64::EPSILON * v.iter().flatten().fold(0., |m: f64, x| m.max(x.abs()));
    for (i, (a, b)) in edges(v).enumerate() {
        for (j, (c, d)) in edges(v).enumerate().skip(i + 2) {
            if i == 0 && j + 1 == v.len() {
                continue;
            }
            // Distance, not exact orientation: rounding cannot hide a contact.
            if geom::segment_distance2(a, b, c, d) <= touch * touch {
                return Err(format!("{name}: self-intersection at edges {i} and {j}"));
            }
        }
    }
    let area = signed_area(v);
    // Thinner than that on average is a line, whatever the rounding says.
    let perimeter: f64 = edges(v)
        .map(|(a, b)| sub(b, a))
        .map(|[x, y]| x.hypot(y))
        .sum();
    if !area.is_finite() || area.abs() <= touch * perimeter {
        return Err(format!("{name}: expected nonzero finite area"));
    }
    if area < 0. {
        v.reverse();
    }
    Ok(())
}

fn pockets(v: &[Point], l: f64, w: f64) -> Result<Vec<Shape>, String> {
    // Parameterize the CCW perimeter by side number and distance along
    // that side. A corner has one position but satisfies both side tests.
    let mut contacts = Vec::new();
    let mut reached = [false; 4];
    for (i, &[x, y]) in v.iter().enumerate() {
        let sides = [y == 0., x == l, y == w, x == 0.];
        for (seen, hit) in reached.iter_mut().zip(sides) {
            *seen |= hit;
        }
        let pos = if y == 0. {
            x / l
        } else if x == l {
            1. + y / w
        } else if y == w {
            3. - x / l
        } else if x == 0. {
            4. - y / w
        } else {
            continue;
        };
        contacts.push((i, pos));
    }
    for (seen, side) in reached.into_iter().zip(["bottom", "right", "top", "left"]) {
        if !seen {
            return Err(format!("sheet outline must touch the {side} side"));
        }
    }
    let corners = [[0., 0.], [l, 0.], [l, w], [0., w]];
    let mut result = Vec::new();
    // A simple CCW outline visits contacts in perimeter order. Its fabric
    // is on the left, so retrace the intervening arc clockwise on the right.
    for (&(i, start), &(j, end)) in contacts.iter().zip(contacts.iter().cycle().skip(1)) {
        let n = (j + v.len() - i) % v.len();
        let mut chain: Vec<_> = v.iter().copied().cycle().skip(i).take(n + 1).collect();
        let end = if end < start { end + 4. } else { end };
        for k in ((start.floor() as usize + 1)..end.ceil() as usize).rev() {
            chain.push(corners[k % 4]);
        }
        if geom::area(&chain) > 0. {
            result.push(Shape::Polygon(chain));
        }
    }
    Ok(result)
}

// Return the parameter on AB for a unique segment crossing. Collinear
// endpoints are already breakpoints in both sweeps.
pub(crate) fn crossing(a: Point, b: Point, c: Point, d: Point) -> Option<f64> {
    let (ab, cd, ac) = (sub(b, a), sub(d, c), sub(c, a));
    let den = cross(ab, cd);
    if den == 0. {
        return None;
    }
    let t = cross(ac, cd) / den;
    let u = cross(ac, ab) / den;
    ((0. ..=1.).contains(&t) && (0. ..=1.).contains(&u)).then_some(t)
}

#[derive(Clone, Copy)]
struct Edge {
    a: Point,
    b: Point,
    polygon: usize,
}
impl Edge {
    fn y(self, x: f64) -> f64 {
        self.a[1] + (self.b[1] - self.a[1]) * ((x - self.a[0]) / (self.b[0] - self.a[0]))
    }
}

fn sweep(l: f64, w: f64, shapes: &[Shape]) -> f64 {
    let mut lines = Vec::new();
    let mut xs = vec![0., l];
    for (polygon, shape) in shapes.iter().enumerate() {
        let ring: Vec<Point>;
        let v = match shape {
            Shape::Polygon(v) => v,
            Shape::Circle([x, y], r) => {
                // Inscribed: the polygon can only be too small, by at most the
                // sagitta r t^2 / 2 with t = pi / n along the arc inside the
                // rectangle, which is no longer than its perimeter.
                let sagitta = 1e-6 * l.min(w);
                let n = (std::f64::consts::PI * (r / (2. * sagitta)).sqrt()).ceil() as usize;
                // The cap only matters for absurd sizes and keeps the bound safe.
                let n = n.clamp(64, 1 << 15);
                ring = (0..n)
                    .map(|k| {
                        let (s, c) = (std::f64::consts::TAU * k as f64 / n as f64).sin_cos();
                        [x + r * c, y + r * s]
                    })
                    .collect();
                &ring
            }
        };
        for (mut a, mut b) in edges(v) {
            if a[0] > b[0] {
                std::mem::swap(&mut a, &mut b);
            }
            if a[0] == b[0] || b[0] <= 0. || a[0] >= l {
                continue;
            }
            xs.extend([a[0].max(0.), b[0].min(l)]);
            for y in [0., w] {
                if (a[1] > y) != (b[1] > y) {
                    xs.push((a[0] + (b[0] - a[0]) * ((y - a[1]) / (b[1] - a[1]))).clamp(0., l));
                }
            }
            lines.push(Edge { a, b, polygon });
        }
    }
    lines.sort_unstable_by(|a, b| a.a[0].total_cmp(&b.a[0]));
    for (i, e) in lines.iter().enumerate() {
        for f in &lines[i + 1..] {
            if f.a[0] >= e.b[0] {
                break;
            }
            if e.polygon != f.polygon
                && let Some(t) = crossing(e.a, e.b, f.a, f.b)
            {
                xs.push((e.a[0] + t * (e.b[0] - e.a[0])).clamp(0., l));
            }
        }
    }
    xs.sort_unstable_by(f64::total_cmp);
    xs.dedup();
    let mut active: Vec<Edge> = Vec::new();
    let mut next = 0;
    let mut inside = vec![false; shapes.len()];
    let mut events = Vec::new();
    let (mut area, mut correction) = (0., 0.);
    // Between breakpoints the vertical order is fixed, so uncovered
    // height is affine. Integrate at the midpoint and sum with compensation.
    for pair in xs.windows(2) {
        let (left, right) = (pair[0], pair[1]);
        while next < lines.len() && lines[next].a[0] <= left {
            active.push(lines[next]);
            next += 1;
        }
        active.retain(|e| e.b[0] > left);
        events.clear();
        events.extend(
            active
                .iter()
                .map(|e| (e.y(left.midpoint(right)).clamp(0., w), e.polygon)),
        );
        events.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let (mut last, mut height, mut count) = (0., 0., 0usize);
        for &(y, id) in &events {
            if count == 0 {
                height += y - last;
            }
            if inside[id] {
                count -= 1;
            } else {
                count += 1;
            }
            inside[id] = !inside[id];
            last = y;
        }
        debug_assert_eq!(count, 0);
        height += w - last;
        let delta = height * (right - left) - correction;
        let sum = area + delta;
        correction = (sum - area) - delta;
        area = sum;
    }
    area.clamp(0., l * w)
}
