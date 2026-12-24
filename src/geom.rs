pub type Point = [f64; 2];

fn sub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1]]
}
fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}
fn cross(a: Point, b: Point) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}
fn norm2(p: Point) -> f64 {
    dot(p, p)
}
pub fn rotate([x, y]: Point, (sin, cos): (f64, f64)) -> Point {
    [x * cos - y * sin, x * sin + y * cos]
}

pub fn edges(v: &[Point]) -> impl Iterator<Item = (Point, Point)> + '_ {
    v.iter().copied().zip(v.iter().copied().cycle().skip(1))
}
pub fn area(v: &[Point]) -> f64 {
    edges(v)
        .map(|(a, b)| cross(sub(a, v[0]), sub(b, v[0])))
        .sum::<f64>()
        .abs()
        * 0.5
}

#[derive(Clone, Copy, Debug)]
pub struct Bounds {
    pub lo: Point,
    pub hi: Point,
}
impl Bounds {
    pub fn of(points: impl IntoIterator<Item = Point>) -> Self {
        let mut b = Self {
            lo: [f64::INFINITY; 2],
            hi: [f64::NEG_INFINITY; 2],
        };
        for p in points {
            for (i, x) in p.into_iter().enumerate() {
                b.lo[i] = b.lo[i].min(x);
                b.hi[i] = b.hi[i].max(x);
            }
        }
        b
    }
    pub fn size(self) -> Point {
        sub(self.hi, self.lo)
    }
    pub fn distance2(self, b: Self) -> f64 {
        let axis = |i: usize| (self.lo[i] - b.hi[i]).max(b.lo[i] - self.hi[i]).max(0.);
        norm2([axis(0), axis(1)])
    }
}

pub fn convex_hull(points: &[Point]) -> Vec<Point> {
    let mut pts = points.to_vec();
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    fn chain(points: impl Iterator<Item = Point>) -> Vec<Point> {
        let mut h = Vec::new();
        for c in points {
            while h.len() >= 2 {
                let a = h[h.len() - 2];
                let b = h[h.len() - 1];
                if cross(sub(b, a), sub(c, a)) > 0. {
                    break;
                }
                h.pop();
            }
            h.push(c);
        }
        h.pop();
        h
    }
    let mut hull = chain(pts.iter().copied());
    hull.extend(chain(pts.iter().rev().copied()));
    hull
}

pub struct Fit {
    pub theta: f64,
    pub fitted: Vec<Point>,
    pub deviation: f64,
}
pub fn fit(p: &[Point], q: &[Point]) -> Option<Fit> {
    if p.is_empty() || p.len() != q.len() {
        return None;
    }
    let mean = |v: &[Point]| {
        let n = v.len() as f64;
        [
            v.iter().map(|x| x[0]).sum::<f64>() / n,
            v.iter().map(|x| x[1]).sum::<f64>() / n,
        ]
    };
    let (pm, qm) = (mean(p), mean(q));
    let (mut re, mut im) = (0., 0.);
    for (&a, &b) in p.iter().zip(q) {
        let (u, v) = (sub(a, pm), sub(b, qm));
        re += dot(u, v);
        im += cross(u, v);
    }
    let theta = im.atan2(re);
    let rot = theta.sin_cos();
    let fitted: Vec<_> = p
        .iter()
        .map(|&a| {
            let [x, y] = rotate(sub(a, pm), rot);
            [qm[0] + x, qm[1] + y]
        })
        .collect();
    let deviation = fitted
        .iter()
        .zip(q)
        .map(|(&a, &b)| norm2(sub(a, b)))
        .fold(0., f64::max)
        .sqrt();
    Some(Fit {
        theta,
        fitted,
        deviation,
    })
}

fn point_segment2(p: Point, a: Point, b: Point) -> f64 {
    let d = sub(b, a);
    let v = sub(p, a);
    let length2 = norm2(d);
    if length2 == 0. {
        return norm2(v);
    }
    let t = (dot(v, d) / length2).clamp(0., 1.);
    norm2([v[0] - t * d[0], v[1] - t * d[1]])
}

pub fn contains(poly: &[Point], p: Point) -> bool {
    let mut inside = false;
    for (a, b) in edges(poly) {
        let side = cross(sub(b, a), sub(p, a));
        if side == 0. && dot(sub(p, a), sub(p, b)) <= 0. {
            return true;
        }
        if (a[1] > p[1]) != (b[1] > p[1]) && (side > 0.) == (b[1] > a[1]) {
            inside = !inside;
        }
    }
    inside
}

fn segment_distance2(a: Point, b: Point, c: Point, d: Point) -> f64 {
    let straddles = |x, y, u, v| {
        let dir = sub(y, x);
        let s = cross(dir, sub(u, x));
        let t = cross(dir, sub(v, x));
        (s < 0. && t > 0.) || (s > 0. && t < 0.)
    };
    if straddles(a, b, c, d) && straddles(c, d, a, b) {
        return 0.;
    }
    point_segment2(a, c, d)
        .min(point_segment2(b, c, d))
        .min(point_segment2(c, a, b))
        .min(point_segment2(d, a, b))
}

pub fn polygon_distance(p: &[Point], q: &[Point]) -> f64 {
    if contains(p, q[0]) || contains(q, p[0]) {
        return 0.;
    }
    let mut best = f64::INFINITY;
    for (a, b) in edges(p) {
        let ab = Bounds::of([a, b]);
        for (c, d) in edges(q) {
            if ab.distance2(Bounds::of([c, d])) >= best {
                continue;
            }
            best = best.min(segment_distance2(a, b, c, d));
            if best == 0. {
                return 0.;
            }
        }
    }
    best.sqrt()
}

pub fn circle_polygon_distance(c: Point, r: f64, p: &[Point]) -> f64 {
    if contains(p, c) {
        return 0.;
    }
    let d2 = edges(p)
        .map(|(a, b)| point_segment2(c, a, b))
        .fold(f64::INFINITY, f64::min);
    (d2.sqrt() - r).max(0.)
}
pub fn circle_distance(a: Point, r: f64, b: Point, s: f64) -> f64 {
    (norm2(sub(a, b)).sqrt() - r - s).max(0.)
}
