use crate::{
    Sheet,
    geom::{Point, area},
    sheet::Shape,
};
use std::f64::consts::TAU;

/// Input limits use degrees. Poses and the fitting tolerance use radians.
#[derive(Debug, Clone, Default, PartialEq)]
pub enum Rot {
    #[default]
    Free,
    Range {
        min: f64,
        max: f64,
    },
    List(Vec<f64>),
}

impl Rot {
    pub fn allows(&self, theta_rad: f64) -> bool {
        self.snap(theta_rad).is_some()
    }

    /// Return a legal angle in radians. Snap tolerance-only matches before
    /// rounding so a hint at the edge cannot drift outside the limit.
    pub(crate) fn snap(&self, theta_rad: f64) -> Option<f64> {
        const EPS: f64 = 1e-4;
        let radians = |deg: f64| (deg % 360.).to_radians();
        let offset = |deg: f64| (theta_rad - radians(deg)).rem_euclid(TAU);
        match self {
            Self::Free => Some(theta_rad),
            Self::Range { min, max } => {
                let d = offset(*min);
                let span = (max - min).to_radians();
                if d <= span {
                    Some(theta_rad)
                } else if d <= span + EPS {
                    Some(radians(*max))
                } else if TAU - d <= EPS {
                    Some(radians(*min))
                } else {
                    None
                }
            }
            // Entries can sit closer together than EPS. The nearest one wins.
            Self::List(angles) => angles
                .iter()
                .map(|&a| {
                    let d = offset(a);
                    (d.min(TAU - d), a)
                })
                .filter(|&(gap, _)| gap <= EPS)
                .min_by(|x, y| x.0.total_cmp(&y.0))
                .map(|(_, a)| radians(a)),
        }
    }
}

#[derive(Debug, Clone)]
pub struct PieceType {
    pub id: String,
    pub qty: u32,
    pub verts: Vec<[f64; 2]>,
    pub radius: Option<f64>,
    pub rot: Rot,
}

#[derive(Debug, Clone)]
pub struct Instance {
    pub l: f64,
    pub w: f64,
    pub gap: f64,
    types: Vec<PieceType>,
    limited: bool,
    sheet: Option<Sheet>,
}
impl Instance {
    pub fn new(l: f64, w: f64, gap: f64, types: Vec<PieceType>) -> Self {
        let limited = Self::scan_limits(&types);
        Self {
            l,
            w,
            gap,
            types,
            limited,
            sheet: None,
        }
    }

    pub fn sheet(&self) -> Option<&Sheet> {
        self.sheet.as_ref()
    }

    /// Build pockets and measure the union against this instance's dimensions.
    pub fn with_sheet(
        mut self,
        outline: Option<Vec<Point>>,
        holes: Vec<Shape>,
    ) -> Result<Self, String> {
        self.sheet = if outline.is_none() && holes.is_empty() {
            None
        } else {
            Some(Sheet::new(self.l, self.w, outline, holes)?)
        };
        Ok(self)
    }

    pub fn usable_area(&self) -> f64 {
        self.sheet().map_or(self.l * self.w, |s| {
            // l and w are public: refuse geometry cached for another size.
            assert_eq!(
                s.size(),
                [self.l, self.w],
                "sheet built for other dimensions"
            );
            s.usable_area()
        })
    }

    pub fn require_rectangle(&self) -> Result<(), String> {
        if self.sheet.is_some() {
            return Err("sheet outline and holes are not supported here yet".into());
        }
        Ok(())
    }

    // Keep the cached flag in sync by exposing only a shared slice.
    pub fn types(&self) -> &[PieceType] {
        &self.types
    }

    fn scan_limits(types: &[PieceType]) -> bool {
        types
            .iter()
            .any(|t| t.radius.is_none() && t.rot != Rot::Free)
    }

    /// Change a piece's rotation limit and refresh the instance-wide flag.
    pub fn set_rotation(&mut self, type_idx: usize, rot: Rot) {
        self.types[type_idx].rot = rot;
        self.limited = Self::scan_limits(self.types());
    }

    pub fn has_limits(&self) -> bool {
        debug_assert_eq!(
            self.limited,
            Self::scan_limits(self.types()),
            "stale rotation limit flag"
        );
        self.limited
    }

    pub(crate) fn allows_poses(&self, poses: &[Placement]) -> bool {
        !self.has_limits()
            || poses.iter().all(|p| {
                self.types()
                    .get(p.type_idx)
                    .is_some_and(|t| t.radius.is_some() || t.rot.allows(p.theta))
            })
    }

    pub fn set_area(&self) -> f64 {
        self.types()
            .iter()
            .map(|p| {
                let a = p
                    .radius
                    .map_or_else(|| area(&p.verts), |r| std::f64::consts::PI * r * r);
                f64::from(p.qty) * a
            })
            .sum()
    }
    pub fn n_max(&self) -> usize {
        // The sweep over a sheet can round a few ulps low. The slack keeps this
        // an upper bound; sweep_rounding_stays_inside_the_slack measures it.
        let area = self.usable_area();
        let slack = if self.sheet.is_some() && area > 0. {
            1e-9 * self.l * self.w
        } else {
            0.
        };
        ((area + slack) / self.set_area()).floor() as usize
    }
}

#[derive(Debug, Clone)]
pub struct Placement {
    pub type_idx: usize,
    pub set_id: u32,
    pub theta: f64,
    pub tx: f64,
    pub ty: f64,
}
#[derive(Debug, Clone, Default)]
pub struct Solution {
    pub placements: Vec<Placement>,
}

#[test]
fn changing_a_limit_updates_validation() {
    use crate::validate::{Mode, Violation, validate};

    let mut inst = crate::io::parse_instance(
        r#"{"L":20,"W":20,"pieces":[{"id":"p","quantity":1,"vertices":[[0,0],[5,0],[0,3]]}]}"#,
    )
    .unwrap();
    let layout = r#"{"placements":[{"set_id":1,"piece_id":"p","vertices":[[1,1],[6,1],[1,4]]}]}"#;
    assert!(!inst.has_limits());
    assert_eq!(validate(&inst, layout, Mode::Strict).unwrap().n_valid, 1);

    inst.set_rotation(0, Rot::List(vec![90.]));
    assert!(inst.has_limits());
    for mode in [Mode::Strict, Mode::Checker] {
        let report = validate(&inst, layout, mode).unwrap();
        assert_eq!(report.n_valid, 0);
        assert!(report.violations[&1].contains(&Violation::Rotation));
    }

    inst.set_rotation(0, Rot::Free);
    assert!(!inst.has_limits());
    assert_eq!(validate(&inst, layout, Mode::Strict).unwrap().n_valid, 1);
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "stale rotation limit flag")]
fn stale_limit_flag_is_detected() {
    let mut inst = Instance::new(20., 20., 1., vec![]);
    inst.limited = true;
    inst.has_limits();
}

#[test]
fn rotation_wraps_with_radian_tolerance() {
    let r = Rot::Range { min: -5., max: 5. };
    for d in [355_f64, 3., -5., 365.] {
        assert!(r.allows(d.to_radians()));
    }
    assert!(!r.allows(10_f64.to_radians()));
    let list = Rot::List(vec![355., 5.]);
    for limit in [r, list] {
        for d in [-5_f64, 5.] {
            let edge = d.to_radians();
            assert!(limit.allows(edge + d.signum() * 0.00009));
            assert!(!limit.allows(edge + d.signum() * 0.00011));
        }
    }
}
