pub use crate::types::Rot;
use crate::{
    Instance, PieceType, Solution,
    geom::{Point, rotate},
};
use serde::{Deserialize, Deserializer};
use serde_json::value::RawValue;
use std::{collections::HashSet, fmt::Write, fs, path::Path};

#[derive(Deserialize)]
struct Input<'a> {
    #[serde(rename = "L")]
    l: f64,
    #[serde(rename = "W")]
    w: f64,
    #[serde(borrow)]
    pieces: Vec<Piece<'a>>,
}

#[derive(Deserialize)]
struct Piece<'a> {
    id: String,
    quantity: u32,
    vertices: Option<Vec<Point>>,
    // Accept 50 and 50.0 alike; the statement does not promise integers.
    radius: Option<f64>,
    #[serde(default, borrow, deserialize_with = "limit_field")]
    rotation: Option<&'a RawValue>,
    #[serde(default, borrow, deserialize_with = "limit_field")]
    angles: Option<&'a RawValue>,
}

// Defer numeric conversion until we have the id, including for overflow (1e999).
// A present null must also pass the same checks as any other supplied value.
fn limit_field<'de, D: Deserializer<'de>>(d: D) -> Result<Option<&'de RawValue>, D::Error> {
    <&RawValue>::deserialize(d).map(Some)
}

impl Piece<'_> {
    fn limit(&self) -> Result<Rot, String> {
        // A plain serde struct also accepts a positional array. An untagged
        // struct variant requires the named fields in a JSON object.
        #[derive(Deserialize)]
        #[serde(untagged, expecting = "a rotation object with numeric min and max")]
        enum Rotation {
            Range { min: f64, max: f64 },
        }
        match (self.rotation, self.angles) {
            (None, None) => Ok(Rot::Free),
            (Some(_), Some(_)) => Err(format!(
                "{}: specify only one of rotation or angles",
                self.id
            )),
            (Some(raw), None) => {
                let Rotation::Range { min, max } = serde_json::from_str(raw.get())
                    .map_err(|e| format!("{}: rotation: {e}", self.id))?;
                if !min.is_finite() || !max.is_finite() || min > max {
                    return Err(format!("{}: expected finite rotation min <= max", self.id));
                }
                Ok(if max - min >= 360. {
                    Rot::Free
                } else {
                    Rot::Range { min, max }
                })
            }
            (None, Some(raw)) => {
                let angles: Vec<f64> = serde_json::from_str(raw.get())
                    .map_err(|e| format!("{}: angles: {e}", self.id))?;
                if angles.is_empty() || !angles.iter().all(|a| a.is_finite()) {
                    return Err(format!("{}: expected non-empty finite angles", self.id));
                }
                Ok(Rot::List(angles))
            }
        }
    }
}

pub fn read_instance(path: impl AsRef<Path>) -> Result<Instance, String> {
    let path = path.as_ref();
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    parse_instance(&text).map_err(|e| format!("{}: {e}", path.display()))
}

pub fn parse_instance(text: &str) -> Result<Instance, String> {
    let input: Input = serde_json::from_str(text).map_err(|e| format!("input JSON: {e}"))?;
    let positive = |x: f64| x.is_finite() && x > 0.;
    if !positive(input.l) || !positive(input.w) || input.pieces.is_empty() {
        return Err("expected positive dimensions and at least one piece type".into());
    }
    let mut ids = HashSet::new();
    let mut types = Vec::new();
    for p in input.pieces {
        if !ids.insert(p.id.clone()) || p.quantity == 0 {
            return Err(format!("{}: duplicate id or zero quantity", p.id));
        }
        let rot = p.limit()?;
        let (verts, radius) = match (p.vertices, p.radius) {
            (Some(v), None) if (3..=2048).contains(&v.len()) && crate::geom::area(&v) > 0. => {
                (v, None)
            }
            (None, Some(r)) if positive(r) => (vec![], Some(r)),
            _ => {
                return Err(format!(
                    "{}: expected one positive-area polygon or positive radius",
                    p.id
                ));
            }
        };
        types.push(PieceType {
            id: p.id,
            qty: p.quantity,
            verts,
            radius,
            rot,
        });
    }
    Ok(Instance::new(input.l, input.w, 1., types))
}

/// Only this boundary converts solver poses to submitted coordinates.
pub fn emit(inst: &Instance, sol: &Solution) -> String {
    let mut out = String::from("{\"placements\":[");
    for (i, p) in sol.placements.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let t = &inst.types()[p.type_idx];
        // Serializing a string and formatting into String are infallible.
        let id = serde_json::to_string(&t.id).expect("string serialization");
        let _ = write!(out, "{{\"set_id\":{},\"piece_id\":{id},", p.set_id);
        if t.radius.is_some() {
            let _ = write!(out, "\"center\":[{:.10},{:.10}]", p.tx, p.ty);
        } else {
            out.push_str("\"vertices\":[");
            let rot = p.theta.sin_cos();
            for (j, &v) in t.verts.iter().enumerate() {
                if j > 0 {
                    out.push(',');
                }
                let [x, y] = rotate(v, rot);
                let _ = write!(out, "[{:.10},{:.10}]", x + p.tx, y + p.ty);
            }
            out.push(']');
        }
        out.push('}');
    }
    out.push_str("]}");
    out
}
