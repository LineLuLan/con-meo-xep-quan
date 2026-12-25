pub use crate::types::Rot;
use crate::{
    Instance, PieceType, Solution,
    geom::{Point, rotate},
    sheet::Shape,
};
use serde::{Deserialize, Deserializer};
use serde_json::value::RawValue;
use std::{
    collections::{HashMap, HashSet},
    fmt::Write,
    fs,
    path::Path,
};

#[derive(Deserialize)]
struct Input<'a> {
    #[serde(rename = "L")]
    l: f64,
    #[serde(rename = "W")]
    w: f64,
    #[serde(borrow)]
    pieces: Vec<Piece<'a>>,
    #[serde(default, borrow, deserialize_with = "limit_field")]
    sheet: Option<&'a RawValue>,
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
        #[serde(
            untagged,
            deny_unknown_fields,
            expecting = "a rotation object with only numeric min and max"
        )]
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

// Raw fields distinguish omission from an explicit null. Require named
// JSON objects since serde also accepts positional arrays for structs.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Fabric<'a> {
    #[serde(default, borrow, deserialize_with = "limit_field")]
    outline: Option<&'a RawValue>,
    #[serde(default, borrow)]
    holes: Vec<&'a RawValue>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Hole<'a> {
    #[serde(default, borrow, deserialize_with = "limit_field")]
    vertices: Option<&'a RawValue>,
    #[serde(default, borrow, deserialize_with = "limit_field")]
    center: Option<&'a RawValue>,
    #[serde(default, borrow, deserialize_with = "limit_field")]
    radius: Option<&'a RawValue>,
}

fn sheet_object<'a, T: Deserialize<'a>>(raw: &'a RawValue, name: &str) -> Result<T, String> {
    if !raw.get().starts_with('{') {
        return Err(format!("{name}: expected an object"));
    }
    serde_json::from_str(raw.get()).map_err(|e| format!("{name}: {e}"))
}

fn parse_sheet(inst: Instance, raw: &RawValue) -> Result<Instance, String> {
    let sheet: Fabric = sheet_object(raw, "sheet")?;
    let outline = sheet
        .outline
        .map(|v| serde_json::from_str(v.get()))
        .transpose()
        .map_err(|e| format!("sheet outline: {e}"))?;
    let mut holes = Vec::new();
    for (i, raw) in sheet.holes.into_iter().enumerate() {
        let name = format!("sheet hole {i}");
        let h: Hole = sheet_object(raw, &name)?;
        holes.push(match (h.vertices, h.center, h.radius) {
            (Some(v), None, None) => Shape::Polygon(
                serde_json::from_str(v.get()).map_err(|e| format!("{name} vertices: {e}"))?,
            ),
            (None, Some(c), Some(r)) => Shape::Circle(
                serde_json::from_str(c.get()).map_err(|e| format!("{name} center: {e}"))?,
                serde_json::from_str(r.get()).map_err(|e| format!("{name} radius: {e}"))?,
            ),
            _ => {
                return Err(format!(
                    "{name}: specify either vertices or center and radius"
                ));
            }
        });
    }
    inst.with_sheet(outline, holes)
}

pub fn read_instance(path: impl AsRef<Path>) -> Result<Instance, String> {
    let path = path.as_ref();
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    parse_instance(&text).map_err(|e| format!("{}: {e}", path.display()))
}

/// Names of the fields that the reader skips, at the top level and in pieces.
/// Raw values stay unread. A positional array has no names to report.
pub fn unknown_fields(text: &str) -> Vec<String> {
    type Fields<'a> = HashMap<String, &'a RawValue>;
    let top: Fields = serde_json::from_str(text).unwrap_or_default();
    let pieces: Vec<&RawValue> = top
        .get("pieces")
        .and_then(|raw| serde_json::from_str(raw.get()).ok())
        .unwrap_or_default();
    let mut names: Vec<_> = pieces
        .iter()
        .filter_map(|raw| serde_json::from_str::<Fields>(raw.get()).ok())
        .flat_map(HashMap::into_keys)
        .filter(|n| {
            !["id", "quantity", "vertices", "radius", "rotation", "angles"].contains(&n.as_str())
        })
        .collect();
    names
        .extend((top.into_keys()).filter(|n| !["L", "W", "pieces", "sheet"].contains(&n.as_str())));
    names.sort();
    names.dedup();
    names
}

/// A rotation limit under another name would be skipped and the layout would
/// break the rules. Refuse the plain cases and name every other skipped field.
fn check_unknown_fields(text: &str) -> Result<(), String> {
    if !text.trim_start().starts_with('{') {
        return Err("input JSON: expected an object".into());
    }
    let names = unknown_fields(text);
    let turns = |name: &&String| {
        let mut name = name.to_lowercase();
        for shape in ["rectangle", "triangle", "quadrangle"] {
            name = name.replace(shape, "");
        }
        name.starts_with("rot")
            || ["rotat", "angle", "theta", "orient", "grain", "direction"]
                .iter()
                .any(|word| name.contains(word))
    };
    if let Some(name) = names.iter().find(turns) {
        return Err(format!(
            "unknown rotation field {name:?}: give each piece \"rotation\" (min, max) or \"angles\" (list)"
        ));
    }
    if !names.is_empty() {
        eprintln!(
            "warning: input fields without effect: {}",
            names
                .iter()
                .map(|n| format!("{n:?}"))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    Ok(())
}

pub fn parse_instance(text: &str) -> Result<Instance, String> {
    let input: Input = serde_json::from_str(text).map_err(|e| format!("input JSON: {e}"))?;
    check_unknown_fields(text)?;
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
    let inst = Instance::new(input.l, input.w, 1., types);
    match input.sheet {
        Some(raw) => parse_sheet(inst, raw),
        None => Ok(inst),
    }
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
