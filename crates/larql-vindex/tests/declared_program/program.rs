//! GPT-2 in the neutral vocabulary. Every type change is written down: the
//! reference computes in f32 and normalises in f64, so this says so.

use std::collections::BTreeMap;

use larql_program::ir::{Declaration, Definition, Operand, Stmt};
use serde_json::{json, Value};

/// One deliberate defect. Each must break bit-identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Defect {
    None,
    KeyAndValueExchanged,
    PositionOffByOne,
    NormBiasDropped,
    NormInF32,
    ScoreScaleRemoved,
    OneSumDescending,
}

pub struct Shape {
    pub vocab: usize,
    pub positions: usize,
    pub width: usize,
    pub layers: usize,
    pub heads: usize,
    pub inner: usize,
    pub eps: String,
    pub score_scale: String,
}

/// `out`, `args`: names separated by spaces.
pub(crate) fn s(out: &str, op: Value, args: &str) -> Stmt {
    let words = |t: &str| t.split_whitespace().map(String::from).collect::<Vec<_>>();
    let mut v = op;
    v["let"] = json!(words(out));
    v["in"] = json!(words(args));
    serde_json::from_value(v).expect("a statement")
}

pub(crate) fn op(name: &str) -> Value {
    json!({ "op": name })
}

pub(crate) fn lit(dtype: &str, value: impl ToString) -> Value {
    json!({ "op": "const", "dtype": dtype, "value": value.to_string() })
}

pub(crate) fn map(func: &str) -> Value {
    json!({ "op": "map", "func": func })
}

pub(crate) fn total(func: &str) -> Value {
    json!({ "op": "reduce", "func": func, "keep": true })
}

pub(crate) fn cast(to: &str) -> Value {
    json!({ "op": "cast", "to": to })
}

pub(crate) fn sum(spec: &str) -> Value {
    json!({ "op": "contract", "spec": spec })
}

pub(crate) fn call(def: &str, label: String) -> Value {
    json!({ "op": "call", "def": def, "as": label })
}

pub(crate) fn define(params: &str, body: Vec<Stmt>, returns: &str) -> Definition {
    let words = |t: &str| t.split_whitespace().map(String::from).collect::<Vec<_>>();
    Definition {
        params: words(params),
        body,
        returns: words(returns),
    }
}

/// LayerNorm: statistics in `wide`, gain and bias in f32.
fn layer_norm(shape: &Shape, defect: Defect) -> Definition {
    let wide = match defect {
        Defect::NormInF32 => "f32",
        _ => "f64",
    };
    let mut body = vec![
        s("wide", cast(wide), "x"),
        s("n", lit(wide, shape.width), ""),
        s("eps", lit(wide, &shape.eps), ""),
        s("one", lit(wide, 1), ""),
        s("total", total("sum"), "wide"),
        s("mean", op("div"), "total n"),
        s("d", op("sub"), "wide mean"),
        s("dd", op("mul"), "d d"),
        s("squares", total("sum"), "dd"),
        s("variance", op("div"), "squares n"),
        s("floored", op("add"), "variance eps"),
        s("sd", map("sqrt"), "floored"),
        s("inverse", op("div"), "one sd"),
        s("unit", op("mul"), "d inverse"),
        s("narrow", cast("f32"), "unit"),
        s("scaled", op("mul"), "narrow gain"),
    ];
    if defect == Defect::NormBiasDropped {
        return define("x gain", body, "scaled");
    }
    body.push(s("y", op("add"), "scaled bias"));
    define("x gain bias", body, "y")
}

fn project() -> Definition {
    define(
        "x w b",
        vec![
            s("product", sum("oi,i->o"), "w x"),
            s("y", op("add"), "product b"),
        ],
        "y",
    )
}

/// The same projection with its sum taken from the last term to the first.
fn project_descending() -> Definition {
    let along = |axis: usize| json!({ "op": "take", "axis": axis });
    define(
        "x w b",
        vec![
            s("n", op("length"), "x"),
            s("up", op("range"), "n"),
            s("one", lit("i64", 1), ""),
            s("last", op("sub"), "n one"),
            s("down", op("sub"), "last up"),
            s("xr", along(0), "x down"),
            s("wr", along(1), "w down"),
            s("product", sum("oi,i->o"), "wr xr"),
            s("y", op("add"), "product b"),
        ],
        "y",
    )
}

pub(crate) fn softmax() -> Definition {
    define(
        "v",
        vec![
            s("top", total("max"), "v"),
            s("d", op("sub"), "v top"),
            s("e", map("exp"), "d"),
            s("z", total("sum"), "e"),
            s("w", op("div"), "e z"),
        ],
        "w",
    )
}

fn attend(shape: &Shape, defect: Defect) -> Definition {
    let mut body = vec![s("raw", sum("nhd,hd->hn"), "keys q")];
    let scores = if defect == Defect::ScoreScaleRemoved {
        "raw"
    } else {
        body.push(s("scale", lit("f32", &shape.score_scale), ""));
        body.push(s("scores", op("mul"), "raw scale"));
        "scores"
    };
    body.extend([
        s("w", call("softmax", "softmax".into()), scores),
        s("heads", sum("hn,nhd->hd"), "w values"),
        s(
            "out",
            json!({ "op": "reshape", "shape": [shape.width] }),
            "heads",
        ),
    ]);
    define("q keys values", body, "out")
}

/// `0.5 x (1 + tanh(c (x + k x x x)))`, grouped as the reference groups it.
fn gelu() -> Definition {
    define(
        "x",
        vec![
            s("half", lit("f32", "0.5"), ""),
            s("one", lit("f32", "1"), ""),
            s("k", lit("f32", "0.044715"), ""),
            s("c", lit("f32", "0.7978846"), ""),
            s("k1", op("mul"), "k x"),
            s("k2", op("mul"), "k1 x"),
            s("k3", op("mul"), "k2 x"),
            s("inner", op("add"), "x k3"),
            s("scaled", op("mul"), "c inner"),
            s("t", map("tanh"), "scaled"),
            s("t1", op("add"), "one t"),
            s("hx", op("mul"), "half x"),
            s("y", op("mul"), "hx t1"),
        ],
        "y",
    )
}

/// Operand names are `embedding`, `positions`, `final.gain`, and `LAYER.what`.
pub fn gpt2(shape: &Shape, defect: Defect) -> Declaration {
    let (width, heads) = (shape.width, shape.heads);
    let head = width / heads;
    let mut operands: BTreeMap<String, Operand> = BTreeMap::new();
    let mut operand = |name: String, dims: &[usize]| {
        let declared = Operand {
            dtype: larql_program::ir::DType::F32,
            shape: dims.to_vec(),
        };
        operands.insert(name, declared);
    };
    operand("embedding".into(), &[shape.vocab, width]);
    operand("positions".into(), &[shape.positions, width]);
    operand("final.gain".into(), &[width]);
    operand("final.bias".into(), &[width]);

    let norm = |out: String, x: String, of: String| {
        let args = match defect {
            Defect::NormBiasDropped => format!("{x} @{of}.gain"),
            _ => format!("{x} @{of}.gain @{of}.bias"),
        };
        s(
            &out,
            call("layer_norm", format!("norm:{of}").replace(':', "_")),
            &args,
        )
    };
    let affine = |out: String, x: String, of: String, def: &str| {
        s(
            &out,
            call(def, format!("to_{of}")),
            &format!("{x} @{of}.weight @{of}.bias"),
        )
    };

    let mut regions = serde_json::Map::new();
    let mut body = vec![
        s("key", lit("i64", 0), ""),
        s("value", lit("i64", 1), ""),
        s(
            "token_row",
            json!({ "op": "take", "axis": 0 }),
            "@embedding token",
        ),
        s("before", json!({ "op": "read", "region": "kv0" }), ""),
        s("at", op("length"), "before"),
    ];
    let at = if defect == Defect::PositionOffByOne {
        body.push(s("next", op("add"), "at value"));
        "next"
    } else {
        "at"
    };
    body.push(s(
        "position_row",
        json!({ "op": "take", "axis": 0 }),
        &format!("@positions {at}"),
    ));
    body.push(s("h0", op("add"), "token_row position_row"));

    let mut observe = serde_json::Map::new();
    for l in 0..shape.layers {
        for (name, dims) in [
            ("ln_1.gain", vec![width]),
            ("ln_1.bias", vec![width]),
            ("ln_2.gain", vec![width]),
            ("ln_2.bias", vec![width]),
            ("q.weight", vec![width, width]),
            ("q.bias", vec![width]),
            ("k.weight", vec![width, width]),
            ("k.bias", vec![width]),
            ("v.weight", vec![width, width]),
            ("v.bias", vec![width]),
            ("o.weight", vec![width, width]),
            ("o.bias", vec![width]),
            ("up.weight", vec![shape.inner, width]),
            ("up.bias", vec![shape.inner]),
            ("down.weight", vec![width, shape.inner]),
            ("down.bias", vec![width]),
        ] {
            operand(format!("{l}.{name}"), &dims);
        }
        // one region: a key and its value are one row, so their counts cannot differ
        let kv = format!("kv{l}");
        regions.insert(
            kv.clone(),
            json!({ "dtype": "f32", "shape": [2, heads, head], "growth": "append",
                    "init": "empty", "reset": "sequence", "limit": shape.positions }),
        );
        body.push(norm(format!("a{l}"), format!("h{l}"), format!("{l}.ln_1")));
        for p in ["q", "k", "v"] {
            body.push(affine(
                format!("{p}{l}"),
                format!("a{l}"),
                format!("{l}.{p}"),
                "project",
            ));
            let dims = match p {
                "q" => json!([heads, head]),
                _ => json!([1, heads, head]),
            };
            body.push(s(
                &format!("{p}h{l}"),
                json!({ "op": "reshape", "shape": dims }),
                &format!("{p}{l}"),
            ));
        }
        let (first, second) = match defect {
            Defect::KeyAndValueExchanged => ("vh", "kh"),
            _ => ("kh", "vh"),
        };
        let part = || json!({ "op": "take", "axis": 1 });
        body.extend([
            s(
                &format!("row{l}"),
                op("concat"),
                &format!("{first}{l} {second}{l}"),
            ),
            s(
                "",
                json!({ "op": "append", "region": kv }),
                &format!("row{l}"),
            ),
            s(
                &format!("all{l}"),
                json!({ "op": "read", "region": kv }),
                "",
            ),
            s(&format!("keys{l}"), part(), &format!("all{l} key")),
            s(&format!("values{l}"), part(), &format!("all{l} value")),
            s(
                &format!("mixed{l}"),
                call("attend", format!("attend_{l}")),
                &format!("qh{l} keys{l} values{l}"),
            ),
            affine(
                format!("o{l}"),
                format!("mixed{l}"),
                format!("{l}.o"),
                "project",
            ),
            s(&format!("m{l}"), op("add"), &format!("h{l} o{l}")),
            norm(format!("n{l}"), format!("m{l}"), format!("{l}.ln_2")),
            affine(
                format!("up{l}"),
                format!("n{l}"),
                format!("{l}.up"),
                if defect == Defect::OneSumDescending && l == 0 {
                    "project_descending"
                } else {
                    "project"
                },
            ),
            s(
                &format!("g{l}"),
                call("gelu", format!("gelu_{l}")),
                &format!("up{l}"),
            ),
            affine(
                format!("down{l}"),
                format!("g{l}"),
                format!("{l}.down"),
                "project",
            ),
            s(&format!("h{}", l + 1), op("add"), &format!("m{l} down{l}")),
        ]);
        observe.insert(format!("{l}.after_attention"), json!(format!("m{l}")));
        observe.insert(format!("{l}.after_layer"), json!(format!("h{}", l + 1)));
    }
    body.push(norm(
        "x".into(),
        format!("h{}", shape.layers),
        "final".into(),
    ));
    body.push(s("logits", sum("vi,i->v"), "@embedding x"));

    let mut definitions = BTreeMap::from([
        ("layer_norm", layer_norm(shape, defect)),
        ("project", project()),
        ("softmax", softmax()),
        ("attend", attend(shape, defect)),
        ("gelu", gelu()),
    ]);
    if defect == Defect::OneSumDescending {
        definitions.insert("project_descending", project_descending());
    }
    let carried: BTreeMap<String, String> = operands
        .keys()
        .filter(|k| defect == Defect::NormBiasDropped && (k.contains("ln_") || k.contains("final")))
        .filter(|k| k.ends_with(".bias"))
        .map(|k| (k.clone(), "dropped on purpose by this control".into()))
        .collect();
    serde_json::from_value(json!({
        "program": {
            "regions": regions,
            "definitions": definitions,
            "entries": { "step": {
                "input": { "name": "token", "below": shape.vocab },
                "body": body,
                "returns": ["logits"],
            }},
            "observe": observe,
        },
        "numerics": {
            "order": "ascending",
            "authority": "larql reference backend, stepped",
            "tolerance": "0",
            "class": "exact",
        },
        "operands": operands,
        "carried": carried,
    }))
    .expect("a declaration")
}
