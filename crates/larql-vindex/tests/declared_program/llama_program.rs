//! QLM-VINDEX-003 stage A: a Llama-shaped model in the neutral vocabulary.
//! Rotary positions use `pow`, `sin` and `cos`, in the reference's own types
//! and order; grouped attention is one more index letter. Nothing here names
//! a transformer.

use std::collections::BTreeMap;

use larql_program::ir::{Declaration, Definition, Operand, Stmt};
use serde_json::{json, Value};

use crate::program::{call, cast, define, lit, map, op, s, softmax, sum, total};

/// One deliberate defect. Each must break bit-identity (stage A, gate A3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Defect {
    None,
    KeysOnlyRotated,
    NeighbouringPairs,
    PositionOffByOne,
    FrequenciesInF32,
    WrongGroup,
    MeanSubtracted,
    GateAndUpExchanged,
    SineNegated,
}

pub struct Shape {
    pub vocab: usize,
    pub width: usize,
    pub layers: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head: usize,
    pub inner: usize,
    /// The plan's values, written as they round-trip.
    pub eps: String,
    pub gain_offset: String,
    pub theta: String,
    pub score_scale: String,
}

/// An i64 vector, written out: one constant per element.
fn ivec(out: &str, values: &[usize], body: &mut Vec<Stmt>) {
    let mut names = Vec::new();
    for (i, v) in values.iter().enumerate() {
        let scalar = format!("{out}_{i}");
        let one = format!("{out}_{i}_1");
        body.push(s(&scalar, lit("i64", v), ""));
        body.push(s(&one, json!({ "op": "reshape", "shape": [1] }), &scalar));
        names.push(one);
    }
    body.push(s(out, op("concat"), &names.join(" ")));
}

/// RMS norm: the statistic in f64, the gain (plus its offset) in f32.
fn rms_norm(shape: &Shape, defect: Defect) -> Definition {
    let mut body = vec![
        s("wide", cast("f64"), "x"),
        s("n", lit("f64", shape.width), ""),
        s("eps", lit("f64", &shape.eps), ""),
        s("one", lit("f64", 1), ""),
        s("offset", lit("f32", &shape.gain_offset), ""),
    ];
    let centred = if defect == Defect::MeanSubtracted {
        body.extend([
            s("total", total("sum"), "wide"),
            s("mean", op("div"), "total n"),
            s("d", op("sub"), "wide mean"),
        ]);
        "d"
    } else {
        "wide"
    };
    body.extend([
        s("squares", op("mul"), &format!("{centred} {centred}")),
        s("ss", total("sum"), "squares"),
        s("ms", op("div"), "ss n"),
        s("floored", op("add"), "ms eps"),
        s("root", map("sqrt"), "floored"),
        s("inverse", op("div"), "one root"),
        s("unit", op("mul"), &format!("{centred} inverse")),
        s("narrow", cast("f32"), "unit"),
        s("g", op("add"), "gain offset"),
        s("y", op("mul"), "narrow g"),
    ]);
    define("x gain", body, "y")
}

fn matvec() -> Definition {
    define("x w", vec![s("y", sum("oi,i->o"), "w x")], "y")
}

/// Rotate-half: `x c - x' s` on the first half, `x' s + x c` on the second,
/// with `x'` the other half. Written as `x C + swap(x) S`, which is the
/// same arithmetic: `a - b` is `a + (-b)`, and a sum of two terms does not
/// depend on their order.
fn rotate() -> Definition {
    define(
        "x c s swap",
        vec![
            s("xc", op("mul"), "x c"),
            s("other", json!({ "op": "take", "axis": 1 }), "x swap"),
            s("os", op("mul"), "other s"),
            s("y", op("add"), "xc os"),
        ],
        "y",
    )
}

fn attend(shape: &Shape) -> Definition {
    let group = shape.q_heads / shape.kv_heads;
    define(
        "q keys values",
        vec![
            s(
                "grouped",
                json!({ "op": "reshape", "shape": [shape.kv_heads, group, shape.head] }),
                "q",
            ),
            s("raw", sum("kgd,nkd->kgn"), "grouped keys"),
            s("scale", lit("f32", &shape.score_scale), ""),
            s("scores", op("mul"), "raw scale"),
            s("w", call("softmax", "softmax".into()), "scores"),
            s("heads", sum("kgn,nkd->kgd"), "w values"),
            s(
                "out",
                json!({ "op": "reshape", "shape": [shape.q_heads * shape.head] }),
                "heads",
            ),
        ],
        "out",
    )
}

/// `g (1 / (1 + e^-g)) u`, in the reference's order.
fn silu_gate() -> Definition {
    define(
        "g u",
        vec![
            s("one", lit("f32", 1), ""),
            s("ng", map("neg"), "g"),
            s("e", map("exp"), "ng"),
            s("d", op("add"), "one e"),
            s("sig", op("div"), "one d"),
            s("act", op("mul"), "g sig"),
            s("y", op("mul"), "act u"),
        ],
        "y",
    )
}

/// The rotary tables of this position: `c`, `s` (both of the head's width)
/// and the index that exchanges a head's halves.
fn tables(shape: &Shape, defect: Defect, body: &mut Vec<Stmt>) {
    let half = shape.head / 2;
    let real = if defect == Defect::FrequenciesInF32 {
        "f32"
    } else {
        "f64"
    };
    // `range` takes only a length the program knows, so the indices are written out
    ivec("i", &(0..half).collect::<Vec<_>>(), body);
    body.extend([
        s("half", lit("i64", half), ""),
        s("fi", cast(real), "i"),
        s("minus_two", lit(real, -2), ""),
        s("numerator", op("mul"), "minus_two fi"),
        s("width", lit(real, shape.head), ""),
        s("exponent", op("div"), "numerator width"),
        s("theta", lit(real, &shape.theta), ""),
        s("inv_freq", op("pow"), "theta exponent"),
        s("one_i", lit("i64", 1), ""),
    ]);
    let at = if defect == Defect::PositionOffByOne {
        body.push(s("next", op("add"), "at one_i"));
        "next"
    } else {
        "at"
    };
    body.extend([
        s("position", cast(real), at),
        s("angle", op("mul"), "position inv_freq"),
        s("sine", map("sin"), "angle"),
        s("cosine", map("cos"), "angle"),
        s("s32", cast("f32"), "sine"),
        s("c32", cast("f32"), "cosine"),
        s("minus_s", map("neg"), "s32"),
    ]);
    match defect {
        Defect::NeighbouringPairs => {
            let pairs: Vec<usize> = (0..shape.head).map(|j| j ^ 1).collect();
            let twice: Vec<usize> = (0..shape.head).map(|j| j / 2).collect();
            let signs: Vec<usize> = (0..shape.head)
                .map(|j| if j % 2 == 0 { j / 2 } else { half + j / 2 })
                .collect();
            ivec("swap", &pairs, body);
            ivec("twice", &twice, body);
            ivec("signed", &signs, body);
            body.extend([
                s("c", json!({ "op": "take", "axis": 0 }), "c32 twice"),
                s("both", op("concat"), "minus_s s32"),
                s("s", json!({ "op": "take", "axis": 0 }), "both signed"),
            ]);
        }
        _ => {
            let (first, second) = match defect {
                Defect::SineNegated => ("s32", "minus_s"),
                _ => ("minus_s", "s32"),
            };
            body.extend([
                s("c", op("concat"), "c32 c32"),
                s("s", op("concat"), &format!("{first} {second}")),
                s("upper", op("add"), "i half"),
                s("swap", op("concat"), "upper i"),
            ]);
        }
    }
}

/// Operand names: `embedding`, `head`, `final.gain`, and `LAYER.what`.
pub fn llama(shape: &Shape, defect: Defect) -> Declaration {
    let (width, head) = (shape.width, shape.head);
    let (q_rows, kv_rows) = (shape.q_heads * head, shape.kv_heads * head);
    let mut operands: BTreeMap<String, Operand> = BTreeMap::new();
    let mut operand = |name: String, dims: &[usize]| {
        let declared = Operand {
            dtype: larql_program::ir::DType::F32,
            shape: dims.to_vec(),
        };
        operands.insert(name, declared);
    };
    operand("embedding".into(), &[shape.vocab, width]);
    operand("head".into(), &[shape.vocab, width]);
    operand("final.gain".into(), &[width]);

    let norm = |out: String, x: String, of: String| {
        s(
            &out,
            call("rms_norm", format!("norm_{}", of.replace('.', "_"))),
            &format!("{x} @{of}.gain"),
        )
    };
    let project = |out: String, x: String, of: String| {
        s(
            &out,
            call("matvec", format!("to_{}", of.replace('.', "_"))),
            &format!("{x} @{of}.weight"),
        )
    };
    let rotated = |out: String, x: String| {
        s(
            &out,
            call("rotate", format!("rotate_{out}")),
            &format!("{x} c s swap"),
        )
    };

    let mut regions = serde_json::Map::new();
    let mut body = vec![
        s("key", lit("i64", 0), ""),
        s("value", lit("i64", 1), ""),
        s("h0", json!({ "op": "take", "axis": 0 }), "@embedding token"),
        s("before", json!({ "op": "read", "region": "kv0" }), ""),
        s("at", op("length"), "before"),
    ];
    tables(shape, defect, &mut body);
    if defect == Defect::WrongGroup {
        ivec(
            "crossed",
            &(0..shape.kv_heads).rev().collect::<Vec<_>>(),
            &mut body,
        );
    }

    let mut observe = serde_json::Map::new();
    for l in 0..shape.layers {
        for (name, dims) in [
            ("ln_1.gain", vec![width]),
            ("ln_2.gain", vec![width]),
            ("q.weight", vec![q_rows, width]),
            ("k.weight", vec![kv_rows, width]),
            ("v.weight", vec![kv_rows, width]),
            ("o.weight", vec![width, q_rows]),
            ("gate.weight", vec![shape.inner, width]),
            ("up.weight", vec![shape.inner, width]),
            ("down.weight", vec![width, shape.inner]),
        ] {
            operand(format!("{l}.{name}"), &dims);
        }
        let kv = format!("kv{l}");
        regions.insert(
            kv.clone(),
            json!({ "dtype": "f32", "shape": [2, shape.kv_heads, head], "growth": "append",
                    "init": "empty", "reset": "sequence" }),
        );
        body.push(norm(format!("a{l}"), format!("h{l}"), format!("{l}.ln_1")));
        for p in ["q", "k", "v"] {
            body.push(project(
                format!("{p}{l}"),
                format!("a{l}"),
                format!("{l}.{p}"),
            ));
        }
        let reshape = |dims: Value| json!({ "op": "reshape", "shape": dims });
        body.extend([
            s(
                &format!("qh{l}"),
                reshape(json!([shape.q_heads, head])),
                &format!("q{l}"),
            ),
            s(
                &format!("kh{l}"),
                reshape(json!([shape.kv_heads, head])),
                &format!("k{l}"),
            ),
            s(
                &format!("vh{l}"),
                reshape(json!([1, shape.kv_heads, head])),
                &format!("v{l}"),
            ),
        ]);
        let query = if defect == Defect::KeysOnlyRotated {
            format!("qh{l}")
        } else {
            body.push(rotated(format!("qr{l}"), format!("qh{l}")));
            format!("qr{l}")
        };
        body.push(rotated(format!("kr{l}"), format!("kh{l}")));
        let part = || json!({ "op": "take", "axis": 1 });
        body.extend([
            s(
                &format!("kk{l}"),
                reshape(json!([1, shape.kv_heads, head])),
                &format!("kr{l}"),
            ),
            s(&format!("row{l}"), op("concat"), &format!("kk{l} vh{l}")),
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
        ]);
        let (keys, values) = if defect == Defect::WrongGroup {
            let across = || json!({ "op": "take", "axis": 1 });
            body.extend([
                s(&format!("xk{l}"), across(), &format!("keys{l} crossed")),
                s(&format!("xv{l}"), across(), &format!("values{l} crossed")),
            ]);
            (format!("xk{l}"), format!("xv{l}"))
        } else {
            (format!("keys{l}"), format!("values{l}"))
        };
        let (gate, up) = match defect {
            Defect::GateAndUpExchanged => (format!("up{l}"), format!("gate{l}")),
            _ => (format!("gate{l}"), format!("up{l}")),
        };
        body.extend([
            s(
                &format!("mixed{l}"),
                call("attend", format!("attend_{l}")),
                &format!("{query} {keys} {values}"),
            ),
            project(format!("o{l}"), format!("mixed{l}"), format!("{l}.o")),
            s(&format!("m{l}"), op("add"), &format!("h{l} o{l}")),
            norm(format!("n{l}"), format!("m{l}"), format!("{l}.ln_2")),
            project(format!("gate{l}"), format!("n{l}"), format!("{l}.gate")),
            project(format!("up{l}"), format!("n{l}"), format!("{l}.up")),
            s(
                &format!("inner{l}"),
                call("silu_gate", format!("silu_gate_{l}")),
                &format!("{gate} {up}"),
            ),
            project(format!("down{l}"), format!("inner{l}"), format!("{l}.down")),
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
    body.push(s("logits", sum("vi,i->v"), "@head x"));

    let definitions = BTreeMap::from([
        ("rms_norm", rms_norm(shape, defect)),
        ("matvec", matvec()),
        ("rotate", rotate()),
        ("softmax", softmax()),
        ("attend", attend(shape)),
        ("silu_gate", silu_gate()),
    ]);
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
        "carried": {},
    }))
    .expect("a declaration")
}
