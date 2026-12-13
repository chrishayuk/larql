//! The declared form. Unknown fields and operations are refused by the parser.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// The type of every element. There is no default and no implicit conversion:
/// each operand, region and constant states its own, and an operation computes
/// and accumulates in the type of its inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DType {
    F64,
    F32,
    I64,
}

impl DType {
    /// Bytes of one element.
    pub const fn width(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F64 | Self::I64 => 8,
        }
    }

    pub const fn is_real(self) -> bool {
        !matches!(self, Self::I64)
    }
}

/// How well an execution is known to agree with the model's authority. LARQL's
/// four classes; leaving it out reads as [`Class::Unqualified`], never exact.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Class {
    #[default]
    Unqualified,
    Empirical,
    Certified,
    Exact,
}

/// What the types do not say about the numbers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Numerics {
    /// The order of every sum. Only `ascending` is defined.
    pub order: String,
    /// Who is right when two executors differ.
    pub authority: String,
    /// Largest absolute difference from the authority at any observed value,
    /// as a decimal string.
    pub tolerance: String,
    #[serde(default)]
    pub class: Class,
}

/// The type and shape of one operand. Where its bytes live is the container's
/// business.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Operand {
    pub dtype: DType,
    pub shape: Vec<usize>,
}

/// Everything admission needs: a program, its numbers and its operands' types.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Declaration {
    pub program: Program,
    pub numerics: Numerics,
    pub operands: BTreeMap<String, Operand>,
    /// Operands the program does not read, each with the reason it is kept.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub carried: BTreeMap<String, String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Program {
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub regions: BTreeMap<String, Region>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub definitions: BTreeMap<String, Definition>,
    /// `step` takes one input. `begin`, if present, predicts before any input.
    /// Any other entry names the single input it is run for.
    pub entries: BTreeMap<String, Entry>,
    /// Names for inspection, each a path to a value of `step`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub observe: BTreeMap<String, String>,
}

/// State that survives a step.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Region {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub growth: Growth,
    pub init: Init,
    pub reset: String,
    /// The most rows a growing region may hold.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Growth {
    Fixed,
    Append,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Init {
    Zeros,
    Empty,
    Operand(String),
}

/// A named, pure group of operations. The body is the meaning; the name is a
/// label.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Definition {
    pub params: Vec<String>,
    pub body: Vec<Stmt>,
    pub returns: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    pub input: Option<Input>,
    pub body: Vec<Stmt>,
    pub returns: Vec<String>,
}

/// An integer below `below`, or exactly `only`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Input {
    pub name: String,
    pub below: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub only: Option<usize>,
}

/// `let = op(in)`. An input is `@name` for an operand, otherwise a value in
/// scope.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Stmt {
    #[serde(rename = "let", default, skip_serializing_if = "Vec::is_empty")]
    pub out: Vec<String>,
    #[serde(rename = "in", default, skip_serializing_if = "Vec::is_empty")]
    pub args: Vec<String>,
    #[serde(flatten)]
    pub op: Op,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Func {
    Neg,
    Exp,
    Log,
    Square,
    Sqrt,
    Tanh,
    /// Sine and cosine of an angle in radians. A result that is not finite
    /// is refused.
    Sin,
    Cos,
    /// `x` above 20, else `ln(1 + e^x)`. The form is part of the meaning.
    Softplus,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Red {
    Sum,
    Max,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Keep {
    Finite,
    Positive,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Ties {
    LowestIndex,
    HighestIndex,
}

/// What `write_at` does when one row is named more than once.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Conflict {
    /// The rows are written in the order given, so the last one named wins.
    Last,
    /// A row named twice refuses the step.
    Refuse,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "lowercase", deny_unknown_fields)]
pub enum Op {
    /// A literal scalar, as a decimal string, rounded once to its type.
    Const {
        dtype: DType,
        value: String,
    },
    /// Index `axis` of a table by an integer tensor.
    Take {
        axis: usize,
    },
    /// The half-open range `from..to` of `axis`.
    Slice {
        axis: usize,
        from: usize,
        to: usize,
    },
    Reshape {
        shape: Vec<usize>,
    },
    /// Sum of products named by index letters, e.g. `i,ij->j`.
    Contract {
        spec: String,
    },
    Add {},
    Sub {},
    Mul {},
    Div {},
    Max {},
    Min {},
    /// `x` raised to `y`, both real and of one type. A result that is not
    /// finite is refused.
    Pow {},
    Map {
        func: Func,
    },
    /// Over the last axis.
    Reduce {
        func: Red,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        keep: bool,
    },
    /// How many `edges` are strictly below each integer.
    Bucket {
        edges: Vec<i64>,
    },
    /// Indices of the kept scores, highest first. No `count` keeps all.
    Select {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        count: Option<usize>,
        keep: Keep,
        ties: Ties,
    },
    Concat {},
    /// Values gathered by an integer key below `size`: their sum (0 for an
    /// absent key) or maximum (minus infinity).
    Group {
        func: Red,
        size: usize,
    },
    /// Extent of the first axis.
    Length {},
    /// 0, 1, ..., n - 1.
    Range {},
    /// The only change of type. To a real type, rounding to nearest, ties to
    /// even. There is no conversion from a real to an integer.
    Cast {
        to: DType,
    },
    Read {
        region: String,
    },
    Write {
        region: String,
    },
    Append {
        region: String,
    },
    /// The region back to its declared initial value.
    Clear {
        region: String,
    },
    /// Rows of a fixed region replaced, from `(rows, values)`: `rows` holds
    /// integer indices along the region's first axis, and `values` holds one
    /// row for each. Every index is checked before anything changes, so an
    /// index outside the region (or, under `refuse`, a row named twice)
    /// refuses the step and leaves the region as it was. Otherwise the rows
    /// are written in the order given. No rows is no change. Later reads in
    /// the step see the new rows, as after `write`.
    #[serde(rename = "write_at")]
    WriteAt {
        region: String,
        conflict: Conflict,
    },
    Call {
        def: String,
        #[serde(rename = "as", default, skip_serializing_if = "Option::is_none")]
        label: Option<String>,
    },
    /// **Experimental** (QLM-VINDEX-004). An acquired program, named with its
    /// execution contract by id, run by the host (see `capability`). Inputs
    /// are integer scalars. It gives `results` integer lists, each of one
    /// element on success and none otherwise, then the outcome code. Only
    /// in entries.
    Invoke {
        program: String,
        contract: String,
        results: usize,
        refusal: OnRefusal,
    },
}

/// What a refused invocation does to the step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OnRefusal {
    /// The results are empty and the code says why; the step goes on.
    Empty,
    /// The step is refused, and the state is what it was before.
    Abort,
}

impl Op {
    /// The operation's name as written, with its function: `map.exp`.
    pub fn name(&self) -> String {
        let value = serde_json::to_value(self).unwrap_or_default();
        let field = |k: &str| value.get(k).and_then(|v| v.as_str());
        let name = field("op").unwrap_or("?");
        match field("func") {
            Some(func) => format!("{name}.{func}"),
            None => name.to_string(),
        }
    }
}
