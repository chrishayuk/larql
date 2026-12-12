//! A container described from its own declarations. No operand is read.

use std::collections::BTreeMap;

use larql_program::ir::{Growth, Init, Numerics, Operand};
use serde::Serialize;

use super::ProgramContainer;

#[derive(Clone, Debug, Serialize)]
pub struct ProgramInspection {
    pub form: String,
    pub model: String,
    pub model_id: String,
    pub program_id: String,
    /// The digest of the graph was required and matched. Always true here:
    /// this form does not open without it.
    pub graph_covered: bool,
    pub source: serde_json::Value,
    pub numerics: Numerics,
    pub operands: BTreeMap<String, Operand>,
    pub carried: BTreeMap<String, String>,
    pub regions: BTreeMap<String, RegionFacts>,
    pub definitions: BTreeMap<String, DefinitionFacts>,
    pub entries: BTreeMap<String, EntryFacts>,
    /// Names a caller may observe or intervene on, and the value each names.
    pub stages: BTreeMap<String, String>,
    /// How often each operation runs in the program, calls expanded.
    pub operations: BTreeMap<String, usize>,
    pub vocabulary: Option<usize>,
}

#[derive(Clone, Debug, Serialize)]
pub struct RegionFacts {
    pub dtype: larql_program::ir::DType,
    pub shape: Vec<usize>,
    pub growth: Growth,
    pub init: Init,
    pub limit: Option<usize>,
}

#[derive(Clone, Debug, Serialize)]
pub struct DefinitionFacts {
    /// Covers everything the definition calls.
    pub id: String,
    pub inputs: usize,
    pub results: usize,
    pub statements: usize,
    pub calls: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct EntryFacts {
    pub input: Option<String>,
    pub statements: usize,
}

impl ProgramContainer {
    pub fn inspect(&self) -> ProgramInspection {
        let admitted = self.admitted();
        let declaration = admitted.declaration();
        let program = &declaration.program;
        let operations = &admitted.report().operations;
        ProgramInspection {
            form: self.index().form.clone(),
            model: self.index().model.clone(),
            model_id: self.model_id().to_string(),
            program_id: admitted.program_id().to_string(),
            graph_covered: true,
            source: self.graph().component().source.clone(),
            numerics: declaration.numerics.clone(),
            operands: declaration.operands.clone(),
            carried: declaration.carried.clone(),
            regions: program
                .regions
                .iter()
                .map(|(name, r)| {
                    let facts = RegionFacts {
                        dtype: r.dtype,
                        shape: r.shape.clone(),
                        growth: r.growth,
                        init: r.init.clone(),
                        limit: r.limit,
                    };
                    (name.clone(), facts)
                })
                .collect(),
            definitions: program
                .definitions
                .iter()
                .map(|(name, d)| {
                    let facts = DefinitionFacts {
                        id: admitted.definition_ids()[name].clone(),
                        inputs: d.params.len(),
                        results: d.returns.len(),
                        statements: d.body.len(),
                        calls: operations[&format!("call {name}")],
                    };
                    (name.clone(), facts)
                })
                .collect(),
            entries: program
                .entries
                .iter()
                .map(|(name, e)| {
                    let input = e.input.as_ref().map(|i| match i.only {
                        Some(x) => format!("{} = {x}", i.name),
                        None => format!("{} below {}", i.name, i.below),
                    });
                    let statements = e.body.len();
                    (name.clone(), EntryFacts { input, statements })
                })
                .collect(),
            stages: program.observe.clone(),
            operations: operations.clone(),
            vocabulary: self.index().vocabulary.as_ref().map(|v| v.size),
        }
    }
}
