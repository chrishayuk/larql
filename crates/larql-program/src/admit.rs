//! Static admission. Nothing is executed and no payload is read, so a program
//! is admitted or refused without its weights. Declarations are untrusted:
//! every size is computed with checked arithmetic, and nothing declared is
//! ever allocated here.

use std::collections::{BTreeMap, BTreeSet};

use crate::error::{refused, ProgramError, Result};
use crate::identity::{definition_ids, program_id};
use crate::ir::*;
use crate::tensor::parse_spec;

/// What a caller will admit. There is no default: a limit nobody chose is a
/// limit nobody knows about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Elements of any one operand, region row or declared value.
    pub elements: usize,
    /// Statements of all entries with every call expanded.
    pub statements: usize,
    /// Definitions inside definitions.
    pub depth: usize,
}

/// An extent: a number, or named by what decides it at run time.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Dim {
    Known(usize),
    AtRun(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Type {
    pub dtype: DType,
    pub shape: Vec<Dim>,
    /// For a scalar count: the extent it counts.
    pub counts: Option<Dim>,
}

/// What admission learned, for inspection.
#[derive(Clone, Debug, Default)]
pub struct Report {
    /// Operation or `call NAME`, and how often, each definition counted once
    /// per call.
    pub operations: BTreeMap<String, usize>,
    /// `entry:path` to the type of every named value.
    pub values: BTreeMap<String, Type>,
    pub operands_read: BTreeSet<String>,
    /// Every acquired program invoked, by `(program, contract)`: how many
    /// integers it takes and gives.
    pub invocations: BTreeMap<(String, String), (usize, usize)>,
}

/// A program that passed. The only thing the runtime accepts, and there is no
/// other way to make one.
#[derive(Clone, Debug)]
pub struct Admitted {
    declaration: Declaration,
    report: Report,
    definition_ids: BTreeMap<String, String>,
    program_id: String,
}

impl Admitted {
    pub fn declaration(&self) -> &Declaration {
        &self.declaration
    }
    pub fn program(&self) -> &Program {
        &self.declaration.program
    }
    pub fn report(&self) -> &Report {
        &self.report
    }
    /// The content id of each definition, by name.
    pub fn definition_ids(&self) -> &BTreeMap<String, String> {
        &self.definition_ids
    }
    pub fn program_id(&self) -> &str {
        &self.program_id
    }
}

fn typed(dtype: DType, shape: Vec<Dim>) -> Type {
    Type {
        dtype,
        shape,
        counts: None,
    }
}

fn fixed(dtype: DType, shape: &[usize]) -> Type {
    typed(dtype, shape.iter().map(|&n| Dim::Known(n)).collect())
}

fn known(dim: &Dim) -> Result<usize> {
    match dim {
        Dim::Known(n) => Ok(*n),
        Dim::AtRun(what) => refused(format!("an extent known only at run time ({what})")),
    }
}

fn elements(shape: &[usize]) -> Option<usize> {
    shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d))
}

struct Check<'a> {
    declaration: &'a Declaration,
    limits: Limits,
    report: Report,
    statements: usize,
    fresh: usize,
    read: BTreeSet<String>,
    written: BTreeSet<String>,
}

type Scope = BTreeMap<String, Type>;

pub fn admit(declaration: Declaration, limits: Limits) -> Result<Admitted> {
    check_numerics(&declaration.numerics)?;
    // ids first: this is what refuses a cycle, before anything is expanded
    let definition_ids = definition_ids(&declaration.program.definitions)?;
    let mut check = Check {
        declaration: &declaration,
        limits,
        report: Report::default(),
        statements: 0,
        fresh: 0,
        read: BTreeSet::new(),
        written: BTreeSet::new(),
    };
    check.shapes()?;
    check.entry_names()?;
    check.regions()?;
    check.bodies()?;
    check.closure()?;
    let report = check.report;
    let program_id = program_id(&declaration.program);
    Ok(Admitted {
        declaration,
        report,
        definition_ids,
        program_id,
    })
}

fn check_numerics(n: &Numerics) -> Result<()> {
    if n.order != "ascending" {
        return refused(format!("numerics.order {:?} is not defined", n.order));
    }
    match n.tolerance.parse::<f64>() {
        Ok(t) if t.is_finite() && t >= 0.0 => {}
        _ => {
            return refused(format!(
                "numerics.tolerance {:?} is not a bound",
                n.tolerance
            ))
        }
    }
    if n.class == Class::Exact && n.tolerance.parse::<f64>() != Ok(0.0) {
        return refused("numerics.class is exact, but a tolerance is declared");
    }
    Ok(())
}

impl Check<'_> {
    fn bounded(&self, what: &str, shape: &[usize]) -> Result<()> {
        match elements(shape) {
            Some(n) if n <= self.limits.elements => Ok(()),
            _ => Err(ProgramError::Limit(format!(
                "{what} declares shape {shape:?}, more than {} elements",
                self.limits.elements
            ))),
        }
    }

    fn shapes(&self) -> Result<()> {
        for (name, operand) in &self.declaration.operands {
            self.bounded(&format!("operand {name}"), &operand.shape)?;
        }
        for (name, region) in &self.declaration.program.regions {
            self.bounded(&format!("region {name}"), &region.shape)?;
        }
        Ok(())
    }

    fn entry_names(&self) -> Result<()> {
        let entries = &self.declaration.program.entries;
        if !entries.contains_key("step") {
            return refused("no step entry");
        }
        let mut only = BTreeSet::new();
        for (name, entry) in entries {
            let input = entry.input.as_ref().map(|i| (i.only, i.below));
            match (name.as_str(), input) {
                ("begin", None) | ("step", Some((None, _))) => {}
                ("begin" | "step", _) => {
                    return refused(format!(
                        "entry {name}: begin takes no input, step takes any"
                    ))
                }
                (_, Some((Some(x), below))) if x < below && only.insert(x) => {}
                (_, Some((Some(x), _))) => {
                    return refused(format!(
                        "entry {name}: input {x} is out of range or has two entries"
                    ))
                }
                _ => {
                    return refused(format!(
                        "entry {name:?} is not defined: an entry other than begin and step \
                         names the one input it accepts"
                    ))
                }
            }
        }
        Ok(())
    }

    fn regions(&mut self) -> Result<()> {
        for (name, region) in &self.declaration.program.regions {
            if region.reset != "sequence" {
                return refused(format!(
                    "region {name}: reset {:?} is not defined",
                    region.reset
                ));
            }
            if let Some(limit) = region.limit {
                if limit == 0 || region.growth == Growth::Fixed {
                    return refused(format!(
                        "region {name}: a limit is positive and needs a region that grows"
                    ));
                }
                let mut rows = vec![limit];
                rows.extend(&region.shape);
                self.bounded(&format!("region {name} at its limit"), &rows)?;
            }
            match (region.growth, &region.init) {
                (Growth::Append, Init::Empty) | (Growth::Fixed, Init::Zeros) => {}
                (Growth::Fixed, Init::Operand(operand)) => {
                    let Some(o) = self.declaration.operands.get(operand) else {
                        return refused(format!(
                            "region {name}: operand {operand} is not declared"
                        ));
                    };
                    if o.shape != region.shape || o.dtype != region.dtype {
                        return refused(format!(
                            "region {name}: its initial value {operand} has another type"
                        ));
                    }
                    self.report.operands_read.insert(operand.clone());
                }
                _ => {
                    return refused(format!(
                        "region {name}: this initial value does not fit its growth"
                    ))
                }
            }
        }
        Ok(())
    }

    fn bodies(&mut self) -> Result<()> {
        let declaration = self.declaration;
        let mut results: Option<Vec<Type>> = None;
        for (name, entry) in &declaration.program.entries {
            let mut scope = Scope::new();
            if let Some(input) = &entry.input {
                scope.insert(input.name.clone(), typed(DType::I64, vec![]));
            }
            self.block(&entry.body, &mut scope, &format!("{name}:"), 0)?;
            let returned = returns(&entry.returns, &scope, name)?;
            if returned.is_empty() {
                return refused(format!("{name} returns nothing"));
            }
            match &results {
                Some(r) if *r != returned => return refused("the entries return different types"),
                _ => results = Some(returned),
            }
        }
        Ok(())
    }

    fn closure(&self) -> Result<()> {
        let program = &self.declaration.program;
        for (stage, path) in &program.observe {
            if !self.report.values.contains_key(&format!("step:{path}")) {
                return refused(format!("observe {stage}: no value at {path}"));
            }
        }
        for name in program.regions.keys() {
            for (set, verb) in [(&self.read, "read"), (&self.written, "written")] {
                if !set.contains(name) {
                    return refused(format!("region {name} is never {verb}"));
                }
            }
        }
        for name in program.definitions.keys() {
            if !self.report.operations.contains_key(&format!("call {name}")) {
                return refused(format!("definition {name} is never called"));
            }
        }
        let carried = &self.declaration.carried;
        for name in self.declaration.operands.keys() {
            match (
                self.report.operands_read.contains(name),
                carried.get(name).map(|reason| reason.trim()),
            ) {
                (true, None) => {}
                (false, Some(reason)) if !reason.is_empty() => {}
                (true, Some(_)) => {
                    return refused(format!("operand {name} is listed as carried, but is read"))
                }
                (false, Some(_)) => {
                    return refused(format!("operand {name} is carried without a reason"))
                }
                (false, None) => {
                    return refused(format!(
                        "operand {name} is neither read nor listed as carried"
                    ))
                }
            }
        }
        match carried
            .keys()
            .find(|n| !self.declaration.operands.contains_key(*n))
        {
            Some(name) => refused(format!("carried operand {name} is not declared")),
            None => Ok(()),
        }
    }

    fn value(&mut self, scope: &Scope, name: &str, depth: usize) -> Result<Type> {
        let Some(operand) = name.strip_prefix('@') else {
            return match scope.get(name) {
                Some(t) => Ok(t.clone()),
                None => refused(format!("{name} is not defined")),
            };
        };
        if depth > 0 {
            return refused(format!(
                "a definition names operand {operand}; it must be a parameter"
            ));
        }
        let Some(o) = self.declaration.operands.get(operand) else {
            return refused(format!("operand {operand} is not declared"));
        };
        self.report.operands_read.insert(operand.to_string());
        Ok(fixed(o.dtype, &o.shape))
    }

    fn block(&mut self, body: &[Stmt], scope: &mut Scope, path: &str, depth: usize) -> Result<()> {
        let mut labels = BTreeSet::new();
        for (i, stmt) in body.iter().enumerate() {
            self.statements += 1;
            if self.statements > self.limits.statements {
                return Err(ProgramError::Limit(format!(
                    "more than {} statements with every call expanded",
                    self.limits.statements
                )));
            }
            let place = || format!("{path} statement {i} ({})", stmt.op.name());
            let outs = self
                .statement(stmt, scope, path, depth, &mut labels)
                .map_err(|e| if depth_error(&e) { e } else { e.at(&place()) })?;
            if outs.len() != stmt.out.len() {
                return refused(format!(
                    "{}: {} results bound to {} names",
                    place(),
                    outs.len(),
                    stmt.out.len()
                ));
            }
            for (name, t) in stmt.out.iter().zip(outs) {
                if name.is_empty() || name.contains(['@', '/', ':']) {
                    return refused(format!("{}: {name:?} is not a name", place()));
                }
                self.report
                    .values
                    .insert(format!("{path}{name}"), t.clone());
                if scope.insert(name.clone(), t).is_some() {
                    return refused(format!("{}: {name} is defined twice", place()));
                }
            }
        }
        Ok(())
    }

    fn statement(
        &mut self,
        stmt: &Stmt,
        scope: &Scope,
        path: &str,
        depth: usize,
        labels: &mut BTreeSet<String>,
    ) -> Result<Vec<Type>> {
        let args = stmt
            .args
            .iter()
            .map(|n| self.value(scope, n, depth))
            .collect::<Result<Vec<_>>>()?;
        if let Op::Invoke {
            program,
            contract,
            results,
            ..
        } = &stmt.op
        {
            return self.invocation(program, contract, *results, &args, depth);
        }
        let Op::Call { def, label } = &stmt.op else {
            let out = self.operation(&stmt.op, &args, depth)?;
            *self.report.operations.entry(stmt.op.name()).or_default() += 1;
            if let Some(t) = &out {
                // an extent known only at run time is bounded by the run's budget
                if let Ok(shape) = t.shape.iter().map(known).collect::<Result<Vec<_>>>() {
                    self.bounded("the result", &shape)?;
                }
            }
            return Ok(out.into_iter().collect());
        };
        if depth >= self.limits.depth {
            return Err(ProgramError::Limit(format!(
                "definitions nest deeper than {}",
                self.limits.depth
            )));
        }
        let declaration = self.declaration;
        let Some(definition) = declaration.program.definitions.get(def) else {
            return refused(format!("definition {def} is not declared"));
        };
        let label = label.as_deref().unwrap_or(def);
        if label.is_empty() || label.contains(['@', '/', ':']) || !labels.insert(label.to_string())
        {
            return refused(format!("{label:?} is not a name, or labels two calls"));
        }
        if definition.params.len() != args.len() {
            return refused(format!("{def} takes {} inputs", definition.params.len()));
        }
        *self
            .report
            .operations
            .entry(format!("call {def}"))
            .or_default() += 1;
        let mut inner: Scope = definition.params.iter().cloned().zip(args).collect();
        if inner.len() != definition.params.len() {
            return refused(format!("{def} names a parameter twice"));
        }
        self.block(
            &definition.body,
            &mut inner,
            &format!("{path}{label}/"),
            depth + 1,
        )?;
        returns(&definition.returns, &inner, def)
    }

    fn operation(&mut self, op: &Op, a: &[Type], depth: usize) -> Result<Option<Type>> {
        if let Some(arity) = arity(op) {
            if a.len() != arity {
                return refused(format!("{} inputs, not {arity}", a.len()));
            }
        }
        Ok(Some(match op {
            Op::Const { dtype, value } => constant(*dtype, value)?,
            Op::Take { axis } => take(&a[0], &a[1], *axis)?,
            Op::Slice { axis, from, to } => {
                let mut t = a[0].clone();
                let Some(dim) = t.shape.get_mut(*axis) else {
                    return refused("no such axis");
                };
                let n = known(dim)?;
                if from > to || *to > n {
                    return refused(format!("{from}..{to} outside 0..{n}"));
                }
                *dim = Dim::Known(to - from);
                t.counts = None;
                t
            }
            Op::Reshape { shape } => {
                let own = a[0].shape.iter().map(known).collect::<Result<Vec<_>>>()?;
                if elements(&own).is_none() || elements(&own) != elements(shape) {
                    return refused(format!("{own:?} does not fill {shape:?}"));
                }
                fixed(a[0].dtype, shape)
            }
            Op::Contract { spec } => contract(spec, &a[0], &a[1])?,
            Op::Add {} | Op::Sub {} | Op::Mul {} => align(&a[0], &a[1])?,
            Op::Div {} | Op::Max {} | Op::Min {} | Op::Pow {} => {
                real(&a[0])?;
                align(&a[0], &a[1])?
            }
            Op::Map { .. } => {
                real(&a[0])?;
                typed(a[0].dtype, a[0].shape.clone())
            }
            Op::Reduce { keep, .. } => {
                real(&a[0])?;
                let mut t = a[0].clone();
                if t.shape.pop().is_none() {
                    return refused("a scalar has no axis");
                }
                if *keep {
                    t.shape.push(Dim::Known(1));
                }
                t
            }
            Op::Bucket { edges } => {
                integer(&a[0])?;
                if edges.windows(2).any(|w| w[0] >= w[1]) {
                    return refused("the edges do not ascend");
                }
                typed(DType::I64, a[0].shape.clone())
            }
            Op::Select { count, .. } => {
                real(&a[0])?;
                if a[0].shape.len() != 1 || *count == Some(0) {
                    return refused("needs a vector of scores and a positive count");
                }
                self.fresh += 1;
                typed(
                    DType::I64,
                    vec![Dim::AtRun(format!("selected#{}", self.fresh))],
                )
            }
            Op::Concat {} => concat(a)?,
            Op::Group { size, .. } => {
                real(&a[0])?;
                integer(&a[1])?;
                if a[0].shape.len() != 1 || a[0].shape != a[1].shape || *size == 0 {
                    return refused("needs a vector, as many integer keys, and a positive size");
                }
                fixed(a[0].dtype, &[*size])
            }
            Op::Length {} => match a[0].shape.first() {
                Some(d) => Type {
                    dtype: DType::I64,
                    shape: vec![],
                    counts: Some(d.clone()),
                },
                None => return refused("a scalar has no length"),
            },
            Op::Range {} => match &a[0].counts {
                Some(d) => typed(DType::I64, vec![d.clone()]),
                None => return refused("range needs a length"),
            },
            Op::Cast { to } => {
                if a[0].dtype.is_real() && !to.is_real() {
                    return refused("a real cannot become an integer");
                }
                typed(*to, a[0].shape.clone())
            }
            Op::Read { region } => {
                let r = self.region(region, depth)?;
                self.read.insert(region.clone());
                let mut t = fixed(r.dtype, &r.shape);
                if r.growth == Growth::Append {
                    t.shape.insert(0, Dim::AtRun(format!("length of {region}")));
                }
                t
            }
            Op::Write { region } | Op::Append { region } => {
                let r = self.region(region, depth)?;
                let append = matches!(op, Op::Append { .. });
                if (r.growth == Growth::Append) != append {
                    return refused(format!("region {region} does not grow this way"));
                }
                if a[0].dtype != r.dtype || a[0].shape != fixed(r.dtype, &r.shape).shape {
                    return refused(format!("region {region} holds another type"));
                }
                self.written.insert(region.clone());
                return Ok(None);
            }
            Op::Clear { region } => {
                self.region(region, depth)?;
                return Ok(None);
            }
            Op::WriteAt { region, .. } => {
                let r = self.region(region, depth)?;
                if r.growth != Growth::Fixed || r.shape.is_empty() {
                    return refused(format!(
                        "write_at needs a fixed region with rows, not {region}"
                    ));
                }
                if a[0].dtype != DType::I64 || a[0].shape.len() != 1 {
                    return refused("write_at takes its rows as a list of integers");
                }
                let row = fixed(r.dtype, &r.shape[1..]).shape;
                if a[1].dtype != r.dtype
                    || a[1].shape.len() != r.shape.len()
                    || a[1].shape[1..] != row[..]
                {
                    return refused(format!("region {region} holds another type of row"));
                }
                if let (Dim::Known(n), Dim::Known(m)) = (&a[0].shape[0], &a[1].shape[0]) {
                    if n != m {
                        return refused("write_at needs one row of values for each index");
                    }
                }
                self.written.insert(region.clone());
                return Ok(None);
            }
            Op::Call { .. } | Op::Invoke { .. } => return refused("a call is not an operation"),
        }))
    }

    /// `invoke`: in an entry, integer scalars in; `results` integer lists of
    /// a length the run decides (one or none), then the outcome code.
    fn invocation(
        &mut self,
        program: &str,
        contract: &str,
        results: usize,
        args: &[Type],
        depth: usize,
    ) -> Result<Vec<Type>> {
        if depth > 0 {
            return refused("an invocation is made in an entry, not in a definition");
        }
        let hex = |id: &str| {
            id.len() == 64
                && id
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        };
        if !hex(program) || !hex(contract) {
            return refused(
                "an invocation names its program and contract by 64-digit lowercase hex ids",
            );
        }
        if results == 0 {
            return refused("an invocation gives at least one result");
        }
        if args
            .iter()
            .any(|t| t.dtype != DType::I64 || !t.shape.is_empty())
        {
            return refused("an invocation takes integer scalars");
        }
        let key = (program.to_string(), contract.to_string());
        let shape = (args.len(), results);
        if *self.report.invocations.entry(key).or_insert(shape) != shape {
            return refused("one program and contract invoked with two shapes");
        }
        *self.report.operations.entry("invoke".into()).or_default() += 1;
        let mut out = vec![
            Type {
                dtype: DType::I64,
                shape: vec![Dim::AtRun(format!("result of {}", &program[..12]))],
                counts: None,
            };
            results
        ];
        out.push(fixed(DType::I64, &[]));
        Ok(out)
    }

    fn region(&self, name: &str, depth: usize) -> Result<Region> {
        if depth > 0 {
            return refused("definitions are pure: state is read and written in entries");
        }
        match self.declaration.program.regions.get(name) {
            Some(r) => Ok(r.clone()),
            None => refused(format!("region {name} is not declared")),
        }
    }
}

/// A limit reached deep inside is reported once, not once per enclosing call.
fn depth_error(e: &ProgramError) -> bool {
    matches!(e, ProgramError::Limit(_))
}

fn returns(names: &[String], scope: &Scope, of: &str) -> Result<Vec<Type>> {
    names
        .iter()
        .map(|r| match scope.get(r) {
            Some(t) => Ok(t.clone()),
            None => refused(format!("{of} returns {r}, which is not defined")),
        })
        .collect()
}

/// How many inputs an operation takes; `None` for one or more.
fn arity(op: &Op) -> Option<usize> {
    Some(match op {
        Op::Const { .. } | Op::Read { .. } | Op::Clear { .. } => 0,
        Op::Take { .. }
        | Op::Contract { .. }
        | Op::Group { .. }
        | Op::WriteAt { .. }
        | Op::Add {}
        | Op::Sub {}
        | Op::Mul {}
        | Op::Div {}
        | Op::Max {}
        | Op::Min {}
        | Op::Pow {} => 2,
        Op::Concat {} | Op::Call { .. } | Op::Invoke { .. } => return None,
        _ => 1,
    })
}

fn real(t: &Type) -> Result<()> {
    if t.dtype.is_real() {
        return Ok(());
    }
    refused("an integer where a real is needed")
}

fn integer(t: &Type) -> Result<()> {
    if t.dtype == DType::I64 {
        return Ok(());
    }
    refused("a real where an integer is needed")
}

fn same(x: &Type, y: &Type) -> Result<()> {
    if x.dtype == y.dtype {
        return Ok(());
    }
    refused(format!(
        "{:?} and {:?} mixed: a conversion must be written as a cast",
        x.dtype, y.dtype
    ))
}

fn constant(dtype: DType, value: &str) -> Result<Type> {
    let fits = match dtype {
        DType::I64 => value.parse::<i64>().is_ok(),
        DType::F64 => value.parse::<f64>().is_ok_and(f64::is_finite),
        DType::F32 => value.parse::<f32>().is_ok_and(f32::is_finite),
    };
    if !fits {
        return refused(format!("{value:?} is not a {dtype:?}"));
    }
    Ok(typed(dtype, vec![]))
}

fn take(table: &Type, index: &Type, axis: usize) -> Result<Type> {
    integer(index)?;
    if axis >= table.shape.len() {
        return refused(format!("axis {axis} of a rank {} table", table.shape.len()));
    }
    let mut shape = table.shape[..axis].to_vec();
    shape.extend(index.shape.iter().cloned());
    shape.extend(table.shape[axis + 1..].iter().cloned());
    Ok(typed(table.dtype, shape))
}

fn contract(spec: &str, x: &Type, y: &Type) -> Result<Type> {
    real(x)?;
    same(x, y)?;
    let parsed = parse_spec(spec)?;
    let mut extents: BTreeMap<char, Dim> = BTreeMap::new();
    for (letters, t) in parsed.inputs.iter().zip([x, y]) {
        if letters.len() != t.shape.len() {
            return refused(format!("{spec}: a rank {} input", t.shape.len()));
        }
        for (c, d) in letters.iter().zip(&t.shape) {
            if extents.insert(*c, d.clone()).is_some_and(|old| old != *d) {
                return refused(format!("{spec}: {c} has two extents"));
            }
        }
    }
    Ok(typed(
        x.dtype,
        parsed.output.iter().map(|c| extents[c].clone()).collect(),
    ))
}

fn align(x: &Type, y: &Type) -> Result<Type> {
    same(x, y)?;
    let rank = x.shape.len().max(y.shape.len());
    let extent = |t: &Type, i: usize| match (i + t.shape.len()).checked_sub(rank) {
        Some(k) => t.shape[k].clone(),
        None => Dim::Known(1),
    };
    let shape = (0..rank)
        .map(|i| match (extent(x, i), extent(y, i)) {
            (p, q) if p == q => Ok(p),
            (Dim::Known(1), q) => Ok(q),
            (p, Dim::Known(1)) => Ok(p),
            (p, q) => refused(format!("extents {p:?} and {q:?} do not align")),
        })
        .collect::<Result<_>>()?;
    Ok(typed(x.dtype, shape))
}

fn concat(a: &[Type]) -> Result<Type> {
    let Some(first) = a.first() else {
        return refused("no inputs");
    };
    let mut rows = 0usize;
    for t in a {
        same(first, t)?;
        if t.shape.is_empty() || first.shape.is_empty() || t.shape[1..] != first.shape[1..] {
            return refused("shapes differ beyond the first axis");
        }
        rows = match rows.checked_add(known(&t.shape[0])?) {
            Some(n) => n,
            None => return refused("too many rows"),
        };
    }
    let mut t = typed(first.dtype, first.shape.clone());
    t.shape[0] = Dim::Known(rows);
    Ok(t)
}
