//! The reference runtime: one statement at a time, with no knowledge of any
//! model. It is meant to be read and trusted, not to be fast.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

mod invoke;

use crate::admit::{Admitted, Dim};
use crate::capability::{CallBudget, Capabilities, InvocationRecord};
use crate::error::{outcome, refused, step, Cause, ProgramError, Result};
use crate::ir::{Conflict, Growth, Init, Op, Region, Stmt};
use crate::kernel::{Kernels, Ran};
use crate::tensor::{self, size, Data, Tensor, Value};

/// What one step may cost. The caller chooses; there is no default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
    /// Elements produced and products summed by interpreted operations, and
    /// rows copied to grow a region. Counted before they are spent.
    pub work_per_step: usize,
}

/// Replace a named value at one step (a counterfactual).
#[derive(Clone, Debug)]
pub struct Override {
    pub step: usize,
    /// A path as in `observe`: `x`, or `label/x` inside a call.
    pub path: String,
    pub value: Value,
}

pub type State = BTreeMap<String, Value>;

/// What one `write_at` did, refused or not. No values are recorded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WriteRecord {
    pub region: String,
    pub policy: Conflict,
    /// Indices given, duplicates included.
    pub named: usize,
    /// Distinct rows addressed.
    pub distinct: usize,
    /// Distinct rows whose stored bits differ after the write. Zero when refused.
    pub changed: usize,
    /// Rows × row size, charged to the step's budget. Zero when refused
    /// before the charge.
    pub logical_cost: usize,
    /// Elements physically copied to keep the state before the step (the
    /// whole region, the first time a step changes it). Never charged.
    pub copied: usize,
    /// The contract's name for why it refused (`outside domain`,
    /// `named twice`, `exhausted`), or `None` if it wrote.
    pub refused: Option<&'static str>,
}

pub struct Machine<'a> {
    admitted: &'a Admitted,
    operands: BTreeMap<String, Value>,
    kernels: &'a Kernels,
    budget: Budget,
    regions: State,
    step: usize,
    /// The entry being run.
    entry: &'a str,
    left: usize,
    pub overrides: Vec<Override>,
    /// How many overrides took effect since the last reset.
    pub fired: usize,
    observed: BTreeMap<String, Value>,
    /// `definition name -> how it ran -> calls`, since construction.
    ran: BTreeMap<String, BTreeMap<Ran, usize>>,
    /// The `write_at`s of the last step fed, in order.
    writes: Vec<WriteRecord>,
    /// The host for `invoke`, its budget, and what is left of it.
    host: Option<&'a dyn Capabilities>,
    call_budget: Option<CallBudget>,
    step_calls_left: u64,
    session_calls_left: u64,
    /// The invocations of the last step fed, in order.
    invocations: Vec<InvocationRecord>,
}

type Scope = HashMap<String, Value>;

impl<'a> Machine<'a> {
    /// Bind operands to an admitted program. Every operand the program reads
    /// must be given, in its declared type and shape.
    pub fn new(
        admitted: &'a Admitted,
        operands: BTreeMap<String, Value>,
        kernels: &'a Kernels,
        budget: Budget,
    ) -> Result<Self> {
        for name in &admitted.report().operands_read {
            let declared = &admitted.declaration().operands[name];
            match operands.get(name) {
                Some(v) if v.dtype() == declared.dtype && v.shape == declared.shape => {}
                Some(v) => {
                    return refused(format!(
                        "operand {name} is {:?} {:?}, not the declared {:?} {:?}",
                        v.dtype(),
                        v.shape,
                        declared.dtype,
                        declared.shape
                    ))
                }
                None => return refused(format!("operand {name} is missing")),
            }
        }
        let mut machine = Self {
            admitted,
            operands,
            kernels,
            budget,
            regions: State::new(),
            step: 0,
            entry: "",
            left: 0,
            overrides: Vec::new(),
            fired: 0,
            observed: BTreeMap::new(),
            ran: BTreeMap::new(),
            writes: Vec::new(),
            host: None,
            call_budget: None,
            step_calls_left: 0,
            session_calls_left: 0,
            invocations: Vec::new(),
        };
        machine.reset()?;
        Ok(machine)
    }

    /// Back to the start of a sequence.
    pub fn reset(&mut self) -> Result<()> {
        let regions = &self.admitted.program().regions;
        self.regions = regions
            .iter()
            .map(|(name, r)| Ok((name.clone(), self.initial(r)?)))
            .collect::<Result<_>>()?;
        self.step = 0;
        self.fired = 0;
        self.observed.clear();
        self.writes.clear();
        self.invocations.clear();
        if let Some(b) = self.call_budget {
            self.session_calls_left = b.steps_per_session;
        }
        Ok(())
    }

    /// Predictions made since the reset.
    pub fn steps(&self) -> usize {
        self.step
    }
    /// Every region, for saving.
    pub fn state(&self) -> &State {
        &self.regions
    }
    /// Values of the last step, by the names `observe` gives them.
    pub fn observed(&self) -> &BTreeMap<String, Value> {
        &self.observed
    }
    /// Which definitions ran on which kernel, and why not.
    pub fn ran(&self) -> &BTreeMap<String, BTreeMap<Ran, usize>> {
        &self.ran
    }
    pub fn admitted(&self) -> &Admitted {
        self.admitted
    }
    /// The `write_at`s of the last step fed, in order, the refused one
    /// included. If that step was refused, none of them took effect.
    pub fn writes(&self) -> &[WriteRecord] {
        &self.writes
    }

    /// Continue from saved regions. They must be this program's, in type.
    pub fn restore(&mut self, state: State, steps: usize) -> Result<()> {
        let regions = &self.admitted.program().regions;
        if !state.keys().eq(regions.keys()) {
            return refused("a continuation with other regions");
        }
        for (name, r) in regions {
            let v = &state[name];
            let row = match r.growth {
                Growth::Fixed => &v.shape[..],
                Growth::Append => v.shape.get(1..).unwrap_or(&[]),
            };
            let rows = v.shape.first().copied().unwrap_or(0);
            let grows = r.growth == Growth::Append;
            if v.dtype() != r.dtype
                || row != r.shape
                || (grows && v.shape.is_empty())
                || (grows && r.limit.is_some_and(|l| rows > l))
            {
                return refused(format!("region {name} holds another type, or too much"));
            }
        }
        self.regions = state;
        self.step = steps;
        self.observed.clear();
        Ok(())
    }

    /// The next prediction: `begin` with no input, the entry that names this
    /// input if there is one, else `step`.
    ///
    /// If it fails, the regions and the step count are what they were.
    pub fn feed(&mut self, input: Option<usize>) -> Result<Vec<Value>> {
        let entries = &self.admitted.program().entries;
        let (name, entry) = match input {
            None => match entries.get_key_value("begin") {
                Some(e) => e,
                None => return step("this program predicts nothing before an input"),
            },
            Some(x) => {
                let names = |i: &crate::ir::Input| i.only == Some(x);
                match entries
                    .iter()
                    .find(|(_, e)| e.input.as_ref().is_some_and(names))
                {
                    Some(e) => e,
                    None => match entries.get_key_value("step") {
                        Some(e) => e,
                        None => return step("no step entry"),
                    },
                }
            }
        };
        let mut scope = Scope::new();
        if let (Some(declared), Some(x)) = (&entry.input, input) {
            if x >= declared.below {
                return step(format!("input {x} is not below {}", declared.below));
            }
            let x = i64::try_from(x).map_err(|_| ProgramError::Step("input too large".into()))?;
            scope.insert(declared.name.clone(), Arc::new(Tensor::i64s(&[], vec![x])?));
        }
        if self.host.is_none() && !self.admitted.report().invocations.is_empty() {
            return refused("this program invokes acquired programs and no host is bound");
        }
        let before = self.regions.clone();
        let fired = self.fired;
        self.entry = name;
        self.left = self.budget.work_per_step;
        self.observed.clear();
        self.writes.clear();
        self.invocations.clear();
        self.step_calls_left = self.call_budget.map_or(0, |b| b.steps_per_step);
        match self.block(&entry.body, &mut scope, "") {
            Ok(()) => {
                self.step += 1;
                Ok(entry.returns.iter().map(|r| scope[r].clone()).collect())
            }
            Err(e) => {
                self.regions = before;
                self.fired = fired;
                self.observed.clear();
                Err(e.at(&format!("{name}, step {}", self.step)))
            }
        }
    }

    fn initial(&self, r: &Region) -> Result<Value> {
        Ok(match &r.init {
            Init::Operand(name) => self.operands[name].clone(),
            Init::Zeros => Arc::new(Tensor::new(
                r.shape.clone(),
                match r.dtype {
                    crate::ir::DType::F64 => Data::F64(vec![0.0; size(&r.shape)]),
                    crate::ir::DType::F32 => Data::F32(vec![0.0; size(&r.shape)]),
                    crate::ir::DType::I64 => Data::I64(vec![0; size(&r.shape)]),
                },
            )?),
            Init::Empty => {
                let mut shape = vec![0];
                shape.extend(&r.shape);
                Arc::new(Tensor::new(
                    shape,
                    match r.dtype {
                        crate::ir::DType::F64 => Data::F64(vec![]),
                        crate::ir::DType::F32 => Data::F32(vec![]),
                        crate::ir::DType::I64 => Data::I64(vec![]),
                    },
                )?)
            }
        })
    }

    fn spend(&mut self, work: usize) -> Result<()> {
        match self.left.checked_sub(work) {
            Some(left) => {
                self.left = left;
                Ok(())
            }
            None => Err(ProgramError::Limit(format!(
                "the step needs more than its budget of {}",
                self.budget.work_per_step
            ))),
        }
    }

    fn block(&mut self, body: &'a [Stmt], scope: &mut Scope, path: &str) -> Result<()> {
        for stmt in body {
            let args: Vec<Value> = stmt
                .args
                .iter()
                .map(|n| match n.strip_prefix('@') {
                    Some(operand) => self.operands[operand].clone(),
                    None => scope[n].clone(),
                })
                .collect();
            let outs = match &stmt.op {
                Op::Call { def, label } => {
                    let label = label.as_deref().unwrap_or(def);
                    self.call(def, args, &format!("{path}{label}/"))?
                }
                Op::Read { region } => vec![self.regions[region].clone()],
                Op::Invoke {
                    program,
                    contract,
                    results,
                    refusal,
                } => {
                    let here = format!("{path}{}", stmt.out.first().map_or("", |s| s.as_str()));
                    self.invoke(program, contract, *results, *refusal, &args, &here)
                        .map_err(|e| e.at(&format!("{path}invoke")))?
                }
                Op::Write { .. } | Op::Append { .. } | Op::Clear { .. } | Op::WriteAt { .. } => {
                    self.change(&stmt.op, &args)
                        .map_err(|e| e.at(&format!("{path}{}", stmt.op.name())))?;
                    vec![]
                }
                op => {
                    let place = |e: ProgramError| e.at(&format!("{path}{}", stmt.out.join(",")));
                    let work = work(op, &args).map_err(place)?;
                    self.spend(work).map_err(place)?;
                    vec![Arc::new(evaluate(op, &args).map_err(place)?)]
                }
            };
            for (name, value) in stmt.out.iter().zip(outs) {
                let value = self.named(&format!("{path}{name}"), value)?;
                scope.insert(name.clone(), value);
            }
        }
        Ok(())
    }

    /// A value gets its name: replaced if a counterfactual says so, kept if
    /// it is observed.
    fn named(&mut self, path: &str, mut value: Value) -> Result<Value> {
        let here = |o: &&Override| o.step == self.step && o.path == path;
        if let Some(o) = self.overrides.iter().find(here) {
            // an extent fixed by the program stays; one that only the run
            // decides, such as how many candidates were kept, may change
            let declared = &self.admitted.report().values[&format!("{}:{path}", self.entry)];
            let fits = o.value.shape.len() == declared.shape.len()
                && declared
                    .shape
                    .iter()
                    .zip(&o.value.shape)
                    .all(|(d, n)| match d {
                        Dim::Known(k) => k == n,
                        Dim::AtRun(_) => true,
                    });
            if o.value.dtype() != declared.dtype || !fits {
                return step(format!("the override of {path} has another type or shape"));
            }
            value = o.value.clone();
            self.fired += 1;
        }
        for (stage, at) in &self.admitted.program().observe {
            if at == path {
                self.observed.insert(stage.clone(), value.clone());
            }
        }
        Ok(value)
    }

    fn call(&mut self, name: &str, args: Vec<Value>, path: &str) -> Result<Vec<Value>> {
        let admitted = self.admitted;
        let definition = &admitted.program().definitions[name];
        let (kernel, mut ran) = self.kernels.choose(&admitted.definition_ids()[name], &args);
        // a value looked at or replaced inside the body needs the body
        let inside = admitted
            .program()
            .observe
            .values()
            .any(|p| p.starts_with(path))
            || self
                .overrides
                .iter()
                .any(|o| o.step == self.step && o.path.starts_with(path));
        let kernel = kernel.filter(|_| !inside);
        if inside {
            ran = Ran::Interpreted("a value inside it is named".into());
        }
        let count = self.ran.entry(name.to_string()).or_default();
        *count.entry(ran).or_default() += 1;
        if let Some(kernel) = kernel {
            let out = kernel
                .run(&args)
                .map_err(|e| e.at(&format!("{path} on {}", kernel.name())))?;
            if out.len() != definition.returns.len() {
                return step(format!(
                    "{path}: {} gave {} results",
                    kernel.name(),
                    out.len()
                ));
            }
            return Ok(out);
        }
        let mut scope: Scope = definition.params.iter().cloned().zip(args).collect();
        self.block(&definition.body, &mut scope, path)?;
        Ok(definition
            .returns
            .iter()
            .map(|r| scope[r].clone())
            .collect())
    }

    fn change(&mut self, op: &Op, args: &[Value]) -> Result<()> {
        let program = self.admitted.program();
        if let Op::WriteAt { region, conflict } = op {
            return self.write_at(region, *conflict, args);
        }
        match (op, args.first()) {
            (Op::Clear { region }, _) => {
                let initial = self.initial(&program.regions[region])?;
                self.regions.insert(region.clone(), initial);
            }
            (Op::Write { region }, Some(v)) => {
                self.regions.insert(region.clone(), v.clone());
            }
            (Op::Append { region }, Some(v)) => {
                let rows = self.regions[region].shape[0];
                if program.regions[region].limit.is_some_and(|l| rows >= l) {
                    return Err(ProgramError::Limit(format!(
                        "region {region} holds its limit of {rows} rows"
                    )));
                }
                // the state before the step is still held, so growing copies
                self.spend(self.regions[region].len() + v.len())?;
                if let Some(held) = self.regions.get_mut(region) {
                    let grown = Arc::make_mut(held);
                    tensor::append(grown, v)?;
                    grown.shape[0] += 1;
                }
            }
            _ => return step("a state operation without its value"),
        }
        Ok(())
    }
}

impl Machine<'_> {
    /// `write_at`: everything is checked, then the rows are written in the
    /// order given. The record is kept whether it writes or refuses.
    fn write_at(&mut self, region: &str, conflict: Conflict, args: &[Value]) -> Result<()> {
        let [rows, values] = args else {
            return step("write_at takes rows and values");
        };
        let index = rows.as_i64()?;
        let mut record = WriteRecord {
            region: region.to_string(),
            policy: conflict,
            named: index.len(),
            distinct: 0,
            changed: 0,
            logical_cost: 0,
            copied: 0,
            refused: None,
        };
        let result = self.checked_write(region, conflict, index, values, &mut record);
        if let Err(e) = &result {
            record.refused = e.cause();
        }
        self.writes.push(record);
        result
    }

    fn checked_write(
        &mut self,
        region: &str,
        conflict: Conflict,
        index: &[i64],
        values: &Value,
        record: &mut WriteRecord,
    ) -> Result<()> {
        let (n, held_len, row_shape) = {
            let held = &self.regions[region];
            (held.shape[0], held.len(), held.shape[1..].to_vec())
        };
        if values.shape.first() != Some(&index.len()) || values.shape[1..] != row_shape[..] {
            return outcome(
                Cause::OutsideDomain,
                format!(
                    "write_at: {} indices for values of shape {:?}",
                    index.len(),
                    values.shape
                ),
            );
        }
        let mut at = Vec::with_capacity(index.len());
        for &k in index {
            let Some(k) = usize::try_from(k).ok().filter(|&k| k < n) else {
                return outcome(
                    Cause::OutsideDomain,
                    format!("write_at: row {k} outside 0..{n} of region {region}"),
                );
            };
            at.push(k);
        }
        let mut distinct = at.clone();
        distinct.sort_unstable();
        distinct.dedup();
        record.distinct = distinct.len();
        if conflict == Conflict::Refuse && distinct.len() < at.len() {
            let mut seen = std::collections::HashSet::new();
            let twice = at.iter().find(|k| !seen.insert(**k)).copied().unwrap_or(0);
            return outcome(
                Cause::NamedTwice,
                format!("write_at: row {twice} of region {region} named twice"),
            );
        }
        if at.is_empty() {
            return Ok(());
        }
        // logical cost: rows × row size, whatever the copying below does
        self.spend(values.len())?;
        record.logical_cost = values.len();
        if let Some(held) = self.regions.get_mut(region) {
            if Arc::strong_count(held) > 1 || Arc::weak_count(held) > 0 {
                // the state before the step is still held, so the first change copies it
                record.copied = held_len;
            }
            let before: Vec<Vec<u64>> = distinct
                .iter()
                .map(|&k| tensor::row_bits(held, k))
                .collect();
            let to = Arc::make_mut(held);
            tensor::write_rows(to, &at, values)?;
            record.changed = distinct
                .iter()
                .zip(&before)
                .filter(|(&k, old)| tensor::row_bits(to, k) != **old)
                .count();
        }
        Ok(())
    }
}

/// What an operation will cost, from shapes alone.
fn work(op: &Op, a: &[Value]) -> Result<usize> {
    let product = |s: &[usize]| s.iter().fold(1usize, |n, &d| n.saturating_mul(d));
    Ok(match op {
        Op::Contract { spec } => tensor::contract_work(&a[0].shape, &a[1].shape, spec)?,
        Op::Take { axis } => {
            let mut shape = a[0].shape.clone();
            match shape.get_mut(*axis) {
                Some(d) => *d = a[1].len(),
                None => return step("no such axis"),
            }
            product(&shape)
        }
        Op::Add {}
        | Op::Sub {}
        | Op::Mul {}
        | Op::Div {}
        | Op::Max {}
        | Op::Min {}
        | Op::Pow {} => product(&tensor::broadcast(&a[0].shape, &a[1].shape)?),
        Op::Group { size, .. } => a[0].len().saturating_add(*size),
        Op::Range {} => usize::try_from(a[0].integer()?).unwrap_or(0),
        Op::Const { .. } | Op::Length {} => 1,
        _ => a.iter().fold(0usize, |n, t| n.saturating_add(t.len())),
    })
}

fn evaluate(op: &Op, a: &[Value]) -> Result<Tensor> {
    match op {
        Op::Const { dtype, value } => tensor::constant(*dtype, value),
        Op::Take { axis } => tensor::take(&a[0], &a[1], *axis),
        Op::Slice { axis, from, to } => tensor::slice(&a[0], *axis, *from, *to),
        Op::Reshape { shape } => Tensor::new(shape.clone(), a[0].data.clone()),
        Op::Contract { spec } => tensor::contract(&a[0], &a[1], spec),
        Op::Add {}
        | Op::Sub {}
        | Op::Mul {}
        | Op::Div {}
        | Op::Max {}
        | Op::Min {}
        | Op::Pow {} => tensor::arithmetic(&a[0], &a[1], op),
        Op::Map { func } => tensor::map(&a[0], *func),
        Op::Reduce { func, keep } => tensor::reduce(&a[0], *func, *keep),
        Op::Bucket { edges } => tensor::bucket(&a[0], edges),
        Op::Select { count, keep, ties } => tensor::select(&a[0], *count, *keep, *ties),
        Op::Concat {} => tensor::concat(a),
        Op::Group { func, size } => tensor::group(&a[0], &a[1], *func, *size),
        Op::Length {} => match a[0].shape.first() {
            Some(&n) => Tensor::i64s(&[], vec![n as i64]),
            None => step("a scalar has no length"),
        },
        Op::Range {} => {
            let n = a[0].integer()?.max(0);
            Tensor::i64s(&[n as usize], (0..n).collect())
        }
        Op::Cast { to } => tensor::cast(&a[0], *to),
        Op::Read { .. }
        | Op::Write { .. }
        | Op::Append { .. }
        | Op::Clear { .. }
        | Op::WriteAt { .. }
        | Op::Call { .. }
        | Op::Invoke { .. } => step("not a pure operation"),
    }
}
