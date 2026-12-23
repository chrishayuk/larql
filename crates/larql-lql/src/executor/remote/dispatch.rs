//! Which statements a remote session forwards, and which of their clauses the
//! server's endpoints can express. A clause no endpoint takes is refused by
//! name: dropped, the server would answer a different statement.

use crate::ast::{ExplainMode, InsertMode, SelectSource, Statement, WalkMode};
use crate::error::LqlError;
use crate::executor::clause_refusal::{refuse_clauses, ON_REMOTE};
use crate::executor::Session;

impl Session {
    /// Execute a statement against a remote backend.
    pub(crate) fn execute_remote(&mut self, stmt: &Statement) -> Result<Vec<String>, LqlError> {
        match stmt {
            Statement::Use { target } => self.exec_use(target),
            Statement::Describe {
                entity,
                band,
                layer,
                relations_only,
                mode,
            } => {
                refuse_clauses(
                    "DESCRIBE",
                    ON_REMOTE,
                    &[
                        ("AT LAYER", layer.is_some()),
                        ("RELATIONS ONLY", *relations_only),
                    ],
                )?;
                self.remote_describe(entity, *band, *mode)
            }
            Statement::Walk {
                prompt,
                top,
                layers,
                mode,
                compare,
            } => {
                refuse_clauses(
                    "WALK",
                    ON_REMOTE,
                    &[
                        ("MODE HYBRID", *mode == Some(WalkMode::Hybrid)),
                        ("MODE DENSE", *mode == Some(WalkMode::Dense)),
                        ("COMPARE", *compare),
                    ],
                )?;
                self.remote_walk(prompt, *top, layers.as_ref())
            }
            Statement::Infer {
                prompt,
                top,
                compare,
                route,
                generate,
                analysis,
            } => {
                if generate.is_some() {
                    return Err(LqlError::Execution(
                        "INFER GENERATE is not supported on a remote backend yet".into(),
                    ));
                }
                refuse_clauses("INFER", ON_REMOTE, &[("ROUTE VERIFY", route.is_some())])?;
                match self.prompt_text(prompt)? {
                    Some(text) if analysis.is_empty() => self.remote_infer(&text, *top, *compare),
                    _ => Err(LqlError::Execution(
                        "INFER with PROBE, WATCH, SCORE, WITH or a token prompt is not supported \
                         on a remote backend"
                            .into(),
                    )),
                }
            }
            Statement::Stats { .. } => self.remote_stats(),
            Statement::ShowRelations {
                layer,
                mode,
                with_examples,
            } => {
                refuse_clauses(
                    "SHOW RELATIONS",
                    ON_REMOTE,
                    &[("AT LAYER", layer.is_some())],
                )?;
                self.remote_show_relations(*mode, *with_examples)
            }
            Statement::Insert {
                entity,
                relation,
                target,
                layer,
                confidence,
                alpha,
                mode,
            } => {
                refuse_clauses(
                    "INSERT",
                    ON_REMOTE,
                    &[("MODE COMPOSE", *mode == InsertMode::Compose)],
                )?;
                self.remote_insert(entity, relation, target, *layer, *confidence, *alpha)
            }
            Statement::Delete { conditions } => self.remote_delete(conditions),
            Statement::Update { set, conditions } => self.remote_update(set, conditions),
            Statement::Select {
                source,
                fields,
                conditions,
                nearest,
                order,
                limit,
            } => {
                refuse_clauses(
                    "SELECT",
                    ON_REMOTE,
                    &[
                        ("FROM FEATURES", matches!(source, SelectSource::Features)),
                        ("FROM ENTITIES", matches!(source, SelectSource::Entities)),
                        ("NEAREST TO", nearest.is_some()),
                        (
                            "a field list (the listing's columns are fixed; use *)",
                            crate::executor::query::select::names_fields(fields),
                        ),
                    ],
                )?;
                self.remote_select(conditions, order.as_ref(), *limit)
            }
            Statement::Explain {
                prompt,
                mode,
                layers,
                band,
                verbose,
                top,
                relations_only,
                with_attention,
            } => match mode {
                ExplainMode::Infer => {
                    refuse_clauses(
                        "EXPLAIN INFER",
                        ON_REMOTE,
                        &[("LAYERS", layers.is_some()), ("VERBOSE", *verbose)],
                    )?;
                    self.remote_explain_infer(prompt, *top, *band, *relations_only, *with_attention)
                }
                ExplainMode::Walk => {
                    refuse_clauses(
                        "EXPLAIN WALK",
                        ON_REMOTE,
                        &[
                            ("a layer band", band.is_some()),
                            ("VERBOSE", *verbose),
                            ("RELATIONS ONLY", *relations_only),
                            ("WITH ATTENTION", *with_attention),
                        ],
                    )?;
                    self.remote_walk(prompt, *top, layers.as_ref())
                }
            },
            Statement::ApplyPatch { path } => self.remote_apply_patch(path),
            Statement::ShowPatches => self.remote_show_patches(),
            Statement::RemovePatch { path } => self.remote_remove_patch(path),
            Statement::Help { topic } => crate::help::help_lines(topic.as_deref()),
            // Session names are local: a named text prompt reaches the server as its text.
            Statement::Let { name, source } => self.exec_let(name, source),
            Statement::ShowPrompts => self.exec_show_prompts(),
            Statement::Pipe { left, right } => {
                let mut out = self.execute(left)?;
                out.extend(self.execute(right)?);
                Ok(out)
            }
            _ => Err(LqlError::Execution(
                "this statement is not supported on a remote backend. \
                 Supported: DESCRIBE, WALK, INFER, EXPLAIN INFER, EXPLAIN WALK, SELECT, STATS, \
                 SHOW RELATIONS, INSERT, DELETE, UPDATE, APPLY PATCH, SHOW PATCHES, REMOVE PATCH, USE. \
                 TRACE requires a local vindex (USE \"path.vindex\")."
                    .into(),
            )),
        }
    }
}
