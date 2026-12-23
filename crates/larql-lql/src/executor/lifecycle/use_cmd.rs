//! `USE` — point the session at a vindex, model weights, or remote server.

use crate::ast::UseTarget;
use crate::error::LqlError;
use crate::executor::helpers::{dir_size, format_number};
use crate::executor::memit_persist::load_memit_store;
use crate::executor::{Backend, Session};
use crate::relations::RelationClassifier;
use larql_vindex::format::filenames::KNN_STORE_BIN;

/// The KNN facts a vindex carries. A store that does not load is an error and
/// not an empty store: INFER would answer without the facts, and a COMPILE
/// would write an output that has lost them.
pub(super) fn load_base_knn(path: &std::path::Path) -> Result<larql_vindex::KnnStore, LqlError> {
    larql_vindex::KnnStore::load(path).map_err(|e| {
        LqlError::exec(
            format!(
                "failed to load the stored KNN facts in {} (the binding is unchanged; restore \
                 the file, or move it away to bind without its facts)",
                path.display()
            ),
            e,
        )
    })
}

/// What a bind says when `memit_store.json` does not load.
pub(super) fn memit_store_warning(error: &impl std::fmt::Display) -> String {
    format!("warning: failed to load memit_store.json, continuing with no MEMIT facts: {error}")
}

impl Session {
    pub(crate) fn exec_use(&mut self, target: &UseTarget) -> Result<Vec<String>, LqlError> {
        self.refuse_rebind_over_unsaved_recording("USE")?;
        match target {
            UseTarget::Vindex(path_str) => {
                // Resolve hf:// paths to local cache
                let path = if larql_vindex::is_hf_path(path_str) {
                    larql_vindex::resolve_hf_vindex(path_str)
                        .map_err(|e| LqlError::exec("HuggingFace download failed", e))?
                } else {
                    let p = super::super::model_resolver::resolve_use_literal(
                        path_str,
                        self.model_resolver.as_ref(),
                    )
                    .map_err(LqlError::Execution)?;
                    if !p.exists() {
                        return Err(LqlError::Execution(format!(
                            "vindex not found: {}",
                            p.display()
                        )));
                    }
                    p
                };

                // The one V2/V3 decision in LQL: bind by the container's
                // own generation marker. Everything after binding
                // consumes the bound runtime's facts and capabilities —
                // no statement executor asks "is this VINDEX3?" again.
                if matches!(
                    larql_vindex::format::generation::detect_generation(&path),
                    Ok(larql_vindex::format::generation::ContainerGeneration::V3)
                ) {
                    return self.bind_v3_session(path);
                }

                let config = larql_vindex::load_vindex_config(&path)
                    .map_err(|e| LqlError::exec("failed to load vindex config", e))?;

                let mut cb = larql_vindex::SilentLoadCallbacks;
                let index = larql_vindex::VectorIndex::load_vindex(&path, &mut cb)
                    .map_err(|e| LqlError::exec("failed to load vindex", e))?;

                let total_features: usize = config.layers.iter().map(|l| l.num_features).sum();

                let relation_classifier = RelationClassifier::from_vindex(&path);

                let rc_status = match &relation_classifier {
                    Some(rc) if rc.has_clusters() => {
                        let probe_info = if rc.num_probe_labels() > 0 {
                            format!(", {} probe-confirmed", rc.num_probe_labels())
                        } else {
                            String::new()
                        };
                        format!(", relations: {} types{}", rc.num_clusters(), probe_info)
                    }
                    _ => String::new(),
                };

                let mut out = vec![format!(
                    "Using: {} ({} layers, {} features, model: {}{})",
                    path.display(),
                    config.num_layers,
                    format_number(total_features),
                    config.model,
                    rc_status,
                )];

                let router = larql_vindex::RouterIndex::load(&path, &config);
                let mut patched = larql_vindex::PatchedVindex::new(index);

                // Load KNN store if present (Architecture B)
                let knn_path = path.join(KNN_STORE_BIN);
                if knn_path.exists() {
                    patched.bind_base_knn(load_base_knn(&knn_path)?);
                }

                // Rehydrate the L2 MEMIT store from disk if a previous
                // session left a snapshot. A corrupt or unreadable
                // snapshot is reported but does NOT block the USE — the
                // session falls back to an empty store, which no statement
                // answers from.
                let memit_store = match load_memit_store(&path) {
                    Ok(Some(store)) => store,
                    Ok(None) => larql_vindex::MemitStore::new(),
                    Err(e) => {
                        out.push(memit_store_warning(&e));
                        larql_vindex::MemitStore::new()
                    }
                };

                self.backend = Backend::Vindex {
                    path,
                    config,
                    patched,
                    relation_classifier,
                    router,
                    memit_store,
                };
                self.reset_binding_state();
                Ok(out)
            }
            UseTarget::Model { id, auto_extract } => {
                if *auto_extract {
                    return Err(LqlError::Execution(format!(
                        "USE MODEL ... AUTO_EXTRACT is not supported: no statement extracts on \
                         first use. Nothing was loaded. Run EXTRACT MODEL \"{id}\" INTO \
                         \"<name>.vindex\"; it binds what it builds."
                    )));
                }
                let mut out = Vec::new();
                out.push(format!("Loading model: {id}..."));

                let model_path = larql_inference::resolve_model_path(id)
                    .map_err(|e| LqlError::exec("failed to resolve model", e))?;
                let weights = larql_inference::load_model_dir(&model_path)
                    .map_err(|e| LqlError::exec("failed to load model", e))?;
                let tokenizer = larql_inference::load_tokenizer(&model_path)
                    .map_err(|e| LqlError::exec("failed to load tokenizer", e))?;

                let size_gb = dir_size(&model_path) as f64 / (1024.0 * 1024.0 * 1024.0);
                out.push(format!(
                    "Using model: {} ({} layers, hidden={}, {:.1} GB, live weights)",
                    id, weights.num_layers, weights.hidden_size, size_gb,
                ));
                out.push("Supported: INFER, EXPLAIN INFER, STATS. For WALK/DESCRIBE/SELECT, use EXTRACT first.".into());

                self.backend = Backend::Weight {
                    model_id: id.clone(),
                    weights,
                    tokenizer,
                };
                self.reset_binding_state();
                Ok(out)
            }
            UseTarget::Remote(url) => self.exec_use_remote(url),
        }
    }

    /// Bind a VINDEX3 container as the session backend — the single V3
    /// binding block, shared by `USE` and by `EXTRACT ... FORMAT VINDEX3`'s
    /// auto-bind so the two can never drift.
    pub(crate) fn bind_v3_session(
        &mut self,
        path: std::path::PathBuf,
    ) -> Result<Vec<String>, LqlError> {
        let source = self.representation_source;
        let (mut runtime, tokenizer, knowledge) = crate::executor::vindex3::bind(&path, source)?;
        if let Some(bytes) = self.resident_memory {
            runtime
                .stay_resident(bytes)
                .map_err(|e| LqlError::exec("cannot keep this container resident", e))?;
        }
        let plan_layers = runtime.plan().layers.len();
        let mut out = vec![
            format!(
                "Using: {} (VINDEX3, model: {}, component {}, {} layers, \
                 execution closed)",
                path.display(),
                runtime.model_name(),
                crate::executor::vindex3::V3_COMPONENT,
                plan_layers,
            ),
            format!(
                "Supported: {}. Tokenizer: {}.",
                crate::executor::vindex3::supported(),
                if tokenizer.is_some() {
                    "present"
                } else {
                    "absent (token-id capability only)"
                },
            ),
        ];
        if tokenizer.is_none() {
            out.push(format!(
                "Refused without a tokenizer: {}.",
                crate::help::render::vindex3_needs_tokenizer()
            ));
        }
        out.push("Syntax: HELP; lists every statement. HELP <statement>; prints one page.".into());
        out.push(format!(
            "Execution: representation source {}.",
            crate::executor::vindex3::describe_source(source)
        ));
        if let Some(bytes) = self.resident_memory {
            out.push(format!(
                "Residency: weights stay in memory between statements, at most {bytes} bytes."
            ));
        }
        // A compiled container carries its L0 knowledge as
        // `knn_store.bin` (the same file V2 binds) — load it into the
        // overlay's store, exactly as the V2 arm does.
        let mut overlay = larql_vindex::format::vindex3::knowledge::KnowledgeOverlay::default();
        let knn_path = path.join(KNN_STORE_BIN);
        if knn_path.exists() {
            overlay.bind_base_knn(load_base_knn(&knn_path)?);
        }
        let bos_token = larql_inference::vindex3::declared_prompt_bos(&path);
        self.backend = Backend::Vindex3 {
            path,
            runtime,
            tokenizer,
            knowledge,
            overlay,
            bos_token,
            patch_files: Vec::new(),
        };
        self.reset_binding_state();
        Ok(out)
    }
}
