//! What the embedding program decides about how a VINDEX3 container is bound: where its weights may come from
//! and whether they stay in memory between statements.

use larql_inference::vindex3::ResidencyReport;

use super::{Backend, RepresentationSource, Session};

impl Session {
    /// Choose where a VINDEX3 container bound by a LATER `USE` may take its execution representation from.
    ///
    /// The default, [`RepresentationSource::Stored`], executes the stored weights: the loader manufactures
    /// nothing. [`RepresentationSource::Auto`] lets the CPU loader quantise a matrix whose stored image does
    /// not fit the host's cache, which is faster on large models and changes the arithmetic, and so the
    /// logits. It is a performance choice the embedding program makes explicitly. A container already bound
    /// keeps the source it was bound under.
    pub fn set_representation_source(&mut self, source: RepresentationSource) {
        self.representation_source = source;
    }

    /// The tensors of the bound VINDEX3 container that were quantised at load so far, by name: the operands
    /// this session does not execute from their stored bytes. `None` without a VINDEX3 binding. Empty under
    /// [`RepresentationSource::Stored`]. Operands load when first needed, so ask after the statement whose
    /// execution is in question.
    pub fn runtime_quantised_tensors(&self) -> Option<Vec<String>> {
        match &self.backend {
            Backend::Vindex3 { runtime, .. } => Some(runtime.store().runtime_quantised_tensors()),
            _ => None,
        }
    }

    /// The source a later `USE` will bind a VINDEX3 container under.
    pub fn representation_source(&self) -> RepresentationSource {
        self.representation_source
    }

    /// Let a VINDEX3 container bound by a LATER `USE` keep its prepared weights between statements, in at most
    /// `bytes` of memory. `None`, the default, prepares them for every execution and keeps nothing.
    ///
    /// Results are the same either way. Kept weights are used again only while the model, the edits in effect
    /// and their order, the arithmetic and the settings that affect it are what they were prepared under.
    /// A model that does not fit is refused when first executed, never run in a cheaper form.
    pub fn set_resident_memory(&mut self, bytes: Option<u64>) {
        self.resident_memory = bytes;
    }

    /// What keeping weights has done for the bound container, or `None` when it does not keep them.
    pub fn residency(&self) -> Option<ResidencyReport> {
        match &self.backend {
            Backend::Vindex3 { runtime, .. } => runtime.residency(),
            _ => None,
        }
    }
}
