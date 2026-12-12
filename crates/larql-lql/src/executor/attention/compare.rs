//! `COMPARE RESIDUAL <a>, <b> [AT …] [LAYERS …] [SITES (…)]`: one position's residual stream in two runs, read
//! at the carrier writes `vindex3 observe --capture` reads, compared site by site and layer by layer.
//!
//! Every number is computed in f64 from the f32 vectors the executor wrote: the cosine, both norms, and the
//! norm of the difference. On a write site the difference says how differently the two runs wrote at that
//! sublayer, which is where they came apart.

use larql_vindex::format::vindex3::opplan::exec::observe::SublayerSite;

use std::collections::BTreeMap;

use serde_json::{json, Value};

use super::bound::{check_position, Bound, HeadSpace};
use super::runner::{Residuals, RunOutcome, RunSpec, Write};
use crate::ast::{HeadRef, LayerSelection, Prompt, ResidualSite};
use crate::error::LqlError;
use crate::executor::Session;

/// The four numbers one row prints.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Comparison {
    /// `None` when either vector is zero.
    pub(super) cosine: Option<f64>,
    pub(super) norm_a: f64,
    pub(super) norm_b: f64,
    pub(super) distance: f64,
}

/// Compare two vectors of one width.
pub(super) fn compare(a: &[f32], b: &[f32]) -> Comparison {
    let (mut dot, mut aa, mut bb, mut dd) = (0f64, 0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (f64::from(x), f64::from(y));
        dot += x * y;
        aa += x * x;
        bb += y * y;
        dd += (x - y) * (x - y);
    }
    let (norm_a, norm_b) = (aa.sqrt(), bb.sqrt());
    Comparison {
        cosine: (norm_a > 0.0 && norm_b > 0.0).then(|| dot / (norm_a * norm_b)),
        norm_a,
        norm_b,
        distance: dd.sqrt(),
    }
}

/// The vector a run kept at `site` of `layer` (ignored for the embedding), position `at`; `None` where the
/// program performed no such write.
pub(super) fn site_vector(
    residual: &Residuals,
    site: ResidualSite,
    layer: usize,
    at: usize,
) -> Option<Vec<f32>> {
    let write = |s: SublayerSite| residual.writes.get(&(layer, s, at));
    match site {
        ResidualSite::Embedding => residual.embedding.get(&at).cloned(),
        ResidualSite::PostAttention => write(SublayerSite::Attention).map(|w| w.after.clone()),
        ResidualSite::AttentionWrite => write(SublayerSite::Attention).map(|w| w.delta.clone()),
        ResidualSite::FfnWrite => write(SublayerSite::Ffn).map(|w| w.delta.clone()),
        // Per head: read from the run's decomposition, not from one vector.
        ResidualSite::AttentionHeadWrite => None,
        // What the next layer reads: the FFN write's `after`, times the layer scale where the program applies one.
        ResidualSite::Residual => write(SublayerSite::Ffn).map(Write::layer_output),
    }
}

/// One row of the comparison: a site at a layer (or the embedding), one head for `attention.head_write`.
struct Row {
    layer: Option<usize>,
    site: ResidualSite,
    head: Option<usize>,
    comparison: Option<Comparison>,
}

impl Row {
    fn text(&self) -> String {
        let layer = self
            .layer
            .map_or_else(|| "-".to_string(), |l| l.to_string());
        let site = match self.head {
            Some(h) => format!("L{layer}H{h}"),
            None => self.site.name().to_string(),
        };
        row(&layer, &site, self.comparison)
    }

    fn json(&self) -> Value {
        match self.comparison {
            Some(c) => json!({
                "layer": self.layer, "site": self.site.name(), "head": self.head, "write": true,
                "cosine": c.cosine, "norm_a": c.norm_a, "norm_b": c.norm_b, "distance": c.distance,
            }),
            None => json!({
                "layer": self.layer, "site": self.site.name(), "head": self.head, "write": false,
            }),
        }
    }
}

/// One table row's text.
fn row(layer: &str, site: &str, c: Option<Comparison>) -> String {
    match c {
        Some(c) => {
            let cosine = c
                .cosine
                .map_or_else(|| "undefined".to_string(), |v| format!("{v:.4}"));
            format!(
                "  {layer:<5}  {site:<15}  {cosine:>9}  {:>10.3}  {:>10.3}  {:>10.3}",
                c.norm_a, c.norm_b, c.distance
            )
        }
        None => format!("  {layer:<5}  {site:<15}  no such write at this layer"),
    }
}

/// Each chosen head's `c′_h` at `layer`, in head order; `None` where the run decomposed no write there.
fn head_children(outcome: &RunOutcome, layer: usize, at: usize) -> Option<BTreeMap<usize, &[f32]>> {
    let write = outcome.head_writes.get(&(layer, at))?;
    let children = write.children.as_ref()?;
    Some(
        write
            .rows
            .iter()
            .zip(children)
            .map(|(row, child)| (row.head, child.as_slice()))
            .collect(),
    )
}

impl Session {
    pub(crate) fn exec_compare_residual(
        &self,
        a: &Prompt,
        b: &Prompt,
        positions: Option<(usize, usize)>,
        layers: &LayerSelection,
        sites: &[ResidualSite],
        heads: &[HeadRef],
    ) -> Result<Vec<String>, LqlError> {
        let bound: Bound<'_> = self.v3_bound("COMPARE RESIDUAL")?;
        let ids_a = self.prompt_ids(&bound, a)?;
        let ids_b = self.prompt_ids(&bound, b)?;
        let (p, q) = positions.unwrap_or((ids_a.len() - 1, ids_b.len() - 1));
        check_position(p, ids_a.len())?;
        check_position(q, ids_b.len())?;
        let count = bound.runtime.plan().layers.len();
        let layers = layers.resolve(count);
        if let Some(&bad) = layers.iter().find(|&&l| l >= count) {
            return Err(LqlError::Execution(format!(
                "layer {bad}: the program has {count} layers (0-{})",
                count.saturating_sub(1)
            )));
        }
        for &head in heads {
            bound.check_head(head, HeadSpace::Query)?;
            if !layers.contains(&head.layer) {
                return Err(LqlError::Execution(format!(
                    "HEADS names {head}, at a layer LAYERS does not read; add layer {} to LAYERS",
                    head.layer
                )));
            }
        }
        let sites: Vec<ResidualSite> = if sites.is_empty() {
            ResidualSite::DEFAULT.to_vec()
        } else {
            sites.to_vec()
        };
        let by_head = sites.contains(&ResidualSite::AttentionHeadWrite);
        let run = |ids: &[u32], at: usize| {
            let spec = RunSpec {
                residual_at: [at].into(),
                head_writes_at: if by_head {
                    [at].into()
                } else {
                    Default::default()
                },
                ..RunSpec::default()
            };
            bound.run(ids, &spec)
        };
        let (ra, rb) = (run(&ids_a, p)?, run(&ids_b, q)?);
        if sites.iter().any(|s| s.per_layer()) && ra.residual.writes.is_empty() {
            return Err(LqlError::Execution(
                "the program reported no single-stream residual writes: COMPARE RESIDUAL reads a single \
                 carrier, and hyper-connected or attention-residual stacks carry more than one"
                    .into(),
            ));
        }
        let mut rows = Vec::new();
        if sites.contains(&ResidualSite::Embedding) {
            let va = site_vector(&ra.residual, ResidualSite::Embedding, 0, p);
            let vb = site_vector(&rb.residual, ResidualSite::Embedding, 0, q);
            let (Some(va), Some(vb)) = (va, vb) else {
                return Err(LqlError::Execution(
                    "the run reported no embedding entering the first layer".into(),
                ));
            };
            rows.push(Row {
                layer: None,
                site: ResidualSite::Embedding,
                head: None,
                comparison: Some(compare(&va, &vb)),
            });
        }
        let mut law = Vec::new();
        for &layer in &layers {
            for &site in sites.iter().filter(|s| s.per_layer()) {
                if site == ResidualSite::AttentionHeadWrite {
                    let (ca, cb) = (head_children(&ra, layer, p), head_children(&rb, layer, q));
                    if let (Some(wa), Some(wb)) = (
                        ra.head_writes.get(&(layer, p)),
                        rb.head_writes.get(&(layer, q)),
                    ) {
                        law.push(json!({"layer": layer, "a": wa.residual, "b": wb.residual}));
                    }
                    let chosen: Vec<usize> = match (&ca, heads.is_empty()) {
                        (Some(ca), true) => ca.keys().copied().collect(),
                        _ => heads
                            .iter()
                            .filter(|h| h.layer == layer)
                            .map(|h| h.head)
                            .collect(),
                    };
                    for head in chosen {
                        let pair = ca
                            .as_ref()
                            .and_then(|ca| ca.get(&head))
                            .zip(cb.as_ref().and_then(|cb| cb.get(&head)));
                        rows.push(Row {
                            layer: Some(layer),
                            site,
                            head: Some(head),
                            comparison: pair.map(|(va, vb)| compare(va, vb)),
                        });
                    }
                    continue;
                }
                let va = site_vector(&ra.residual, site, layer, p);
                let vb = site_vector(&rb.residual, site, layer, q);
                rows.push(Row {
                    layer: Some(layer),
                    site,
                    head: None,
                    comparison: va.zip(vb).map(|(va, vb)| compare(&va, &vb)),
                });
            }
        }

        let name = |prompt: &Prompt, fallback: &'static str| match prompt {
            Prompt::Named(name) => name.clone(),
            Prompt::Text(_) | Prompt::Tokens(_) => fallback.to_string(),
        };
        let mut out = vec![format!(
            "{} at {p} {} vs {} at {q} {}:",
            name(a, "a"),
            bound.label(ids_a[p]),
            name(b, "b"),
            bound.label(ids_b[q])
        )];
        if p != q {
            out.push(format!(
                "  warning: positions differ ({p} vs {q}); on a model with position embeddings the residual \
                 carries position, so part of any difference is position"
            ));
        }
        out.push(format!(
            "  {:<5}  {:<15}  {:>9}  {:>10}  {:>10}  {:>10}",
            "layer", "site", "cosine", "|a|", "|b|", "|a-b|"
        ));
        out.extend(rows.iter().map(Row::text));
        let side = |prompt: &Prompt, ids: &[u32], at: usize| {
            let mut side = bound.token_json(ids[at]);
            side["name"] = json!(match prompt {
                Prompt::Named(name) => Some(name.as_str()),
                _ => None,
            });
            side["position"] = json!(at);
            side
        };
        self.reports.put(json!({
            "a": side(a, &ids_a, p),
            "b": side(b, &ids_b, q),
            "positions_differ": p != q,
            "head_sum_residual": law,
            "rows": rows.iter().map(Row::json).collect::<Vec<_>>(),
        }));
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_comparison_reads_cosine_norms_and_distance() {
        let c = compare(&[3.0, 4.0], &[3.0, 4.0]);
        assert_eq!(c.cosine, Some(1.0));
        assert_eq!((c.norm_a, c.norm_b, c.distance), (5.0, 5.0, 0.0));
        let c = compare(&[1.0, 0.0], &[0.0, 2.0]);
        assert_eq!(c.cosine, Some(0.0));
        assert_eq!(c.distance, 5f64.sqrt());
        assert_eq!(compare(&[0.0, 0.0], &[1.0, 0.0]).cosine, None);
    }

    #[test]
    fn a_row_prints_undefined_for_a_zero_vector_and_says_when_there_is_no_write() {
        let zero = compare(&[0.0], &[1.0]);
        assert!(row("3", "ffn.write", Some(zero)).contains("undefined"));
        assert!(row("3", "post_attention", None).ends_with("no such write at this layer"));
    }
}
