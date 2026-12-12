//! `COMPARE RESIDUAL <a>, <b> [AT …] [LAYERS …] [SITES (…)]`: one position's residual stream in two runs, read
//! at the carrier writes `vindex3 observe --capture` reads, compared site by site and layer by layer.
//!
//! Every number is computed in f64 from the f32 vectors the executor wrote: the cosine, both norms, and the
//! norm of the difference. On a write site the difference says how differently the two runs wrote at that
//! sublayer, which is where they came apart.

use larql_vindex::format::vindex3::opplan::exec::observe::SublayerSite;

use super::bound::{check_position, Bound};
use super::runner::{Residuals, RunSpec};
use crate::ast::{LayerSelection, Prompt, ResidualSite};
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
        // What the next layer reads: the FFN write's `after`, times the layer scale where the program applies one.
        ResidualSite::Residual => write(SublayerSite::Ffn).map(|w| match w.layer_scale {
            Some(scale) => w.after.iter().map(|v| v * scale).collect(),
            None => w.after.clone(),
        }),
    }
}

/// One table row.
fn row(layer: &str, site: ResidualSite, c: Option<Comparison>) -> String {
    let site = site.name();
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

impl Session {
    pub(crate) fn exec_compare_residual(
        &self,
        a: &Prompt,
        b: &Prompt,
        positions: Option<(usize, usize)>,
        layers: &LayerSelection,
        sites: &[ResidualSite],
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
        let sites: Vec<ResidualSite> = if sites.is_empty() {
            ResidualSite::DEFAULT.to_vec()
        } else {
            sites.to_vec()
        };
        let run = |ids: &[u32], at: usize| {
            let spec = RunSpec {
                residual_at: [at].into(),
                ..RunSpec::default()
            };
            bound.run(ids, &spec).map(|outcome| outcome.residual)
        };
        let (ra, rb) = (run(&ids_a, p)?, run(&ids_b, q)?);
        if sites.iter().any(|s| s.per_layer()) && ra.writes.is_empty() {
            return Err(LqlError::Execution(
                "the program reported no single-stream residual writes: COMPARE RESIDUAL reads a single \
                 carrier, and hyper-connected or attention-residual stacks carry more than one"
                    .into(),
            ));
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
        let pair = |site: ResidualSite, layer: usize| {
            let va = site_vector(&ra, site, layer, p)?;
            let vb = site_vector(&rb, site, layer, q)?;
            Some(compare(&va, &vb))
        };
        if sites.contains(&ResidualSite::Embedding) {
            let c = pair(ResidualSite::Embedding, 0).ok_or_else(|| {
                LqlError::Execution("the run reported no embedding entering the first layer".into())
            })?;
            out.push(row("-", ResidualSite::Embedding, Some(c)));
        }
        for &layer in &layers {
            for &site in sites.iter().filter(|s| s.per_layer()) {
                out.push(row(&layer.to_string(), site, pair(site, layer)));
            }
        }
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
        assert!(row("3", ResidualSite::FfnWrite, Some(zero)).contains("undefined"));
        assert!(
            row("3", ResidualSite::PostAttention, None).ends_with("no such write at this layer")
        );
    }
}
