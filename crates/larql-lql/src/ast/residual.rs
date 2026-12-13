//! The residual-stream statements' operands (`docs/residual-statements.md`): the sites `COMPARE RESIDUAL`
//! reads at one position of two runs.

/// Where `COMPARE RESIDUAL` reads a position's residual stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ResidualSite {
    /// What enters the first layer: the token's embedding, plus its position embedding on a model that learns
    /// one. Not per layer.
    Embedding,
    /// The residual after a layer's attention sublayer has written, before its FFN.
    PostAttention,
    /// The residual after a layer: what the next layer reads.
    Residual,
    /// What the layer's attention sublayer added to the residual.
    AttentionWrite,
    /// What the layer's FFN added to the residual.
    FfnWrite,
    /// One query head's share of the attention write, `c′_h`: its mixed value through its slice of `o_proj`,
    /// and through the post-attention norm where the layer has one (V3-HEAD-OBS-1's head-sum law). One row
    /// per head.
    AttentionHeadWrite,
}

impl ResidualSite {
    /// Every site, in forward order within a layer.
    pub const ALL: [ResidualSite; 6] = [
        ResidualSite::Embedding,
        ResidualSite::PostAttention,
        ResidualSite::Residual,
        ResidualSite::AttentionWrite,
        ResidualSite::AttentionHeadWrite,
        ResidualSite::FfnWrite,
    ];

    /// What `COMPARE RESIDUAL` reads unless `SITES` says.
    pub const DEFAULT: [ResidualSite; 3] = [
        ResidualSite::Embedding,
        ResidualSite::PostAttention,
        ResidualSite::Residual,
    ];

    /// The site as a statement spells it.
    pub fn name(self) -> &'static str {
        match self {
            ResidualSite::Embedding => "embedding",
            ResidualSite::PostAttention => "post_attention",
            ResidualSite::Residual => "residual",
            ResidualSite::AttentionWrite => "attention.write",
            ResidualSite::FfnWrite => "ffn.write",
            ResidualSite::AttentionHeadWrite => "attention.head_write",
        }
    }

    /// The site a spelling names, ignoring case.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|site| site.name().eq_ignore_ascii_case(name))
    }

    /// Whether the site is inside a layer.
    pub fn per_layer(self) -> bool {
        self != ResidualSite::Embedding
    }
}

/// Which residual a named capture keeps: the stream as it leaves a layer's attention site or its FFN site —
/// `vindex3 observe --capture <layer>:attention:<pos>` / `<layer>:ffn:<pos>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CarrierSite {
    /// `post_attention`: after the attention sublayer has written.
    PostAttention,
    /// `residual`: after the FFN sublayer has written, before any layer scale.
    Residual,
}

impl CarrierSite {
    /// The site as a statement spells it.
    pub fn name(self) -> &'static str {
        match self {
            CarrierSite::PostAttention => "post_attention",
            CarrierSite::Residual => "residual",
        }
    }
}

/// `COMPARE RESIDUAL`'s layer selection.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum LayerSelection {
    /// Every layer (`LAYERS ALL`, the default).
    #[default]
    All,
    /// `LAYERS (<n>, …)`.
    List(Vec<usize>),
}

impl LayerSelection {
    /// The layers of a `count`-layer program this selects, in order.
    pub fn resolve(&self, count: usize) -> Vec<usize> {
        match self {
            LayerSelection::All => (0..count).collect(),
            LayerSelection::List(layers) => layers.clone(),
        }
    }
}
