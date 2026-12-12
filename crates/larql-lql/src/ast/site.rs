//! Site interventions: an address (`<site>.<point> LAYER <n>`) and what it
//! becomes. See `docs/site-interventions.md`.

/// A sublayer site.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SublayerName {
    Attention,
    Ffn,
}

/// Which point of a site: what the branch reads, or what it adds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SitePoint {
    /// The residual the branch reads, before its pre-norm.
    Input,
    /// What the branch adds to the residual.
    Write,
}

/// `<site>.<point> LAYER <n>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SiteRef {
    pub site: SublayerName,
    pub point: SitePoint,
    pub layer: usize,
}

impl SiteRef {
    /// Every spelling, as a statement writes it.
    pub const NAMES: [&'static str; 4] = [
        "attention.input",
        "attention.write",
        "ffn.input",
        "ffn.write",
    ];

    /// `<site>.<point>`, as a statement spells it.
    pub fn name(&self) -> &'static str {
        match (self.site, self.point) {
            (SublayerName::Attention, SitePoint::Input) => "attention.input",
            (SublayerName::Attention, SitePoint::Write) => "attention.write",
            (SublayerName::Ffn, SitePoint::Input) => "ffn.input",
            (SublayerName::Ffn, SitePoint::Write) => "ffn.write",
        }
    }

    /// The site and point a spelling names, ignoring case.
    pub fn parse_name(name: &str) -> Option<(SublayerName, SitePoint)> {
        let lower = name.to_ascii_lowercase();
        let (site, point) = lower.split_once('.')?;
        let site = match site {
            "attention" => SublayerName::Attention,
            "ffn" => SublayerName::Ffn,
            _ => return None,
        };
        let point = match point {
            "input" => SitePoint::Input,
            "write" => SitePoint::Write,
            _ => return None,
        };
        Some((site, point))
    }

    /// `ffn.write L0`, for lines.
    pub fn label(&self) -> String {
        format!("{} L{}", self.name(), self.layer)
    }
}

/// A value of the same run at the same position, for `FROM`:
/// `<term> {(+ | -) <term>}`, a term `[<number> *] <atom>`, an atom `ZERO`, `EMBEDDING`, a point,
/// `FFN (<value>)`, `FFN SHARED (<value>)`, `PROJECT(<value> ONTO <name>)` or `(<value>)`.
#[derive(Debug, Clone, PartialEq)]
pub enum SiteExpr {
    Zero,
    /// What enters the first layer: its `attention.input`.
    Embedding,
    Point(SiteRef),
    /// `FFN (<value>)`: the addressed layer's FFN branch on the value; `SHARED`: with its RMSNorm scale fixed to
    /// the site's actual input.
    Ffn {
        arg: Box<SiteExpr>,
        shared: bool,
    },
    Scale(f32, Box<SiteExpr>),
    Sum(Vec<SiteExpr>),
    /// `PROJECT(<value> ONTO <name>)`: the value's projection onto a basis capture's span.
    Project {
        arg: Box<SiteExpr>,
        basis: String,
    },
    /// `<name>`: a vector capture's vector at the position the edit applies to.
    Vector(String),
}

impl std::fmt::Display for SiteExpr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SiteExpr::Zero => write!(f, "zero"),
            SiteExpr::Embedding => write!(f, "embedding"),
            SiteExpr::Point(at) => write!(f, "{}", at.label()),
            SiteExpr::Ffn { arg, shared } => {
                write!(f, "ffn{}({arg})", if *shared { " shared" } else { "" })
            }
            SiteExpr::Scale(c, e) => write!(f, "{c}*{e}"),
            SiteExpr::Project { arg, basis } => write!(f, "project({arg} onto {basis})"),
            SiteExpr::Vector(name) => write!(f, "{name}"),
            SiteExpr::Sum(terms) => {
                let parts: Vec<String> = terms.iter().map(ToString::to_string).collect();
                write!(f, "({})", parts.join(" + "))
            }
        }
    }
}

/// What the addressed point becomes.
#[derive(Debug, Clone, PartialEq)]
pub enum SiteValue {
    /// `ZERO`.
    Zero,
    /// `FROM <value>`: computed from the same run at the same position.
    From(SiteExpr),
    /// `USING <capture>`: a `CAPTURE SITE … MEAN` capture of the same site and point.
    Using(String),
}

/// `SITE <site>.<point> LAYER <n> [AT POSITION <p> | AT POSITIONS (…)] <value>`. Every position the run
/// steps when `AT` is absent.
#[derive(Debug, Clone, PartialEq)]
pub struct SiteEdit {
    pub target: SiteRef,
    pub positions: Vec<usize>,
    pub value: SiteValue,
}
