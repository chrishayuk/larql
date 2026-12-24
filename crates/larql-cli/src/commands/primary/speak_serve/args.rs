//! `larql speak-serve` arguments.

use std::path::PathBuf;

use clap::Args;

#[derive(Args, Debug)]
pub struct SpeakServeArgs {
    /// The speech checkpoint's safetensors directory (MOSS-TTS-Realtime).
    /// Vindex residency is TTS funnel step 6, so this is a checkpoint
    /// directory for now, exactly as `run --speak` takes it.
    pub model: String,

    /// FIFO to read requests from. Created (mode 0600) if missing; an
    /// existing one must be owned by this user and not group/other
    /// writable. Without it, requests are read from stdin.
    #[arg(long, value_name = "PATH")]
    pub listen: Option<PathBuf>,

    /// Default voice reference (a token-rows file), read once at startup.
    /// Per-request `voice:` overrides it; `voice: -` drops to the
    /// unconditioned voice.
    #[arg(long, value_name = "TOKENS")]
    pub voice: Option<PathBuf>,

    /// Default frame cap (12.5 frames per second of audio). Requests may
    /// override it up to the per-request bound (7500 frames, 10 minutes).
    #[arg(long, default_value = "1500")]
    pub max_frames: usize,

    /// Default RNG seed for sampled mode.
    #[arg(long, default_value = "0")]
    pub seed: u64,

    /// Greedy decoding (parity/debug). Does not terminate reliably on
    /// novel text — the default sampled mode is what you want.
    #[arg(long)]
    pub greedy: bool,

    /// Quantise FFNs and attention projections to Q4_K at startup. Paid
    /// once for the life of the server rather than once per utterance.
    #[arg(long)]
    pub q4: bool,

    /// Route the backbone through the default backend composition
    /// (Metal + CPU fallback when built with the `gpu` feature).
    #[arg(long)]
    pub metal: bool,
}
