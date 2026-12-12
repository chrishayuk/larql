//! `vindex3 program`: **experimental** (QLM-VINDEX-002). The only verbs that
//! open an index version 5 container. Every other verb refuses one.

use std::path::PathBuf;

use clap::{Args, Subcommand};
use larql_inference::program::{generate, Choose, ProgramModel, Rule};
use larql_vindex::format::program::runtime::{kernel::Kernels, Budget, Limits};
use larql_vindex::format::program::ProgramContainer;

#[derive(Args)]
pub struct ProgramArgs {
    #[command(subcommand)]
    pub command: ProgramCommand,
    /// The most elements any declared tensor may hold.
    #[arg(long, global = true, default_value_t = 1 << 26)]
    max_elements: usize,
    /// The most work one step may cost, in elements produced and products
    /// summed.
    #[arg(long, global = true, default_value_t = 1 << 34)]
    max_work: usize,
}

#[derive(Subcommand)]
pub enum ProgramCommand {
    /// What the container declares, as JSON. Reads no operand.
    Inspect { container: PathBuf },
    /// Every digest, every operand's type, and the program, checked.
    Verify { container: PathBuf },
    /// Generate, by the highest score or by a seeded draw, in the type the
    /// program computes.
    Run {
        container: PathBuf,
        /// The result to choose from.
        #[arg(long)]
        scores: String,
        /// Words of the container's vocabulary, separated by spaces.
        #[arg(long, default_value = "")]
        prompt: String,
        #[arg(long, default_value_t = 32)]
        max_tokens: usize,
        /// Draw at this temperature instead of taking the highest score.
        #[arg(long, requires = "seed")]
        temperature: Option<f64>,
        #[arg(long)]
        seed: Option<u64>,
    },
}

/// Definitions may nest this deep, and a program may run this many statements
/// with its calls expanded.
const DEPTH: usize = 16;
const STATEMENTS: usize = 4096;

pub(super) fn run(args: ProgramArgs) -> Result<(), Box<dyn std::error::Error>> {
    let limits = Limits {
        elements: args.max_elements,
        statements: STATEMENTS,
        depth: DEPTH,
    };
    match args.command {
        ProgramCommand::Inspect { container } => {
            let inspection = ProgramContainer::open(&container, limits)?.inspect();
            println!("{}", serde_json::to_string_pretty(&inspection)?);
        }
        ProgramCommand::Verify { container } => {
            let container = ProgramContainer::open(&container, limits)?;
            container.verify()?;
            println!("verified: model {}", container.model_id());
        }
        ProgramCommand::Run {
            container,
            scores,
            prompt,
            max_tokens,
            temperature,
            seed,
        } => {
            let model = ProgramModel::open(&container, limits, &scores, Kernels::none())?;
            let Some(words) = model.container().vocabulary()? else {
                return Err("the container has no vocabulary".into());
            };
            let prompt = prompt
                .split_whitespace()
                .map(|w| match words.iter().position(|x| x == w) {
                    Some(id) => Ok(u32::try_from(id)?),
                    None => Err(format!("{w:?} is not in the vocabulary").into()),
                })
                .collect::<Result<Vec<u32>, Box<dyn std::error::Error>>>()?;
            let special = model.container().index().vocabulary.as_ref();
            let end = match special.and_then(|v| v.special.get("end")) {
                Some(&id) => Some(u32::try_from(id)?),
                None => None,
            };
            let rule = match (temperature, seed) {
                (Some(temperature), Some(seed)) => Rule::Sample { temperature, seed },
                _ => Rule::Greedy,
            };
            let budget = Budget {
                work_per_step: args.max_work,
            };
            let mut session = model.session(budget)?;
            let made = generate(
                &mut session,
                &prompt,
                max_tokens,
                end,
                &mut Choose::new(rule)?,
            )?;
            let text: Vec<&str> = made
                .tokens
                .iter()
                .map(|&id| words.get(id as usize).map_or("<?>", String::as_str))
                .collect();
            println!("{}", text.join(" "));
        }
    }
    Ok(())
}
