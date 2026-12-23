use std::path::{Path, PathBuf};

use clap::Args;
use larql_lql::ast::{
    CompareOp, CompileTarget, Condition, InsertMode, Statement, UseTarget, Value, VindexRef,
};
use larql_lql::Session;
use larql_vindex::format::fresh_output::{check_empty_destination, check_fresh_destination};
use larql_vindex::{plan_vindexfile_build, VindexfileStep};

#[cfg(test)]
mod tests;

/// The file a build reads from its directory.
const VINDEXFILE: &str = "Vindexfile";
/// Where a build goes without `--output`, under the Vindexfile's directory.
const DEFAULT_OUTPUT: [&str; 2] = ["build", "vindex"];
/// Name of the temporary patch that carries a `DELETE` into the session.
const DELETE_PATCH: &str = "delete.vlp";

#[derive(Args)]
pub struct BuildArgs {
    /// Directory containing the Vindexfile (defaults to current directory).
    #[arg(default_value = ".")]
    dir: PathBuf,

    /// Build stage (e.g. dev, prod, edge). If omitted, uses top-level directives only.
    #[arg(long)]
    stage: Option<String>,

    /// Output directory for the built vindex (defaults to ./build/vindex/).
    /// Must be absent or empty: a build never writes over a vindex.
    #[arg(short, long)]
    output: Option<PathBuf>,

    /// Not supported: refused before anything is built. LQL `COMPILE CURRENT
    /// INTO MODEL` exports a built vindex that holds no retrieval facts.
    #[arg(long)]
    compile: Option<String>,
}

/// Build a vindex from a Vindexfile: open its base, apply its edits in
/// order, and store base and edits together as a new vindex.
///
/// Every edit goes through the LQL session, so it is checked, applied and
/// stored exactly as the same `APPLY PATCH`, `INSERT` or `DELETE` would be,
/// and one that cannot be stored refuses the build.
pub fn run(args: BuildArgs) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(format) = &args.compile {
        return Err(format!(
            "--compile {format} is not supported by `larql build`. Build without it. If the \
             built vindex holds model weights and no retrieval facts, `COMPILE CURRENT INTO MODEL \
             \"<dir>\" FORMAT safetensors` in `larql repl` exports it. Nothing yet exports \
             retrieval facts, which is how a Vindexfile INSERT is stored, to model weights: use \
             such a build as a vindex"
        )
        .into());
    }
    let vindexfile_path = args.dir.join(VINDEXFILE);
    if !vindexfile_path.exists() {
        return Err(format!("Vindexfile not found: {}", vindexfile_path.display()).into());
    }

    eprintln!("Parsing Vindexfile: {}", vindexfile_path.display());
    let vf = larql_vindex::parse_vindexfile(&vindexfile_path)?;
    let output = args
        .output
        .unwrap_or_else(|| args.dir.join(DEFAULT_OUTPUT.iter().collect::<PathBuf>()));
    // COMPILE checks the output too; asked here, a refusal costs neither the
    // download of an `hf://` base nor a model load.
    check_empty_destination(&output)?;
    eprintln!("Resolving the base and patches (an hf:// base not yet cached is downloaded now)");
    let plan = plan_vindexfile_build(&vf, args.stage.as_deref(), &args.dir)?;
    check_fresh_destination(&plan.base, &output)?;

    eprintln!("  Stage: {}", args.stage.as_deref().unwrap_or("(default)"));
    eprintln!("  FROM {}", plan.base.display());
    let mut session = Session::new();
    execute(
        &mut session,
        &Statement::Use {
            target: UseTarget::Vindex(path_text(&plan.base)?),
        },
    )?;
    for step in &plan.steps {
        apply(&mut session, step)?;
    }

    eprintln!("\nWriting {}...", output.display());
    execute(
        &mut session,
        &Statement::Compile {
            vindex: VindexRef::Current,
            output: path_text(&output)?,
            format: None,
            target: CompileTarget::Vindex,
            on_conflict: None,
        },
    )?;

    eprintln!("\nDone. Usage:");
    eprintln!("  larql repl");
    eprintln!("  larql> USE \"{}\";", output.display());
    Ok(())
}

/// Apply one step of the plan to the session.
fn apply(session: &mut Session, step: &VindexfileStep) -> Result<(), Box<dyn std::error::Error>> {
    match step {
        VindexfileStep::ApplyPatch { reference, path } => {
            eprintln!("  PATCH {reference}");
            session
                .apply_patch(&path_text(path)?)
                .map_err(|e| format!("PATCH {reference}: {e}"))?;
            Ok(())
        }
        VindexfileStep::Insert {
            entity,
            relation,
            target,
        } => {
            eprintln!("  INSERT (\"{entity}\", \"{relation}\", \"{target}\")");
            execute(
                session,
                &Statement::Insert {
                    entity: entity.clone(),
                    relation: relation.clone(),
                    target: target.clone(),
                    layer: None,
                    confidence: None,
                    alpha: None,
                    mode: InsertMode::Knn,
                },
            )
        }
        VindexfileStep::DeleteSlots(patch) => {
            eprintln!("  DELETE {} slot(s) a PATCH installed", patch.len());
            let dir = tempfile::tempdir()?;
            let path = dir.path().join(DELETE_PATCH);
            patch.save(&path)?;
            session.apply_patch(&path_text(&path)?)?;
            Ok(())
        }
        VindexfileStep::DeleteFact { entity, relation } => {
            eprintln!("  DELETE (\"{entity}\", \"{relation}\")");
            let equals = |field: &str, value: &str| Condition {
                field: field.into(),
                op: CompareOp::Eq,
                value: Value::String(value.into()),
            };
            execute(
                session,
                &Statement::Delete {
                    conditions: vec![equals("entity", entity), equals("relation", relation)],
                },
            )
        }
    }
}

/// Run one statement, showing what it reports.
fn execute(session: &mut Session, statement: &Statement) -> Result<(), Box<dyn std::error::Error>> {
    for line in session.execute(statement)? {
        eprintln!("    {line}");
    }
    Ok(())
}

/// The session addresses files by text, so a path that is not text is
/// refused rather than altered.
fn path_text(path: &Path) -> Result<String, Box<dyn std::error::Error>> {
    path.to_str()
        .map(str::to_string)
        .ok_or_else(|| format!("path is not valid UTF-8: {}", path.display()).into())
}
