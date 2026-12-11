// Prompt: prompts/cli/adopt.prompt.md
//! `pdd adopt`: onboard one existing module into Prompt Space and validate its
//! candidate prompt through the existing Client JIT pipeline (#4074).
//!
//! This is orchestration, not a second runtime. Compilation and local vector
//! execution are delegated to the ordinary `pdd jit compile` and
//! `pdd test --jit --offline` commands, invoked through an injectable runner so
//! tests never spawn the real CLI. The module records a content-addressed
//! receipt under `.pdd/adopt/` and invalidates it field by field:
//!
//! - a changed candidate prompt, dependency contract or runtime version
//!   requires compilation and verification;
//! - a changed test vector requires verification only, because the compiled
//!   artifact is still valid.

use crate::dispatch::RunCliOptions;
use crate::parser::ParsedPlan;
use pdd_core::discovery::markdown_refs::{
    contract_refs_from_text, markdown_context_raw, resolve_context_path,
};
use pdd_core::discovery::{discover_project, expected_test_path, read_prompt};
use pdd_core::workspace::load_workspace_policy;
use pdd_infra::glob_regex::sha256_hex;
use pdd_infra::subprocess::{write_stderr_safe, write_stdout_epipe_safe};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;

const RECEIPT_SCHEMA: &str = "pdd.adopt.v1";
const MAX_FILE_BYTES: u64 = 10 * 1024 * 1024;

#[derive(Debug, Clone, Default)]
pub struct AdoptOptions {
    pub prompt: Option<String>,
    pub vectors: Option<String>,
    pub json: bool,
    pub force: bool,
    pub dry_run: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CommandOutput {
    pub code: i32,
    pub stdout: String,
    pub stderr: String,
}

/// Runs one child command. The product implementation runs the current pdd
/// binary; tests inject a deterministic stand-in.
pub trait CommandRunner {
    fn run(&mut self, cwd: &Path, args: &[String]) -> CommandOutput;
}

pub struct PddRunner {
    exe: PathBuf,
}

impl PddRunner {
    pub fn new(exe: PathBuf) -> Self {
        Self { exe }
    }
}

impl CommandRunner for PddRunner {
    fn run(&mut self, cwd: &Path, args: &[String]) -> CommandOutput {
        match Command::new(&self.exe).args(args).current_dir(cwd).output() {
            Ok(out) => CommandOutput {
                code: out.status.code().unwrap_or(1),
                stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
                stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
            },
            Err(err) => CommandOutput {
                code: 2,
                stdout: String::new(),
                stderr: format!("Could not start pdd: {err}"),
            },
        }
    }
}

#[derive(Debug, Default)]
pub struct AdoptReport {
    pub exit: i32,
    pub stdout: String,
    pub stderr: String,
}

struct Receipt {
    prompt_sha256: String,
    dependencies: Vec<(String, String)>,
    /// JIT compile vectors (test/client-jit): a change here requires
    /// recompilation, unlike a change to the verification scenario.
    compile_vectors: Vec<(String, String)>,
    vectors_path: String,
    vectors_sha256: String,
    pdd_version: String,
    runtime_client_version: Option<String>,
    status: String,
    compile_operations: Vec<String>,
    verify_state: Option<String>,
    verify_steps: Vec<(String, String, Option<String>)>,
    first_mismatch: Option<String>,
}

impl Receipt {
    fn to_json(&self, module: &str, prompt: &str, module_files: &[(String, String)]) -> Value {
        json!({
            "schema_version": RECEIPT_SCHEMA,
            "module": module,
            "module_files": module_files.iter().map(|(path, digest)| json!({"path": path, "sha256": digest})).collect::<Vec<_>>(),
            "prompt": prompt,
            "prompt_sha256": self.prompt_sha256,
            "dependencies": self.dependencies.iter().map(|(path, digest)| json!({"path": path, "sha256": digest})).collect::<Vec<_>>(),
            "compile_vectors": self.compile_vectors.iter().map(|(path, digest)| json!({"path": path, "sha256": digest})).collect::<Vec<_>>(),
            "vectors": {"path": self.vectors_path, "sha256": self.vectors_sha256},
            "runtime": {
                "pdd_version": self.pdd_version,
                "runtime_client_version": self.runtime_client_version,
            },
            "settings": {"offline": true},
            "status": self.status,
            "compile": {"operations": self.compile_operations},
            "verify": {
                "state": self.verify_state,
                "steps": self.verify_steps.iter().map(|(id, status, kind)| json!({"step_id": id, "status": status, "execution_kind": kind})).collect::<Vec<_>>(),
                "first_mismatch": self.first_mismatch,
            },
        })
    }

    fn from_json(value: &Value) -> Option<Self> {
        let dependencies = value
            .get("dependencies")?
            .as_array()?
            .iter()
            .filter_map(|d| {
                Some((
                    d.get("path")?.as_str()?.to_string(),
                    d.get("sha256")?.as_str()?.to_string(),
                ))
            })
            .collect();
        Some(Self {
            prompt_sha256: value.get("prompt_sha256")?.as_str()?.to_string(),
            dependencies,
            compile_vectors: value
                .get("compile_vectors")
                .and_then(Value::as_array)
                .map(|items| {
                    items
                        .iter()
                        .filter_map(|d| {
                            Some((
                                d.get("path")?.as_str()?.to_string(),
                                d.get("sha256")?.as_str()?.to_string(),
                            ))
                        })
                        .collect()
                })
                .unwrap_or_default(),
            vectors_path: value.get("vectors")?.get("path")?.as_str()?.to_string(),
            vectors_sha256: value.get("vectors")?.get("sha256")?.as_str()?.to_string(),
            pdd_version: value
                .get("runtime")?
                .get("pdd_version")?
                .as_str()?
                .to_string(),
            runtime_client_version: value
                .get("runtime")
                .and_then(|r| r.get("runtime_client_version"))
                .and_then(Value::as_str)
                .map(String::from),
            status: value.get("status")?.as_str()?.to_string(),
            compile_operations: value
                .get("compile")
                .and_then(|c| c.get("operations"))
                .and_then(Value::as_array)
                .map(|ops| {
                    ops.iter()
                        .filter_map(Value::as_str)
                        .map(String::from)
                        .collect()
                })
                .unwrap_or_default(),
            verify_state: value
                .get("verify")
                .and_then(|v| v.get("state"))
                .and_then(Value::as_str)
                .map(String::from),
            verify_steps: value
                .get("verify")
                .and_then(|v| v.get("steps"))
                .and_then(Value::as_array)
                .map(|steps| {
                    steps
                        .iter()
                        .map(|s| {
                            (
                                s.get("step_id")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .to_string(),
                                s.get("status")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .to_string(),
                                s.get("execution_kind")
                                    .and_then(Value::as_str)
                                    .map(String::from),
                            )
                        })
                        .collect()
                })
                .unwrap_or_default(),
            first_mismatch: value
                .get("verify")
                .and_then(|v| v.get("first_mismatch"))
                .and_then(Value::as_str)
                .map(String::from),
        })
    }
}

pub(crate) fn dispatch_adopt(plan: &ParsedPlan, opts: &RunCliOptions<'_>) -> i32 {
    let allowed = ["--prompt", "--vectors", "--json", "--force", "--dry-run"];
    if plan
        .options
        .keys()
        .any(|key| !allowed.contains(&key.as_str()))
    {
        write_stderr_safe(
            "pdd adopt accepts only --prompt, --vectors, --json, --force and --dry-run.\n",
        );
        return 2;
    }
    let options = AdoptOptions {
        prompt: plan.options.get("--prompt").and_then(|v| option_text(v)),
        vectors: plan.options.get("--vectors").and_then(|v| option_text(v)),
        json: plan.options.contains_key("--json"),
        force: plan.options.contains_key("--force"),
        dry_run: plan.options.contains_key("--dry-run"),
    };
    let exe = opts
        .current_bin
        .map(PathBuf::from)
        .or_else(|| std::env::current_exe().ok())
        .unwrap_or_else(|| PathBuf::from("pdd"));
    let mut runner = PddRunner::new(exe);
    let report = adopt(opts.cwd, &plan.operands, &options, &mut runner);
    if !report.stdout.is_empty() {
        let _ = write_stdout_epipe_safe(&report.stdout);
    }
    if !report.stderr.is_empty() {
        write_stderr_safe(&report.stderr);
    }
    report.exit
}

fn option_text(value: &crate::parser::OptionValue) -> Option<String> {
    match value {
        crate::parser::OptionValue::Text(text) => Some(text.clone()),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// The workflow
// ---------------------------------------------------------------------------

pub fn adopt(
    cwd: &Path,
    words: &[String],
    options: &AdoptOptions,
    runner: &mut dyn CommandRunner,
) -> AdoptReport {
    let mut out = String::new();
    let mut err = String::new();
    let fail = |exit: i32, out: String, err: String| AdoptReport {
        exit,
        stdout: out,
        stderr: err,
    };

    let Some(module_arg) = words.first() else {
        return fail(
            2,
            String::new(),
            "Name one module to adopt: pdd adopt <MODULE> --prompt <PROMPT.md> [--vectors PATH].\n"
                .to_string(),
        );
    };
    let Some(root) = pdd_infra::git::git_root(cwd) else {
        return fail(
            2,
            String::new(),
            "pdd adopt needs a Git repository.\n".to_string(),
        );
    };
    let real_root = fs::canonicalize(&root).unwrap_or(root.clone());
    let visible = match pdd_infra::git::git_files(&real_root) {
        Ok(files) => files.into_iter().collect::<BTreeSet<_>>(),
        Err(message) => return fail(2, String::new(), format!("{message}\n")),
    };
    let visible_set: std::collections::HashSet<String> = visible.iter().cloned().collect();

    let module_abs = cwd.join(module_arg);
    let Some(module_rel) = relative_to(&real_root, &module_abs) else {
        return fail(
            2,
            String::new(),
            format!("{module_arg} is outside the Git project.\n"),
        );
    };
    let module_files = match module_files(&real_root, &visible, &module_rel) {
        Ok(files) if !files.is_empty() => files,
        Ok(_) => {
            return fail(
                2,
                String::new(),
                format!("{module_rel} names no Git-visible files.\n"),
            )
        }
        Err(message) => return fail(2, String::new(), format!("{message}\n")),
    };
    let module_hashes: Vec<(String, String)> = module_files
        .iter()
        .filter_map(|path| {
            read_bounded(&real_root.join(path))
                .ok()
                .map(|bytes| (path.clone(), sha256_hex(&bytes)))
        })
        .collect();

    let Some(prompt_arg) = options.prompt.as_deref() else {
        return fail(
            2,
            String::new(),
            "No prompt-generation provider is available offline. Write the candidate prompt and pass --prompt <PROMPT.md>.\n".to_string(),
        );
    };
    let Some(prompt_rel) = relative_to(&real_root, &cwd.join(prompt_arg)) else {
        return fail(
            2,
            String::new(),
            format!("{prompt_arg} is outside the Git project.\n"),
        );
    };
    if !prompt_rel.ends_with(".prompt.md") || !visible.contains(&prompt_rel) {
        return fail(
            2,
            String::new(),
            format!("{prompt_rel} is not a Git-visible *.prompt.md file.\n"),
        );
    }
    let prompt_text = match read_bounded(&real_root.join(&prompt_rel)) {
        Ok(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
        Err(message) => return fail(2, String::new(), format!("{message}\n")),
    };
    let workspace = match load_workspace_policy(&real_root) {
        Ok(policy) => policy,
        Err(error) => return fail(2, String::new(), format!("{}\n", error.message())),
    };
    let prompt_read = match read_prompt(&real_root, &visible_set, &prompt_rel, &workspace) {
        Ok(read) => read,
        Err(problem) => return fail(2, String::new(), format!("{}\n", problem.message())),
    };
    let operations: Vec<String> = prompt_read
        .interface_obj()
        .and_then(|iface| iface.get("entries"))
        .and_then(Value::as_array)
        .map(|entries| {
            entries
                .iter()
                .filter_map(|e| e.get("operation").and_then(Value::as_str))
                .map(String::from)
                .collect()
        })
        .unwrap_or_default();
    if prompt_read.interface_obj().is_none() {
        out.push_str(&format!(
            "Warning: {prompt_rel} declares no Runtime interface; Client JIT cannot compile operations without one.\n"
        ));
    }

    // Dependency contracts referenced by the prompt, plus references that no
    // longer resolve.
    let dependencies = contract_refs_from_text(&prompt_text, &prompt_rel, &visible_set);
    let mut dependency_hashes = Vec::new();
    for path in &dependencies {
        match read_bounded(&real_root.join(path)) {
            Ok(bytes) => dependency_hashes.push((path.clone(), sha256_hex(&bytes))),
            Err(message) => {
                err.push_str(&format!("Dependency {path} is unreadable: {message}\n"));
            }
        }
    }
    for raw in markdown_context_raw(&prompt_text) {
        let lower = raw.to_ascii_lowercase();
        if !lower.contains("contracts/") {
            continue;
        }
        if resolve_context_path(&raw, &prompt_rel, &visible_set).is_none() {
            err.push_str(&format!(
                "Missing dependency context: {raw} (referenced from {prompt_rel}) is not a Git-visible file.\n"
            ));
        }
    }

    let vectors_rel = match options.vectors.as_deref() {
        Some(raw) => {
            let Some(rel) = relative_to(&real_root, &cwd.join(raw)) else {
                return fail(
                    2,
                    String::new(),
                    format!("{raw} is outside the Git project.\n"),
                );
            };
            if !rel.ends_with(".json") || !visible.contains(&rel) {
                return fail(
                    2,
                    String::new(),
                    format!("{rel} is not a Git-visible scenario JSON file.\n"),
                );
            }
            rel
        }
        None => match find_story_vectors(&real_root, &prompt_rel) {
            Some(rel) => {
                out.push_str(&format!("Using the Story vectors at {rel}.\n"));
                rel
            }
            None => {
                return fail(
                    3,
                    out,
                    format!("No Story test uses {prompt_rel}. Pass --vectors <tests/FILE.json>.\n"),
                )
            }
        },
    };
    let vectors_bytes = match read_bounded(&real_root.join(&vectors_rel)) {
        Ok(bytes) => bytes,
        Err(message) => return fail(2, out, format!("{message}\n")),
    };
    let vectors_sha = sha256_hex(&vectors_bytes);

    let prompt_sha = sha256_hex(prompt_text.as_bytes());
    let compile_vectors = compile_vector_files(&real_root, &visible, &prompt_rel);
    let pdd_version = env!("CARGO_PKG_VERSION").to_string();
    let runtime_client_version = runtime_client_version();
    let receipt_rel = receipt_rel(&prompt_rel);
    let previous = read_receipt(&real_root, &receipt_rel);

    // Field-by-field invalidation.
    let prompt_changed = previous
        .as_ref()
        .is_some_and(|p| p.prompt_sha256 != prompt_sha);
    let dependencies_changed = previous
        .as_ref()
        .is_some_and(|p| p.dependencies != dependency_hashes);
    let compile_vectors_changed = previous
        .as_ref()
        .is_some_and(|p| p.compile_vectors != compile_vectors);
    let vectors_changed = previous
        .as_ref()
        .is_some_and(|p| p.vectors_path != vectors_rel || p.vectors_sha256 != vectors_sha);
    let runtime_changed = previous.as_ref().is_some_and(|p| {
        p.pdd_version != pdd_version || p.runtime_client_version != runtime_client_version
    });
    let mut needs_compile = options.force
        || previous.is_none()
        || prompt_changed
        || dependencies_changed
        || compile_vectors_changed
        || runtime_changed;
    let mut needs_verify = needs_compile
        || vectors_changed
        || options.force
        || previous.as_ref().is_none_or(|p| p.status != "verified");

    // A receipt is evidence, not a promise that the artifact still exists:
    // `pdd jit invalidate` (or a cache reset) must not be masked by a cached
    // verified status. Confirm freshness with the local inventory first.
    let mut stale_artifact = false;
    if !needs_verify {
        let status = runner.run(
            &real_root,
            &[
                "jit".to_string(),
                "status".to_string(),
                "--json".to_string(),
            ],
        );
        if !artifact_is_compiled(&status.stdout, &prompt_rel, &operations) {
            needs_compile = true;
            needs_verify = true;
            stale_artifact = true;
            out.push_str(
                "The local artifact is missing or no longer current, so the module will be recompiled and re-verified.\n",
            );
        }
    }

    if options.json {
        // The human lines above are replaced by the final JSON summary.
        out.clear();
    }

    if !needs_verify {
        out.push_str(&format!(
            "{module_rel} is already verified against {prompt_rel} (receipt {receipt_rel}). Nothing changed; use --force to re-run.\n"
        ));
        return AdoptReport {
            exit: 0,
            stdout: out,
            stderr: err,
        };
    }
    if vectors_changed && !needs_compile {
        out.push_str("The test vectors changed: re-verifying without recompiling.\n");
    } else if previous.is_some() && needs_compile {
        let mut changed = Vec::new();
        if prompt_changed {
            changed.push("candidate prompt");
        }
        if dependencies_changed {
            changed.push("dependency contracts");
        }
        if compile_vectors_changed {
            changed.push("compile vectors");
        }
        if runtime_changed {
            changed.push("runtime version");
        }
        out.push_str(&format!(
            "Invalidated ({}), so the module will be recompiled and re-verified.\n",
            if !changed.is_empty() {
                changed.join(", ")
            } else if stale_artifact {
                "the local artifact is missing".to_string()
            } else {
                "forced".to_string()
            }
        ));
    }

    if options.dry_run {
        out.push_str(&format!(
            "Dry run: would {}compile and {}verify {module_rel}.\n",
            if needs_compile { "" } else { "not " },
            if needs_verify { "" } else { "not " }
        ));
        return AdoptReport {
            exit: 0,
            stdout: out,
            stderr: err,
        };
    }

    let mut receipt = Receipt {
        prompt_sha256: prompt_sha,
        dependencies: dependency_hashes,
        compile_vectors,
        vectors_path: vectors_rel.clone(),
        vectors_sha256: vectors_sha,
        pdd_version,
        runtime_client_version,
        status: "unverified".to_string(),
        compile_operations: operations.clone(),
        verify_state: None,
        verify_steps: Vec::new(),
        first_mismatch: None,
    };

    if needs_compile {
        let args = vec![
            "jit".to_string(),
            "compile".to_string(),
            prompt_rel.clone(),
            "--json".to_string(),
        ];
        let output = runner.run(&real_root, &args);
        let parsed = serde_json::from_str::<Value>(&output.stdout).ok();
        let ok = parsed
            .as_ref()
            .and_then(|v| v.get("ok"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if !ok {
            let reason = parsed
                .as_ref()
                .and_then(|v| v.get("results"))
                .and_then(Value::as_array)
                .and_then(|rows| {
                    rows.iter().find_map(|row| {
                        let status = row.get("status").and_then(Value::as_str)?;
                        if status == "ready" {
                            return None;
                        }
                        let reason = row.get("reason").and_then(Value::as_str).unwrap_or(status);
                        Some(format!(
                            "{}#{}: {reason}",
                            row.get("path")
                                .and_then(Value::as_str)
                                .unwrap_or(&prompt_rel),
                            row.get("operation").and_then(Value::as_str).unwrap_or("?")
                        ))
                    })
                })
                .or_else(|| {
                    let stderr = output.stderr.trim();
                    (!stderr.is_empty()).then(|| stderr.to_string())
                })
                .unwrap_or_else(|| {
                    format!(
                        "pdd jit compile exited {} without a readable JSON result",
                        output.code
                    )
                });
            receipt.status = "compile-failed".to_string();
            let _ = write_receipt(
                &real_root,
                &receipt_rel,
                &receipt.to_json(&module_rel, &prompt_rel, &module_hashes),
            );
            let message = format!("Compilation failed for {prompt_rel}: {reason}\n");
            if options.json {
                return AdoptReport {
                    exit: 1,
                    stdout: format!(
                        "{}\n",
                        serde_json::to_string_pretty(&json!({
                            "schema": RECEIPT_SCHEMA,
                            "module": module_rel,
                            "prompt": prompt_rel,
                            "status": receipt.status,
                            "error": reason,
                            "receipt": receipt_rel,
                        }))
                        .unwrap_or_default()
                    ),
                    stderr: err,
                };
            }
            out.push_str(&message);
            return AdoptReport {
                exit: 1,
                stdout: out,
                stderr: err,
            };
        }
    }

    // Verification runs on a temporary copy with a dotted suffix, so discovery
    // still owns it to the same Story and the original file is untouched.
    let story_stem = Path::new(&vectors_rel)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("story");
    let temp_name = format!(
        "{story_stem}.adopt-{}-{}.json",
        std::process::id(),
        next_probe_token()
    );
    let temp_rel = Path::new(&vectors_rel)
        .parent()
        .map(|p| p.to_string_lossy().replace('\\', "/"))
        .filter(|p| !p.is_empty())
        .map(|p| format!("{p}/{temp_name}"))
        .unwrap_or(temp_name);
    let temp_abs = real_root.join(&temp_rel);
    if let Some(parent) = temp_abs.parent() {
        if fs::create_dir_all(parent).is_err() {
            return fail(
                2,
                out,
                "Could not create the verification directory.\n".to_string(),
            );
        }
    }
    if let Err(message) = fs::write(&temp_abs, &vectors_bytes) {
        return fail(
            2,
            out,
            format!("Could not write the temporary verification scenario: {message}\n"),
        );
    }
    let args = vec![
        "test".to_string(),
        "--jit".to_string(),
        "--offline".to_string(),
        temp_rel.clone(),
        "--json".to_string(),
    ];
    let output = runner.run(&real_root, &args);
    let _ = fs::remove_file(&temp_abs);
    let parsed = serde_json::from_str::<Value>(&output.stdout).ok();
    let ok = parsed
        .as_ref()
        .and_then(|v| v.get("ok"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let row = parsed
        .as_ref()
        .and_then(|v| v.get("rows"))
        .and_then(Value::as_array)
        .and_then(|rows| rows.first());
    receipt.verify_state = row
        .and_then(|r| r.get("state"))
        .and_then(Value::as_str)
        .map(String::from);
    if let Some(steps) = row.and_then(|r| r.get("steps")).and_then(Value::as_array) {
        for step in steps {
            receipt.verify_steps.push((
                step.get("step_id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                step.get("status")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                step.get("execution_kind")
                    .and_then(Value::as_str)
                    .map(String::from),
            ));
        }
    }
    if !ok {
        let row_state = row
            .and_then(|r| r.get("state"))
            .and_then(Value::as_str)
            .unwrap_or("");
        receipt.first_mismatch = Some(
            receipt
                .verify_steps
                .iter()
                .find(|(_, status, _)| status != "returned")
                .map(|(id, status, kind)| {
                    format!(
                        "step {id}: {status}{}",
                        kind.as_deref()
                            .map(|k| format!(" ({k})"))
                            .unwrap_or_default()
                    )
                })
                .or_else(|| {
                    (row_state == "failed").then(|| {
                        let ids: Vec<&str> = receipt
                            .verify_steps
                            .iter()
                            .filter(|(_, status, _)| status == "returned")
                            .map(|(id, _, _)| id.as_str())
                            .collect();
                        format!(
                            "step {}: returned but the Story checks failed",
                            if ids.is_empty() {
                                "?".to_string()
                            } else {
                                ids.join(", ")
                            }
                        )
                    })
                })
                .or_else(|| {
                    row.and_then(|r| r.get("reason")).map(|r| match r {
                        Value::String(text) => text.clone(),
                        other => other.to_string(),
                    })
                })
                .or_else(|| {
                    let stderr = output.stderr.trim();
                    (!stderr.is_empty()).then(|| stderr.to_string())
                })
                .unwrap_or_else(|| format!("pdd test --jit --offline exited {}", output.code)),
        );
        receipt.status = "vector-failed".to_string();
    } else {
        receipt.status = "verified".to_string();
    }
    let _ = write_receipt(
        &real_root,
        &receipt_rel,
        &receipt.to_json(&module_rel, &prompt_rel, &module_hashes),
    );

    if options.json {
        let summary = json!({
            "schema": RECEIPT_SCHEMA,
            "module": module_rel,
            "prompt": prompt_rel,
            "status": receipt.status,
            "dependencies": receipt.dependencies.iter().map(|(p, h)| json!({"path": p, "sha256": h})).collect::<Vec<_>>(),
            "compile_vectors": receipt.compile_vectors.iter().map(|(p, h)| json!({"path": p, "sha256": h})).collect::<Vec<_>>(),
            "vectors": {"path": receipt.vectors_path, "sha256": receipt.vectors_sha256},
            "compile_operations": receipt.compile_operations,
            "verify": {"state": receipt.verify_state, "steps": receipt.verify_steps.iter().map(|(id, status, kind)| json!({"step_id": id, "status": status, "execution_kind": kind})).collect::<Vec<_>>(), "first_mismatch": receipt.first_mismatch},
            "receipt": receipt_rel,
        });
        return AdoptReport {
            exit: if ok { 0 } else { 1 },
            stdout: format!(
                "{}\n",
                serde_json::to_string_pretty(&summary).unwrap_or_default()
            ),
            stderr: err,
        };
    }

    if ok {
        out.push_str(&format!(
            "{module_rel}: verified. {} step(s) ran locally through Client JIT; receipt {receipt_rel}.\n",
            receipt.verify_steps.len()
        ));
    } else {
        out.push_str(&format!(
            "{module_rel}: verification failed at {}. Receipt {receipt_rel}.\n",
            receipt
                .first_mismatch
                .clone()
                .unwrap_or_else(|| "an unnamed step".to_string())
        ));
    }
    AdoptReport {
        exit: if ok { 0 } else { 1 },
        stdout: out,
        stderr: err,
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn next_probe_token() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    COUNTER.fetch_add(1, Ordering::Relaxed)
}

fn relative_to(root: &Path, path: &Path) -> Option<String> {
    let root = fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let path = fs::canonicalize(path).ok()?;
    let rel = path.strip_prefix(&root).ok()?;
    Some(rel.to_string_lossy().replace('\\', "/"))
}

fn module_files(
    root: &Path,
    visible: &BTreeSet<String>,
    module_rel: &str,
) -> Result<Vec<String>, String> {
    if !root.join(module_rel).exists() {
        return Err(format!("{module_rel} does not exist."));
    }
    if root.join(module_rel).is_file() {
        if !visible.contains(module_rel) {
            return Err(format!("{module_rel} is not a Git-visible file."));
        }
        return Ok(vec![module_rel.to_string()]);
    }
    let prefix = format!("{}/", module_rel.trim_end_matches('/'));
    let files: Vec<String> = visible
        .iter()
        .filter(|path| path.starts_with(&prefix))
        .cloned()
        .collect();
    Ok(files)
}

fn read_bounded(path: &Path) -> Result<Vec<u8>, String> {
    let meta =
        fs::symlink_metadata(path).map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(format!("{} is not a regular file.", path.display()));
    }
    if meta.len() > MAX_FILE_BYTES {
        return Err(format!("{} is larger than 10 MB.", path.display()));
    }
    let mut file =
        fs::File::open(path).map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)
        .map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
    Ok(bytes)
}

fn runtime_client_version() -> Option<String> {
    let root = std::env::var("PDD_RUNTIME_CLIENT_PATH").ok()?;
    let text = fs::read_to_string(Path::new(&root).join("package.json")).ok()?;
    let value: Value = serde_json::from_str(&text).ok()?;
    value
        .get("version")
        .and_then(Value::as_str)
        .map(String::from)
}

fn find_story_vectors(root: &Path, prompt_rel: &str) -> Option<String> {
    let found = discover_project(root, false).ok()?;
    let mut candidates: Vec<(String, String)> = Vec::new();
    for test in found.tests() {
        let Some(story) = test.story_path() else {
            continue;
        };
        let Some(doc) = test.doc() else {
            continue;
        };
        let uses_prompt = doc
            .get("steps")
            .and_then(Value::as_array)
            .is_some_and(|steps| {
                steps
                    .iter()
                    .any(|step| step.get("entry_path").and_then(Value::as_str) == Some(prompt_rel))
            });
        if uses_prompt {
            candidates.push((test.path().to_string(), story.to_string()));
        }
    }
    candidates.sort();
    let canonical = candidates
        .iter()
        .find(|(path, story)| path == &expected_test_path(story))
        .or_else(|| candidates.first())?;
    Some(canonical.0.clone())
}

/// JIT compile-vector files that name this prompt. Their content is part of
/// compilation identity: the artifact is validated against them.
fn compile_vector_files(
    root: &Path,
    visible: &BTreeSet<String>,
    prompt_rel: &str,
) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for path in visible {
        if !path.ends_with(".json")
            || !(path.starts_with("test/client-jit/") || path.starts_with("tests/client-jit/"))
        {
            continue;
        }
        let Ok(bytes) = read_bounded(&root.join(path)) else {
            continue;
        };
        let Ok(doc) = serde_json::from_slice::<Value>(&bytes) else {
            continue;
        };
        if doc.get("entry_path").and_then(Value::as_str) == Some(prompt_rel) {
            out.push((path.clone(), sha256_hex(&bytes)));
        }
    }
    out
}

/// Whether the local inventory still holds a compiled artifact for every
/// operation of the prompt. An unreadable status is treated as not fresh.
fn artifact_is_compiled(stdout: &str, prompt_rel: &str, operations: &[String]) -> bool {
    if operations.is_empty() {
        return false;
    }
    let Ok(doc) = serde_json::from_str::<Value>(stdout) else {
        return false;
    };
    let targets = doc.get("targets").and_then(Value::as_array);
    let Some(targets) = targets else {
        return false;
    };
    operations.iter().all(|operation| {
        targets.iter().any(|target| {
            target.get("path").and_then(Value::as_str) == Some(prompt_rel)
                && target.get("operation").and_then(Value::as_str) == Some(operation.as_str())
                && target.get("compiled").and_then(Value::as_bool) == Some(true)
        })
    })
}

fn receipt_rel(prompt_rel: &str) -> String {
    let safe: String = prompt_rel
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect();
    format!("adopt/{safe}.json")
}

fn receipt_abs(root: &Path, rel: &str) -> PathBuf {
    root.join(".pdd").join(rel)
}

fn read_receipt(root: &Path, rel: &str) -> Option<Receipt> {
    let path = receipt_abs(root, rel);
    let bytes = read_bounded(&path).ok()?;
    let value: Value = serde_json::from_slice(&bytes).ok()?;
    if value.get("schema_version").and_then(Value::as_str) != Some(RECEIPT_SCHEMA) {
        return None;
    }
    Receipt::from_json(&value)
}

fn write_receipt(root: &Path, rel: &str, value: &Value) -> Result<(), String> {
    let body = format!(
        "{}\n",
        serde_json::to_string_pretty(value).unwrap_or_default()
    );
    let dir = receipt_abs(root, rel)
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| root.join(".pdd/adopt"));
    fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let path = receipt_abs(root, rel);
    let tmp = path.with_extension("json.tmp");
    fs::write(&tmp, body).map_err(|e| e.to_string())?;
    fs::rename(&tmp, &path).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FakeRunner {
        calls: Vec<Vec<String>>,
        compile: CommandOutput,
        test: CommandOutput,
        status_compiled: bool,
    }

    impl FakeRunner {
        fn new(compile: &str, test: &str) -> Self {
            Self {
                calls: Vec::new(),
                status_compiled: true,
                compile: CommandOutput {
                    code: if compile.contains(r#""ok":true"#) || compile.contains(r#""ok": true"#) {
                        0
                    } else {
                        1
                    },
                    stdout: compile.to_string(),
                    stderr: String::new(),
                },
                test: CommandOutput {
                    code: 0,
                    stdout: test.to_string(),
                    stderr: String::new(),
                },
            }
        }
    }

    impl CommandRunner for FakeRunner {
        fn run(&mut self, _cwd: &Path, args: &[String]) -> CommandOutput {
            self.calls.push(args.to_vec());
            if args.first().map(String::as_str) == Some("jit") {
                if args.get(1).map(String::as_str) == Some("status") {
                    return CommandOutput {
                        code: 0,
                        stdout: format!(
                            r#"{{"ok":true,"targets":[{{"path":"prompts/orders.prompt.md","operation":"place","eligible":true,"compiled":{}}}]}}"#,
                            self.status_compiled
                        ),
                        stderr: String::new(),
                    };
                }
                self.compile.clone()
            } else {
                self.test.clone()
            }
        }
    }

    const COMPILE_OK: &str = r#"{"schema":"pdd.client-jit.v1","command":"compile","ok":true,"results":[{"path":"prompts/orders.prompt.md","operation":"place","status":"ready"}],"ai_generations":0}"#;
    const TEST_OK: &str = r#"{"schema":"pdd.client-jit.v1","command":"test","ok":true,"mode":"offline","rows":[{"test_path":"tests/orders.json","story_path":"user_stories/orders.md","state":"passed","steps":[{"step_id":"1","status":"returned","execution_kind":"local-jit"}]}]}"#;

    fn write(path: &Path, text: &str) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, text).unwrap();
    }

    fn fixture(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "pdd-adopt-{name}-{}-{}",
            std::process::id(),
            next_probe_token()
        ));
        let _ = fs::remove_dir_all(&dir);
        write(&dir.join("pdd.json"), "{\"code\":{\"commands\":{}}}");
        write(
            &dir.join("prompts/orders.prompt.md"),
            r##"# Orders

Own `src/orders.py`. Prices come from [pricing](../contracts/pricing.md).

## Dependencies

- [pricing](../contracts/pricing.md)

<details><summary>Runtime interface</summary>

```json
{
  "status": "approved",
  "entries": [
    {
      "operation": "place",
      "input_schema": {"type": "object", "properties": {"argv": {"type": "array", "items": {"type": "string"}}}, "required": ["argv"], "additionalProperties": false},
      "result_schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}}
    }
  ]
}
```

</details>
"##,
        );
        write(
            &dir.join("contracts/pricing.md"),
            "# Pricing\n\nPrices are whole cents.\n",
        );
        write(
            &dir.join("src/orders.py"),
            "def place(argv):\n    return {'ok': True}\n",
        );
        write(
            &dir.join("user_stories/orders.md"),
            "# Orders\n\nAs a user, I want orders.\n\n## Acceptance criteria\n\n1. Places an order.\n",
        );
        write(
            &dir.join("tests/orders.json"),
            r#"{
  "schema_version": "prompt-runtime.program-scenario.v1",
  "story_path": "user_stories/orders.md",
  "criteria": [{"id": "AC1", "text": "Places an order."}],
  "initial_world": {},
  "simulation": {},
  "context": [],
  "steps": [
    {"step_id": "1", "entry_path": "prompts/orders.prompt.md", "operation": "place", "input": {"argv": ["1"]}, "checks": []}
  ]
}"#,
        );
        let status = Command::new("git")
            .args(["init", "-q"])
            .current_dir(&dir)
            .status()
            .expect("git");
        assert!(status.success());
        dir
    }

    fn options() -> AdoptOptions {
        AdoptOptions {
            prompt: Some("prompts/orders.prompt.md".to_string()),
            vectors: Some("tests/orders.json".to_string()),
            ..AdoptOptions::default()
        }
    }

    #[test]
    fn verified_run_records_a_receipt_and_the_next_unchanged_run_is_cached() {
        let dir = fixture("verified");
        let mut runner = FakeRunner::new(COMPILE_OK, TEST_OK);
        let report = adopt(
            &dir,
            &["src/orders.py".to_string()],
            &options(),
            &mut runner,
        );
        assert_eq!(report.exit, 0, "{}{}", report.stdout, report.stderr);
        assert_eq!(runner.calls.len(), 2);
        assert_eq!(runner.calls[0][0], "jit");
        assert_eq!(runner.calls[1][0], "test");
        let receipt = dir.join(".pdd/adopt/prompts-orders-prompt-md.json");
        assert!(receipt.is_file());

        let mut again = FakeRunner::new(COMPILE_OK, TEST_OK);
        let report = adopt(&dir, &["src/orders.py".to_string()], &options(), &mut again);
        assert_eq!(report.exit, 0);
        assert_eq!(again.calls.len(), 1, "only a local freshness probe");
        assert_eq!(again.calls[0][1], "status");
        assert!(report.stdout.contains("already verified"));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn an_externally_invalidated_artifact_is_not_masked_by_a_verified_receipt() {
        let dir = fixture("invalidated");
        let mut first = FakeRunner::new(COMPILE_OK, TEST_OK);
        assert_eq!(
            adopt(&dir, &["src/orders.py".to_string()], &options(), &mut first).exit,
            0
        );
        let mut second = FakeRunner::new(COMPILE_OK, TEST_OK);
        second.status_compiled = false;
        let report = adopt(
            &dir,
            &["src/orders.py".to_string()],
            &options(),
            &mut second,
        );
        assert!(report.stdout.contains("missing or no longer current"));
        let kinds: Vec<&str> = second.calls.iter().map(|c| c[0].as_str()).collect();
        assert_eq!(kinds, vec!["jit", "jit", "test"], "status, compile, verify");
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn a_changed_vector_reverifies_without_recompiling() {
        let dir = fixture("vector-change");
        let mut first = FakeRunner::new(COMPILE_OK, TEST_OK);
        assert_eq!(
            adopt(&dir, &["src/orders.py".to_string()], &options(), &mut first).exit,
            0
        );
        let test_path = dir.join("tests/orders.json");
        let mut doc: Value =
            serde_json::from_str(&fs::read_to_string(&test_path).unwrap()).unwrap();
        doc["steps"][0]["input"]["argv"] = json!(["2"]);
        fs::write(&test_path, serde_json::to_string_pretty(&doc).unwrap()).unwrap();

        let mut second = FakeRunner::new(COMPILE_OK, TEST_OK);
        let report = adopt(
            &dir,
            &["src/orders.py".to_string()],
            &options(),
            &mut second,
        );
        assert_eq!(report.exit, 0, "{}{}", report.stdout, report.stderr);
        assert_eq!(second.calls.len(), 1, "the artifact stays valid");
        assert_eq!(second.calls[0][0], "test");
        assert!(report.stdout.contains("without recompiling"));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn a_changed_prompt_recompiles_and_reverifies() {
        let dir = fixture("prompt-change");
        let mut first = FakeRunner::new(COMPILE_OK, TEST_OK);
        assert_eq!(
            adopt(&dir, &["src/orders.py".to_string()], &options(), &mut first).exit,
            0
        );
        write(
            &dir.join("prompts/orders.prompt.md"),
            "# Orders\n\nOwn `src/orders.py`. Prices come from [pricing](../contracts/pricing.md).\n\nReturn whole cents.\n",
        );
        let mut second = FakeRunner::new(COMPILE_OK, TEST_OK);
        let report = adopt(
            &dir,
            &["src/orders.py".to_string()],
            &options(),
            &mut second,
        );
        assert_eq!(report.exit, 0, "{}{}", report.stdout, report.stderr);
        assert_eq!(second.calls.len(), 2);
        assert_eq!(second.calls[0][0], "jit");
        assert!(report.stdout.contains("candidate prompt"));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn a_changed_contract_invalidates_the_artifact() {
        let dir = fixture("contract-change");
        let mut first = FakeRunner::new(COMPILE_OK, TEST_OK);
        assert_eq!(
            adopt(&dir, &["src/orders.py".to_string()], &options(), &mut first).exit,
            0
        );
        write(
            &dir.join("contracts/pricing.md"),
            "# Pricing\n\nPrices are floats.\n",
        );
        let mut second = FakeRunner::new(COMPILE_OK, TEST_OK);
        let report = adopt(
            &dir,
            &["src/orders.py".to_string()],
            &options(),
            &mut second,
        );
        assert_eq!(second.calls.len(), 2);
        assert!(report.stdout.contains("dependency contracts"));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn a_compile_failure_is_recorded_and_stops_before_verification() {
        let dir = fixture("compile-fail");
        let compile = r#"{"ok":false,"results":[{"path":"prompts/orders.prompt.md","operation":"place","status":"rejected","reason":"The artifact uses Python that the sandbox does not allow (ast-rejected)."}]}"#;
        let mut runner = FakeRunner::new(compile, TEST_OK);
        let report = adopt(
            &dir,
            &["src/orders.py".to_string()],
            &options(),
            &mut runner,
        );
        assert_eq!(report.exit, 1);
        assert_eq!(
            runner.calls.len(),
            1,
            "no verification after a failed compile"
        );
        assert!(report.stdout.contains("ast-rejected"));
        let receipt: Value = serde_json::from_str(
            &fs::read_to_string(dir.join(".pdd/adopt/prompts-orders-prompt-md.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(receipt["status"], "compile-failed");
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn a_vector_mismatch_reports_the_first_failing_step() {
        let dir = fixture("vector-fail");
        let test = r#"{"ok":false,"rows":[{"test_path":"tests/orders.json","story_path":"user_stories/orders.md","state":"not_run","steps":[{"step_id":"1","status":"unavailable","execution_kind":"local-jit"}]}]}"#;
        let mut runner = FakeRunner::new(COMPILE_OK, test);
        let report = adopt(
            &dir,
            &["src/orders.py".to_string()],
            &options(),
            &mut runner,
        );
        assert_eq!(report.exit, 1);
        assert!(report.stdout.contains("step 1: unavailable (local-jit)"));
        let receipt: Value = serde_json::from_str(
            &fs::read_to_string(dir.join(".pdd/adopt/prompts-orders-prompt-md.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(receipt["status"], "vector-failed");
        assert_eq!(
            receipt["verify"]["first_mismatch"],
            "step 1: unavailable (local-jit)"
        );
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn a_missing_dependency_contract_is_diagnosed() {
        let dir = fixture("missing-contract");
        write(
            &dir.join("prompts/orders.prompt.md"),
            "# Orders\n\nOwn `src/orders.py`.\n\n## Dependencies\n\n- [pricing](../contracts/absent.md)\n",
        );
        let mut runner = FakeRunner::new(COMPILE_OK, TEST_OK);
        let report = adopt(
            &dir,
            &["src/orders.py".to_string()],
            &options(),
            &mut runner,
        );
        assert!(
            report.stderr.contains("Missing dependency context"),
            "stderr was: {}",
            report.stderr
        );
        assert!(report.stderr.contains("absent.md"));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn a_module_without_vectors_is_a_distinct_outcome() {
        let dir = fixture("no-vectors");
        fs::remove_file(dir.join("tests/orders.json")).unwrap();
        let opts = AdoptOptions {
            prompt: Some("prompts/orders.prompt.md".to_string()),
            ..AdoptOptions::default()
        };
        let mut runner = FakeRunner::new(COMPILE_OK, TEST_OK);
        let report = adopt(&dir, &["src/orders.py".to_string()], &opts, &mut runner);
        assert_eq!(report.exit, 3);
        assert!(report.stderr.contains("Pass --vectors"));
        assert!(runner.calls.is_empty());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn a_dry_run_reports_identity_without_calling_out() {
        let dir = fixture("dry-run");
        let mut runner = FakeRunner::new(COMPILE_OK, TEST_OK);
        let opts = AdoptOptions {
            prompt: Some("prompts/orders.prompt.md".to_string()),
            vectors: Some("tests/orders.json".to_string()),
            dry_run: true,
            ..AdoptOptions::default()
        };
        let report = adopt(&dir, &["src/orders.py".to_string()], &opts, &mut runner);
        assert_eq!(report.exit, 0);
        assert!(runner.calls.is_empty());
        assert!(report.stdout.contains("Dry run"));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn a_changed_compile_vector_recompiles() {
        let dir = fixture("compile-vector");
        let vector = |n: &str| {
            format!(
                r#"{{"entry_path":"prompts/orders.prompt.md","operation":"place","vectors":[{{"input":{{"argv":["{n}"]}},"expected":{{"ok":true}}}}]}}"#
            )
        };
        write(&dir.join("test/client-jit/orders.json"), &vector("1"));
        let mut first = FakeRunner::new(COMPILE_OK, TEST_OK);
        assert_eq!(
            adopt(&dir, &["src/orders.py".to_string()], &options(), &mut first).exit,
            0
        );
        write(&dir.join("test/client-jit/orders.json"), &vector("2"));
        let mut second = FakeRunner::new(COMPILE_OK, TEST_OK);
        let report = adopt(
            &dir,
            &["src/orders.py".to_string()],
            &options(),
            &mut second,
        );
        assert_eq!(
            second.calls.len(),
            2,
            "a compile vector change invalidates the artifact"
        );
        assert!(report.stdout.contains("compile vectors"));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn a_returned_step_that_failed_its_checks_is_named() {
        let dir = fixture("row-failed");
        let test = r#"{"ok":false,"rows":[{"test_path":"tests/orders.json","story_path":"user_stories/orders.md","state":"failed","steps":[{"step_id":"1","status":"returned","execution_kind":"local-jit"}]}]}"#;
        let mut runner = FakeRunner::new(COMPILE_OK, test);
        let report = adopt(
            &dir,
            &["src/orders.py".to_string()],
            &options(),
            &mut runner,
        );
        assert_eq!(report.exit, 1);
        assert!(
            report
                .stdout
                .contains("step 1: returned but the Story checks failed"),
            "{}",
            report.stdout
        );
        let _ = fs::remove_dir_all(dir);
    }
}
