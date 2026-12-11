// Prompt: prompts/cli/differential-probe.prompt.md
//! Product orchestration for `pdd test --target both --probe` (#3762).
//!
//! The pure engine lives in `probe.rs`: deterministic generation, the
//! classification vocabulary, bounded minimization and receipts. This module
//! supplies the two real executors, keeps the hard prompt-call budget, and turns
//! the engine's output into a CLI report.
//!
//! Probe steps are sent as a temporary authored scenario. Each probe step keeps
//! its base step's entry, operation and world, and carries two capture checks.
//! The checks are `not_equals` against a value no real observation can equal, so
//! they record each side's actual result without pushing the interpreter toward
//! an expected answer. The temporary scenario is removed before returning.
//!
//! The comparison is a documented CLI projection, not a second oracle: when
//! both sides expose text, the text is compared (line endings normalized);
//! structured results are compared exactly. The receipt always keeps both raw
//! observations, so a projection never hides the evidence.

use super::exact_json::{
    exact_deep_eq, parse_exact_json, stringify_exact_json, stringify_exact_json_pretty, ExactValue,
};
use super::probe::{
    generate_probes, minimize_input, receipt_json, Classification, MinimizeTrace, Observation,
    ObservationState, Probe, ProbeLimits, ProbeReceipt, ProbeResult, Side,
};
use super::target_both::read_last_batch_id;
use super::transports::TransportOutcome;
use super::{execute_code_test_report, CodeTestOptions, RecordedRunEntry};
use crate::bridge::{run_check_ext, CheckOptions, CheckOptionsExt};
use crate::client::auth::resolve_runtime_state_dir;
use pdd_infra::git::git_root;
use pdd_infra::subprocess::{write_stderr_safe, write_stdout_epipe_safe};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const PROMPT_SIDE_LABEL: &str = "hosted-interpreter";
const CODE_SIDE_LABEL: &str = "declared-code";
const CAPTURE_KEY: &str = "__pdd_probe_capture__";

/// User-facing knobs for one differential-probe campaign.
#[derive(Debug, Clone)]
pub struct ProbeOptions {
    pub json: bool,
    pub save_probes: bool,
    pub fresh: bool,
    pub verbose: bool,
    pub seed: u64,
    /// Probes generated from one Story step.
    pub max_per_step: usize,
    /// Probes generated across the whole campaign.
    pub max_total: usize,
    /// How many times each probe is evaluated to expose intermittence.
    pub repeats: u32,
    pub minimize: bool,
    /// Hard cap on prompt-side calls, including minimization.
    pub max_prompt_calls: u64,
    pub timeout_secs: Option<u64>,
    pub ports: Option<String>,
}

impl Default for ProbeOptions {
    fn default() -> Self {
        Self {
            json: false,
            save_probes: false,
            fresh: false,
            verbose: false,
            seed: 0,
            max_per_step: 12,
            max_total: 60,
            repeats: 1,
            minimize: true,
            max_prompt_calls: 60,
            timeout_secs: None,
            ports: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Plans and groups
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct ProbePlan {
    probe: Probe,
    step_id: String,
    story: String,
    entry_path: String,
    operation: String,
}

struct ProbeGroup {
    doc: ExactValue,
    plans: Vec<ProbePlan>,
}

struct Skipped {
    subject: String,
    reason: String,
}

struct Budget {
    prompt_calls_left: u64,
    prompt_calls_used: u64,
    code_calls: u64,
    exhausted: bool,
}

impl Budget {
    fn new(limit: u64) -> Self {
        Self {
            prompt_calls_left: limit,
            prompt_calls_used: 0,
            code_calls: 0,
            exhausted: false,
        }
    }

    fn grant(&self, wanted: u64) -> u64 {
        wanted.min(self.prompt_calls_left)
    }

    /// Charges what a run actually consumed. A run that reports more than it
    /// was granted may not push the ledger below zero, but it does exhaust it.
    fn charge(&mut self, actual: u64) {
        let charged = actual.min(self.prompt_calls_left);
        self.prompt_calls_left -= charged;
        self.prompt_calls_used += charged;
        if charged < actual || self.prompt_calls_left == 0 {
            self.exhausted = true;
        }
    }
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

pub fn run_differential_probe(
    cwd: &Path,
    words: &[String],
    opts: &ProbeOptions,
    env: &BTreeMap<String, String>,
) -> i32 {
    let discovery = execute_code_test_report(
        cwd,
        words,
        &CodeTestOptions {
            dry: true,
            ports: opts.ports.clone(),
            ..CodeTestOptions::default()
        },
        env,
    );
    if let Some(err) = discovery.error.as_deref() {
        write_stderr_safe(&format!("{err}\n"));
        return 2;
    }
    let Some(root) = discovery.root.clone() else {
        write_stderr_safe("No Git project root is available.\n");
        return 2;
    };
    if discovery.runs.is_empty() {
        write_stderr_safe(
            "No code-target steps to probe. A probe needs steps with CLI or HTTP targets.\n",
        );
        return 2;
    }

    let mut budget = Budget::new(opts.max_prompt_calls);
    let (groups, skipped) = collect_groups(&root, &discovery, opts, &mut budget);
    if groups.is_empty() {
        write_stderr_safe("No probe-able Story steps in the selection.\n");
        return 3;
    }

    let mut campaign = Campaign {
        cwd,
        root: root.clone(),
        env,
        opts,
        budget,
        token: next_token(),
    };
    let mut results: Vec<ProbeResult> = Vec::new();
    let mut plan_index: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for (group_index, group) in groups.iter().enumerate() {
        for (plan_index_in_group, plan) in group.plans.iter().enumerate() {
            plan_index.insert(plan.probe.id.clone(), (group_index, plan_index_in_group));
        }
        results.extend(campaign.run_group(group));
    }

    if opts.minimize {
        let candidates: Vec<usize> = results
            .iter()
            .enumerate()
            .filter(|(_, r)| {
                matches!(
                    r.classification,
                    Classification::Mismatch { .. } | Classification::Intermittent { .. }
                )
            })
            .map(|(i, _)| i)
            .collect();
        for index in candidates {
            if campaign.budget.prompt_calls_left == 0 {
                break;
            }
            let probe_id = results[index].id.clone();
            let Some(&(group_index, plan_index_in_group)) = plan_index.get(&probe_id) else {
                continue;
            };
            let group = &groups[group_index];
            let plan = &group.plans[plan_index_in_group];
            // The result keeps the original counterexample input; the trace
            // carries both the original and the minimized form so the
            // observations always belong to the recorded input.
            let (_, trace) = campaign.minimize(&group.doc, plan, &results[index].input);
            if trace.evaluations > 0 {
                results[index].minimization = Some(trace);
            }
        }
    }

    let mut receipt = ProbeReceipt::new(
        opts.seed,
        ProbeLimits {
            max_per_step: opts.max_per_step,
            max_total: opts.max_total,
            ..ProbeLimits::default()
        },
        PROMPT_SIDE_LABEL,
        CODE_SIDE_LABEL,
    );
    receipt.commit = None;
    receipt.dirty = None;
    receipt.results = results.clone();

    let mut json = receipt_json(&receipt);
    if let ExactValue::Object(entries) = &mut json {
        entries.push((
            "budget".to_string(),
            ExactValue::Object(vec![
                (
                    "prompt_calls_used".to_string(),
                    ExactValue::Int(bigint(campaign.budget.prompt_calls_used)),
                ),
                (
                    "prompt_calls_left".to_string(),
                    ExactValue::Int(bigint(campaign.budget.prompt_calls_left)),
                ),
                (
                    "code_calls".to_string(),
                    ExactValue::Int(bigint(campaign.budget.code_calls)),
                ),
                (
                    "exhausted".to_string(),
                    ExactValue::Bool(campaign.budget.exhausted),
                ),
                (
                    "scope".to_string(),
                    ExactValue::String("logical-interpreter-calls".to_string()),
                ),
            ]),
        ));
        if !skipped.is_empty() {
            entries.push((
                "skipped".to_string(),
                ExactValue::Array(
                    skipped
                        .iter()
                        .map(|s| {
                            ExactValue::Object(vec![
                                ("step".to_string(), ExactValue::String(s.subject.clone())),
                                ("reason".to_string(), ExactValue::String(s.reason.clone())),
                            ])
                        })
                        .collect(),
                ),
            ));
        }
    }

    let mut saved: Vec<(String, usize)> = Vec::new();
    if opts.save_probes {
        match save_disagreeing_probes(&root, &groups, &results) {
            Ok(entries) => saved = entries,
            Err(err) => write_stderr_safe(&format!("Could not save probes: {err}\n")),
        }
    }

    let has_disagreement = results.iter().any(|r| {
        matches!(
            r.classification,
            Classification::Mismatch { .. } | Classification::Intermittent { .. }
        )
    });
    let compared = results
        .iter()
        .filter(|r| is_compared(&r.classification))
        .count();

    if opts.json {
        let _ = write_stdout_epipe_safe(&format!("{}\n", stringify_exact_json(&json)));
    } else {
        let _ = write_stdout_epipe_safe(&render_text(&receipt, &skipped, &saved, opts.verbose));
    }

    if results.is_empty() || compared == 0 {
        return 3;
    }
    if has_disagreement {
        1
    } else {
        0
    }
}

fn next_token() -> u64 {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    COUNTER.fetch_add(1, Ordering::Relaxed)
}

fn bigint(n: u64) -> super::exact_json::BigInt {
    super::exact_json::BigInt::from_u64(n)
}

// ---------------------------------------------------------------------------
// Collection
// ---------------------------------------------------------------------------

fn collect_groups(
    root: &Path,
    discovery: &super::CodeTestExecution,
    opts: &ProbeOptions,
    budget: &mut Budget,
) -> (Vec<ProbeGroup>, Vec<Skipped>) {
    let mut skipped = Vec::new();
    let mut by_scenario: BTreeMap<String, Vec<&RecordedRunEntry>> = BTreeMap::new();
    for run in &discovery.runs {
        by_scenario
            .entry(run.scenario.clone())
            .or_default()
            .push(run);
    }

    let mut groups = Vec::new();
    let mut seen_inputs: BTreeSet<String> = BTreeSet::new();
    let mut probe_seq = 0usize;
    let mut remaining = (opts.max_total as u64).min(budget.prompt_calls_left) as usize;
    for (scenario, runs) in by_scenario {
        if remaining == 0 {
            skipped.push(Skipped {
                subject: scenario,
                reason: "The probe budget is exhausted.".to_string(),
            });
            continue;
        }
        let story = runs[0].story.clone();
        let Some(test) = discovery.selected.iter().find(|t| t.path() == scenario) else {
            skipped.push(Skipped {
                subject: scenario,
                reason: "The selected scenario is no longer discoverable.".to_string(),
            });
            continue;
        };
        let Some(story_path) = test.story_path() else {
            skipped.push(Skipped {
                subject: scenario,
                reason: "The scenario has no Story path.".to_string(),
            });
            continue;
        };
        let Some(doc) = super::load_exact_scenario_doc(root, test, story_path) else {
            skipped.push(Skipped {
                subject: scenario,
                reason: "The scenario is invalid or unavailable.".to_string(),
            });
            continue;
        };

        let mut plans = Vec::new();
        for run in runs {
            if remaining == 0 {
                break;
            }
            if contains_ref(&run.input) {
                skipped.push(Skipped {
                    subject: run.step_id.clone(),
                    reason: "The step input depends on an earlier step; probes run from the scenario's initial state.".to_string(),
                });
                continue;
            }
            let limits = ProbeLimits {
                max_per_step: opts.max_per_step.min(remaining),
                max_total: remaining,
                ..ProbeLimits::default()
            };
            let generated = generate_probes(
                &run.step_id,
                &run.input,
                &run.input_schema,
                opts.seed,
                &limits,
            );
            for mut probe in generated {
                let key = format!(
                    "{}\u{0}{}\u{0}{}",
                    run.entry_path,
                    run.operation,
                    stringify_exact_json(&probe.input)
                );
                if !seen_inputs.insert(key) {
                    continue;
                }
                if remaining == 0 {
                    break;
                }
                remaining -= 1;
                // The engine numbers probes per generation call. The campaign
                // renumbers them globally so ids never collide across scenarios
                // that reuse a Story step id.
                probe.id = format!("p{probe_seq}-{}", run.step_id);
                probe_seq += 1;
                plans.push(ProbePlan {
                    step_id: format!("probe{}", plans.len()),
                    probe,
                    story: story.clone(),
                    entry_path: run.entry_path.clone(),
                    operation: run.operation.clone(),
                });
            }
        }
        if !plans.is_empty() {
            groups.push(ProbeGroup { doc, plans });
        }
    }
    (groups, skipped)
}

fn contains_ref(value: &ExactValue) -> bool {
    match value {
        ExactValue::Object(entries) => entries.iter().any(|(k, v)| k == "$ref" || contains_ref(v)),
        ExactValue::Array(items) => items.iter().any(contains_ref),
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Campaign execution
// ---------------------------------------------------------------------------

struct Campaign<'a> {
    cwd: &'a Path,
    root: PathBuf,
    env: &'a BTreeMap<String, String>,
    opts: &'a ProbeOptions,
    budget: Budget,
    token: u64,
}

impl Campaign<'_> {
    fn run_group(&mut self, group: &ProbeGroup) -> Vec<ProbeResult> {
        let doc = build_probe_doc(&group.doc, &group.plans);
        let story = group
            .plans
            .first()
            .map(|plan| plan.story.as_str())
            .unwrap_or("story");
        let Some(temp) = TempScenario::write(&self.root, story, &doc, self.token) else {
            return group
                .plans
                .iter()
                .map(|plan| unavailable_result(plan, "Could not write the probe scenario."))
                .collect();
        };
        // An absolute path works from any working directory; the relative
        // `tests/...` form would not resolve from a subdirectory.
        let path = temp.abs.to_string_lossy().to_string();

        let mut prompt_runs: BTreeMap<String, Vec<Observation>> = BTreeMap::new();
        let mut code_runs: BTreeMap<String, Vec<Observation>> = BTreeMap::new();
        let repeats = self.opts.repeats.clamp(1, 10);
        for _ in 0..repeats {
            let (prompt, code) = self.run_once(&group.plans, &path);
            for (id, obs) in prompt {
                prompt_runs.entry(id).or_default().push(obs);
            }
            for (id, obs) in code {
                code_runs.entry(id).or_default().push(obs);
            }
            if self.budget.prompt_calls_left == 0 {
                break;
            }
        }

        group
            .plans
            .iter()
            .map(|plan| {
                let prompt = prompt_runs.remove(&plan.probe.id).unwrap_or_else(|| {
                    vec![Observation::unavailable("The interpreter did not run.")]
                });
                let code = code_runs.remove(&plan.probe.id).unwrap_or_else(|| {
                    vec![Observation::unavailable("The code target did not run.")]
                });
                let classification = if prompt.len() > 1 || code.len() > 1 {
                    super::probe::classify_repeated(&prompt, &code)
                } else {
                    compare_observations(
                        prompt.last().expect("one observation"),
                        code.last().expect("one observation"),
                    )
                };
                ProbeResult {
                    id: plan.probe.id.clone(),
                    base_step: plan.probe.base_step.clone(),
                    origin: plan.probe.origin.clone(),
                    input: plan.probe.input.clone(),
                    classification,
                    prompt: prompt.last().cloned(),
                    code: code.last().cloned(),
                    minimization: None,
                }
            })
            .collect()
    }

    /// Runs the probe scenario once on both sides and maps probe ids to
    /// observations. The code side always runs; the prompt side only runs while
    /// the hard budget has calls left.
    fn run_once(
        &mut self,
        plans: &[ProbePlan],
        path: &str,
    ) -> (BTreeMap<String, Observation>, BTreeMap<String, Observation>) {
        let by_step: BTreeMap<String, &ProbePlan> =
            plans.iter().map(|p| (p.step_id.clone(), p)).collect();

        // Code side.
        let code_exec = execute_code_test_report(
            self.cwd,
            &[path.to_string()],
            &CodeTestOptions {
                ports: self.opts.ports.clone(),
                ..CodeTestOptions::default()
            },
            self.env,
        );
        let mut code = BTreeMap::new();
        for run in &code_exec.runs {
            let Some(plan) = by_step.get(&run.step_id) else {
                continue;
            };
            let obs = match &run.outcome {
                Some(outcome) => {
                    self.budget.code_calls += 1;
                    observation_from_code(outcome)
                }
                None => Observation::unavailable("The code target produced no outcome."),
            };
            code.insert(plan.probe.id.clone(), obs);
        }
        if code.is_empty() {
            let reason = code_exec
                .error
                .clone()
                .unwrap_or_else(|| "The code target did not run the probe scenario.".to_string());
            for plan in plans {
                code.insert(
                    plan.probe.id.clone(),
                    Observation::unavailable(reason.clone()),
                );
            }
        }

        // Prompt side.
        let mut prompt = BTreeMap::new();
        if self.budget.prompt_calls_left == 0 {
            for plan in plans {
                prompt.insert(
                    plan.probe.id.clone(),
                    Observation::unavailable("The prompt-call budget is exhausted."),
                );
            }
            return (prompt, code);
        }
        let granted = self.budget.grant(plans.len() as u64);
        let check_opts = CheckOptions {
            json: true,
            fresh: self.opts.fresh,
            max_calls: Some(granted.max(1)),
            // --max-calls is a per-step cap on the Check route; the campaign
            // budget is a total, so both caps are set.
            max_total_calls: Some(granted.max(1)),
            timeout_secs: self.opts.timeout_secs,
            ..CheckOptions::default()
        };
        let ext = CheckOptionsExt {
            base: check_opts,
            suppress_stdout: true,
            ..CheckOptionsExt::default()
        };
        let summary = self.read_prompt_summary(|| {
            let words = vec![path.to_string()];
            run_check_ext(self.cwd, &words, &ext, self.env)
        });
        match summary {
            Ok((row, calls)) => {
                self.budget.charge(calls.unwrap_or(granted));
                for plan in plans {
                    prompt.insert(
                        plan.probe.id.clone(),
                        observation_from_prompt_row(&row, &plan.step_id),
                    );
                }
            }
            Err(reason) => {
                self.budget.charge(granted);
                for plan in plans {
                    prompt.insert(
                        plan.probe.id.clone(),
                        Observation::unavailable(reason.clone()),
                    );
                }
            }
        }
        (prompt, code)
    }

    fn read_prompt_summary(
        &self,
        run: impl FnOnce() -> i32,
    ) -> Result<(ExactValue, Option<u64>), String> {
        let state_dir = resolve_runtime_state_dir(self.env, Some(self.cwd), false, true)
            .map_err(|_| "The runtime state directory is unavailable.".to_string())?;
        let real_root = git_root(self.cwd)
            .and_then(|r| fs::canonicalize(&r).ok().or(Some(r)))
            .unwrap_or_else(|| self.root.clone());
        let prev = read_last_batch_id(&state_dir, &real_root);
        let exit = run();
        let Some(current) = read_last_batch_id(&state_dir, &real_root) else {
            return Err(format!(
                "The interpreter run exited {exit} without saving a batch."
            ));
        };
        // Fail closed: probe step ids repeat across groups, so a previous
        // batch's rows could be attributed to a different probe input.
        if Some(&current) == prev.as_ref() {
            return Err(format!(
                "The interpreter run exited {exit} without a new batch."
            ));
        }
        let path = state_dir
            .join("batches")
            .join(&current)
            .join("summary.json");
        let raw = fs::read_to_string(&path)
            .map_err(|e| format!("Could not read the interpreter summary: {e}"))?;
        let summary = parse_exact_json(&raw)
            .map_err(|e| format!("Could not parse the interpreter summary: {e}"))?;
        let row = summary
            .get("rows")
            .and_then(ExactValue::as_array)
            .and_then(|rows| rows.first())
            .cloned()
            .unwrap_or_else(|| summary.clone());
        let calls = row
            .get("calls")
            .and_then(ExactValue::as_exact_bigint)
            .and_then(|b| b.to_decimal_string().parse::<u64>().ok());
        Ok((row, calls))
    }

    fn minimize(
        &mut self,
        base_doc: &ExactValue,
        plan: &ProbePlan,
        start: &ExactValue,
    ) -> (ExactValue, MinimizeTrace) {
        let max_evals = (self.budget.prompt_calls_left.min(8)) as usize;
        if max_evals == 0 {
            return (
                start.clone(),
                MinimizeTrace {
                    evaluations: 0,
                    original: start.clone(),
                    minimized: start.clone(),
                    reduced: false,
                },
            );
        }
        minimize_input(
            start,
            |candidate| {
                if self.budget.prompt_calls_left == 0 {
                    return false;
                }
                matches!(
                    self.evaluate_candidate(base_doc, plan, candidate),
                    Some(Classification::Mismatch { .. } | Classification::Intermittent { .. })
                )
            },
            max_evals,
        )
    }

    fn evaluate_candidate(
        &mut self,
        base_doc: &ExactValue,
        plan: &ProbePlan,
        input: &ExactValue,
    ) -> Option<Classification> {
        let mut single = plan.clone();
        single.step_id = "probe0".to_string();
        single.probe.input = input.clone();
        // Keep the original scenario's world, simulation and target
        // declarations; only the probed step changes.
        let doc = build_probe_doc(base_doc, std::slice::from_ref(&single));
        let temp = TempScenario::write(&self.root, &plan.story, &doc, self.token)?;
        let path = temp.abs.to_string_lossy().to_string();
        let (prompt, code) = self.run_once(std::slice::from_ref(&single), &path);
        let prompt_obs = prompt.into_values().next()?;
        let code_obs = code.into_values().next()?;
        Some(compare_observations(&prompt_obs, &code_obs))
    }
}

fn unavailable_result(plan: &ProbePlan, reason: &str) -> ProbeResult {
    ProbeResult {
        id: plan.probe.id.clone(),
        base_step: plan.probe.base_step.clone(),
        origin: plan.probe.origin.clone(),
        input: plan.probe.input.clone(),
        classification: Classification::PromptUnavailable {
            reason: reason.to_string(),
        },
        prompt: Some(Observation::unavailable(reason)),
        code: None,
        minimization: None,
    }
}

// ---------------------------------------------------------------------------
// Temporary probe scenario
// ---------------------------------------------------------------------------

struct TempScenario {
    abs: PathBuf,
}

impl TempScenario {
    /// Discovery matches a test file to its Story by basename, allowing dotted
    /// suffixes (`tempconv.edge.json` owns `tempconv`), so the temporary file
    /// keeps the Story's stem and adds a unique probe suffix.
    fn write(root: &Path, story: &str, doc: &ExactValue, token: u64) -> Option<Self> {
        let dir = root.join("tests");
        fs::create_dir_all(&dir).ok()?;
        let stem = Path::new(story)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("story");
        let name = format!("{stem}.pdd-probe-{}-{token}.json", std::process::id());
        let abs = dir.join(&name);
        let body = format!("{}\n", stringify_exact_json_pretty(doc, 2));
        if fs::write(&abs, body).is_err() {
            let _ = fs::remove_file(&abs);
            return None;
        }
        Some(Self { abs })
    }
}

impl Drop for TempScenario {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.abs);
    }
}

fn build_probe_doc(base: &ExactValue, plans: &[ProbePlan]) -> ExactValue {
    let criteria = base
        .get("criteria")
        .cloned()
        .unwrap_or_else(|| ExactValue::Array(Vec::new()));
    let criterion_ids: Vec<String> = criteria
        .as_array()
        .unwrap_or(&[])
        .iter()
        .filter_map(|c| c.get("id").and_then(ExactValue::as_str).map(str::to_string))
        .collect();

    let base_steps = base
        .get("steps")
        .and_then(ExactValue::as_array)
        .unwrap_or(&[]);
    let mut steps = Vec::new();
    for (index, plan) in plans.iter().enumerate() {
        let Some(step) = base_steps.iter().find(|s| {
            s.get("step_id").and_then(ExactValue::as_str) == Some(plan.probe.base_step.as_str())
        }) else {
            continue;
        };
        let criterion = criterion_ids
            .get(index % criterion_ids.len().max(1))
            .cloned();
        let capture = capture_checks(criterion.as_deref(), &plan.probe.id);
        let entries = step.as_object().unwrap_or(&[]);
        let mut replaced = Vec::with_capacity(entries.len() + 1);
        let mut saw_checks = false;
        for (key, value) in entries {
            match key.as_str() {
                "step_id" => replaced.push((key.clone(), ExactValue::String(plan.step_id.clone()))),
                "input" => replaced.push((key.clone(), plan.probe.input.clone())),
                "checks" => {
                    replaced.push((key.clone(), capture.clone()));
                    saw_checks = true;
                }
                "expected_error" => {}
                _ => replaced.push((key.clone(), value.clone())),
            }
        }
        if !saw_checks {
            replaced.push(("checks".to_string(), capture));
        }
        steps.push(ExactValue::Object(replaced));
    }

    let mut doc_entries = Vec::new();
    let mut saw_steps = false;
    for (key, value) in base.as_object().unwrap_or(&[]) {
        if key == "steps" {
            doc_entries.push(("steps".to_string(), ExactValue::Array(steps.clone())));
            saw_steps = true;
        } else {
            doc_entries.push((key.clone(), value.clone()));
        }
    }
    if !saw_steps {
        doc_entries.push(("steps".to_string(), ExactValue::Array(steps)));
    }
    ExactValue::Object(doc_entries)
}

fn capture_checks(criterion: Option<&str>, probe_id: &str) -> ExactValue {
    let sentinel = ExactValue::Object(vec![(
        CAPTURE_KEY.to_string(),
        ExactValue::String(probe_id.to_string()),
    )]);
    let mut checks = Vec::new();
    for target in ["result", "error"] {
        let mut entries = Vec::new();
        if let Some(criterion) = criterion {
            entries.push((
                "criterion_id".to_string(),
                ExactValue::String(criterion.to_string()),
            ));
        }
        entries.push(("target".to_string(), ExactValue::String(target.to_string())));
        entries.push(("path".to_string(), ExactValue::String(String::new())));
        entries.push((
            "op".to_string(),
            ExactValue::String("not_equals".to_string()),
        ));
        entries.push(("value".to_string(), sentinel.clone()));
        checks.push(ExactValue::Object(entries));
    }
    ExactValue::Array(checks)
}

// ---------------------------------------------------------------------------
// Observations
// ---------------------------------------------------------------------------

fn observation_from_code(outcome: &TransportOutcome) -> Observation {
    match outcome {
        TransportOutcome::Ok { result } => {
            let (exit, stdout, stderr) = envelope(result);
            Observation::ran(exit.unwrap_or(0), stdout, stderr).with_result(result.clone())
        }
        TransportOutcome::Error { error, result } => {
            let text = stringify_exact_json(error);
            let mut obs = Observation::ran(1, "", text).with_result(error.clone());
            if let Some(result) = result {
                obs.result = Some(ExactValue::Object(vec![
                    ("error".to_string(), error.clone()),
                    ("result".to_string(), result.clone()),
                ]));
            }
            obs
        }
        TransportOutcome::NotRun { reason } => Observation::unavailable(reason.clone()),
    }
}

fn envelope(value: &ExactValue) -> (Option<i32>, String, String) {
    let exit = value
        .get("exit_code")
        .and_then(ExactValue::as_exact_bigint)
        .and_then(|b| b.to_decimal_string().parse::<i32>().ok());
    let stdout = value
        .get("stdout")
        .and_then(ExactValue::as_str)
        .unwrap_or("")
        .to_string();
    let stderr = value
        .get("stderr")
        .and_then(ExactValue::as_str)
        .unwrap_or("")
        .to_string();
    (exit, stdout, stderr)
}

/// The interpreter reports a step outcome, not an OS process exit code, so a
/// prompt observation never claims one.
fn prompt_observation(exit: i32, text: &str, result: ExactValue) -> Observation {
    let mut obs = Observation::ran(exit, "", text).with_result(result);
    obs.exit_code = None;
    obs
}

fn observation_from_prompt_row(row: &ExactValue, step_id: &str) -> Observation {
    // The raw step outcome is the strongest evidence: it is what the
    // interpreter actually returned, independent of any check. Capture checks
    // are only a fallback for runtimes that do not persist step_details.
    if let Some(details) = row.get("step_details").and_then(ExactValue::as_array) {
        if let Some(detail) = details
            .iter()
            .find(|d| d.get("step_id").and_then(ExactValue::as_str) == Some(step_id))
        {
            if let Some(err) = detail.get("error") {
                if !matches!(err, ExactValue::Null) {
                    return prompt_observation(1, &stringify_exact_json(err), err.clone());
                }
            }
            if let Some(res) = detail.get("result") {
                return prompt_observation(0, "", res.clone());
            }
        }
    }

    let checks: &[ExactValue] = row
        .get("all_checks")
        .and_then(ExactValue::as_array)
        .or_else(|| row.get("failed_checks").and_then(ExactValue::as_array))
        .unwrap_or(&[]);
    let mut result = None;
    let mut error = None;
    for check in checks {
        if check.get("step_id").and_then(ExactValue::as_str) != Some(step_id) {
            continue;
        }
        let target = check
            .get("target")
            .and_then(ExactValue::as_str)
            .unwrap_or("result");
        let path = check.get("path").and_then(ExactValue::as_str).unwrap_or("");
        if !path.is_empty() {
            continue;
        }
        let Some(actual) = check.get("actual") else {
            continue;
        };
        if actual.get("missing").and_then(ExactValue::as_bool) == Some(true) {
            continue;
        }
        match target {
            "result" => result = Some(actual.clone()),
            "error" => error = Some(actual.clone()),
            _ => {}
        }
    }
    if let Some(err) = error {
        return prompt_observation(1, &stringify_exact_json(&err), err);
    }
    if let Some(res) = result {
        return prompt_observation(0, "", res);
    }

    let state = row.get("state").and_then(ExactValue::as_str).unwrap_or("");
    let note = row.get("note");
    let message = note
        .and_then(|n| n.get("message"))
        .and_then(ExactValue::as_str)
        .unwrap_or("");
    let code = note
        .and_then(|n| n.get("code"))
        .and_then(ExactValue::as_str)
        .unwrap_or("");
    let lower = message.to_lowercase();
    if code.contains("timeout") || lower.contains("timed out") || lower.contains("timeout") {
        return Observation::timed_out();
    }
    let reason = if !message.is_empty() {
        message.to_string()
    } else if !code.is_empty() {
        code.to_string()
    } else {
        format!("The interpreter did not report an observation for step {step_id} (state {state}).")
    };
    Observation::unavailable(reason)
}

// ---------------------------------------------------------------------------
// Comparison projection
// ---------------------------------------------------------------------------

fn normalize_lines(text: &str) -> String {
    text.replace("\r\n", "\n").replace('\r', "\n")
}

fn formatting_eq(a: &str, b: &str) -> bool {
    let a = normalize_lines(a);
    let b = normalize_lines(b);
    a.lines()
        .map(str::trim_end)
        .eq(b.lines().map(str::trim_end))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TextChannel {
    Value,
    Stdout,
    Stderr,
}

struct SideText {
    text: String,
    channel: TextChannel,
}

/// The text a side's result projects to, if it exposes text at all.
///
/// A CLI envelope projects to its stderr when the command failed and to its
/// stdout otherwise, which is the channel a person reads. Plain values project
/// through a small set of conventional answer keys; anything else stays
/// structured and is compared structurally.
fn side_text(result: Option<&ExactValue>) -> Option<SideText> {
    let value = result?;
    if value.get("exit_code").is_some()
        || value.get("stdout").is_some()
        || value.get("stderr").is_some()
    {
        let (exit, stdout, stderr) = envelope(value);
        if exit.unwrap_or(0) != 0 && !stderr.trim().is_empty() {
            return Some(SideText {
                text: stderr,
                channel: TextChannel::Stderr,
            });
        }
        return Some(SideText {
            text: stdout,
            channel: TextChannel::Stdout,
        });
    }
    if let Some(text) = value.as_str() {
        return Some(SideText {
            text: text.to_string(),
            channel: TextChannel::Value,
        });
    }
    for key in ["stdout", "output", "result", "value", "text", "answer"] {
        if let Some(ExactValue::String(text)) = value.get(key) {
            return Some(SideText {
                text: text.clone(),
                channel: TextChannel::Value,
            });
        }
    }
    None
}

/// A process exit code is only comparable when both sides have one, but a
/// failed code side with a same-text prompt answer is still a disagreement:
/// the code rejected the input while the prompt returned the text as a value.
/// Matching the code's own stderr means both sides rejected it the same way.
fn exit_disagreement(
    prompt: &Observation,
    code: &Observation,
    prompt_text: &SideText,
    code_text: &SideText,
) -> Option<Classification> {
    match (prompt.exit_code, code.exit_code) {
        (Some(pe), Some(ce)) if pe != ce => Some(Classification::Mismatch {
            fields: vec!["exit_code".to_string()],
        }),
        (None, Some(ce)) if ce != 0 && code_text.channel != TextChannel::Stderr => {
            Some(Classification::Mismatch {
                fields: vec!["exit_code".to_string()],
            })
        }
        (Some(pe), None) if pe != 0 && prompt_text.channel != TextChannel::Stderr => {
            Some(Classification::Mismatch {
                fields: vec!["exit_code".to_string()],
            })
        }
        _ => None,
    }
}

pub fn compare_observations(prompt: &Observation, code: &Observation) -> Classification {
    match prompt.state {
        ObservationState::InvalidInput => {
            return Classification::Invalid {
                side: Side::Prompt,
                reason: prompt.detail.clone().unwrap_or_default(),
            }
        }
        ObservationState::Unavailable => {
            return Classification::PromptUnavailable {
                reason: prompt.detail.clone().unwrap_or_default(),
            }
        }
        ObservationState::TimedOut => return Classification::TimedOut { side: Side::Prompt },
        ObservationState::Ran => {}
    }
    match code.state {
        ObservationState::InvalidInput => {
            return Classification::Invalid {
                side: Side::Code,
                reason: code.detail.clone().unwrap_or_default(),
            }
        }
        ObservationState::Unavailable => {
            return Classification::CodeUnavailable {
                reason: code.detail.clone().unwrap_or_default(),
            }
        }
        ObservationState::TimedOut => return Classification::TimedOut { side: Side::Code },
        ObservationState::Ran => {}
    }

    let prompt_text = side_text(prompt.result.as_ref());
    let code_text = side_text(code.result.as_ref());
    if let (Some(p), Some(c)) = (&prompt_text, &code_text) {
        if let Some(disagreement) = exit_disagreement(prompt, code, p, c) {
            return disagreement;
        }
        if normalize_lines(&p.text) == normalize_lines(&c.text) {
            return Classification::Agree;
        }
        if formatting_eq(&p.text, &c.text) {
            return Classification::AgreeFormatting;
        }
        return Classification::Mismatch {
            fields: vec!["output".to_string()],
        };
    }
    if prompt_text.is_some() != code_text.is_some() {
        return Classification::Unknown {
            reason: "one side exposed text and the other only a structure".to_string(),
        };
    }

    if let (Some(p), Some(c)) = (prompt.result.as_ref(), code.result.as_ref()) {
        if exact_deep_eq(p, c) {
            return Classification::Agree;
        }
        return Classification::Mismatch {
            fields: vec!["result".to_string()],
        };
    }

    Classification::Unknown {
        reason: "the two sides returned different observation shapes".to_string(),
    }
}

// ---------------------------------------------------------------------------
// Persistence and rendering
// ---------------------------------------------------------------------------

fn save_disagreeing_probes(
    root: &Path,
    groups: &[ProbeGroup],
    results: &[ProbeResult],
) -> Result<Vec<(String, usize)>, String> {
    let mut by_probe: BTreeMap<&str, &ProbePlan> = BTreeMap::new();
    for group in groups {
        for plan in &group.plans {
            by_probe.insert(plan.probe.id.as_str(), plan);
        }
    }

    let mut by_story: BTreeMap<String, Vec<&ProbeResult>> = BTreeMap::new();
    for result in results {
        if !matches!(
            result.classification,
            Classification::Mismatch { .. } | Classification::Intermittent { .. }
        ) {
            continue;
        }
        if let Some(plan) = by_probe.get(result.id.as_str()) {
            by_story.entry(plan.story.clone()).or_default().push(result);
        }
    }

    let mut saved: Vec<(String, usize)> = Vec::new();
    for (story, disagreeing) in by_story {
        let stem = Path::new(&story)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("story");
        // Discovery matches test files to Stories by basename, allowing dotted
        // suffixes, so `tempconv.probes.json` belongs to `tempconv`.
        let rel = format!("tests/{stem}.probes.json");
        let abs = root.join(&rel);
        let doc = if abs.is_file() {
            let text = fs::read_to_string(&abs).map_err(|e| e.to_string())?;
            parse_exact_json(&text).map_err(|e| format!("{rel}: {e}"))?
        } else {
            ExactValue::Object(vec![
                (
                    "schema_version".to_string(),
                    ExactValue::String("prompt-runtime.program-scenario.v1".to_string()),
                ),
                ("story_path".to_string(), ExactValue::String(story.clone())),
                ("criteria".to_string(), ExactValue::Array(Vec::new())),
                ("steps".to_string(), ExactValue::Array(Vec::new())),
            ])
        };

        let mut seen: BTreeSet<String> = BTreeSet::new();
        if let Some(steps) = doc.get("steps").and_then(ExactValue::as_array) {
            for step in steps {
                seen.insert(step_key(step));
            }
        }
        let mut steps: Vec<ExactValue> = doc
            .get("steps")
            .and_then(ExactValue::as_array)
            .map(|s| s.to_vec())
            .unwrap_or_default();
        let mut used_ids: BTreeSet<String> = steps
            .iter()
            .filter_map(|s| {
                s.get("step_id")
                    .and_then(ExactValue::as_str)
                    .map(str::to_string)
            })
            .collect();
        let mut next_id = steps.len() + 1;
        let mut added = 0usize;
        for result in &disagreeing {
            let Some(plan) = by_probe.get(result.id.as_str()) else {
                continue;
            };
            while used_ids.contains(&format!("probe-{next_id}")) {
                next_id += 1;
            }
            let step_id = format!("probe-{next_id}");
            next_id += 1;
            used_ids.insert(step_id.clone());
            let step = ExactValue::Object(vec![
                (
                    "step_id".to_string(),
                    ExactValue::String(step_id),
                ),
                (
                    "entry_path".to_string(),
                    ExactValue::String(plan.entry_path.clone()),
                ),
                (
                    "operation".to_string(),
                    ExactValue::String(plan.operation.clone()),
                ),
                ("input".to_string(), result.input.clone()),
                ("checks".to_string(), ExactValue::Array(Vec::new())),
            ]);
            if seen.insert(step_key(&step)) {
                steps.push(step);
                added += 1;
            }
        }
        if added == 0 {
            continue;
        }

        let entries: Vec<(String, ExactValue)> = doc
            .as_object()
            .unwrap_or(&[])
            .iter()
            .map(|(k, v)| {
                if k == "steps" {
                    ("steps".to_string(), ExactValue::Array(steps.clone()))
                } else {
                    (k.clone(), v.clone())
                }
            })
            .collect();
        let rendered = format!(
            "{}\n",
            stringify_exact_json_pretty(&ExactValue::Object(entries), 2)
        );
        let tmp = abs.with_extension("json.tmp");
        fs::write(&tmp, rendered).map_err(|e| e.to_string())?;
        fs::rename(&tmp, &abs).map_err(|e| e.to_string())?;
        saved.push((rel, added));
    }
    Ok(saved)
}

fn step_key(step: &ExactValue) -> String {
    format!(
        "{}\u{0}{}\u{0}{}",
        step.get("entry_path")
            .and_then(ExactValue::as_str)
            .unwrap_or(""),
        step.get("operation")
            .and_then(ExactValue::as_str)
            .unwrap_or(""),
        step.get("input")
            .map(stringify_exact_json)
            .unwrap_or_default()
    )
}

fn is_compared(classification: &Classification) -> bool {
    matches!(
        classification,
        Classification::Agree
            | Classification::AgreeFormatting
            | Classification::Mismatch { .. }
            | Classification::Intermittent { .. }
    )
}

fn render_text(
    receipt: &ProbeReceipt,
    skipped: &[Skipped],
    saved: &[(String, usize)],
    verbose: bool,
) -> String {
    let counts = receipt.counts();
    let mut lines = Vec::new();
    lines.push(format!(
        "Differential probe  seed {}  budget {}/step, {} total",
        receipt.seed, receipt.limits.max_per_step, receipt.limits.max_total
    ));
    lines.push(format!(
        "  generated {}  compared {}  agree {}  formatting {}  mismatch {}  intermittent {}",
        counts.generated,
        counts.compared,
        counts.agree,
        counts.agree_formatting,
        counts.mismatch,
        counts.intermittent
    ));
    lines.push(format!(
        "  prompt-unavailable {}  code-unavailable {}  timed-out {}  invalid {}  unknown {}",
        counts.prompt_unavailable,
        counts.code_unavailable,
        counts.timed_out,
        counts.invalid,
        counts.unknown
    ));

    let disagreements: Vec<&ProbeResult> = receipt
        .results
        .iter()
        .filter(|r| {
            matches!(
                r.classification,
                Classification::Mismatch { .. } | Classification::Intermittent { .. }
            )
        })
        .collect();
    if !disagreements.is_empty() {
        lines.push("Disagreements:".to_string());
        for result in disagreements {
            lines.push(format!(
                "  {}  step {}  {}  {}",
                label(&result.classification),
                result.base_step,
                origin_text(&result.origin),
                result.id
            ));
            lines.push(format!(
                "    input: {}",
                stringify_exact_json(&result.input)
            ));
            if let Some(prompt) = &result.prompt {
                lines.push(format!("    prompt: {}", observation_text(prompt)));
            }
            if let Some(code) = &result.code {
                lines.push(format!("    code:   {}", observation_text(code)));
            }
            if let Some(trace) = &result.minimization {
                if trace.reduced {
                    lines.push(format!(
                        "    minimized ({} evaluations): {}",
                        trace.evaluations,
                        stringify_exact_json(&trace.minimized)
                    ));
                }
            }
        }
    }
    if verbose {
        lines.push("All probes:".to_string());
        for result in &receipt.results {
            lines.push(format!(
                "  {}  {}  {}",
                label(&result.classification),
                result.id,
                stringify_exact_json(&result.input)
            ));
        }
    }
    if !skipped.is_empty() {
        lines.push("Skipped:".to_string());
        for skip in skipped {
            lines.push(format!("  {}: {}", skip.subject, skip.reason));
        }
    }
    for (path, count) in saved {
        lines.push(format!("Saved {count} disagreeing probe(s) to {path}."));
    }
    format!("{}\n", lines.join("\n"))
}

fn label(classification: &Classification) -> &'static str {
    match classification {
        Classification::Agree => "AGREE",
        Classification::AgreeFormatting => "FORMATTING",
        Classification::Mismatch { .. } => "MISMATCH",
        Classification::Intermittent { .. } => "INTERMITTENT",
        Classification::PromptUnavailable { .. } => "PROMPT-UNAVAILABLE",
        Classification::CodeUnavailable { .. } => "CODE-UNAVAILABLE",
        Classification::TimedOut { .. } => "TIMED-OUT",
        Classification::Invalid { .. } => "INVALID",
        Classification::Unknown { .. } => "UNKNOWN",
    }
}

fn origin_text(origin: &super::probe::ProbeOrigin) -> String {
    match origin {
        super::probe::ProbeOrigin::Boundary { path, label } => {
            format!("boundary {path} {label}")
        }
        super::probe::ProbeOrigin::Invalid { path, label } => {
            format!("invalid {path} {label}")
        }
        super::probe::ProbeOrigin::Seeded { seed } => format!("seeded {seed}"),
    }
}

fn observation_text(obs: &Observation) -> String {
    match obs.state {
        ObservationState::Unavailable => {
            format!("unavailable ({})", obs.detail.clone().unwrap_or_default())
        }
        ObservationState::InvalidInput => {
            format!("invalid input ({})", obs.detail.clone().unwrap_or_default())
        }
        ObservationState::TimedOut => "timed out".to_string(),
        ObservationState::Ran => {
            let mut parts = Vec::new();
            if let Some(exit) = obs.exit_code {
                if exit != 0 {
                    parts.push(format!("exit {exit}"));
                }
            }
            if let Some(result) = &obs.result {
                parts.push(stringify_exact_json(result));
            } else if !obs.stdout.is_empty() {
                parts.push(obs.stdout.clone());
            }
            if parts.is_empty() {
                parts.push("ran".to_string());
            }
            parts.join(" ")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compiled_test::probe::ProbeOrigin;

    fn exact(text: &str) -> ExactValue {
        parse_exact_json(text).expect("valid exact json")
    }

    fn same(actual: Option<&ExactValue>, expected: &ExactValue) -> bool {
        actual.is_some_and(|value| exact_deep_eq(value, expected))
    }

    fn same_owned(actual: Option<ExactValue>, expected: &ExactValue) -> bool {
        actual
            .as_ref()
            .is_some_and(|value| exact_deep_eq(value, expected))
    }

    fn plan(id: &str, base_step: &str, step_id: &str, input: &str) -> ProbePlan {
        ProbePlan {
            probe: Probe {
                id: id.to_string(),
                base_step: base_step.to_string(),
                input: exact(input),
                origin: ProbeOrigin::Boundary {
                    path: "/argv/0".to_string(),
                    label: "empty".to_string(),
                },
            },
            step_id: step_id.to_string(),
            story: "user_stories/tempconv.md".to_string(),
            entry_path: "prompts/tempconv.prompt.md".to_string(),
            operation: "convert".to_string(),
        }
    }

    fn base_doc() -> ExactValue {
        exact(
            r#"{
              "schema_version": "prompt-runtime.program-scenario.v1",
              "story_path": "user_stories/tempconv.md",
              "criteria": [
                {"id": "AC1", "text": "Converts a number."},
                {"id": "AC2", "text": "Rejects a non-number."}
              ],
              "initial_world": {"unit": "C"},
              "steps": [
                {
                  "step_id": "1",
                  "entry_path": "prompts/tempconv.prompt.md",
                  "operation": "convert",
                  "input": {"argv": ["0", "C", "F"]},
                  "model": "gpt-test",
                  "checks": []
                }
              ]
            }"#,
        )
    }

    fn mismatch_result(id: &str, input: &str) -> ProbeResult {
        ProbeResult {
            id: id.to_string(),
            base_step: "1".to_string(),
            origin: ProbeOrigin::Boundary {
                path: "/argv/0".to_string(),
                label: "empty".to_string(),
            },
            input: exact(input),
            classification: Classification::Mismatch {
                fields: vec!["output".to_string()],
            },
            prompt: Some(Observation::ran(0, "", "").with_result(exact(r#""32.9 F""#))),
            code: Some(Observation::ran(2, "", "not a number").with_result(exact(
                r#"{"exit_code":2,"stdout":"","stderr":"not a number"}"#,
            ))),
            minimization: None,
        }
    }

    #[test]
    fn probe_doc_replaces_input_keeps_base_fields_and_adds_capture_checks() {
        let plans = vec![plan(
            "p0-1",
            "1",
            "probe0",
            r#"{"argv": [""], "stdin": "x"}"#,
        )];
        let doc = build_probe_doc(&base_doc(), &plans);
        assert_eq!(
            doc.get("schema_version").and_then(ExactValue::as_str),
            Some("prompt-runtime.program-scenario.v1")
        );
        assert!(same(doc.get("initial_world"), &exact(r#"{"unit":"C"}"#)));
        assert_eq!(
            doc.get("criteria")
                .and_then(ExactValue::as_array)
                .map(|a| a.len()),
            Some(2)
        );
        let steps = doc
            .get("steps")
            .and_then(ExactValue::as_array)
            .expect("steps");
        assert_eq!(steps.len(), 1);
        assert_eq!(
            steps[0].get("step_id").and_then(ExactValue::as_str),
            Some("probe0")
        );
        assert!(same(
            steps[0].get("input"),
            &exact(r#"{"argv": [""], "stdin": "x"}"#)
        ));
        assert_eq!(
            steps[0].get("model").and_then(ExactValue::as_str),
            Some("gpt-test")
        );
        let checks = steps[0]
            .get("checks")
            .and_then(ExactValue::as_array)
            .expect("checks");
        assert_eq!(checks.len(), 2);
        assert_eq!(
            checks[0].get("op").and_then(ExactValue::as_str),
            Some("not_equals")
        );
        assert_eq!(
            checks[0].get("criterion_id").and_then(ExactValue::as_str),
            Some("AC1")
        );
        assert_eq!(
            checks[1].get("target").and_then(ExactValue::as_str),
            Some("error")
        );
    }

    #[test]
    fn probe_doc_gives_every_criterion_a_check_when_probes_outnumber_criteria() {
        let plans: Vec<ProbePlan> = (0..4)
            .map(|i| {
                plan(
                    &format!("p{i}-1"),
                    "1",
                    &format!("probe{i}"),
                    r#"{"argv": ["x"]}"#,
                )
            })
            .collect();
        let doc = build_probe_doc(&base_doc(), &plans);
        let steps = doc
            .get("steps")
            .and_then(ExactValue::as_array)
            .expect("steps");
        let seen: BTreeSet<String> = steps
            .iter()
            .flat_map(|s| {
                s.get("checks")
                    .and_then(ExactValue::as_array)
                    .map(|checks| checks.to_vec())
                    .unwrap_or_default()
            })
            .filter_map(|c| {
                c.get("criterion_id")
                    .and_then(ExactValue::as_str)
                    .map(String::from)
            })
            .collect();
        assert_eq!(seen, BTreeSet::from(["AC1".to_string(), "AC2".to_string()]));
    }

    #[test]
    fn probe_doc_omits_expected_error_so_an_error_is_observed() {
        let mut doc = base_doc();
        if let ExactValue::Object(entries) = &mut doc {
            if let ExactValue::Array(steps) = &mut entries[3].1 {
                if let ExactValue::Object(step) = &mut steps[0] {
                    step.push((
                        "expected_error".to_string(),
                        ExactValue::String("boom".to_string()),
                    ));
                }
            }
        }
        let plans = vec![plan("p0-1", "1", "probe0", r#"{"argv": ["x"]}"#)];
        let built = build_probe_doc(&doc, &plans);
        let step = &built.get("steps").and_then(ExactValue::as_array).unwrap()[0];
        assert!(!step.has_key("expected_error"));
    }

    #[test]
    fn contains_ref_is_conservative_about_nested_inputs() {
        assert!(contains_ref(&exact(r#"{"argv": [{"$ref": "prior"}]}"#)));
        assert!(contains_ref(&exact(r#"{"$ref": "/state/counter"}"#)));
        assert!(!contains_ref(&exact(r#"{"argv": ["plain"]}"#)));
    }

    #[test]
    fn classification_agrees_on_identical_text() {
        let prompt = Observation::ran(0, "", "").with_result(exact(r#""5""#));
        let code = Observation::ran(0, "5", "").with_result(exact(r#""5""#));
        assert!(matches!(
            compare_observations(&prompt, &code),
            Classification::Agree
        ));
    }

    #[test]
    fn classification_separates_formatting_from_behavior() {
        let prompt = Observation::ran(0, "", "").with_result(exact(r#""a\nb""#));
        let code = Observation::ran(0, "", "").with_result(exact(r#""a\r\nb\r\n""#));
        assert!(matches!(
            compare_observations(&prompt, &code),
            Classification::AgreeFormatting
        ));
    }

    #[test]
    fn classification_reports_text_mismatch() {
        let mut prompt = Observation::ran(0, "", "").with_result(exact(r#""32.9 F""#));
        prompt.exit_code = None;
        let code = Observation::ran(2, "", "not a number: .5").with_result(exact(
            r#"{"exit_code":2,"stdout":"","stderr":"not a number: .5"}"#,
        ));
        match compare_observations(&prompt, &code) {
            Classification::Mismatch { fields } => assert_eq!(fields, vec!["output".to_string()]),
            other => panic!("expected mismatch, got {other:?}"),
        }
    }

    #[test]
    fn classification_agrees_when_both_sides_reject_the_same_input() {
        let mut prompt = Observation::ran(0, "", "").with_result(exact(r#""not a number: +5""#));
        prompt.exit_code = None;
        let code = Observation::ran(2, "", "not a number: +5").with_result(exact(
            r#"{"exit_code":2,"stdout":"","stderr":"not a number: +5"}"#,
        ));
        assert!(matches!(
            compare_observations(&prompt, &code),
            Classification::Agree
        ));
    }

    #[test]
    fn classification_never_treats_a_missing_side_as_agreement() {
        let prompt = Observation::unavailable("no interpreter credentials");
        let code = Observation::ran(0, "5", "").with_result(exact(r#""5""#));
        match compare_observations(&prompt, &code) {
            Classification::PromptUnavailable { reason } => {
                assert!(reason.contains("credentials"))
            }
            other => panic!("expected prompt-unavailable, got {other:?}"),
        }
        let prompt = Observation::ran(0, "", "").with_result(exact(r#""5""#));
        let code = Observation::unavailable("no code command");
        assert!(matches!(
            compare_observations(&prompt, &code),
            Classification::CodeUnavailable { .. }
        ));
    }

    #[test]
    fn classification_compares_structured_results_exactly() {
        let prompt = Observation::ran(0, "", "").with_result(exact(r#"{"sum": 5}"#));
        let code = Observation::ran(0, "", "").with_result(exact(r#"{"sum": 5}"#));
        assert!(matches!(
            compare_observations(&prompt, &code),
            Classification::Agree
        ));
        let code = Observation::ran(0, "", "").with_result(exact(r#"{"sum": 6}"#));
        assert!(matches!(
            compare_observations(&prompt, &code),
            Classification::Mismatch { .. }
        ));
    }

    #[test]
    fn prompt_row_reads_actuals_from_capture_checks() {
        let row = exact(
            r#"{
              "state": "failed",
              "all_checks": [
                {"step_id": "probe0", "target": "result", "path": "", "op": "not_equals", "actual": {"argv": [""]}},
                {"step_id": "probe0", "target": "error", "path": "", "op": "not_equals", "actual": {"missing": true}}
              ]
            }"#,
        );
        let obs = observation_from_prompt_row(&row, "probe0");
        assert_eq!(obs.state, ObservationState::Ran);
        assert!(same_owned(obs.result, &exact(r#"{"argv": [""]}"#)));
    }

    #[test]
    fn prompt_row_falls_back_to_step_details_for_a_missing_check() {
        let row = exact(
            r#"{"state": "passed", "step_details": [{"step_id": "probe0", "result": {"sum": 5}}]}"#,
        );
        let obs = observation_from_prompt_row(&row, "probe0");
        assert_eq!(obs.state, ObservationState::Ran);
        assert!(same_owned(obs.result, &exact(r#"{"sum": 5}"#)));
    }

    #[test]
    fn prompt_row_reports_unavailable_with_its_reason() {
        let row = exact(
            r#"{"state": "not_run", "note": {"code": "no-auth", "message": "Sign in first."}}"#,
        );
        let obs = observation_from_prompt_row(&row, "probe0");
        assert_eq!(obs.state, ObservationState::Unavailable);
        assert_eq!(obs.detail.as_deref(), Some("Sign in first."));
    }

    #[test]
    fn code_outcome_keeps_exit_stdout_and_stderr() {
        let outcome = TransportOutcome::Ok {
            result: exact(r#"{"exit_code": 0, "stdout": "5\n", "stderr": ""}"#),
        };
        let obs = observation_from_code(&outcome);
        assert_eq!(obs.state, ObservationState::Ran);
        assert_eq!(obs.exit_code, Some(0));
        assert!(same_owned(
            obs.result,
            &exact(r#"{"exit_code": 0, "stdout": "5\n", "stderr": ""}"#)
        ));
    }

    #[test]
    fn save_probes_preserves_existing_steps_and_deduplicates() {
        let dir = std::env::temp_dir().join(format!(
            "pdd-probe-save-{}-{}",
            std::process::id(),
            next_token()
        ));
        fs::create_dir_all(dir.join("tests")).expect("temp dir");
        let existing = r#"{
          "schema_version": "prompt-runtime.program-scenario.v1",
          "story_path": "user_stories/tempconv.md",
          "criteria": [],
          "steps": [
            {"step_id": "old", "entry_path": "prompts/tempconv.prompt.md", "operation": "convert", "input": {"argv": ["1"]}, "checks": []}
          ]
        }"#;
        fs::write(dir.join("tests/tempconv.probes.json"), existing).expect("seed");

        let group = ProbeGroup {
            doc: base_doc(),
            plans: vec![
                plan("p0-1", "1", "probe0", r#"{"argv": ["1"]}"#),
                plan("p1-1", "1", "probe1", r#"{"argv": ["2"]}"#),
            ],
        };
        let results = vec![
            mismatch_result("p0-1", r#"{"argv": ["1"]}"#),
            mismatch_result("p1-1", r#"{"argv": ["2"]}"#),
        ];
        let saved = save_disagreeing_probes(&dir, &[group], &results).expect("save");
        assert_eq!(saved.len(), 1, "one Story file");
        assert_eq!(saved[0].1, 1, "the existing input is a duplicate");

        let text = fs::read_to_string(dir.join("tests/tempconv.probes.json")).expect("read");
        let doc = exact(&text);
        let steps = doc
            .get("steps")
            .and_then(ExactValue::as_array)
            .expect("steps");
        assert_eq!(steps.len(), 2);
        assert_eq!(
            steps[0].get("step_id").and_then(ExactValue::as_str),
            Some("old")
        );
        assert!(same(steps[1].get("input"), &exact(r#"{"argv": ["2"]}"#)));
        assert!(steps[1]
            .get("checks")
            .and_then(ExactValue::as_array)
            .unwrap()
            .is_empty());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn save_probes_writes_nothing_when_there_is_no_disagreement() {
        let dir = std::env::temp_dir().join(format!(
            "pdd-probe-none-{}-{}",
            std::process::id(),
            next_token()
        ));
        fs::create_dir_all(&dir).expect("temp dir");
        let group = ProbeGroup {
            doc: base_doc(),
            plans: vec![plan("p0-1", "1", "probe0", r#"{"argv": [""]}"#)],
        };
        let mut result = mismatch_result("p0-1", r#"{"argv": [""]}"#);
        result.classification = Classification::Agree;
        assert!(save_disagreeing_probes(&dir, &[group], &[result])
            .expect("save")
            .is_empty());
        assert!(!dir.join("tests/tempconv.probes.json").exists());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn classification_does_not_agree_when_code_failed_with_matching_stdout() {
        let mut prompt = Observation::ran(0, "", "").with_result(exact(r#""5""#));
        prompt.exit_code = None;
        let code = Observation::ran(2, "5", "")
            .with_result(exact(r#"{"exit_code":2,"stdout":"5","stderr":""}"#));
        match compare_observations(&prompt, &code) {
            Classification::Mismatch { fields } => {
                assert_eq!(fields, vec!["exit_code".to_string()])
            }
            other => panic!("expected an exit-code mismatch, got {other:?}"),
        }
    }

    #[test]
    fn classification_is_unknown_when_only_one_side_exposes_text() {
        let prompt = Observation::ran(0, "", "").with_result(exact(r#"{"items": [1, 2]}"#));
        let code = Observation::ran(0, "", "")
            .with_result(exact(r#"{"exit_code":0,"stdout":"items","stderr":""}"#));
        assert!(matches!(
            compare_observations(&prompt, &code),
            Classification::Unknown { .. }
        ));
    }

    #[test]
    fn prompt_row_prefers_the_raw_step_result_over_capture_checks() {
        let row = exact(
            r#"{
              "state": "passed",
              "step_details": [{"step_id": "probe0", "result": {"sum": 5}}],
              "all_checks": [
                {"step_id": "probe0", "target": "result", "path": "", "op": "not_equals", "actual": {"sum": 999}}
              ]
            }"#,
        );
        let obs = observation_from_prompt_row(&row, "probe0");
        assert!(same_owned(obs.result, &exact(r#"{"sum": 5}"#)));
    }

    #[test]
    fn prompt_row_never_turns_a_missing_actual_into_a_result() {
        let row = exact(
            r#"{
              "state": "not_run",
              "note": {"code": "no-verdict", "message": "No verdict."},
              "all_checks": [
                {"step_id": "probe0", "target": "result", "path": "", "op": "not_equals", "actual": {"missing": true}}
              ]
            }"#,
        );
        let obs = observation_from_prompt_row(&row, "probe0");
        assert_eq!(obs.state, ObservationState::Unavailable);
    }
}
