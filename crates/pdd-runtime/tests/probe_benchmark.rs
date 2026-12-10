//! Deterministic offline benchmark for the differential probe engine (#3762).
//!
//! Every case defines a prompt behavior, a code behavior and a hand-written
//! held-out defect list. The benchmark compares input-generation strategies on
//! the same cases and keeps the complete raw matrix. It measures the engine,
//! not a language model: no interpreter runs and no model call is made, which
//! the report states explicitly. Rule-guided probing is recorded as
//! unavailable because this harness has no model executor.

use pdd_runtime::compiled_test::exact_json::{
    parse_exact_json, stringify_exact_json, BigInt, ExactValue,
};
use pdd_runtime::compiled_test::probe::{
    generate_probes, minimize_input, schema_admits, Classification, Observation, ProbeLimits,
};
use pdd_runtime::compiled_test::probe_run::compare_observations;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

// ---------------------------------------------------------------------------
// Cases
// ---------------------------------------------------------------------------

struct Case {
    name: &'static str,
    category: &'static str,
    base_step: &'static str,
    input: &'static str,
    schema: &'static str,
    prompt: fn(&ExactValue) -> Observation,
    code: fn(&ExactValue) -> Observation,
    /// Inputs where the two sides disagree. Defined by hand from the intended
    /// behavior, never by running the generator.
    defects: &'static [&'static str],
}

fn exact(text: &str) -> ExactValue {
    parse_exact_json(text).expect("valid exact JSON in the benchmark")
}

fn str_of(value: &ExactValue, key: &str) -> Option<String> {
    value
        .get(key)
        .and_then(ExactValue::as_str)
        .map(String::from)
}

fn text_obs(text: impl Into<String>) -> Observation {
    let text = text.into();
    Observation::ran(0, text.clone(), "").with_result(ExactValue::String(text))
}

fn value_obs(value: ExactValue) -> Observation {
    Observation::ran(0, "", "").with_result(value)
}

fn error_obs(text: &str) -> Observation {
    Observation::ran(1, "", text).with_result(ExactValue::String(text.to_string()))
}

fn cli_obs(exit: i32, stdout: &str, stderr: &str) -> Observation {
    Observation::ran(exit, "", "").with_result(ExactValue::Object(vec![
        (
            "exit_code".to_string(),
            ExactValue::Int(BigInt::from_i64(exit as i64)),
        ),
        ("stdout".to_string(), ExactValue::String(stdout.to_string())),
        ("stderr".to_string(), ExactValue::String(stderr.to_string())),
    ]))
}

fn int_of(value: &ExactValue, key: &str) -> Option<i64> {
    value
        .get(key)
        .and_then(ExactValue::as_exact_bigint)
        .and_then(|b| b.to_decimal_string().parse::<i64>().ok())
}

fn items_of(value: &ExactValue) -> Vec<i64> {
    value
        .get("items")
        .and_then(ExactValue::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(|v| v.as_exact_bigint())
                .filter_map(|b| b.to_decimal_string().parse::<i64>().ok())
                .collect()
        })
        .unwrap_or_default()
}

// Numeric parsing: the prompt accepts ".5" and "5."; the code needs a digit on
// both sides of the point.
fn numeric_prompt(input: &ExactValue) -> Observation {
    let raw = str_of(input, "value").unwrap_or_default();
    match raw.parse::<f64>() {
        Ok(n) if raw.chars().any(|c| c.is_ascii_digit()) => text_obs(format!("{n}")),
        _ => error_obs(&format!("not a number: {raw}")),
    }
}
fn numeric_code(input: &ExactValue) -> Observation {
    let raw = str_of(input, "value").unwrap_or_default();
    // Requires a digit on both sides of an optional single point.
    let body = raw.strip_prefix('-').unwrap_or(&raw);
    let strict = !body.is_empty()
        && body.chars().filter(|c| *c == '.').count() <= 1
        && body.chars().all(|c| c.is_ascii_digit() || c == '.')
        && body.starts_with(|c: char| c.is_ascii_digit())
        && body.ends_with(|c: char| c.is_ascii_digit());
    if strict {
        cli_obs(0, &format!("{}", raw.parse::<f64>().unwrap_or(0.0)), "")
    } else {
        cli_obs(2, "", &format!("not a number: {raw}"))
    }
}

// Boundary: the prompt allows zero, the code requires a positive count.
fn boundary_prompt(input: &ExactValue) -> Observation {
    match int_of(input, "count") {
        Some(n) if n >= 0 => text_obs(format!("count {n}")),
        Some(n) => error_obs(&format!("negative count: {n}")),
        None => error_obs("count is not an integer"),
    }
}
fn boundary_code(input: &ExactValue) -> Observation {
    match int_of(input, "count") {
        Some(n) if n > 0 => cli_obs(0, &format!("count {n}"), ""),
        Some(n) => cli_obs(2, "", &format!("invalid count: {n}")),
        None => cli_obs(2, "", "count is not an integer"),
    }
}

// Invalid input: both sides reject an unknown mode the same way.
fn mode_prompt(input: &ExactValue) -> Observation {
    match str_of(input, "mode").as_deref() {
        Some("fast" | "slow") => text_obs("accepted"),
        Some(other) => error_obs(&format!("bad mode: {other}")),
        None => error_obs("mode missing"),
    }
}
fn mode_code(input: &ExactValue) -> Observation {
    match str_of(input, "mode").as_deref() {
        Some("fast" | "slow") => cli_obs(0, "accepted", ""),
        Some(other) => cli_obs(2, "", &format!("bad mode: {other}")),
        None => cli_obs(2, "", "mode missing"),
    }
}

// Structured object: the prompt tolerates a missing age, the code requires it.
fn structured_prompt(input: &ExactValue) -> Observation {
    let user = input.get("user").cloned().unwrap_or(ExactValue::Null);
    match str_of(&user, "name") {
        Some(name) => match int_of(&user, "age") {
            Some(age) => text_obs(format!("{name}:{age}")),
            None => text_obs(name),
        },
        None => error_obs("name missing"),
    }
}
fn structured_code(input: &ExactValue) -> Observation {
    let user = input.get("user").cloned().unwrap_or(ExactValue::Null);
    match (str_of(&user, "name"), int_of(&user, "age")) {
        (Some(name), Some(age)) => cli_obs(0, &format!("{name}:{age}"), ""),
        (Some(_), None) => cli_obs(2, "", "age missing"),
        (None, _) => cli_obs(2, "", "name missing"),
    }
}

// Unicode: the code drops non-ASCII characters.
fn unicode_prompt(input: &ExactValue) -> Observation {
    text_obs(str_of(input, "text").unwrap_or_default())
}
fn unicode_code(input: &ExactValue) -> Observation {
    let raw = str_of(input, "text").unwrap_or_default();
    cli_obs(
        0,
        &raw.chars().filter(char::is_ascii).collect::<String>(),
        "",
    )
}

// Stateful shape: the prompt sums the list, the code returns its last item.
fn array_prompt(input: &ExactValue) -> Observation {
    let items = items_of(input);
    match items.len() {
        0 => error_obs("empty list"),
        1 => text_obs(format!("last {}", items[0])),
        _ => text_obs(format!("sum {}", items.iter().sum::<i64>())),
    }
}
fn array_code(input: &ExactValue) -> Observation {
    match items_of(input).last() {
        Some(last) => cli_obs(0, &format!("last {last}"), ""),
        None => cli_obs(2, "", "empty list"),
    }
}

// Error handling: the prompt refuses an empty path; the code accepts it.
fn path_prompt(input: &ExactValue) -> Observation {
    match str_of(input, "path") {
        Some(path) if !path.is_empty() => text_obs(format!("read {path}")),
        _ => error_obs("path must not be empty"),
    }
}
fn path_code(input: &ExactValue) -> Observation {
    let path = str_of(input, "path").unwrap_or_default();
    cli_obs(0, &format!("read {path}"), "")
}

// Timeout: a slow input never returns on the prompt side.
fn timeout_prompt(input: &ExactValue) -> Observation {
    if input.get("slow").and_then(ExactValue::as_bool) == Some(true) {
        Observation::timed_out()
    } else {
        text_obs("ok")
    }
}
fn timeout_code(_input: &ExactValue) -> Observation {
    cli_obs(0, "ok", "")
}

// Equivalent behavior.
fn same_prompt(_input: &ExactValue) -> Observation {
    text_obs("same")
}
fn same_code(_input: &ExactValue) -> Observation {
    cli_obs(0, "same", "")
}

// Formatting-only difference.
fn crlf_prompt(_input: &ExactValue) -> Observation {
    text_obs("5\r\n")
}
fn lf_code(_input: &ExactValue) -> Observation {
    cli_obs(0, "5\n", "")
}

// Ambiguous shapes: an object versus text for the same input.
fn object_prompt(input: &ExactValue) -> Observation {
    value_obs(ExactValue::Object(vec![(
        "value".to_string(),
        input.get("n").cloned().unwrap_or(ExactValue::Null),
    )]))
}
fn scalar_code(input: &ExactValue) -> Observation {
    cli_obs(
        0,
        &stringify_exact_json(input.get("n").unwrap_or(&ExactValue::Null)),
        "",
    )
}

// Numeric precision: the prompt keeps exact text, the code rounds through f64.
fn precision_prompt(input: &ExactValue) -> Observation {
    text_obs(str_of(input, "n").unwrap_or_default())
}
fn precision_code(input: &ExactValue) -> Observation {
    let raw = str_of(input, "n").unwrap_or_default();
    let rounded = raw.parse::<f64>().unwrap_or(0.0);
    cli_obs(0, &format!("{rounded}"), "")
}

const CASES: &[Case] = &[
    Case {
        name: "numeric-parsing",
        category: "numeric parsing",
        base_step: "convert",
        input: r#"{"value":"1.5"}"#,
        schema: r#"{"type":"object","properties":{"value":{"type":"string"}},"required":["value"],"additionalProperties":false}"#,
        prompt: numeric_prompt,
        code: numeric_code,
        defects: &[r#"{"value":".5"}"#, r#"{"value":"5."}"#],
    },
    Case {
        name: "boundary-count",
        category: "boundary conditions",
        base_step: "count",
        input: r#"{"count":2}"#,
        schema: r#"{"type":"object","properties":{"count":{"type":"integer"}},"required":["count"],"additionalProperties":false}"#,
        prompt: boundary_prompt,
        code: boundary_code,
        defects: &[r#"{"count":0}"#, r#"{"count":-1}"#],
    },
    Case {
        name: "invalid-mode",
        category: "invalid inputs",
        base_step: "mode",
        input: r#"{"mode":"fast"}"#,
        schema: r#"{"type":"object","properties":{"mode":{"type":"string","enum":["fast","slow"]}},"required":["mode"],"additionalProperties":false}"#,
        prompt: mode_prompt,
        code: mode_code,
        defects: &[],
    },
    Case {
        name: "structured-user",
        category: "structured objects",
        base_step: "user",
        input: r#"{"user":{"name":"a","age":1}}"#,
        schema: r#"{"type":"object","properties":{"user":{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},"required":["name"],"additionalProperties":false}},"required":["user"],"additionalProperties":false}"#,
        prompt: structured_prompt,
        code: structured_code,
        defects: &[r#"{"user":{"name":"a"}}"#],
    },
    Case {
        name: "unicode-text",
        category: "unicode",
        base_step: "echo",
        input: r#"{"text":"abc"}"#,
        schema: r#"{"type":"object","properties":{"text":{"type":"string"}},"required":["text"],"additionalProperties":false}"#,
        prompt: unicode_prompt,
        code: unicode_code,
        defects: &[r#"{"text":"café"}"#, r#"{"text":"héllo wörld"}"#],
    },
    Case {
        name: "array-shape",
        category: "stateful behavior",
        base_step: "items",
        input: r#"{"items":[1]}"#,
        schema: r#"{"type":"object","properties":{"items":{"type":"array","items":{"type":"integer"}}},"required":["items"],"additionalProperties":false}"#,
        prompt: array_prompt,
        code: array_code,
        defects: &[r#"{"items":[1,1]}"#],
    },
    Case {
        name: "empty-path",
        category: "error handling",
        base_step: "read",
        input: r#"{"path":"/tmp/x"}"#,
        schema: r#"{"type":"object","properties":{"path":{"type":"string"}},"required":["path"],"additionalProperties":false}"#,
        prompt: path_prompt,
        code: path_code,
        defects: &[r#"{"path":""}"#],
    },
    Case {
        name: "slow-input",
        category: "timeouts",
        base_step: "wait",
        input: r#"{"slow":false}"#,
        schema: r#"{"type":"object","properties":{"slow":{"type":"boolean"}},"required":["slow"],"additionalProperties":false}"#,
        prompt: timeout_prompt,
        code: timeout_code,
        defects: &[r#"{"slow":true}"#],
    },
    Case {
        name: "equivalent",
        category: "equivalent behavior",
        base_step: "same",
        input: r#"{"x":1}"#,
        schema: r#"{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"],"additionalProperties":false}"#,
        prompt: same_prompt,
        code: same_code,
        defects: &[],
    },
    Case {
        name: "formatting-only",
        category: "formatting differences",
        base_step: "format",
        input: r#"{"n":1}"#,
        schema: r#"{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"],"additionalProperties":false}"#,
        prompt: crlf_prompt,
        code: lf_code,
        defects: &[],
    },
    Case {
        name: "ambiguous-shape",
        category: "ambiguous specifications",
        base_step: "shape",
        input: r#"{"n":1}"#,
        schema: r#"{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"],"additionalProperties":false}"#,
        prompt: object_prompt,
        code: scalar_code,
        defects: &[],
    },
    Case {
        name: "numeric-precision",
        category: "numeric parsing",
        base_step: "exact",
        input: r#"{"n":"1"}"#,
        schema: r#"{"type":"object","properties":{"n":{"type":"string"}},"required":["n"],"additionalProperties":false}"#,
        prompt: precision_prompt,
        code: precision_code,
        defects: &[r#"{"n":"9007199254740993"}"#],
    },
];

// ---------------------------------------------------------------------------
// Input strategies
// ---------------------------------------------------------------------------

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }

    fn pick<'a, T>(&mut self, items: &'a [T]) -> Option<&'a T> {
        if items.is_empty() {
            None
        } else {
            items.get((self.next() as usize) % items.len())
        }
    }
}

fn walk_paths(value: &ExactValue, path: &mut Vec<String>, out: &mut Vec<Vec<String>>) {
    out.push(path.clone());
    match value {
        ExactValue::Object(entries) => {
            for (key, child) in entries {
                path.push(key.clone());
                walk_paths(child, path, out);
                path.pop();
            }
        }
        ExactValue::Array(items) => {
            for (index, child) in items.iter().enumerate() {
                path.push(index.to_string());
                walk_paths(child, path, out);
                path.pop();
            }
        }
        _ => {}
    }
}

fn get_at<'a>(value: &'a ExactValue, path: &[String]) -> Option<&'a ExactValue> {
    let mut current = value;
    for part in path {
        current = match current {
            ExactValue::Object(_) => current.get(part)?,
            ExactValue::Array(items) => items.get(part.parse::<usize>().ok()?)?,
            _ => return None,
        };
    }
    Some(current)
}

fn random_scalar(rng: &mut Lcg) -> ExactValue {
    // A generic pool: the baseline must not be tuned to the held-out defects.
    let pool = [
        r#""""#, r#""0""#, r#""1""#, r#""x""#, "0", "1", "-1", "true", "false", "null",
    ];
    exact(rng.pick(&pool).copied().unwrap_or("null"))
}

fn mutated(base: &ExactValue, rng: &mut Lcg) -> ExactValue {
    let mut paths = Vec::new();
    walk_paths(base, &mut Vec::new(), &mut paths);
    let path = rng.pick(&paths).cloned().unwrap_or_default();
    // Rebuild the document, replacing the chosen node.
    fn rebuild(value: &ExactValue, path: &[String], rng: &mut Lcg) -> ExactValue {
        if path.is_empty() {
            return match value {
                ExactValue::Object(entries) if !entries.is_empty() && rng.next() % 2 == 0 => {
                    let drop = (rng.next() as usize) % entries.len();
                    ExactValue::Object(
                        entries
                            .iter()
                            .enumerate()
                            .filter(|(i, _)| *i != drop)
                            .map(|(_, (k, v))| (k.clone(), v.clone()))
                            .collect(),
                    )
                }
                ExactValue::Array(items) if !items.is_empty() && rng.next() % 2 == 0 => {
                    ExactValue::Array(items[..items.len() - 1].to_vec())
                }
                _ => random_scalar(rng),
            };
        }
        let head = &path[0];
        match value {
            ExactValue::Object(entries) => ExactValue::Object(
                entries
                    .iter()
                    .map(|(k, v)| {
                        if k == head {
                            (k.clone(), rebuild(v, &path[1..], rng))
                        } else {
                            (k.clone(), v.clone())
                        }
                    })
                    .collect(),
            ),
            ExactValue::Array(items) => {
                let index = head.parse::<usize>().unwrap_or(0);
                ExactValue::Array(
                    items
                        .iter()
                        .enumerate()
                        .map(|(i, v)| {
                            if i == index {
                                rebuild(v, &path[1..], rng)
                            } else {
                                v.clone()
                            }
                        })
                        .collect(),
                )
            }
            _ => value.clone(),
        }
    }
    rebuild(base, &path, rng)
}

fn random_inputs(case: &Case, count: usize, seed: u64) -> Vec<ExactValue> {
    let base = exact(case.input);
    let schema: Value = serde_json::from_str(case.schema).unwrap();
    let mut rng = Lcg(seed);
    let mut out = vec![base.clone()];
    let mut guard = 0;
    while out.len() < count && guard < count * 20 {
        guard += 1;
        let candidate = mutated(&base, &mut rng);
        if schema_admits(&schema, &candidate)
            && !out
                .iter()
                .any(|v| stringify_exact_json(v) == stringify_exact_json(&candidate))
        {
            out.push(candidate);
        }
    }
    out
}

fn schema_inputs(case: &Case, seed: u64, max: usize) -> Vec<ExactValue> {
    let base = exact(case.input);
    let schema: Value = serde_json::from_str(case.schema).unwrap();
    let limits = ProbeLimits {
        max_per_step: max,
        max_total: max,
        ..ProbeLimits::default()
    };
    generate_probes(case.base_step, &base, &schema, seed, &limits)
        .into_iter()
        .map(|probe| probe.input)
        .collect()
}

fn dedupe(inputs: Vec<ExactValue>) -> Vec<ExactValue> {
    let mut seen = BTreeSet::new();
    inputs
        .into_iter()
        .filter(|v| seen.insert(stringify_exact_json(v)))
        .collect()
}

fn strategy_inputs(case: &Case, strategy: &str) -> Option<Vec<ExactValue>> {
    match strategy {
        "story-only" => Some(vec![exact(case.input)]),
        "random" => Some(random_inputs(case, 8, 0x5eed)),
        "schema" => Some(schema_inputs(case, 0, 8)),
        "schema-minimized" => Some(schema_inputs(case, 0, 8)),
        "combined" => Some(dedupe(
            schema_inputs(case, 0, 8)
                .into_iter()
                .chain(schema_inputs(case, 7, 8))
                .chain(random_inputs(case, 8, 0x5eed))
                .collect(),
        )),
        "rule-guided" => None,
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Evaluation
// ---------------------------------------------------------------------------

const STRATEGIES: &[&str] = &[
    "story-only",
    "random",
    "schema",
    "schema-minimized",
    "combined",
    "rule-guided",
];

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Metrics {
    evaluated: usize,
    discovered: usize,
    extra_discoveries: usize,
    missed: usize,
    false_positives: usize,
    repeated: usize,
    minimized: usize,
    minimized_still_mismatch: usize,
    model_calls: usize,
}

struct RawRow {
    case: &'static str,
    category: &'static str,
    strategy: &'static str,
    input: String,
    classification: &'static str,
    held_out_defect: bool,
    false_positive: bool,
    minimized: Option<String>,
    minimized_still_mismatch: bool,
}

fn label(classification: &Classification) -> &'static str {
    match classification {
        Classification::Agree => "agree",
        Classification::AgreeFormatting => "agree-formatting",
        Classification::Mismatch { .. } => "mismatch",
        Classification::Intermittent { .. } => "intermittent",
        Classification::PromptUnavailable { .. } => "prompt-unavailable",
        Classification::CodeUnavailable { .. } => "code-unavailable",
        Classification::TimedOut { .. } => "timed-out",
        Classification::Invalid { .. } => "invalid",
        Classification::Unknown { .. } => "unknown",
    }
}

fn evaluate(case: &Case, strategy: &'static str, raw: &mut Vec<RawRow>) -> Option<Metrics> {
    let inputs = strategy_inputs(case, strategy)?;
    let defects: BTreeSet<String> = case
        .defects
        .iter()
        .map(|text| stringify_exact_json(&exact(text)))
        .collect();
    let mut metrics = Metrics::default();
    let mut hit: BTreeSet<String> = BTreeSet::new();
    for input in inputs {
        let key = stringify_exact_json(&input);
        let prompt = (case.prompt)(&input);
        let code = (case.code)(&input);
        let classification = compare_observations(&prompt, &code);
        metrics.evaluated += 1;
        let held_out = defects.contains(&key);
        let changes = prompt.signature() != code.signature();
        // A timeout is a real divergence even though it is not a behavioral
        // mismatch with a comparable answer.
        let divergence = matches!(
            classification,
            Classification::Mismatch { .. }
                | Classification::Intermittent { .. }
                | Classification::TimedOut { .. }
        );
        let false_positive = matches!(classification, Classification::Mismatch { .. }) && !changes;
        if false_positive {
            metrics.false_positives += 1;
        }
        if held_out && divergence {
            if !hit.insert(key.clone()) {
                metrics.repeated += 1;
            } else {
                metrics.discovered += 1;
            }
        } else if divergence {
            metrics.extra_discoveries += 1;
        }
        let mut minimized = None;
        let mut minimized_still_mismatch = false;
        if strategy.ends_with("minimized")
            && matches!(classification, Classification::Mismatch { .. })
        {
            let (smaller, trace) = minimize_input(
                &input,
                |candidate| {
                    matches!(
                        compare_observations(&(case.prompt)(candidate), &(case.code)(candidate)),
                        Classification::Mismatch { .. }
                    )
                },
                20,
            );
            if trace.reduced {
                metrics.minimized += 1;
                if matches!(
                    compare_observations(&(case.prompt)(&smaller), &(case.code)(&smaller)),
                    Classification::Mismatch { .. }
                ) {
                    metrics.minimized_still_mismatch += 1;
                    minimized_still_mismatch = true;
                }
                minimized = Some(stringify_exact_json(&smaller));
            }
        }
        raw.push(RawRow {
            case: case.name,
            category: case.category,
            strategy,
            input: key,
            classification: label(&classification),
            held_out_defect: held_out,
            false_positive,
            minimized,
            minimized_still_mismatch,
        });
    }
    metrics.missed = defects.len().saturating_sub(hit.len());
    Some(metrics)
}

fn aggregate(raw: &[RawRow]) -> BTreeMap<&'static str, Metrics> {
    // Recomputed only from retained rows, independently of evaluate().
    let mut out: BTreeMap<&'static str, Metrics> = BTreeMap::new();
    let mut held_hits: BTreeSet<(&str, &str, &str)> = BTreeSet::new();
    let mut seen_cases: BTreeSet<(&str, &str)> = BTreeSet::new();
    for row in raw {
        let metrics = out.entry(row.strategy).or_default();
        seen_cases.insert((row.strategy, row.case));
        metrics.evaluated += 1;
        if row.false_positive {
            metrics.false_positives += 1;
        }
        if row.minimized.is_some() {
            metrics.minimized += 1;
        }
        if row.minimized_still_mismatch {
            metrics.minimized_still_mismatch += 1;
        }
        if !matches!(
            row.classification,
            "mismatch" | "intermittent" | "timed-out"
        ) {
            continue;
        }
        if row.held_out_defect {
            if held_hits.insert((row.strategy, row.case, row.input.as_str())) {
                metrics.discovered += 1;
            } else {
                metrics.repeated += 1;
            }
        } else {
            metrics.extra_discoveries += 1;
        }
    }
    for (strategy, case) in seen_cases {
        let defects = CASES
            .iter()
            .find(|c| c.name == case)
            .map(|c| c.defects.len())
            .unwrap_or(0);
        let hits = held_hits
            .iter()
            .filter(|(s, c, _)| *s == strategy && *c == case)
            .count();
        if let Some(metrics) = out.get_mut(strategy) {
            metrics.missed += defects.saturating_sub(hits);
        }
    }
    out
}

#[test]
fn probe_strategies_are_measured_on_held_out_defects() {
    let mut raw = Vec::new();
    let mut incremental: BTreeMap<&'static str, Metrics> = BTreeMap::new();
    for case in CASES {
        for strategy in STRATEGIES {
            if let Some(metrics) = evaluate(case, strategy, &mut raw) {
                let slot = incremental.entry(strategy).or_default();
                slot.evaluated += metrics.evaluated;
                slot.discovered += metrics.discovered;
                slot.extra_discoveries += metrics.extra_discoveries;
                slot.missed += metrics.missed;
                slot.false_positives += metrics.false_positives;
                slot.repeated += metrics.repeated;
                slot.minimized += metrics.minimized;
                slot.minimized_still_mismatch += metrics.minimized_still_mismatch;
                slot.model_calls += metrics.model_calls;
            }
        }
    }

    // Every hand-written defect must really disagree, and every non-defect
    // mismatch must be a real behavioral difference (the list is a ground
    // truth, not a wish list).
    for case in CASES {
        let base = exact(case.input);
        let base_classification = compare_observations(&(case.prompt)(&base), &(case.code)(&base));
        assert!(
            !matches!(
                base_classification,
                Classification::Mismatch { .. }
                    | Classification::Intermittent { .. }
                    | Classification::TimedOut { .. }
            ),
            "{}: the Story input must not already diverge, got {:?} prompt={:?} code={:?}",
            case.name,
            base_classification,
            (case.prompt)(&base),
            (case.code)(&base)
        );
        for text in case.defects {
            let input = exact(text);
            let classification = compare_observations(&(case.prompt)(&input), &(case.code)(&input));
            assert!(
                matches!(
                    classification,
                    Classification::Mismatch { .. }
                        | Classification::Intermittent { .. }
                        | Classification::TimedOut { .. }
                ),
                "{}: held-out defect {} classified as {}",
                case.name,
                text,
                label(&classification)
            );
        }
    }

    let recomputed = aggregate(&raw);
    for strategy in STRATEGIES {
        match (incremental.get(strategy), recomputed.get(strategy)) {
            (None, None) => {}
            (Some(a), Some(b)) => assert_eq!(a, b, "aggregate mismatch for {strategy}"),
            _ => panic!("strategy {strategy} present in only one aggregation"),
        }
    }

    // The complete raw matrix, retained and printable with --nocapture.
    for row in &raw {
        println!(
            "{{\"case\":\"{}\",\"category\":\"{}\",\"strategy\":\"{}\",\"input\":{},\"classification\":\"{}\",\"held_out_defect\":{},\"minimized\":{}}}",
            row.case,
            row.category,
            row.strategy,
            row.input,
            row.classification,
            row.held_out_defect,
            row.minimized.as_deref().map(|m| format!("\"{}\"", m.replace('"', "\\\""))).unwrap_or_else(|| "null".to_string())
        );
    }
    println!("strategy, evaluated, discovered, extra, missed, false_positives, repeated, minimized, minimized_still_mismatch, model_calls");
    for (strategy, m) in &recomputed {
        println!(
            "{strategy}, {}, {}, {}, {}, {}, {}, {}, {}, {}",
            m.evaluated,
            m.discovered,
            m.extra_discoveries,
            m.missed,
            m.false_positives,
            m.repeated,
            m.minimized,
            m.minimized_still_mismatch,
            m.model_calls
        );
    }
    println!("rule-guided: not run (no model executor in this offline benchmark)");

    // Concrete expectations that keep the benchmark honest.
    assert_eq!(recomputed["schema"].model_calls, 0);
    assert_eq!(recomputed["schema"].false_positives, 0);
    assert_eq!(
        recomputed["story-only"].discovered, 0,
        "the Story inputs already cover no extra defect"
    );
    assert!(
        recomputed["schema"].discovered > 0,
        "schema-guided generation must discover at least one held-out defect"
    );
    assert!(
        recomputed["schema-minimized"].minimized > 0,
        "minimization must shrink at least one counterexample"
    );
    assert!(
        recomputed["schema"].missed > 0,
        "the benchmark must show a miss (numeric precision is not reachable by string mutations)"
    );

    // Reproducibility: the same matrix twice.
    let mut again = Vec::new();
    for case in CASES {
        for strategy in STRATEGIES {
            let _ = evaluate(case, strategy, &mut again);
        }
    }
    assert_eq!(
        raw.iter()
            .map(|r| (
                r.case,
                r.strategy,
                r.input.clone(),
                r.classification,
                r.held_out_defect
            ))
            .collect::<Vec<_>>(),
        again
            .iter()
            .map(|r| (
                r.case,
                r.strategy,
                r.input.clone(),
                r.classification,
                r.held_out_defect
            ))
            .collect::<Vec<_>>()
    );

    let started = Instant::now();
    let _ = get_at(
        &exact(r#"{"a":{"b":[1]}}"#),
        &["a".to_string(), "b".to_string()],
    );
    assert!(started.elapsed().as_secs() < 60);
}
