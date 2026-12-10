// Prompt: prompts/cli/differential-probe.prompt.md
//! Pure differential-probe engine for `pdd test --target both --probe` (#3762):
//! deterministic schema-guided input generation, two-sided comparison with an
//! explicit classification vocabulary, bounded counterexample minimization, and
//! reproducible receipts. It decides nothing about which side is right.

use super::exact_json::{exact_deep_eq, stringify_exact_json, BigInt, ExactValue};
use serde_json::Value;

pub const RECEIPT_SCHEMA: &str = "pdd.probe.v1";
pub const GENERATOR: &str = "pdd-probe/1";
const GENERATOR_VERSION: u64 = 1;

#[derive(Debug, Clone)]
pub struct ProbeLimits {
    pub max_per_step: usize,
    pub max_total: usize,
    pub max_depth: usize,
    pub max_string: usize,
    pub max_minimize_evals: usize,
}

impl Default for ProbeLimits {
    fn default() -> Self {
        Self {
            max_per_step: 24,
            max_total: 200,
            max_depth: 3,
            max_string: 64,
            max_minimize_evals: 200,
        }
    }
}

impl ProbeLimits {
    fn capped(&self, requested: usize) -> usize {
        requested.min(self.max_per_step).min(self.max_total)
    }
}

#[derive(Debug, Clone)]
pub enum ProbeOrigin {
    Boundary { path: String, label: String },
    Invalid { path: String, label: String },
    Seeded { seed: u64 },
}

impl ProbeOrigin {
    pub fn kind(&self) -> &'static str {
        match self {
            ProbeOrigin::Boundary { .. } => "boundary",
            ProbeOrigin::Invalid { .. } => "invalid",
            ProbeOrigin::Seeded { .. } => "seeded",
        }
    }

    fn to_exact(&self) -> ExactValue {
        match self {
            ProbeOrigin::Boundary { path, label } => ExactValue::Object(vec![
                ("kind".into(), ExactValue::String("boundary".into())),
                ("path".into(), ExactValue::String(path.clone())),
                ("label".into(), ExactValue::String(label.clone())),
            ]),
            ProbeOrigin::Invalid { path, label } => ExactValue::Object(vec![
                ("kind".into(), ExactValue::String("invalid".into())),
                ("path".into(), ExactValue::String(path.clone())),
                ("label".into(), ExactValue::String(label.clone())),
            ]),
            ProbeOrigin::Seeded { seed } => ExactValue::Object(vec![
                ("kind".into(), ExactValue::String("seeded".into())),
                ("seed".into(), ExactValue::String(seed.to_string())),
            ]),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Probe {
    pub id: String,
    pub base_step: String,
    pub input: ExactValue,
    pub origin: ProbeOrigin,
}

// ---------------------------------------------------------------------------
// Deterministic generation
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
enum PathPart {
    Key(String),
    Index(usize),
}

fn path_text(parts: &[PathPart]) -> String {
    let mut out = String::new();
    for part in parts {
        match part {
            PathPart::Key(key) => {
                out.push('/');
                out.push_str(key);
            }
            PathPart::Index(index) => {
                out.push('/');
                out.push_str(&index.to_string());
            }
        }
    }
    if out.is_empty() {
        "/".to_string()
    } else {
        out
    }
}

fn set_at(value: &ExactValue, parts: &[PathPart], replacement: &ExactValue) -> ExactValue {
    let Some((head, rest)) = parts.split_first() else {
        return replacement.clone();
    };
    match (head, value) {
        (PathPart::Key(key), ExactValue::Object(entries)) => ExactValue::Object(
            entries
                .iter()
                .map(|(k, v)| {
                    if k == key {
                        (k.clone(), set_at(v, rest, replacement))
                    } else {
                        (k.clone(), v.clone())
                    }
                })
                .collect(),
        ),
        (PathPart::Index(index), ExactValue::Array(items)) => ExactValue::Array(
            items
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    if i == *index {
                        set_at(v, rest, replacement)
                    } else {
                        v.clone()
                    }
                })
                .collect(),
        ),
        _ => value.clone(),
    }
}

fn truncate_string(text: &str, max: usize) -> String {
    if text.len() <= max {
        return text.to_string();
    }
    let mut end = max;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    text[..end].to_string()
}

fn string_mutations(sample: &str, max_string: usize) -> Vec<(String, ExactValue)> {
    let mut out: Vec<(String, ExactValue)> = Vec::new();
    let mut push = |label: &str, value: String| {
        let value = truncate_string(&value, max_string);
        out.push((format!("string:{label}"), ExactValue::String(value)));
    };
    // Most informative first: the numeric spellings where a prompt and a
    // hand-written parser most often disagree.
    push("empty", String::new());
    push("leading-dot", ".5".to_string());
    push("trailing-dot", "5.".to_string());
    push("plus-one", "+1".to_string());
    push("negative-zero", "-0".to_string());
    push("exponent", "1e3".to_string());
    push("nan", "NaN".to_string());
    push("infinity", "Infinity".to_string());
    push("space", " ".to_string());
    push("zero", "0".to_string());
    if !sample.is_empty() {
        let mut chars = sample.chars();
        chars.next_back();
        push("drop-last", chars.as_str().to_string());
    }
    push("doubled", format!("{sample}{sample}"));
    push("overflow", "x".repeat(max_string.saturating_add(1)));
    push("non-ascii", "é日🙂".to_string());
    push("newline", "a\nb".to_string());
    push("json-null", "null".to_string());
    out
}

fn number_mutations(value: &ExactValue) -> Vec<(String, ExactValue)> {
    let to_int = |n: i64| ExactValue::Int(BigInt::from_i64(n));
    match value {
        ExactValue::Int(big) => {
            let text = big.to_decimal_string();
            let base: i64 = text.parse().unwrap_or(0);
            let mut out = vec![
                ("number:zero".to_string(), to_int(0)),
                ("number:one".to_string(), to_int(1)),
                ("number:negative-one".to_string(), to_int(-1)),
                (
                    "number:plus-one".to_string(),
                    to_int(base.saturating_add(1)),
                ),
                (
                    "number:minus-one".to_string(),
                    to_int(base.saturating_sub(1)),
                ),
                ("number:max".to_string(), to_int(i64::MAX)),
                ("number:min".to_string(), to_int(i64::MIN)),
                (
                    "number:beyond-safe-integer".to_string(),
                    ExactValue::Int(BigInt::from_i128(9_007_199_254_740_993)),
                ),
            ];
            out.retain(|(_, candidate)| !exact_deep_eq(candidate, value));
            out
        }
        ExactValue::Float(f) => vec![
            ("number:zero".to_string(), ExactValue::Float(0.0)),
            ("number:half".to_string(), ExactValue::Float(0.5)),
            ("number:negative-half".to_string(), ExactValue::Float(-0.5)),
            ("number:plus-one".to_string(), ExactValue::Float(f + 1.0)),
            ("number:minus-one".to_string(), ExactValue::Float(f - 1.0)),
            ("number:huge".to_string(), ExactValue::Float(1e308)),
            ("number:tiny".to_string(), ExactValue::Float(-1e308)),
        ],
        _ => Vec::new(),
    }
}

fn leaf_mutations(
    value: &ExactValue,
    path: &mut Vec<PathPart>,
    depth: usize,
    limits: &ProbeLimits,
    out: &mut Vec<(Vec<PathPart>, String, ExactValue)>,
) {
    match value {
        ExactValue::String(s) => {
            for (label, candidate) in string_mutations(s, limits.max_string) {
                out.push((path.clone(), label, candidate));
            }
        }
        ExactValue::Int(_) | ExactValue::Float(_) => {
            for (label, candidate) in number_mutations(value) {
                out.push((path.clone(), label, candidate));
            }
        }
        ExactValue::Bool(b) => {
            out.push((path.clone(), "bool:flip".to_string(), ExactValue::Bool(!b)));
        }
        ExactValue::Null => {
            out.push((
                path.clone(),
                "null:to-string".to_string(),
                ExactValue::String(String::new()),
            ));
        }
        ExactValue::Array(items) if depth < limits.max_depth => {
            out.push((
                path.clone(),
                "array:empty".to_string(),
                ExactValue::Array(Vec::new()),
            ));
            if let Some(first) = items.first() {
                out.push((
                    path.clone(),
                    "array:first-only".to_string(),
                    ExactValue::Array(vec![first.clone()]),
                ));
                out.push((
                    path.clone(),
                    "array:first-twice".to_string(),
                    ExactValue::Array(vec![first.clone(), first.clone()]),
                ));
                let mut extra = items.clone();
                extra.push(first.clone());
                out.push((
                    path.clone(),
                    "array:one-extra".to_string(),
                    ExactValue::Array(extra),
                ));
            }
            for (index, item) in items.iter().enumerate() {
                path.push(PathPart::Index(index));
                leaf_mutations(item, path, depth + 1, limits, out);
                path.pop();
            }
        }
        ExactValue::Object(entries) if depth < limits.max_depth => {
            out.push((
                path.clone(),
                "object:empty".to_string(),
                ExactValue::Object(Vec::new()),
            ));
            for index in (0..entries.len()).rev() {
                let mut copy = entries.clone();
                copy.remove(index);
                out.push((
                    path.clone(),
                    format!("object:drop-{}", entries[index].0),
                    ExactValue::Object(copy),
                ));
            }
            let mut extra = entries.clone();
            extra.push(("unexpected".to_string(), ExactValue::Null));
            out.push((
                path.clone(),
                "object:unexpected-key".to_string(),
                ExactValue::Object(extra),
            ));
            for (key, item) in entries {
                path.push(PathPart::Key(key.clone()));
                leaf_mutations(item, path, depth + 1, limits, out);
                path.pop();
            }
        }
        _ => {}
    }
}

#[derive(Debug, Clone, Copy)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

fn schema_type_matches(wanted: &str, value: &ExactValue) -> bool {
    match wanted {
        "object" => matches!(value, ExactValue::Object(_)),
        "array" => matches!(value, ExactValue::Array(_)),
        "string" => matches!(value, ExactValue::String(_)),
        "boolean" => matches!(value, ExactValue::Bool(_)),
        "null" => matches!(value, ExactValue::Null),
        "number" => matches!(value, ExactValue::Int(_) | ExactValue::Float(_)),
        "integer" => {
            matches!(value, ExactValue::Int(_))
                || matches!(value, ExactValue::Float(f) if f.fract() == 0.0)
        }
        _ => true,
    }
}

/// The restricted JSON-Schema subset PDD prompts use: type, properties, required,
/// additionalProperties, items, enum, oneOf, minLength, maxLength.
pub fn schema_admits(schema: &Value, value: &ExactValue) -> bool {
    let Value::Object(map) = schema else {
        return true;
    };
    if let Some(wanted) = map.get("type") {
        let ok = match wanted {
            Value::String(s) => schema_type_matches(s, value),
            Value::Array(items) => items
                .iter()
                .filter_map(Value::as_str)
                .any(|s| schema_type_matches(s, value)),
            _ => true,
        };
        if !ok {
            return false;
        }
    }
    if let Some(Value::Array(options)) = map.get("enum") {
        if !options
            .iter()
            .any(|option| exact_deep_eq(&ExactValue::from_serde(option), value))
        {
            return false;
        }
    }
    if let Some(Value::Array(alternatives)) = map.get("oneOf") {
        let matches = alternatives
            .iter()
            .filter(|alt| schema_admits(alt, value))
            .count();
        if matches != 1 {
            return false;
        }
    }
    match value {
        ExactValue::Object(entries) => {
            let properties = map.get("properties").and_then(Value::as_object);
            if let Some(Value::Array(required)) = map.get("required") {
                for key in required.iter().filter_map(Value::as_str) {
                    if !entries.iter().any(|(k, _)| k == key) {
                        return false;
                    }
                }
            }
            for (key, entry) in entries {
                match properties.and_then(|p| p.get(key)) {
                    Some(child) => {
                        if !schema_admits(child, entry) {
                            return false;
                        }
                    }
                    None => {
                        if map.get("additionalProperties") == Some(&Value::Bool(false)) {
                            return false;
                        }
                        if let Some(Value::Object(extra)) = map.get("additionalProperties") {
                            if !schema_admits(&Value::Object(extra.clone()), entry) {
                                return false;
                            }
                        }
                    }
                }
            }
            true
        }
        ExactValue::Array(items) => match map.get("items") {
            Some(child) => items.iter().all(|item| schema_admits(child, item)),
            None => true,
        },
        ExactValue::String(s) => {
            let len = s.chars().count() as u64;
            if let Some(min) = map.get("minLength").and_then(Value::as_u64) {
                if len < min {
                    return false;
                }
            }
            if let Some(max) = map.get("maxLength").and_then(Value::as_u64) {
                if len > max {
                    return false;
                }
            }
            true
        }
        _ => true,
    }
}

pub fn generate_probes(
    base_step: &str,
    input: &ExactValue,
    schema: &Value,
    seed: u64,
    limits: &ProbeLimits,
) -> Vec<Probe> {
    let cap = limits.capped(limits.max_per_step);
    let mut mutations: Vec<(Vec<PathPart>, String, ExactValue)> = Vec::new();
    leaf_mutations(input, &mut Vec::new(), 0, limits, &mut mutations);

    // One group per mutated path, in document order, so round-robin admission
    // gives every path representation before the cap.
    let mut groups: Vec<Vec<(ProbeOrigin, ExactValue)>> = Vec::new();
    let mut current_path: Option<String> = None;
    for (parts, label, mutation) in &mutations {
        let path = path_text(parts);
        if current_path.as_deref() != Some(path.as_str()) {
            groups.push(Vec::new());
            current_path = Some(path.clone());
        }
        groups.last_mut().unwrap().push((
            ProbeOrigin::Boundary {
                path,
                label: label.clone(),
            },
            set_at(input, parts, mutation),
        ));
    }

    let mut boundary: Vec<(ProbeOrigin, ExactValue)> = Vec::new();
    let mut invalid: Vec<(ProbeOrigin, ExactValue)> = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    let mut round = 0usize;
    loop {
        let mut any = false;
        for group in &groups {
            let Some((origin, candidate)) = group.get(round) else {
                continue;
            };
            any = true;
            let key = stringify_exact_json(candidate);
            if seen.contains(&key) || exact_deep_eq(candidate, input) {
                continue;
            }
            seen.push(key);
            if schema_admits(schema, candidate) {
                boundary.push((origin.clone(), candidate.clone()));
            } else {
                let origin = match origin {
                    ProbeOrigin::Boundary { path, label } => ProbeOrigin::Invalid {
                        path: path.clone(),
                        label: label.clone(),
                    },
                    other => other.clone(),
                };
                invalid.push((origin, candidate.clone()));
            }
        }
        if !any {
            break;
        }
        round += 1;
    }

    // Invalid inputs exercise error handling, but must not crowd out admissible
    // boundary probes; keep a bounded share of them.
    let invalid_cap = (cap / 4).max(2);
    let invalid_keep = invalid.len().min(invalid_cap).min(cap);
    let boundary_keep = cap.saturating_sub(invalid_keep);
    let mut ordered: Vec<(ProbeOrigin, ExactValue)> = Vec::new();
    let mut boundary_iter = boundary.into_iter();
    for _ in 0..boundary_keep {
        match boundary_iter.next() {
            Some(item) => ordered.push(item),
            None => break,
        }
    }
    ordered.extend(invalid.into_iter().take(invalid_keep));
    for item in boundary_iter {
        if ordered.len() >= cap {
            break;
        }
        ordered.push(item);
    }

    // Seeded combinations of leaf mutations fill the remaining budget.
    let mut rng = SplitMix64(seed ^ 0x5EED_0F00_u64.rotate_left(17));
    let mut attempts = 0usize;
    while ordered.len() < cap && mutations.len() >= 2 && attempts < cap.saturating_mul(8) {
        attempts += 1;
        let picks = 2 + (rng.next() % 3) as usize;
        let mut indexes: Vec<usize> = Vec::new();
        while indexes.len() < picks.min(mutations.len()) {
            let index = (rng.next() as usize) % mutations.len();
            if !indexes.contains(&index) {
                indexes.push(index);
            }
        }
        indexes.sort_unstable();
        let mut candidate = input.clone();
        for index in indexes {
            let (parts, _, leaf) = &mutations[index];
            candidate = set_at(&candidate, parts, leaf);
        }
        if !schema_admits(schema, &candidate) || exact_deep_eq(&candidate, input) {
            continue;
        }
        let key = stringify_exact_json(&candidate);
        if seen.contains(&key) {
            continue;
        }
        seen.push(key);
        ordered.push((ProbeOrigin::Seeded { seed }, candidate));
    }

    ordered
        .into_iter()
        .enumerate()
        .map(|(index, (origin, input))| Probe {
            id: if base_step.is_empty() {
                format!("p{}", index + 1)
            } else {
                format!("p{}-{base_step}", index + 1)
            },
            base_step: base_step.to_string(),
            input,
            origin,
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Two-sided comparison
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    Prompt,
    Code,
}

impl Side {
    fn text(self) -> &'static str {
        match self {
            Side::Prompt => "prompt",
            Side::Code => "code",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObservationState {
    Ran,
    InvalidInput,
    Unavailable,
    TimedOut,
}

#[derive(Debug, Clone)]
pub struct Observation {
    pub state: ObservationState,
    pub exit_code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
    pub result: Option<ExactValue>,
    pub detail: Option<String>,
}

impl Observation {
    pub fn ran(exit_code: i32, stdout: impl Into<String>, stderr: impl Into<String>) -> Self {
        Self {
            state: ObservationState::Ran,
            exit_code: Some(exit_code),
            stdout: stdout.into(),
            stderr: stderr.into(),
            result: None,
            detail: None,
        }
    }

    pub fn with_result(mut self, result: ExactValue) -> Self {
        self.result = Some(result);
        self
    }

    pub fn invalid_input(reason: impl Into<String>) -> Self {
        Self {
            state: ObservationState::InvalidInput,
            exit_code: None,
            stdout: String::new(),
            stderr: String::new(),
            result: None,
            detail: Some(reason.into()),
        }
    }

    pub fn unavailable(reason: impl Into<String>) -> Self {
        Self {
            state: ObservationState::Unavailable,
            exit_code: None,
            stdout: String::new(),
            stderr: String::new(),
            result: None,
            detail: Some(reason.into()),
        }
    }

    pub fn timed_out() -> Self {
        Self {
            state: ObservationState::TimedOut,
            exit_code: None,
            stdout: String::new(),
            stderr: String::new(),
            result: None,
            detail: None,
        }
    }

    /// A stable signature for "did this side agree with itself across repeats".
    pub fn signature(&self) -> String {
        let mut fields = vec![
            (
                "state".to_string(),
                ExactValue::String(format!("{:?}", self.state)),
            ),
            (
                "exit_code".to_string(),
                self.exit_code
                    .map(|c| ExactValue::Int(BigInt::from_i64(c as i64)))
                    .unwrap_or(ExactValue::Null),
            ),
            (
                "stdout".to_string(),
                ExactValue::String(normalize_line_endings(&self.stdout)),
            ),
            (
                "stderr".to_string(),
                ExactValue::String(normalize_line_endings(&self.stderr)),
            ),
            (
                "result".to_string(),
                self.result.clone().unwrap_or(ExactValue::Null),
            ),
        ];
        fields.push((
            "detail".to_string(),
            self.detail
                .clone()
                .map(ExactValue::String)
                .unwrap_or(ExactValue::Null),
        ));
        stringify_exact_json(&ExactValue::Object(fields))
    }

    fn to_exact(&self) -> ExactValue {
        let state = match self.state {
            ObservationState::Ran => "ran",
            ObservationState::InvalidInput => "invalid-input",
            ObservationState::Unavailable => "unavailable",
            ObservationState::TimedOut => "timed-out",
        };
        let mut fields = vec![
            ("state".to_string(), ExactValue::String(state.to_string())),
            (
                "exit_code".to_string(),
                self.exit_code
                    .map(|c| ExactValue::Int(BigInt::from_i64(c as i64)))
                    .unwrap_or(ExactValue::Null),
            ),
            (
                "stdout".to_string(),
                ExactValue::String(self.stdout.clone()),
            ),
            (
                "stderr".to_string(),
                ExactValue::String(self.stderr.clone()),
            ),
            (
                "result".to_string(),
                self.result.clone().unwrap_or(ExactValue::Null),
            ),
        ];
        if let Some(detail) = &self.detail {
            fields.push(("detail".to_string(), ExactValue::String(detail.clone())));
        }
        ExactValue::Object(fields)
    }
}

fn normalize_line_endings(text: &str) -> String {
    text.replace("\r\n", "\n").replace('\r', "\n")
}

#[derive(Debug, Clone)]
pub enum Classification {
    Agree,
    AgreeFormatting,
    Mismatch { fields: Vec<String> },
    Intermittent { side: Side, runs: u32, passes: u32 },
    PromptUnavailable { reason: String },
    CodeUnavailable { reason: String },
    TimedOut { side: Side },
    Invalid { side: Side, reason: String },
    Unknown { reason: String },
}

impl Classification {
    pub fn kind(&self) -> &'static str {
        match self {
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

    pub fn to_exact(&self) -> ExactValue {
        match self {
            Classification::Agree => {
                ExactValue::Object(vec![("kind".into(), ExactValue::String("agree".into()))])
            }
            Classification::AgreeFormatting => ExactValue::Object(vec![(
                "kind".into(),
                ExactValue::String("agree-formatting".into()),
            )]),
            Classification::Mismatch { fields } => ExactValue::Object(vec![
                ("kind".into(), ExactValue::String("mismatch".into())),
                (
                    "fields".into(),
                    ExactValue::Array(fields.iter().cloned().map(ExactValue::String).collect()),
                ),
            ]),
            Classification::Intermittent { side, runs, passes } => ExactValue::Object(vec![
                ("kind".into(), ExactValue::String("intermittent".into())),
                ("side".into(), ExactValue::String(side.text().into())),
                (
                    "runs".into(),
                    ExactValue::Int(BigInt::from_u64(*runs as u64)),
                ),
                (
                    "passes".into(),
                    ExactValue::Int(BigInt::from_u64(*passes as u64)),
                ),
            ]),
            Classification::PromptUnavailable { reason } => ExactValue::Object(vec![
                (
                    "kind".into(),
                    ExactValue::String("prompt-unavailable".into()),
                ),
                ("reason".into(), ExactValue::String(reason.clone())),
            ]),
            Classification::CodeUnavailable { reason } => ExactValue::Object(vec![
                ("kind".into(), ExactValue::String("code-unavailable".into())),
                ("reason".into(), ExactValue::String(reason.clone())),
            ]),
            Classification::TimedOut { side } => ExactValue::Object(vec![
                ("kind".into(), ExactValue::String("timed-out".into())),
                ("side".into(), ExactValue::String(side.text().into())),
            ]),
            Classification::Invalid { side, reason } => ExactValue::Object(vec![
                ("kind".into(), ExactValue::String("invalid".into())),
                ("side".into(), ExactValue::String(side.text().into())),
                ("reason".into(), ExactValue::String(reason.clone())),
            ]),
            Classification::Unknown { reason } => ExactValue::Object(vec![
                ("kind".into(), ExactValue::String("unknown".into())),
                ("reason".into(), ExactValue::String(reason.clone())),
            ]),
        }
    }
}

fn side_not_run_reason(observation: &Observation) -> String {
    observation
        .detail
        .clone()
        .filter(|d| !d.trim().is_empty())
        .unwrap_or_else(|| "the side did not run this input".to_string())
}

/// Compare one input on both sides. Agreement requires both sides to have run;
/// anything else is classified by why it is not comparable, never as agreement.
pub fn classify(prompt: &Observation, code: &Observation) -> Classification {
    if prompt.state == ObservationState::TimedOut {
        return Classification::TimedOut { side: Side::Prompt };
    }
    if code.state == ObservationState::TimedOut {
        return Classification::TimedOut { side: Side::Code };
    }
    match (prompt.state, code.state) {
        (ObservationState::Unavailable, _) => Classification::PromptUnavailable {
            reason: side_not_run_reason(prompt),
        },
        (_, ObservationState::Unavailable) => Classification::CodeUnavailable {
            reason: side_not_run_reason(code),
        },
        (ObservationState::InvalidInput, _) => Classification::Invalid {
            side: Side::Prompt,
            reason: side_not_run_reason(prompt),
        },
        (_, ObservationState::InvalidInput) => Classification::Invalid {
            side: Side::Code,
            reason: side_not_run_reason(code),
        },
        (ObservationState::Ran, ObservationState::Ran) => compare_ran(prompt, code),
        _ => Classification::Unknown {
            reason: "one side has an unrecognized state".to_string(),
        },
    }
}

fn compare_ran(prompt: &Observation, code: &Observation) -> Classification {
    let mut fields = Vec::new();
    if prompt.exit_code != code.exit_code {
        fields.push("exit_code".to_string());
    }
    let prompt_stdout = normalize_line_endings(&prompt.stdout);
    let code_stdout = normalize_line_endings(&code.stdout);
    let prompt_stderr = normalize_line_endings(&prompt.stderr);
    let code_stderr = normalize_line_endings(&code.stderr);
    if prompt_stdout != code_stdout {
        fields.push("stdout".to_string());
    }
    if prompt_stderr != code_stderr {
        fields.push("stderr".to_string());
    }
    match (&prompt.result, &code.result) {
        (Some(a), Some(b)) if exact_deep_eq(a, b) => {}
        (None, None) => {}
        _ => fields.push("result".to_string()),
    }
    if fields.is_empty() {
        return Classification::Agree;
    }
    let formatting_only = fields.iter().all(|f| f == "stdout" || f == "stderr")
        && prompt.exit_code == code.exit_code
        && prompt_stdout.trim_end_matches('\n') == code_stdout.trim_end_matches('\n')
        && prompt_stderr.trim_end_matches('\n') == code_stderr.trim_end_matches('\n');
    if formatting_only {
        Classification::AgreeFormatting
    } else {
        Classification::Mismatch { fields }
    }
}

/// Repeat-aware comparison: a side that disagreed with itself across runs is
/// `Intermittent` before any cross-side verdict is made.
pub fn classify_repeated(prompt: &[Observation], code: &[Observation]) -> Classification {
    for (side, observations) in [(Side::Prompt, prompt), (Side::Code, code)] {
        if observations.len() < 2 {
            continue;
        }
        let signatures: Vec<String> = observations.iter().map(Observation::signature).collect();
        if signatures.iter().any(|s| s != &signatures[0]) {
            let passes = observations
                .iter()
                .filter(|o| o.state == ObservationState::Ran && o.exit_code == Some(0))
                .count() as u32;
            return Classification::Intermittent {
                side,
                runs: observations.len() as u32,
                passes,
            };
        }
    }
    let prompt_last = prompt
        .last()
        .cloned()
        .unwrap_or_else(|| Observation::unavailable("no prompt-side observation"));
    let code_last = code
        .last()
        .cloned()
        .unwrap_or_else(|| Observation::unavailable("no code-side observation"));
    classify(&prompt_last, &code_last)
}

// ---------------------------------------------------------------------------
// Campaign orchestration
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct CampaignLimits {
    /// Prompt-side runs per probe (1..=10). Each repeat may cost an AI call.
    pub repeats: u32,
    /// Hard cap on prompt-side calls for the whole campaign.
    pub max_prompt_calls: usize,
    /// Shrink confirmed mismatches while the mismatch still reproduces.
    pub minimize: bool,
}

impl Default for CampaignLimits {
    fn default() -> Self {
        Self {
            repeats: 1,
            max_prompt_calls: 24,
            minimize: true,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct CampaignStats {
    pub prompt_calls: usize,
    pub code_calls: usize,
    pub minimized: usize,
}

/// Run probes on both sides, classify with repeats, and minimize confirmed
/// mismatches. The executors are injected: a real interpreter, a JIT artifact,
/// or a fake in tests. Budgets are enforced before every prompt-side call.
pub fn run_campaign(
    probes: &[Probe],
    limits: &ProbeLimits,
    campaign: &CampaignLimits,
    mut prompt: impl FnMut(&Probe) -> Observation,
    mut code: impl FnMut(&Probe) -> Observation,
) -> (Vec<ProbeResult>, CampaignStats) {
    let repeats = campaign.repeats.clamp(1, 10);
    let mut stats = CampaignStats::default();
    let mut prompt_calls = 0usize;
    let mut results = Vec::new();

    for probe in probes {
        let code_obs = code(probe);
        stats.code_calls += 1;

        let mut prompt_obs = Vec::new();
        for _ in 0..repeats {
            if prompt_calls >= campaign.max_prompt_calls {
                prompt_obs.push(Observation::unavailable("prompt call budget exhausted"));
                break;
            }
            prompt_calls += 1;
            stats.prompt_calls += 1;
            let observation = prompt(probe);
            let stop = matches!(
                observation.state,
                ObservationState::Unavailable
                    | ObservationState::TimedOut
                    | ObservationState::InvalidInput
            );
            prompt_obs.push(observation);
            if stop {
                break;
            }
        }

        let classification = classify_repeated(&prompt_obs, std::slice::from_ref(&code_obs));
        let mut minimization = None;
        if campaign.minimize && matches!(classification, Classification::Mismatch { .. }) {
            let original = probe.clone();
            let (minimized, trace) = minimize_input(
                &probe.input,
                |candidate| {
                    if prompt_calls >= campaign.max_prompt_calls {
                        return false;
                    }
                    let candidate_probe = Probe {
                        input: candidate.clone(),
                        ..original.clone()
                    };
                    prompt_calls += 1;
                    stats.prompt_calls += 1;
                    let p = prompt(&candidate_probe);
                    stats.code_calls += 1;
                    let c = code(&candidate_probe);
                    matches!(
                        classify_repeated(&[p], std::slice::from_ref(&c)),
                        Classification::Mismatch { .. }
                    )
                },
                limits.max_minimize_evals,
            );
            if trace.reduced {
                stats.minimized += 1;
            }
            minimization = Some(trace);
        }

        results.push(ProbeResult {
            id: probe.id.clone(),
            base_step: probe.base_step.clone(),
            origin: probe.origin.clone(),
            input: probe.input.clone(),
            classification,
            prompt: prompt_obs.last().cloned(),
            code: Some(code_obs),
            minimization,
        });
    }
    (results, stats)
}

// ---------------------------------------------------------------------------
// Counterexample minimization
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct MinimizeTrace {
    pub evaluations: usize,
    pub original: ExactValue,
    pub minimized: ExactValue,
    pub reduced: bool,
}

fn shrink_candidates(value: &ExactValue) -> Vec<ExactValue> {
    let mut out = Vec::new();
    match value {
        ExactValue::Array(items) => {
            for index in (0..items.len()).rev() {
                let mut copy = items.clone();
                copy.remove(index);
                out.push(ExactValue::Array(copy));
            }
        }
        ExactValue::Object(entries) => {
            for index in (0..entries.len()).rev() {
                let mut copy = entries.clone();
                copy.remove(index);
                out.push(ExactValue::Object(copy));
            }
        }
        ExactValue::String(s) if s.chars().count() > 1 => {
            let keep = s.chars().count() / 2;
            let half: String = s.chars().take(keep).collect();
            out.push(ExactValue::String(half));
        }
        ExactValue::Int(big) if !big.is_zero() => {
            out.push(ExactValue::Int(BigInt::from_i64(0)));
        }
        ExactValue::Float(f) if *f != 0.0 => {
            out.push(ExactValue::Float(0.0));
        }
        _ => {}
    }
    out
}

/// Greedy, bounded ddmin over the input's own tokens: keep the first smaller
/// candidate that still reproduces, until nothing smaller does or the budget
/// is spent. The predicate is never trusted beyond what it returns.
pub fn minimize_input(
    start: &ExactValue,
    mut reproduces: impl FnMut(&ExactValue) -> bool,
    max_evals: usize,
) -> (ExactValue, MinimizeTrace) {
    let original = start.clone();
    let mut current = start.clone();
    let mut evaluations = 0usize;
    'outer: loop {
        for candidate in shrink_candidates(&current) {
            if evaluations >= max_evals {
                break 'outer;
            }
            evaluations += 1;
            if reproduces(&candidate) {
                current = candidate;
                continue 'outer;
            }
        }
        break;
    }
    let reduced = !exact_deep_eq(&current, &original);
    (
        current.clone(),
        MinimizeTrace {
            evaluations,
            original,
            minimized: current,
            reduced,
        },
    )
}

// ---------------------------------------------------------------------------
// Receipts
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct ProbeResult {
    pub id: String,
    pub base_step: String,
    pub origin: ProbeOrigin,
    pub input: ExactValue,
    pub classification: Classification,
    pub prompt: Option<Observation>,
    pub code: Option<Observation>,
    pub minimization: Option<MinimizeTrace>,
}

#[derive(Debug, Clone, Default)]
pub struct ProbeCounts {
    pub generated: usize,
    pub compared: usize,
    pub agree: usize,
    pub agree_formatting: usize,
    pub mismatch: usize,
    pub intermittent: usize,
    pub prompt_unavailable: usize,
    pub code_unavailable: usize,
    pub timed_out: usize,
    pub invalid: usize,
    pub unknown: usize,
}

impl ProbeCounts {
    pub fn from_results(results: &[ProbeResult]) -> Self {
        let mut counts = ProbeCounts {
            generated: results.len(),
            ..ProbeCounts::default()
        };
        for result in results {
            match &result.classification {
                Classification::Agree => {
                    counts.compared += 1;
                    counts.agree += 1;
                }
                Classification::AgreeFormatting => {
                    counts.compared += 1;
                    counts.agree_formatting += 1;
                }
                Classification::Mismatch { .. } => {
                    counts.compared += 1;
                    counts.mismatch += 1;
                }
                Classification::Intermittent { .. } => {
                    counts.compared += 1;
                    counts.intermittent += 1;
                }
                Classification::PromptUnavailable { .. } => counts.prompt_unavailable += 1,
                Classification::CodeUnavailable { .. } => counts.code_unavailable += 1,
                Classification::TimedOut { .. } => counts.timed_out += 1,
                Classification::Invalid { .. } => counts.invalid += 1,
                Classification::Unknown { .. } => counts.unknown += 1,
            }
        }
        counts
    }

    fn to_exact(&self) -> ExactValue {
        let pairs = [
            ("generated", self.generated),
            ("compared", self.compared),
            ("agree", self.agree),
            ("agree_formatting", self.agree_formatting),
            ("mismatch", self.mismatch),
            ("intermittent", self.intermittent),
            ("prompt_unavailable", self.prompt_unavailable),
            ("code_unavailable", self.code_unavailable),
            ("timed_out", self.timed_out),
            ("invalid", self.invalid),
            ("unknown", self.unknown),
        ];
        ExactValue::Object(
            pairs
                .into_iter()
                .map(|(key, value)| {
                    (
                        key.to_string(),
                        ExactValue::Int(BigInt::from_u64(value as u64)),
                    )
                })
                .collect(),
        )
    }
}

#[derive(Debug, Clone)]
pub struct ProbeReceipt {
    pub schema_version: String,
    pub generator: String,
    pub seed: u64,
    pub limits: ProbeLimits,
    pub commit: Option<String>,
    pub dirty: Option<bool>,
    /// How the prompt-side observations were produced: `interpreter`, `jit-artifact`,
    /// `injected-fake`, ...
    pub prompt_side: String,
    /// How the code-side observations were produced: `code-target`, `injected-fake`, ...
    pub code_side: String,
    pub results: Vec<ProbeResult>,
}

impl ProbeReceipt {
    pub fn new(seed: u64, limits: ProbeLimits, prompt_side: &str, code_side: &str) -> Self {
        Self {
            schema_version: RECEIPT_SCHEMA.to_string(),
            generator: format!("{GENERATOR}+v{GENERATOR_VERSION}"),
            seed,
            limits,
            commit: None,
            dirty: None,
            prompt_side: prompt_side.to_string(),
            code_side: code_side.to_string(),
            results: Vec::new(),
        }
    }

    pub fn counts(&self) -> ProbeCounts {
        ProbeCounts::from_results(&self.results)
    }
}

fn exact_u64(n: u64) -> ExactValue {
    ExactValue::Int(BigInt::from_u64(n))
}

fn limits_to_exact(limits: &ProbeLimits) -> ExactValue {
    ExactValue::Object(vec![
        ("max_per_step".into(), exact_u64(limits.max_per_step as u64)),
        ("max_total".into(), exact_u64(limits.max_total as u64)),
        ("max_depth".into(), exact_u64(limits.max_depth as u64)),
        ("max_string".into(), exact_u64(limits.max_string as u64)),
        (
            "max_minimize_evals".into(),
            exact_u64(limits.max_minimize_evals as u64),
        ),
    ])
}

fn probe_result_to_exact(result: &ProbeResult) -> ExactValue {
    let mut fields = vec![
        ("id".to_string(), ExactValue::String(result.id.clone())),
        (
            "base_step".to_string(),
            ExactValue::String(result.base_step.clone()),
        ),
        ("origin".to_string(), result.origin.to_exact()),
        ("input".to_string(), result.input.clone()),
        (
            "classification".to_string(),
            result.classification.to_exact(),
        ),
    ];
    if let Some(prompt) = &result.prompt {
        fields.push(("prompt".to_string(), prompt.to_exact()));
    }
    if let Some(code) = &result.code {
        fields.push(("code".to_string(), code.to_exact()));
    }
    if let Some(trace) = &result.minimization {
        fields.push((
            "minimization".to_string(),
            ExactValue::Object(vec![
                (
                    "evaluations".to_string(),
                    exact_u64(trace.evaluations as u64),
                ),
                ("original".to_string(), trace.original.clone()),
                ("minimized".to_string(), trace.minimized.clone()),
                ("reduced".to_string(), ExactValue::Bool(trace.reduced)),
            ]),
        ));
    }
    ExactValue::Object(fields)
}

/// The receipt as exact JSON, with counts recomputed from the results.
pub fn receipt_json(receipt: &ProbeReceipt) -> ExactValue {
    let counts = receipt.counts();
    ExactValue::Object(vec![
        (
            "schema_version".to_string(),
            ExactValue::String(receipt.schema_version.clone()),
        ),
        (
            "generator".to_string(),
            ExactValue::String(receipt.generator.clone()),
        ),
        (
            "seed".to_string(),
            ExactValue::String(receipt.seed.to_string()),
        ),
        ("limits".to_string(), limits_to_exact(&receipt.limits)),
        (
            "commit".to_string(),
            receipt
                .commit
                .clone()
                .map(ExactValue::String)
                .unwrap_or(ExactValue::Null),
        ),
        (
            "dirty".to_string(),
            receipt
                .dirty
                .map(ExactValue::Bool)
                .unwrap_or(ExactValue::Null),
        ),
        (
            "prompt_side".to_string(),
            ExactValue::String(receipt.prompt_side.clone()),
        ),
        (
            "code_side".to_string(),
            ExactValue::String(receipt.code_side.clone()),
        ),
        ("counts".to_string(), counts.to_exact()),
        (
            "results".to_string(),
            ExactValue::Array(receipt.results.iter().map(probe_result_to_exact).collect()),
        ),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn cli_schema() -> Value {
        json!({
            "type": "object",
            "properties": {
                "argv": { "type": "array", "items": { "type": "string" } },
                "stdin": { "type": "string" }
            },
            "required": ["argv"],
            "additionalProperties": false
        })
    }

    fn base_input() -> ExactValue {
        ExactValue::Object(vec![(
            "argv".to_string(),
            ExactValue::Array(vec![
                ExactValue::String("5".to_string()),
                ExactValue::String("C".to_string()),
                ExactValue::String("F".to_string()),
            ]),
        )])
    }

    fn texts(probes: &[Probe]) -> Vec<String> {
        probes
            .iter()
            .map(|p| stringify_exact_json(&p.input))
            .collect()
    }

    #[test]
    fn generation_is_deterministic_and_ids_are_stable() {
        let limits = ProbeLimits::default();
        let first = generate_probes("step-1", &base_input(), &cli_schema(), 7, &limits);
        let second = generate_probes("step-1", &base_input(), &cli_schema(), 7, &limits);
        assert_eq!(texts(&first), texts(&second));
        assert_eq!(
            first.iter().map(|p| p.id.clone()).collect::<Vec<_>>(),
            second.iter().map(|p| p.id.clone()).collect::<Vec<_>>()
        );
        assert_eq!(first[0].id, "p1-step-1");
    }

    #[test]
    fn a_different_seed_changes_only_the_seeded_tail() {
        let limits = ProbeLimits {
            max_per_step: 1000,
            ..ProbeLimits::default()
        };
        let a = generate_probes("s", &base_input(), &cli_schema(), 1, &limits);
        let b = generate_probes("s", &base_input(), &cli_schema(), 2, &limits);
        let a_boundary: Vec<_> = a
            .iter()
            .filter(|p| !matches!(p.origin, ProbeOrigin::Seeded { .. }))
            .map(|p| stringify_exact_json(&p.input))
            .collect();
        let b_boundary: Vec<_> = b
            .iter()
            .filter(|p| !matches!(p.origin, ProbeOrigin::Seeded { .. }))
            .map(|p| stringify_exact_json(&p.input))
            .collect();
        assert_eq!(a_boundary, b_boundary);
        let a_seeded: Vec<_> = a
            .iter()
            .filter(|p| matches!(p.origin, ProbeOrigin::Seeded { .. }))
            .map(|p| stringify_exact_json(&p.input))
            .collect();
        let b_seeded: Vec<_> = b
            .iter()
            .filter(|p| matches!(p.origin, ProbeOrigin::Seeded { .. }))
            .map(|p| stringify_exact_json(&p.input))
            .collect();
        assert_ne!(a_seeded, b_seeded, "seed must change the seeded probes");
    }

    #[test]
    fn string_mutation_battery_covers_numeric_parsing_edges() {
        let labels: Vec<String> = string_mutations("5", 64)
            .into_iter()
            .map(|(label, _)| label)
            .collect();
        for wanted in [
            "string:empty",
            "string:leading-dot",
            "string:trailing-dot",
            "string:plus-one",
            "string:negative-zero",
            "string:exponent",
            "string:nan",
            "string:infinity",
        ] {
            assert!(labels.iter().any(|l| l == wanted), "missing {wanted:?}");
        }
    }

    #[test]
    fn capped_generation_still_reaches_the_high_value_string_edges() {
        let probes = generate_probes(
            "s",
            &base_input(),
            &cli_schema(),
            0,
            &ProbeLimits::default(),
        );
        let generated: Vec<String> = probes
            .iter()
            .filter(
                |p| matches!(&p.origin, ProbeOrigin::Boundary { path, .. } if path == "/argv/0"),
            )
            .map(|p| {
                p.input.as_object().unwrap()[0].1.as_array().unwrap()[0]
                    .as_str()
                    .unwrap()
                    .to_string()
            })
            .collect();
        for wanted in ["", ".5", "5.", "+1", "-0"] {
            assert!(
                generated.iter().any(|v| v == wanted),
                "missing {wanted:?} in {generated:?}"
            );
        }
    }

    #[test]
    fn schema_inadmissible_mutations_are_labeled_invalid() {
        let limits = ProbeLimits::default();
        let probes = generate_probes("s", &base_input(), &cli_schema(), 0, &limits);
        assert!(
            probes
                .iter()
                .any(|p| matches!(p.origin, ProbeOrigin::Invalid { .. })),
            "origins: {:?}",
            probes.iter().map(|p| p.origin.kind()).collect::<Vec<_>>()
        );
        for probe in &probes {
            if matches!(probe.origin, ProbeOrigin::Boundary { .. }) {
                assert!(schema_admits(&cli_schema(), &probe.input));
            }
        }
    }

    #[test]
    fn permissive_schema_keeps_structural_mutations_as_boundaries() {
        let limits = ProbeLimits::default();
        let probes = generate_probes("s", &base_input(), &json!({}), 0, &limits);
        assert!(!probes
            .iter()
            .any(|p| matches!(p.origin, ProbeOrigin::Invalid { .. })));
        assert!(probes.iter().any(|p| matches!(
            &p.origin,
            ProbeOrigin::Boundary { label, .. } if label == "array:empty"
        )));
    }

    #[test]
    fn arrays_produce_empty_first_only_duplicate_and_extra() {
        let limits = ProbeLimits::default();
        let probes = generate_probes("s", &base_input(), &json!({}), 0, &limits);
        let labels: Vec<String> = probes
            .iter()
            .filter_map(|p| match &p.origin {
                ProbeOrigin::Boundary { label, .. } => Some(label.clone()),
                _ => None,
            })
            .collect();
        for wanted in [
            "array:empty",
            "array:first-only",
            "array:first-twice",
            "array:one-extra",
        ] {
            assert!(
                labels.iter().any(|l| l == wanted),
                "missing {wanted}: {labels:?}"
            );
        }
    }

    #[test]
    fn objects_lose_keys_and_gain_an_unexpected_one() {
        let input = ExactValue::Object(vec![
            ("method".to_string(), ExactValue::String("GET".to_string())),
            ("path".to_string(), ExactValue::String("/x".to_string())),
        ]);
        let probes = generate_probes("s", &input, &json!({}), 0, &ProbeLimits::default());
        let labels: Vec<String> = probes
            .iter()
            .filter_map(|p| match &p.origin {
                ProbeOrigin::Boundary { label, .. } => Some(label.clone()),
                _ => None,
            })
            .collect();
        assert!(labels.contains(&"object:drop-path".to_string()));
        assert!(labels.contains(&"object:unexpected-key".to_string()));
        assert!(labels.contains(&"object:empty".to_string()));
    }

    #[test]
    fn duplicates_are_dropped_and_the_cap_holds() {
        let limits = ProbeLimits {
            max_per_step: 10,
            ..ProbeLimits::default()
        };
        let probes = generate_probes("s", &base_input(), &json!({}), 0, &limits);
        assert!(probes.len() <= 10);
        let mut seen = Vec::new();
        for probe in &probes {
            let key = stringify_exact_json(&probe.input);
            assert!(!seen.contains(&key), "duplicate probe {key}");
            seen.push(key);
        }
    }

    #[test]
    fn long_strings_respect_the_byte_cap() {
        let input = ExactValue::Object(vec![(
            "argv".to_string(),
            ExactValue::Array(vec![ExactValue::String("x".repeat(100))]),
        )]);
        let limits = ProbeLimits {
            max_string: 8,
            ..ProbeLimits::default()
        };
        let probes = generate_probes("s", &input, &json!({}), 0, &limits);
        for probe in probes {
            let text = stringify_exact_json(&probe.input);
            assert!(text.len() < 400, "unbounded probe: {text}");
        }
    }

    #[test]
    fn classification_agrees_on_identical_runs() {
        let a = Observation::ran(0, "hi\n", "");
        let b = Observation::ran(0, "hi\n", "");
        assert!(matches!(classify(&a, &b), Classification::Agree));
    }

    #[test]
    fn classification_separates_formatting_from_behavior() {
        let a = Observation::ran(0, "hi\r\nthere\r\n", "");
        let b = Observation::ran(0, "hi\nthere", "");
        assert!(matches!(classify(&a, &b), Classification::AgreeFormatting));
        let c = Observation::ran(0, "bye\n", "");
        match classify(&a, &c) {
            Classification::Mismatch { fields } => assert!(fields.contains(&"stdout".to_string())),
            other => panic!("expected mismatch, got {other:?}"),
        }
    }

    #[test]
    fn classification_names_every_differing_field() {
        let a = Observation::ran(0, "out", "err").with_result(ExactValue::Bool(true));
        let b = Observation::ran(1, "out", "other");
        match classify(&a, &b) {
            Classification::Mismatch { fields } => {
                assert!(fields.contains(&"exit_code".to_string()));
                assert!(fields.contains(&"stderr".to_string()));
                assert!(fields.contains(&"result".to_string()));
            }
            other => panic!("expected mismatch, got {other:?}"),
        }
    }

    #[test]
    fn classification_never_treats_not_run_as_agreement() {
        let ran = Observation::ran(0, "", "");
        let unavailable = Observation::unavailable("runtime-client is not installed");
        match classify(&unavailable, &ran) {
            Classification::PromptUnavailable { reason } => {
                assert!(reason.contains("runtime-client"))
            }
            other => panic!("expected prompt-unavailable, got {other:?}"),
        }
        assert!(matches!(
            classify(&Observation::timed_out(), &ran),
            Classification::TimedOut { side: Side::Prompt }
        ));
        assert!(matches!(
            classify(&ran, &Observation::invalid_input("bad argv")),
            Classification::Invalid {
                side: Side::Code,
                ..
            }
        ));
    }

    #[test]
    fn repeated_runs_reveal_intermittence_before_comparison() {
        let prompt = vec![
            Observation::ran(0, "ok", ""),
            Observation::ran(1, "bad", ""),
            Observation::ran(0, "ok", ""),
        ];
        let code = vec![Observation::ran(0, "ok", "")];
        match classify_repeated(&prompt, &code) {
            Classification::Intermittent { side, runs, passes } => {
                assert_eq!(side, Side::Prompt);
                assert_eq!(runs, 3);
                assert_eq!(passes, 2);
            }
            other => panic!("expected intermittent, got {other:?}"),
        }
    }

    #[test]
    fn repeated_agreeing_runs_compare_normally() {
        let prompt = vec![Observation::ran(0, "ok", ""), Observation::ran(0, "ok", "")];
        let code = vec![Observation::ran(0, "ok", "")];
        assert!(matches!(
            classify_repeated(&prompt, &code),
            Classification::Agree
        ));
    }

    #[test]
    fn minimization_shrinks_an_argv_to_the_reproducing_argument() {
        let start = ExactValue::Array(vec![
            ExactValue::String("5".to_string()),
            ExactValue::String("C".to_string()),
            ExactValue::String("F".to_string()),
        ]);
        let (minimized, trace) = minimize_input(
            &start,
            |candidate| stringify_exact_json(candidate).contains("\"5\""),
            100,
        );
        assert_eq!(
            stringify_exact_json(&minimized),
            stringify_exact_json(&ExactValue::Array(vec![ExactValue::String(
                "5".to_string()
            )]))
        );
        assert!(trace.reduced);
        assert!(trace.evaluations > 0 && trace.evaluations <= 100);
    }

    #[test]
    fn minimization_keeps_the_original_when_nothing_smaller_reproduces() {
        let start = ExactValue::String("keep-me".to_string());
        let (minimized, trace) = minimize_input(&start, |_| false, 100);
        assert!(exact_deep_eq(&minimized, &start));
        assert!(!trace.reduced);
    }

    #[test]
    fn minimization_respects_the_evaluation_budget() {
        let start = ExactValue::Array(vec![
            ExactValue::String("a".to_string()),
            ExactValue::String("b".to_string()),
            ExactValue::String("c".to_string()),
        ]);
        let (_, trace) = minimize_input(&start, |_| true, 1);
        assert_eq!(trace.evaluations, 1);
    }

    #[test]
    fn receipt_counts_are_recomputed_from_results() {
        let mut receipt =
            ProbeReceipt::new(5, ProbeLimits::default(), "injected-fake", "injected-fake");
        receipt.results = vec![
            ProbeResult {
                id: "p1-s".to_string(),
                base_step: "s".to_string(),
                origin: ProbeOrigin::Boundary {
                    path: "/argv/0".to_string(),
                    label: "string:.5".to_string(),
                },
                input: ExactValue::String("x".to_string()),
                classification: Classification::Agree,
                prompt: None,
                code: None,
                minimization: None,
            },
            ProbeResult {
                id: "p2-s".to_string(),
                base_step: "s".to_string(),
                origin: ProbeOrigin::Invalid {
                    path: "/argv/0".to_string(),
                    label: "string:empty".to_string(),
                },
                input: ExactValue::String("".to_string()),
                classification: Classification::Mismatch {
                    fields: vec!["stdout".to_string()],
                },
                prompt: Some(Observation::ran(0, "a", "")),
                code: Some(Observation::ran(0, "b", "")),
                minimization: Some(MinimizeTrace {
                    evaluations: 2,
                    original: ExactValue::String("abc".to_string()),
                    minimized: ExactValue::String("a".to_string()),
                    reduced: true,
                }),
            },
        ];
        let json = receipt_json(&receipt);
        let text = stringify_exact_json(&json);
        assert!(text.contains("\"schema_version\":\"pdd.probe.v1\""));
        assert!(text.contains("\"generated\":2"));
        assert!(text.contains("\"mismatch\":1"));
        assert!(text.contains("\"agree\":1"));
        assert!(text.contains("\"seed\":\"5\""));
    }

    fn text(value: &str) -> ExactValue {
        ExactValue::String(value.to_string())
    }

    fn probe_with(input: ExactValue, id: &str) -> Probe {
        Probe {
            id: id.to_string(),
            base_step: "s".to_string(),
            input,
            origin: ProbeOrigin::Boundary {
                path: "/argv".to_string(),
                label: "test".to_string(),
            },
        }
    }

    #[test]
    fn campaign_finds_classifies_and_minimizes_a_mismatch() {
        let probes = vec![
            probe_with(ExactValue::Array(vec![text("5"), text("C")]), "p1"),
            probe_with(
                ExactValue::Array(vec![text(".5"), text("C"), text("F")]),
                "p2",
            ),
        ];
        let contains_dot_five = |v: &ExactValue| stringify_exact_json(v).contains("\".5\"");
        let prompt = |_: &Probe| Observation::ran(0, "32.9", "");
        let code = |p: &Probe| {
            if contains_dot_five(&p.input) {
                Observation::ran(2, "not a number", "")
            } else {
                Observation::ran(0, "32.9", "")
            }
        };
        let (results, stats) = run_campaign(
            &probes,
            &ProbeLimits::default(),
            &CampaignLimits::default(),
            prompt,
            code,
        );
        assert_eq!(results.len(), 2);
        assert!(matches!(results[0].classification, Classification::Agree));
        assert!(matches!(
            results[1].classification,
            Classification::Mismatch { .. }
        ));
        let trace = results[1]
            .minimization
            .as_ref()
            .expect("minimization trace");
        assert!(trace.reduced);
        assert_eq!(
            stringify_exact_json(&trace.minimized),
            stringify_exact_json(&ExactValue::Array(vec![text(".5")]))
        );
        assert_eq!(stats.minimized, 1);
        assert!(stats.prompt_calls >= 2 && stats.code_calls >= 2);
    }

    #[test]
    fn campaign_budget_marks_later_probes_unavailable() {
        let probes: Vec<Probe> = (0..3)
            .map(|i| probe_with(ExactValue::Array(vec![text("x")]), &format!("p{i}")))
            .collect();
        let (results, stats) = run_campaign(
            &probes,
            &ProbeLimits::default(),
            &CampaignLimits {
                repeats: 1,
                max_prompt_calls: 1,
                minimize: false,
            },
            |_| Observation::ran(0, "x", ""),
            |_| Observation::ran(0, "x", ""),
        );
        assert_eq!(stats.prompt_calls, 1);
        assert!(matches!(results[0].classification, Classification::Agree));
        for result in &results[1..] {
            assert!(matches!(
                result.classification,
                Classification::PromptUnavailable { .. }
            ));
        }
    }

    #[test]
    fn campaign_repeats_expose_intermittence() {
        let probes = vec![probe_with(ExactValue::Array(vec![text("x")]), "p1")];
        let mut n = 0;
        let prompt = |_: &Probe| {
            n += 1;
            if n % 2 == 1 {
                Observation::ran(0, "ok", "")
            } else {
                Observation::ran(1, "bad", "")
            }
        };
        let (results, _) = run_campaign(
            &probes,
            &ProbeLimits::default(),
            &CampaignLimits {
                repeats: 2,
                max_prompt_calls: 10,
                minimize: false,
            },
            prompt,
            |_| Observation::ran(0, "ok", ""),
        );
        match &results[0].classification {
            Classification::Intermittent { side, runs, passes } => {
                assert_eq!(*side, Side::Prompt);
                assert_eq!(*runs, 2);
                assert_eq!(*passes, 1);
            }
            other => panic!("expected intermittent, got {other:?}"),
        }
    }

    #[test]
    fn campaign_does_not_repeat_an_unavailable_prompt() {
        let probes = vec![probe_with(ExactValue::Array(vec![text("x")]), "p1")];
        let (_, stats) = run_campaign(
            &probes,
            &ProbeLimits::default(),
            &CampaignLimits {
                repeats: 3,
                max_prompt_calls: 10,
                minimize: false,
            },
            |_| Observation::unavailable("runtime-client is not installed"),
            |_| Observation::ran(0, "x", ""),
        );
        assert_eq!(stats.prompt_calls, 1);
    }
}
