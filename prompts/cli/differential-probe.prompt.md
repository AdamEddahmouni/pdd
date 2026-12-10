# Differential probe

Own `crates/pdd-runtime/src/compiled_test/probe.rs`, the pure engine behind `pdd test --target both --probe`. It looks for inputs where the Prompt Interpreter and the declared code disagree on inputs no Story step covers (#3762), then records reproducible evidence. It never decides which side is right.

## Domain decisions

- **One input, two sides, never agree by default.** A probe is compared only when both sides ran it and returned a comparable observation. A side that did not run is classified by why it did not run (`prompt-unavailable`, `code-unavailable`, `invalid`, `timed-out`), never counted as agreement.
- **Deterministic generation.** The same step input, schema, seed, and limits always produce the same probes in the same order. Generation reads no clock and iterates no hash map; object keys keep their document order.
- **Schema-guided, not schema-limited.** A *boundary* probe stays admissible to the declared interface schema. An *invalid* probe is kept only when the schema rejects it; it exercises error handling and is labeled invalid, so two sides that reject it identically are agreeing on rejection, not on a result.
- **Boundary values first, per leaf.** Strings: empty, whitespace, `0`, `-0`, `+1`, `.5`, `5.`, `1e3`, `NaN`, `Infinity`, the sample with its last character removed, the sample doubled, a 64-byte overflow, and non-ASCII text. Numbers: `0`, `1`, `-1`, the sample plus and minus one, `0.5`, `-0.5`, and the exact-integer limits. Booleans flip. Arrays: empty, first element only, first element twice, one mutated element, one extra element. Objects: empty, each key removed, each value mutated, one unexpected key. `null` stays `null`. Recursion stops at `max_depth`; strings stop at `max_string` bytes.
- **Seeded combinations.** After the ordered boundary probes, a SplitMix64 stream keyed by the recorded seed mixes mutations from different leaves for at most the remaining budget. The seed is part of the receipt, so every probe reproduces.
- **Narrow normalization.** Line endings compare as LF. A difference that disappears under line-ending normalization alone is `agree-formatting`, not behavioral agreement. Exit code, stdout, stderr, and structured result are otherwise compared exactly with BigInt-safe equality.
- **Classification vocabulary.** `agree`, `agree-formatting`, `mismatch` (named fields), `intermittent` (a side disagreed with itself across repeats), `prompt-unavailable`, `code-unavailable`, `timed-out`, `invalid`, `unknown`. One stochastic interpreter answer is never an infallible oracle; repeated samples are required before calling a mismatch confirmed.
- **Bounded greedy minimization.** ddmin removes arguments, shortens strings, zeroes numbers, and drops object keys while the mismatch still reproduces. Every evaluation is counted and capped; when nothing smaller reproduces, the original input is kept.
- **Receipts are evidence, not claims.** A receipt records schema version, generator version, seed, limits, per-probe origin, input, both observations, classification, minimized input, and minimization trace. It records commit and dirty state when the caller knows them. It never presents a mock as a real interpreter run: the caller supplies observations, and `side_label` says where they came from.

## Public contract

```rust
pub struct ProbeLimits { pub max_per_step: usize, pub max_total: usize, pub max_depth: usize, pub max_string: usize, pub max_minimize_evals: usize }
pub enum ProbeOrigin { Boundary { path: String, label: String }, Invalid { path: String, label: String }, Seeded { seed: u64 } }
pub struct Probe { pub id: String, pub base_step: String, pub input: ExactValue, pub origin: ProbeOrigin }
pub fn generate_probes(base_step: &str, input: &ExactValue, schema: &Value, seed: u64, limits: &ProbeLimits) -> Vec<Probe>
pub fn schema_admits(schema: &Value, value: &ExactValue) -> bool

pub enum ObservationState { Ran, InvalidInput, Unavailable, TimedOut }
pub struct Observation { pub state: ObservationState, pub exit_code: Option<i32>, pub stdout: String, pub stderr: String, pub result: Option<ExactValue>, pub detail: Option<String> }
impl Observation { pub fn ran(exit_code: i32, stdout: impl Into<String>, stderr: impl Into<String>) -> Self; pub fn with_result(self, result: ExactValue) -> Self; pub fn invalid_input(reason: impl Into<String>) -> Self; pub fn unavailable(reason: impl Into<String>) -> Self; pub fn timed_out() -> Self; pub fn signature(&self) -> String }
pub enum Side { Prompt, Code }
pub enum Classification { Agree, AgreeFormatting, Mismatch { fields: Vec<String> }, Intermittent { side: Side, runs: u32, passes: u32 }, PromptUnavailable { reason: String }, CodeUnavailable { reason: String }, TimedOut { side: Side }, Invalid { side: Side, reason: String }, Unknown { reason: String } }
pub fn classify(prompt: &Observation, code: &Observation) -> Classification
pub fn classify_repeated(prompt: &[Observation], code: &[Observation]) -> Classification

pub struct MinimizeTrace { pub evaluations: usize, pub original: ExactValue, pub minimized: ExactValue, pub reduced: bool }
pub fn minimize_input(start: &ExactValue, reproduces: impl FnMut(&ExactValue) -> bool, max_evals: usize) -> (ExactValue, MinimizeTrace)

pub struct ProbeResult { pub id: String, pub base_step: String, pub origin: ProbeOrigin, pub input: ExactValue, pub classification: Classification, pub prompt: Option<Observation>, pub code: Option<Observation>, pub minimization: Option<MinimizeTrace> }

pub struct CampaignLimits { pub repeats: u32, pub max_prompt_calls: usize, pub minimize: bool }
pub struct CampaignStats { pub prompt_calls: usize, pub code_calls: usize, pub minimized: usize }
pub fn run_campaign(probes: &[Probe], limits: &ProbeLimits, campaign: &CampaignLimits, prompt: impl FnMut(&Probe) -> Observation, code: impl FnMut(&Probe) -> Observation) -> (Vec<ProbeResult>, CampaignStats)
pub struct ProbeCounts { pub generated: usize, pub compared: usize, pub agree: usize, pub agree_formatting: usize, pub mismatch: usize, pub intermittent: usize, pub prompt_unavailable: usize, pub code_unavailable: usize, pub timed_out: usize, pub invalid: usize, pub unknown: usize }
pub struct ProbeReceipt { pub schema_version: String, pub generator: String, pub seed: u64, pub limits: ProbeLimits, pub commit: Option<String>, pub dirty: Option<bool>, pub prompt_side: String, pub code_side: String, pub results: Vec<ProbeResult> }
impl ProbeReceipt { pub fn new(seed: u64, limits: ProbeLimits, prompt_side: &str, code_side: &str) -> Self; pub fn counts(&self) -> ProbeCounts }
pub fn receipt_json(receipt: &ProbeReceipt) -> ExactValue
```

- `generate_probes` returns at most `max_per_step` probes for one step input and never more than `max_total` overall across calls the caller makes. Probe ids are `p<index>-<base_step>` in generation order and are stable for the same inputs.
- `schema_admits` implements the restricted JSON-Schema subset PDD prompts use: `type` (single or a list), `enum`, `oneOf`, object `properties`/`required`/`additionalProperties`, array `items`, and string `minLength`/`maxLength`.
- `classify` returns `Agree` only when both observations ran and every compared field is equal; `AgreeFormatting` only when they differ solely by line endings or a trailing newline. When a side did not run, its `detail` becomes the reason. A timed-out side is `TimedOut` even if the other side finished; an invalid-input side is `Invalid` before any cross-side verdict.
- `classify_repeated` first looks for self-disagreement within each side's observations by comparing each observation's `signature`. If a side's signatures differ, the result is `Intermittent` naming that side with `runs` (observation count) and `passes` (observations that ran and exited `0`). Otherwise it classifies the last observation of each side.
- `minimize_input` tries candidates in this order: drop each array element from the end; shorten each string to half; replace each number with zero; remove each object key from the end. It keeps the first candidate that still reproduces and repeats until none does or the budget is spent.
- `run_campaign` clamps `repeats` to 1..=10, and checks `max_prompt_calls` before every prompt-side call (an exhausted budget yields an `unavailable` observation rather than a call). Prompt repeats stop early after an `unavailable`, `timed-out`, or `invalid-input` observation. Only a `Mismatch` is minimized, and minimization's own prompt calls come from the same budget. The result records the original probe input and the last observation of each side; `CampaignStats` counts every prompt and code call actually made and every mismatch that shrank.
- `receipt_json` emits `{"schema_version":"pdd.probe.v1",...}` with exact inputs and observations, and `counts` recomputed from `results`.

## Dependencies

- [Compiled Story checks](compiled-test.prompt.md) supplies the exact-JSON value type (`ExactValue`, `exact_deep_eq`, `stringify_exact_json`) and the code-test report this engine annotates.
