# Adopt a module

Own `crates/pdd-cli/src/dispatch/adopt.rs`: the `pdd adopt` workflow that brings one existing module into Prompt Space and validates its candidate prompt through the existing Client JIT pipeline (#4074). It is orchestration. Compilation and local vector execution stay in `pdd jit compile` and `pdd test --jit --offline`; do not rebuild a runtime, a generator or a second artifact store here.

## Public contract

`pdd adopt <MODULE> --prompt <PROMPT.md> [--vectors PATH] [--json] [--force] [--dry-run]`

- `MODULE` is one Git-visible file or directory inside the project. A directory expands to its Git-visible files.
- `--prompt` is required. It is a Git-visible `*.prompt.md` candidate. This offline environment has no prompt-generation provider: a request without `--prompt` reports exactly that instead of inventing a prompt. Model-generated, human-authored and fixture prompts stay distinguishable in the report and receipt.
- `--vectors` names a Git-visible scenario JSON file. When omitted, the workflow uses the canonical Story test whose steps name the candidate prompt, and reports which file it chose.
- `--force` re-runs an unchanged verified module. `--dry-run` reports identity and planned work without calling out.
- Exit codes: `0` verified or unchanged, `1` compilation or vector failure, `2` invalid selection or unsafe input, `3` nothing could be verified (for example no vectors).

## Domain decisions

- **Identity is content.** The receipt records the candidate prompt digest, every dependency contract digest, the test-vector digest, the pdd version and the Runtime Client version when one is configured. Paths alone are never identity.
- **Invalidation is field by field.** A changed candidate prompt, dependency contract or runtime version requires compilation and verification. A changed test vector requires verification only, because the compiled artifact is still valid. `--force` requires both. An unchanged verified receipt makes no child call.
- **One receipt per prompt.** Receipts live under `.pdd/adopt/` and are written to a temporary file then renamed. Never write a receipt through a symbolic link and never leave a partially written one.
- **Dependency context comes from the prompt.** Contracts are resolved from the prompt's `## Dependencies` section and the same reference rules as prompt hygiene. A referenced contract that is not Git-visible is reported as missing context; never silently drop it.
- **The interface is the module contract.** Operations come from the candidate prompt's Runtime interface. A prompt without one is reported as a compile-blocking diagnostic, not guessed.
- **Delegation, not imitation.** Child commands are `pdd jit compile <PROMPT> --json` and `pdd test --jit --offline <SCENARIO> --json`; their JSON is parsed, and a malformed reply is a named failure with a bounded excerpt. The runner is injected, so tests never spawn the real CLI.
- **The temporary scenario is a copy.** Verification copies the vectors to a dotted-suffix sibling (`<story>.adopt-<pid>-<n>.json`) so discovery still owns it to the same Story, then removes it on every exit. The original vector file is never edited.
- **The first mismatch is named.** A failed verification reports the first step whose status is not `returned`, with its execution kind, and falls back to a row reason or stderr. It never reports a later passing step as success.
- **Offline only.** The workflow passes `--offline`; it makes no hosted call and asserts no network isolation it did not observe.
- **JSON is one object.** `--json` prints one summary object and keeps diagnostics on stderr; text mode prints one line per outcome.

## Dependencies

- [Command catalog](command-catalog.prompt.md) for the route and its options.
- [Client JIT CLI](client-jit-cli.prompt.md) for the delegated commands and their JSON shapes.
- [Prompt hygiene](repo-hygiene-lint.prompt.md) for dependency-reference resolution rules.
