# Contributing to Orca

Thank you for contributing to **Orca**! Orca is a security-conscious, local-first desktop voice assistant for Omarchy Linux. This guide covers local development, test verification, architecture/governance gates, mandatory security invariants, and pull request expectations.

---

## Development Prerequisites

- **Rust** (stable toolchain, edition 2021, MSRV `1.89` per `Cargo.toml`) with `clippy` and `rustfmt`
- **Node.js 20+** (built-in `node --test` runner — zero npm dependencies)
- **Python 3** (standard library only — used for `scripts/check-module-dag.py`)
- **Linux utilities (for full host integration & lint checks):**
  - `bubblewrap` (`bwrap >= 0.9` with `--tmp-overlay` and unprivileged user namespaces enabled) and `passt` (`/usr/bin/pasta`) for live kernel worker sandbox and loopback-isolation tests
  - `git` (for isolated git worktree tests)
  - `systemd-analyze` (for verifying `systemd/orcad.service`)
  - `shellcheck` (optional locally, enforced in CI for `install.sh`, `uninstall.sh`, `scripts/check-versions.sh`, `packaging/PKGBUILD`, and `packaging/orca.install`)
  - `qmllint` (optional, for validating `shell-plugin/orca.presence/*.qml` on Omarchy/Qt6 systems)

### Recommended Git Blame Setup

Configure Git to ignore the baseline `rustfmt` commit recorded in `.git-blame-ignore-revs` so `git blame` points to meaningful logic commits:

```bash
git config blame.ignoreRevsFile .git-blame-ignore-revs
```

---

## Verification Suites

Run all relevant checks locally before opening a pull request. All automated tests run silently without audio playback or cloud API calls.

### 1. Rust Format, Lint, Rustdoc & Tests

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
ORCA_REQUIRE_BWRAP_TESTS=1 cargo test --all-targets
cargo build --locked --bins
python3 review/replay.py
```

The [Linux replay](review/replay.py) uses temporary homes, loopback sockets, synthetic recordings and stub launchers. It terminates only the daemons it starts. Run the optional [software benchmark](review/benchmark.py) with `python3 -B review/benchmark.py` on a machine with Kokoro, ONNX Runtime and espeak-ng installed. It writes PCM to a test process and never opens an audio device.

> **Note for restricted container environments:** `src/harness/sandbox.rs` contains **46** sandbox tests, including **15** `bwrap_*` tests (covering live `bubblewrap` namespace isolation, ephemeral `--tmp-overlay` config protection, per-job `SessionStaging` quarantine, and `NoNewPrivileges`-safe `/usr/bin/pasta` loopback isolation). On a standard Linux host with `bubblewrap >= 0.9` and `passt` installed, set `ORCA_REQUIRE_BWRAP_TESTS=1` so namespace tests fail loudly instead of silently skipping. If you are running inside a container or CI runner that restricts unprivileged user namespaces, run `cargo test --all-targets -- --skip harness::sandbox::tests::bwrap_` (all argv-construction, fail-closed, cross-harness isolation, and env-scrub unit tests still execute).

### 2. Native `omarchy-shell` QML & Model Tests

```bash
node shell-plugin/orca.presence/tests/model_test.mjs

# When Omarchy shell QML modules are installed:
qmllint -I /usr/share/omarchy/shell shell-plugin/orca.presence/*.qml
```

### 3. MV3 Browser Extension Tests

```bash
node extension/orca-browser-bridge/scripts/derive-extension-id.mjs
node --test extension/orca-browser-bridge/tests/*.test.mjs
```

### 4. Version Parity, Module DAG, Shell & Systemd Checks

```bash
# Verify Cargo.toml version parity across Cargo.lock, PKGBUILD, manifests, extension fallbacks, and docs
./scripts/check-versions.sh

# Inspect src/lib.rs module coupling & enforce the cyclic SCC ratchet (0 = strict pure DAG)
python3 scripts/check-module-dag.py --report --max-scc-size 24

# Syntax & lint checks for installer, uninstaller, helper scripts, and Arch packaging
bash -n install.sh uninstall.sh packaging/PKGBUILD scripts/check-versions.sh
sh -n packaging/orca.install
shellcheck install.sh uninstall.sh scripts/check-versions.sh
shellcheck -s bash -e SC2034,SC2154,SC2164 packaging/PKGBUILD
shellcheck -s sh -e SC2148 packaging/orca.install

# Verify systemd user unit directives
systemd-analyze --user verify systemd/orcad.service
```

---

## Strict Security Invariants

Every pull request is reviewed against Orca's core security invariants. Changes that violate these rules will not be merged:

1. **Zero `sh -c` and Zero `sudo`:**
   - Never invoke `sh -c`, `bash -c`, or shell string interpolation in Rust, JS, QML, or install scripts. Construct non-harness subprocesses through centralized `orca::proc` (`src/proc.rs`) with explicit argv arrays, or use `zbus` D-Bus / Unix sockets.
   - Never invoke `sudo` or add privilege-escalation paths.
2. **Strict Tool Allowlists & `RiskClass` Separation (`TOOL_REGISTRY`):**
   - `TOOL_REGISTRY` (`src/actions.rs`) is the single source of truth for all Orca tools. Destructive or explicit-only operations (`RiskClass::ReversibleWarn` / `RiskClass::ExplicitOnly`) must **never** be marked `llm_eligible = true` or exposed via `brain_tool_declarations()` / `brain_tool_declarations_for_privacy_mode()` (or its compatibility alias `gemini_tool_declarations()`), and must be hard-rejected if invoked with `ToolOrigin::Llm`.
   - Local `$0` voice routines (`ROUTINE_ALLOWED_TOOLS` in `src/memory.rs`) must contain only non-destructive, non-exfiltrating local desktop tools.
   - Browser URLs must strictly validate `http://` or `https://` schemes; never allow `file://`, `javascript:`, `data:`, `chrome://`, or `brave://`.
3. **Mandatory Taint Propagation (`LlmTurnPolicy`):**
   - Any new tool that reads untrusted external or local file content must mark the appropriate taint flag in `LlmTurnPolicy` (`src/actions.rs`) and add unit tests proving that tainted turns cannot poison/read personal memory (`memory_*`), list/trigger routines (`routine_*`), or exfiltrate data across tools.
4. **Symlink, Sandbox & Environment-Scrubbing Hygiene:**
   - Config, state, routine, socket, and export paths must enforce owner-only permissions (`0700` dirs / `0600` files) and refuse symlinks (`O_NOFOLLOW` + full-ancestor validation where reading or writing sensitive user files).
   - Never weaken `bwrap >= 0.9` fail-closed `Execute` enforcement, `SessionStaging` quarantine, `/usr/bin/pasta` loopback isolation, ancestor overlap checks, or centralized `orca::proc` / worker environment scrubbing (`GEMINI_API_KEY`, `GOOGLE_API_KEY`, `ANTHROPIC_API_KEY`, `ANTHROPIC_WORKSPACE_ID`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `OLLAMA_API_KEY`, `ORCA_*`, custom `[brain].api_key_env`, and ambient worker tokens/secrets).
5. **A2UI "Data, Not Code" Parity:**
   - Any schema or component validation change in `src/a2ui.rs` must maintain byte-for-byte parity with `shell-plugin/orca.presence/Model.js` and its test suite (`model_test.mjs`).
   - All QML text rendering must remain `Text.PlainText`; never introduce `innerHTML`, rich-text HTML parsing, or `eval()` in QML, the MV3 extension, or documentation scripts.
6. **Zero Secrets or Personal Data in Code & Fixtures:**
   - Never commit API keys, tokens, `.env` files, personal home paths, personal names, emails, or real user locations in source code, comments, config examples, or test fixtures. Use generic placeholders (`demo-app`, `Seattle`, `~/Work/demo-app`, `OWNER`).

---

## Pull Request Guidelines

- **Keep changes focused:** Prefer small, well-scoped PRs with clear motivation and regression tests.
- **Update configuration, packaging & docs together:** If you add a config key, CLI subcommand, tool, or runtime dependency, update `config.example.toml`, `packaging/PKGBUILD`, `systemd/orcad.service`, `README.md`, and `ARCHITECTURE.md` / `SECURITY.md` as appropriate.
- **Version bumps:** Whenever bumping `Cargo.toml`'s `[package].version`, run `./scripts/check-versions.sh` to verify every manifest, fallback constant, test assertion, and versioned doc stays in lockstep.
- **Formatting & EditorConfig:** Follow `.editorconfig` and `rustfmt.toml`, and run `cargo fmt --all -- --check` before submitting.
- **Testing & Docs:** Include targeted unit tests for every bug fix and new behavior. Verify `cargo clippy --all-targets -- -D warnings` and `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps` pass with zero warnings.

---

## Licensing & Developer Certificate of Origin (DCO)

Orca is licensed under the **[Apache License, Version 2.0](LICENSE)**.

By submitting a contribution to this repository, you agree that your contribution is licensed under the Apache License, Version 2.0 (per Section 5 of the license) and that you have the right to submit it under those terms. We encourage signing off your commits using the Developer Certificate of Origin (`git commit -s`):

```text
Signed-off-by: Your Name <your.email@example.com>
```
