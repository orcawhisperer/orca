# Contributing to Orca

Thank you for contributing to **Orca**! Orca is a security-conscious, local-first desktop voice assistant for Omarchy Linux. This guide covers local development, test verification, mandatory security invariants, and pull request expectations.

---

## Development Prerequisites

- **Rust** (stable toolchain, edition 2021) with `clippy` and `rustfmt`
- **Node.js 20+** (built-in `node --test` runner — zero npm dependencies)
- **Linux utilities (for full host integration tests):**
  - `bubblewrap` (`bwrap`) with unprivileged user namespaces enabled for live kernel worker sandbox tests
  - `git` (for isolated git worktree tests)
  - `qmllint` (optional, for validating `shell-plugin/orca.presence/*.qml` on Omarchy/Qt6 systems)

---

## Verification Suites

Run all relevant checks locally before opening a pull request. All automated tests run silently without audio playback or cloud API calls.

### 1. Rust Lint & Unit/Integration Tests

```bash
cargo clippy --all-targets -- -D warnings
cargo test --all-targets
```

> **Note for restricted container environments:** Five integration tests in `src/harness/sandbox.rs` spawn real `bwrap` namespaces and require unprivileged Linux user namespaces. If you are running inside a container without userns support, you can still run the remaining suite cleanly by skipping only those five host-`bwrap` tests (the `bwrap` argv construction, fail-closed, cross-harness isolation, and env-scrub tests still run).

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

### 4. Installer & Packaging Script Checks

```bash
bash -n install.sh uninstall.sh packaging/PKGBUILD
```

---

## Strict Security Invariants

Every pull request is reviewed against Orca's core security invariants. Changes that violate these rules will not be merged:

1. **Zero `sh -c` and Zero `sudo`:**
   - Never invoke `sh -c`, `bash -c`, or shell string interpolation in Rust, JS, QML, or install scripts. Use `Command::new(bin).args([...])`, `zbus` D-Bus, or Unix sockets.
   - Never invoke `sudo` or add privilege-escalation paths.
2. **Strict Tool Allowlists & `RiskClass` Separation:**
   - Destructive or explicit-only operations (`RiskClass::ReversibleWarn` / `RiskClass::ExplicitOnly`) must **never** be declared to the LLM in `gemini_tool_declarations()` and must be hard-rejected if invoked with `ToolOrigin::Llm`.
   - Local `$0` voice routines (`ROUTINE_ALLOWED_TOOLS` in `src/memory.rs`) must contain only non-destructive, non-exfiltrating local desktop tools.
   - Browser URLs must strictly validate `http://` or `https://` schemes; never allow `file://`, `javascript:`, `data:`, `chrome://`, or `brave://`.
3. **Mandatory Taint Propagation (`LlmTurnPolicy`):**
   - Any new tool that reads untrusted external or local file content must mark the appropriate taint flag in `LlmTurnPolicy` (`src/actions.rs`) and add unit tests proving that tainted turns cannot poison/read personal memory (`memory_*`), list/trigger routines (`routine_*`), or exfiltrate data across tools.
4. **Symlink & Permission Hygiene:**
   - Config, state, routine, socket, and export paths must enforce owner-only permissions (`0700` dirs / `0600` files) and refuse symlinks (`O_NOFOLLOW` + full-ancestor validation where reading or writing sensitive user files).
   - Never weaken `bwrap` sandbox masks, ancestor overlap checks, or environment scrubbing (`GEMINI_API_KEY`, `GOOGLE_API_KEY`, `ORCA_*`).
5. **A2UI "Data, Not Code" Parity:**
   - Any schema or component validation change in `src/a2ui.rs` must maintain byte-for-byte parity with `shell-plugin/orca.presence/Model.js` and its test suite (`model_test.mjs`).
   - All QML text rendering must remain `Text.PlainText`; never introduce `innerHTML`, rich-text HTML parsing, or `eval()` in QML, the MV3 extension, or documentation scripts.
6. **Zero Secrets or Personal Data in Code & Fixtures:**
   - Never commit API keys, tokens, `.env` files, personal home paths, personal names, emails, or real user locations in source code, comments, config examples, or test fixtures. Use generic placeholders (`demo-app`, `Seattle`, `~/Work/demo-app`, `OWNER`).

---

## Pull Request Guidelines

- **Keep changes focused:** Prefer small, well-scoped PRs with clear motivation and regression tests.
- **Update configuration & docs together:** If you add a config key, CLI subcommand, or tool, update `config.example.toml`, `README.md`, and `ARCHITECTURE.md` / `SECURITY.md` as appropriate.
- **Formatting:** Run `cargo fmt --check` before submitting.
- **Testing:** Include targeted unit tests for every bug fix and new behavior. Verify `cargo clippy --all-targets -- -D warnings` passes with zero warnings.

---

## Licensing & Developer Certificate of Origin (DCO)

Orca is licensed under the **[Apache License, Version 2.0](LICENSE)**.

By submitting a contribution to this repository, you agree that your contribution is licensed under the Apache License, Version 2.0 (per Section 5 of the license) and that you have the right to submit it under those terms. We encourage signing off your commits using the Developer Certificate of Origin (`git commit -s`):

```text
Signed-off-by: Your Name <your.email@example.com>
```
