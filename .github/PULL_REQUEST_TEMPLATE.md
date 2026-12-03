## Summary

<!-- Briefly describe what this PR changes and why. Link related issues if applicable. -->

## Verification

- [ ] `cargo fmt --all -- --check`
- [ ] `cargo clippy --all-targets -- -D warnings`
- [ ] `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps`
- [ ] `ORCA_REQUIRE_BWRAP_TESTS=1 cargo test --all-targets` *(or note if verified inside a container lacking unprivileged user namespaces)*
- [ ] `python3 scripts/check-module-dag.py --max-scc-size 24` *(no module-coupling regression)*
- [ ] `node extension/orca-browser-bridge/scripts/derive-extension-id.mjs && node --test extension/orca-browser-bridge/tests/*.test.mjs` *(if MV3 browser bridge changed)*
- [ ] `node shell-plugin/orca.presence/tests/model_test.mjs` and `qmllint -I /usr/share/omarchy/shell shell-plugin/orca.presence/*.qml` *(if shell plugin changed)*
- [ ] `./scripts/check-versions.sh` *(required whenever bumping the release version)*

## Security & Operations Checklist

- [ ] **Zero `sh -c` / zero `sudo`:** External binaries use argv-only `Command` / `orca::proc`, D-Bus, or Unix sockets.
- [ ] **Tool & taint invariants:** `TOOL_REGISTRY` / `RiskClass` separation and `LlmTurnPolicy` taint propagation are preserved (with targeted regression tests for any new or modified tool).
- [ ] **Sandbox & filesystem hygiene:** `bwrap` / `pasta` masks, environment scrubbing, `0700`/`0600` permissions, and symlink (`O_NOFOLLOW`) defenses are intact.
- [ ] **Systemd & packaging parity:** If runtime dependencies, binaries, or service directives changed, `systemd/orcad.service`, `packaging/PKGBUILD`, `install.sh`, and `uninstall.sh` were updated and checked with `bash -n` and `systemd-analyze --user verify systemd/orcad.service`.
- [ ] **Public-repo hygiene:** Zero API keys, tokens, personal paths, emails, or PII in code, docs, or test fixtures.
