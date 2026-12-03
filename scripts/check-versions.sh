#!/usr/bin/env bash
# Verify version parity across Cargo.toml, Cargo.lock, Arch packaging,
# omarchy-shell plugin, MV3 browser bridge, ARCHITECTURE.md, and SECURITY.md.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"

extract_cargo_version() {
  awk '
    /^\[package\][[:space:]]*$/ { in_pkg = 1; next }
    /^\[/ { in_pkg = 0 }
    in_pkg && /^version[[:space:]]*=[[:space:]]*"/ {
      val = $0
      sub(/^version[[:space:]]*=[[:space:]]*"/, "", val)
      sub(/".*$/, "", val)
      print val
      exit
    }
  ' "$REPO_ROOT/Cargo.toml"
}

extract_cargo_lock_version() {
  awk '
    /^\[\[package\]\][[:space:]]*$/ { in_orca = 0; next }
    /^name[[:space:]]*=[[:space:]]*"orca"[[:space:]]*$/ { in_orca = 1; next }
    in_orca && /^version[[:space:]]*=[[:space:]]*"/ {
      val = $0
      sub(/^version[[:space:]]*=[[:space:]]*"/, "", val)
      sub(/".*$/, "", val)
      print val
      exit
    }
  ' "$REPO_ROOT/Cargo.lock"
}

extract_pkgbuild_version() {
  awk '
    /^pkgver=/ {
      val = $0
      sub(/^pkgver=/, "", val)
      sub(/[[:space:]]*#.*$/, "", val)
      gsub(/^["'\'']|["'\'']$/, "", val)
      print val
      exit
    }
  ' "$REPO_ROOT/packaging/PKGBUILD"
}

extract_json_version() {
  local rel_path="$1"
  awk '
    /"version"[[:space:]]*:[[:space:]]*"/ {
      val = $0
      sub(/^.*"version"[[:space:]]*:[[:space:]]*"/, "", val)
      sub(/".*$/, "", val)
      print val
      exit
    }
  ' "$REPO_ROOT/$rel_path"
}

extract_background_js_version() {
  awk '
    /manifest\.version[[:space:]]*\|\|[[:space:]]*"/ {
      val = $0
      sub(/^.*manifest\.version[[:space:]]*\|\|[[:space:]]*"/, "", val)
      sub(/".*$/, "", val)
      print val
      exit
    }
  ' "$REPO_ROOT/extension/orca-browser-bridge/background.js"
}

extract_protocol_js_version() {
  awk '
    /extension_version:[[:space:]]*String\(extVersion[[:space:]]*\?\?[[:space:]]*"/ {
      val = $0
      sub(/^.*extension_version:[[:space:]]*String\(extVersion[[:space:]]*\?\?[[:space:]]*"/, "", val)
      sub(/".*$/, "", val)
      print val
      exit
    }
  ' "$REPO_ROOT/extension/orca-browser-bridge/protocol.js"
}

extract_protocol_test_version() {
  awk '
    /assert\.equal\(manifest\.version,[[:space:]]*"/ {
      val = $0
      sub(/^.*assert\.equal\(manifest\.version,[[:space:]]*"/, "", val)
      sub(/".*$/, "", val)
      print val
      exit
    }
  ' "$REPO_ROOT/extension/orca-browser-bridge/tests/protocol.test.mjs"
}

extract_architecture_version() {
  awk '
    /^Orca \(`v[0-9]+\.[0-9]+\.[0-9]+/ {
      val = $0
      sub(/^Orca \(`v/, "", val)
      sub(/`\).*$/, "", val)
      print val
      exit
    }
  ' "$REPO_ROOT/ARCHITECTURE.md"
}

extract_security_supported_series() {
  awk '
    /^\|[[:space:]]*`[0-9]+\.[0-9]+\.x`[[:space:]]*\|[[:space:]]*Yes[[:space:]]*\|/ {
      val = $0
      sub(/^\|[[:space:]]*`/, "", val)
      sub(/`[[:space:]]*\|.*$/, "", val)
      print val
      exit
    }
  ' "$REPO_ROOT/SECURITY.md"
}

CANONICAL_VERSION="$(extract_cargo_version)"
if [[ -z "$CANONICAL_VERSION" || ! "$CANONICAL_VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+([-.+][0-9A-Za-z.-]+)?$ ]]; then
  printf 'ERROR: could not parse canonical [package].version from Cargo.toml (got: "%s")\n' "$CANONICAL_VERSION" >&2
  exit 1
fi

MAJOR_MINOR="${CANONICAL_VERSION%%.*}"
REST="${CANONICAL_VERSION#*.}"
MINOR="${REST%%.*}"
EXPECTED_SERIES="${MAJOR_MINOR}.${MINOR}.x"

printf 'Canonical version (Cargo.toml): %s (supported series: %s)\n' "$CANONICAL_VERSION" "$EXPECTED_SERIES"

failures=0

check_exact() {
  local label="$1"
  local expected="$2"
  local actual="$3"
  if [[ -z "$actual" ]]; then
    printf '  [MISSING]  %-56s expected=%s\n' "$label" "$expected" >&2
    failures=$((failures + 1))
  elif [[ "$actual" != "$expected" ]]; then
    printf '  [MISMATCH] %-56s expected=%s actual=%s\n' "$label" "$expected" "$actual" >&2
    failures=$((failures + 1))
  else
    printf '  [OK]       %-56s %s\n' "$label" "$actual"
  fi
}

actual_lock="$(extract_cargo_lock_version)"
check_exact "Cargo.lock (orca package)" "$CANONICAL_VERSION" "$actual_lock"

actual_pkgbuild="$(extract_pkgbuild_version)"
check_exact "packaging/PKGBUILD (pkgver)" "$CANONICAL_VERSION" "$actual_pkgbuild"

actual_shell_manifest="$(extract_json_version "shell-plugin/orca.presence/manifest.json")"
check_exact "shell-plugin/orca.presence/manifest.json" "$CANONICAL_VERSION" "$actual_shell_manifest"

actual_ext_manifest="$(extract_json_version "extension/orca-browser-bridge/manifest.json")"
check_exact "extension/orca-browser-bridge/manifest.json" "$CANONICAL_VERSION" "$actual_ext_manifest"

actual_bg_js="$(extract_background_js_version)"
check_exact "extension/orca-browser-bridge/background.js (fallback)" "$CANONICAL_VERSION" "$actual_bg_js"

actual_proto_js="$(extract_protocol_js_version)"
check_exact "extension/orca-browser-bridge/protocol.js (fallback)" "$CANONICAL_VERSION" "$actual_proto_js"

actual_proto_test="$(extract_protocol_test_version)"
check_exact "extension/orca-browser-bridge/tests/protocol.test.mjs" "$CANONICAL_VERSION" "$actual_proto_test"

actual_arch="$(extract_architecture_version)"
check_exact "ARCHITECTURE.md (header vX.Y.Z)" "$CANONICAL_VERSION" "$actual_arch"

actual_sec_series="$(extract_security_supported_series)"
check_exact "SECURITY.md (supported version series)" "$EXPECTED_SERIES" "$actual_sec_series"

if [[ "$failures" -gt 0 ]]; then
  printf '\nVersion parity check FAILED (%d mismatch(es)).\n' "$failures" >&2
  exit 1
fi

printf '\nVersion parity check PASSED (all 9 targets match %s).\n' "$CANONICAL_VERSION"
