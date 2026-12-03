#!/usr/bin/env bash
# Verify version parity across Cargo.toml ([workspace.package] + member crates), Cargo.lock,
# Arch packaging, omarchy-shell plugin, MV3 browser bridge, ARCHITECTURE.md, and SECURITY.md.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"

extract_cargo_version() {
  awk '
    /^\[workspace\.package\][[:space:]]*$/ { in_ws_pkg = 1; in_pkg = 0; next }
    /^\[package\][[:space:]]*$/ { in_pkg = 1; in_ws_pkg = 0; next }
    /^\[/ { in_ws_pkg = 0; in_pkg = 0 }
    in_ws_pkg && /^version[[:space:]]*=[[:space:]]*"/ {
      val = $0
      sub(/^version[[:space:]]*=[[:space:]]*"/, "", val)
      sub(/".*$/, "", val)
      ws_ver = val
      next
    }
    in_pkg && /^version[[:space:]]*=[[:space:]]*"/ {
      val = $0
      sub(/^version[[:space:]]*=[[:space:]]*"/, "", val)
      sub(/".*$/, "", val)
      pkg_ver = val
      next
    }
    END {
      if (ws_ver != "") {
        print ws_ver
      } else if (pkg_ver != "") {
        print pkg_ver
      }
    }
  ' "$REPO_ROOT/Cargo.toml"
}

extract_crate_version_or_workspace() {
  local rel_path="$1"
  awk '
    /^\[package\][[:space:]]*$/ { in_pkg = 1; next }
    /^\[/ { in_pkg = 0 }
    in_pkg && /^version\.workspace[[:space:]]*=[[:space:]]*true([[:space:]]*(#.*)?)?$/ {
      print "workspace"
      exit
    }
    in_pkg && /^version[[:space:]]*=[[:space:]]*\{[^}]*workspace[[:space:]]*=[[:space:]]*true/ {
      print "workspace"
      exit
    }
    in_pkg && /^version[[:space:]]*=[[:space:]]*"/ {
      val = $0
      sub(/^version[[:space:]]*=[[:space:]]*"/, "", val)
      sub(/".*$/, "", val)
      print val
      exit
    }
  ' "$REPO_ROOT/$rel_path"
}

extract_cargo_lock_version() {
  local pkg_name="$1"
  awk -v target="$pkg_name" '
    /^\[\[package\]\][[:space:]]*$/ { in_target = 0; next }
    /^name[[:space:]]*=[[:space:]]*"/ {
      val = $0
      sub(/^name[[:space:]]*=[[:space:]]*"/, "", val)
      sub(/".*$/, "", val)
      in_target = (val == target)
      next
    }
    in_target && /^version[[:space:]]*=[[:space:]]*"/ {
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
  printf 'ERROR: could not parse canonical [workspace.package].version from Cargo.toml (got: "%s")\n' "$CANONICAL_VERSION" >&2
  exit 1
fi

MAJOR_MINOR="${CANONICAL_VERSION%%.*}"
REST="${CANONICAL_VERSION#*.}"
MINOR="${REST%%.*}"
EXPECTED_SERIES="${MAJOR_MINOR}.${MINOR}.x"

printf 'Canonical version (Cargo.toml [workspace.package]): %s (supported series: %s)\n' "$CANONICAL_VERSION" "$EXPECTED_SERIES"

failures=0
checked=0

check_exact() {
  local label="$1"
  local expected="$2"
  local actual="$3"
  checked=$((checked + 1))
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

check_workspace_member_manifest() {
  local rel_path="$1"
  local actual
  actual="$(extract_crate_version_or_workspace "$rel_path")"
  if [[ "$actual" == "workspace" ]]; then
    check_exact "$rel_path ([package].version)" "workspace ($CANONICAL_VERSION)" "workspace ($CANONICAL_VERSION)"
  else
    check_exact "$rel_path ([package].version)" "$CANONICAL_VERSION" "$actual"
  fi
}

check_workspace_member_manifest "Cargo.toml"
check_workspace_member_manifest "crates/orca-tcb/Cargo.toml"
check_workspace_member_manifest "crates/orca-browser-host/Cargo.toml"

for lock_pkg in orca orca-tcb orca-browser-host; do
  actual_lock="$(extract_cargo_lock_version "$lock_pkg")"
  check_exact "Cargo.lock ($lock_pkg package)" "$CANONICAL_VERSION" "$actual_lock"
done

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

printf '\nVersion parity check PASSED (all %d targets match %s).\n' "$checked" "$CANONICAL_VERSION"
