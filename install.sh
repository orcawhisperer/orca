#!/usr/bin/env bash
set -euo pipefail
umask 022

usage() {
  cat <<'EOF'
Usage: ./install.sh [OPTIONS]

Build and install Orca (orcad, orca-ctl, orca-browser-host), the native
omarchy-shell presence plugin, and the systemd user service.

Options:
  --skip-build          Skip `cargo build --release` and install existing binaries
  --no-enable           Skip service activation and desktop refresh
  --with-browser-host   Register Brave/Chromium Native Messaging host manifests
  -h, --help            Show this help message and exit

Environment overrides:
  XDG_BIN_HOME          Binary install directory (default: ~/.local/bin)
  XDG_CONFIG_HOME       Config root directory    (default: ~/.config)
  XDG_STATE_HOME        State root directory     (default: ~/.local/state)
  XDG_DATA_HOME         Data root directory      (default: ~/.local/share)
EOF
}

SKIP_BUILD=0
NO_ENABLE=0
WITH_BROWSER_HOST=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-build)
      SKIP_BUILD=1
      shift
      ;;
    --no-enable)
      NO_ENABLE=1
      shift
      ;;
    --with-browser-host)
      WITH_BROWSER_HOST=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      printf 'Error: unknown option: %s\n\n' "$1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

validate_abs_dir_path() {
  local name="$1"
  local val="$2"
  if [[ -z "$val" ]]; then
    printf 'Error: %s must not be empty.\n' "$name" >&2
    exit 1
  fi
  if [[ "$val" == *$'\n'* || "$val" == *$'\r'* ]]; then
    printf 'Error: %s must not contain newline characters.\n' "$name" >&2
    exit 1
  fi
  if [[ "$val" != /* ]]; then
    printf 'Error: %s must be an absolute path (got: %s).\n' "$name" "$val" >&2
    exit 1
  fi
  local trimmed="$val"
  while [[ "$trimmed" == */ ]]; do
    trimmed="${trimmed%/}"
  done
  if [[ -z "$trimmed" ]]; then
    printf 'Error: %s must not be the root directory (/).\n' "$name" >&2
    exit 1
  fi
  case "/$val/" in
    */../*)
      printf 'Error: %s must not contain .. path segments (got: %s).\n' "$name" "$val" >&2
      exit 1
      ;;
  esac
}

strip_trailing_slashes() {
  local val="$1"
  while [[ "$val" == */ ]]; do
    val="${val%/}"
  done
  printf '%s' "$val"
}

validate_abs_dir_path "HOME" "${HOME:-}"
HOME_DIR="$(strip_trailing_slashes "$HOME")"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RAW_BIN_DIR="${XDG_BIN_HOME:-$HOME_DIR/.local/bin}"
RAW_CONFIG_HOME="${XDG_CONFIG_HOME:-$HOME_DIR/.config}"
RAW_STATE_HOME="${XDG_STATE_HOME:-$HOME_DIR/.local/state}"
RAW_DATA_HOME="${XDG_DATA_HOME:-$HOME_DIR/.local/share}"

validate_abs_dir_path "XDG_BIN_HOME" "$RAW_BIN_DIR"
validate_abs_dir_path "XDG_CONFIG_HOME" "$RAW_CONFIG_HOME"
validate_abs_dir_path "XDG_STATE_HOME" "$RAW_STATE_HOME"
validate_abs_dir_path "XDG_DATA_HOME" "$RAW_DATA_HOME"

BIN_DIR="$(strip_trailing_slashes "$RAW_BIN_DIR")"
CONFIG_HOME="$(strip_trailing_slashes "$RAW_CONFIG_HOME")"
STATE_HOME="$(strip_trailing_slashes "$RAW_STATE_HOME")"
DATA_HOME="$(strip_trailing_slashes "$RAW_DATA_HOME")"

if [[ "$BIN_DIR" != "$HOME_DIR/.local/bin" ]]; then
  if [[ "$BIN_DIR" =~ [[:space:]] || "$BIN_DIR" == *%* || "$BIN_DIR" == *\\* || "$BIN_DIR" == *\"* || "$BIN_DIR" == *\'* ]]; then
    printf 'Error: custom XDG_BIN_HOME (%s) must not contain whitespace, %%, \\, ", or '\'' characters (unsafe for systemd ExecStart=).\n' "$BIN_DIR" >&2
    exit 1
  fi
fi

ORCA_CONFIG_DIR="$CONFIG_HOME/orca"
ORCA_STATE_DIR="$STATE_HOME/orca"
ORCA_DATA_DIR="$DATA_HOME/orca"
ORCA_MODELS_DIR="$ORCA_DATA_DIR/models"
PLUGIN_SRC="$SCRIPT_DIR/shell-plugin/orca.presence"
PLUGIN_PARENT="$CONFIG_HOME/omarchy/plugins"
PLUGIN_DST="$PLUGIN_PARENT/orca.presence"
UNIT_SRC="$SCRIPT_DIR/systemd/orcad.service"
UNIT_DST="$CONFIG_HOME/systemd/user/orcad.service"

TMP_BIN=""
TMP_PLUGIN=""
OLD_PLUGIN_DIR=""
TMP_UNIT=""

cleanup() {
  if [[ -n "$TMP_BIN" && -e "$TMP_BIN" ]]; then
    rm -f -- "$TMP_BIN"
  fi
  if [[ -n "$TMP_PLUGIN" && -d "$TMP_PLUGIN" ]]; then
    rm -rf -- "$TMP_PLUGIN"
  fi
  if [[ -n "$OLD_PLUGIN_DIR" && -d "$OLD_PLUGIN_DIR" ]]; then
    if [[ ! -e "$PLUGIN_DST" && -e "$OLD_PLUGIN_DIR/orca.presence" ]]; then
      mv -- "$OLD_PLUGIN_DIR/orca.presence" "$PLUGIN_DST" 2>/dev/null || true
    fi
    rm -rf -- "$OLD_PLUGIN_DIR"
  fi
  if [[ -n "$TMP_UNIT" && -f "$TMP_UNIT" ]]; then
    rm -f -- "$TMP_UNIT"
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [[ "$SKIP_BUILD" -eq 0 ]]; then
  if ! command -v cargo >/dev/null 2>&1; then
    printf 'Error: cargo not found in PATH. Install Rust or pass --skip-build.\n' >&2
    exit 1
  fi
  printf '==> Building release binaries (cargo build --release)...\n'
  cargo build --release --manifest-path "$SCRIPT_DIR/Cargo.toml"
fi

for bin in orcad orca-ctl orca-browser-host; do
  src_bin="$SCRIPT_DIR/target/release/$bin"
  if [[ ! -f "$src_bin" ]]; then
    printf 'Error: missing binary %s (run without --skip-build first).\n' "$src_bin" >&2
    exit 1
  fi
done

if [[ ! -f "$PLUGIN_SRC/manifest.json" ]]; then
  printf 'Error: shell plugin source missing at %s.\n' "$PLUGIN_SRC" >&2
  exit 1
fi
if [[ -L "$PLUGIN_DST" ]]; then
  printf 'Error: refusing to overwrite symlinked plugin path %s.\n' "$PLUGIN_DST" >&2
  exit 1
fi

printf '==> Syncing omarchy-shell plugin to %s...\n' "$PLUGIN_DST"
install -dm755 "$PLUGIN_PARENT"
TMP_PLUGIN="$(mktemp -d "$PLUGIN_PARENT/.orca.presence.staging.XXXXXX")"
bash "$SCRIPT_DIR/scripts/package-presence.sh" "$TMP_PLUGIN"

printf '==> Installing binaries to %s...\n' "$BIN_DIR"
install -dm755 "$BIN_DIR"
for bin in orcad orca-ctl orca-browser-host; do
  src_bin="$SCRIPT_DIR/target/release/$bin"
  TMP_BIN="$(mktemp "$BIN_DIR/.${bin}.staging.XXXXXX")"
  install -m755 "$src_bin" "$TMP_BIN"
  mv -f -- "$TMP_BIN" "$BIN_DIR/$bin"
  TMP_BIN=""
done

if [[ -e "$PLUGIN_DST" ]]; then
  OLD_PLUGIN_DIR="$(mktemp -d "$PLUGIN_PARENT/.orca.presence.previous.XXXXXX")"
  mv -- "$PLUGIN_DST" "$OLD_PLUGIN_DIR/orca.presence"
  if mv -- "$TMP_PLUGIN" "$PLUGIN_DST"; then
    TMP_PLUGIN=""
    rm -rf -- "$OLD_PLUGIN_DIR"
    OLD_PLUGIN_DIR=""
  else
    mv -- "$OLD_PLUGIN_DIR/orca.presence" "$PLUGIN_DST" 2>/dev/null || true
    exit 1
  fi
else
  mv -- "$TMP_PLUGIN" "$PLUGIN_DST"
  TMP_PLUGIN=""
fi

if [[ ! -f "$UNIT_SRC" ]]; then
  printf 'Error: systemd unit template missing at %s.\n' "$UNIT_SRC" >&2
  exit 1
fi
if [[ -L "$UNIT_DST" ]]; then
  printf 'Error: refusing to overwrite symlinked systemd unit path %s.\n' "$UNIT_DST" >&2
  exit 1
fi

printf '==> Installing systemd user service to %s...\n' "$UNIT_DST"
if [[ "$BIN_DIR" == "$HOME_DIR/.local/bin" ]]; then
  install -Dm644 "$UNIT_SRC" "$UNIT_DST"
else
  TMP_UNIT="$(mktemp "${TMPDIR:-/tmp}/orcad.service.XXXXXX")"
  while IFS= read -r line || [[ -n "$line" ]]; do
    if [[ "$line" == ExecStart=* ]]; then
      printf 'ExecStart=%s/orcad\n' "$BIN_DIR"
    else
      printf '%s\n' "$line"
    fi
  done < "$UNIT_SRC" > "$TMP_UNIT"
  install -Dm644 "$TMP_UNIT" "$UNIT_DST"
  rm -f -- "$TMP_UNIT"
  TMP_UNIT=""
fi

printf '==> Preparing private config, state, and model directories...\n'
for dir in "$ORCA_CONFIG_DIR" "$ORCA_STATE_DIR" "$ORCA_DATA_DIR" "$ORCA_MODELS_DIR"; do
  if [[ -L "$dir" ]]; then
    printf 'Error: refusing to use symlinked directory %s.\n' "$dir" >&2
    exit 1
  fi
done
install -dm700 "$ORCA_CONFIG_DIR" "$ORCA_STATE_DIR"
install -dm755 "$ORCA_DATA_DIR" "$ORCA_MODELS_DIR"

CONFIG_FILE="$ORCA_CONFIG_DIR/config.toml"
if [[ ! -e "$CONFIG_FILE" && ! -L "$CONFIG_FILE" ]]; then
  if [[ ! -f "$SCRIPT_DIR/config.example.toml" ]]; then
    printf 'Error: default config template missing at %s/config.example.toml.\n' "$SCRIPT_DIR" >&2
    exit 1
  fi
  install -m600 "$SCRIPT_DIR/config.example.toml" "$CONFIG_FILE"
  printf 'Created default config: %s\n' "$CONFIG_FILE"
else
  printf 'Preserving existing config: %s\n' "$CONFIG_FILE"
fi

if [[ "$WITH_BROWSER_HOST" -eq 1 ]]; then
  printf '==> Installing Brave/Chromium Native Messaging host manifest...\n'
  "$BIN_DIR/orca-ctl" browser install-host --host-bin "$BIN_DIR/orca-browser-host"
fi

# Omarchy normally picks up the new files itself. A restart of orcad alone
# cannot refresh a cached QML service in the separate desktop process.
check_presence() {
  local attempt bundle
  if [[ -z "${HYPRLAND_INSTANCE_SIGNATURE:-}" ]] || ! command -v omarchy-shell >/dev/null; then
    return 0
  fi
  bundle="$(jq -er '.entryPoints.service | split("/")[0]' "$PLUGIN_DST/manifest.json")"
  for attempt in {1..8}; do
    if timeout 0.6s omarchy-shell orca.voice status 2>/dev/null |
      jq -e --arg bundle "$bundle" '.loaded == true and .bundle == $bundle' >/dev/null 2>&1; then
      printf '==> Desktop is running the installed Orca UI (%s).\n' "$bundle"
      return 0
    fi
    if [[ "$attempt" -eq 1 ]]; then
      timeout 3s omarchy-shell shell reloadPlugins >/dev/null 2>&1 || break
    fi
    sleep 0.25
  done
  printf 'Note: Could not verify the new UI. Enable Orca in the Omarchy bar and run orca-ctl doctor --live.\n' >&2
}

if [[ "$NO_ENABLE" -eq 0 ]]; then
  if command -v systemctl >/dev/null 2>&1; then
    if systemctl --user daemon-reload 2>/dev/null; then
      printf '==> Enabling and (re)starting orcad.service...\n'
      systemctl --user enable orcad.service
      systemctl --user restart orcad.service
      check_presence
    else
      printf 'Note: systemd --user bus unavailable in this session.\n'
      printf '      Run: systemctl --user daemon-reload && systemctl --user enable --now orcad.service\n'
    fi
  else
    printf 'Note: systemctl not found; skipping systemd service enable.\n'
  fi
fi

cat <<EOF

Orca files installed.

Once orcad is running, open Orca → System → Check setup or run orca-ctl doctor --live.
Use Hear the time to try speech without a microphone or cloud key.

For first use, enable Orca in the Omarchy bar. Add any missing shortcuts from
"$SCRIPT_DIR/hypr/bindings.snippet.lua" to "$CONFIG_HOME/hypr/bindings.lua".
Validate changes with hyprctl reload && hyprctl configerrors.

For cloud features, put one KEY=value per line in "$ORCA_CONFIG_DIR/env"
(e.g. GEMINI_API_KEY, no export prefix). Set permissions to 0600 and restart
orcad.service with systemctl --user restart orcad.service.
EOF

if [[ "$WITH_BROWSER_HOST" -eq 0 ]]; then
  printf '       orca-ctl browser install-host   # Optional: enable MV3 browser bridge\n'
fi

if [[ ":${PATH:-}:" != *":$BIN_DIR:"* ]]; then
  printf '\nNote: %s is not currently in your PATH. Add it to your shell profile.\n' "$BIN_DIR"
fi
