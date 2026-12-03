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
  --no-enable           Install systemd unit without enabling or starting it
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

printf '==> Installing binaries to %s...\n' "$BIN_DIR"
install -dm755 "$BIN_DIR"
for bin in orcad orca-ctl orca-browser-host; do
  src_bin="$SCRIPT_DIR/target/release/$bin"
  TMP_BIN="$(mktemp "$BIN_DIR/.${bin}.staging.XXXXXX")"
  install -m755 "$src_bin" "$TMP_BIN"
  mv -f -- "$TMP_BIN" "$BIN_DIR/$bin"
  TMP_BIN=""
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
cp -a -- "$PLUGIN_SRC/." "$TMP_PLUGIN/"
rm -rf -- "$TMP_PLUGIN/tests"
chmod 755 "$TMP_PLUGIN"
chmod -R u=rwX,go=rX "$TMP_PLUGIN"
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

if [[ "$NO_ENABLE" -eq 0 ]]; then
  if command -v systemctl >/dev/null 2>&1; then
    if systemctl --user daemon-reload 2>/dev/null; then
      printf '==> Enabling and (re)starting orcad.service...\n'
      systemctl --user enable orcad.service
      systemctl --user restart orcad.service
    else
      printf 'Note: systemd --user bus unavailable in this session.\n'
      printf '      Run: systemctl --user daemon-reload && systemctl --user enable --now orcad.service\n'
    fi
  else
    printf 'Note: systemctl not found; skipping systemd service enable.\n'
  fi
fi

cat <<EOF

Orca installation complete!

Next steps:
  1. Configure your brain API key(s) in "$ORCA_CONFIG_DIR/env" (plain KEY=value lines,
     no 'export' prefix, owner-only 0600 permissions; use '>>' to preserve existing keys):
       printf 'GEMINI_API_KEY=your-key-here\n' >> "$ORCA_CONFIG_DIR/env"
       # Optional: append a workspace-scoped ANTHROPIC_API_KEY or OPENAI_API_KEY with '>>'
       chmod 600 "$ORCA_CONFIG_DIR/env"
       orca-ctl doctor
       systemctl --user restart orcad.service

  2. Add Hyprland voice keybindings manually (install.sh never edits bindings.lua):
       Append "$SCRIPT_DIR/hypr/bindings.snippet.lua" to "$CONFIG_HOME/hypr/bindings.lua"
       Then validate with:
         hyprctl reload && hyprctl configerrors

  3. Verify the daemon and explore optional add-ons:
       orca-ctl doctor
       orca-ctl status
       orca-ctl usage --card
       orca-ctl download-models --list
EOF

if [[ "$WITH_BROWSER_HOST" -eq 0 ]]; then
  printf '       orca-ctl browser install-host   # Optional: enable MV3 browser bridge\n'
fi

if [[ ":${PATH:-}:" != *":$BIN_DIR:"* ]]; then
  printf '\nNote: %s is not currently in your PATH. Add it to your shell profile.\n' "$BIN_DIR"
fi
