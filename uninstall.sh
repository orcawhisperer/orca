#!/usr/bin/env bash
set -euo pipefail
umask 022

usage() {
  cat <<'EOF'
Usage: ./uninstall.sh [OPTIONS]

Stop and remove Orca binaries, systemd user service, and omarchy-shell plugin.
User configuration (~/.config/orca), state/ledger (~/.local/state/orca), and
Native Messaging host manifests are preserved by default unless requested.

Options:
  --remove-browser-host  Remove Brave/Chromium com.orca.browser_bridge.json
                         Native Messaging host manifests
  --purge-data           Also delete ~/.config/orca, ~/.local/state/orca, and
                         Brave/Chromium Native Messaging host manifests
  -h, --help             Show this help message and exit

Environment overrides:
  XDG_BIN_HOME     Binary directory      (default: ~/.local/bin)
  XDG_CONFIG_HOME  Config root directory (default: ~/.config)
  XDG_STATE_HOME   State root directory  (default: ~/.local/state)
  XDG_DATA_HOME    Data root directory   (default: ~/.local/share)
EOF
}

PURGE_DATA=0
REMOVE_BROWSER_HOST=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --remove-browser-host)
      REMOVE_BROWSER_HOST=1
      shift
      ;;
    --purge-data)
      PURGE_DATA=1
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

ORCA_CONFIG_DIR="$CONFIG_HOME/orca"
ORCA_STATE_DIR="$STATE_HOME/orca"
ORCA_DATA_DIR="$DATA_HOME/orca"
PLUGIN_DST="$CONFIG_HOME/omarchy/plugins/orca.presence"
UNIT_DST="$CONFIG_HOME/systemd/user/orcad.service"

if command -v systemctl >/dev/null 2>&1; then
  printf '==> Stopping and disabling orcad.service (if active)...\n'
  systemctl --user stop orcad.service 2>/dev/null || true
  systemctl --user disable orcad.service 2>/dev/null || true
fi

printf '==> Removing binaries from %s...\n' "$BIN_DIR"
rm -f -- "$BIN_DIR/orcad" "$BIN_DIR/orca-ctl" "$BIN_DIR/orca-browser-host"

printf '==> Removing systemd unit %s...\n' "$UNIT_DST"
rm -f -- "$UNIT_DST"
if command -v systemctl >/dev/null 2>&1; then
  systemctl --user daemon-reload 2>/dev/null || true
fi

if [[ -L "$PLUGIN_DST" ]]; then
  printf '==> Unlinking symlinked omarchy-shell plugin %s...\n' "$PLUGIN_DST"
  rm -f -- "$PLUGIN_DST"
elif [[ -L "$CONFIG_HOME" || -L "$CONFIG_HOME/omarchy" || -L "$CONFIG_HOME/omarchy/plugins" ]]; then
  printf 'Refusing to recursively remove plugin under symlinked directory %s (remove manually if intended).\n' "$PLUGIN_DST" >&2
elif [[ -d "$PLUGIN_DST" && "$PLUGIN_DST" == /*/omarchy/plugins/orca.presence ]]; then
  printf '==> Removing omarchy-shell plugin %s...\n' "$PLUGIN_DST"
  rm -rf -- "$PLUGIN_DST"
fi

remove_browser_host_manifests() {
  local manifest_name="com.orca.browser_bridge.json"
  local removed=0
  local browser_rel=""
  local dir_part=""
  local cur=""
  local nmh_dir=""
  local manifest_path=""
  local skip=0
  local -a parts=()

  if [[ -L "$CONFIG_HOME" ]]; then
    printf 'Refusing to remove Native Messaging manifests under symlinked config root %s.\n' "$CONFIG_HOME" >&2
    return 0
  fi

  for browser_rel in "BraveSoftware/Brave-Origin" "BraveSoftware/Brave-Browser" "chromium"; do
    cur="$CONFIG_HOME"
    skip=0
    parts=()
    IFS='/' read -r -a parts <<< "$browser_rel"
    for dir_part in "${parts[@]}"; do
      cur="$cur/$dir_part"
      if [[ -L "$cur" ]]; then
        printf 'Refusing to traverse symlinked browser config directory %s.\n' "$cur" >&2
        skip=1
        break
      fi
    done
    if [[ "$skip" -eq 1 ]]; then
      continue
    fi

    nmh_dir="$cur/NativeMessagingHosts"
    if [[ -L "$nmh_dir" ]]; then
      printf 'Refusing to traverse symlinked NativeMessagingHosts directory %s.\n' "$nmh_dir" >&2
      continue
    fi

    manifest_path="$nmh_dir/$manifest_name"
    if [[ -L "$manifest_path" ]]; then
      printf 'Refusing to remove symlinked Native Messaging manifest %s (remove manually if intended).\n' "$manifest_path" >&2
      continue
    fi
    if [[ -f "$manifest_path" && "$manifest_path" == /*/NativeMessagingHosts/com.orca.browser_bridge.json ]]; then
      printf '==> Removing Native Messaging host manifest %s...\n' "$manifest_path"
      rm -f -- "$manifest_path"
      removed=$((removed + 1))
    fi
  done

  if [[ "$removed" -eq 0 && "$REMOVE_BROWSER_HOST" -eq 1 ]]; then
    printf 'No %s Native Messaging host manifests found under %s.\n' "$manifest_name" "$CONFIG_HOME"
  fi
}

if [[ "$REMOVE_BROWSER_HOST" -eq 1 || "$PURGE_DATA" -eq 1 ]]; then
  remove_browser_host_manifests
fi

if [[ "$PURGE_DATA" -eq 1 ]]; then
  if [[ -L "$CONFIG_HOME" || -L "$ORCA_CONFIG_DIR" ]]; then
    printf 'Refusing to recursively purge symlinked config path %s (remove manually if intended).\n' "$ORCA_CONFIG_DIR" >&2
  elif [[ -d "$ORCA_CONFIG_DIR" && "$ORCA_CONFIG_DIR" == /*/orca ]]; then
    printf '==> Purging config directory %s...\n' "$ORCA_CONFIG_DIR"
    rm -rf -- "$ORCA_CONFIG_DIR"
  fi
  if [[ -L "$STATE_HOME" || -L "$ORCA_STATE_DIR" ]]; then
    printf 'Refusing to recursively purge symlinked state path %s (remove manually if intended).\n' "$ORCA_STATE_DIR" >&2
  elif [[ -d "$ORCA_STATE_DIR" && "$ORCA_STATE_DIR" == /*/orca ]]; then
    printf '==> Purging state/ledger directory %s...\n' "$ORCA_STATE_DIR"
    rm -rf -- "$ORCA_STATE_DIR"
  fi
  printf '\nNote: Downloaded ONNX models in %s (if any) were left untouched.\n' "$ORCA_DATA_DIR"
else
  printf '\nPreserved user config (%s), ledger/state (%s), and models (%s).\n' \
    "$ORCA_CONFIG_DIR" "$ORCA_STATE_DIR" "$ORCA_DATA_DIR"
  printf 'Re-run with --purge-data if you want to remove config, state, and browser host manifests.\n'
fi

cat <<EOF

Manual cleanup reminders (never modified automatically):
  - Remove the Orca keybindings snippet from "$CONFIG_HOME/hypr/bindings.lua" if added.
EOF
if [[ "$REMOVE_BROWSER_HOST" -eq 0 && "$PURGE_DATA" -eq 0 ]]; then
  printf '  - Remove any com.orca.browser_bridge.json Native Messaging manifests (or re-run with --remove-browser-host).\n'
else
  printf '  - If you loaded the unpacked MV3 browser extension, remove it from chrome://extensions.\n'
fi
