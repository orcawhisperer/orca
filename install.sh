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
  CARGO_TARGET_DIR      Cargo output root (default: target under the checkout)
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

UNIT_PARENT="$CONFIG_HOME/systemd/user"
CONFIG_FILE="$ORCA_CONFIG_DIR/config.toml"
TARGET_ROOT="${CARGO_TARGET_DIR:-$SCRIPT_DIR/target}"
BINS=(orcad orca-ctl orca-browser-host)

if [[ "$SKIP_BUILD" -eq 0 ]]; then
  if ! command -v cargo >/dev/null 2>&1; then
    printf 'Error: cargo not found in PATH. Install Rust or pass --skip-build.\n' >&2
    exit 1
  fi
  printf '==> Building release binaries in %s...\n' "$TARGET_ROOT"
  cargo build --locked --release --workspace --bins --manifest-path "$SCRIPT_DIR/Cargo.toml" \
    --target-dir "$TARGET_ROOT"
fi

# Check all sources and destinations before replacing anything. Never
# let mv interpret a directory at a binary path as a parent directory.
for bin in "${BINS[@]}"; do
  if [[ ! -s "$TARGET_ROOT/release/$bin" || ! -f "$TARGET_ROOT/release/$bin" ]]; then
    printf 'Error: missing binary %s/release/%s (run without --skip-build first).\n' "$TARGET_ROOT" "$bin" >&2
    exit 1
  fi
done
for src in "$PLUGIN_SRC/manifest.json" "$UNIT_SRC" "$SCRIPT_DIR/config.example.toml"; do
  [[ -s "$src" && -f "$src" ]] || { printf 'Error: missing file %s.\n' "$src" >&2; exit 1; }
done
for dir in "$PLUGIN_DST" "$ORCA_CONFIG_DIR" "$ORCA_STATE_DIR" "$ORCA_DATA_DIR" "$ORCA_MODELS_DIR"; do
  if [[ -L "$dir" || ( -e "$dir" && ! -d "$dir" ) ]]; then
    printf 'Error: refusing symlink or non-directory %s.\n' "$dir" >&2
    exit 1
  fi
done
for dst in "$CONFIG_FILE" "$UNIT_DST" "${BINS[@]/#/"$BIN_DIR"/}"; do
  if [[ -L "$dst" || ( -e "$dst" && ! -f "$dst" ) ]]; then
    printf 'Error: refusing symlink or non-file %s.\n' "$dst" >&2
    exit 1
  fi
done

install -dm700 "$ORCA_CONFIG_DIR" "$ORCA_STATE_DIR"
exec {lock_fd}<"$ORCA_CONFIG_DIR"
flock -n "$lock_fd" || { printf 'Error: another installation is in progress.\n' >&2; exit 1; }
mkdir -p -- "$ORCA_MODELS_DIR" "$UNIT_PARENT" "$PLUGIN_PARENT" "$BIN_DIR"

# Keep replacements and temporary backups beside the installed files.
# Restore in reverse order if a rename, copy, or signal interrupts the swap.
BIN_STAGE="" PLUGIN_STAGE="" UNIT_STAGE="" TMP_CONFIG=""
STAGED=() INSTALLED=()
COMMITTED=0
cleanup() {
  local i staged dst failed=0
  trap '' INT TERM
  if (( ! COMMITTED )); then
    for ((i=${#INSTALLED[@]} - 1; i >= 0; i--)); do
      staged=${STAGED[i]}
      dst=${INSTALLED[i]}
      if [[ ! -e "$staged" && -e "$dst" ]]; then
        mv -T -- "$dst" "$staged" || failed=1
      fi
      if [[ -e "$staged.previous" && ! "$staged.previous" -ef "$dst" ]]; then
        mv -T -- "$staged.previous" "$dst" || failed=1
      fi
    done
  fi
  if [[ -n "$TMP_CONFIG" ]]; then rm -f -- "$TMP_CONFIG"; fi
  for dir in "$BIN_STAGE" "$PLUGIN_STAGE" "$UNIT_STAGE"; do
    [[ -n "$dir" ]] || continue
    if (( failed )); then
      printf 'Error: rollback incomplete. Preserved staged files at %s.\n' "$dir" >&2
    else
      rm -rf -- "$dir"
    fi
  done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

BIN_STAGE="$(mktemp -d "$BIN_DIR/.orca-bin.XXXXXX")"
PLUGIN_STAGE="$(mktemp -d "$PLUGIN_PARENT/.orca.presence.XXXXXX")"
UNIT_STAGE="$(mktemp -d "$UNIT_PARENT/.orcad.XXXXXX")"
for bin in "${BINS[@]}"; do
  install -m755 "$TARGET_ROOT/release/$bin" "$BIN_STAGE/$bin"
done
bash "$SCRIPT_DIR/scripts/package-presence.sh" "$PLUGIN_STAGE/orca.presence"
if [[ "$BIN_DIR" == "$HOME_DIR/.local/bin" ]]; then
  install -m644 "$UNIT_SRC" "$UNIT_STAGE/orcad.service"
else
  while IFS= read -r line || [[ -n "$line" ]]; do
    if [[ "$line" == ExecStart=* ]]; then
      printf 'ExecStart=%s/orcad\n' "$BIN_DIR"
    else
      printf '%s\n' "$line"
    fi
  done < "$UNIT_SRC" > "$UNIT_STAGE/orcad.service"
fi

replace_install_path() {
  local staged=$1 dst=$2
  STAGED+=("$staged")
  INSTALLED+=("$dst")
  if [[ -d "$dst" ]]; then
    mv -T -- "$dst" "$staged.previous"
  elif [[ -e "$dst" ]]; then
    # Keep the old executable available to concurrent clients until rename.
    ln -- "$dst" "$staged.previous"
  fi
  mv -fT -- "$staged" "$dst"
}

# Legacy daemons only hold timers in memory. Query the running version
# immediately before swapping files. Do not restart through active work or
# publish a mixed install when the old service cannot report its state.
if [[ "$NO_ENABLE" -eq 0 && -x "$BIN_DIR/orca-ctl" ]] && command -v systemctl >/dev/null &&
   systemctl --user is-active --quiet orcad.service 2>/dev/null; then
  if ! timeout 6s "$BIN_DIR/orca-ctl" --json status 2>/dev/null |
     jq -e '.running == true and (.active_jobs // 0) == 0 and
       ([.ptt_active,.speaking,.awaiting_followup,.request_active] | any) == false' >/dev/null; then
    printf 'Upgrade deferred. Finish active voice requests and jobs, then retry. If idle, check orca-ctl status.\n' >&2
    exit 1
  fi
  if ! timeout 6s "$BIN_DIR/orca-ctl" --json timers list 2>/dev/null |
     jq -e '.timers == []' >/dev/null; then
    printf 'Upgrade deferred. Check orca-ctl timers list and retry when timers finish. Older versions lose countdowns on restart.\n' >&2
    exit 1
  fi
fi

printf '==> Installing binaries, desktop plugin and service...\n'
for bin in "${BINS[@]}"; do
  replace_install_path "$BIN_STAGE/$bin" "$BIN_DIR/$bin"
done
replace_install_path "$PLUGIN_STAGE/orca.presence" "$PLUGIN_DST"
replace_install_path "$UNIT_STAGE/orcad.service" "$UNIT_DST"

if [[ ! -e "$CONFIG_FILE" ]]; then
  TMP_CONFIG="$(mktemp "$ORCA_CONFIG_DIR/.config.toml.XXXXXX")"
  install -m600 "$SCRIPT_DIR/config.example.toml" "$TMP_CONFIG"
  ln -- "$TMP_CONFIG" "$CONFIG_FILE"
  printf 'Created default config: %s\n' "$CONFIG_FILE"
else
  printf 'Preserving existing config: %s\n' "$CONFIG_FILE"
fi
COMMITTED=1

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
