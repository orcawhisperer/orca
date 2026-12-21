#!/usr/bin/env bash
# Build into an empty staging directory. Quickshell caches QML by URL even
# across a reload, so change both entry point URLs when a component changes.
set -euo pipefail
export LC_ALL=C
dest="${1:?pass an absolute path to an empty staging directory}"
if [[ "$dest" != /* || -L "$dest" || "$dest" == / ]]; then
  printf 'Unsafe staging path\n' >&2
  exit 1
fi
for tool in jq sha256sum; do
  command -v "$tool" >/dev/null || { printf 'Missing build tool %s\n' "$tool" >&2; exit 1; }
done
mkdir -p -- "$dest"
if [[ -n "$(find "$dest" -mindepth 1 -print -quit)" ]]; then
  printf 'The staging directory must be empty\n' >&2
  exit 1
fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../shell-plugin/orca.presence"
build="ui-$(sha256sum -- *.qml *.js i18n/*.json | sha256sum | cut -c1-12)"
mkdir -- "$dest/$build"
cp -a -- *.qml *.js i18n "$dest/$build/"
jq -e --arg prefix "$build/" '.entryPoints |= with_entries(.value = $prefix + .value)' \
  manifest.json > "$dest/manifest.json"
chmod -R u=rwX,go=rX "$dest"
