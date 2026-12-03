#!/usr/bin/env bash
# Run uv the way CI does: with the project's own [tool.uv] settings and no
# user-level (~/.config/uv/uv.toml) or system-level uv.toml. A maintainer's
# user config, such as exclude-newer, would otherwise be written into
# python/uv.lock, and CI's `uv run --locked` would then fail.
# Not --no-config: that also drops the project's [tool.uv] settings.
# Usage: ci-uv.sh <uv arguments>
set -euo pipefail
empty=$(mktemp -d)
# rmdir removes it only while empty. If a tool writes into it, it stays behind in the temp
# directory rather than be deleted by path, and uv's exit code stands either way.
trap 'rmdir "$empty" 2>/dev/null || true' EXIT
XDG_CONFIG_HOME=$empty UV_NO_SYSTEM_CONFIG=1 uv "$@"
