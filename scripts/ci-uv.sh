#!/usr/bin/env bash
# Run uv the way CI does: with the project's own [tool.uv] settings and no
# user-level (~/.config/uv/uv.toml) or system-level uv.toml. A maintainer's
# user config, such as exclude-newer, would otherwise be written into
# python/uv.lock, and CI's `uv run --locked` would then fail.
# Not --no-config: that also drops the project's [tool.uv] settings.
# Usage: ci-uv.sh <uv arguments>
set -euo pipefail
empty=$(mktemp -d)
trap 'rmdir "$empty"' EXIT
XDG_CONFIG_HOME=$empty UV_NO_SYSTEM_CONFIG=1 uv "$@"
