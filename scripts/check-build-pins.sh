#!/usr/bin/env bash
# Check that [tool.uv] build-constraint-dependencies in python/pyproject.toml lists the same
# versions as python/build-constraints.txt. Run from anywhere.
set -euo pipefail
cd "$(dirname "$0")/../python"
if ! diff <(grep -oE '^[A-Za-z0-9._-]+==[^ ]+' build-constraints.txt | sort) \
  <(sed -n '/^build-constraint-dependencies = \[/,/^\]/p' pyproject.toml | grep -oE '"[^"]+"' | tr -d '"' | sort); then
  echo "::error file=python/pyproject.toml::[tool.uv] build-constraint-dependencies must list the versions in build-constraints.txt. Update it, then run uv lock."
  exit 1
fi
