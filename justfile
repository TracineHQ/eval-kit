set positional-arguments := true

# Run all checks required before a pull request.
check:
    node --test js/test/*.test.mjs
    for f in js/cli.mjs $(find js/lib -name "*.mjs") js/examples/*.mjs js/test/*.mjs tests/cross-validation/bridge.mjs; do node --check "$f"; done
    for f in $(sed -n 's/^\([a-z_][a-z0-9_]*\)() .*/\1/p' scripts/release.sh); do if p=$(command -v "$f"); then echo "scripts/release.sh: function $f shadows $p" >&2; exit 1; fi; done
    cd python && uv run --locked --extra dev pytest
    cd python && uv run --locked --extra dev pytest ../tests/cross-validation/ ../tests/skill/
    cd python && uv run --locked --extra dev ruff check . ../tests
    cd python && uv run --locked --extra dev ruff format --check . ../tests
    cd python && uv run --locked --extra dev mypy

# Set every version string to VERSION and date the changelog.
bump version:
    bash scripts/bump.sh "$1"

# Do the next safe release step for VERSION; stop at the first maintainer step.
release version:
    bash scripts/release.sh "$1"

# Read the release state for VERSION and print what release would do; changes nothing.
release-dry-run version:
    bash scripts/release.sh --dry-run "$1"
