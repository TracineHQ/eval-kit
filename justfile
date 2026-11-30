set positional-arguments := true

# Run all checks required before a pull request.
check:
    node --test js/test/stats.test.mjs
    for f in js/cli.mjs js/lib/*.mjs js/examples/*.mjs js/test/*.mjs tests/cross-validation/bridge.mjs; do node --check "$f"; done
    cd python && uv run --locked --extra dev pytest
    cd python && uv run --locked --extra dev pytest ../tests/cross-validation/ ../tests/skill/
    cd python && uv run --locked --extra dev ruff check . ../tests
    cd python && uv run --locked --extra dev ruff format --check . ../tests
    cd python && uv run --locked --extra dev mypy

# Set every version string to VERSION and date the changelog.
bump version:
    bash scripts/bump.sh "$1"
