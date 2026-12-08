set positional-arguments := true

# Run all checks required before a pull request.
check:
    node --test js/test/*.test.mjs
    for f in js/cli.mjs $(find js/lib -name "*.mjs") js/examples/*.mjs js/test/*.mjs tests/cross-validation/bridge.mjs tests/skill/*.mjs; do node --check "$f"; done
    cd python && bash ../scripts/ci-uv.sh run --locked --extra dev pytest
    cd python && bash ../scripts/ci-uv.sh run --locked --extra dev pytest ../tests/cross-validation/ ../tests/skill/
    cd python && bash ../scripts/ci-uv.sh run --locked --extra dev ruff check . ../tests
    cd python && bash ../scripts/ci-uv.sh run --locked --extra dev ruff format --check . ../tests
    cd python && bash ../scripts/ci-uv.sh run --locked --extra dev mypy
    cd python && bash ../scripts/check-build-pins.sh

# Lint the JavaScript with CI's deno.json (CI pins Deno 2.9.7). Needs Deno, so check leaves it out.
lint-js:
    deno lint

# Set every version string to VERSION and date the changelog.
bump version:
    bash scripts/bump.sh "$1"

# Do the next safe release step for VERSION; stop at the first maintainer step.
release version:
    bash scripts/release.sh "$1"

# Read the release state for VERSION and print what release would do; changes nothing.
release-dry-run version:
    bash scripts/release.sh --dry-run "$1"
