#!/usr/bin/env bash
# Update release versions, date the changelog, and refresh the Python lock file.
# Usage: bump.sh X.Y.Z
set -euo pipefail

if [[ $# -ne 1 || ! $1 =~ ^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$ ]]; then
  echo 'usage: bump.sh X.Y.Z' >&2
  exit 2
fi
version=$1
repo=$(git rev-parse --show-toplevel)
cd "$repo"
old=$(sed -n 's/^## \[\([0-9][0-9]*\.[0-9][0-9]*\.[0-9][0-9]*\)\] - [0-9][0-9]*-[0-9][0-9]*-[0-9][0-9]*$/\1/p' CHANGELOG.md | head -n 1)
if [[ -z $old ]]; then
  echo 'CHANGELOG.md: no dated version heading' >&2
  exit 1
fi
IFS=. read -r new_major new_minor new_patch <<< "$version"
IFS=. read -r old_major old_minor old_patch <<< "$old"
if (( 10#$new_major < 10#$old_major ||
      (10#$new_major == 10#$old_major && 10#$new_minor < 10#$old_minor) ||
      (10#$new_major == 10#$old_major && 10#$new_minor == 10#$old_minor && 10#$new_patch <= 10#$old_patch) )); then
  echo "refusing $old -> $version: new version must be higher" >&2
  exit 1
fi
if ! awk '/^## \[Unreleased\]/{on=1;next} /^## \[/{if(on)exit} on && /[^[:space:]]/{found=1} END{exit !found}' CHANGELOG.md; then
  echo 'CHANGELOG.md: Unreleased has no entries' >&2
  exit 1
fi
# Check before rewriting anything: a missing pin would otherwise fail halfway through.
if ! git grep -qE 'tracine-eval-kit@[0-9]+\.[0-9]+\.[0-9]+' -- SKILL.md '*/SKILL.md'; then
  echo 'SKILL.md: no tracine-eval-kit@X.Y.Z pin' >&2
  exit 1
fi
today=$(date +%F)

replace_line() {
  local file=$1 from=$2 to=$3 want=$4 tmp
  tmp=$(mktemp "$file.XXXXXX")
  cp -p "$file" "$tmp"
  if ! awk -v from="$from" -v to="$to" -v want="$want" '
    $0 == from {print to; n++; next} {print} END {if (n != want) exit 1}
  ' "$file" > "$tmp"; then
    rm -f "$tmp"
    echo "$file: expected $want matches for $from" >&2
    exit 1
  fi
  mv "$tmp" "$file"
}

replace_line .claude-plugin/plugin.json "  \"version\": \"$old\"," "  \"version\": \"$version\"," 1
replace_line .claude-plugin/marketplace.json "    \"version\": \"$old\"" "    \"version\": \"$version\"" 1
replace_line .claude-plugin/marketplace.json "      \"version\": \"$old\"," "      \"version\": \"$version\"," 1
replace_line CITATION.cff "version: $old" "version: $version" 1
old_date=$(sed -n 's/^date-released: //p' CITATION.cff)
replace_line CITATION.cff "date-released: $old_date" "date-released: $today" 1
replace_line js/cli.mjs "const VERSION = '$old';" "const VERSION = '$version';" 1
replace_line js/package.json "  \"version\": \"$old\"," "  \"version\": \"$version\"," 1
replace_line python/pyproject.toml "version = \"$old\"" "version = \"$version\"" 1
replace_line python/src/eval_kit/__init__.py "__version__ = \"$old\"" "__version__ = \"$version\"" 1

tmp=$(mktemp CHANGELOG.md.XXXXXX)
cp -p CHANGELOG.md "$tmp"
if ! awk -v old="$old" -v version="$version" -v today="$today" '
  $0 == "## [Unreleased]" {print; print ""; print "## [" version "] - " today; heading++; next}
  $0 == "[Unreleased]: https://github.com/TracineHQ/eval-kit/compare/v" old "...HEAD" {
    print "[Unreleased]: https://github.com/TracineHQ/eval-kit/compare/v" version "...HEAD"
    print "[" version "]: https://github.com/TracineHQ/eval-kit/compare/v" old "...v" version
    link++; next
  }
  {print}
  END {if (heading != 1 || link != 1) exit 1}
' CHANGELOG.md > "$tmp"; then
  rm -f "$tmp"
  echo 'CHANGELOG.md: expected one Unreleased heading and compare link' >&2
  exit 1
fi
mv "$tmp" CHANGELOG.md

while IFS= read -r -d '' file; do
  tmp=$(mktemp "$file.XXXXXX")
  cp -p "$file" "$tmp"
  count_file=$(mktemp)
  if ! awk -v version="$version" -v count_file="$count_file" '
    {
      n += gsub(/@tracinehq\/eval-kit@[0-9]+\.[0-9]+\.[0-9]+/, "@tracinehq/eval-kit@" version)
      n += gsub(/tracine-eval-kit@[0-9]+\.[0-9]+\.[0-9]+/, "tracine-eval-kit@" version)
      n += gsub(/tracine-eval-kit==[0-9]+\.[0-9]+\.[0-9]+/, "tracine-eval-kit==" version)
      print
    }
    END {print n+0 > count_file}
  ' "$file" > "$tmp"; then
    rm -f "$tmp" "$count_file"
    echo "$file: package pin rewrite failed" >&2
    exit 1
  fi
  count=$(cat "$count_file")
  rm -f "$count_file"
  if (( count > 0 )); then
    mv "$tmp" "$file"
    echo "SKILL.md: $count pins in $file"
  else
    rm -f "$tmp"
  fi
done < <(git ls-files -z -- 'SKILL.md' '*/SKILL.md')

(cd python && bash ../scripts/ci-uv.sh lock)
(cd python && bash ../scripts/ci-uv.sh run --locked --extra dev pytest ../tests/skill/test_skill_contract.py -k test_every_version_string_agrees -q)
echo "bumped $old -> $version"
git diff --name-only
