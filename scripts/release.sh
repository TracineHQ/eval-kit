#!/usr/bin/env bash
# Resume the release from live Git, GitHub, npm, and PyPI state.
# Usage: release.sh [--dry-run] X.Y.Z
# Print one tab-separated STEP line per step: done, next, wait, fail, or skip.
# Exit 0 when complete, 10 at a maintainer step, 1 on failure, 2 on usage.
# Dry run performs reads only and stops before its first action.
# npm: CI stages each version and the maintainer runs npm stage approve (2FA).
# The first version has no package to stage into, so it is published by hand
# from the release tarball.
set -euo pipefail

SLUG=TracineHQ/eval-kit
NPM_PKG=@tracinehq/eval-kit
PYPI_PKG=tracine-eval-kit
PLUGINS=TracineHQ/plugins

dry=0
if [[ ${1:-} == --dry-run ]]; then dry=1; shift; fi
if [[ $# -ne 1 || ! $1 =~ ^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$ ]]; then
  echo 'usage: release.sh [--dry-run] X.Y.Z' >&2
  exit 2
fi
version=$1
repo=$(git rev-parse --show-toplevel)
http_dir=$(mktemp -d)
wt=''
cur=''
branch_created=0
pushed=0
cleanup() {
  if [[ -n $wt ]]; then
    git -C "$repo" worktree remove --force "$wt" >&2 || true
    if (( branch_created && ! pushed )); then
      git -C "$repo" branch -d "release/$version" >&2 || true
    fi
  fi
  rm -rf "$http_dir"
}
trap cleanup EXIT

step() {
  local detail=${3//$'\n'/ }
  detail=${detail//$'\t'/ }
  printf 'STEP\t%s\t%s\t%s\n' "$1" "$2" "$detail"
}
wait_step() { step "$1" wait "$2"; exit 10; }
fail_step() { step "$1" fail "$2"; exit 1; }
dry_action() { step "$1" next "dry run: would $2"; exit 10; }
semver_gt() {
  local a1 a2 a3 b1 b2 b3
  IFS=. read -r a1 a2 a3 <<< "$1"
  IFS=. read -r b1 b2 b3 <<< "$2"
  (( 10#$a1 > 10#$b1 ||
     (10#$a1 == 10#$b1 && 10#$a2 > 10#$b2) ||
     (10#$a1 == 10#$b1 && 10#$a2 == 10#$b2 && 10#$a3 > 10#$b3) ))
}
http_get() {
  local name=$1 url=$2
  http_code=$(curl -sS -o "$http_dir/$name" -w '%{http_code}' "$url") || return 1
  http_body=$(cat "$http_dir/$name")
}
auth_error() { [[ $1 == *E401* || $1 == *ENEEDAUTH* || $1 == *'npm login'* ]]; }
# Captured npm has no TTY, so it cannot show the web 2FA link and fails with EOTP.
otp_error() { [[ $1 == *EOTP* ]]; }
otp_wait() { wait_step "$1" "npm needs 2FA: run this in your terminal, then re-run: $2"; }
# npm prints warn and notice lines on stderr even with --json, so keep them out of the JSON:
# run npm with its stdout in $out and its stderr in $npm_err, and return npm's status.
npm_json() {
  local status=0
  out=$(npm "$@" 2>"$http_dir/npm.err") || status=$?
  npm_err=$(cat "$http_dir/npm.err")
  return "$status"
}
tag_on_origin() { [[ -n $(git -C "$repo" ls-remote --tags origin "refs/tags/v$version") ]]; }
# npm trust list --json prints one object per config, not an array (an array is read too).
# Print how many configs it lists, then how many of them release.yml's npm-stage job can use:
# this repo's release.yml, environment npm, with stage publish (createStagedPackage).
trust_counts() {
  printf '%s' "$1" | jq -rs --arg repo "$SLUG" '[.[] | if type == "array" then .[] else . end]
    | [length, (map(select(.type == "github" and .repository == $repo and .file == "release.yml"
      and .environment == "npm" and ((.permissions // []) | index("createStagedPackage") != null))) | length)]
    | @tsv'
}

preflight() {
  local cmd dirty main ci ci_status ci_url latest latest_tag checks mac_ok mac
  for cmd in git gh jq curl npm npx uvx just; do
    command -v "$cmd" >/dev/null || fail_step preflight "missing $cmd on PATH"
  done
  dirty=$(git -C "$repo" status --porcelain)
  if [[ -n $dirty ]]; then
    fail_step preflight "working tree is not clean: $(printf '%s\n' "$dirty" | head -n 1 | command cut -c4-)"
  fi
  main=$(git -C "$repo" ls-remote origin refs/heads/main | awk '{print $1}')
  head=$(git -C "$repo" rev-parse HEAD)
  short=${head:0:7}
  if [[ -z $main || $head != "$main" ]]; then
    fail_step preflight "HEAD $short is not origin/main ${main:0:7}: git switch main && git pull --ff-only"
  fi
  ci=$(gh api "repos/$SLUG/actions/workflows/ci.yml/runs?head_sha=$head&per_page=1") || fail_step preflight 'cannot read CI runs'
  ci=$(printf '%s' "$ci" | jq -c '.workflow_runs[0] // empty')
  [[ -n $ci ]] || fail_step preflight "no CI run for $short (just merged? re-run in a minute)"
  ci_status=$(printf '%s' "$ci" | jq -r .status)
  ci_url=$(printf '%s' "$ci" | jq -r .html_url)
  [[ $ci_status == completed ]] || wait_step preflight "CI $ci_status on $short: $ci_url; re-run when it finishes"
  if [[ $(printf '%s' "$ci" | jq -r .conclusion) != success ]]; then
    fail_step preflight "CI completed/$(printf '%s' "$ci" | jq -r '.conclusion // "none"') on $short: $ci_url"
  fi
  cur=$(jq -r .version "$repo/js/package.json")
  if [[ $cur != "$version" ]]; then
    semver_gt "$version" "$cur" || fail_step preflight "$version must be above main version $cur"
    if ! awk '/^## \[Unreleased\]/{on=1;next} /^## \[/{if(on)exit} on && /[^[:space:]]/{found=1} END{exit !found}' "$repo/CHANGELOG.md"; then
      fail_step preflight 'CHANGELOG.md Unreleased has no entries'
    fi
  fi
  if ! latest=$(gh api "repos/$SLUG/releases/latest" --jq .tag_name 2>"$http_dir/latest.err"); then
    if grep -q '404' "$http_dir/latest.err"; then
      latest=''
    else
      fail_step preflight 'cannot read latest GitHub release'
    fi
  fi
  latest_tag=${latest#v}
  if [[ -n $latest && $latest_tag =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] && semver_gt "$latest_tag" "$version"; then
    fail_step preflight "$version is below latest release $latest"
  fi
  if [[ $latest_tag == "$version" && $cur != "$version" ]]; then
    fail_step preflight "release $latest exists but main carries $cur"
  fi
  checks='CI success'
  # The next step tags this commit, and release.yml tested-on-main also needs a
  # green macos.yml run on it.
  if [[ $cur == "$version" ]] && ! tag_on_origin; then
    mac_ok=$(gh api "repos/$SLUG/actions/workflows/macos.yml/runs?head_sha=$head&status=success&per_page=1" --jq .total_count) \
      || fail_step preflight 'cannot read macos.yml runs'
    if [[ $mac_ok == 0 ]]; then
      mac=$(gh api "repos/$SLUG/actions/workflows/macos.yml/runs?head_sha=$head&per_page=1" --jq '.workflow_runs[0] // empty | "\(.status) \(.html_url)"') \
        || fail_step preflight 'cannot read macos.yml runs'
      [[ -n $mac ]] || wait_step preflight "no macos.yml run for $short: gh workflow run macos.yml -R $SLUG --ref main; re-run when it passes"
      [[ ${mac%% *} == completed ]] || wait_step preflight "macos.yml ${mac%% *} on $short: ${mac#* }; re-run when it passes"
      fail_step preflight "macos.yml has no green run on $short: ${mac#* } (0 steps means no runner: gh run rerun it, then re-run)"
    fi
    checks='CI and macOS success'
  fi
  if [[ $cur == "$version" ]]; then
    step preflight 'done' "main $short clean, $checks, main carries $version"
  else
    step preflight 'done' "main $short clean, $checks, $cur -> $version"
  fi
}

setup() {
  local envs missing='' name
  http_get scope https://registry.npmjs.org/-/org/tracinehq/package || fail_step setup 'cannot read npm scope'
  [[ $http_code == 200 || $http_code == 404 ]] || fail_step setup "npm scope returned HTTP $http_code"
  if [[ $http_code == 404 || $http_body == *'Scope not found'* ]]; then
    missing='create the npm org tracinehq'
  fi
  envs=$(gh api "repos/$SLUG/environments" --jq '[.environments[].name | ascii_downcase]') || fail_step setup 'cannot read environments'
  # As release.yml's setup notes say: pypi has a required reviewer, npm has none (npm stage
  # approve is its human gate), and both are limited to v* tags. This checks the names only.
  local how
  for name in pypi npm; do
    if ! printf '%s' "$envs" | jq -e --arg name "$name" 'index($name) != null' >/dev/null; then
      if [[ $name == pypi ]]; then
        how="with a required reviewer, limited to v* tags (https://github.com/$SLUG/settings/environments); add the PyPI pending publisher: project $PYPI_PKG, owner TracineHQ, repo eval-kit, workflow release.yml, environment pypi"
      else
        how="with no required reviewer, limited to v* tags (https://github.com/$SLUG/settings/environments)"
      fi
      missing="${missing}${missing:+; }create environment $name $how"
    fi
  done
  [[ -z $missing ]] || wait_step setup "$missing"
  step setup 'done' 'npm scope tracinehq, environments pypi and npm'
}

cut_step() {
  local prs pr number url body_file output file closed
  if [[ $cur == "$version" ]]; then step cut 'done' "main carries $version"; return; fi
  prs=$(gh pr list -R "$SLUG" --state all --search "\"Cut $version release\" in:title" --json number,title,state,url) || fail_step cut 'cannot read release PRs'
  # A closed PR is history, not the cut: only an open or merged one counts.
  pr=$(printf '%s' "$prs" | jq -c --arg title "Cut $version release" '[.[] | select(.title == $title and .state != "CLOSED")][0] // empty')
  closed=$(printf '%s' "$prs" | jq -r --arg title "Cut $version release" '[.[] | select(.title == $title and .state == "CLOSED") | .number][0] // empty')
  if [[ -n $pr ]]; then
    number=$(printf '%s' "$pr" | jq -r .number)
    url=$(printf '%s' "$pr" | jq -r .url)
    pr_number=$number
    pr_url=$url
    step cut 'done' "PR #$number Cut $version release $url"
    return
  fi
  if [[ -n $(git -C "$repo" ls-remote origin "refs/heads/release/$version") ]]; then
    if [[ -n $closed ]]; then
      wait_step cut "PR #$closed for release/$version was closed: gh pr reopen $closed -R $SLUG, or delete the branch (git push origin --delete release/$version; git branch -D release/$version) and re-run to cut again"
    fi
    if (( dry )); then dry_action cut "open the PR for the pushed release/$version with its $version changelog section as the body"; fi
    body_file="$http_dir/notes.md"
    git -C "$repo" fetch -q origin "release/$version" >&2 || fail_step cut "cannot fetch release/$version"
    git -C "$repo" show "FETCH_HEAD:CHANGELOG.md" | awk -v h="## [$version]" 'index($0, h) == 1 {on=1;next} /^## \[/{on=0} on' > "$body_file"
    [[ -s $body_file ]] || fail_step cut "no $version changelog section on release/$version"
    output=$(gh pr create -R "$SLUG" --base main --head "release/$version" --title "Cut $version release" --body-file "$body_file") || fail_step cut 'PR creation failed: open it from release branch'
    pr_url=$output
    step cut next "PR $output"
    return
  fi
  if git -C "$repo" show-ref --verify --quiet "refs/heads/release/$version"; then
    fail_step cut "local branch release/$version is left from an earlier run: push it (git push -u origin release/$version) or delete it (git branch -D release/$version)"
  fi
  if (( dry )); then
    dry_action cut "branch release/$version from $short in a temporary worktree, just bump $version, just check, commit -S \"Cut $version release\", push -u origin release/$version, gh pr create --title \"Cut $version release\" with the $version changelog section as the body"
  fi
  wt=$(mktemp -d "$http_dir/worktree.XXXXXX")
  if ! git -C "$repo" worktree add -b "release/$version" "$wt" HEAD >&2; then
    fail_step cut 'worktree creation failed; inspect the local branch'
  fi
  branch_created=1
  if ! (cd "$wt" && just bump "$version" && just check) >&2; then
    fail_step cut "bump or check failed in release/$version; see the output above"
  fi
  while IFS= read -r file; do
    [[ -z $file ]] || git -C "$wt" add -- "$file" >&2
  done < <(git -C "$wt" diff --name-only)
  if ! git -C "$wt" commit -S -m "Cut $version release" >&2; then
    wait_step cut 'signing failed: unlock your signing key (ssh-add), then re-run; never commit unsigned'
  fi
  if ! git -C "$wt" push -u origin "release/$version" >&2; then
    fail_step cut 'push failed: inspect the local branch and push it before re-running'
  fi
  pushed=1
  body_file="$http_dir/notes.md"
  awk -v h="## [$version]" 'index($0, h) == 1 {on=1;next} /^## \[/{on=0} on' "$wt/CHANGELOG.md" > "$body_file"
  [[ -s $body_file ]] || fail_step cut "no $version changelog section in worktree"
  output=$(gh pr create -R "$SLUG" --base main --head "release/$version" --title "Cut $version release" --body-file "$body_file") || fail_step cut 'PR creation failed: open it from release branch'
  pr_url=$output
  step cut next "PR $output"
}

merge() {
  local pr state
  if [[ $cur == "$version" ]]; then step merge 'done' "main carries $version"; return; fi
  [[ -n ${pr_url:-} ]] || fail_step merge 'release PR is missing'
  if [[ -n ${pr_number:-} ]]; then
    pr=$(gh pr view "$pr_number" -R "$SLUG" --json state,mergedAt,url) || fail_step merge 'cannot read release PR'
    state=$(printf '%s' "$pr" | jq -r .state)
    [[ $state != CLOSED ]] || fail_step merge "PR $pr_url was closed: reopen it"
  fi
  wait_step merge "merge $pr_url after CI, then git pull --ff-only and re-run"
}

trust_step() {
  local out npm_err counts total count command=(npm trust github "$NPM_PKG" --repo "$SLUG" --file release.yml --env npm --allow-stage-publish)
  if tag_on_origin; then step trust skip "tag v$version is already on origin"; return; fi
  http_get npm_package 'https://registry.npmjs.org/@tracinehq%2feval-kit' || fail_step trust 'cannot read npm package'
  [[ $http_code == 200 || $http_code == 404 ]] || fail_step trust "npm package returned HTTP $http_code"
  if [[ $http_code == 404 ]]; then
    step trust skip 'no npm package yet: the first version is published by hand (npm step)'
    return
  fi
  npm_json trust list "$NPM_PKG" --json || {
    if otp_error "$out $npm_err"; then otp_wait trust "npm trust list $NPM_PKG --json"; fi
    if auth_error "$out $npm_err"; then wait_step trust 'npm login, then re-run'; fi
    fail_step trust "npm trust list failed: $npm_err${out:+ $out}"
  }
  counts=$(trust_counts "$out") || fail_step trust 'npm trust list returned invalid JSON'
  read -r total count <<< "$counts"
  if (( count > 0 )); then step trust 'done' 'npm trust: release.yml, environment npm, stage publish'; return; fi
  # The registry allows one trust config per package, so a different one has to go first.
  if (( total > 0 )); then
    wait_step trust "the npm trust config is not release.yml, environment npm, with stage publish: npm trust list $NPM_PKG for its id, npm trust revoke $NPM_PKG --id <id>, then ${command[*]}"
  fi
  if (( ! dry )) && [[ -t 0 ]]; then
    printf 'Run it now? [y/N] ' >&2
    read -r answer || answer=
    if [[ $answer == y || $answer == Y ]]; then
      if "${command[@]}" >&2; then
        npm_json trust list "$NPM_PKG" --json || {
          if otp_error "$out $npm_err"; then otp_wait trust "npm trust list $NPM_PKG --json"; fi
          if auth_error "$out $npm_err"; then wait_step trust 'npm login, then re-run'; fi
          fail_step trust "npm trust list failed: $npm_err${out:+ $out}"
        }
        counts=$(trust_counts "$out") || fail_step trust 'npm trust list returned invalid JSON'
        read -r total count <<< "$counts"
        if (( count > 0 )); then step trust 'done' 'npm trust: release.yml, environment npm, stage publish'; return; fi
      fi
    fi
  fi
  wait_step trust "npm trust github $NPM_PKG --repo $SLUG --file release.yml --env npm --allow-stage-publish"
}

tag() {
  if tag_on_origin; then step tag 'done' "tag v$version on origin"; return; fi
  local q local_tag=0 tag_command tagged
  q=$(printf '%q' "$repo")
  # A tag left by a failed push only needs the push, if it is signed and on the checked HEAD.
  if git -C "$repo" rev-parse -q --verify "refs/tags/v$version" >/dev/null; then
    tagged=$(git -C "$repo" rev-parse "v$version^{commit}")
    [[ $tagged == "$head" ]] || fail_step tag "local tag v$version is on ${tagged:0:7}, not HEAD $short: git -C $q tag -d v$version, then re-run"
    git -C "$repo" tag -v "v$version" >/dev/null 2>&1 || fail_step tag "local tag v$version does not verify as signed: git -C $q tag -d v$version, then re-run"
    local_tag=1
  fi
  if (( local_tag )); then
    tag_command="git -C $q push origin v$version"
  else
    tag_command="git -C $q tag -s v$version -m v$version $head && git -C $q push origin v$version"
  fi
  if (( ! dry )) && [[ -t 0 ]]; then
    printf '%s\nRun it now? [y/N] ' "$tag_command" >&2
    read -r answer || answer=
    if [[ $answer == y || $answer == Y ]]; then
      if (( ! local_tag )) && ! git -C "$repo" tag -s "v$version" -m "v$version" "$head" >&2; then
        wait_step tag 'signing failed: unlock your signing key (ssh-add) and re-run; never push an unsigned tag'
      fi
      git -C "$repo" push origin "v$version" >&2 || wait_step tag "push failed (see above); the signed tag v$version is on $short locally: fix the cause, then re-run"
      step tag 'done' "tag v$version on origin"
      return
    fi
  fi
  wait_step tag "$tag_command"
}

publish() {
  local runs run id url status conclusion pending names ids env_id
  runs=$(gh api "repos/$SLUG/actions/workflows/release.yml/runs?event=push&branch=v$version&per_page=1") || fail_step publish 'cannot read release runs'
  run=$(printf '%s' "$runs" | jq -c '.workflow_runs[0] // empty')
  [[ -n $run ]] || wait_step publish "release.yml has not started for v$version: https://github.com/$SLUG/actions/workflows/release.yml; re-run in a minute"
  id=$(printf '%s' "$run" | jq -r .id)
  url=$(printf '%s' "$run" | jq -r .html_url)
  status=$(printf '%s' "$run" | jq -r .status)
  conclusion=$(printf '%s' "$run" | jq -r .conclusion)
  pending=$(gh api "repos/$SLUG/actions/runs/$id/pending_deployments") || fail_step publish 'cannot read pending deployments'
  if [[ $(printf '%s' "$pending" | jq length) -gt 0 ]]; then
    names=$(printf '%s' "$pending" | jq -r '[.[].environment.name] | join(", ")')
    ids=''
    while IFS= read -r env_id; do ids="$ids -F 'environment_ids[]=$env_id'"; done < <(printf '%s' "$pending" | jq -r '.[].environment.id')
    wait_step publish "approve $names in $url, or: gh api repos/$SLUG/actions/runs/$id/pending_deployments -X POST$ids -f state=approved -f comment=release"
  fi
  if [[ $status == completed && $conclusion == success ]]; then step publish 'done' "release.yml run $id success"; return; fi
  if [[ $status == completed ]]; then fail_step publish "release.yml run $url $conclusion: fix it and re-run the failed jobs"; fi
  wait_step publish "release.yml run $url is $status; re-run when it finishes"
}

npm_step() {
  local found stage_id latest out npm_err
  http_get npm_latest 'https://registry.npmjs.org/@tracinehq%2feval-kit' || fail_step npm 'cannot read npm registry'
  [[ $http_code == 200 || $http_code == 404 ]] || fail_step npm "npm registry returned HTTP $http_code"
  if [[ $http_code == 404 ]]; then
    wait_step npm "first npm version, published by hand with 2FA (npm login first): D=\$(mktemp -d) && gh release download v$version -R $SLUG -p 'tracinehq-eval-kit-$version.tgz' -p SHA256SUMS -D \"\$D\" && (cd \"\$D\" && grep ' tracinehq-eval-kit-$version.tgz\$' SHA256SUMS | shasum -a 256 -c) && npm publish \"\$D/tracinehq-eval-kit-$version.tgz\" --access public"
  fi
  latest=$(printf '%s' "$http_body" | jq -r '."dist-tags".latest // empty') || fail_step npm 'invalid npm registry JSON'
  if [[ $latest == "$version" ]]; then step npm 'done' "npm latest $version"; return; fi
  npm_json stage list "$NPM_PKG" --json || {
    if otp_error "$out $npm_err"; then otp_wait npm "npm stage list $NPM_PKG --json"; fi
    if auth_error "$out $npm_err"; then wait_step npm 'npm login, then re-run'; fi
    fail_step npm "npm stage list failed: $npm_err${out:+ $out}"
  }
  found=$(printf '%s' "$out" | jq -c --arg version "$version" '[.. | objects | select(.version? == $version and (.id? // .stageId? // .stage_id? // .stage?))][0] // empty') || fail_step npm 'invalid npm stage JSON'
  if [[ -n $found ]]; then
    stage_id=$(printf '%s' "$found" | jq -r '.id // .stageId // .stage_id // .stage')
    if [[ $(printf '%s' "$found" | jq -r '(.status // .state // "") | ascii_downcase') == *validating* ]]; then
      wait_step npm "npm stage approve $stage_id (still validating: approve unlocks when the scan finishes)"
    fi
    wait_step npm "npm stage approve $stage_id"
  fi
  wait_step npm "no staged $version: check the npm-stage job in the release run, then npm stage list $NPM_PKG"
}

verify() {
  local assets missing='' name smoke line home_dir config_home uvx_cmd
  http_get pypi "https://pypi.org/pypi/$PYPI_PKG/$version/json" || fail_step verify 'cannot read PyPI'
  if [[ $http_code != 200 || $(printf '%s' "$http_body" | jq -r '.info.version // empty') != "$version" ]]; then
    wait_step verify "PyPI does not list $version yet; re-run in a minute"
  fi
  assets=$(gh release view "v$version" -R "$SLUG" --json assets --jq '[.assets[].name]') || fail_step verify 'cannot read GitHub release assets'
  for name in "tracinehq-eval-kit-$version.tgz" "tracine_eval_kit-$version-py3-none-any.whl" "tracine_eval_kit-$version.tar.gz" SHA256SUMS; do
    if ! printf '%s' "$assets" | jq -e --arg name "$name" 'index($name) != null' >/dev/null; then
      missing="${missing}${missing:+, }$name"
    fi
  done
  [[ -z $missing ]] || fail_step verify "missing release assets: $missing"
  # The empty HOME keeps npx off the maintainer's npm config and cache. It would hide
  # ~/.config/uv/uv.toml too, so point uv at the real config dir (set here, before HOME
  # changes), keeping any exclude-newer cooldown, and exempt only the package just released.
  config_home=${XDG_CONFIG_HOME:-$HOME/.config}
  uvx_cmd="uvx --exclude-newer-package $PYPI_PKG=false $PYPI_PKG@$version"
  if (( dry )); then
    dry_action verify "run the parity smoke: HOME=<empty temp dir> XDG_CONFIG_HOME=$config_home bash .github/scripts/same-verdict.sh \"npx -y $NPM_PKG@$version\" \"$uvx_cmd\""
  fi
  home_dir=$(mktemp -d "$http_dir/home.XXXXXX")
  smoke=$(HOME="$home_dir" XDG_CONFIG_HOME="$config_home" bash "$repo/.github/scripts/same-verdict.sh" "npx -y $NPM_PKG@$version" "$uvx_cmd" 2>&1) || {
    printf '%s\n' "$smoke" >&2
    line=$(printf '%s\n' "$smoke" | grep '^FAIL ' | head -n 1 || true)
    fail_step verify "${line:-parity smoke failed; see output above}"
  }
  printf '%s\n' "$smoke" >&2
  line=$(printf '%s\n' "$smoke" | grep '^versions:' | head -n 1 || true)
  [[ $line == "versions: $version and $version" ]] || fail_step verify "parity smoke version mismatch: $line"
  step verify 'done' "PyPI and npm $version, release assets, same verdict from npx and uvx"
}

marketplace() {
  local manifest listed prs url
  manifest=$(gh api "repos/$PLUGINS/contents/.claude-plugin/marketplace.json" -H 'Accept: application/vnd.github.raw') || fail_step marketplace 'cannot read plugins marketplace'
  listed=$(printf '%s' "$manifest" | jq -r '.plugins[] | select(.name == "eval-kit") | .version') || fail_step marketplace 'invalid plugins marketplace JSON'
  if [[ $listed == "$version" ]]; then step marketplace 'done' "$PLUGINS lists eval-kit $version"; return; fi
  prs=$(gh pr list -R "$PLUGINS" --state open --search 'in:title "sync marketplace.json versions"' --json number,url) || fail_step marketplace 'cannot read marketplace PRs'
  url=$(printf '%s' "$prs" | jq -r '.[0].url // empty')
  [[ -z $url ]] || wait_step marketplace "merge $url"
  if (( dry )); then dry_action marketplace "gh workflow run sync-marketplace-versions.yml -R $PLUGINS"; fi
  gh workflow run sync-marketplace-versions.yml -R "$PLUGINS" >&2 || fail_step marketplace 'workflow dispatch failed: re-run'
  wait_step marketplace "merge the sync PR it opens: https://github.com/$PLUGINS/pulls"
}

preflight
setup
cut_step
merge
trust_step
tag
publish
npm_step
verify
marketplace
