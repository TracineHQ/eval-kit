#!/usr/bin/env bash
# Same verdict from two eval-kit commands, or exit 1.
#   same-verdict.sh "<command a>" "<command b>"
#   same-verdict.sh "npx -y @tracinehq/eval-kit" "uvx tracine-eval-kit"
# readme-example: both exit 3 (can't tell) with identical stdout.
# pass-fail: 40 paired pass/fail items; both exit 2 with the pass/fail refusal line.
set -euo pipefail
read -r -a A <<< "$1"
read -r -a B <<< "$2"
W=$(mktemp -d)
cd "$W"
printf '[80.1, 82.4, 79.0, 83.5]\n' > base.json
printf '[83.9, 81.2, 86.0, 84.7]\n' > new.json
for n in 29 33; do
  awk -v n="$n" 'BEGIN { printf "{"; for (i = 1; i <= 40; i++) printf "%s\"t%02d\": %d", (i > 1 ? ", " : ""), i, (i <= n); print "}" }' > "pf$n.json"
done

check() {  # check <case> <expected exit> <required message> <eval-kit arguments...>
  local name=$1 want=$2 required=$3 ra=0 rb=0
  shift 3
  "${A[@]}" "$@" > a.out 2> a.err || ra=$?
  "${B[@]}" "$@" > b.out 2> b.err || rb=$?
  grep '^eval-kit:' a.err > a.msg || true
  grep '^eval-kit:' b.err > b.msg || true
  if [[ $ra == "$want" && $rb == "$want" ]] && cmp -s a.out b.out && cmp -s a.msg b.msg \
    && { [[ -z $required ]] || grep -Fq -- "$required" a.msg; }; then
    echo "ok   $name: exit $ra"
    return 0
  fi
  echo "FAIL $name: exit $ra and $rb, want $want${required:+ with \"$required\"}"
  diff a.out b.out || true
  diff a.msg b.msg || true
  return 1
}

echo "versions: $("${A[@]}" --version) and $("${B[@]}" --version)"
fail=0
check readme-example 3 '' compare --baseline base.json --variant new.json --target 3 --gate || fail=1
check pass-fail 2 '0 or 1 (pass/fail)' compare --baseline pf29.json --variant pf33.json --target 0.05 || fail=1
exit "$fail"
