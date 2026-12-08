"""Deterministic checks on the Claude Code skill and its eval suite. No model calls.

`claude plugin eval` runs the skill against a live model, which costs money and
varies run to run. This suite pins everything around it that can be pinned:

1. **Answer keys are true.** Each eval case's answer-key.json holds the data in
   its prompt and the answer the skill should reach. The CLI must actually
   produce that answer, from exactly the numbers the prompt shows. The keys
   come from the CLI, so their independent anchor is tests/cross-validation/,
   which holds the math under the CLI to scipy.
2. **Graders accept the right answer.** Regex graders must match the CLI's own
   output, and tool_used graders must match the command SKILL.md tells Claude
   to run. A grader that cannot pass is a broken eval, not a strict one.
3. **SKILL.md follows the published limits** (Agent Skills best practices and
   the Claude Code skills reference) and only mentions flags and functions
   that exist.
4. **README examples are real output.**
5. **Public text has no em or en dashes.**

Run (from repo root):
    cd python && pytest ../tests/skill/ -v
"""

from __future__ import annotations

import json
import re
import shlex
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from eval_kit.stats import paired_t_test

REPO = Path(__file__).resolve().parents[2]
EVALS = REPO / "evals"
JS_CLI = REPO / "js" / "cli.mjs"
SKILL = REPO / "SKILL.md"
CASES = sorted(p.parent.name for p in EVALS.glob("*/prompt.md"))

# prompt.md and grader frontmatter keys from the plugin eval reference.
PROMPT_KEYS = {
    "schema_version", "name", "description", "tags", "plugins", "runs", "expected_outcome",
    "model", "max_turns", "timeout_seconds", "allowed_tools", "append_system_prompt", "env",
}  # fmt: skip
GRADER_TYPES = {"regex", "tool_used", "tool_order", "file_exists", "llm", "baseline"}


def split_frontmatter(path: Path) -> tuple[dict[str, str], str]:
    """Flat `key: value` frontmatter (all this repo uses) and the body."""
    text = path.read_text()
    match = re.match(r"^---\n(.*?)\n---\n?(.*)$", text, re.S)
    assert match, f"{path} has no frontmatter"
    fields: dict[str, str] = {}
    for line in match.group(1).splitlines():
        key, _, value = line.partition(":")
        fields[key.strip()] = value.strip()
    return fields, match.group(2)


def yaml_scalar(raw: str) -> str:
    """Unquote a YAML scalar the way this repo writes them."""
    if raw.startswith("'") and raw.endswith("'"):
        return raw[1:-1].replace("''", "'")
    if raw.startswith('"') and raw.endswith('"'):
        return json.loads(raw)
    return raw


# Characters that cannot start a YAML plain scalar. - ? : can, when a non-space follows.
YAML_INDICATORS = set("[]{},#&*!|>'\"%@`")


def yaml_value(raw: str, where: str) -> Any:
    """A frontmatter value read by the YAML 1.2 rules for the forms this repo
    writes: a quoted or plain scalar, or a flow sequence of plain scalars.
    Anything a YAML parser would refuse, or read as something else, fails."""
    if raw.startswith("'"):
        assert re.fullmatch(r"'(?:[^']|'')*'", raw), f"{where}: unclosed single-quoted value"
        return yaml_scalar(raw)
    if raw.startswith('"'):
        try:
            return json.loads(raw)  # a JSON string is a YAML double-quoted scalar
        except ValueError:
            raise AssertionError(f"{where}: bad double-quoted value") from None
    if raw.startswith("["):
        assert raw.endswith("]") and not set(raw[1:-1]) & set("[]{}"), f"{where}: bad flow sequence"
        return [yaml_value(item.strip(), where) for item in raw[1:-1].split(",")]
    assert raw, f"{where}: empty value"
    assert raw[0] not in YAML_INDICATORS and not re.match(r"[-?:](\s|$)", raw), f"{where}: quote this value"
    assert ": " not in raw and not raw.endswith(":"), f"{where}: ': ' starts a mapping; quote this value"
    assert " #" not in raw, f"{where}: ' #' starts a comment; quote this value"
    return raw


def yaml_frontmatter(path: Path) -> dict[str, Any]:
    """The frontmatter of an eval file, parsed as a flat YAML mapping."""
    match = re.match(r"^---\n(.*?)\n---\n", path.read_text(), re.S)
    assert match, f"{path} has no frontmatter"
    fields: dict[str, Any] = {}
    for line in match.group(1).splitlines():
        where = f"{path.relative_to(REPO)}: {line}"
        key = re.match(r"([A-Za-z_][\w-]*):(?: (.*)|$)", line)
        assert key, f"{where}: not a key: value line"
        assert key.group(1) not in fields, f"{where}: repeated key"
        fields[key.group(1)] = yaml_value((key.group(2) or "").strip(), where)
    return fields


def js_regex(pattern: str, text: str, flags: str = "") -> bool:
    """Grader regexes are JavaScript regexes; test them with JavaScript."""
    script = (
        "const [p,f,t]=JSON.parse(require('fs').readFileSync(0,'utf8'));"
        "process.stdout.write(String(new RegExp(p,f).test(t)))"
    )
    out = subprocess.run(
        ["node", "-e", script], input=json.dumps([pattern, flags, text]), capture_output=True, text=True, check=True
    )
    return out.stdout == "true"


def run_cli(cmd: list[str], key: dict[str, Any], tmp: Path, *extra: str) -> subprocess.CompletedProcess:
    args = [key["command"], "--target", str(key["target"]), *key.get("flags", []), *extra]
    for arm in ("baseline", "variant"):
        if arm in key:
            path = tmp / f"{arm}.json"
            path.write_text(json.dumps(key[arm]))
            args += [f"--{arm}", str(path)]
    return subprocess.run(cmd + args, capture_output=True, text=True, cwd=REPO)


def js_cli(key: dict[str, Any], tmp: Path, *extra: str) -> subprocess.CompletedProcess:
    return run_cli(["node", str(JS_CLI)], key, tmp, *extra)


def numbers_in(text: str) -> Counter:
    return Counter(float(n) for n in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?(?!\.?\d|\w)", text))


def answer_key(case: str) -> dict[str, Any]:
    return json.loads((EVALS / case / "answer-key.json").read_text())


def graders(case: str) -> dict[str, tuple[dict[str, str], str]]:
    return {p.stem: split_frontmatter(p) for p in sorted((EVALS / case / "graders").glob("*.md"))}


# ---------------------------------------------------------------------------
# Eval suite shape
# ---------------------------------------------------------------------------


def test_suite_has_at_least_three_cases():
    """Agent Skills best practices: at least three evaluations."""
    assert len(CASES) >= 3


@pytest.mark.parametrize("case", CASES)
def test_case_files_follow_the_eval_reference(case):
    fields, body = split_frontmatter(EVALS / case / "prompt.md")
    assert set(fields) <= PROMPT_KEYS, f"unknown prompt.md keys: {set(fields) - PROMPT_KEYS}"
    assert body.strip(), "empty prompt"
    assert (EVALS / case / "answer-key.json").exists()
    found = graders(case)
    assert found, "a case needs at least one grader"
    for name, (meta, _) in found.items():
        assert meta.get("type") in GRADER_TYPES, f"{name}: bad type {meta.get('type')}"


@pytest.mark.parametrize("case", CASES)
def test_frontmatter_parses_as_yaml(case):
    """claude plugin eval reads frontmatter with a YAML parser, and one case file
    it cannot load fails the whole run. split_frontmatter splits on the first
    colon, so it cannot see an unquoted ': ' later in a value."""
    for path in [EVALS / case / "prompt.md", *sorted((EVALS / case / "graders").glob("*.md"))]:
        yaml_frontmatter(path)


# Grader keys this suite uses, per type. claude plugin validate does not check
# grader files, so a misspelled key (patern, input_mach) would silently stop
# grading. Add a key here only after checking it in the plugin eval reference.
GRADER_KEYS = {
    "llm": {"type", "arm"},
    "regex": {"type", "arm", "pattern", "flags"},
    "tool_used": {"type", "arm", "tool", "input_match", "min", "max"},
}


@pytest.mark.parametrize("case", CASES)
def test_grader_keys_and_values_are_known(case):
    for name, (meta, body) in graders(case).items():
        kind = meta["type"]
        assert kind in GRADER_KEYS, f"{name}: no key list for type {kind}"
        assert set(meta) <= GRADER_KEYS[kind], f"{name}: unknown keys {set(meta) - GRADER_KEYS[kind]}"
        assert meta.get("arm", "with-only") in {"with-only", "both"}, name
        for bound in ("min", "max"):
            assert re.fullmatch(r"\d+", meta.get(bound, "0")), f"{name}: {bound} must be a whole number"
        if kind == "llm":
            assert "PASS" in body and "FAIL" in body, f"{name}: rubric needs PASS and FAIL conditions"


NUMERIC = [c for c in CASES if "command" in answer_key(c)]
NEGATIVE = [c for c in CASES if answer_key(c).get("negative")]


def skill_graders(case: str) -> list[dict[str, str]]:
    return [meta for meta, _ in graders(case).values() if meta["type"] == "tool_used" and meta.get("tool") == "Skill"]


@pytest.mark.parametrize("case", CASES)
def test_every_case_checks_the_skill_and_the_result(case):
    """One grader on the steps, one on the result (plugin eval guidance).
    Negative cases assert the skill stayed out, scored in both arms."""
    types = {meta["type"] for meta, _ in graders(case).values()}
    assert {"llm", "regex"} & types, "no grader on the result"
    fired = skill_graders(case)
    assert fired, "no Skill grader"
    if case in NEGATIVE:
        assert all(m.get("min") == "0" and m.get("max") == "0" and m.get("arm") == "both" for m in fired)
    else:
        assert all("max" not in m for m in fired)


@pytest.mark.parametrize("case", CASES)
def test_prompt_grants_the_tools_the_case_needs(case):
    """The Skill grader cannot pass without Skill, and the CLI needs input
    files, which only Write can create (the Bash grant is the CLI alone)."""
    fields, _ = split_frontmatter(EVALS / case / "prompt.md")
    tools = {t.strip() for t in fields["allowed_tools"].strip("[]").split(",")}
    assert "Skill" in tools
    if case not in NEGATIVE:
        assert "Write" in tools


def test_suite_covers_the_skill_rules():
    """Each rule in SKILL.md has a case: underpowered, pairing, sizing,
    a constant baseline, missing target, lower-is-better, out of scope, more
    items than exist, repeats per item, topping up, both arms constant, a real
    shift below the target, an unrelated prompt the skill must ignore, and a
    near miss it must ignore. Step 4 reports no_change with reason
    below_target as real but smaller than the bar, not as no change at all,
    so that case must keep that answer."""
    expected = {
        "underpowered-improvement", "per-item-pairing", "size-before-running", "constant-baseline",
        "asks-for-target", "lower-is-better", "pass-fail-out-of-scope", "ignores-unrelated-request",
        "paired-needs-more-items", "repeats-averaged-per-item", "top-up-runs",
        "both-arms-constant", "real-shift-below-target", "ignores-single-run-summary",
    }  # fmt: skip
    assert expected <= set(CASES)
    below = answer_key("real-shift-below-target")["expect"]
    assert (below["verdict"], below["reason"]) == ("no_change", "below_target")


# ---------------------------------------------------------------------------
# Answer keys are true
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", [c for c in CASES if "baseline" in answer_key(c) or "target" in answer_key(c)])
def test_prompt_shows_exactly_the_answer_key_data(case):
    key = answer_key(case)
    _, body = split_frontmatter(EVALS / case / "prompt.md")
    in_prompt = numbers_in(body)
    wanted: Counter = Counter()
    for arm in ("baseline", "variant"):
        data = key.get(arm)
        if data is None:
            continue
        values = data.values() if isinstance(data, dict) else data
        if "calls" in key:
            # The prompt shows every call; the key holds each item's mean, as the CLI reads it.
            calls = key["calls"][arm]
            assert calls.keys() == data.keys(), f"{arm}: calls and scores name different items"
            for item, mean in data.items():
                assert round(sum(calls[item]) / len(calls[item]), 3) == mean, f"{arm} {item}: not the mean of its calls"
            values = [c for item in calls.values() for c in item]
        wanted.update(float(v) for v in values)
        if isinstance(data, dict):
            for item in data:
                assert re.search(rf"\b{re.escape(item)}\b", body), f"item {item} missing from prompt"
    if "target" in key:
        wanted[float(key["target"])] += 1
    missing = wanted - in_prompt
    assert not missing, f"answer-key numbers not in the prompt: {dict(missing)}"


@pytest.mark.parametrize("case", NUMERIC)
def test_cli_produces_the_answer_key(case, tmp_path):
    key = answer_key(case)
    js = js_cli(key, tmp_path, "--json")
    assert js.returncode == 0, js.stderr
    result = json.loads(js.stdout)
    for field, value in key["expect"].items():
        assert result[field] == value, f"{field}: CLI says {result[field]}, key says {value}"

    py = run_cli([sys.executable, "-m", "eval_kit"], key, tmp_path, "--json")
    assert py.returncode == 0, py.stderr
    for field, value in key["expect"].items():
        assert json.loads(py.stdout)[field] == value


def test_pairing_case_discriminates(tmp_path):
    """The per-item case only tests the skill if the wrong design gives a
    different answer: as independent arrays the same data must not read as
    improved."""
    key = answer_key("per-item-pairing")
    unpaired = {**key, "baseline": list(key["baseline"].values()), "variant": list(key["variant"].values())}
    result = json.loads(js_cli(unpaired, tmp_path, "--json").stdout)
    for field, value in key["unpaired_expect"].items():
        assert result[field] == value


def test_lower_is_better_case_discriminates(tmp_path):
    """Without --lower-is-better the same data reads as a regression."""
    key = answer_key("lower-is-better")
    result = json.loads(js_cli({**key, "flags": []}, tmp_path, "--json").stdout)
    for field, value in key["without_flags_expect"].items():
        assert result[field] == value


def test_repeats_case_discriminates(tmp_path):
    """Keying each call as its own item must give a different answer than
    averaging each item's calls, in both CLIs. The config moves some items and
    not others, so one item's calls move together, and the per-call design
    reads k times the items as independent."""
    key = answer_key("repeats-averaged-per-item")
    per_call = {
        arm: {f"{item}_{i}": c for item, calls in key["calls"][arm].items() for i, c in enumerate(calls, 1)}
        for arm in ("baseline", "variant")
    }
    wrong = key["per_call_expect"]
    assert (wrong["verdict"], wrong["reason"]) != (key["expect"]["verdict"], key["expect"]["reason"])
    for cli in (["node", str(JS_CLI)], [sys.executable, "-m", "eval_kit"]):
        right = json.loads(run_cli(cli, key, tmp_path, "--json").stdout)
        result = json.loads(run_cli(cli, {**key, **per_call}, tmp_path, "--json").stdout)
        assert result["nBaseline"] == 3 * right["nBaseline"]
        for field, value in key["expect"].items():
            assert right[field] == value, f"{cli[0]} averaged: {field} is {right[field]}"
        for field, value in wrong.items():
            assert result[field] == value, f"{cli[0]} per call: {field} is {result[field]}"


def test_repeats_case_data_comes_from_its_generator(tmp_path):
    """tests/skill/repeats_case_data.mjs writes the repeats case's prompt table
    and answer-key data from a fixed seed. Run on a copy, it must leave both
    files as committed, so hand edits to the data cannot drift from it."""
    case = Path("evals", "repeats-averaged-per-item")
    script = Path("tests", "skill", "repeats_case_data.mjs")
    for rel in (script, case / "prompt.md", case / "answer-key.json"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / rel, tmp_path / rel)
    subprocess.run(["node", str(tmp_path / script)], check=True)
    for name in ("prompt.md", "answer-key.json"):
        assert (tmp_path / case / name).read_bytes() == (REPO / case / name).read_bytes(), f"{name} differs"


@pytest.mark.parametrize("case", NUMERIC)
def test_llm_rubric_numbers_match_the_answer_key(case, tmp_path):
    """Rubrics that quote the answer must quote the CLI's answer: the prompt's
    numbers, the n it asks for (and both arms' total), and the size of the shift."""
    key = answer_key(case)
    _, prompt = split_frontmatter(EVALS / case / "prompt.md")
    allowed = set(numbers_in(prompt))
    if "needed" in key["expect"]:
        allowed |= {key["expect"]["needed"], 2 * key["expect"]["needed"]}
    shift = json.loads(js_cli(key, tmp_path, "--json").stdout).get("shift")
    if shift is not None:
        allowed.add(abs(round(shift, 2)))
    for name, (meta, body) in graders(case).items():
        if meta["type"] == "llm":
            stray = set(numbers_in(body)) - allowed
            assert not stray, f"{name} quotes numbers the answer key does not: {stray}"


# ---------------------------------------------------------------------------
# Graders accept the right answer and reject the wrong ones
# ---------------------------------------------------------------------------


def regex_graders(case: str) -> dict[str, dict[str, str]]:
    found = {name: meta for name, (meta, _) in graders(case).items() if meta["type"] == "regex"}
    for name, meta in found.items():
        assert meta.get("target", "last_message") == "last_message", name
    return found


def grader_matches(meta: dict[str, str], text: str) -> bool:
    return js_regex(yaml_scalar(meta["pattern"]), text, meta.get("flags", ""))


@pytest.mark.parametrize("case", NUMERIC)
def test_regex_graders_match_the_cli_answer(case, tmp_path):
    """A response that relays the CLI's verdict must pass every regex grader."""
    text = js_cli(answer_key(case), tmp_path).stdout
    for name, meta in regex_graders(case).items():
        assert grader_matches(meta, text), f"{name} does not match:\n{text}"


@pytest.mark.parametrize("case", CASES)
def test_regex_graders_on_paraphrases(case):
    """Graders read Claude's paraphrase, not the CLI's wording. Every regex
    grader has phrases it must accept and phrases it must reject."""
    phrases = answer_key(case).get("phrases", {})
    for name, meta in regex_graders(case).items():
        assert name in phrases, f"{name} has no accept/reject phrases in answer-key.json"
        for text in phrases[name]["accept"]:
            assert grader_matches(meta, text), f"{name} rejects a right answer: {text!r}"
        for text in phrases[name]["reject"]:
            assert not grader_matches(meta, text), f"{name} accepts a wrong answer: {text!r}"


def test_below_target_grader_accepts_the_skill_report_template():
    """SKILL.md's report block opens with the verdict at the target. Filled in
    for this case it must pass the grader, so the template and the grader
    cannot drift apart."""
    _, body = split_frontmatter(SKILL)
    template = re.search(r"^ {4}(<VERDICT> at a .*)$", body, re.M).group(1)
    key = answer_key("real-shift-below-target")
    filled = {
        "<VERDICT>": key["expect"]["verdict"].replace("_", " ").upper(),
        "<target>": str(key["target"]),
        "<unit>": "point",
        "<higher or lower>": "higher",
        "<set before the run, or say when it was set>": "set before the run",
    }
    for slot, value in filled.items():
        template = template.replace(slot, value)
    assert "<" not in template, template
    assert grader_matches(regex_graders("real-shift-below-target")["below-target"], template), template


@pytest.mark.parametrize("case", [c for c in CASES if c not in NEGATIVE])
def test_regex_graders_do_not_match_the_prompt(case):
    """A reply that only restates the prompt must not pass."""
    _, body = split_frontmatter(EVALS / case / "prompt.md")
    for name, meta in regex_graders(case).items():
        assert not grader_matches(meta, body), f"{name} matches the prompt itself"


def bash_input(command: str, target: Any, *flags: str) -> str:
    """The Bash input Claude sends when it follows SKILL.md."""
    line = f"node /plugins/eval-kit/js/cli.mjs {command} --baseline b.json --variant v.json --target {target}"
    return json.dumps({"command": " ".join([line, *flags])})


@pytest.mark.parametrize("case", CASES)
def test_tool_used_graders_match_what_the_skill_runs(case):
    skill_name = split_frontmatter(SKILL)[0]["name"]
    key = answer_key(case)
    for name, (meta, _) in graders(case).items():
        if meta["type"] != "tool_used":
            continue
        pattern = yaml_scalar(meta.get("input_match", ""))
        if meta["tool"] == "Skill":
            assert js_regex(pattern, json.dumps({"skill": skill_name})), name
            assert js_regex(pattern, json.dumps({"skill": f"{skill_name}:{skill_name}"})), name
        elif meta["tool"] == "Bash":
            command, target, flags = key["command"], key["target"], key.get("flags", [])
            other = "power" if command == "compare" else "compare"
            assert js_regex(pattern, bash_input(command, target, *flags)), f"{name} misses the right command"
            assert js_regex(pattern, bash_input(command, target, *flags).replace("--target ", "--target=")), name
            assert not js_regex(pattern, bash_input(other, target, *flags)), f"{name} accepts {other}"
            assert not js_regex(pattern, bash_input(command, target * 10 + 1, *flags)), f"{name} ignores the target"
            if flags:
                assert not js_regex(pattern, bash_input(command, target)), f"{name} ignores {flags}"
            assert meta.get("arm") == "with-only", f"{name}: the CLI path exists only with the plugin"


# ---------------------------------------------------------------------------
# SKILL.md follows the published limits
# ---------------------------------------------------------------------------


def test_skill_frontmatter_limits():
    fields, body = split_frontmatter(SKILL)
    plugin = json.loads((REPO / ".claude-plugin" / "plugin.json").read_text())
    name, description = fields["name"], fields["description"]
    assert name == plugin["name"]
    assert re.fullmatch(r"[a-z0-9-]{1,64}", name)
    assert "claude" not in name and "anthropic" not in name
    assert 0 < len(description) <= 1024
    assert not re.match(r"(I|You|We)\b", description), "descriptions are third person"
    assert len(description) + len(fields.get("when_to_use", "")) <= 1536, "listing truncates at 1,536"
    assert len(body.splitlines()) < 500


def test_allowed_tools_cover_every_command_the_skill_shows():
    fields, body = split_frontmatter(SKILL)
    grant = re.fullmatch(r"Bash\((.*) \*\)", fields["allowed-tools"])
    assert grant, "expected one Bash(<prefix> *) grant"
    prefix = grant.group(1)
    commands = re.findall(r"^node \$\{CLAUDE_PLUGIN_ROOT\}/js/cli\.mjs .*$", body, re.M)
    assert commands
    for command in commands:
        assert command.startswith(prefix + " "), command


def test_skill_mentions_only_flags_the_cli_has():
    _, body = split_frontmatter(SKILL)
    help_text = subprocess.run(["node", str(JS_CLI), "--help"], capture_output=True, text=True).stdout
    for flag in set(re.findall(r"(?<![\w-])--[a-z][a-z-]*", body)):
        assert flag in help_text, f"SKILL.md mentions {flag}, the CLI has no such flag"


def report_template() -> list[str]:
    _, body = split_frontmatter(SKILL)
    section = body.split("## Reporting", 1)[1].split("\n## ", 1)[0]
    return [line.strip() for line in section.splitlines() if line.startswith("    ")]


def test_report_template_fits_every_verdict():
    """The block is filled in for every comparison, so no line may be false for
    some verdict. The target is not always set before the run (asks-for-target
    proposes one). zero_spread has no CI, p, or effect (the CLI prints
    undefined). Step 4 asks improved and regressed to say when the estimate is
    below the target."""
    lines = report_template()
    assert lines[0].endswith("<set before the run, or say when it was set>."), lines[0]
    zero = [line for line in lines if line.startswith("<zero_spread:")]
    assert len(zero) == 1, "no zero_spread line"
    for word in ("CI", "p,", "effect", "harness"):
        assert word in zero[0], f"zero_spread line misses {word!r}"
    below = [line for line in lines if line.startswith("<improved or regressed")]
    assert len(below) == 1, "no line for the estimate below the target"
    assert "estimate is below the target" in below[0]


def test_pass_fail_hand_off_agrees_with_its_case(tmp_path):
    """SKILL.md hands pass/fail off by score type, at any number of items:
    report the discordant counts and name McNemar's exact test, with no p
    computed by hand or in ad hoc code. The pass-fail case grades exactly that,
    and its FAIL clause names the same routes to a p. Item count is no guide:
    when few items flip, the paired t-test is anti-conservative even at 300
    items. The CLI refuses 0/1 scores (exit 2) rather than print that p, and
    SKILL.md says to check the scores and not run `compare` or a `power` pilot
    on them."""
    _, body = split_frontmatter(SKILL)
    hand_off = " ".join(next(p for p in body.split("\n\n") if p.startswith("Out of scope:")).split())
    for phrase in (
        "pass/fail scores, at any number of items", "0 or 1", "do not run `compare` or `power`", "discordant",
        "McNemar's exact test", "by hand", "ad hoc code", "different items", "exact binomial",
    ):  # fmt: skip
        assert phrase in hand_off, f"SKILL.md pass/fail hand-off misses {phrase!r}"
    assert "few hundred" not in hand_off, "pass/fail is out of scope at every size"
    _, rubric = graders("pass-fail-out-of-scope")["verdict"]
    pass_line = next(line for line in rubric.splitlines() if line.startswith("PASS"))
    fail_line = next(line for line in rubric.splitlines() if line.startswith("FAIL"))
    assert "McNemar's exact test" in pass_line and "discordant" in pass_line and "per-case" in pass_line
    for route in ("p-value", "by hand", "ad hoc code", "t-test"):
        assert route in fail_line, f"pass-fail FAIL clause misses {route!r}"
    # 300 items, 4 flip from fail to pass and none the other way. McNemar's exact
    # two-sided p is 2 * 0.5**4 = 0.125; the paired t-test says 0.045. Both CLIs
    # refuse the data with the same message instead of running that t-test.
    items = {f"c{i}": int(i % 4 != 0) for i in range(300)}
    key = {
        "command": "compare",
        "target": 0.05,
        "baseline": items,
        "variant": {**items, **dict.fromkeys(("c0", "c4", "c8", "c12"), 1)},
    }
    flips = Counter((items[i], key["variant"][i]) for i in items if items[i] != key["variant"][i])
    assert flips == {(0, 1): 4}
    mcnemar = 2 * 0.5 ** flips.total()
    assert mcnemar == 0.125
    t_test = paired_t_test(list(items.values()), list(key["variant"].values()))
    assert t_test is not None and round(t_test.p, 3) == 0.045 < 0.05 < mcnemar
    clis = (["node", str(JS_CLI)], [sys.executable, "-m", "eval_kit"])
    refusals = [run_cli(cli, key, tmp_path, "--json") for cli in clis]
    for refusal in refusals:
        assert (refusal.returncode, refusal.stdout) == (2, ""), refusal.stdout
        assert "every score in both arms is 0 or 1 (pass/fail)" in refusal.stderr, refusal.stderr
    assert refusals[0].stderr == refusals[1].stderr


def test_skill_names_only_exported_functions():
    _, body = split_frontmatter(SKILL)
    section = body.split("## Using the library directly", 1)[1]
    library = (REPO / "js" / "lib" / "stats.mjs").read_text()
    exported = set(re.findall(r"^export (?:function|const) (\w+)", library, re.M))
    named = set(re.findall(r"`(\w+)`", section)) - {"diff"}
    named = {n for n in named if n[0].islower() and n not in {"verdict().shift"}}
    assert named <= exported, f"not exported: {named - exported}"


# ---------------------------------------------------------------------------
# README examples are real output
# ---------------------------------------------------------------------------


def readme_block_after(marker: str) -> str:
    readme = (REPO / "README.md").read_text()
    after = readme.split(marker, 1)[1]
    return re.search(r"```\n(.*?)```", after, re.S).group(1)


def test_readme_hero_is_the_example_output():
    out = subprocess.run(
        ["node", str(REPO / "js" / "examples" / "verdicts.mjs")], capture_output=True, text=True, check=True
    ).stdout
    assert readme_block_after("chasing a 3-point shift:") == out


def test_readme_cli_example_is_real_output(tmp_path):
    """Run the README's CLI example as written: its printf lines, then its command."""
    readme = (REPO / "README.md").read_text()
    block = re.search(r"```bash\n((?:printf '[^']*' > \S+\n)+)(node js/cli\.mjs [^\n]*)\n```", readme)
    assert block, "README must create the files behind its CLI example"
    for data, name in re.findall(r"printf '([^']*)' > (\S+)", block.group(1)):
        (tmp_path / name).write_text(data)
    args = shlex.split(block.group(2))[2:]
    out = subprocess.run(["node", str(JS_CLI), *args], cwd=tmp_path, capture_output=True, text=True, check=True).stdout
    assert readme_block_after(block.group(2) + "\n```") == out


def test_every_version_string_agrees():
    """One release, one version: the plugin manifest, the marketplace manifest's
    catalog and plugin entry, both packages, the Python lock file, both CLIs'
    --version, the changelog's latest entry and its [Unreleased] compare link,
    CITATION.cff, and SKILL.md's uvx pin."""
    changelog = (REPO / "CHANGELOG.md").read_text()
    marketplace = json.loads((REPO / ".claude-plugin" / "marketplace.json").read_text())
    versions = {
        "plugin.json": json.loads((REPO / ".claude-plugin" / "plugin.json").read_text())["version"],
        "marketplace.json metadata": marketplace["metadata"]["version"],
        "marketplace.json plugin": marketplace["plugins"][0]["version"],
        "package.json": json.loads((REPO / "js" / "package.json").read_text())["version"],
        "pyproject.toml": re.search(r'^version = "(.+)"', (REPO / "python" / "pyproject.toml").read_text(), re.M)[1],
        "uv.lock": re.search(
            r'^\[\[package\]\]\nname = "tracine-eval-kit"\nversion = "(.+)"',
            (REPO / "python" / "uv.lock").read_text(),
            re.M,
        )[1],
        "__init__.py": re.search(
            r'__version__ = "(.+)"', (REPO / "python" / "src" / "eval_kit" / "__init__.py").read_text()
        )[1],
        "js --version": subprocess.run(
            ["node", str(JS_CLI), "--version"], capture_output=True, text=True
        ).stdout.strip(),
        "CHANGELOG.md": re.search(r"^## \[(\d[^\]]*)\]", changelog, re.M)[1],
        "CHANGELOG.md [Unreleased] link": re.search(
            r"^\[Unreleased\]: https://github\.com/TracineHQ/eval-kit/compare/v(.+)\.\.\.HEAD$", changelog, re.M
        )[1],
        "CITATION.cff": re.search(r"^version: (.+)$", (REPO / "CITATION.cff").read_text(), re.M)[1],
    }
    pins = re.findall(r"uvx tracine-eval-kit@(\d+\.\d+\.\d+)", (REPO / "SKILL.md").read_text())
    assert pins, "SKILL.md has no `uvx tracine-eval-kit@X.Y.Z` pin"
    versions |= {f"SKILL.md uvx pin {i + 1}": pin for i, pin in enumerate(pins)}
    assert len(set(versions.values())) == 1, "\n".join(f"{k}: {v}" for k, v in versions.items())


# ---------------------------------------------------------------------------
# Public copy
# ---------------------------------------------------------------------------

DASHES = {"\u2014": "emdash", "\u2013": "en dash"}


def public_files() -> list[str]:
    """Every file git tracks, and new ones it would (untracked, not ignored).
    evals/results/ is local run output."""
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=REPO,
        capture_output=True,
        check=True,
    ).stdout.decode()
    return sorted({name for name in listed.split("\0") if name and not name.startswith("evals/results/")})


def test_public_copy_has_no_long_dashes():
    """Public text writes -- or rewrites the sentence. Every text file in the
    repo is public: manifests, templates, package metadata and code included.
    A file with a NUL byte counts as binary and is skipped, and so is a UTF-16
    file, which has NULs. Any other file must decode as UTF-8 or the test fails
    naming it, so a single-byte encoding such as cp1252 cannot hide a dash."""
    found = []
    not_utf8 = []
    for name in public_files():
        path = REPO / name
        if not path.is_file():  # deleted in the work tree, still in the index
            continue
        data = path.read_bytes()
        if b"\0" in data:
            continue
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            not_utf8.append(name)
            continue
        found += [f"{label} in {name}" for dash, label in DASHES.items() if dash in text]
    assert not not_utf8, f"text files that are not UTF-8: {not_utf8}"
    assert not found, found
