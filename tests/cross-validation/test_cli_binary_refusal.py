"""Pass/fail input, refused the same way by both CLIs (js/cli.mjs, python -m
eval_kit): when every score is 0 or 1, compare and power exit 2 with one
stderr line and no stdout, whatever the flags. The t-tests misstate p on
pass/fail data; the exact paired test replaces this refusal when it ships.

Run (from repo root):
    cd python && .venv/bin/pytest ../tests/cross-validation/ -v
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_cli_input_hardening import REPEAT_HINT, both, compare, refused  # noqa: E402
from test_verdict_and_cli import _raw  # noqa: E402

BINARY_COMPARE = (
    "every score in both arms is 0 or 1 (pass/fail). The t-tests here misstate p on pass/fail data, "
    "so compare refuses it until the exact paired test ships."
)
BINARY_POWER = (
    "every pilot score is 0 or 1 (pass/fail). The t-tests here misstate p on pass/fail data, "
    "so power refuses it until the exact paired test ships."
)


def passes(n: int) -> dict[str, int]:
    """40 items t01..t40, the first n passing. 29 against 33 leaves 4 discordant
    pairs, all for the variant."""
    return {f"t{i:02d}": int(i <= n) for i in range(1, 41)}


def _file(tmp_path: Path, name: str, data: Any) -> str:
    return _raw(tmp_path, name, json.dumps(data).encode())


@pytest.fixture
def pf(tmp_path):
    """The gate's own pass/fail pair, keyed by item id."""
    return _file(tmp_path, "pf29.json", passes(29)), _file(tmp_path, "pf33.json", passes(33))


# ---------------------------------------------------------------------------
# compare
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "extra",
    [[], ["--paired"], ["--gate"], ["--json"], ["--lower-is-better"]],
    ids=lambda extra: " ".join(extra) or "no flag",
)
def test_compare_refuses_the_pass_fail_pair(pf, extra):
    """Regression: without the refusal this printed IMPROVED, p 0.044, from a
    paired t-test. The exact sign test on the 4 discordant pairs gives 0.125."""
    base, var = pf
    refused(both(["compare", "--baseline", base, "--variant", var, "--target", "0.05", *extra]), BINARY_COMPARE)


def test_compare_refuses_pass_fail_arrays_and_stdin(tmp_path):
    base = _file(tmp_path, "b.json", [1, 0, 1, 1])
    var = _file(tmp_path, "v.json", [1, 1, 1, 0])
    refused(both(compare(base, var)), BINARY_COMPARE)
    refused(both(compare(base, var, "--paired")), BINARY_COMPARE)
    refused(both(compare("-", var), stdin="[1, 0, 1, 1]"), BINARY_COMPARE)


def test_compare_counts_floats_and_negative_zero_as_pass_fail(tmp_path):
    base = _raw(tmp_path, "b.json", b"[0, 1.0, -0.0, 1e0]")
    var = _raw(tmp_path, "v.json", b"[1, 0.0, 1, 1]")
    refused(both(compare(base, var)), BINARY_COMPARE)


def test_compare_refuses_constant_pass_fail_arms(tmp_path):
    """Refused, not reported as zero_spread."""
    ones = _file(tmp_path, "ones.json", [1, 1])
    refused(both(compare(ones, ones)), BINARY_COMPARE)
    refused(both(compare(ones, ones, "--gate")), BINARY_COMPARE)


def test_compare_refusal_comes_before_the_target_range_check(tmp_path):
    """Without the refusal this pair at a tiny target says the target is too small."""
    base = _file(tmp_path, "b.json", [1, 0, 1, 1])
    var = _file(tmp_path, "v.json", [1, 1, 1, 0])
    args = ["compare", "--baseline", base, "--variant", var, "--target", "1e-300"]
    refused(both(args), BINARY_COMPARE)


def test_compare_runs_when_any_score_is_not_0_or_1(tmp_path):
    base = _file(tmp_path, "pf29.json", passes(29))
    half = _file(tmp_path, "half.json", passes(33) | {"t40": 0.5})
    r = both(["compare", "--baseline", base, "--variant", half, "--target", "0.05"])
    assert r.returncode == 0 and r.stdout.startswith("eval-kit compare: paired t-test")
    binary = _file(tmp_path, "binary.json", [1, 0, 1, 1])
    scores = _file(tmp_path, "scores.json", [0.81, 0.79, 0.86, 0.83])
    r = both(compare(binary, scores))
    assert r.returncode == 0 and r.stdout.startswith("eval-kit compare: Welch's t-test")


def test_compare_input_errors_win_over_the_refusal(tmp_path, pf):
    _, var = pf
    one, zero = _file(tmp_path, "one.json", [1]), _file(tmp_path, "zero.json", [0])
    refused(both(compare(one, zero)), "each arm needs at least 2 scores")
    repeat = _raw(tmp_path, "repeat.json", b'{"t01": 1, "t01": 0, "t02": 1}')
    refused(both(compare(repeat, var)), f'{repeat} repeats item id "t01"; {REPEAT_HINT}')
    short = _file(tmp_path, "short.json", {"t01": 1, "t02": 0})
    refused(both(compare(short, var)), 'missing from baseline: "t03", "t04", "t05", "t06", "t07", ...')


# ---------------------------------------------------------------------------
# power
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("extra", [[], ["--paired"], ["--json"]], ids=lambda extra: " ".join(extra) or "no flag")
def test_power_refuses_a_pass_fail_object_pilot(pf, extra):
    """Objects pair by id, so this takes the paired branch."""
    base, var = pf
    refused(both(["power", "--baseline", base, "--variant", var, "--target", "0.05", *extra]), BINARY_POWER)


def test_power_refuses_pass_fail_array_pilots(tmp_path):
    base = _file(tmp_path, "a29.json", list(passes(29).values()))
    var = _file(tmp_path, "a33.json", list(passes(33).values()))
    pilot = ["power", "--baseline", base, "--variant", var, "--target", "0.05"]
    refused(both(pilot), BINARY_POWER)  # Welch
    refused(both([*pilot, "--paired"]), BINARY_POWER)
    # A baseline alone: 29 ones and 11 zeros.
    refused(both(["power", "--baseline", base, "--target", "0.05"]), BINARY_POWER)
    stdin = json.dumps(list(passes(29).values()))
    refused(both(["power", "--baseline", "-", "--target", "0.05"], stdin=stdin), BINARY_POWER)


def test_power_runs_without_pass_fail_pilot_scores(tmp_path):
    for args in [["--std", "0.5"], ["--sd-diff", "0.5"]]:
        r = both(["power", *args, "--target", "0.05"])
        assert (r.returncode, r.stderr) == (0, "")
    base = _file(tmp_path, "pf29.json", passes(29))
    half = _file(tmp_path, "half.json", passes(33) | {"t40": 0.5})
    r = both(["power", "--baseline", base, "--variant", half, "--target", "0.05"])
    assert r.returncode == 0 and r.stdout


def test_power_input_errors_win_over_the_refusal(tmp_path, pf):
    base, var = pf
    refused(
        both(["power", "--baseline", base, "--target", "0.05"]),
        f"{base} is keyed by item id, so it sizes paired items: add --variant from the same items, or give --sd-diff",
    )
    refused(
        both(["power", "--baseline", base, "--variant", var, "--target", "0.05", "--gate"]),
        "--gate is for compare; power has no verdict to gate on",
    )
    one = _file(tmp_path, "one.json", [1])
    refused(both(["power", "--baseline", one, "--target", "0.05"]), "the baseline needs at least 2 scores")
    item = _file(tmp_path, "item.json", {"t01": 1})
    refused(
        both(["power", "--baseline", item, "--variant", item, "--target", "0.05"]),
        "the paired pilot needs at least 2 items",
    )
    pair = _file(tmp_path, "pair.json", [1, 0])
    refused(
        both(["power", "--baseline", one, "--variant", pair, "--target", "0.05"]), "each arm needs at least 2 scores"
    )
