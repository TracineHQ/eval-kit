"""Cross-validation for the decision layer: verdict() in both bindings, and
the two CLIs (js/cli.mjs, python -m eval_kit): text, errors, and exit codes
byte for byte; --json token for token, computed floats to 1e-9.

The CLIs are the interface the Claude Code skill and CI pipelines use, so
their text, JSON, and exit codes are part of the contract.

Run (from repo root):
    cd python && .venv/bin/pytest ../tests/cross-validation/ -v
"""

from __future__ import annotations

import contextlib
import errno
import json
import math
import os
import random
import signal
import statistics
import struct
import subprocess
import sys
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

if sys.platform != "win32":
    # Imported here, not in limit_file_size: an import in a forked child can deadlock
    # while the parent runs threads (the subprocess docs' preexec_fn warning).
    import resource

import pytest
from scipy import stats as sp

from eval_kit.cli import _spread_text
from eval_kit.stats import paired_t_test, verdict

sys.path.insert(0, str(Path(__file__).parent))
from test_cross_validation import EXACT, run_js  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
JS_CLI = REPO / "js" / "cli.mjs"

WELCH_BASE = [80.1, 82.4, 79.0, 83.5, 81.2, 80.6, 82.9, 79.8, 81.7, 80.9, 82.2, 81.4]

# 60 runs with a small spread, so a 0.3-point shift is significant.
LONG_BASE = [80 + ((i * 7) % 11) / 5 for i in range(60)]

# (label, baseline, variant, options) -- options use the JS names.
VERDICT_CASES = [
    ("cant_tell underpowered", WELCH_BASE[:4], [83.9, 81.2, 86.0, 84.7], {"target": 3}),
    ("improved", WELCH_BASE[:8], [84.3, 85.9, 83.1, 86.4, 84.8, 83.7, 86.1, 85.2], {"target": 3}),
    (
        "no_change",
        WELCH_BASE,
        [80.6, 81.9, 79.7, 82.8, 81.5, 80.2, 83.1, 80.4, 81.1, 82.0, 81.8, 80.9],
        {"target": 3},
    ),
    ("regressed", WELCH_BASE[:8], [77.3, 78.9, 76.1, 79.4, 77.8, 76.7, 79.1, 78.2], {"target": 3}),
    (
        "lower is better flips direction",
        WELCH_BASE[:8],
        [77.3, 78.9, 76.1, 79.4, 77.8, 76.7, 79.1, 78.2],
        {"target": 3, "lowerIsBetter": True},
    ),
    ("real but below target", WELCH_BASE, [x + 2.2 for x in WELCH_BASE], {"target": 3}),
    (
        "paired improved",
        [40, 55, 62, 70, 78, 85, 91, 48, 66, 73],
        [42, 57, 63, 72, 80, 88, 92, 50, 69, 75],
        {"target": 1, "paired": True},
    ),
    (
        "paired zero spread",
        [0.85, 0.65, 0.95, 0.75, 0.55],
        [0.8, 0.6, 0.9, 0.7, 0.5],
        {"target": 0.1, "paired": True},
    ),
    ("paired constant baseline", [0.5] * 5, [0.78, 0.81, 0.73, 0.79, 0.76], {"target": 0.05, "paired": True}),
    ("paired constant variant, regressed", [0.78, 0.81, 0.73, 0.79, 0.76], [0.5] * 5, {"target": 0.05, "paired": True}),
    ("paired both constant", [0.5] * 5, [0.75] * 5, {"target": 0.05, "paired": True}),
    (
        "paired both constant up to rounding",
        [1, 1.0000000000000011],
        [1.0000000000000011, 1],
        {"target": 1e-13, "paired": True},
    ),
    ("welch constant baseline", [0.1, 0.1, 0.1], [0.2, 0.25, 0.3], {"target": 0.05}),
    ("welch constant variant", [0.2, 0.25, 0.3], [0.1, 0.1, 0.1], {"target": 0.05}),
    ("welch constant baseline, regressed", [0.8] * 5, [0.74, 0.76, 0.72, 0.75, 0.73], {"target": 0.05}),
    ("welch constant variant, improved", [0.74, 0.76, 0.72, 0.75, 0.73], [0.8] * 5, {"target": 0.05}),
    ("welch constant baseline, equal means", [5, 5, 5], [4, 5, 6], {"target": 1}),
    ("welch constant baseline, underpowered", [0.8] * 5, [0.84, 0.79, 0.86, 0.83, 0.81], {"target": 0.03}),
    ("paired identical arms", [1, 2, 3], [1, 2, 3], {"target": 1, "paired": True}),
    ("float dust is zero spread", [0.3, 0.3, 0.1 + 0.2], [0.4, 0.4, 0.4], {"target": 1}),
    ("significant but below target", LONG_BASE, [x - 0.3 for x in LONG_BASE], {"target": 3}),
    ("not significant, inside target", LONG_BASE, [x - 0.2 for x in LONG_BASE], {"target": 3}),
    ("marginal p", WELCH_BASE[:8], [round(x + 1.7, 1) for x in WELCH_BASE[:8]], {"target": 3}),
    ("unequal n", WELCH_BASE[:6], [83.9, 81.2, 86.0, 84.7], {"target": 3}),
    ("unequal n and variance", WELCH_BASE, [70, 60, 80, 50], {"target": 3}),
    ("identical arms", [5, 5, 5], [5, 5, 5], {"target": 1}),
    ("both arms constant, different means", [80] * 5, [85] * 5, {"target": 3}),
    ("rounding tie", [1, 2, 3, 4, 5, 6, 7, 8], [1, 2, 3, 4, 5, 6, 7, 9], {"target": 2}),
    # The variance ratio underflows to 0; Python divided by zero sizing needed.
    ("spreads over 1e154 apart", [0, 1000, 2000], [0, 1e-160, 2e-160], {"target": 100}),
    # The paired flat check's edge, 8 ulps of the largest score: differences
    # spanning 6 ulps of 64 are no spread, 9 ulps a real one.
    (
        "paired spread of 6 ulps",
        [64.0] * 4,
        [64 + i * 2 * math.ulp(64) for i in range(4)],
        {"target": 0.5, "paired": True},
    ),
    (
        "paired spread of 9 ulps",
        [64.0] * 4,
        [64 + i * 3 * math.ulp(64) for i in range(4)],
        {"target": 0.5, "paired": True},
    ),
]

EXPECTED = {
    "cant_tell underpowered": ("cant_tell", "underpowered"),
    "improved": ("improved", "significant"),
    "no_change": ("no_change", "within_target"),
    "regressed": ("regressed", "significant"),
    "lower is better flips direction": ("improved", "significant"),
    "real but below target": ("improved", "significant"),
    "paired improved": ("improved", "significant"),
    "paired zero spread": ("cant_tell", "zero_spread"),
    "paired constant baseline": ("improved", "significant"),
    "paired constant variant, regressed": ("regressed", "significant"),
    "paired both constant": ("cant_tell", "zero_spread"),
    "paired both constant up to rounding": ("cant_tell", "zero_spread"),
    "welch constant baseline": ("improved", "significant"),
    "welch constant variant": ("regressed", "significant"),
    "welch constant baseline, regressed": ("regressed", "significant"),
    "welch constant variant, improved": ("improved", "significant"),
    "welch constant baseline, equal means": ("cant_tell", "underpowered"),
    "welch constant baseline, underpowered": ("cant_tell", "underpowered"),
    "paired identical arms": ("cant_tell", "zero_spread"),
    "float dust is zero spread": ("cant_tell", "zero_spread"),
    "significant but below target": ("no_change", "below_target"),
    "not significant, inside target": ("no_change", "within_target"),
    "marginal p": ("cant_tell", "underpowered"),
    "unequal n": ("cant_tell", "underpowered"),
    "unequal n and variance": ("cant_tell", "underpowered"),
    "identical arms": ("cant_tell", "zero_spread"),
    "both arms constant, different means": ("cant_tell", "zero_spread"),
    "rounding tie": ("cant_tell", "underpowered"),
    "spreads over 1e154 apart": ("cant_tell", "underpowered"),
    "paired spread of 6 ulps": ("cant_tell", "zero_spread"),
    "paired spread of 9 ulps": ("no_change", "within_target"),
}

PY_FIELDS = {
    "verdict": "verdict",
    "reason": "reason",
    "design": "design",
    "target": "target",
    "lowerIsBetter": "lower_is_better",
    "shift": "shift",
    "ciLo": "ci_lo",
    "ciHi": "ci_hi",
    "p": "p",
    "effect": "effect",
    "effectName": "effect_name",
    "nBaseline": "n_baseline",
    "nVariant": "n_variant",
    "needed": "needed",
    "spread": "spread",
    "constantArm": "constant_arm",
}


def _py_verdict(base: list, var: list, opts: dict[str, Any]):
    return verdict(
        base,
        var,
        opts["target"],
        paired=opts.get("paired", False),
        lower_is_better=opts.get("lowerIsBetter", False),
    )


@pytest.mark.parametrize("label,base,var,opts", VERDICT_CASES, ids=[c[0] for c in VERDICT_CASES])
def test_verdict_parity(label, base, var, opts):
    js = run_js("verdict", base, var, opts)
    py = _py_verdict(base, var, opts)
    assert (py.verdict, py.reason) == EXPECTED[label]
    for js_key, py_key in PY_FIELDS.items():
        expected = getattr(py, py_key)
        if isinstance(expected, float):
            assert js[js_key] == pytest.approx(expected, rel=EXACT, abs=EXACT), js_key
        else:
            assert js[js_key] == expected, js_key


def _with_spread(n: int, mean: float, sd: float) -> list[float]:
    """n evenly spaced values with exactly this mean and sample std."""
    raw = [i - (n - 1) / 2 for i in range(n)]
    scale = sd / statistics.stdev(raw)
    return [mean + x * scale for x in raw]


UNDEFINED = {"ciLo", "ciHi", "p", "effect"}

# label -> (baseline, variant, options, the fields verdict() must report as null)
NULL_CASES = {
    "welch zero spread": ([80] * 5, [85] * 5, {"target": 3}, UNDEFINED),
    "welch identical arms": ([5, 5, 5], [5, 5, 5], {"target": 1}, UNDEFINED),
    "welch float dust": ([0.3, 0.3, 0.1 + 0.2], [0.4, 0.4, 0.4], {"target": 1}, UNDEFINED),
    "paired zero spread": (
        [0.85, 0.65, 0.95, 0.75, 0.55],
        [0.8, 0.6, 0.9, 0.7, 0.5],
        {"target": 0.1, "paired": True},
        UNDEFINED,
    ),
    "paired identical arms": ([1, 2, 3], [1, 2, 3], {"target": 1, "paired": True}, UNDEFINED),
    # Differences equal to the last bits, arms on opposite sides of 0: Python
    # raised ZeroDivisionError (exit 1, read as regressed by --gate).
    "paired dust, opposite signs": ([1, 1.0000000000000022], [-1, -1], {"target": 1, "paired": True}, UNDEFINED),
    "paired differences near 1e-170": (
        [0] * 4,
        [1e-170, 2e-170, 1e-170, 3e-170],
        {"target": 1, "paired": True},
        UNDEFINED,
    ),
    "constant baseline, improved": ([0.8] * 5, [0.86, 0.84, 0.88, 0.85, 0.87], {"target": 0.05}, {"effect"}),
    "constant baseline, regressed": ([0.8] * 5, [0.74, 0.76, 0.72, 0.75, 0.73], {"target": 0.05}, {"effect"}),
    "constant baseline, equal means": ([5, 5, 5], [4, 5, 6], {"target": 1}, {"effect"}),
    "constant variant": ([0.74, 0.76, 0.72, 0.75, 0.73], [0.8] * 5, {"target": 0.05}, set()),
}


@pytest.mark.parametrize("base,var,opts,nulls", NULL_CASES.values(), ids=NULL_CASES.keys())
def test_undefined_stats_are_null_in_both_bindings_and_clis(scores, base, var, opts, nulls):
    """verdict() reports what the data cannot define as null, not the t-tests'
    sentinels: the effect with no spread to scale it by (no spread at all, or a
    constant baseline under Glass's delta), and the CI and p with no spread at
    all. A constant variant keeps a numeric effect. Both CLIs' --json carry the
    same nulls; the text output is unchanged and identical."""
    js = run_js("verdict", base, var, opts)
    py = _py_verdict(base, var, opts)
    for key in sorted(UNDEFINED):
        py_val = getattr(py, PY_FIELDS[key])
        if key in nulls:
            assert js[key] is None and py_val is None, key
        else:
            assert isinstance(js[key], (int, float)) and isinstance(py_val, float), key

    args = ["compare", "--baseline", scores("b.json", base), "--variant", scores("v.json", var)]
    args += ["--target", str(opts["target"]), *(["--paired"] if opts.get("paired") else [])]
    js_cli, py_cli = run_both([*args, "--json"])
    assert js_cli.returncode == py_cli.returncode == 0, (js_cli.stderr, py_cli.stderr)
    for out in (js_cli.stdout, py_cli.stdout):
        assert {k for k, v in json.loads(out).items() if v is None} & UNDEFINED == nulls
    # Byte-identical JSON, apart from computed floats (ciLo, ciHi, p, effect when
    # defined, and spread), which the CLI contract holds to 1e-9 and can differ in
    # the last digits.
    computed = (UNDEFINED - nulls) | {"spread"}

    def stable(text: str) -> list[str]:
        return [line for line in text.splitlines() if line.strip().split('":')[0].strip('"') not in computed]

    assert stable(js_cli.stdout) == stable(py_cli.stdout)
    if nulls == UNDEFINED:
        assert js_cli.stdout == py_cli.stdout
    text_js, text_py = run_both(args)
    assert text_js.stdout == text_py.stdout


@pytest.mark.parametrize(
    "base,var,opts,expected",
    [
        ([0, 0], [1, 0], {"target": 0.0003149497482671578, "paired": True}, 77453966),
        (
            [1, 1, 1, 0],
            [-154.0073346811347, -837.3727812157899, -993.5430700136831, -27.856369746435348, 544.2159164984178],
            {"target": 0.25, "lowerIsBetter": True},
            96967728,
        ),
    ],
    ids=["paired", "welch"],
)
def test_needed_at_tens_of_millions_matches(base, var, opts, expected):
    """JS power drifted by up to 4e-9 near df 1e8, which put needed one off."""
    assert run_js("verdict", base, var, opts)["needed"] == _py_verdict(base, var, opts).needed == expected


@pytest.mark.parametrize(
    "pilot_base,pilot_var,opts",
    [
        (WELCH_BASE[:4], [83.9, 81.2, 86.0, 84.7], {"target": 3}),
        (WELCH_BASE[:6], [70, 60, 80, 50, 75, 65], {"target": 3}),
        ([40, 55, 62, 70, 78], [43, 56, 66, 71, 81], {"target": 1, "paired": True}),
    ],
    ids=["welch equal spread", "welch noisier variant", "paired"],
)
def test_needed_is_the_n_where_cant_tell_becomes_impossible(pilot_base, pilot_var, opts):
    """At needed, with the spread the pilot showed, the CI is under half the
    target wide on each side, so no true shift can leave it spanning both 0
    and the target. One fewer and a shift of half the target still can."""
    target, paired = opts["target"], opts.get("paired", False)
    pilot = _py_verdict(pilot_base, pilot_var, opts)
    assert run_js("verdict", pilot_base, pilot_var, opts)["needed"] == pilot.needed
    n = int(pilot.needed)
    if paired:
        sd_diff = paired_t_test(pilot_base, pilot_var).sd_diff
    else:
        sd_a, sd_b = statistics.stdev(pilot_base), statistics.stdev(pilot_var)

    def arms(size: int, shift: float) -> tuple[list[float], list[float]]:
        if paired:
            base = [50.0 + 3 * i for i in range(size)]
            diffs = _with_spread(size, shift, sd_diff)
            return base, [b + d for b, d in zip(base, diffs, strict=True)]
        return _with_spread(size, 80, sd_a), _with_spread(size, 80 + shift, sd_b)

    # target / 2 is the worst case: the shift a CI spanning both is centred on.
    for shift in (0, target / 4, target / 2, 3 * target / 4, target, -target / 2):
        a, b = arms(n, shift)
        assert _py_verdict(a, b, opts).verdict != "cant_tell", shift
    a, b = arms(n, target / 2)
    assert run_js("verdict", a, b, opts)["verdict"] != "cant_tell"
    a, b = arms(n - 1, target / 2)
    assert _py_verdict(a, b, opts).verdict == "cant_tell"
    assert run_js("verdict", a, b, opts)["verdict"] == "cant_tell"


@pytest.mark.parametrize(
    "base,var,opts",
    [
        ([1], [1, 2], {"target": 1}),
        ([1, 2, 3], [1, 2], {"target": 1, "paired": True}),
        ([1, 2, 3], [4, 5, 6], {"target": 0}),
        ([1, 2, 3], [4, 5, 6], {"target": -1}),
        ([1, 2, math.nan], [4, 5, 6], {"target": 1}),
        ([1, 2, 3], [4, 5, -math.inf], {"target": 1, "paired": True}),
        # lowerIsBetter must be true or false: anything else used to call
        # every significant result improved, a regression included.
        (WELCH_BASE[:8], [77.3, 78.9, 76.1, 79.4, 77.8, 76.7, 79.1, 78.2], {"target": 1, "lowerIsBetter": 0}),
        (WELCH_BASE[:8], [77.3, 78.9, 76.1, 79.4, 77.8, 76.7, 79.1, 78.2], {"target": 1, "lowerIsBetter": 1}),
        (WELCH_BASE[:8], [77.3, 78.9, 76.1, 79.4, 77.8, 76.7, 79.1, 78.2], {"target": 1, "lowerIsBetter": None}),
        (WELCH_BASE[:8], [77.3, 78.9, 76.1, 79.4, 77.8, 76.7, 79.1, 78.2], {"target": 1, "lowerIsBetter": "false"}),
    ],
)
def test_verdict_invalid_input_is_null_in_both(base, var, opts):
    assert run_js("verdict", base, var, opts) is None
    assert _py_verdict(base, var, opts) is None


# ---------------------------------------------------------------------------
# CLI parity
# ---------------------------------------------------------------------------


def _run(cmd: list[str], args: list[str], stdin: str | None) -> subprocess.CompletedProcess:
    # The timeout turns a hung search into a failure instead of a stalled CI job.
    return subprocess.run(cmd + args, input=stdin, capture_output=True, text=True, cwd=REPO, timeout=60)


def run_both(args: list[str], stdin: str | None = None):
    js = _run(["node", str(JS_CLI)], args, stdin)
    py = _run([sys.executable, "-m", "eval_kit"], args, stdin)
    return js, py


@pytest.fixture
def scores(tmp_path):
    def write(name: str, data: Any) -> str:
        path = tmp_path / name
        path.write_text(json.dumps(data))
        return str(path)

    return write


@pytest.mark.parametrize("paired", [False, True], ids=["welch", "paired"])
@pytest.mark.parametrize("command", ["compare", "power"])
def test_cli_small_nonzero_spread_is_visible_in_both_designs(scores, paired, command):
    base = [0.700, 0.701, 0.702, 0.703, 0.704]
    variant = [0.730, 0.731, 0.733, 0.733, 0.734]
    args = [
        command,
        "--baseline",
        scores("b.json", base),
        "--variant",
        scores("v.json", variant),
        "--target",
        "0.03",
    ]
    if paired:
        args.append("--paired")
    js, py = run_both(args)
    assert js.returncode == py.returncode == 0, (js.stderr, py.stderr)
    assert js.stdout == py.stdout
    spread = next(
        line for line in js.stdout.splitlines() if "spread    " in line or " std " in line or "differences " in line
    )
    assert "0.00" not in spread, spread


def test_spread_formatters_match_on_seeded_doubles():
    """Exercise the production helpers, including subnormals and rounding edges."""
    rng = random.Random(20261203)
    values = [0.0, 0.005, 0.004999999999999999, 0.0045, 0.00125, 1e-12, 5e-324]
    while len(values) < 20007:
        value = struct.unpack(">d", rng.getrandbits(64).to_bytes(8, "big"))[0]
        if 0 < value < 0.005:
            values.append(value)
    for _ in range(20000):
        value = struct.unpack(">d", rng.getrandbits(64).to_bytes(8, "big"))[0]
        if math.isfinite(value) and value >= 0:
            values.append(value)
    source = JS_CLI.read_text()
    helpers = "\n".join(
        next(line for line in source.splitlines() if line.startswith(f"const {name} ="))
        for name in ("fixed", "spreadText")
    )
    script = (
        "const {readFileSync} = require('node:fs');\n"
        + helpers
        + "\nconsole.log(JSON.stringify(JSON.parse(readFileSync(0, 'utf8')).map(spreadText)));"
    )
    js = subprocess.run(
        ["node", "-e", script],
        input=json.dumps(values),
        text=True,
        capture_output=True,
        check=True,
        cwd=REPO,
    )
    rendered = json.loads(js.stdout)
    assert rendered == [_spread_text(x) for x in values]
    assert rendered[:7] == ["0.00", "0.01", "0.01", "4.5e-3", "1.3e-3", "1.0e-12", "4.9e-324"]


@pytest.mark.parametrize("label,base,var,opts", VERDICT_CASES, ids=[c[0] for c in VERDICT_CASES])
@pytest.mark.parametrize("as_json", [False, True], ids=["text", "json"])
def test_cli_compare_parity(scores, label, base, var, opts, as_json):
    args = ["compare", "--baseline", scores("b.json", base), "--variant", scores("v.json", var)]
    args += ["--target", str(opts["target"]), "--gate"]
    if opts.get("paired"):
        args.append("--paired")
    if opts.get("lowerIsBetter"):
        args.append("--lower-is-better")
    if as_json:
        args.append("--json")

    js, py = run_both(args)
    assert js.returncode == py.returncode, (js.stderr, py.stderr)
    expected_exit = {"improved": 0, "no_change": 0, "regressed": 1, "cant_tell": 3}[EXPECTED[label][0]]
    if EXPECTED[label][0] != "regressed" and _py_verdict(base, var, opts).constant_arm is not None:
        expected_exit = 3  # --gate holds on a constant arm; see test_cli_gate_holds_on_a_constant_arm
    assert py.returncode == expected_exit
    if as_json:
        # Same keys in the same order, same layout. Computed floats may differ
        # in the last digits, so they are compared as values; every other
        # token (strings, booleans, null, integers like n and needed) must
        # match byte for byte.
        def tokens(text: str) -> list[tuple[str, Any]]:
            return json.loads(text, object_pairs_hook=list, parse_float=lambda f: ("float", f))

        js_pairs, py_pairs = tokens(js.stdout), tokens(py.stdout)
        assert [k for k, _ in js_pairs] == [k for k, _ in py_pairs]
        for (key, js_val), (_, py_val) in zip(js_pairs, py_pairs, strict=True):
            if isinstance(js_val, tuple) or isinstance(py_val, tuple):
                assert isinstance(js_val, tuple) and isinstance(py_val, tuple), key
                assert float(js_val[1]) == pytest.approx(float(py_val[1]), rel=EXACT, abs=EXACT), key
            else:
                assert js_val == py_val and type(js_val) is type(py_val), key
        assert len(js.stdout.splitlines()) == len(py.stdout.splitlines())
    else:
        assert js.stdout == py.stdout


FLAT = [0.8] * 5
UP = [0.86, 0.84, 0.88, 0.85, 0.87]
DOWN = [0.74, 0.76, 0.72, 0.75, 0.73]


@pytest.mark.parametrize(
    "base,var,call,code",
    [
        (FLAT, UP, "IMPROVED.", 3),
        (FLAT, [0.8, 0.81, 0.79, 0.8, 0.8], "NO CHANGE.", 3),
        (FLAT, DOWN, "REGRESSED.", 1),
        (DOWN, FLAT, "IMPROVED.", 3),
        (UP, FLAT, "REGRESSED.", 1),
    ],
    ids=[
        "constant baseline, improved",
        "constant baseline, no change",
        "constant baseline, regressed",
        "constant variant, improved",
        "constant variant, regressed",
    ],
)
def test_cli_gate_holds_on_a_constant_arm(scores, base, var, call, code):
    """A constant arm is a ceiling or a broken harness, and the text says to
    check which before trusting the verdict. A gate cannot check, so --gate
    exits 3 unless the verdict is regressed (exit 1). The verdict and the text
    are the same as without --gate."""
    args = ["compare", "--baseline", scores("b.json", base), "--variant", scores("v.json", var), "--target", "0.05"]
    js, py = run_both([*args, "--gate"])
    assert js.returncode == py.returncode == code, (js.stderr, py.stderr)
    assert js.stdout == py.stdout
    assert f"\n{call} " in py.stdout, py.stdout
    plain_js, plain_py = run_both(args)
    assert plain_js.returncode == plain_py.returncode == 0
    assert plain_js.stdout == plain_py.stdout == py.stdout


@pytest.mark.parametrize("objects", [False, True], ids=["arrays with --paired", "objects by id"])
@pytest.mark.parametrize("case", ["improved", "regressed", "zero_spread"])
@pytest.mark.parametrize("gate", [False, True], ids=["plain", "gate"])
@pytest.mark.parametrize("as_json", [False, True], ids=["text", "json"])
def test_cli_paired_constant_arm_parity(scores, objects, case, gate, as_json):
    flat = [0.5] * 5
    varying = [0.78, 0.81, 0.73, 0.79, 0.76]
    base, var = (varying, flat) if case == "regressed" else (flat, [0.75] * 5 if case == "zero_spread" else varying)
    if objects:
        base = {f"item{i}": x for i, x in enumerate(base)}
        var = {f"item{i}": x for i, x in enumerate(var)}
    args = ["compare", "--baseline", scores("b.json", base), "--variant", scores("v.json", var), "--target", "0.05"]
    if not objects:
        args.append("--paired")
    if gate:
        args.append("--gate")
    if as_json:
        args.append("--json")
    js, py = run_both(args)
    code = 0 if not gate else {"improved": 3, "regressed": 1, "zero_spread": 3}[case]
    assert (js.returncode, js.stderr) == (py.returncode, py.stderr) == (code, "")
    if as_json:
        left, right = json.loads(js.stdout), json.loads(py.stdout)
        assert list(left) == list(right)
        for key in left:
            if isinstance(left[key], float):
                assert left[key] == pytest.approx(right[key], rel=EXACT, abs=EXACT), key
            else:
                assert left[key] == right[key], key
        assert right["constantArm"] == (
            None if case == "zero_spread" else "variant" if case == "regressed" else "baseline"
        )
        if case == "zero_spread":
            assert right["effect"] is None
        else:
            assert isinstance(right["effect"], float)
    else:
        assert js.stdout == py.stdout
        if case != "zero_spread":
            assert f"Every {'variant' if case == 'regressed' else 'baseline'} item scored the same" in py.stdout
            assert "  dz        off-scale" not in py.stdout


def test_cli_rounding_tie_matches_to_fixed(scores):
    """shift = 0.125 exactly: both CLIs round ties away from zero, as
    Number.prototype.toFixed does, so the text is identical."""
    base = scores("b.json", [1, 2, 3, 4, 5, 6, 7, 8])
    var = scores("v.json", [1, 2, 3, 4, 5, 6, 7, 9])
    js, py = run_both(["compare", "--baseline", base, "--variant", var, "--target", "2"])
    assert "shift     +0.13" in py.stdout
    assert js.stdout == py.stdout


@pytest.mark.parametrize(
    "base,var,target,as_json",
    [
        (
            [3321999.43, 4509155.37, 4804285.29, 4846168.72, 3844582.14, 3399809.34, 4508218.75, 4977465.08],
            [4100000.5, 4300000.25, 4200000.75, 4150000.5, 4250000.25],
            "100000",
            False,
        ),
        ([47, 50, 53], [49, 52, 55], "1", True),
    ],
    ids=["mean at 4e6", "spread through hypot"],
)
def test_cli_prints_the_same_numbers_where_sums_and_hypot_used_to_differ(scores, base, var, target, as_json):
    """Regression: the first printed mean 4276460.52 from JS and 4276460.51
    from Python (and a shift a cent apart), as numpy summed pairwise and JS
    left to right. The second gave spread 3 from JS and 2.9999999999999996
    from Python, from Math.hypot against math.hypot. Its CI and p still come
    from each binding's own t distribution, so --json holds only spread to
    the bit; test_cli_compare_parity holds the rest to 1e-9."""
    args = ["compare", "--baseline", scores("b.json", base), "--variant", scores("v.json", var), "--target", target]
    js, py = run_both(args + (["--json"] if as_json else []))
    assert js.returncode == py.returncode == 0, (js.stderr, py.stderr)
    if as_json:
        assert json.loads(js.stdout)["spread"] == json.loads(py.stdout)["spread"] == 3
    else:
        assert js.stdout == py.stdout
        assert "mean 4276460.51" in py.stdout


def test_cli_objects_pair_by_item_id(scores):
    base = scores("b.json", {"q1": 40, "q2": 55, "q3": 62, "q4": 70, "q5": 78})
    var = scores("v.json", {"q5": 80, "q1": 42, "q2": 57, "q3": 63, "q4": 72})
    js, py = run_both(["compare", "--baseline", base, "--variant", var, "--target", "1", "--json"])
    assert json.loads(py.stdout)["design"] == "paired"
    assert json.loads(py.stdout)["shift"] == pytest.approx(1.8)
    assert json.loads(js.stdout) == pytest.approx(json.loads(py.stdout))


def test_cli_without_gate_exits_zero_on_regression(scores):
    base = scores("b.json", WELCH_BASE[:8])
    var = scores("v.json", [77.3, 78.9, 76.1, 79.4, 77.8, 76.7, 79.1, 78.2])
    js, py = run_both(["compare", "--baseline", base, "--variant", var, "--target", "3"])
    assert js.returncode == py.returncode == 0
    assert "REGRESSED" in py.stdout


def test_cli_reads_stdin(scores):
    base = scores("b.json", WELCH_BASE[:4])
    js, py = run_both(
        ["compare", "--baseline", base, "--variant", "-", "--target", "3"],
        stdin=json.dumps([83.9, 81.2, 86.0, 84.7]),
    )
    assert js.returncode == py.returncode == 0
    assert js.stdout == py.stdout
    assert "Resolving it takes 16 runs per arm at the spread seen so far; you have 4." in py.stdout


@pytest.mark.parametrize("target,needed", [("4", 8), ("2.5", 16)])
@pytest.mark.parametrize("twelve_first", [True, False], ids=["12 then 4", "4 then 12"])
def test_cli_counts_the_smaller_welch_arm_as_the_runs_you_have(scores, target, needed, twelve_first):
    """Welch adds runs to both arms, so with 12 and 4 the count to beat is 4.
    Byte parity alone passes if both CLIs count the larger arm."""
    twelve, four = scores("t.json", WELCH_BASE), scores("f.json", [83.9, 81.2, 86.0, 84.7])
    base, var = (twelve, four) if twelve_first else (four, twelve)
    js, py = run_both(["compare", "--baseline", base, "--variant", var, "--target", target])
    assert js.returncode == py.returncode == 0
    assert js.stdout == py.stdout
    line = f"Resolving it takes {needed} runs per arm at the spread seen so far; you have 4."
    assert line in py.stdout.splitlines()


@pytest.mark.parametrize(
    "args_fn",
    [
        lambda s: ["power", "--std", "2.06", "--target", "3"],
        lambda s: ["power", "--sd-diff", "8", "--target", "5"],
        lambda s: ["power", "--baseline", s("b.json", WELCH_BASE[:4]), "--target", "3"],
        lambda s: [
            "power",
            "--baseline",
            s("b.json", {"a": 40, "b": 55, "c": 62}),
            "--variant",
            s("v.json", {"a": 42, "b": 56, "c": 65}),
            "--target",
            "1",
        ],
        lambda s: ["power", "--std", "1", "--target", "0.5", "--json"],
        lambda s: [
            "power",
            "--baseline",
            s("b.json", WELCH_BASE[:4]),
            "--variant",
            s("v.json", [83.9, 81.2, 86.0, 84.7]),
            "--target",
            "3",
        ],
        lambda s: [
            "power",
            "--baseline",
            s("b.json", WELCH_BASE[:6]),
            "--variant",
            s("v.json", [70, 60, 80, 50]),
            "--target",
            "3",
        ],
        lambda s: [
            "power",
            "--baseline",
            s("b.json", WELCH_BASE[:4]),
            "--variant",
            s("v.json", [83.9, 81.2, 86.0, 84.7]),
            "--target",
            "3",
            "--paired",
        ],
        lambda s: ["power", "--sd-diff", "0", "--target", "3"],
        lambda s: ["power", "--baseline", s("b.json", [0.8] * 5), "--target", "0.03"],
        lambda s: [
            "power",
            "--baseline",
            s("b.json", [0.8] * 5),
            "--variant",
            s("v.json", [0.8] * 5),
            "--target",
            "0.03",
        ],
        lambda s: [
            "power",
            "--baseline",
            s("b.json", [0.8] * 5),
            "--variant",
            s("v.json", [0.84, 0.79, 0.86, 0.83, 0.81]),
            "--target",
            "0.03",
        ],
        lambda s: [
            "power",
            "--baseline",
            s("b.json", [0.84, 0.79, 0.86, 0.83, 0.81]),
            "--variant",
            s("v.json", [0.8] * 5),
            "--target",
            "0.03",
        ],
        lambda s: [
            "power",
            "--baseline",
            s("b.json", {"a": 1, "b": 2}),
            "--variant",
            s("v.json", {"a": 2, "b": 3}),
            "--target",
            "1",
        ],
    ],
    ids=[
        "std",
        "sd-diff",
        "baseline file",
        "paired pilot",
        "json",
        "two arrays are independent runs",
        "two arrays, unequal n and spread",
        "two arrays with --paired",
        "zero sd-diff",
        "constant baseline",
        "two-arm pilot with no spread",
        "two-arm pilot, constant baseline",
        "two-arm pilot, constant variant",
        "paired pilot with no spread",
    ],
)
def test_cli_power_parity(scores, args_fn):
    args = args_fn(scores)
    js, py = run_both(args)
    assert js.returncode == py.returncode == 0, (js.stderr, py.stderr)
    assert js.stdout == py.stdout
    if "--json" in args:
        assert json.loads(py.stdout)["needed"] == 64


@pytest.mark.parametrize(
    "pilot_base,pilot_var,target",
    [
        (WELCH_BASE[:4], [83.9, 81.2, 86.0, 84.7], 3),
        (WELCH_BASE[:6], [70, 60, 80, 50], 3),
        (WELCH_BASE, [x + 1 for x in WELCH_BASE[:5]], 1),
    ],
    ids=["equal n", "noisier variant, unequal n", "unequal n"],
)
def test_cli_power_two_arm_pilot_is_the_power_boundary(scores, pilot_base, pilot_var, target):
    """Two arrays size independent runs from sqrt((sd_b^2 + sd_v^2) / 2). At the
    n per arm both CLIs give, a two-sample t-test with the pilot's two spreads
    (standard error sqrt((sd_b^2 + sd_v^2) / n), df 2n - 2, as required_n
    assumes) reaches 80% power under the noncentral t (scipy); at n - 1 it
    does not. Checks the design choice against ground truth, not just parity."""
    args = ["power", "--baseline", scores("b.json", pilot_base), "--variant", scores("v.json", pilot_var)]
    js, py = run_both([*args, "--target", str(target), "--json"])
    js_out, py_out = json.loads(js.stdout), json.loads(py.stdout)
    assert js_out["design"] == py_out["design"] == "welch"
    assert js_out["needed"] == py_out["needed"]
    var_sum = statistics.variance(pilot_base) + statistics.variance(pilot_var)
    assert py_out["spread"] == pytest.approx(math.sqrt(var_sum / 2), rel=EXACT)
    assert js_out["spread"] == pytest.approx(py_out["spread"], rel=EXACT)

    def power(n: int) -> float:
        df = 2 * n - 2
        nc = target / math.sqrt(var_sum / n)
        tc = sp.t.ppf(0.975, df)
        return sp.nct.sf(tc, df, nc) + sp.nct.sf(tc, df, -nc)

    n = py_out["needed"]
    assert n > 3
    assert power(n) >= 0.80
    assert power(n - 1) < 0.80


@pytest.mark.parametrize(
    "args_fn,stdin",
    [
        (lambda s: ["compare", "--baseline", s("b.json", [1, 2, 3]), "--variant", s("v.json", [4, 5, 6])], None),
        (
            lambda s: [
                "compare",
                "--baseline",
                s("b.json", [1, 2, 3]),
                "--variant",
                s("v.json", [4, 5, 6]),
                "--target",
                "zero",
            ],
            None,
        ),
        (
            lambda s: ["compare", "--baseline", s("b.json", [1]), "--variant", s("v.json", [4, 5]), "--target", "1"],
            None,
        ),
        (
            lambda s: [
                "compare",
                "--baseline",
                s("b.json", [1, "x"]),
                "--variant",
                s("v.json", [4, 5]),
                "--target",
                "1",
            ],
            None,
        ),
        (
            lambda s: [
                "compare",
                "--baseline",
                s("b.json", {"a": 1, "b": 2}),
                "--variant",
                s("v.json", {"a": 1, "c": 2}),
                "--target",
                "1",
            ],
            None,
        ),
        (lambda s: ["compare", "--baseline", s("b.json", [1, 2]), "--variant", "-", "--target", "1"], "not json"),
        (
            lambda s: [
                "compare",
                "--baseline",
                s("b.json", [True, 80, 82]),
                "--variant",
                s("v.json", [4, 5]),
                "--target",
                "1",
            ],
            None,
        ),
        (
            lambda s: ["compare", "--baseline", "/nonexistent.json", "--variant", "/nonexistent.json", "--target", "1"],
            None,
        ),
        (lambda s: ["frobnicate"], None),
        (lambda s: ["power", "--target", "1"], None),
        (lambda s: ["compare", "--nope"], None),
        (
            lambda s: [
                "power",
                "--baseline",
                s("b.json", [1, 2, 3]),
                "--variant",
                s("v.json", [1, 2]),
                "--target",
                "1",
                "--paired",
            ],
            None,
        ),
        (lambda s: ["power", "--baseline", s("b.json", [1]), "--variant", s("v.json", [1, 2]), "--target", "1"], None),
        (
            lambda s: ["power", "--baseline", s("b.json", [1, 2]), "--variant", s("v.json", {"a": 1}), "--target", "1"],
            None,
        ),
    ],
    ids=[
        "missing target",
        "bad target",
        "too few",
        "non-numeric",
        "id mismatch",
        "bad stdin",
        "boolean score",
        "missing file",
        "unknown command",
        "power without spread",
        "unknown flag",
        "power --paired pilot, unequal lengths",
        "power pilot arm too short",
        "power pilot, array and object",
    ],
)
def test_cli_usage_errors_exit_2_in_both(scores, args_fn, stdin):
    js, py = run_both(args_fn(scores), stdin)
    assert js.returncode == py.returncode == 2, (js.stderr, py.stderr)
    assert js.stdout == py.stdout == ""
    assert js.stderr.startswith("eval-kit: ")
    assert py.stderr.startswith("eval-kit: ")
    # Messages are shared wording, except where each arg parser words its own.
    if args_fn(scores)[-1] != "--nope":
        assert js.stderr == py.stderr


def _raw(tmp_path: Path, name: str, data: bytes) -> str:
    path = tmp_path / name
    path.write_bytes(data)
    return str(path)


EDGE_CASES = {
    # Input files the parsers see differently unless the CLI pins it down.
    "invalid utf-8": lambda t: [
        "compare",
        "--baseline",
        _raw(t, "b.json", b"[1, 2, \xff]"),
        "--variant",
        _raw(t, "v.json", b"[1, 2]"),
        "--target",
        "1",
    ],
    "integer past float range": lambda t: [
        "compare",
        "--baseline",
        _raw(t, "b.json", b"[" + b"9" * 400 + b", 1, 2]"),
        "--variant",
        _raw(t, "v.json", b"[1, 2]"),
        "--target",
        "1",
    ],
    "huge scores": lambda t: [
        "compare",
        "--baseline",
        _raw(t, "b.json", b"[1e308, 1e308, 1e308]"),
        "--variant",
        _raw(t, "v.json", b"[1, 2, 3]"),
        "--target",
        "1",
    ],
    "NaN literal": lambda t: [
        "compare",
        "--baseline",
        _raw(t, "b.json", b"[NaN, 1, 2]"),
        "--variant",
        _raw(t, "v.json", b"[1, 2]"),
        "--target",
        "1",
    ],
    "prototype-named ids": lambda t: [
        "compare",
        "--baseline",
        _raw(t, "b.json", b'{"toString": 1, "a": 2, "b": 3}'),
        "--variant",
        _raw(t, "v.json", b'{"a": 2, "b": 4, "c": 5}'),
        "--target",
        "1",
    ],
    # Number grammar and formatting.
    "hex target": lambda t: ["power", "--std", "2", "--target", "0x10"],
    "underscore target": lambda t: ["power", "--std", "2", "--target", "1_000"],
    "full-width digit target": lambda t: ["power", "--std", "2", "--target", "\uff13"],
    "tiny target prints as JS does": lambda t: ["power", "--std", "0", "--target", "1e-8"],
    "small decimal target": lambda t: ["power", "--std", "0", "--target", "0.00001"],
    "exponent boundary": lambda t: ["power", "--std", "0", "--target", "0.000001"],
    "just under the boundary": lambda t: ["power", "--std", "0", "--target", "9.5e-7"],
    "huge target": lambda t: ["power", "--std", "0", "--target", "1e21"],
    "big integer target": lambda t: ["power", "--std", "0", "--target", "123456789012345680000"],
    # The sample-size search stays fast when n runs to the trillions.
    "search into the trillions": lambda t: ["power", "--std", "2.1", "--target", "0.00001"],
    "search past the exact limit": lambda t: ["power", "--std", "2.1", "--target", "1e-7"],
    "spread too large to size": lambda t: ["power", "--std", "1e155", "--target", "1e-155"],
    # Extreme spread-to-target ratios: JS said the target was too small, Python
    # crashed on subnormal spreads. The answer is the n, 2 or more.
    "spread under 1e-154 of the target": lambda t: ["power", "--std", "1e-160", "--target", "1"],
    "tiny spread, huge target": lambda t: ["power", "--std", "2e-300", "--target", "1e10"],
    "subnormal spread and target": lambda t: ["power", "--std", "5e-324", "--target", "5e-324"],
    "subnormal paired spread": lambda t: ["power", "--sd-diff", "5e-324", "--target", "1e-323"],
    "pilot spread near 1e-160": lambda t: [
        "power",
        "--baseline",
        _raw(t, "b.json", b"[0, 1e-160, 2e-160, 3e-160]"),
        "--target",
        "1",
    ],
    # Flags.
    "abbreviated flag": lambda t: ["power", "--std", "2", "--tar", "3"],
    "help": lambda t: ["--help"],
    "version": lambda t: ["--version"],
    "version wins over help": lambda t: ["--help", "--version"],
    "unknown flag beats help": lambda t: ["--nope", "--help"],
    "bundled short flags": lambda t: ["-hj"],
    "no command": lambda t: [],
    "flag missing its value": lambda t: ["power", "--target"],
    "value on a boolean flag": lambda t: ["power", "--json=1"],
    "extra positional": lambda t: ["compare", "extra"],
    "--std with --paired": lambda t: ["power", "--std", "2", "--target", "3", "--paired"],
    "negative target": lambda t: ["power", "--std", "2", "--target", "-1"],
    "negative std": lambda t: ["power", "--std", "-2", "--target", "1"],
    "negative fraction": lambda t: ["power", "--std", "2", "--target", "-.5"],
    # Command-line shapes where node:util parseArgs and argparse used to differ.
    "exponent-form negative value": lambda t: ["power", "--std", "2", "--target", "-1e5"],
    "trailing-dot negative value": lambda t: ["power", "--std", "-1.", "--target", "1"],
    "help after a negative value": lambda t: ["compare", "--std", "1e21", "-h", "--sd-diff", "-1e5"],
    "negative number as the command": lambda t: ["-5"],
    "-- ends the options": lambda t: ["compare", "--target", "1", "--", "x"],
    "positional after flags": lambda t: ["compare", "--json", "x"],
    "first error wins": lambda t: ["--foo", "--target"],
    # parseArgs names its own flags: -h, --help when one takes a value, and the
    # whole token when no = follows its first letter. Both used to differ.
    "value on --help": lambda t: ["power", "--help=1"],
    "empty flag name with a value": lambda t: ["power", "--=x"],
    "empty flag name": lambda t: ["power", "--="],
    "empty flag name, then flag=value": lambda t: ["power", "--=x=y"],
    "non-ASCII space in a number": lambda t: ["power", "--std", "2", "--target", "\u00a03"],
    # Inputs that used to hang, crash, or word things differently.
    "deep nesting": lambda t: [
        "compare",
        "--baseline",
        _raw(t, "b.json", b"[" * 100000),
        "--variant",
        _raw(t, "v.json", b"[1, 2]"),
        "--target",
        "1",
    ],
    "path through a file": lambda t: [
        "compare",
        "--baseline",
        _raw(t, "b.json", b"[1, 2]") + "/x",
        "--variant",
        _raw(t, "v.json", b"[1, 2]"),
        "--target",
        "1",
    ],
    "ids in JS key order": lambda t: [
        "compare",
        "--baseline",
        _raw(t, "b.json", b'{"b": 1, "a": 2, "2": 3, "1": 4}'),
        "--variant",
        _raw(t, "v.json", b'{"z": 1}'),
        "--target",
        "1",
    ],
    "lone surrogate id": lambda t: [
        "compare",
        "--baseline",
        _raw(t, "b.json", b'{"\\ud800": 1, "a": 2}'),
        "--variant",
        _raw(t, "v.json", b'{"a": 2, "b": 3}'),
        "--target",
        "1",
    ],
    "spreads near 1e-100": lambda t: [
        "compare",
        "--baseline",
        _raw(t, "b.json", b"[0, 1e-100, 3e-100]"),
        "--variant",
        _raw(t, "v.json", b"[0, 2e-100, 5e-100]"),
        "--target",
        "1e-100",
    ],
    "tiny target on compare": lambda t: [
        "compare",
        "--baseline",
        _raw(t, "b.json", b"[1, 2, 3]"),
        "--variant",
        _raw(t, "v.json", b"[2, 3, 5]"),
        "--target",
        "1e-300",
    ],
    "tiny target on power": lambda t: ["power", "--std", "1", "--target", "1e-300"],
    "near-constant baseline": lambda t: [
        "power",
        "--baseline",
        _raw(t, "b.json", b"[80, 80.00000000001, 80]"),
        "--target",
        "5",
    ],
    "near-constant paired pilot": lambda t: [
        "power",
        "--baseline",
        _raw(t, "b.json", b'{"a": 80, "b": 80.00000000001}'),
        "--variant",
        _raw(t, "v.json", b'{"a": 81, "b": 81}'),
        "--target",
        "5",
    ],
    # --json prints numbers as JS does: 3 not 3.0, 1e-7 not 1e-07.
    "power json": lambda t: ["power", "--std", "2.1", "--target", "3", "--json"],
    "power json, exponent target": lambda t: ["power", "--std", "2.1", "--target", "1e-7", "--json"],
    "power json, zero spread": lambda t: ["power", "--std", "0", "--target", "3", "--json"],
}


@pytest.mark.parametrize("args_fn", EDGE_CASES.values(), ids=EDGE_CASES.keys())
def test_cli_edge_cases_match_byte_for_byte(tmp_path, args_fn):
    """Everything a user can type or feed in, both CLIs answer the same:
    same exit code, same stdout, same stderr. No tracebacks."""
    js, py = run_both(args_fn(tmp_path))
    assert (js.returncode, js.stdout, js.stderr) == (py.returncode, py.stdout, py.stderr)
    assert js.returncode in (0, 2)
    assert "Traceback" not in py.stderr


def test_cli_unexpected_exception_is_one_line_and_exit_2_in_both(tmp_path):
    """An exception the CLIs do not expect is a bug, not bad input. Both must
    print the same one line and exit 2, not a stack trace with exit 1, which
    --gate reads as regressed. The fault is injected where output is written."""
    js_wrapper = tmp_path / "broken.mjs"
    js_wrapper.write_text(
        f"import {{ main }} from {json.dumps(JS_CLI.as_uri())};\n"
        "Buffer.from = () => { throw new Error('injected'); };\n"
        "process.exitCode = main(process.argv.slice(2));\n"
    )
    py_wrapper = tmp_path / "broken.py"
    py_wrapper.write_text(
        "import sys\n"
        "import eval_kit.cli as cli\n"
        "real = cli._say\n"
        "def broken(text, stream=None):\n"
        "    if stream is None:\n"
        "        raise RuntimeError('injected')\n"
        "    real(text, stream)\n"
        "cli._say = broken\n"
        "sys.exit(cli.main(sys.argv[1:]))\n"
    )
    base = _raw(tmp_path, "b.json", b"[80.1, 82.4, 79.0, 83.5]")
    var = _raw(tmp_path, "v.json", b"[83.9, 81.2, 86.0, 84.7]")
    expected = (
        "eval-kit: internal error, a bug in eval-kit and not in your input. "
        "Please report it: https://github.com/TracineHQ/eval-kit/issues\n"
    )
    for args in (
        ["power", "--std", "8", "--target", "5"],
        ["compare", "--baseline", base, "--variant", var, "--target", "2", "--gate"],
    ):
        js = _run(["node", str(js_wrapper)], args, None)
        py = _run([sys.executable, str(py_wrapper)], args, None)
        assert (js.returncode, js.stdout, js.stderr) == (py.returncode, py.stdout, py.stderr) == (2, "", expected)


# ---------------------------------------------------------------------------
# Failed writes
# ---------------------------------------------------------------------------

CLIS = {"js": ["node", str(JS_CLI)], "py": [sys.executable, "-m", "eval_kit"]}
GATE_LOW = [70.1, 71.4, 69.0, 72.5, 70.3, 71.1]
GATE_HIGH = [80.1, 81.4, 79.0, 82.5, 80.3, 81.1]
PRINTING = ["improved", "regressed", "cant_tell", "json", "power", "power json", "help", "version", "no command"]
DEV_FULL = pytest.param("/dev/full", marks=pytest.mark.skipif(not os.path.exists("/dev/full"), reason="no /dev/full"))
# Sinks that fail every write, and the reason both CLIs give for it.
FAILED_WRITE = {"read-only fd": "Bad file descriptor", "/dev/full": "No space left on device"}


def printing_command(scores: Any, name: str) -> tuple[list[str], int]:
    """argv for each command that prints to stdout, and its exit code when the
    write succeeds."""
    low, high = scores("low.json", GATE_LOW), scores("high.json", GATE_HIGH)
    flat, flat_up = scores("cb.json", [80, 85, 78, 90, 83]), scores("cv.json", [82, 88, 79, 93, 84])
    gate = ["--target", "3", "--gate"]
    return {
        "improved": (["compare", "--baseline", low, "--variant", high, *gate], 0),
        "regressed": (["compare", "--baseline", high, "--variant", low, *gate], 1),
        "cant_tell": (["compare", "--baseline", flat, "--variant", flat_up, *gate], 3),
        "json": (["compare", "--baseline", low, "--variant", high, *gate, "--json"], 0),
        "power": (["power", "--std", "8", "--target", "5"], 0),
        "power json": (["power", "--std", "8", "--target", "5", "--json"], 0),
        "help": (["--help"], 0),
        "version": (["--version"], 0),
        "no command": ([], 2),  # prints the help
    }[name]


@contextlib.contextmanager
def failing_fd(sink: str, tmp_path: Path) -> Iterator[int]:
    """A file descriptor that every write fails on: EBADF, EPIPE or ENOSPC."""
    if sink == "read-only fd":
        path = tmp_path / "read-only"
        path.write_bytes(b"")
        fd = os.open(path, os.O_RDONLY)  # EBADF
    elif sink == "closed pipe":
        read, fd = os.pipe()
        os.close(read)  # the reader left: EPIPE
    else:
        fd = os.open(sink, os.O_WRONLY)  # /dev/full: ENOSPC
    try:
        yield fd
    finally:
        os.close(fd)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file descriptors")
@pytest.mark.parametrize("sink", ["read-only fd", DEV_FULL])
@pytest.mark.parametrize("command", PRINTING)
def test_cli_exits_2_when_stdout_cannot_be_written(scores, tmp_path: Path, command: str, sink: str) -> None:
    """A write to stdout that fails (a full disk, a read-only fd) exits 2 in
    both CLIs, whatever the verdict, with one line naming the reason. Both used
    to drop the output and keep the verdict's code, so --gate passed while the
    file meant to hold the output stayed empty."""
    argv, _ = printing_command(scores, command)
    expected = (2, f"eval-kit: cannot write stdout: {FAILED_WRITE[sink]}\n".encode())
    for cmd in CLIS.values():
        with failing_fd(sink, tmp_path) as fd:
            r = subprocess.run(cmd + argv, stdout=fd, stderr=subprocess.PIPE, cwd=REPO, timeout=60)
        assert (r.returncode, r.stderr) == expected, cmd


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX pipes")
@pytest.mark.parametrize("command", PRINTING)
def test_cli_keeps_the_verdict_code_when_the_reader_leaves(scores, tmp_path: Path, command: str) -> None:
    """A reader that left before reading (eval-kit ... | head, EPIPE) is not a
    failed write: both CLIs drop the rest, print nothing and keep the verdict's
    code, as 0.3.0 did. The code is the gate's answer, and the caller gets it."""
    argv, code = printing_command(scores, command)
    for cmd in CLIS.values():
        with failing_fd("closed pipe", tmp_path) as fd:
            r = subprocess.run(cmd + argv, stdout=fd, stderr=subprocess.PIPE, cwd=REPO, timeout=60)
        assert (r.returncode, r.stderr) == (code, b""), cmd


def limit_file_size() -> None:
    """Cap files at 100 bytes. Ignoring SIGXFSZ makes the write past the cap
    fail with EFBIG instead of killing the process; exec keeps the ignore."""
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (100, 100))


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX resource limits")
@pytest.mark.parametrize("command", ["improved", "json", "power json", "help"])
def test_cli_exits_2_when_stdout_takes_only_part_of_the_output(scores, tmp_path: Path, command: str) -> None:
    """A file that takes only part of the output, as a disk that fills
    mid-write does (here a 100-byte file size limit), gets a short write and
    then a failed one. Both CLIs exit 2 with the reason, and the file holds the
    first 100 bytes. Both exited 0 with those 100 bytes: the JS CLI never saw
    the short write, since Node's file stdout ignores the count."""
    argv, _ = printing_command(scores, command)
    whole = subprocess.run(CLIS["js"] + argv, capture_output=True, cwd=REPO, timeout=60).stdout
    assert len(whole) > 100
    out = tmp_path / "out"
    for cmd in CLIS.values():
        with out.open("wb") as sink:
            r = subprocess.run(
                cmd + argv, stdout=sink, stderr=subprocess.PIPE, preexec_fn=limit_file_size, cwd=REPO, timeout=60
            )
        reason = b"eval-kit: cannot write stdout: File too large\n"
        assert (r.returncode, r.stderr, out.read_bytes()) == (2, reason, whole[:100]), cmd


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file descriptors")
@pytest.mark.parametrize("sink", ["read-only fd", "closed pipe", DEV_FULL])
def test_cli_exits_2_when_stderr_cannot_be_written(tmp_path: Path, sink: str) -> None:
    """Only errors, which exit 2, write to stderr. When stderr fails too, the
    message is dropped, as there is nowhere left to report it: the code stays
    2 and stdout stays empty. With both streams on the sink, --version exits 2,
    or 0 on a closed pipe, whose reader leaving keeps the code."""
    both_code = 0 if sink == "closed pipe" else 2
    for cmd in CLIS.values():
        with failing_fd(sink, tmp_path) as fd:
            usage = subprocess.run(cmd + ["compare", "--nope"], stdout=subprocess.PIPE, stderr=fd, cwd=REPO, timeout=60)
            both = subprocess.run(cmd + ["--version"], stdout=fd, stderr=fd, cwd=REPO, timeout=60)
        assert (usage.returncode, usage.stdout, both.returncode) == (2, b"", both_code), cmd


@pytest.mark.parametrize(
    ("number", "reason"),
    [
        (errno.EDQUOT, "Disk quota exceeded"),
        (errno.EINVAL, f"errno {errno.EINVAL}"),
        (4242, "errno 4242"),
        (errno.EPIPE, None),
    ],
    ids=["EDQUOT", "EINVAL", "unnamed", "EPIPE"],
)
def test_cli_gives_the_same_reason_for_any_errno(tmp_path: Path, number: int, reason: str | None) -> None:
    """The reason comes from one table, found by errno number, or is the bare
    number. libuv calls EDQUOT, and every errno it does not know, UNKNOWN,
    where Python has a name, so a lookup by name split the two CLIs. EPIPE
    keeps the verdict's code and prints nothing. The failure is injected into
    the first write to stdout."""
    js_wrapper = tmp_path / "fail.mjs"
    js_wrapper.write_text(
        "import fs from 'node:fs';\n"
        "import { syncBuiltinESMExports } from 'node:module';\n"
        "import { getSystemErrorMap } from 'node:util';\n"
        f"const errno = -{number};\n"
        "const code = getSystemErrorMap().get(errno)?.[0] ?? 'UNKNOWN';\n"
        "fs.writeSync = () => { throw Object.assign(new Error('injected'), { code, errno }); };\n"
        "syncBuiltinESMExports();\n"
        f"const {{ main }} = await import({json.dumps(JS_CLI.as_uri())});\n"
        "process.exitCode = main(process.argv.slice(2));\n"
    )
    py_wrapper = tmp_path / "fail.py"
    py_wrapper.write_text(
        "import io, os, sys\n"
        "import eval_kit.cli as cli\n"
        "class Failing(io.FileIO):\n"
        "    failed = False\n"
        "    def write(self, data):\n"
        "        if not Failing.failed:  # later writes go to /dev/null, where the CLI points fd 1\n"
        "            Failing.failed = True\n"
        f"            raise OSError({number}, 'injected')\n"
        "        return super().write(data)\n"
        "sys.stdout = io.TextIOWrapper(io.BufferedWriter(Failing(os.dup(1), 'w')))\n"
        "sys.exit(cli.main(sys.argv[1:]))\n"
    )
    expected = (0, "", "") if reason is None else (2, "", f"eval-kit: cannot write stdout: {reason}\n")
    js = _run(["node", str(js_wrapper)], ["--version"], None)
    py = _run([sys.executable, str(py_wrapper)], ["--version"], None)
    assert (js.returncode, js.stdout, js.stderr) == (py.returncode, py.stdout, py.stderr) == expected


def _through_a_full_pipe(cmd: list[str], argv: list[str], room: int, stream: str) -> tuple[int, bytes, bytes]:
    """Run cmd with `stream` (stdout or stderr) on an O_NONBLOCK pipe that has
    `room` bytes free, and the other stream on a plain pipe. Drain it once the
    CLI has had time to write into it, or has exited. Returns the exit code,
    what reached the full pipe, and the other stream."""
    r, w = os.pipe()
    os.set_blocking(w, False)
    filler = 0
    for size in (1024, 1):
        try:
            while True:
                filler += os.write(w, b"x" * size)
        except BlockingIOError:
            pass
    filler -= len(os.read(r, room))
    pipes: dict[str, Any] = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE, stream: w}
    # Without PYTHONUNBUFFERED, so the buffered case stays buffered; the other gets -u.
    env = {k: v for k, v in os.environ.items() if k != "PYTHONUNBUFFERED"}
    proc = subprocess.Popen(cmd + argv, cwd=REPO, env=env, **pipes)
    os.close(w)
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=1.5)  # a CLI that drops its output exits before the drain
    out = bytearray()
    watchdog = threading.Timer(60, proc.kill)
    watchdog.start()
    try:
        while chunk := os.read(r, 65536):
            out.extend(chunk)
        stdout, stderr = proc.communicate()
    finally:
        watchdog.cancel()
        os.close(r)
    assert out[:filler] == b"x" * filler
    return proc.returncode, bytes(out[filler:]), stderr if stream == "stdout" else stdout


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX pipes")
@pytest.mark.parametrize("unbuffered", [False, True], ids=["buffered", "unbuffered"])
@pytest.mark.parametrize("output", ["text", "json", "help", "usage error", "long usage error"])
def test_cli_waits_out_a_full_non_blocking_pipe(scores, output, unbuffered):
    """A full pipe that something sharing it left O_NONBLOCK fails a write with
    EAGAIN. That is not a failed write: both CLIs wait for the reader and print
    every byte, on stdout and on stderr. Python dropped the output, or all of it
    past the room left. Under -u (or PYTHONUNBUFFERED) its stream writes to the
    fd directly and returns a short count instead of raising, and it still did.
    The long usage error is larger than the pipe, so the buffered write itself
    raises BlockingIOError, not only the flush."""
    compare = ["compare", "--baseline", scores("b.json", [80] * 5), "--variant", scores("v.json", [85] * 5)]
    compare += ["--target", "3", "--gate"]
    argv, code, stream = {
        "text": (compare, 3, "stdout"),
        "json": ([*compare, "--json"], 3, "stdout"),
        "help": (["--help"], 0, "stdout"),
        "usage error": (["compare", "--nope"], 2, "stderr"),
        "long usage error": (["compare", "--" + "x" * 100000], 2, "stderr"),
    }[output]
    expected = subprocess.run(["node", str(JS_CLI), *argv], capture_output=True, cwd=REPO, timeout=60)
    want, other = (expected.stdout, expected.stderr) if stream == "stdout" else (expected.stderr, expected.stdout)
    assert expected.returncode == code and want and not other
    python = [sys.executable, *(["-u"] if unbuffered else []), "-m", "eval_kit"]
    runs = [(cmd, room) for room in (0, 1024) for cmd in (["node", str(JS_CLI)], python)]
    with ThreadPoolExecutor(len(runs)) as pool:
        results = list(pool.map(lambda run: _through_a_full_pipe(run[0], argv, run[1], stream), runs))
    for run, result in zip(runs, results, strict=True):
        assert result == (code, want, other), run


def test_importing_the_js_cli_does_not_run_it():
    """main() is exported for reuse; importing the module must not parse
    process.argv or set an exit code."""
    probe = f"import({json.dumps(JS_CLI.as_uri())}).then((m) => console.log(typeof m.main, process.exitCode))"
    out = subprocess.run(["node", "-e", probe], capture_output=True, text=True, timeout=60)
    assert (out.returncode, out.stdout, out.stderr) == (0, "function undefined\n", "")


def test_cli_random_command_lines_match(tmp_path):
    """Seeded fuzz: random command lines built from every flag, value shape,
    and score file kind. Both CLIs must answer each one identically."""
    files = {
        "A": [80.1, 82.4, 79.0, 83.5, 81.2],
        "B": [83.9, 81.2, 86.0, 84.7, 85.1],
        "O1": {"q1": 0.8, "q2": 0.6, "q3": 0.9, "2": 0.7, "1": 0.5},
        "O2": {"q1": 0.85, "q2": 0.62, "q3": 0.95, "2": 0.71, "1": 0.55},
        "F": [5, 5, 5],
        "BAD": "nope",
        "ONE": [3],
    }
    paths = {
        k: _raw(tmp_path, f"{k}.json", (v if isinstance(v, str) else json.dumps(v)).encode()) for k, v in files.items()
    }
    vocab = [
        "compare",
        "power",
        "--baseline",
        "--variant",
        "--target",
        "--std",
        "--sd-diff",
        "--paired",
        "--lower-is-better",
        "--json",
        "--gate",
        "--help",
        "-h",
        "-hj",
        "--version",
        "--",
        "-",
        "-1",
        "-1e5",
        "3",
        "0",
        "1e-7",
        "0.5",
        "x",
        "--nope",
        "--target=2",
        "--json=1",
        "--tar",
        "-5",
        "1e21",
        ".5",
        "2.",
        "+3",
        *files,
    ]
    rng = random.Random(20260930)
    cases = []
    for _ in range(150):
        tokens = [rng.choice(vocab) for _ in range(rng.randint(1, 8))]
        if rng.random() < 0.6:
            tokens = [
                "compare",
                "--baseline",
                rng.choice(["A", "O1", "F", "ONE", "BAD"]),
                "--variant",
                rng.choice(["B", "O2", "F", "A"]),
                "--target",
                rng.choice(["3", "0.05", "-1", "x", "1e-7"]),
                *tokens[:3],
            ]
        cases.append([paths.get(t, t) for t in tokens])

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda argv: (argv, *run_both(argv, "[1, 2, 3]")), cases))
    mismatched = [
        argv
        for argv, js, py in results
        if (js.returncode, js.stdout, js.stderr) != (py.returncode, py.stdout, py.stderr)
    ]
    assert not mismatched, mismatched[:3]
    assert all("Traceback" not in py.stderr for _, _, py in results)
