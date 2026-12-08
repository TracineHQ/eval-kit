"""eval-kit CLI. Thin wrapper over eval_kit.stats: read scores, call
verdict() or the power functions, print. The JS CLI (js/cli.mjs) prints
the same text and JSON; cross-validation holds them to it.

Copyright 2026 TracineHQ
Licensed under the Apache License, Version 2.0.
"""

from __future__ import annotations

import errno
import json
import os
import re
import select
import sys
import warnings
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from decimal import ROUND_HALF_UP, Decimal, localcontext
from math import isfinite, sqrt
from typing import TYPE_CHECKING, Any, BinaryIO, NoReturn

from eval_kit import __version__

if TYPE_CHECKING:
    from eval_kit.stats import VerdictResult

# Exit codes. Outcome codes apply only with --gate, so plain analysis
# never fails a build.
EXIT_OK = 0
EXIT_REGRESSED = 1
EXIT_USAGE = 2
EXIT_CANT_TELL = 3

HELP = f"""eval-kit {__version__}: did the eval get better, or is that noise?

Examples:
  eval-kit compare --baseline base.json --variant new.json --target 3
  eval-kit compare --baseline base.json --variant new.json --target 3 --gate
  jq '[.runs[].score]' results.json | eval-kit compare --baseline base.json --variant - --target 3
  eval-kit power --baseline pilot.json --target 3
  eval-kit power --std 2.1 --target 3

compare   Test a variant against a baseline and give a verdict:
          improved, regressed, no_change, or cant_tell.
power     How many runs per arm (or items, when paired) to detect --target.
          Sizes from --std, --sd-diff, or pilot scores. A --baseline array
          alone uses its std. With --variant too, power reads the design the
          way compare does: independent runs use the pooled std of both arms,
          sqrt((sd1^2 + sd2^2) / 2); paired items use the std of their
          differences. A spread of 0 warns: the n is the minimum, not a plan.

Input files are JSON. An array of numbers is one score per run, compared
with Welch's t-test. An object of {{"item id": score}} pairs items across the
two files by id and uses the paired t-test. --paired pairs two arrays by index.
Use - to read one of the files from stdin.

Options:
  --baseline FILE     Baseline scores
  --variant FILE      Variant scores (compare; two-arm power pilot)
  --target N          Smallest shift worth acting on, in score units. Required.
                      Pick it before looking at results.
  --paired            Pair arrays by index (objects always pair by id)
  --lower-is-better   Lower scores are better (latency, error rate); no effect on power
  --std N             power: baseline standard deviation, instead of --baseline
  --sd-diff N         power --paired: std of per-item differences
  --json              Machine-readable output
  --gate              compare: exit 1 on regressed; 3 on cant_tell, or when
                      one arm is constant (a ceiling or a broken harness)
  -h, --help          Show this help
  --version           Show the version

Exit codes: 0 ok, 1 regressed (--gate), 2 usage, input, output or
internal error, 3 cant_tell or a constant arm (--gate).
"""

# verdict() field names in the JSON contract shared with the JS CLI.
JSON_KEYS = {
    "lower_is_better": "lowerIsBetter",
    "ci_lo": "ciLo",
    "ci_hi": "ciHi",
    "effect_name": "effectName",
    "n_baseline": "nBaseline",
    "n_variant": "nVariant",
    "constant_arm": "constantArm",
}


class UsageError(Exception):
    pass


def _load_stats() -> None:
    """Import the statistics module, which loads numpy and scipy, when a command first needs it.

    A broken numpy or scipy install is the environment, not a bug here, so name what
    failed instead of printing the internal-error line.
    """
    try:
        import eval_kit.stats  # noqa: F401
    except Exception as err:
        raise UsageError(
            f"cannot load numpy and scipy ({type(err).__name__}: {err}); reinstall tracine-eval-kit"
        ) from None


# Any other exception is a bug here, not in the input. Exit 2 with one line
# rather than a traceback and exit 1, which --gate reads as regressed. Same
# text as the JS CLI.
_INTERNAL_ERROR = (
    "eval-kit: internal error, a bug in eval-kit and not in your input. "
    "Please report it: https://github.com/TracineHQ/eval-kit/issues"
)


# Pass/fail scores (every value 0 or 1) are refused: the t-tests misstate p
# on them. Same text as the JS CLI.
_BINARY_COMPARE = (
    "every score in both arms is 0 or 1 (pass/fail). The t-tests here misstate p on pass/fail data, "
    "so compare refuses it; use an exact binomial or Bayesian method instead."
)
_BINARY_POWER = (
    "every pilot score is 0 or 1 (pass/fail). The t-tests here misstate p on pass/fail data, "
    "so power refuses it; use an exact binomial or Bayesian method instead."
)


def _all_pass_fail(*arms: Sequence[float]) -> bool:
    return all(x == 0.0 or x == 1.0 for arm in arms for x in arm)


MAX_SAFE_INTEGER = 2**53 - 1  # JS Number.MAX_SAFE_INTEGER
MAX_DEPTH = 64

# Score files are small. Reading stops past this, so /dev/zero or a runaway pipe
# cannot grow memory without bound. Same limit and text as the JS CLI.
MAX_INPUT = 64 * 1024 * 1024
_TOO_BIG = "is over 64 MiB, too big for a score file"


_STDOUT: Any = object()

# OS wording for the failed writes, keyed by errno name, so both CLIs say the
# same thing.
_WRITE_ERRORS = {
    "ENOSPC": "No space left on device",
    "EPIPE": "Broken pipe",
    "EBADF": "Bad file descriptor",
    "EIO": "Input/output error",
    "EFBIG": "File too large",
    "EDQUOT": "Disk quota exceeded",
}


def _write_reason(err: OSError) -> str:
    """Why a write failed: the wording in _WRITE_ERRORS, found by errno
    number, or else the bare number. Same rule as the JS CLI's writeReason,
    whose libuv has no name for some errnos, so both print the same line."""
    for name, reason in _WRITE_ERRORS.items():
        if getattr(errno, name, None) == err.errno:
            return reason
    return f"errno {err.errno}"


class OutputError(Exception):
    """stdout refused the output, so the file meant to hold it is empty or
    cut short. A gate must not pass then, so this exits 2, like any error that
    leaves no verdict."""


def _say(text: str, stream: Any = _STDOUT) -> None:
    """Write text and a newline as UTF-8 with a \\n line end, as Node does,
    whatever the stream encoding or platform. Lone surrogates (from JSON like
    "\\ud800") come out as U+FFFD, as Node writes them, instead of raising or
    escaping. A write to stdout that fails (a full disk, a read-only fd)
    raises OutputError. A reader that left (EPIPE, as with | head) drops the
    text and keeps the verdict's code: the gate's answer is the code, and the
    caller still gets it. A write to stderr that fails drops the text: there
    is nowhere left to report it, and only errors, which exit 2, go there. A
    stream closed at startup (>&-) drops it too, as Node writes it to
    /dev/null. A full non-blocking pipe is waited out, as Node does, not
    dropped."""
    out = sys.stdout if stream is _STDOUT else stream
    if out is None:  # the fd was closed at startup (2>&-); Node writes to /dev/null
        return
    clean = text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    buffer = getattr(out, "buffer", None)
    if buffer is None:
        print(clean, file=out)
        return
    # On a full pipe that something sharing it left O_NONBLOCK, a write cannot
    # complete (EAGAIN). That is not a failed write: wait for room and send the
    # rest, as libuv does for Node. A BufferedWriter raises BlockingIOError; the
    # raw FileIO that -u and PYTHONUNBUFFERED give returns None or a short count.
    # Never clear O_NONBLOCK instead: the flag is shared with the parent and
    # every other process on the pipe.
    try:
        _until_sent(out, out.flush)
        data = memoryview((clean + "\n").encode("utf-8"))
        while data:
            try:
                sent = buffer.write(data)
            except BlockingIOError as err:
                sent = err.characters_written
            data = data[sent or 0 :]
            if data:
                _wait_for_room(out)
        _until_sent(out, buffer.flush)
    except OSError as err:
        # Point the fd at /dev/null so the flush at exit cannot fail again with
        # exit 120 and a second message.
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, out.fileno())
        os.close(devnull)
        if stream is _STDOUT and err.errno != errno.EPIPE:
            raise OutputError(f"cannot write stdout: {_write_reason(err)}") from None


def _wait_for_room(out: Any) -> None:
    """Block until out's fd, a full non-blocking pipe, can take more bytes."""
    select.select([], [out.fileno()], [])


def _until_sent(out: Any, flush: Callable[[], object]) -> None:
    """Call flush, waiting for room whenever a full non-blocking pipe refuses it."""
    while True:
        try:
            flush()
            return
        except BlockingIOError:
            _wait_for_room(out)


def _quote_id(item_id: str) -> str:
    """An id as messages print it: quoted, with backslash, quote and C0/C1
    control characters escaped, so an id cannot forge a line or reach the
    terminal as an escape sequence. Same rule as the JS CLI's quoteId."""
    out = []
    for ch in item_id:
        code = ord(ch)
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif code <= 0x1F or 0x7F <= code <= 0x9F:
            out.append(f"\\u{code:04x}")
        else:
            out.append(ch)
    return '"' + "".join(out) + '"'


def _check_depth(text: str, name: str) -> None:
    """Refuse deep nesting before parsing, identically in both CLIs (Python's
    json recurses and would crash; Node's would parse). Score files are flat."""
    depth, in_string, escaped = 0, False, False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in "[{":
            depth += 1
            if depth > MAX_DEPTH:
                raise UsageError(f"{name} is nested too deeply to be a score file")
        elif ch in "]}":
            depth -= 1


def _js_key_order(data: dict[str, Any]) -> dict[str, Any]:
    """Keys in the order JS objects keep them: array-index keys ("0", "12")
    ascending first, then the rest in file order. Pairing and messages then
    see items in the same order in both CLIs."""

    def is_index(key: str) -> bool:
        return (
            len(key) <= 10
            and key.isdigit()
            and key.isascii()
            and (key == "0" or key[0] != "0")
            and int(key) < 2**32 - 1
        )

    indexed = sorted((k for k in data if is_index(k)), key=int)
    return {**{k: data[k] for k in indexed}, **{k: v for k, v in data.items() if not is_index(k)}}


class _JsonObject(dict[str, Any]):
    """A parsed JSON object that remembers its first repeated key. json.loads
    keeps only the last value of a repeated key, so _read_scores checks it."""

    repeated: str | None = None


def _json_object(pairs: list[tuple[str, Any]]) -> _JsonObject:
    obj = _JsonObject()
    for key, value in pairs:
        if obj.repeated is None and key in obj:
            obj.repeated = key  # the first key whose second occurrence comes first
        obj[key] = value
    return obj


def _reject_constant(name: str) -> NoReturn:
    # NaN and Infinity are not JSON; json.loads accepts them by default.
    raise ValueError(name)


def _as_float(v: Any) -> float | None:
    """A JSON number as JS reads it: finite float, or None.

    _read_scores parses every JSON number as a float (parse_int=float).
    """
    return v if isinstance(v, float) and isfinite(v) else None


def _read_to_eof(source: BinaryIO, name: str) -> bytes:
    """Read to EOF, or refuse past MAX_INPUT bytes. A non-blocking source with
    nothing ready yet returns None; stop there with EAGAIN, as Node's readSync does."""
    chunks = bytearray()
    while True:
        # Never more than MAX_INPUT + 1 bytes in all: one past the limit is enough to refuse.
        chunk = source.read(min(65536, MAX_INPUT + 1 - len(chunks)))
        if chunk is None:
            raise UsageError(f"cannot read {name}: EAGAIN")
        if not chunk:
            return bytes(chunks)
        chunks.extend(chunk)
        if len(chunks) > MAX_INPUT:
            raise UsageError(f"{name} {_TOO_BIG}")


def _read_scores(path: str) -> dict[str, Any]:
    name = "stdin" if path == "-" else path
    try:
        if path != "-":
            # Keep the literal path: pathlib removes a trailing / or /.
            with open(path, "rb") as source:
                raw = _read_to_eof(source, name)
        else:
            # A closed fd 0 leaves sys.stdin as None; Node reopens it on /dev/null.
            raw = _read_to_eof(sys.stdin.buffer, name) if sys.stdin is not None else b""
    except OSError as err:
        raise UsageError(f"cannot read {name}: {err.strerror}") from None
    # Invalid UTF-8 decodes to U+FFFD, and a BOM stays, as in the JS CLI.
    text = raw.decode("utf-8", errors="replace")
    _check_depth(text, name)
    try:
        # Integers parse as floats, as JS reads them: one too long for a float
        # is inf and gets the shape error below, not CPython's int-digit limit.
        data = json.loads(text, parse_constant=_reject_constant, parse_int=float, object_pairs_hook=_json_object)
    except ValueError:
        raise UsageError(f"{name} is not valid JSON") from None
    # Only the top-level object holds item ids; a nested one fails the shape check.
    if isinstance(data, _JsonObject) and data.repeated is not None:
        repeated = _quote_id(data.repeated)
        raise UsageError(
            f"{name} repeats item id {repeated}; give each item one score "
            "(average repeated calls first; not for pass/fail calls)"
        )
    if isinstance(data, dict):
        data = _js_key_order(data)
    raw_values = list(data.values()) if isinstance(data, dict) else data
    parsed = [_as_float(v) for v in raw_values] if isinstance(raw_values, list) else [None]
    values = [v for v in parsed if v is not None]
    if len(values) != len(parsed):
        raise UsageError(f'{name} must be a JSON array of numbers or an object of {{"item id": number}}')
    # Past 1e15, sums and toFixed lose the digits the report prints.
    if any(abs(v) >= 1e15 for v in values):
        raise UsageError(f"{name} has a score of 1e15 or more; rescale the scores")
    if isinstance(data, dict):
        return {"values": values, "ids": list(data.keys()), "by_id": dict(zip(data.keys(), values, strict=True))}
    return {"values": values}


def _align(base: dict[str, Any], vari: dict[str, Any], paired_flag: bool) -> tuple[list[float], list[float], bool]:
    """Objects pair by id; arrays pass through."""
    if "ids" in base or "ids" in vari:
        if "ids" not in base or "ids" not in vari:
            raise UsageError("both files must be arrays, or both objects keyed by item id")
        missing = [i for i in base["ids"] if i not in vari["by_id"]]
        extra = [i for i in vari["ids"] if i not in base["by_id"]]
        if missing or extra:

            def show(ids: list[str]) -> str:
                return ", ".join(_quote_id(i) for i in ids[:5]) + (", ..." if len(ids) > 5 else "")

            parts = []
            if missing:
                parts.append(f"missing from variant: {show(missing)}")
            if extra:
                parts.append(f"missing from baseline: {show(extra)}")
            raise UsageError("; ".join(parts))
        return base["values"], [vari["by_id"][i] for i in base["ids"]], True
    if paired_flag and len(base["values"]) != len(vari["values"]):
        raise UsageError(
            f"--paired needs equal lengths (baseline {len(base['values'])}, variant {len(vari['values'])})"
        )
    return base["values"], vari["values"], paired_flag


# Plain decimal or exponent notation only, the same grammar as the JS CLI
# (no underscores, non-ASCII digits, or inf).
NUMBER = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?", re.ASCII)


def _number(raw: str | None) -> float:
    if raw is None or not NUMBER.fullmatch(raw):
        return float("nan")
    return float(raw)


def _parse_target(raw: str | None) -> float:
    if raw is None:
        raise UsageError("--target is required: the smallest shift worth acting on")
    target = _number(raw)
    if not (isfinite(target) and target > 0):
        raise UsageError("--target must be a positive number")
    return target


def _parse_non_negative(raw: str, name: str) -> float:
    value = _number(raw)
    if not (isfinite(value) and value >= 0):
        raise UsageError(f"{name} must be a non-negative number")
    return value


def _to_fixed(x: float, digits: int) -> str:
    """Number.prototype.toFixed: exact binary value, ties away from zero, and
    from 1e21 the exponent form Number#toString prints. Below 1e21 a double
    has at most 21 integer digits; 400 digits of precision quantizes any of
    them without raising."""
    if abs(x) >= 1e21:
        return _num(x)
    with localcontext() as ctx:
        ctx.prec = 400
        q = Decimal(x).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    return f"{q:f}"


# Fixed-point formatting shared with the JS CLI. The bindings agree to
# ~1e-15, which can straddle a display rounding boundary, so settle the value
# at 9 decimals first. Ties away from zero, no negative zero.
def _fixed(x: float, digits: int) -> str:
    return _to_fixed(float(_to_fixed(x, 9)) + 0.0, digits)


def _spread_text(x: float) -> str:
    """Show two significant digits if fixed-point text would hide a spread."""
    ordinary = _fixed(x, 2)
    if x == 0 or ordinary != "0.00":
        return ordinary
    # Exact digits, as toExponential uses. No double under 0.005 sits on a
    # two-digit tie, so the rounding mode never matters here.
    return format(Decimal(x), ".1e")


def _signed(x: float, digits: int) -> str:
    return ("+" if x + 0.0 >= 0 else "") + _fixed(x, digits)


def _p_text(p: float) -> str:
    return "< 0.001" if p < 0.001 else _fixed(p, 3)


def _num(x: float) -> str:
    """A number as JS's Number#toString prints it: shortest round-trip digits,
    plain decimal for 1e-6 <= |x| < 1e21, exponent form (1e-7, 1e+21) outside."""
    x = float(x)
    if x == 0:
        return "0"
    if 1e-6 <= abs(x) < 1e21:
        text = f"{Decimal(repr(x)):f}"
        return text.rstrip("0").rstrip(".") if "." in text else text
    mantissa, exponent = repr(x).split("e")
    mantissa = mantissa[:-2] if mantissa.endswith(".0") else mantissa
    return f"{mantissa}e{int(exponent):+d}"


def _compare_text(v: VerdictResult, mean_a: float, mean_b: float) -> str:
    unit = "items" if v.design == "paired" else "runs per arm"
    design = "paired t-test, same items in both arms" if v.design == "paired" else "Welch's t-test, independent runs"
    target = _num(v.target)
    # verdict() gives None for what the data cannot define. zero_spread: no
    # spread to estimate a CI, p, or effect size from, so all four are None. A
    # constant baseline: Glass's delta has no scale, so effect alone is None.
    if v.reason == "zero_spread":
        effect = f"undefined (no spread in {'the item differences' if v.design == 'paired' else 'either arm'})"
    elif v.effect is None:
        effect = "off-scale (the baseline has no spread)"
    else:
        effect = _fixed(v.effect, 2)
    if v.ci_lo is None or v.ci_hi is None:
        ci = "undefined"
    else:
        ci = f"[{_signed(v.ci_lo, 2)}, {_signed(v.ci_hi, 2)}]"
    p = "undefined" if v.p is None else _p_text(v.p)
    lines = [
        f"eval-kit compare: {design}",
        f"  baseline  n={v.n_baseline}  mean {_fixed(mean_a, 2)}",
        f"  variant   n={v.n_variant}  mean {_fixed(mean_b, 2)}",
        f"  shift     {_signed(v.shift, 2)}  95% CI {ci}",
        f"  p         {p}",
        f"  {v.effect_name.ljust(8)}  {effect}",
        f"  spread    {_spread_text(v.spread)} ({'sd of differences' if v.design == 'paired' else 'pooled std'})",
        f"  target    {target} ({'lower' if v.lower_is_better else 'higher'} is better)",
        "",
    ]
    size = _fixed(abs(v.shift), 2)
    if v.verdict in ("improved", "regressed"):
        direction = "higher" if v.shift > 0 else "lower"
        lines.append(f"{v.verdict.upper()}. The variant scores {direction} by {size}, p {p}.")
        if abs(v.shift) < v.target:
            lines.append(f"The estimate is below the {target}-point target, but the 95% CI reaches it.")
    elif v.reason == "below_target":
        lines.append(f"NO CHANGE at this target. The shift is real (p {p}), but the 95% CI rules out a shift")
        lines.append(f"of {target} or more in either direction.")
    elif v.verdict == "no_change":
        lines.append(f"NO CHANGE. The 95% CI rules out a shift of {target} or more in either direction.")
    elif v.reason == "zero_spread":
        what = (
            "Every item moved by exactly the same amount"
            if v.design == "paired"
            else "Every run in both arms scored the same"
        )
        lines.append(f"CAN'T TELL. {what}. That is usually a broken harness; check it before reading anything.")
    else:
        lines.append(f"CAN'T TELL YET. The 95% CI includes both no change and a {target}-point shift.")
        have = v.n_baseline if v.design == "paired" else min(v.n_baseline, v.n_variant)
        assert v.needed is not None
        needed = _num(float(v.needed))
        lines.append(
            f"Resolving it takes {needed} {unit} at the spread seen so far; you have {have}."
            if v.needed > have
            else f"The CI is still too wide at this spread; add {'items' if unit == 'items' else 'runs to both arms'}."
        )
    if v.constant_arm is not None:
        mean = mean_a if v.constant_arm == "baseline" else mean_b
        unit_name = "item" if v.design == "paired" else "run"
        lines.append(
            f"Every {v.constant_arm} {unit_name} scored the same ({_fixed(mean, 2)}). "
            "That is a ceiling or a broken harness;"
        )
        lines.append("check which before trusting this verdict.")
    return "\n".join(lines)


def _json(obj: dict[str, Any]) -> str:
    """JSON.stringify(obj, null, 2) for a flat object: numbers as JS prints
    them (3, not 3.0; 1e-7, not 1e-07). Only computed floats can differ from
    the JS output, in their last digits."""

    def value(x: Any) -> str:
        if x is None or isinstance(x, (bool, str)):
            return json.dumps(x)
        return _num(x) if isfinite(x) else "null"

    body = ",\n".join(f"  {json.dumps(k)}: {value(x)}" for k, x in obj.items())
    return "{\n" + body + "\n}"


def _verdict_json(v: VerdictResult) -> dict[str, Any]:
    return {JSON_KEYS.get(k, k): val for k, val in asdict(v).items()}


def _check_one_stdin(args: Args) -> None:
    """stdin can feed one arm, not both."""
    if args.baseline == "-" and args.variant == "-":
        raise UsageError("only one of --baseline and --variant can be -")


def _run_compare(args: Args) -> int:
    if args.std is not None or args.sd_diff is not None:
        raise UsageError("compare reads the spread from the scores; --std and --sd-diff are for power")
    if not args.baseline or not args.variant:
        raise UsageError("compare needs --baseline and --variant")
    _check_one_stdin(args)
    target = _parse_target(args.target)
    a, b, paired = _align(_read_scores(args.baseline), _read_scores(args.variant), args.paired)
    if len(a) < 2 or len(b) < 2:
        raise UsageError("each arm needs at least 2 scores")
    if _all_pass_fail(a, b):
        raise UsageError(_BINARY_COMPARE)

    _load_stats()
    from eval_kit.stats import descriptive_stats, verdict

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        v = verdict(a, b, target, paired=paired, lower_is_better=args.lower_is_better)
        sa, sb = descriptive_stats(a), descriptive_stats(b)
    if v is None or sa is None or sb is None:
        raise UsageError("each arm needs at least 2 scores")
    # ci_lo, ci_hi, p and effect are None where verdict() says the data cannot
    # define them; any other non-finite value means the scores overflowed.
    if not all(isfinite(x) for x in [sa.mean, sb.mean, v.shift]) or not all(
        x is None or isfinite(x) for x in [v.ci_lo, v.ci_hi, v.p, v.effect]
    ):
        raise UsageError("the scores are out of range for double precision; rescale them")
    if v.needed is not None and not v.needed <= MAX_SAFE_INTEGER:
        raise UsageError("--target is too small for this spread: the run count is too large to compute")
    if args.json:
        _say(_json(_verdict_json(v)))
    else:
        _say(_compare_text(v, sa.mean, sb.mean))

    if not args.gate:
        return EXIT_OK
    if v.verdict == "regressed":
        return EXIT_REGRESSED
    # A constant arm is a ceiling or a broken harness, and the text says to check
    # which before trusting the verdict. A gate cannot check, so it holds.
    if v.verdict == "cant_tell" or v.constant_arm is not None:
        return EXIT_CANT_TELL
    return EXIT_OK


def _pooled_std(sd_a: float, sd_b: float) -> float:
    """The common std at which required_n's two-arm math (equal n per arm)
    gives the standard error these two spreads give: sqrt((sd_a^2 + sd_b^2) / 2).
    It is the usual pooled std when the pilot arms are the same size. Scaled
    so tiny or huge spreads don't underflow or overflow when squared."""
    scale = max(sd_a, sd_b)
    if scale == 0:
        return 0.0
    a, b = sd_a / scale, sd_b / scale
    return scale * sqrt((a * a + b * b) / 2)


def _run_power(args: Args) -> int:
    target = _parse_target(args.target)
    if args.gate:
        raise UsageError("--gate is for compare; power has no verdict to gate on")
    if args.baseline == "" or args.variant == "":
        raise UsageError("--baseline and --variant need a file path, or - for stdin")
    pilot_files = args.baseline is not None or args.variant is not None
    if sum([args.std is not None, args.sd_diff is not None, pilot_files]) > 1:
        raise UsageError("give one spread source: --std, --sd-diff, or pilot files (--baseline, optionally --variant)")
    _check_one_stdin(args)
    paired = args.paired
    what = "baseline std"
    constant: str | None = None  # what had no spread, for the warning
    constant_arm: str | None = None  # the one constant arm of a two-arm pilot
    n_baseline: int | None = None  # pilot size, None without a pilot
    n_variant: int | None = None
    if args.std is not None:
        if paired:
            raise UsageError("--std sizes independent runs; for --paired use --sd-diff")
        spread = _parse_non_negative(args.std, "--std")
        if spread == 0:
            constant = "A std of 0 means every run scores the same"
    elif args.sd_diff is not None:
        spread = _parse_non_negative(args.sd_diff, "--sd-diff")
        paired = True
        if spread == 0:
            constant = "An sd of 0 means every item moves by the same amount"
    elif args.baseline and args.variant:
        # Pair exactly when compare would: objects by id, arrays only with --paired.
        a, b, paired = _align(_read_scores(args.baseline), _read_scores(args.variant), paired)
        n_baseline, n_variant = len(a), len(b)
        _load_stats()
        from eval_kit.stats import descriptive_stats, paired_t_test

        if paired:
            pilot = paired_t_test(a, b)
            if pilot is None:
                raise UsageError("the paired pilot needs at least 2 items")
            sa, sb = descriptive_stats(a), descriptive_stats(b)
            assert sa is not None and sb is not None
            # Both arms constant up to rounding is no spread, as in verdict().
            spread = 0.0 if sa.std == 0 and sb.std == 0 else pilot.sd_diff
            if spread == 0:
                constant = "Every item moved by exactly the same amount"
            elif sa.std == 0:
                constant = f"Every baseline item scored the same ({_fixed(sa.mean, 2)})"
                constant_arm = "baseline"
            elif sb.std == 0:
                constant = f"Every variant item scored the same ({_fixed(sb.mean, 2)})"
                constant_arm = "variant"
        else:
            if len(a) < 2 or len(b) < 2:
                raise UsageError("each arm needs at least 2 scores")
            sa, sb = descriptive_stats(a), descriptive_stats(b)
            assert sa is not None and sb is not None
            spread = _pooled_std(sa.std, sb.std)
            what = "pooled std"
            if spread == 0:
                constant = "Every run in both arms scored the same"
            elif sa.std == 0:
                constant = f"Every baseline run scored the same ({_fixed(sa.mean, 2)})"
                constant_arm = "baseline"
            elif sb.std == 0:
                constant = f"Every variant run scored the same ({_fixed(sb.mean, 2)})"
                constant_arm = "variant"
        if _all_pass_fail(a, b):
            raise UsageError(_BINARY_POWER)
    elif args.baseline:
        if paired:
            raise UsageError("--paired power needs --sd-diff, or --baseline and --variant from a pilot")
        base = _read_scores(args.baseline)
        if "ids" in base:
            name = "stdin" if args.baseline == "-" else args.baseline
            raise UsageError(
                f"{name} is keyed by item id, so it sizes paired items: add --variant from the same items, "
                "or give --sd-diff"
            )
        _load_stats()
        from eval_kit.stats import descriptive_stats

        s = descriptive_stats(base["values"])
        if s is None or s.n < 2:
            raise UsageError("the baseline needs at least 2 scores")
        if _all_pass_fail(base["values"]):
            raise UsageError(_BINARY_POWER)
        spread = s.std
        n_baseline = s.n
        if spread == 0:
            constant = f"Every baseline run scored the same ({_fixed(s.mean, 2)})"
    else:
        raise UsageError("power needs --std, --sd-diff, or a pilot: --baseline, optionally with --variant")

    _load_stats()
    from eval_kit.stats import required_n, required_n_paired

    needed = required_n_paired(spread, target) if paired else required_n(spread, target)
    if not needed <= MAX_SAFE_INTEGER:
        raise UsageError("--target is too small for this spread: the run count is too large to compute")
    design = "paired" if paired else "welch"
    if args.json:
        _say(
            _json(
                {
                    "design": design,
                    "target": target,
                    "spread": spread,
                    "needed": needed,
                    "nBaseline": n_baseline,
                    "nVariant": n_variant,
                    "constantArm": constant_arm,
                }
            )
        )
        return EXIT_OK
    unit = "items" if paired else "runs per arm"
    if paired:
        what = "sd of differences"
    # The pilot size, since a small pilot's spread is a rough estimate.
    pilot_size = ""
    if paired and n_baseline is not None:
        pilot_size = f" from {n_baseline} items"
    elif n_variant is not None:
        pilot_size = f" from {n_baseline} and {n_variant} runs"
    elif n_baseline is not None:
        pilot_size = f" from {n_baseline} runs"
    n = _num(float(needed))
    lines = [
        f"{n} {unit} to detect a {_num(target)}-point shift "
        f"({what} {_spread_text(spread)}{pilot_size}, 80% power, alpha 0.05)"
    ]
    if constant:
        lines.append(f"{constant}. That is {'usually' if spread == 0 and paired else 'a ceiling or'} a broken harness;")
        lines.append(
            f"check {'it' if paired else 'which'} first. With no spread to size from, {n} is the minimum, not a plan."
            if spread == 0
            else "check which before trusting this number."
        )
    _say("\n".join(lines))
    return EXIT_OK


VALUE_FLAGS = ("baseline", "variant", "target", "std", "sd-diff")
BOOLEAN_FLAGS = ("paired", "lower-is-better", "json", "gate", "version", "help")
NEGATIVE_NUMBER = re.compile(r"-(\d|\.\d)", re.ASCII)


@dataclass
class Args:
    command: list[str] = field(default_factory=list)
    baseline: str | None = None
    variant: str | None = None
    target: str | None = None
    std: str | None = None
    sd_diff: str | None = None
    paired: bool = False
    lower_is_better: bool = False
    json: bool = False
    gate: bool = False
    version: bool = False
    help: bool = False


def _parse_args(argv: Sequence[str]) -> Args:
    """The JS CLI's node:util parseArgs rules, token by token, so both CLIs
    accept the same command lines and report the same first error: no
    abbreviations, --flag=value or --flag value, -h (bundles like -hj check
    each letter), -- ends options. A value that starts with - is refused,
    except - itself (stdin) and a negative number."""
    args = Args()
    tokens = list(argv)
    given: list[str] = []  # value flags in order, to refuse a repeat
    i = 0
    while i < len(tokens):
        token = tokens[i]
        i += 1
        if token == "--":
            args.command += tokens[i:]
            break
        if token.startswith("--"):
            # As parseArgs: flag=value only when an = follows the flag's first
            # character, so --=x is a flag named "=x" and --=x=y one named "".
            name, eq, value = token[2:].partition("=") if "=" in token[3:] else (token[2:], "", "")
            attr = name.replace("-", "_")
            if name in VALUE_FLAGS:
                if not eq:
                    nxt = tokens[i] if i < len(tokens) else None
                    if nxt is None or (nxt.startswith("-") and nxt != "-" and not NEGATIVE_NUMBER.match(nxt)):
                        raise UsageError(f"--{name} needs a value")
                    value = nxt
                    i += 1
                setattr(args, attr, value)
                given.append(name)
            elif name in BOOLEAN_FLAGS:
                if eq:
                    raise UsageError(f"--{name} takes no value")
                setattr(args, attr, True)
            else:
                raise UsageError(f"unknown option: --{name}")
        elif token.startswith("-") and token != "-":
            for letter in token[1:]:
                if letter != "h":
                    raise UsageError(f"unknown option: -{letter}")
                args.help = True
        else:
            args.command.append(token)
    # A repeated value flag would silently keep its last value. Checked after
    # the loop, as parseArgs reports unknown options and missing values first;
    # names the flag whose second occurrence comes first.
    seen: set[str] = set()
    for name in given:
        if name in seen:
            raise UsageError(f"--{name} given more than once")
        seen.add(name)
    return args


def main(argv: Sequence[str] | None = None) -> int:
    try:
        return _main(argv)
    except OutputError as err:
        _say(f"eval-kit: {err}", sys.stderr)
        return EXIT_USAGE
    except Exception:
        _say(_INTERNAL_ERROR, sys.stderr)
        return EXIT_USAGE


def _main(argv: Sequence[str] | None) -> int:
    try:
        args = _parse_args(sys.argv[1:] if argv is None else argv)
    except UsageError as err:
        _say(f"eval-kit: {err}\nRun eval-kit --help for usage.", sys.stderr)
        return EXIT_USAGE
    if args.version:
        _say(__version__)
        return EXIT_OK
    if args.help or not args.command:
        _say(HELP)
        return EXIT_OK if args.help else EXIT_USAGE
    try:
        if len(args.command) > 1:
            raise UsageError(f"unexpected argument: {args.command[1]}")
        if args.command[0] == "compare":
            return _run_compare(args)
        if args.command[0] == "power":
            return _run_power(args)
        raise UsageError(f"unknown command: {args.command[0]} (use compare or power)")
    except UsageError as err:
        _say(f"eval-kit: {err}", sys.stderr)
        return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
