"""CLI parity for unusual arguments, paths, and non-blocking stdin."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from test_verdict_and_cli import JS_CLI, REPO, run_both

HINT = "Run eval-kit --help for usage.\n"


def same_error(args: list[str], message: str) -> None:
    js, py = run_both(args)
    assert (js.returncode, js.stdout, js.stderr) == (2, "", message), args
    assert (py.returncode, py.stdout, py.stderr) == (2, "", message), args


@pytest.mark.parametrize(
    "cluster,unknown",
    [("-h-", "--"), ("-h-x", "--"), ("-h--", "--"), ("-hh-", "--"), ("-hx", "-x"), ("-h=x", "-=")],
)
def test_short_clusters_do_not_hide_bad_flags(cluster: str, unknown: str) -> None:
    same_error(["compare", cluster], f"eval-kit: unknown option: {unknown}\n{HINT}")


@pytest.mark.parametrize("flag,value", [("--baseline", "-١"), ("--target", "-٣")])  # noqa: RUF001
def test_only_ascii_digits_make_negative_option_values(flag: str, value: str) -> None:
    same_error(["compare", flag, value], f"eval-kit: {flag} needs a value\n{HINT}")


def test_negative_value_after_separator_stays_positional() -> None:
    same_error(
        ["power", "--std", "2", "--target", "1", "--", "--target", "-1"],
        "eval-kit: unexpected argument: --target\n",
    )


@pytest.mark.parametrize("flag", ["--a'b", "--a'. To specify x", "--a\nb", "-😀", "-h😀"])
def test_unknown_option_keeps_its_original_characters(flag: str) -> None:
    name = "-😀" if flag == "-h😀" else flag
    same_error(["compare", flag], f"eval-kit: unknown option: {name}\n{HINT}")


@pytest.mark.parametrize(
    "args",
    [
        ["compare", "--target=😀", "-😃"],
        ["power", "--target", "-1😀", "-😃"],
        ["power", "--std", "-1😀", "--target", "1", "-😃"],
    ],
)
def test_unknown_astral_option_ignores_emoji_in_other_argument(args: list[str]) -> None:
    same_error(args, f"eval-kit: unknown option: -😃\n{HINT}")


@pytest.mark.parametrize("ending", ["/", "/."])
def test_score_file_path_with_trailing_separator_is_refused(tmp_path: Path, ending: str) -> None:
    path = tmp_path / "base.json"
    path.write_text("[1, 2, 3]")
    name = str(path) + ending
    same_error(["power", "--baseline", name, "--target", "1"], f"eval-kit: cannot read {name}: Not a directory\n")


def nonblocking_run(cmd: list[str], data: bytes, baseline: str = "-") -> tuple[int, bytes, bytes]:
    read, write = os.pipe()
    os.set_blocking(read, False)
    if data:
        os.write(write, data)
    try:
        result = subprocess.run(
            [*cmd, "power", "--baseline", baseline, "--target", "1"],
            stdin=read,
            capture_output=True,
            cwd=REPO,
            timeout=15,
        )
        return result.returncode, result.stdout, result.stderr
    finally:
        os.close(read)
        os.close(write)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX pipes")
@pytest.mark.parametrize("data", [b"", b"[1, 2, 3]"])
def test_nonblocking_stdin_with_open_writer_reports_eagain(data: bytes) -> None:
    expected = (2, b"", b"eval-kit: cannot read stdin: EAGAIN\n")
    assert nonblocking_run(["node", str(JS_CLI)], data) == expected
    assert nonblocking_run([sys.executable, "-m", "eval_kit"], data) == expected


# On macOS, opening /dev/stdin shares fd 0's non-blocking flag. Linux reopens the
# pipe through /proc as a new, blocking descriptor, so both CLIs would wait instead.
@pytest.mark.skipif(sys.platform != "darwin", reason="/dev/stdin shares fd 0's flags on macOS only")
@pytest.mark.parametrize("data", [b"", b"[1, 2, 3]"])
def test_nonblocking_stdin_by_path_with_open_writer_reports_eagain(data: bytes) -> None:
    expected = (2, b"", b"eval-kit: cannot read /dev/stdin: EAGAIN\n")
    assert nonblocking_run(["node", str(JS_CLI)], data, "/dev/stdin") == expected
    assert nonblocking_run([sys.executable, "-m", "eval_kit"], data, "/dev/stdin") == expected


@pytest.mark.parametrize(
    "args,message",
    [
        (["compare", "-h-", "--nope"], f"eval-kit: unknown option: --\n{HINT}"),
        (["compare", "--target", "-١", "--nope"], f"eval-kit: --target needs a value\n{HINT}"),  # noqa: RUF001
        (["compare", "--target", "-h-", "--nope"], f"eval-kit: --target needs a value\n{HINT}"),
        (["compare", "--", "-h-", "--nope"], "eval-kit: unexpected argument: -h-\n"),
    ],
)
def test_first_error_wins_when_multiple_arguments_are_bad(args: list[str], message: str) -> None:
    same_error(args, message)
