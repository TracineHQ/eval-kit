"""Keep metadata and CLI usage paths free of numerical dependencies."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import eval_kit
from eval_kit import __version__


def _fresh(code: str, *, cwd: Path | None = None, env: dict[str, str] | None = None) -> dict[str, object]:
    completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=cwd, env=env)
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout)


def _run_main(args: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> dict[str, object]:
    """Run the CLI's main() in a fresh interpreter and report what it printed and loaded."""
    return _fresh(
        "import contextlib, io, json, sys\n"
        "from eval_kit.cli import main\n"
        f"args = {args!r}\n"
        "out, err = io.StringIO(), io.StringIO()\n"
        "with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):\n"
        "    code = main(args)\n"
        "print(json.dumps({'code': code, 'stdout': out.getvalue(), 'stderr': err.getvalue(), "
        "'numpy': 'numpy' in sys.modules, 'scipy': 'scipy' in sys.modules}))",
        cwd=cwd,
        env=env,
    )


@pytest.mark.parametrize("module", ["eval_kit", "eval_kit.cli"])
def test_import_does_not_load_numpy_or_scipy(module: str) -> None:
    result = _fresh(
        "import importlib, json, sys; "
        f"importlib.import_module({module!r}); "
        "print(json.dumps({name: name in sys.modules for name in ('numpy', 'scipy')}))"
    )
    assert result == {"numpy": False, "scipy": False}


@pytest.mark.parametrize(
    ("args", "exit_code", "stdout", "stderr"),
    [
        (["--help"], 0, f"eval-kit {__version__}:", ""),
        (["--version"], 0, f"{__version__}\n", ""),
        (["--unknown"], 2, "", "eval-kit: unknown option: --unknown\nRun eval-kit --help for usage.\n"),
        (
            ["compare", "--std", "1"],
            2,
            "",
            "eval-kit: compare reads the spread from the scores; --std and --sd-diff are for power\n",
        ),
        (
            ["compare", "--baseline", "missing.json", "--variant", "missing.json", "--target", "1"],
            2,
            "",
            "eval-kit: cannot read missing.json: No such file or directory\n",
        ),
        (
            ["power", "--baseline", "missing.json", "--target", "1"],
            2,
            "",
            "eval-kit: cannot read missing.json: No such file or directory\n",
        ),
    ],
)
def test_cli_usage_does_not_load_numpy_or_scipy(
    args: list[str], exit_code: int, stdout: str, stderr: str, tmp_path: Path
) -> None:
    result = _run_main(args, cwd=tmp_path)
    assert result["code"] == exit_code
    assert str(result["stdout"]).startswith(stdout)
    assert result["stderr"] == stderr
    assert result["numpy"] is False
    assert result["scipy"] is False


def test_broken_scipy_is_named_not_reported_as_a_bug(tmp_path: Path) -> None:
    shadow = tmp_path / "shadow" / "scipy"
    shadow.mkdir(parents=True)
    (shadow / "__init__.py").write_text('raise ImportError("broken scipy for a test")\n')
    (tmp_path / "b.json").write_text("[1, 2, 3]")
    (tmp_path / "v.json").write_text("[2, 3, 4]")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(shadow.parent), env.get("PYTHONPATH")]))
    for args in (
        ["compare", "--baseline", "b.json", "--variant", "v.json", "--target", "1"],
        ["power", "--std", "8", "--target", "5"],
        ["power", "--baseline", "b.json", "--target", "1"],
        ["power", "--baseline", "b.json", "--variant", "v.json", "--target", "1"],
    ):
        result = _run_main(args, cwd=tmp_path, env=env)
        assert result["code"] == 2
        assert result["stdout"] == ""
        assert result["stderr"] == (
            "eval-kit: cannot load numpy and scipy (ImportError: broken scipy for a test); reinstall tracine-eval-kit\n"
        )


def test_public_api_resolves_from_stats() -> None:
    result = _fresh(
        "import eval_kit, json, sys\n"
        "public = lambda: sorted(n for n in dir(eval_kit) if not n.startswith('_'))\n"
        "before = public()\n"
        "via_package = eval_kit.stats is sys.modules['eval_kit.stats']\n"
        "from eval_kit import verdict\n"
        "cached = 'verdict' in vars(eval_kit)\n"
        "names = eval_kit.__all__\n"
        "matches = all(getattr(eval_kit, name) is getattr(eval_kit.stats, name) for name in names)\n"
        "try:\n"
        "    eval_kit.no_such_attribute\n"
        "except AttributeError as exc:\n"
        "    error = str(exc)\n"
        "else:\n"
        "    error = ''\n"
        "print(json.dumps({'before': before, 'after': public(), 'via_package': via_package, "
        "'matches': matches, 'cached': cached, 'verdict': verdict is eval_kit.stats.verdict, "
        "'welch': eval_kit.welch_t_test is eval_kit.stats.welch_t_test, "
        "'error': error, 'version': eval_kit.__version__}))"
    )
    public = sorted([*eval_kit.__all__, "stats"])
    assert result == {
        "before": public,
        "after": public,
        "via_package": True,
        "matches": True,
        "cached": True,
        "verdict": True,
        "welch": True,
        "error": "module 'eval_kit' has no attribute 'no_such_attribute'",
        "version": __version__,
    }
