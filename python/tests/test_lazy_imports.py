"""Keep metadata and CLI usage paths free of numerical dependencies."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from eval_kit import __version__


def _fresh(code: str) -> dict[str, object]:
    completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return json.loads(completed.stdout)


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
    ],
)
def test_cli_usage_does_not_load_numpy_or_scipy(args: list[str], exit_code: int, stdout: str, stderr: str) -> None:
    result = _fresh(
        "import contextlib, io, json, sys\n"
        "from eval_kit.cli import main\n"
        f"args = {args!r}\n"
        "out, err = io.StringIO(), io.StringIO()\n"
        "with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):\n"
        "    code = main(args)\n"
        "print(json.dumps({'code': code, 'stdout': out.getvalue(), 'stderr': err.getvalue(), "
        "'numpy': 'numpy' in sys.modules, 'scipy': 'scipy' in sys.modules}))"
    )
    assert result["code"] == exit_code
    assert str(result["stdout"]).startswith(stdout)
    assert result["stderr"] == stderr
    assert result["numpy"] is False
    assert result["scipy"] is False


def test_public_api_resolves_from_stats() -> None:
    result = _fresh(
        "import eval_kit, json, sys\n"
        "via_package = eval_kit.stats is sys.modules['eval_kit.stats']\n"
        "from eval_kit import verdict\n"
        "names = eval_kit.__all__\n"
        "matches = all(getattr(eval_kit, name) is getattr(eval_kit.stats, name) for name in names)\n"
        "visible = all(name in dir(eval_kit) for name in names)\n"
        "try:\n"
        "    eval_kit.no_such_attribute\n"
        "except AttributeError as exc:\n"
        "    error = str(exc)\n"
        "else:\n"
        "    error = ''\n"
        "print(json.dumps({'via_package': via_package, 'matches': matches, 'visible': visible, "
        "'verdict': verdict is eval_kit.stats.verdict, "
        "'welch': eval_kit.welch_t_test is eval_kit.stats.welch_t_test, "
        "'error': error, 'version': eval_kit.__version__}))"
    )
    assert result == {
        "via_package": True,
        "matches": True,
        "visible": True,
        "verdict": True,
        "welch": True,
        "error": "module 'eval_kit' has no attribute 'no_such_attribute'",
        "version": __version__,
    }
