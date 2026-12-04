"""eval-kit -- Statistical confidence for LLM evaluation."""

import typing as _typing
from importlib import import_module as _import_module

if _typing.TYPE_CHECKING:
    from eval_kit.stats import (
        PairedResult,
        Stats,
        VerdictResult,
        WelchResult,
        approx_p_value,
        descriptive_stats,
        exact_sum,
        p_value,
        paired_t_test,
        required_n,
        required_n_paired,
        t_critical,
        verdict,
        welch_t_test,
    )

__version__ = "0.3.0"
__all__ = [
    "PairedResult",
    "Stats",
    "VerdictResult",
    "WelchResult",
    "approx_p_value",
    "descriptive_stats",
    "exact_sum",
    "p_value",
    "paired_t_test",
    "required_n",
    "required_n_paired",
    "t_critical",
    "verdict",
    "welch_t_test",
]

# The stats module loads numpy and scipy, so it is imported on first use (PEP 562).
# Type checkers read the imports above instead, so a misspelled name stays an error.
if not _typing.TYPE_CHECKING:

    def __getattr__(name: str) -> object:
        if name == "stats":
            return _import_module("eval_kit.stats")
        if name in __all__:
            value = getattr(_import_module("eval_kit.stats"), name)
            globals()[name] = value
            return value
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    def __dir__() -> list[str]:
        return sorted(set(globals()) | set(__all__) | {"stats"})
