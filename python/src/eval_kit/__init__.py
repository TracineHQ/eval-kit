"""eval-kit -- Statistical confidence for LLM evaluation."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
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


def __getattr__(name: str) -> Any:
    # The stats module loads numpy and scipy, so import it on first use only.
    if name == "stats":
        return import_module("eval_kit.stats")
    if name in __all__:
        return getattr(import_module("eval_kit.stats"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
