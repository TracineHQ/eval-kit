# eval-kit (Python)

Did the eval get better, or is that noise? The Python binding.

Beta. The API may still change before 1.0.

Uses `scipy.stats` as the trusted math layer. Same functions as the
[JS binding](https://github.com/TracineHQ/eval-kit/tree/main/js), in snake_case. The CLI prints
the same output as the JS one.

## Install

Python 3.12+:

```bash
pip install tracine-eval-kit
```

Install it into a virtual environment with Python 3.12+. The macOS system Python is 3.9, and
Homebrew's refuses global installs (PEP 668). With uv,
`uv venv --python 3.12 && uv pip install tracine-eval-kit` fetches a matching Python if you need
one, or use `uv add tracine-eval-kit` inside a uv project.

That gives you the library (`import eval_kit`) and one CLI under two names, `eval-kit` and
`tracine-eval-kit`.

Or run the CLI with no install:

```bash
uvx tracine-eval-kit compare --baseline base.json --variant new.json --target 3
```

With no Python 3.12+ on the machine, uvx may download a managed one.

### From source

```bash
git clone https://github.com/TracineHQ/eval-kit
cd eval-kit/python && pip install -e .
```

## Quick start

```python
from eval_kit import descriptive_stats, welch_t_test, required_n

baseline = [82, 85, 79, 88, 81, 84, 86, 80, 83, 87]
variant = [75, 78, 72, 80, 74, 77, 79, 73, 76, 81]

print(welch_t_test(baseline, variant))
print(required_n(descriptive_stats(baseline).std, 5))
```

`verdict(baseline, variant, target)` gives the decision (improved, regressed,
no_change, or cant_tell) as a dataclass. For scores that are not all 0 or 1, the
same decision is on the command line, with the same text output as the JS CLI:

```bash
eval-kit compare --baseline base.json --variant new.json --target 3
eval-kit power --baseline pilot.json --target 3
```

See the top-level [README](https://github.com/TracineHQ/eval-kit#readme) for input formats,
exit codes, and methodology.

## License

Apache 2.0 -- see [LICENSE](https://github.com/TracineHQ/eval-kit/blob/main/LICENSE) and
[NOTICE](https://github.com/TracineHQ/eval-kit/blob/main/NOTICE).
