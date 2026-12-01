# Contributing to Genesis Core

Thank you for your interest in contributing to **Genesis Core** — an open-source research platform exploring autonomous learning, symbolic reasoning, active inference, episodic/semantic memory, and cognitive architectures.

## Ways to Contribute

- **Research & Experiments**: Add reproducible experiments under `experiments/` with clear hypotheses, baselines, and evaluation metrics.
- **Core Subsystems**: Improve modules in `src/genesis/` (`core/`, `cognitive/`, `learning/`, `memory/`, `reasoning/`, `cple/`, `research/`, `communication/`).
- **Tests & Benchmarks**: Expand unit/integration coverage in `tests/` or add deterministic benchmarks.
- **Documentation**: Clarify architecture notes, docstrings, or onboarding guides in `docs/`.
- **Bug Reports & Proposals**: Open an issue using the templates in `.github/ISSUE_TEMPLATE/`.

## Development Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev,api,research]"
```

If you only need the core research package and tests:

```bash
pip install -e ".[dev]"
```

## Running Checks Before Submitting

Please run the test suite, linter, formatter, and type checker before opening a pull request:

```bash
pytest -q
ruff check .
ruff format --check .
mypy src tests
```

## Running Research Experiments

```bash
python -m genesis demo
python -m genesis experiment 001
python -m genesis inspect
```

## Pull Request Guidelines

1. Keep each PR focused on a single bounded change or research experiment.
2. Add or update unit/integration tests covering your changes.
3. Avoid committing secrets, `.env` files, or large runtime artifacts under `data/`.
4. Document any new configuration flags in `.env.example` and relevant docs.
5. All contributions are licensed under the [Apache-2.0 License](LICENSE).
