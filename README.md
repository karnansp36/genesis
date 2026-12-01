# Genesis Core

**Genesis Core** is an open-source Python 3.11+ research platform exploring autonomous universal learning, symbolic reasoning, active inference, episodic/semantic memory, and cognitive architectures.

The core implementation lives in `src/genesis/`, tests are in `tests/`, and runnable experiments and benchmarks live in `experiments/`.

> Treat architectural ambitions and benchmark numbers in older reports as claims to verify against the current code and tests. Start with the [development guide](docs/DEVELOPMENT_GUIDE.md) for a step-by-step path through setup, tests, code navigation, and experiment tracking.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e ".[dev,api,research]"
pytest -q
```

If you only need the core research package and test suite, `pip install -e ".[dev]"` is sufficient. CI runs `ruff check .`, `ruff format --check .`, `mypy src tests`, and `pytest`.

## Try Genesis Core

```bash
python -m genesis demo                 # finite symbolic-learning demo
python -m genesis experiment 001        # run a named experiment (001–006)
python -m genesis inspect               # inspect the persistent learned-concept store
python -m genesis ui                    # optional web dashboard at http://127.0.0.1:8000
```

`python -m genesis` starts the continuous learning loop (stop with `Ctrl+C`) and persists learned concepts under `data/knowledge_base.json`.

## Project Layout

| Path | Role |
| --- | --- |
| `src/genesis/core/` | Cognitive controller, continuous orchestration, evolution, and documentation sync |
| `src/genesis/cognitive/` | Cognitive perception, hypothesis evaluation, planning, and pipeline orchestration |
| `src/genesis/communication/` | Language perception, dialogue, learning, response, and representation components |
| `src/genesis/learning/` | Concept formation, active inference, DSL, synthesis, and world model |
| `src/genesis/memory/` | Episodic, semantic, procedural, working, and coordinated memory components |
| `src/genesis/cple/` | Continuous parallel learning pipeline and knowledge store |
| `src/genesis/research/` | Research search, evidence verification, and research agents |
| `src/genesis/api/` | Optional FastAPI server and web interface |
| `tests/` | Unit and integration tests (`pytest` configuration in `pyproject.toml`) |
| `experiments/` | Experiment runners, benchmarks, and recorded results |

## Documentation

- **[Development Guide](docs/DEVELOPMENT_GUIDE.md)** — onboarding, test commands, subsystem map, and workflow.
- **[System Documentation](docs/SYSTEM_DOCUMENTATION.md)** — architecture and subsystem reference.
- **[Research Foundation](docs/GENESIS_RESEARCH_FOUNDATION.md)** — theoretical background and research goals.
- **[Contributing Guide](CONTRIBUTING.md)** — how to contribute code, experiments, and benchmarks.

## Community & Governance

- [Contributing](CONTRIBUTING.md)
- [Code of Conduct](CODE_OF_CONDUCT.md)
- [Security Policy](SECURITY.md)
- [License (Apache-2.0)](LICENSE)
