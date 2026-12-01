# Genesis Core

**Genesis Core** is an early-stage, open-source Python research and prototype project exploring cognitive architectures, symbolic learning, memory, and conversational systems. The project is investigating whether these components can support more capable learning and reasoning; it has not achieved general intelligence and is not a polished or production-ready AI product.

The codebase contains experimental components and prototypes. A module or passing test demonstrates only that specific code path under the tested conditions; it does not demonstrate autonomous general learning, reliable open-domain research, zero hallucinations, or production readiness. See the [project status and roadmap](docs/PROJECT_STATUS_AND_ROADMAP.md) for what exists, what remains unproven, and next steps.

The core implementation lives in `src/genesis/`, tests are in `tests/`, and runnable experiments and benchmarks live in `experiments/`. Treat older architecture descriptions and benchmark numbers as historical or aspirational until reproduced against the current checkout. Start with the [development guide](docs/DEVELOPMENT_GUIDE.md) for setup, tests, code navigation, and experiment tracking.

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

## Dashboard accounts

The dashboard creates accounts through its sign-up page (usernames are 3-64 characters and passwords must be at least 12 characters) and stores usernames and salted PBKDF2 password hashes in SQLite. The database is created automatically at `data/genesis_auth.db`. Configure a JWT signing secret before starting the API:

```bash
export GENESIS_JWT_SECRET="$(python -c 'import secrets; print(secrets.token_hex(32))')"
python -m genesis ui
```

Authentication uses `Secure`, HTTP-only cookies by default, and logout revokes the associated SQLite-backed token session. For local development over plain HTTP only, set `GENESIS_AUTH_COOKIE_SECURE=false`. Keep the default in production. Optionally set `GENESIS_AUTH_DATABASE_PATH` to store the database at a different path. The application creates its account and session tables automatically. Remove the old `GENESIS_AUTH_USERNAME` and `GENESIS_AUTH_PASSWORD` settings; regular accounts are created on the login page instead.

Authentication is enabled by default and cannot be disabled in production. To disable it for local development only, set both `GENESIS_ENV=development` and `GENESIS_AUTH_ENABLED=false`.

To provision a Master Admin account, configure both `GENESIS_MASTER_ADMIN` and `GENESIS_MASTER_ADMIN_PASSWORD` before starting. The application creates that account with an explicit admin role, and public signup cannot claim its username. Use a unique password of at least 12 characters. Remove both bootstrap variables after the account has been created; its role remains in SQLite. If that username already belongs to a regular account, startup fails closed; choose a different admin username or remove/rename the conflicting account first. Disabling authentication never grants Master Admin privileges.

Rate limiting uses the client address supplied by the ASGI server and ignores raw `X-Forwarded-For` values. If running behind a reverse proxy, configure Uvicorn's `FORWARDED_ALLOW_IPS` with only the trusted proxy addresses and configure the proxy to overwrite forwarded client headers.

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

- **[Project Status and Roadmap](docs/PROJECT_STATUS_AND_ROADMAP.md)** — current prototype maturity, implemented building blocks, open research questions, and practical next steps.
- **[Development Guide](docs/DEVELOPMENT_GUIDE.md)** — onboarding, test commands, subsystem map, and workflow.
- **[System Documentation](docs/SYSTEM_DOCUMENTATION.md)** — system overview; verify specific behavior against code and tests.
- **[Research Foundation](docs/GENESIS_RESEARCH_FOUNDATION.md)** — theoretical background and research hypotheses, not a report of achieved capabilities.
- **[Contributing Guide](CONTRIBUTING.md)** — how to contribute code, experiments, and benchmarks.

## Community & Governance

- [Contributing](CONTRIBUTING.md)
- [Code of Conduct](CODE_OF_CONDUCT.md)
- [Security Policy](SECURITY.md)
- [License (Apache-2.0)](LICENSE)
