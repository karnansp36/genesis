# Genesis Core System Overview

> **Maturity:** Early research and prototype. This is a navigation guide to code in
> the repository, not a production architecture certification or proof of general
> intelligence. Components with similar names may be independent prototypes and
> are not necessarily connected in one end-to-end runtime. See
> [Project Status and Roadmap](PROJECT_STATUS_AND_ROADMAP.md) before relying on
> capability claims.

## Project shape

Genesis Core is a Python package for experiments with symbolic learning, cognitive
orchestration, memory, research workflows, and structured conversation. The
current codebase combines several generations of prototypes; interfaces,
persistence, test coverage, and integration maturity vary by subsystem.

| Area | Source location | Practical way to verify |
| --- | --- | --- |
| CLI and experiments | `src/genesis/__main__.py`, `experiments/` | Inspect the command dispatch and each experiment runner. |
| Cognitive orchestration | `src/genesis/cognitive/`, `src/genesis/core/` | Follow the selected controller/pipeline and its focused tests. |
| Symbolic learning | `src/genesis/learning/`, `src/genesis/domains/` | Inspect the DSL, candidate generation, scoring, and held-out task setup. |
| Memory and persistence | `src/genesis/memory/`, `src/genesis/cple/knowledge/` | Check the specific store, schema, recovery logic, and restart/concurrency tests. |
| Communication prototype | `src/genesis/communication/` | Trace the orchestrator or gateway and compare its output with its test cases. |
| Research tools | `src/genesis/research/` | Review individual adapters, source attribution, extraction, and failure handling. |
| API and dashboard | `src/genesis/api/` | Verify route-level behavior, authentication configuration, and deployment settings. |

This table lists areas of source code. It does not assert that every area is
production-ready, fully integrated, or independently validated.

## Current cognitive and communication prototypes

The repository includes explicit cognitive and communication building blocks:
controllers, task/pipeline abstractions, symbolic learning components, memory
stores, dialogue state, language-processing utilities, response planning, and
evaluation code. These are useful research surfaces, but their existence alone
does not establish robust understanding, autonomous discovery, calibrated
confidence, or dependable transfer to unfamiliar tasks.

Treat “cognitive intelligence” as the research question being explored. Do not
describe the project as having achieved general intelligence, zero hallucinations,
zero forgetting, or fully autonomous research. Those claims require reproducible
evaluation with appropriate held-out data, baselines, repeated runs, and clear
failure reporting.

## CLI entry points

Run commands from the repository root. Read the corresponding branch in
`src/genesis/__main__.py` before using commands that run indefinitely or write
persistent data.

```bash
python -m genesis demo
python -m genesis experiment 001
python -m genesis inspect
python -m genesis cognitive-cycle
python -m genesis genesis-cycle
python -m genesis ui
```

`python -m genesis` starts a continuous loop. `python -m genesis cple` also starts
a continuous learning process. These can write to local data stores; inspect
their implementation and output paths before running them on valuable data.

## State and persistence

Persistence is implemented in several separate components and locations. Do not
assume one unified database, transaction boundary, retention policy, or recovery
guarantee across the entire application. For a change involving stored data,
document the exact store, schema, migration behavior, permissions, backup needs,
and restart/concurrency behavior.

## Experiments and evidence

An experiment or unit test supports only the behavior and conditions it measures.
For research claims, record the exact revision and command, task/data definition,
split and seed strategy, baseline, metrics, run count, result artifacts, failures,
and limitations. Avoid using synthetic demonstrations or narrow benchmark scores
as evidence for broad cognitive ability.

## Security and deployment

The optional dashboard includes authentication, but that is not a blanket
production-readiness guarantee. Deployment must separately validate TLS, trusted
proxy configuration, secrets, database backup/recovery, rate limiting across
workers, access control, monitoring, and operational procedures for the intended
environment. See the [security policy](../SECURITY.md) and dashboard notes in the
[README](../README.md).

## Documentation freshness

- [Project Status and Roadmap](PROJECT_STATUS_AND_ROADMAP.md) is the maintained
  summary of implemented areas and unresolved work.
- [Development Guide](DEVELOPMENT_GUIDE.md) describes how to validate code and
  report test/experiment results.
- [Research Foundation](GENESIS_RESEARCH_FOUNDATION.md) and the architecture
  documents contain hypotheses and design proposals, not completion claims.
- [Live System Status](LIVE_SYSTEM_STATUS.md) is a generated source-directory
  snapshot, not an operational health check.
