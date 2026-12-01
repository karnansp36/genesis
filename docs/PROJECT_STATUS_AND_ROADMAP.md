# Project Status and Roadmap

**Status reviewed:** 2026-12-01  
**Maturity:** Early research and prototype

## What this project is

Genesis Core is an experimental codebase for exploring cognitive architectures, symbolic learning, memory, research workflows, and conversational systems. “Cognitive intelligence” is a research direction, not a result the project has established. The repository is not a finished AI product and has not been validated as production-ready.

Some older documents use the name **AURA** and describe ambitious architectures. Treat those as research proposals or historical notes unless a specific behavior is implemented, exercised by a test or experiment, and independently reproduced. A module being present, importable, or named after a cognitive ability does not establish that the ability is reliable.

Version labels also differ across the repository: package metadata currently
declares `0.1.0`, while the historical changelog contains `2.x` entries. Do not
interpret the changelog labels as the current package release version.

## What is implemented in this checkout

These are source-level building blocks and prototypes, not claims of complete end-to-end capability:

| Area | Present in the repository | What that does and does not establish |
| --- | --- | --- |
| Symbolic learning and experiments | `src/genesis/learning/`, `src/genesis/domains/`, `experiments/` | There are finite learning and experiment code paths. Results apply only to their configured tasks and evaluation conditions. |
| Cognitive orchestration | `src/genesis/cognitive/`, `src/genesis/core/` | Controllers and pipeline components exist; their presence does not prove general reasoning or autonomous learning. |
| Memory and persistence | `src/genesis/memory/`, `src/genesis/cple/knowledge/` | Several storage and memory mechanisms are implemented. Durability, consistency, retention, and recovery need to be evaluated per store and workflow. |
| Communication prototype | `src/genesis/communication/` | Rule-based and structured language/dialogue components exist. This is not equivalent to robust open-domain conversational understanding or hallucination-free generation. |
| Research and evidence tools | `src/genesis/research/` | Search, adapters, and evidence-related components exist. Source quality, coverage, verification accuracy, and failure handling require ongoing validation. |
| API and dashboard | `src/genesis/api/` | An optional web interface and authentication flow are present. This does not amount to a deployment-specific security or reliability certification. |

Use the tests and experiments nearest to the behavior being discussed. Consult the [development guide](DEVELOPMENT_GUIDE.md) for running checks and interpreting results. The [live status snapshot](LIVE_SYSTEM_STATUS.md) reports source-file presence only; it is not runtime health monitoring.

## Not yet demonstrated

The project does not currently establish:

- General or human-level intelligence, broad transfer, or dependable self-directed learning.
- Reliable autonomous research across arbitrary topics or sources.
- Zero hallucinations, zero forgetting, perfect accuracy, or universal factual verification.
- Reproducible superiority over appropriate baselines across independent datasets and seeds.
- Safe autonomous source-code modification and production promotion.
- Production readiness across deployment topologies, traffic levels, backups, operations, and incident response.

These are open research and engineering questions. Avoid presenting a design goal, benchmark fixture, synthetic task, or unit-test result as proof of these properties.

## Work to do next

Priorities for moving from prototypes toward evidence and a more dependable system:

1. **Map one end-to-end cognitive workflow.** Document the real entry point, component calls, inputs/outputs, state changes, persistence, and failure paths. Keep unrelated prototypes clearly separated.
2. **Establish reproducible baselines.** Record the commit, command, configuration, data, random seeds, comparison baselines, metrics, and limitations for each experiment.
3. **Test generalization properly.** Use held-out tasks and data not used to design or tune the system; compare against simple baselines and report variance and failures.
4. **Measure conversational and research quality.** Evaluate factuality, uncertainty, source attribution, ambiguity, refusals, prompt injection, retrieval failures, and multi-turn consistency on maintained test sets.
5. **Harden persistence and orchestration.** Test concurrent writes, restart behavior, schema migrations, partial failures, recovery, resource bounds, and separation of user/session state.
6. **Keep the security and deployment scope explicit.** Validate authentication, authorization, input limits, rate limits across workers, trusted-proxy settings, TLS, backups, observability, and operational procedures in the intended environment.
7. **Keep documentation evidence-led.** Update this status when code and tests change; record measured results with enough detail to reproduce them. Do not copy old headline metrics forward as current guarantees.

## What would be needed before calling it production-ready

Production readiness depends on the intended product and deployment. At minimum, it needs a defined threat model and supported deployment topology; reproducible functional, security, and load testing; tested recovery and backup procedures; operational monitoring and alerting; stable configuration and migration practices; and documented support boundaries. The current research prototype has not completed that process.

## Reporting an experiment

For every reported result, include:

- Commit or revision and exact command.
- Dataset/task definition, train/evaluation split, and relevant configuration.
- Random seeds, baseline implementations, metric definitions, and run count.
- Raw result location, failures, exclusions, and limitations.
- Whether results were independently reproduced.
