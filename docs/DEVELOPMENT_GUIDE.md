# Genesis development guide

A practical, evidence-first path for setting up Genesis, understanding its current code, making a small change, and recording what was verified. This is the project's primary onboarding and work-tracking document; design aspirations are not statements that a feature is complete.

## 1. Set up a local checkout

Requirements: Python 3.11 or newer and Git.

```bash
git clone https://github.com/c36space/Genesis.git
cd Genesis
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e ".[dev,api,research]"
```

The `dev` extra provides pytest, Ruff, mypy, and related tools. `api` enables the optional FastAPI interface; `research` enables optional research/network dependencies. For core development and tests alone, use `pip install -e ".[dev]"` instead.

Confirm the interpreter and package installation:

```bash
python --version
python -m pip show genesis
```

Run commands from the repository root so relative paths to `data/`, `experiments/`, and tests resolve as expected.

## 2. Establish a real baseline before editing

Run the test suite first and save the result in your task notes. Do not copy test counts or success claims from old reports as a current baseline.

```bash
pytest -q
```

The repository's CI workflow additionally runs:

```bash
ruff check .
ruff format --check .
mypy src tests
pytest --cov=genesis --cov-report=term-missing
```

If a check fails before your change, record the exact command and failure. Distinguish pre-existing failures from regressions; do not silently describe a failed or incomplete run as passing. For a focused edit, run its nearest tests first (for example, `pytest -q tests/unit/test_synthesis.py`) and then rerun the full suite and applicable CI checks.

## 3. Learn the repository in a useful order

Start with the command-line entry point and configuration, then follow one behavior into its implementation and tests:

1. `pyproject.toml` — Python requirement, dependencies, packaging, lint/type/test settings.
2. `src/genesis/__main__.py` — actual CLI dispatch. Treat this as the source of truth for available commands.
3. `tests/` — executable expectations and fixtures. Find a relevant test before assuming a module is exercised end-to-end.
4. `src/genesis/` — implementation, grouped broadly as follows:

| Area | Start here | What to trace |
| --- | --- | --- |
| Core orchestration | `core/cognitive_controller.py`, `core/continuous_intelligence.py` | Inputs, cycle stages, state changes, memory writes, and stopping behavior |
| Learning | `learning/engine.py`, `learning/synthesis.py`, `learning/dsl.py`, `learning/concept_formation.py` | Example inputs, candidate generation, scoring, and held-out evaluation |
| Memory | `memory/dual_memory.py`, `memory/ledger.py`, `memory/unified_coordinator.py` | Persistence location, record shape, integrity checks, and recovery behavior |
| Communication | `communication/orchestrator.py` and its `perception/`, `dialogue/`, `reasoning/`, `response/`, and `generation/` subpackages | Request path, routing, context, grounding, response construction, and validation |
| Parallel learning | `cple/intelligence/controller.py`, `cple/pipeline/`, `cple/knowledge/` | Goal creation, queue/task states, workers, validation, and store writes |
| Research | `research/agents.py`, `research/search.py`, `research/evidence_verifier.py` | Source inputs, evidence extraction, verification, and offline behavior |
| API/UI | `api/server.py`, `api/templates/` | Routes, optional dependencies, runtime state, and UI/API tests |
| Experiments | `experiments/` and `tests/unit/test_phase1_experiments.py` | Runner entry point, fixtures, result format, and success criteria |

This map is for navigation, not a guarantee that every listed path participates in one unified runtime. Trace imports and calls for the behavior you are changing. In particular, keep claims about the communication, core-learning, CPLE, and experiment paths scoped to the specific flow you actually inspected.

## 4. Follow a behavior end to end

Before implementation, write down a short trace using this template:

```text
User or experiment input:
Entry point / command:
Main functions called (in order):
State or memory read:
External or optional dependency:
State or data written:
Relevant tests:
Expected behavior and failure cases:
```

For a CLI feature, begin at `main()` in `src/genesis/__main__.py` and follow the selected branch. For an API feature, find the route in `src/genesis/api/server.py`, then follow its call into the relevant service and tests. For an experiment, inspect the runner and success criteria before changing it. This prevents a design document or similarly named module from being mistaken for the active execution path.

## 5. Run the project safely

Use finite commands first:

```bash
python -m genesis demo
python -m genesis experiment 001
python -m genesis inspect
```

Other currently dispatched command families include `ui`, `exp001`, `benchmark`, `cple`, `cple-bench`, `cognitive-cycle`, `genesis-cycle`, `doc-sync`, and `test`. Check `src/genesis/__main__.py` for exact arguments and behavior before running one. Optional features may require their corresponding extras.

**Persistent-state caution:** some commands write to `data/`, including the continuous learning loop and experiment runners. Inspect the runner and its output paths first. Preserve any valuable local data, and do not assume generated results are disposable or isolated. The continuous loop runs until interrupted (Ctrl+C); it is not a quick smoke test. The UI binds to a local web server, so stop it when finished.

## 6. Make one testable change at a time

For each task:

1. **State the problem** as an observable behavior, not a broad ambition.
2. **Find the implementation and test** that own that behavior; trace callers and persisted state as needed.
3. **Record the baseline** and any existing failing checks.
4. **Choose the smallest change** that addresses the problem. Avoid broad rewrites and unrelated cleanup in the same patch.
5. **Add or adjust tests** for the expected result, boundaries, and a relevant failure case. For learning claims, test on examples not used to fit the candidate where the experiment permits it.
6. **Run targeted checks**, then the full suite and relevant lint/type checks.
7. **Inspect the diff and generated files**. Confirm that no database, benchmark output, credential, or unrelated formatting change was accidentally included.
8. **Update documentation** only where behavior, command usage, or the supported workflow changed. Mark plans as plans and benchmark results with their command, date/revision, and conditions.

When a check cannot be run, say why and leave it explicitly unverified rather than inferring success.

## 7. Use experiments as evidence, not decoration

The repository includes an experiment CLI (`python -m genesis experiment 001` through `006`) and standalone benchmark scripts. Before treating an experiment as evidence:

1. Read the runner to identify what it actually executes and what it persists.
2. Confirm its baseline, inputs, seed/control, and success metric.
3. Check whether evaluation examples are independent of training or candidate selection.
4. Run it from a clean or documented state where practical.
5. Inspect the produced result and compare it with the stated criterion.
6. Record failures, limitations, and reproducibility details alongside successes.

A unit test passing demonstrates the tested behavior under that test; it does not by itself establish general learning, autonomous research reliability, zero forgetting, or general intelligence. Keep evidence claims proportional to the evaluation performed.

## 8. Documentation map and cleanup rules

Use these as the maintained entry points:

- `README.md` — short project introduction, setup, common commands, and links.
- `docs/PROJECT_STATUS_AND_ROADMAP.md` — current prototype maturity, evidence limits, and next work.
- `docs/DEVELOPMENT_GUIDE.md` — onboarding and day-to-day contribution/tracking workflow.
- `docs/SYSTEM_DOCUMENTATION.md` — code navigation and system overview; verify specific statements against current code.
- `docs/CHANGELOG.md` — historical change log.
- `docs/LIVE_SYSTEM_STATUS.md` — generated source-directory inventory, not runtime health; regenerate with `python -m genesis doc-sync` and review the result.

Other files in `docs/` are supporting design or research notes. Their architecture, benchmark, and capability descriptions may be aspirational or historical; use the status document and current source/tests to distinguish plans from verified behavior. Do not add another overlapping overview when a focused update to an existing canonical document will do.

## 9. Copyable work tracker

Use this checklist in an issue, pull request, or milestone notes. Keep each item concrete and update it as work progresses.

```markdown
## Goal
- Observable problem:
- Intended outcome:
- Out of scope:

## Investigation
- [ ] Read the relevant implementation and caller path
- [ ] Read the nearest tests and documentation
- [ ] Record baseline command and result
- [ ] Identify persistent state / optional dependencies

## Implementation
- [ ] Make the smallest scoped change
- [ ] Add or update tests for behavior and edge cases
- [ ] Update canonical documentation if behavior or usage changed

## Verification
- [ ] Targeted tests: `...` — result:
- [ ] Full tests: `pytest -q` — result:
- [ ] Ruff: `ruff check .` and `ruff format --check .` — result:
- [ ] Mypy: `mypy src tests` — result:
- [ ] Review diff and generated/data files

## Outcome
- Evidence and limitations:
- Known follow-up:
```

## 10. First-pass repository work sequence

For a new contributor or a broad maintenance pass, work in this order rather than starting with a rewrite:

- [ ] Complete setup and record the current test/lint/type-check baseline.
- [ ] Verify README commands against `src/genesis/__main__.py` and correct only concrete mismatches.
- [ ] Choose one user-visible path and trace it from entry point through tests and state writes.
- [ ] Identify documentation that duplicates or contradicts that path; consolidate the maintained entry point and mark dated evidence as historical.
- [ ] Make one small fix or documentation clarification, with tests where behavior is affected.
- [ ] Re-run checks, record exact results, and list unresolved questions for the next task.

This sequence creates a verifiable picture of what works in the current checkout without confusing the project's long-term research goals with demonstrated behavior.
