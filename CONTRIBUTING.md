# Contributing

This repository uses scientific, technical and impersonal language in issues,
commits, pull requests and documentation.

## Language rules

- Describe systems, evidence and constraints, not people.
- Do not write “X decided”, “we chose”, “I recommend” or any personal
  attribution of a decision.
- Prefer: “The current implementation uses…”, “The constraint is…”, “The
  proposed change…”.
- No first-person singular. Avoid first-person plural unless the repository
  already uses it for the project team.
- No marketing adjectives without a measurement.
- No emojis, generated-text signatures, “as an AI”, “co-authored-by” or model
  trailers.
- Define acronyms and units. State support, resolution and CRS where relevant.
- Separate observation from interpretation and state what a result does not
  show.

## Issue anatomy

Every issue contains these sections. Keep the heading and write `N/A` with one
sentence when a section does not apply.

1. **Context** — commit, version, paths, why the issue exists now.
2. **Current state** — implementation and tests that already exist.
3. **Problem** — observable gap and consequence.
4. **Proposed solution** — concrete steps and alternatives considered.
5. **Acceptance criteria** — binary, testable checkboxes.
6. **Test plan** — unit, integration, regression or manual tests; fixture names.
7. **Failure cases and expected behaviour** — a table of failure mode and
   required error, warning or fallback.
8. **Performance measurement** — dataset, hardware, metric, repetitions,
   target or baseline.
9. **Risks and limitations** — scientific, technical, licence and maintenance.
10. **Dependencies** — issue links, services, data, credentials, packages.
11. **Definition of done** — code, tests, documentation, changelog, review, no
    secrets or data committed.
12. **References** — files, commits, papers, standards.

The issue must name the primary test that fails before the change and passes
after it.

## Definition of Ready

An issue is ready for implementation when the scope and non-goals are written,
data/licence/credentials are available or explicitly blocked, a benchmark
fixture exists when performance is claimed, the primary test is named, the
acceptance criteria are testable, and labels, milestone and dependencies are
set.

## Commit messages

- Imperative subject, at most 72 characters.
- Body: why the change is needed, what changed, test evidence and performance
  evidence when relevant.
- No personal attribution, no “decided by”, no generated-text trailer.
- One commit should correspond to one reviewable change.

Examples:

```text
Add kNNDM fold assignment

Implement distance-matched folds for the projected sample and prediction
geometry. Add synthetic tests for fold coverage, maxp and random fallback.
Benchmark: 100k samples in 4.1 s, 110 MB traced memory.
```

```text
Fix empty fold in kNNDM assignment

Use cumulative component boundaries so equal-sized groups map to distinct
folds. Regression test covers three components and three folds.
```

## Pull requests

Use the pull-request template. A pull request must:

- link the issue with `Closes #N`;
- list the exact test commands and results;
- include a performance table when a runtime path changed;
- confirm data licence and credential handling;
- state limitations or negative results.

A release follows [docs/RELEASING.md](docs/RELEASING.md).

## Code layout

The subpackages are layers, from the bottom: `base`; `geo`, `lidar` and
`catalog`; `data`; `methods`; `experiments`; `maps`; `figures`; `cli`. A
module imports only from its own layer or a lower one, and no module passes
600 lines (`tests/test_architecture.py`). What each subpackage and module
holds is said at its top, in its docstring; `cli/__init__.py` lists the
command modules by group. The tables a landscape build writes are described
in [docs/DATA.md](docs/DATA.md).

Comments that cite `SPEC_v1` with a section number refer to the internal
specification the version 1 tools were built from; it is not part of this
repository.

## Tests and performance

Every commit passes the three checks that CI runs:

```bash
python -m pytest -q -m "not integration" --cov=structure_from_embeddings --cov-report=term --cov-fail-under=85
python -m ruff check src tests scripts
python -m mypy
```

CI installs `.[dev,all]` on Linux and Windows with Python 3.11, 3.12 and
3.13; the job fails on a lint finding, a type error, a failed test or a
coverage below the threshold.

- Add a regression test for every bug fix.
- Add a positive and a negative case for every new validation rule.
- Mark live tests with `pytest.mark.integration` and gate them with
  `SFE_RUN_LIVE=1`.
- Record wall time, CPU time and peak memory for performance-sensitive changes.
- Label provisional targets as provisional.
- On a shared machine, run with `OMP_NUM_THREADS=1` (and `MKL_NUM_THREADS=1`,
  `OPENBLAS_NUM_THREADS=1`).

### Test layout

- Module tests mirror the package: the tests of
  `src/structure_from_embeddings/<layer>/<module>.py` are in
  `tests/<layer>/test_<module>.py` (`tests/base/`, `tests/geo/`,
  `tests/lidar/`, `tests/catalog/`, `tests/data/`, `tests/methods/`,
  `tests/experiments/` with `structure/`, `tests/maps/`, `tests/figures/`,
  `tests/cli/`). A test moves with the code it tests, in the same commit.
- Cross-cutting tests stay at the top of `tests/`: the layering rules
  (`test_architecture.py`), the registries (`test_registries.py`), the
  ArcGIS toolbox (`test_arcgis_toolbox.py` and the other `test_arcgis_*.py`),
  CI and governance, and the
  documentation (`test_docs.py`); `golden/` and `integration/` are folders of
  their own.
- Every test folder is a package (an empty `__init__.py`), so that two test
  files with the same name in different folders do not collide.
- CLI tests run the commands through Typer's `CliRunner` and compare messages
  through `tests/cli/helpers.plain`, which drops the box that rich draws
  around usage errors.

### Files that pin results

- `tests/golden/expected/*.csv` pin the numbers of the core experiments
  (`tests/golden/test_golden.py`). They are rewritten only by
  `python scripts/refresh_golden.py --case NAME --write`, in a commit that
  says why the numbers moved.
- `tests/registries.lock` pins the content of every committed registry; a
  registry behind documented results changes only with
  `python scripts/refresh_registry_lock.py` and the reason in the commit.
- `docs/CLI.md` is generated by `python scripts/cli_reference.py`; run it after
  a change to a command (`tests/test_docs.py` fails until then).

### Refactors: the regression harness

A change meant to keep every output (a move, a split, a rename) is also
checked with the regression harness, which is kept outside the repository
(`golden/`: `harness.py`, `compare.py`, the frozen model files, the baselines
and the plan of the refactor steps; its `README.md` has the full gate). It
runs every command on synthetic inputs and records outputs, exit codes, the
CLI parameters and the library defaults; `compare.py` then compares the run
with the baseline:

```bash
python golden/harness.py --src src --out golden/new_<step> --cli new \
    --step <step> --plan golden/plan.json --reuse-inputs
python golden/compare.py golden/baseline_<commit> golden/new_<step> <flags of the step> --verbose
```

The comparison must end with `RESULT: OK`. A difference the change makes on
purpose is listed, before the run, as an expected line of the step
(`golden/expected/<step>.tsv`), and every line of that file must be used; a
renamed or removed name or option is declared in the step's entry of
`golden/plan.json`.

## Security and data

- Never commit credentials, tokens, personal data or restricted data.
- Use environment variables or the user-level configuration directory.
- Do not paste secrets into issues, logs or pull requests.
- Check the licence before adding data or code from another project.
- Keep downloaded data outside the repository.
