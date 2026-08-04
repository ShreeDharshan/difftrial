# DiffTrial

DiffTrial is a bounded red-to-green regression-transition verifier for Git
repositories. It checks one tracked evidence file against a committed base and
candidate revision: the base must fail for the expected deterministic reason, the
candidate must pass, and selected shared regression tests must not regress.

This is bounded evidence, not proof of complete correctness.

## Install

Once `0.1.0` is published:

```shell
python -m pip install difftrial
```

From a source checkout:

```shell
python -m pip install .
```

## Example

Run from a clean repository whose candidate is committed at `HEAD`:

```shell
difftrial verify --base base --evidence tests/test_selected.py \
  --test-id tests/test_selected.py::test_value \
  --outcome failed --exception-category AssertionError \
  --assertion-signature "assert value() == 2" \
  --regression tests/test_regression.py
```

The same tracked evidence is overlaid onto the base worktree and tested with the
same supplied interpreter and environment. A successful run emits a report such
as:

```text
# DiffTrial verification report
- Verdict: VERIFIED_TRANSITION
```

The baseline failure contract is matched exactly by phase and outcome, with
optional exception category, assertion signature, and output fragments.

Exit codes are 0 for a verified transition, 1 for a completed but unverified
transition, 2 for usage or input errors, and 3 for expected operational or
infrastructure failures.

## Boundaries

DiffTrial supports Python 3.11–3.13 on POSIX systems. macOS is locally verified;
Linux CI is pending its first hosted run. Windows is unverified and unsupported
for v0.1. Execution is trusted-local-only and is not a sandbox: do not run code
the operator does not trust.

The candidate tree must be clean and committed. v0.1 applies exactly one tracked
candidate evidence file to the base. Reports may contain absolute paths, repository
details, and captured test output. The Python API and experimental JSON schema may
change before 1.0.

## Development

```shell
python -m pytest
```
