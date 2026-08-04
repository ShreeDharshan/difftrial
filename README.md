# Witness

Witness is a provisional Python tool for checking a bounded regression transition
between a known failing baseline and a candidate revision.

The intended red-to-green check uses identical selected evidence: the baseline
must fail for the expected deterministic reason, the candidate must pass, and
shared regression tests must not move from pass to fail. This is bounded evidence,
not proof of complete correctness.

The name “Witness” and the `witness` package are provisional and must not be
published as a package or public service.

Version 0.1 is trusted-local-only. It does not claim to sandbox executed code.

## Current scope

This slice contains immutable models, deterministic comparison, read-only Git
revision inspection, temporary detached worktrees, one-file evidence overlays,
structured trusted-local pytest execution, fail-closed evaluation/orchestration,
deterministic reports, and the `verify` CLI command.

## CLI

From a clean local repository:

```shell
witness verify --base base --evidence tests/test_selected.py \
  --test-id tests/test_selected.py::test_value \
  --regression tests/test_regression.py
```

Exit code 0 means the bounded transition was verified, 1 means it completed but
was not verified, and 3 means an expected operational failure occurred. Usage and
input errors use exit code 2. The name and JSON report schema remain provisional
and experimental.

## Development

Run the tests with:

```shell
python -m pytest
```
