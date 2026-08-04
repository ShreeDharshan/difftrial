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
revision inspection, temporary detached worktrees, one-file evidence overlays, and
structured trusted-local pytest execution. It now also evaluates and orchestrates
the bounded transition fail-closed and renders deterministic Markdown/experimental
JSON reports; CLI commands are not implemented.

## Development

Run the tests with:

```shell
python -m pytest
```
