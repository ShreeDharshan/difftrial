"""Deterministic Markdown and experimental JSON reports for one verification run."""

from __future__ import annotations

from enum import Enum
import json
import re
import unicodedata

from .models import (
    BaselineExpectation,
    MismatchIssue,
    OverallVerdict,
    PytestPhase,
    StructuredObservation,
)
from .orchestration import (
    VerificationExecutionStage,
    VerificationRun,
)
from .pytest_execution import PytestExecutionResult
from .regression import RegressionComparison, SharedTestTransition


EXPERIMENTAL_REPORT_SCHEMA_VERSION = "difftrial.report.experimental.v1"
_MARKDOWN_EXCERPT_LIMIT = 512
_NOT_ESTABLISHED = (
    "complete correctness",
    "untested edge cases",
    "independent evidence authorship",
    "independent evidence review",
    "hostile-code isolation",
    "dependency or environment equivalence beyond the recorded interpreter",
    "absence of behavioral changes outside the selected regression tests",
)
_STAGES = (
    (VerificationExecutionStage.BASE_TARGETED, "base_targeted_execution"),
    (VerificationExecutionStage.CANDIDATE_TARGETED, "candidate_targeted_execution"),
    (VerificationExecutionStage.BASE_REGRESSION, "base_regression_execution"),
    (VerificationExecutionStage.CANDIDATE_REGRESSION, "candidate_regression_execution"),
)


def _require_run(run: object) -> VerificationRun:
    if not isinstance(run, VerificationRun):
        raise TypeError("run must be a VerificationRun value")
    return run


def _enum_value(value: Enum) -> str:
    return str(value.value)


def _observation_payload(observation: StructuredObservation) -> dict[str, object]:
    return {
        "test_id": observation.test_id,
        "phase": _enum_value(observation.phase),
        "outcome": _enum_value(observation.outcome),
        "exception_category": observation.exception_category,
        "assertion_signature": observation.assertion_signature,
        "output": observation.output,
    }


def _stage_payload(
    stage: VerificationExecutionStage,
    execution: PytestExecutionResult,
) -> dict[str, object]:
    return {
        "stage": _enum_value(stage),
        "status": _enum_value(execution.status),
        "returncode": execution.returncode,
        "collection_completed": execution.collection_completed,
        "execution_completed": execution.execution_completed,
        "observations": [
            _observation_payload(observation)
            for observation in execution.observations
        ],
        "stdout": execution.stdout,
        "stderr": execution.stderr,
    }


def _expectation_payload(expectation: BaselineExpectation) -> dict[str, object]:
    return {
        "test_id": expectation.test_id,
        "phase": _enum_value(expectation.phase),
        "outcome": _enum_value(expectation.outcome),
        "exception_category": expectation.exception_category,
        "assertion_signature": expectation.assertion_signature,
        "required_output_fragments": list(expectation.required_output_fragments),
        "forbidden_output_fragments": list(expectation.forbidden_output_fragments),
    }


def _issue_payload(issue: MismatchIssue) -> dict[str, object]:
    return {
        "code": _enum_value(issue.code),
        "expected": issue.expected,
        "observed": issue.observed,
        "fragment": issue.fragment,
    }


def _baseline_payload(run: VerificationRun) -> dict[str, object]:
    baseline = run.evaluation.baseline
    return {
        "result": _enum_value(baseline.result),
        "issues": [_issue_payload(issue) for issue in baseline.issues],
    }


def _regression_payload(comparison: RegressionComparison) -> dict[str, object]:
    return {
        "result": _enum_value(comparison.result),
        "shared_transitions": [
            {
                "test_id": transition.test_id,
                "base_outcome": _enum_value(transition.base_outcome),
                "candidate_outcome": _enum_value(transition.candidate_outcome),
            }
            for transition in comparison.shared_transitions
        ],
        "added_test_ids": list(comparison.added_test_ids),
        "removed_test_ids": list(comparison.removed_test_ids),
        "inconclusive_reasons": [
            _enum_value(reason) for reason in comparison.inconclusive_reasons
        ],
    }


def _overall_meaning(verdict: OverallVerdict) -> str:
    if verdict is OverallVerdict.VERIFIED_TRANSITION:
        return (
            "The selected bounded transition met the recorded baseline, candidate, "
            "and regression conditions."
        )
    return "The selected bounded transition was not verified."


def _payload(run: VerificationRun) -> dict[str, object]:
    run = _require_run(run)
    selection = run.selection
    overlay = run.overlay
    return {
        "schema_version": EXPERIMENTAL_REPORT_SCHEMA_VERSION,
        "stability": "experimental",
        "overall": {
            "verdict": _enum_value(run.evaluation.verdict),
            "meaning": _overall_meaning(run.evaluation.verdict),
        },
        "bounded_meaning": (
            "This is bounded transition evidence, not proof of complete correctness."
        ),
        "revision_provenance": {
            "repository_root": str(selection.repository_root),
            "requested_base_ref": selection.requested_base_ref,
            "base_tip_sha": selection.base_tip_sha,
            "merge_base_sha": selection.merge_base_sha,
            "candidate_head_sha": selection.candidate_head_sha,
        },
        "evidence": {
            "relative_path": overlay.relative_path,
            "sha256": overlay.sha256,
            "byte_size": overlay.byte_size,
            "base_existed": overlay.base_existed,
            "candidate_executable": overlay.candidate_executable,
            "size_limit_bytes": run.evidence_size_limit,
        },
        "baseline_expectation": _expectation_payload(run.expectation),
        "execution_provenance": {
            "python_executable": run.python_executable,
            "targeted_pytest_args": list(run.targeted_pytest_args),
            "regression_pytest_args": list(run.regression_pytest_args),
            "timeout": run.timeout,
            "output_limit": run.output_limit,
            "execution_mode": "trusted-local",
        },
        "execution_stages": [
            _stage_payload(stage, getattr(run, field_name))
            for stage, field_name in _STAGES
        ],
        "baseline_evaluation": _baseline_payload(run),
        "candidate_result": _enum_value(run.evaluation.candidate),
        "regression": _regression_payload(run.evaluation.regression),
        "evidence_provenance": {
            "authorship": "unknown",
            "approval": "unknown",
        },
        "not_established": list(_NOT_ESTABLISHED),
    }


def render_json_report(run: VerificationRun) -> str:
    """Render one complete verification run as experimental JSON."""

    rendered = json.dumps(
        _payload(_require_run(run)),
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
    )
    utf8_safe = "".join(
        f"\\u{ord(character):04x}"
        if unicodedata.category(character) == "Cs"
        else character
        for character in rendered
    )
    return utf8_safe + "\n"


def _markdown_value(value: object) -> str:
    def markdown_safe(item: object) -> object:
        if isinstance(item, str):
            return _sanitize_diagnostic(item)
        if isinstance(item, (list, tuple)):
            return [markdown_safe(part) for part in item]
        if isinstance(item, dict):
            return {
                markdown_safe(key): markdown_safe(part)
                for key, part in item.items()
            }
        return item

    encoded = json.dumps(
        markdown_safe(value),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    encoded = re.sub(
        r"([A-Za-z][A-Za-z0-9+.-]{1,31})://",
        r"\1\\://",
        encoded,
    )
    markdown_specials = set(r"\`*[]()#|{}<>&~>")
    return "".join(
        f"\\{character}" if character in markdown_specials else character
        for character in encoded
    )


def _sanitize_diagnostic(value: str) -> str:
    rendered: list[str] = []
    for character in value:
        if character == "\n":
            rendered.append("\n")
        elif character == "\t":
            rendered.append(r"\t")
        elif unicodedata.category(character) in {"Cc", "Cf", "Cs", "Zl", "Zp"}:
            rendered.append(f"\\u{ord(character):04x}")
        else:
            rendered.append(character)
    return "".join(rendered)


def _diagnostic_fence(value: str) -> str:
    safe_value = _sanitize_diagnostic(value)
    runs = [len(run) for run in re.findall(r"`+", safe_value)]
    fence = "`" * max(3, max(runs, default=0) + 1)
    return f"{fence}\n{safe_value}\n{fence}"


def _diagnostic_lines(label: str, value: str) -> list[str]:
    if not value:
        return [f"- {label}: empty"]
    excerpt = value[:_MARKDOWN_EXCERPT_LIMIT]
    truncated = len(value) > _MARKDOWN_EXCERPT_LIMIT
    return [
        f"- {label} excerpt (truncated: {_markdown_value(truncated)}):",
        _diagnostic_fence(excerpt),
    ]


def _append_id_list(lines: list[str], label: str, values: tuple[str, ...]) -> None:
    lines.append(f"- {label}:")
    if not values:
        lines.append("  - none")
        return
    for value in values:
        lines.append(f"  - {_markdown_value(value)}")


def _introduced_transitions(
    run: VerificationRun,
) -> tuple[SharedTestTransition, ...]:
    comparison = run.evaluation.regression
    return tuple(
        transition
        for transition in comparison.shared_transitions
        if (
            transition.base_outcome.value == "passed"
            and transition.candidate_outcome.value in {"failed", "error", "skipped"}
        )
    )


def _markdown_report(run: VerificationRun) -> str:
    run = _require_run(run)
    selection = run.selection
    overlay = run.overlay
    baseline = run.evaluation.baseline
    regression = run.evaluation.regression
    lines = [
        "# DiffTrial verification report",
        f"- Verdict: {run.evaluation.verdict.value}",
        f"- Meaning: {_markdown_value(_overall_meaning(run.evaluation.verdict))}",
        "- This is bounded transition evidence, not proof of complete correctness.",
        "",
        "## Revision provenance",
        f"- Repository root: {_markdown_value(str(selection.repository_root))}",
        f"- Requested base ref: {_markdown_value(selection.requested_base_ref)}",
        f"- Base-tip SHA: {_markdown_value(selection.base_tip_sha)}",
        f"- Merge-base SHA: {_markdown_value(selection.merge_base_sha)}",
        f"- Candidate SHA: {_markdown_value(selection.candidate_head_sha)}",
        "",
        "## Evidence",
        f"- Path: {_markdown_value(overlay.relative_path)}",
        f"- SHA-256: {_markdown_value(overlay.sha256)}",
        f"- Size: {_markdown_value(overlay.byte_size)} bytes",
        f"- Existed on base: {_markdown_value(overlay.base_existed)}",
        f"- Candidate executable: {_markdown_value(overlay.candidate_executable)}",
        f"- Size limit: {_markdown_value(run.evidence_size_limit)} bytes",
        "",
        "## Baseline",
        f"- Result: {baseline.result.value}",
        f"- Expected test ID: {_markdown_value(run.expectation.test_id)}",
        f"- Expected phase: {run.expectation.phase.value}",
        f"- Expected outcome: {run.expectation.outcome.value}",
        f"- Expected exception category: {_markdown_value(run.expectation.exception_category)}",
        f"- Expected assertion signature: {_markdown_value(run.expectation.assertion_signature)}",
        f"- Required fragments: {_markdown_value(list(run.expectation.required_output_fragments))}",
        f"- Forbidden fragments: {_markdown_value(list(run.expectation.forbidden_output_fragments))}",
        "- Mismatch issues:",
    ]
    if not baseline.issues:
        lines.append("  - none")
    else:
        for issue in baseline.issues:
            lines.append(
                "  - "
                f"code={issue.code.value} "
                f"expected={_markdown_value(issue.expected)} "
                f"observed={_markdown_value(issue.observed)} "
                f"fragment={_markdown_value(issue.fragment)}"
            )

    lines.extend(
        [
            "",
            "## Candidate",
            f"- Result: {run.evaluation.candidate.value}",
            "",
            "## Regression",
            f"- Result: {regression.result.value}",
            f"- Shared-test count: {_markdown_value(len(regression.shared_transitions))}",
            "- Introduced regressions:",
        ]
    )
    introduced = _introduced_transitions(run)
    if not introduced:
        lines.append("  - none")
    else:
        for transition in introduced:
            lines.append(
                "  - "
                f"ID={_markdown_value(transition.test_id)} "
                f"base={transition.base_outcome.value} "
                f"candidate={transition.candidate_outcome.value}"
            )
    _append_id_list(lines, "Added test IDs", regression.added_test_ids)
    _append_id_list(lines, "Removed test IDs", regression.removed_test_ids)
    lines.append("- Inconclusive reasons:")
    if not regression.inconclusive_reasons:
        lines.append("  - none")
    else:
        lines.extend(
            f"  - {reason.value}"
            for reason in regression.inconclusive_reasons
        )

    lines.extend(
        [
            "",
            "## Execution",
            f"- Interpreter: {_markdown_value(run.python_executable)}",
            f"- Targeted pytest arguments: {_markdown_value(list(run.targeted_pytest_args))}",
            f"- Regression pytest arguments: {_markdown_value(list(run.regression_pytest_args))}",
            f"- Timeout: {_markdown_value(run.timeout)} seconds",
            f"- Output limit: {_markdown_value(run.output_limit)} bytes",
            "- Mode: \"trusted-local\"",
        ]
    )
    for stage, field_name in _STAGES:
        execution = getattr(run, field_name)
        lines.extend(
            [
                "",
                f"### {stage.value}",
                f"- Status: {execution.status.value}",
                f"- Return code: {_markdown_value(execution.returncode)}",
                f"- Collection completed: {_markdown_value(execution.collection_completed)}",
                f"- Execution completed: {_markdown_value(execution.execution_completed)}",
            ]
        )
        for observation in execution.observations:
            if observation.output:
                lines.append(
                    "- Observation output for "
                    f"ID={_markdown_value(observation.test_id)} "
                    f"phase={observation.phase.value}:"
                )
                lines.extend(_diagnostic_lines("output", observation.output))
        lines.extend(_diagnostic_lines("stdout", execution.stdout))
        lines.extend(_diagnostic_lines("stderr", execution.stderr))

    lines.extend(
        [
            "",
            "## Evidence provenance",
            "- Authorship: \"unknown\"",
            "- Approval: \"unknown\"",
            "",
            "## Not established",
        ]
    )
    lines.extend(f"- {item}" for item in _NOT_ESTABLISHED)
    return "\n".join(lines) + "\n"


def render_markdown_report(run: VerificationRun) -> str:
    """Render one complete verification run as safe deterministic Markdown."""

    return _markdown_report(_require_run(run))


__all__ = [
    "EXPERIMENTAL_REPORT_SCHEMA_VERSION",
    "render_json_report",
    "render_markdown_report",
]
