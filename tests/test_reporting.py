from dataclasses import replace
import json
from pathlib import Path

import pytest

from difftrial import (
    BaselineExpectation,
    BaselineResult,
    CandidateResult,
    EvidenceOverlay,
    EXPERIMENTAL_REPORT_SCHEMA_VERSION,
    ObservedOutcome,
    OverallVerdict,
    PytestExecutionResult,
    PytestExecutionStatus,
    PytestPhase,
    RegressionResult,
    RevisionSelection,
    StructuredObservation,
    VerificationRun,
    evaluate_transition,
    render_json_report,
    render_markdown_report,
)


TEST_ID = "tests/test_selected.py::test_value"
SHARED_ID = "tests/test_shared.py::test_shared"
INTRODUCED_ID = "tests/test_changed.py::test_changed"
ADDED_ID = "tests/test_added.py::test_added"
REMOVED_ID = "tests/test_removed.py::test_removed"
_RETURN_CODES = {
    PytestExecutionStatus.SUCCESS: 0,
    PytestExecutionStatus.TEST_FAILURE: 1,
    PytestExecutionStatus.COLLECTION_FAILURE: 2,
    PytestExecutionStatus.PYTEST_INTERNAL_FAILURE: 3,
    PytestExecutionStatus.PYTEST_USAGE_FAILURE: 4,
    PytestExecutionStatus.NO_TESTS_COLLECTED: 5,
    PytestExecutionStatus.INTERRUPTED: 2,
}


def observation(
    test_id: str,
    phase: PytestPhase,
    outcome: ObservedOutcome,
    *,
    exception_category: str | None = None,
    assertion_signature: str | None = None,
    output: str = "",
) -> StructuredObservation:
    return StructuredObservation(
        test_id,
        phase,
        outcome,
        exception_category,
        assertion_signature,
        output,
    )


def lifecycle(
    test_id: str,
    call_outcome: ObservedOutcome = ObservedOutcome.PASSED,
    *,
    exception_category: str | None = None,
    assertion_signature: str | None = None,
    output: str = "",
) -> tuple[StructuredObservation, ...]:
    return (
        observation(test_id, PytestPhase.COLLECTION, ObservedOutcome.PASSED),
        observation(test_id, PytestPhase.SETUP, ObservedOutcome.PASSED),
        observation(
            test_id,
            PytestPhase.CALL,
            call_outcome,
            exception_category=exception_category,
            assertion_signature=assertion_signature,
            output=output,
        ),
        observation(test_id, PytestPhase.TEARDOWN, ObservedOutcome.PASSED),
    )


def execution(
    observations: tuple[StructuredObservation, ...],
    status: PytestExecutionStatus,
    *,
    collection_completed: bool = True,
    execution_completed: bool = True,
    stdout: str = "",
    stderr: str = "",
) -> PytestExecutionResult:
    return PytestExecutionResult(
        status=status,
        observations=observations,
        collection_completed=collection_completed,
        execution_completed=execution_completed,
        returncode=_RETURN_CODES[status],
        stdout=stdout,
        stderr=stderr,
    )


def report_run(
    *,
    baseline_mode: str = "match",
    candidate_mode: str = "pass",
    regression_mode: str = "pass",
    dynamic: bool = False,
) -> VerificationRun:
    test_id = (
        "tests/`selected`::# heading\n<script>"
        if dynamic
        else TEST_ID
    )
    expectation = BaselineExpectation(
        test_id=test_id,
        phase=PytestPhase.CALL,
        outcome=ObservedOutcome.FAILED,
        exception_category="AssertionError",
        assertion_signature="assert value == 2",
        required_output_fragments=("needle",),
        forbidden_output_fragments=("forbidden",),
    )
    diagnostic = (
        "diagnostic ``` <b> &\x1b[31m\n# injected\n" + "x" * 900
        if dynamic
        else "needle"
    )
    if baseline_mode == "match":
        base_call = lifecycle(
            test_id,
            ObservedOutcome.FAILED,
            exception_category="AssertionError",
            assertion_signature="assert value == 2",
            output=diagnostic,
        )
        base_status = PytestExecutionStatus.TEST_FAILURE
    elif baseline_mode == "pass":
        base_call = lifecycle(test_id, ObservedOutcome.PASSED)
        base_status = PytestExecutionStatus.SUCCESS
    else:
        base_call = lifecycle(
            test_id,
            ObservedOutcome.FAILED,
            exception_category="TypeError",
            assertion_signature="wrong signature",
            output="needle forbidden",
        )
        base_status = PytestExecutionStatus.TEST_FAILURE
    base_targeted = execution(
        base_call,
        base_status,
        stdout=diagnostic if dynamic else "",
        stderr="stderr café λ" if dynamic else "",
    )

    if candidate_mode == "pass":
        candidate_targeted = execution(
            lifecycle(test_id),
            PytestExecutionStatus.SUCCESS,
        )
    elif candidate_mode == "fail":
        candidate_targeted = execution(
            lifecycle(test_id, ObservedOutcome.FAILED),
            PytestExecutionStatus.TEST_FAILURE,
        )
    else:
        candidate_targeted = execution(
            (),
            PytestExecutionStatus.NO_TESTS_COLLECTED,
            collection_completed=False,
            execution_completed=False,
        )

    if regression_mode == "pass":
        base_regression_observations = lifecycle(SHARED_ID)
        candidate_regression_observations = (
            lifecycle(SHARED_ID) + lifecycle(ADDED_ID)
        )
        base_regression = execution(
            base_regression_observations,
            PytestExecutionStatus.SUCCESS,
        )
        candidate_regression = execution(
            candidate_regression_observations,
            PytestExecutionStatus.SUCCESS,
        )
    elif regression_mode == "introduced":
        base_regression_observations = (
            lifecycle(SHARED_ID)
            + lifecycle(INTRODUCED_ID)
            + lifecycle(REMOVED_ID)
        )
        candidate_regression_observations = (
            lifecycle(SHARED_ID)
            + lifecycle(INTRODUCED_ID, ObservedOutcome.FAILED)
            + lifecycle(ADDED_ID)
        )
        base_regression = execution(
            base_regression_observations,
            PytestExecutionStatus.SUCCESS,
        )
        candidate_regression = execution(
            candidate_regression_observations,
            PytestExecutionStatus.TEST_FAILURE,
        )
    else:
        base_regression = execution(
            lifecycle(SHARED_ID),
            PytestExecutionStatus.SUCCESS,
        )
        candidate_regression = execution(
            lifecycle(SHARED_ID),
            PytestExecutionStatus.SUCCESS,
            execution_completed=False,
        )

    selection = RevisionSelection(
        repository_root=Path("/tmp/项目/\n# repository [link](https://evil)"),
        requested_base_ref="base\n# ref [link](https://evil)",
        base_tip_sha="1" * 40,
        merge_base_sha="2" * 40,
        candidate_head_sha="3" * 40,
    )
    overlay = EvidenceOverlay(
        relative_path="tests/`evidence`<x>.py",
        sha256="a" * 64,
        byte_size=12,
        base_existed=False,
        candidate_executable=False,
        size_limit_bytes=4096,
    )
    evaluation = evaluate_transition(
        expectation,
        base_targeted,
        candidate_targeted,
        base_regression,
        candidate_regression,
    )
    return VerificationRun(
        selection=selection,
        expectation=expectation,
        overlay=overlay,
        python_executable="/opt/Python Café/bin/python",
        targeted_pytest_args=("-q", "tests/test_selected.py::test_value", "--strict-markers"),
        regression_pytest_args=("-q", "tests"),
        timeout=12.5,
        output_limit=8192,
        evidence_size_limit=4096,
        base_targeted_execution=base_targeted,
        candidate_targeted_execution=candidate_targeted,
        base_regression_execution=base_regression,
        candidate_regression_execution=candidate_regression,
        evaluation=evaluation,
    )


def test_repeated_reports_are_deterministic_and_have_fixed_json_shape() -> None:
    run = report_run()
    first_json = render_json_report(run)
    first_markdown = render_markdown_report(run)
    assert first_json == render_json_report(run)
    assert first_markdown == render_markdown_report(run)
    assert "VERIFIED_TRANSITION" in first_markdown
    assert first_json.endswith("\n")
    assert not first_json.endswith("\n\n")
    payload = json.loads(first_json)
    assert set(payload) == {
        "baseline_evaluation",
        "baseline_expectation",
        "bounded_meaning",
        "candidate_result",
        "evidence",
        "evidence_provenance",
        "execution_provenance",
        "execution_stages",
        "not_established",
        "overall",
        "regression",
        "revision_provenance",
        "schema_version",
        "stability",
    }
    assert payload["schema_version"] == EXPERIMENTAL_REPORT_SCHEMA_VERSION
    assert payload["stability"] == "experimental"
    assert payload["overall"]["verdict"] == OverallVerdict.VERIFIED_TRANSITION.value
    assert payload["bounded_meaning"] == (
        "This is bounded transition evidence, not proof of complete correctness."
    )


def test_json_contains_complete_structured_execution_and_provenance() -> None:
    payload = json.loads(render_json_report(report_run()))

    assert payload["execution_provenance"]["targeted_pytest_args"] == [
        "-q",
        "tests/test_selected.py::test_value",
        "--strict-markers",
    ]
    assert payload["execution_provenance"]["regression_pytest_args"] == [
        "-q",
        "tests",
    ]
    assert payload["execution_provenance"]["execution_mode"] == "trusted-local"
    assert payload["evidence_provenance"] == {
        "authorship": "unknown",
        "approval": "unknown",
    }
    assert payload["revision_provenance"]["merge_base_sha"] == "2" * 40
    assert payload["revision_provenance"]["candidate_head_sha"] == "3" * 40
    assert payload["evidence"]["size_limit_bytes"] == 4096
    assert [stage["stage"] for stage in payload["execution_stages"]] == [
        "base_targeted",
        "candidate_targeted",
        "base_regression",
        "candidate_regression",
    ]
    assert {
        observation["phase"]
        for observation in payload["execution_stages"][0]["observations"]
    } == {"collection", "setup", "call", "teardown"}
    assert all(
        isinstance(observation["outcome"], str)
        for stage in payload["execution_stages"]
        for observation in stage["observations"]
    )


def test_json_preserves_mismatch_details_regression_changes_and_limitations() -> None:
    mismatch = json.loads(
        render_json_report(report_run(baseline_mode="mismatch"))
    )
    issue_codes = [issue["code"] for issue in mismatch["baseline_evaluation"]["issues"]]
    assert issue_codes == [
        "exception_category_mismatch",
        "assertion_signature_mismatch",
        "forbidden_fragment_present",
    ]
    assert mismatch["baseline_evaluation"]["issues"][-1]["fragment"] == "forbidden"

    introduced = json.loads(
        render_json_report(report_run(regression_mode="introduced"))
    )
    assert introduced["candidate_result"] == CandidateResult.CANDIDATE_PASS.value
    assert introduced["regression"]["result"] == RegressionResult.REGRESSION_INTRODUCED.value
    assert introduced["regression"]["added_test_ids"] == [ADDED_ID]
    assert introduced["regression"]["removed_test_ids"] == [REMOVED_ID]
    changed_transition = next(
        item
        for item in introduced["regression"]["shared_transitions"]
        if item["test_id"] == INTRODUCED_ID
    )
    assert changed_transition["candidate_outcome"] == "failed"

    inconclusive = json.loads(
        render_json_report(report_run(regression_mode="inconclusive"))
    )
    assert inconclusive["regression"]["result"] == RegressionResult.REGRESSION_INCONCLUSIVE.value
    assert inconclusive["regression"]["inconclusive_reasons"] == ["incomplete_run"]
    assert set(inconclusive["not_established"]) >= {
        "complete correctness",
        "hostile-code isolation",
        "independent evidence authorship",
    }


def test_not_verified_markdown_reports_component_results_and_does_not_list_all_shared_passes() -> None:
    run = report_run(candidate_mode="fail", regression_mode="introduced")
    report = render_markdown_report(run)

    assert report.startswith("# DiffTrial verification report\n")
    assert "NOT_VERIFIED" in report
    assert "CANDIDATE_FAIL" in report
    assert "REGRESSION_INTRODUCED" in report
    assert "Shared-test count: 2" in report
    assert "tests/test_changed.py::test_changed" in report
    assert "tests/test_shared.py::test_shared" not in report
    assert "tests/test_added.py::test_added" in report
    assert "tests/test_removed.py::test_removed" in report
    assert "complete correctness" in report
    assert "hostile-code isolation" in report
    for limitation in json.loads(render_json_report(run))["not_established"]:
        assert limitation in report
    assert report.endswith("\n")
    assert not report.endswith("\n\n")


def test_markdown_dynamic_values_are_escaped_and_diagnostics_show_truncation() -> None:
    run = report_run(dynamic=True)
    report = render_markdown_report(run)

    assert "\n# heading" not in report
    assert "<script>" not in report
    assert "``` <b>" in report
    assert "truncated: true" in report
    assert "\\u001b" in report
    assert "```" in report
    assert "````" in report
    assert "https://evil" not in report

    payload = json.loads(render_json_report(run))
    base_stage = payload["execution_stages"][0]
    assert "diagnostic ``` <b>" in base_stage["stdout"]
    assert "café λ" in base_stage["stderr"]
    assert "\u001b[31m" in base_stage["observations"][2]["output"]
    assert "café" in render_json_report(run)


def test_reports_remain_utf8_encodable_with_surrogateescaped_text() -> None:
    run = report_run()
    selection = replace(
        run.selection,
        requested_base_ref="base-\udcff",
    )
    run = replace(run, selection=selection)

    json_report = render_json_report(run)
    markdown_report = render_markdown_report(run)

    assert json_report.encode("utf-8")
    assert markdown_report.encode("utf-8")
    assert "\\udcff" in json_report
    assert "\\\\udcff" in markdown_report
    assert json.loads(json_report)["revision_provenance"]["requested_base_ref"] == (
        "base-\udcff"
    )


def test_renderers_reject_invalid_inputs_and_do_not_write_files(tmp_path: Path) -> None:
    before = tuple(tmp_path.iterdir())
    with pytest.raises(TypeError):
        render_markdown_report(object())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        render_json_report(object())  # type: ignore[arg-type]
    assert tuple(tmp_path.iterdir()) == before


def test_baseline_pass_and_candidate_infrastructure_are_reported() -> None:
    baseline_pass = json.loads(
        render_json_report(report_run(baseline_mode="pass"))
    )
    assert baseline_pass["overall"]["verdict"] == OverallVerdict.NOT_VERIFIED.value
    assert baseline_pass["baseline_evaluation"]["result"] == BaselineResult.BASELINE_PASS.value

    candidate_infra = json.loads(
        render_json_report(report_run(candidate_mode="infra"))
    )
    assert candidate_infra["candidate_result"] == CandidateResult.CANDIDATE_INFRA_ERROR.value
    assert candidate_infra["execution_stages"][1]["status"] == "no_tests_collected"
