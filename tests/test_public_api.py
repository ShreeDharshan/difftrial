import witness


def test_public_package_imports() -> None:
    expected_names = {
        "BaselineExpectation",
        "BaselineEvaluation",
        "BaselineMatchResult",
        "BaselineResult",
        "CandidateResult",
        "DEFAULT_EVIDENCE_SIZE_LIMIT_BYTES",
        "EvidenceOverlay",
        "EvidenceOverlayError",
        "EvidenceOverlayErrorCode",
        "GitErrorCode",
        "GitInspectionError",
        "MismatchCode",
        "MismatchIssue",
        "ObservedOutcome",
        "OverallVerdict",
        "PytestPhase",
        "RegressionResult",
        "RegressionComparison",
        "RegressionInconclusiveReason",
        "RegressionRun",
        "RegressionTestOutcome",
        "SharedTestTransition",
        "StructuredObservation",
        "RevisionSelection",
        "PreparedWorktrees",
        "WorktreeError",
        "WorktreeErrorCode",
        "compare_regression",
        "inspect_revisions",
        "match_baseline",
        "prepare_worktrees",
        "apply_evidence_overlay",
        "verify_evidence_overlay",
        "DEFAULT_PYTEST_OUTPUT_LIMIT_BYTES",
        "DEFAULT_PYTEST_TIMEOUT_SECONDS",
        "PYTEST_CAPTURE_SCHEMA_VERSION",
        "PytestExecutionError",
        "PytestExecutionErrorCode",
        "PytestExecutionResult",
        "PytestExecutionStatus",
        "regression_run_from_execution",
        "run_pytest",
        "select_observation",
    }

    assert expected_names <= set(witness.__all__)
    for name in expected_names:
        assert getattr(witness, name)
