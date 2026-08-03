import witness


def test_public_package_imports() -> None:
    expected_names = {
        "BaselineExpectation",
        "BaselineEvaluation",
        "BaselineMatchResult",
        "BaselineResult",
        "CandidateResult",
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
        "compare_regression",
        "match_baseline",
    }

    assert expected_names <= set(witness.__all__)
    for name in expected_names:
        assert getattr(witness, name)
