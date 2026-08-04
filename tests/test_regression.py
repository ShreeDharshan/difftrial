from dataclasses import FrozenInstanceError

import pytest

from difftrial import (
    ObservedOutcome,
    RegressionComparison,
    RegressionInconclusiveReason,
    RegressionResult,
    RegressionRun,
    RegressionTestOutcome,
    SharedTestTransition,
    compare_regression,
)


def observation(test_id: str, outcome: ObservedOutcome) -> RegressionTestOutcome:
    return RegressionTestOutcome(test_id=test_id, outcome=outcome)


def run(
    *observations: RegressionTestOutcome,
    collection_completed: bool = True,
    execution_completed: bool = True,
) -> RegressionRun:
    return RegressionRun(
        observations=list(observations),
        collection_completed=collection_completed,
        execution_completed=execution_completed,
    )


def test_all_shared_tests_passing_returns_pass_in_lexical_order() -> None:
    base = run(
        observation("test/z", ObservedOutcome.PASSED),
        observation("test/a", ObservedOutcome.PASSED),
    )
    candidate = run(
        observation("test/z", ObservedOutcome.PASSED),
        observation("test/a", ObservedOutcome.PASSED),
    )

    result = compare_regression(base, candidate)

    assert result.result is RegressionResult.REGRESSION_PASS
    assert [transition.test_id for transition in result.shared_transitions] == [
        "test/a",
        "test/z",
    ]
    assert result.added_test_ids == ()
    assert result.removed_test_ids == ()
    assert result.inconclusive_reasons == ()


@pytest.mark.parametrize(
    "candidate_outcome",
    [ObservedOutcome.FAILED, ObservedOutcome.ERROR, ObservedOutcome.SKIPPED],
)
def test_base_pass_to_any_nonpassing_outcome_is_introduced(
    candidate_outcome: ObservedOutcome,
) -> None:
    result = compare_regression(
        run(observation("test/shared", ObservedOutcome.PASSED)),
        run(observation("test/shared", candidate_outcome)),
    )

    assert result.result is RegressionResult.REGRESSION_INTRODUCED
    assert result.shared_transitions == (
        SharedTestTransition(
            "test/shared", ObservedOutcome.PASSED, candidate_outcome
        ),
    )


@pytest.mark.parametrize(
    ("base_outcome", "candidate_outcome"),
    [
        (ObservedOutcome.FAILED, ObservedOutcome.FAILED),
        (ObservedOutcome.FAILED, ObservedOutcome.ERROR),
        (ObservedOutcome.FAILED, ObservedOutcome.SKIPPED),
        (ObservedOutcome.FAILED, ObservedOutcome.PASSED),
    ],
)
def test_existing_base_failure_is_visible_but_not_introduced(
    base_outcome: ObservedOutcome, candidate_outcome: ObservedOutcome
) -> None:
    result = compare_regression(
        run(observation("test/shared", base_outcome)),
        run(observation("test/shared", candidate_outcome)),
    )

    assert result.result is RegressionResult.REGRESSION_PASS
    assert result.shared_transitions[0].base_outcome is base_outcome
    assert result.shared_transitions[0].candidate_outcome is candidate_outcome


def test_added_passing_test_does_not_make_complete_comparison_inconclusive() -> None:
    result = compare_regression(
        run(observation("test/shared", ObservedOutcome.PASSED)),
        run(
            observation("test/added", ObservedOutcome.PASSED),
            observation("test/shared", ObservedOutcome.PASSED),
        ),
    )

    assert result.result is RegressionResult.REGRESSION_PASS
    assert result.added_test_ids == ("test/added",)
    assert result.inconclusive_reasons == ()


def test_added_nonpassing_test_is_inconclusive() -> None:
    result = compare_regression(
        run(observation("test/shared", ObservedOutcome.PASSED)),
        run(
            observation("test/shared", ObservedOutcome.PASSED),
            observation("test/added", ObservedOutcome.FAILED),
        ),
    )

    assert result.result is RegressionResult.REGRESSION_INCONCLUSIVE
    assert result.inconclusive_reasons == (
        RegressionInconclusiveReason.ADDED_TEST_NONPASSING,
    )


def test_removed_base_test_is_inconclusive_and_reported_separately() -> None:
    result = compare_regression(
        run(
            observation("test/removed", ObservedOutcome.PASSED),
            observation("test/shared", ObservedOutcome.PASSED),
        ),
        run(observation("test/shared", ObservedOutcome.PASSED)),
    )

    assert result.result is RegressionResult.REGRESSION_INCONCLUSIVE
    assert result.removed_test_ids == ("test/removed",)
    assert result.inconclusive_reasons == (
        RegressionInconclusiveReason.BASE_TEST_REMOVED,
    )


def test_no_shared_ids_is_inconclusive_even_when_added_test_passes() -> None:
    result = compare_regression(
        run(observation("test/base", ObservedOutcome.PASSED)),
        run(observation("test/candidate", ObservedOutcome.PASSED)),
    )

    assert result.result is RegressionResult.REGRESSION_INCONCLUSIVE
    assert result.shared_transitions == ()
    assert result.added_test_ids == ("test/candidate",)
    assert result.removed_test_ids == ("test/base",)
    assert result.inconclusive_reasons == (
        RegressionInconclusiveReason.NO_SHARED_TESTS,
        RegressionInconclusiveReason.BASE_TEST_REMOVED,
    )


@pytest.mark.parametrize(
    ("base_completed", "candidate_completed"),
    [(False, True), (True, False), (False, False)],
)
def test_incomplete_base_or_candidate_run_is_inconclusive(
    base_completed: bool, candidate_completed: bool
) -> None:
    result = compare_regression(
        run(
            observation("test/shared", ObservedOutcome.PASSED),
            collection_completed=base_completed,
            execution_completed=base_completed,
        ),
        run(
            observation("test/shared", ObservedOutcome.PASSED),
            collection_completed=candidate_completed,
            execution_completed=candidate_completed,
        ),
    )

    assert result.result is RegressionResult.REGRESSION_INCONCLUSIVE
    assert result.inconclusive_reasons == (
        RegressionInconclusiveReason.INCOMPLETE_RUN,
    )


def test_introduced_regression_takes_precedence_over_inconclusive_reasons() -> None:
    result = compare_regression(
        run(
            observation("test/shared", ObservedOutcome.PASSED),
            observation("test/removed", ObservedOutcome.PASSED),
            collection_completed=False,
            execution_completed=True,
        ),
        run(
            observation("test/shared", ObservedOutcome.ERROR),
            observation("test/added", ObservedOutcome.FAILED),
            collection_completed=True,
            execution_completed=True,
        ),
    )

    assert result.result is RegressionResult.REGRESSION_INTRODUCED
    assert result.inconclusive_reasons == (
        RegressionInconclusiveReason.INCOMPLETE_RUN,
        RegressionInconclusiveReason.BASE_TEST_REMOVED,
        RegressionInconclusiveReason.ADDED_TEST_NONPASSING,
    )


@pytest.mark.parametrize("test_id", ["", "   ", "\t"])
def test_empty_regression_test_ids_are_rejected(test_id: str) -> None:
    with pytest.raises(ValueError):
        RegressionTestOutcome(test_id, ObservedOutcome.PASSED)


def test_duplicate_observations_are_rejected_without_overwriting() -> None:
    first = observation("test/duplicate", ObservedOutcome.PASSED)
    second = observation("test/duplicate", ObservedOutcome.FAILED)

    with pytest.raises(ValueError, match="duplicate test IDs"):
        RegressionRun([first, second], True, True)


def test_unordered_run_input_is_rejected() -> None:
    item = observation("test/item", ObservedOutcome.PASSED)

    with pytest.raises(TypeError, match="ordered list or tuple"):
        RegressionRun({item}, True, True)


def test_models_are_immutable_and_copy_ordered_inputs() -> None:
    observations = [observation("test/item", ObservedOutcome.PASSED)]
    regression_run = RegressionRun(observations, True, True)
    observations.append(observation("test/later", ObservedOutcome.PASSED))

    assert regression_run.observations == (observations[0],)
    with pytest.raises(FrozenInstanceError):
        regression_run.collection_completed = False  # type: ignore[misc]

    test_outcome = regression_run.observations[0]
    with pytest.raises(FrozenInstanceError):
        test_outcome.outcome = ObservedOutcome.FAILED  # type: ignore[misc]

    transition = SharedTestTransition(
        "test/item", ObservedOutcome.PASSED, ObservedOutcome.PASSED
    )
    comparison = RegressionComparison(
        RegressionResult.REGRESSION_PASS,
        [transition],
        [],
        [],
        [],
    )
    with pytest.raises(FrozenInstanceError):
        comparison.result = RegressionResult.REGRESSION_INTRODUCED  # type: ignore[misc]


def test_comparison_normalises_all_output_ordering() -> None:
    comparison = RegressionComparison(
        RegressionResult.REGRESSION_INCONCLUSIVE,
        [
            SharedTestTransition(
                "test/z", ObservedOutcome.FAILED, ObservedOutcome.FAILED
            ),
            SharedTestTransition(
                "test/a", ObservedOutcome.FAILED, ObservedOutcome.PASSED
            ),
        ],
        ["test/new-z", "test/new-a"],
        ["test/old-z", "test/old-a"],
        [
            RegressionInconclusiveReason.ADDED_TEST_NONPASSING,
            RegressionInconclusiveReason.BASE_TEST_REMOVED,
        ],
    )

    assert [item.test_id for item in comparison.shared_transitions] == [
        "test/a",
        "test/z",
    ]
    assert comparison.added_test_ids == ("test/new-a", "test/new-z")
    assert comparison.removed_test_ids == ("test/old-a", "test/old-z")
    assert comparison.inconclusive_reasons == (
        RegressionInconclusiveReason.BASE_TEST_REMOVED,
        RegressionInconclusiveReason.ADDED_TEST_NONPASSING,
    )


@pytest.mark.parametrize(
    ("result", "transitions", "added", "removed", "reasons"),
    [
        (RegressionResult.REGRESSION_PASS, [], [], [], []),
        (
            RegressionResult.REGRESSION_PASS,
            [
                SharedTestTransition(
                    "test/shared",
                    ObservedOutcome.PASSED,
                    ObservedOutcome.FAILED,
                )
            ],
            [],
            [],
            [],
        ),
        (
            RegressionResult.REGRESSION_INTRODUCED,
            [
                SharedTestTransition(
                    "test/shared",
                    ObservedOutcome.PASSED,
                    ObservedOutcome.PASSED,
                )
            ],
            [],
            [],
            [],
        ),
        (
            RegressionResult.REGRESSION_INCONCLUSIVE,
            [
                SharedTestTransition(
                    "test/shared",
                    ObservedOutcome.PASSED,
                    ObservedOutcome.FAILED,
                )
            ],
            [],
            [],
            [RegressionInconclusiveReason.INCOMPLETE_RUN],
        ),
    ],
)
def test_comparison_rejects_results_that_contradict_transitions(
    result: RegressionResult,
    transitions: list[SharedTestTransition],
    added: list[str],
    removed: list[str],
    reasons: list[RegressionInconclusiveReason],
) -> None:
    with pytest.raises(ValueError):
        RegressionComparison(result, transitions, added, removed, reasons)


def test_comparison_rejects_inconsistent_membership_and_reasons() -> None:
    shared = SharedTestTransition(
        "test/shared", ObservedOutcome.PASSED, ObservedOutcome.PASSED
    )

    with pytest.raises(ValueError, match="disjoint"):
        RegressionComparison(
            RegressionResult.REGRESSION_INCONCLUSIVE,
            [shared],
            ["test/shared"],
            [],
            [RegressionInconclusiveReason.ADDED_TEST_NONPASSING],
        )
    with pytest.raises(ValueError, match="BASE_TEST_REMOVED"):
        RegressionComparison(
            RegressionResult.REGRESSION_INCONCLUSIVE,
            [shared],
            [],
            ["test/removed"],
            [RegressionInconclusiveReason.INCOMPLETE_RUN],
        )
    with pytest.raises(ValueError, match="ADDED_TEST_NONPASSING"):
        RegressionComparison(
            RegressionResult.REGRESSION_INCONCLUSIVE,
            [shared],
            [],
            [],
            [RegressionInconclusiveReason.ADDED_TEST_NONPASSING],
        )
