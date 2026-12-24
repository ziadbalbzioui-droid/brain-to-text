import pytest

from b2t.metrics import edit_distance, error_rate


@pytest.mark.parametrize(
    "ref, hyp, d",
    [("kitten", "sitting", 3), ("abc", "abc", 0), ("abc", "", 3), ("", "ab", 2), ("abc", "bc", 1)],
)
def test_edit_distance(ref, hyp, d):
    assert edit_distance(ref, hyp) == d


def test_edit_distance_on_words():
    assert edit_distance("i want some water".split(), "i want water".split()) == 1


def test_error_rate_is_aggregate_not_mean():
    refs = [["a"], ["a", "b", "c", "d"]]
    hyps = [["x"], ["a", "b", "c", "d"]]
    assert error_rate(refs, hyps) == pytest.approx(1 / 5)  # the mean would give 1/2


def test_error_rate_can_exceed_one():
    assert error_rate([["a"]], [["b", "c", "d"]]) == pytest.approx(3.0)
