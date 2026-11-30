import pytest
from src.math_utils.statistics import mean, median, std_dev, variance


def test_mean():
    assert mean([1, 2, 3, 4, 5]) == 3.0
    assert mean([10]) == 10.0
    with pytest.raises(ValueError):
        mean([])


def test_median():
    assert median([3, 1, 2]) == 2.0
    assert median([4, 1, 3, 2]) == 2.5
    assert median([7]) == 7.0
    with pytest.raises(ValueError):
        median([])


def test_variance_and_std_dev():
    data = [2, 4, 4, 4, 5, 5, 7, 9]
    assert variance(data, sample=False) == pytest.approx(4.0)
    assert std_dev(data, sample=False) == pytest.approx(2.0)
    assert variance(data, sample=True) == pytest.approx(32 / 7)

    with pytest.raises(ValueError):
        variance([5], sample=True)
    with pytest.raises(ValueError):
        variance([], sample=False)
