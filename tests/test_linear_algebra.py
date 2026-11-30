import pytest
from src.math_utils.linear_algebra import cross_product_3d, dot_product, magnitude, normalize


def test_dot_product():
    assert dot_product([1, 2, 3], [4, 5, 6]) == 32
    assert dot_product([1, 0], [0, 1]) == 0
    with pytest.raises(ValueError):
        dot_product([1, 2], [1, 2, 3])


def test_magnitude():
    assert magnitude([3, 4]) == 5.0
    assert magnitude([0, 0, 0]) == 0.0


def test_normalize():
    norm = normalize([3, 4])
    assert norm == pytest.approx([0.6, 0.8])
    assert magnitude(norm) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        normalize([0, 0])


def test_cross_product_3d():
    assert cross_product_3d([1, 0, 0], [0, 1, 0]) == [0, 0, 1]
    assert cross_product_3d([2, 3, 4], [5, 6, 7]) == [-3, 6, -3]
    with pytest.raises(ValueError):
        cross_product_3d([1, 2], [3, 4])
