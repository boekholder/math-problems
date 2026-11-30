
import math

import pytest

from src.math_utils.linear_algebra import (
    cross_product_3d,
    dot_product,
    magnitude,
    normalize,
)


# ============================================================
# dot_product
# ============================================================

def test_dot_product_returns_correct_result_for_positive_vectors():
    assert dot_product([1, 2, 3], [4, 5, 6]) == 32


def test_dot_product_returns_zero_for_orthogonal_vectors():
    assert dot_product([1, 0], [0, 1]) == 0


def test_dot_product_returns_correct_result_for_negative_values():
    assert dot_product([-1, -2], [3, 4]) == -11


def test_dot_product_returns_correct_result_for_mixed_signs():
    assert dot_product([-1, 2], [3, -4]) == -11


def test_dot_product_returns_correct_result_for_fractional_values():
    assert dot_product([0.5, 1.5], [2, 4]) == 7.0


def test_dot_product_returns_zero_for_zero_vector():
    assert dot_product([0, 0, 0], [1, 2, 3]) == 0


def test_dot_product_returns_zero_for_two_empty_vectors():
    assert dot_product([], []) == 0


def test_dot_product_returns_correct_result_for_single_element_vectors():
    assert dot_product([5], [4]) == 20


def test_dot_product_raises_value_error_for_different_dimensions():
    with pytest.raises(
        ValueError,
        match="Vectors must have the same dimension."
    ):
        dot_product([1, 2], [1, 2, 3])


def test_dot_product_raises_value_error_when_first_vector_is_longer():
    with pytest.raises(ValueError):
        dot_product([1, 2, 3], [1, 2])


def test_dot_product_supports_tuple_inputs():
    assert dot_product((1, 2, 3), (4, 5, 6)) == 32


# ============================================================
# magnitude
# ============================================================

def test_magnitude_returns_zero_for_empty_vector():
    assert magnitude([]) == 0.0


def test_magnitude_returns_zero_for_zero_vector():
    assert magnitude([0, 0, 0]) == 0.0


def test_magnitude_returns_correct_result_for_2d_vector():
    assert magnitude([3, 4]) == 5.0


def test_magnitude_returns_correct_result_for_3d_vector():
    assert magnitude([1, 2, 2]) == 3.0


def test_magnitude_returns_correct_result_for_single_element_vector():
    assert magnitude([5]) == 5.0


def test_magnitude_returns_correct_result_for_negative_components():
    assert magnitude([-3, -4]) == 5.0


def test_magnitude_returns_correct_result_for_mixed_signs():
    assert magnitude([-2, 3, -6]) == 7.0


def test_magnitude_returns_correct_result_for_fractional_components():
    assert magnitude([0.3, 0.4]) == pytest.approx(0.5)


def test_magnitude_is_always_non_negative():
    assert magnitude([-1, -2, -3]) >= 0


def test_magnitude_is_independent_of_component_signs():
    assert magnitude([-3, -4]) == magnitude([3, 4])


def test_magnitude_supports_tuple_inputs():
    assert magnitude((3, 4)) == 5.0


def test_magnitude_scales_linearly_with_positive_scalar():
    vector = [3, 4]

    assert magnitude([x * 3 for x in vector]) == pytest.approx(
        magnitude(vector) * 3
    )


# ============================================================
# normalize
# ============================================================

def test_normalize_returns_correct_unit_vector():
    assert normalize([3, 4]) == pytest.approx([0.6, 0.8])


def test_normalize_returns_correct_unit_vector_for_3d_vector():
    assert normalize([1, 2, 2]) == pytest.approx(
        [1 / 3, 2 / 3, 2 / 3]
    )


def test_normalize_returns_unit_vector_with_magnitude_one():
    normalized = normalize([3, 4])

    assert magnitude(normalized) == pytest.approx(1.0)


def test_normalize_supports_negative_components():
    assert normalize([-3, -4]) == pytest.approx([-0.6, -0.8])


def test_normalize_supports_mixed_signs():
    assert normalize([-2, 3, -6]) == pytest.approx(
        [-2 / 7, 3 / 7, -6 / 7]
    )


def test_normalize_supports_fractional_components():
    assert normalize([0.3, 0.4]) == pytest.approx([0.6, 0.8])


def test_normalize_supports_single_element_vector():
    assert normalize([5]) == pytest.approx([1.0])


def test_normalize_preserves_vector_direction():
    original = [3, 4]
    normalized = normalize(original)

    assert normalized[0] / normalized[1] == pytest.approx(
        original[0] / original[1]
    )


def test_normalize_returns_list():
    result = normalize([3, 4])

    assert isinstance(result, list)


def test_normalize_supports_tuple_inputs():
    assert normalize((3, 4)) == pytest.approx([0.6, 0.8])


def test_normalize_raises_value_error_for_zero_vector():
    with pytest.raises(
        ValueError,
        match="A zero vector cannot be normalized."
    ):
        normalize([0, 0])


def test_normalize_raises_value_error_for_3d_zero_vector():
    with pytest.raises(ValueError):
        normalize([0, 0, 0])


def test_normalize_raises_value_error_for_empty_vector():
    with pytest.raises(ValueError):
        normalize([])


# ============================================================
# cross_product_3d
# ============================================================

def test_cross_product_3d_returns_correct_result_for_unit_vectors():
    assert cross_product_3d(
        [1, 0, 0],
        [0, 1, 0]
    ) == [0, 0, 1]


def test_cross_product_3d_returns_correct_result_for_general_vectors():
    assert cross_product_3d(
        [2, 3, 4],
        [5, 6, 7]
    ) == [-3, 6, -3]


def test_cross_product_3d_returns_zero_for_parallel_vectors():
    assert cross_product_3d(
        [1, 2, 3],
        [2, 4, 6]
    ) == [0, 0, 0]


def test_cross_product_3d_returns_zero_for_identical_vectors():
    assert cross_product_3d(
        [1, 2, 3],
        [1, 2, 3]
    ) == [0, 0, 0]


def test_cross_product_3d_returns_zero_for_zero_vector():
    assert cross_product_3d(
        [0, 0, 0],
        [1, 2, 3]
    ) == [0, 0, 0]


def test_cross_product_3d_returns_zero_for_two_zero_vectors():
    assert cross_product_3d(
        [0, 0, 0],
        [0, 0, 0]
    ) == [0, 0, 0]


def test_cross_product_3d_supports_negative_components():
    assert cross_product_3d(
        [-1, -2, -3],
        [4, 5, 6]
    ) == [3, -6, 3]


def test_cross_product_3d_supports_fractional_components():
    assert cross_product_3d(
        [0.5, 0, 0],
        [0, 2, 0]
    ) == [0, 0, 1.0]


def test_cross_product_3d_is_anti_commutative():
    v1 = [1, 2, 3]
    v2 = [4, 5, 6]

    result_forward = cross_product_3d(v1, v2)
    result_reverse = cross_product_3d(v2, v1)

    assert result_forward == pytest.approx(
        [-x for x in result_reverse]
    )


def test_cross_product_3d_is_perpendicular_to_first_vector():
    v1 = [1, 2, 3]
    v2 = [4, 5, 6]

    result = cross_product_3d(v1, v2)

    assert dot_product(v1, result) == pytest.approx(0.0)


def test_cross_product_3d_is_perpendicular_to_second_vector():
    v1 = [1, 2, 3]
    v2 = [4, 5, 6]

    result = cross_product_3d(v1, v2)

    assert dot_product(v2, result) == pytest.approx(0.0)


def test_cross_product_3d_returns_list():
    result = cross_product_3d(
        [1, 0, 0],
        [0, 1, 0]
    )

    assert isinstance(result, list)


def test_cross_product_3d_raises_value_error_when_first_vector_is_too_short():
    with pytest.raises(
        ValueError,
        match="Both vectors must be 3-dimensional."
    ):
        cross_product_3d([1, 2], [1, 2, 3])


def test_cross_product_3d_raises_value_error_when_second_vector_is_too_short():
    with pytest.raises(ValueError):
        cross_product_3d([1, 2, 3], [1, 2])


def test_cross_product_3d_raises_value_error_when_first_vector_is_too_long():
    with pytest.raises(ValueError):
        cross_product_3d([1, 2, 3, 4], [1, 2, 3])


def test_cross_product_3d_raises_value_error_when_second_vector_is_too_long():
    with pytest.raises(ValueError):
        cross_product_3d([1, 2, 3], [1, 2, 3, 4])


def test_cross_product_3d_raises_value_error_for_two_empty_vectors():
    with pytest.raises(ValueError):
        cross_product_3d([], [])
