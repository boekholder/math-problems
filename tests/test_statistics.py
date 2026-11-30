
import math

import pytest

from src.math_utils.statistics import (
    mean,
    median,
    std_dev,
    variance,
)


# ============================================================
# mean
# ============================================================

def test_mean_returns_correct_arithmetic_mean():
    assert mean([1, 2, 3, 4, 5]) == 3.0


def test_mean_returns_single_value_for_single_element():
    assert mean([10]) == 10.0


def test_mean_returns_same_value_for_identical_elements():
    assert mean([5, 5, 5, 5]) == 5.0


def test_mean_returns_correct_result_for_negative_numbers():
    assert mean([-1, -2, -3, -4]) == -2.5


def test_mean_returns_correct_result_for_mixed_positive_and_negative_numbers():
    assert mean([-5, 0, 5]) == 0.0


def test_mean_returns_correct_result_for_decimal_numbers():
    assert mean([0.5, 1.5, 2.5, 3.5]) == 2.0


def test_mean_returns_correct_result_for_very_small_numbers():
    assert mean([0.0001, 0.0002, 0.0003]) == pytest.approx(0.0002)


def test_mean_returns_correct_result_for_large_numbers():
    assert mean([1000000, 2000000, 3000000]) == 2000000.0


def test_mean_is_independent_of_element_order():
    assert mean([1, 2, 3, 4, 5]) == mean([5, 3, 1, 4, 2])


def test_mean_supports_tuple_inputs():
    assert mean((1, 2, 3, 4, 5)) == 3.0


def test_mean_raises_value_error_for_empty_sequence():
    with pytest.raises(
        ValueError,
        match="The list must not be empty."
    ):
        mean([])


# ============================================================
# median
# ============================================================

def test_median_returns_middle_value_for_odd_number_of_elements():
    assert median([3, 1, 2]) == 2.0


def test_median_returns_average_of_two_middle_values_for_even_number_of_elements():
    assert median([4, 1, 3, 2]) == 2.5


def test_median_returns_single_value_for_single_element():
    assert median([7]) == 7.0


def test_median_returns_correct_result_for_two_elements():
    assert median([2, 8]) == 5.0


def test_median_returns_correct_result_for_already_sorted_values():
    assert median([1, 2, 3, 4, 5]) == 3.0


def test_median_returns_correct_result_for_reverse_sorted_values():
    assert median([5, 4, 3, 2, 1]) == 3.0


def test_median_returns_correct_result_for_negative_numbers():
    assert median([-5, -3, -1]) == -3.0


def test_median_returns_correct_result_for_mixed_positive_and_negative_numbers():
    assert median([-5, -1, 3, 7, 9]) == 3.0


def test_median_returns_correct_result_for_even_negative_number_of_elements():
    assert median([-8, -4, -2, -6]) == -5.0


def test_median_returns_correct_result_for_decimal_numbers():
    assert median([1.5, 3.5, 2.5]) == 2.5


def test_median_returns_correct_result_for_identical_elements():
    assert median([5, 5, 5, 5]) == 5.0


def test_median_returns_correct_result_for_duplicate_values():
    assert median([1, 2, 2, 3, 4]) == 2.0


def test_median_returns_float_for_integer_input():
    result = median([1, 2, 3])

    assert result == 2.0
    assert isinstance(result, float)


def test_median_does_not_modify_original_list():
    numbers = [5, 1, 4, 2, 3]
    original = numbers.copy()

    median(numbers)

    assert numbers == original


def test_median_supports_tuple_inputs():
    assert median((3, 1, 2)) == 2.0


def test_median_raises_value_error_for_empty_sequence():
    with pytest.raises(
        ValueError,
        match="The list must not be empty."
    ):
        median([])


# ============================================================
# variance
# ============================================================

def test_variance_returns_correct_population_variance():
    numbers = [2, 4, 4, 4, 5, 5, 7, 9]

    assert variance(numbers, sample=False) == pytest.approx(4.0)


def test_variance_returns_correct_sample_variance():
    numbers = [2, 4, 4, 4, 5, 5, 7, 9]

    assert variance(numbers, sample=True) == pytest.approx(32 / 7)


def test_variance_uses_sample_variance_by_default():
    numbers = [2, 4, 4, 4, 5, 5, 7, 9]

    assert variance(numbers) == pytest.approx(32 / 7)


def test_variance_returns_zero_for_identical_values_population():
    assert variance([5, 5, 5, 5], sample=False) == 0.0


def test_variance_returns_zero_for_identical_values_sample():
    assert variance([5, 5, 5, 5], sample=True) == 0.0


def test_variance_returns_zero_for_single_element_population():
    assert variance([5], sample=False) == 0.0


def test_variance_returns_correct_result_for_two_elements_population():
    assert variance([2, 4], sample=False) == 1.0


def test_variance_returns_correct_result_for_two_elements_sample():
    assert variance([2, 4], sample=True) == 2.0


def test_variance_returns_correct_result_for_negative_numbers():
    assert variance([-3, -1, 1, 3], sample=False) == 5.0


def test_variance_returns_correct_result_for_mixed_positive_and_negative_numbers():
    assert variance([-2, 0, 2], sample=False) == pytest.approx(8 / 3)


def test_variance_returns_correct_result_for_decimal_numbers():
    assert variance([0.5, 1.5, 2.5], sample=False) == pytest.approx(2 / 3)


def test_variance_is_independent_of_element_order():
    numbers = [1, 2, 3, 4, 5]
    reordered = [5, 3, 1, 4, 2]

    assert variance(numbers) == pytest.approx(variance(reordered))


def test_variance_is_independent_of_adding_constant_to_all_values():
    numbers = [1, 2, 3, 4, 5]
    shifted = [x + 10 for x in numbers]

    assert variance(shifted) == pytest.approx(variance(numbers))


def test_variance_scales_quadratically_with_values():
    numbers = [1, 2, 3, 4, 5]
    scaled = [x * 3 for x in numbers]

    assert variance(scaled) == pytest.approx(variance(numbers) * 9)


def test_variance_supports_tuple_inputs():
    assert variance((1, 2, 3), sample=False) == pytest.approx(2 / 3)


def test_variance_raises_value_error_for_empty_sample():
    with pytest.raises(
        ValueError,
        match="At least 2 values are required for the sample variance."
    ):
        variance([], sample=True)


def test_variance_raises_value_error_for_single_element_sample():
    with pytest.raises(
        ValueError,
        match="At least 2 values are required for the sample variance."
    ):
        variance([5], sample=True)


def test_variance_raises_value_error_for_empty_population():
    with pytest.raises(
        ValueError,
        match="The list must not be empty"
    ):
        variance([], sample=False)


# ============================================================
# std_dev
# ============================================================

def test_std_dev_returns_correct_population_standard_deviation():
    numbers = [2, 4, 4, 4, 5, 5, 7, 9]

    assert std_dev(numbers, sample=False) == pytest.approx(2.0)


def test_std_dev_returns_correct_sample_standard_deviation():
    numbers = [2, 4, 4, 4, 5, 5, 7, 9]

    assert std_dev(numbers, sample=True) == pytest.approx(
        math.sqrt(32 / 7)
    )


def test_std_dev_uses_sample_standard_deviation_by_default():
    numbers = [2, 4, 4, 4, 5, 5, 7, 9]

    assert std_dev(numbers) == pytest.approx(math.sqrt(32 / 7))


def test_std_dev_returns_zero_for_identical_values():
    assert std_dev([5, 5, 5, 5], sample=False) == 0.0


def test_std_dev_returns_zero_for_single_element_population():
    assert std_dev([5], sample=False) == 0.0


def test_std_dev_returns_correct_result_for_two_elements_population():
    assert std_dev([2, 4], sample=False) == pytest.approx(1.0)


def test_std_dev_returns_correct_result_for_two_elements_sample():
    assert std_dev([2, 4], sample=True) == pytest.approx(math.sqrt(2))


def test_std_dev_returns_correct_result_for_negative_numbers():
    assert std_dev([-3, -1, 1, 3], sample=False) == pytest.approx(
        math.sqrt(5)
    )


def test_std_dev_returns_correct_result_for_decimal_numbers():
    assert std_dev([0.5, 1.5, 2.5], sample=False) == pytest.approx(
        math.sqrt(2 / 3)
    )


def test_std_dev_is_independent_of_element_order():
    numbers = [1, 2, 3, 4, 5]
    reordered = [5, 3, 1, 4, 2]

    assert std_dev(numbers) == pytest.approx(std_dev(reordered))


def test_std_dev_is_independent_of_adding_constant_to_all_values():
    numbers = [1, 2, 3, 4, 5]
    shifted = [x + 10 for x in numbers]

    assert std_dev(shifted) == pytest.approx(std_dev(numbers))


def test_std_dev_scales_linearly_with_positive_values():
    numbers = [1, 2, 3, 4, 5]
    scaled = [x * 3 for x in numbers]

    assert std_dev(scaled) == pytest.approx(std_dev(numbers) * 3)


def test_std_dev_supports_tuple_inputs():
    assert std_dev((1, 2, 3), sample=False) == pytest.approx(
        math.sqrt(2 / 3)
    )


def test_std_dev_raises_value_error_for_empty_sample():
    with pytest.raises(
        ValueError,
        match="At least 2 values are required for the sample variance."
    ):
        std_dev([], sample=True)


def test_std_dev_raises_value_error_for_single_element_sample():
    with pytest.raises(ValueError):
        std_dev([5], sample=True)


def test_std_dev_raises_value_error_for_empty_population():
    with pytest.raises(
        ValueError,
        match="The list must not be empty"
    ):
        std_dev([], sample=False)
