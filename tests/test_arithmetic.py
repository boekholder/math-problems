
import pytest

from src.math_utils.arithmetic import (
    clamp,
    is_prime,
    lerp,
    prime_factors,
)


# ============================================================
# is_prime
# ============================================================

@pytest.mark.parametrize("n", [-100, -7, -1, 0, 1])
def test_is_prime_returns_false_for_numbers_smaller_or_equal_one(n):
    assert is_prime(n) is False


@pytest.mark.parametrize("n", [2, 3])
def test_is_prime_returns_true_for_small_prime_numbers(n):
    assert is_prime(n) is True


@pytest.mark.parametrize("n", [4, 6, 8, 10, 100])
def test_is_prime_returns_false_for_even_numbers_greater_than_two(n):
    assert is_prime(n) is False


@pytest.mark.parametrize("n", [9, 15, 21, 27, 99])
def test_is_prime_returns_false_for_multiples_of_three(n):
    assert is_prime(n) is False


@pytest.mark.parametrize("n", [5, 7, 11, 13, 17, 29, 97])
def test_is_prime_returns_true_for_prime_numbers(n):
    assert is_prime(n) is True


@pytest.mark.parametrize("n", [25, 49, 121, 169, 289])
def test_is_prime_returns_false_for_odd_composite_numbers(n):
    assert is_prime(n) is False


def test_is_prime_returns_false_for_composite_number_with_factor_i_plus_two():
    # 7 * 9 = 63; the factor 7 is checked via i + 2
    assert is_prime(49) is False


def test_is_prime_returns_true_for_large_prime_number():
    assert is_prime(104729) is True


def test_is_prime_returns_false_for_large_composite_number():
    assert is_prime(104729 * 3) is False


# ============================================================
# prime_factors
# ============================================================

@pytest.mark.parametrize("n", [-100, -1, 0, 1])
def test_prime_factors_returns_empty_list_for_numbers_smaller_than_two(n):
    assert prime_factors(n) == []


def test_prime_factors_returns_single_factor_for_two():
    assert prime_factors(2) == [2]


def test_prime_factors_returns_single_factor_for_prime_number():
    assert prime_factors(29) == [29]


def test_prime_factors_returns_two_equal_factors():
    assert prime_factors(4) == [2, 2]


def test_prime_factors_returns_multiple_equal_factors():
    assert prime_factors(8) == [2, 2, 2]


def test_prime_factors_returns_two_different_factors():
    assert prime_factors(6) == [2, 3]


def test_prime_factors_returns_repeated_prime_factors():
    assert prime_factors(12) == [2, 2, 3]


def test_prime_factors_returns_multiple_repeated_prime_factors():
    assert prime_factors(360) == [2, 2, 2, 3, 3, 5]


def test_prime_factors_returns_remaining_prime_factor():
    # After removing 2 and 3, the remaining number is prime.
    assert prime_factors(42) == [2, 3, 7]


def test_prime_factors_returns_factors_in_ascending_order():
    assert prime_factors(2 * 3 * 5 * 7 * 11) == [2, 3, 5, 7, 11]


def test_prime_factors_returns_correct_factors_for_large_number():
    assert prime_factors(2**5 * 3**3 * 7) == [
        2, 2, 2, 2, 2, 3, 3, 3, 7
    ]


# ============================================================
# clamp
# ============================================================

def test_clamp_returns_original_value_when_inside_range():
    assert clamp(5, 0, 10) == 5


def test_clamp_returns_min_value_when_value_is_below_range():
    assert clamp(-5, 0, 10) == 0


def test_clamp_returns_max_value_when_value_is_above_range():
    assert clamp(15, 0, 10) == 10


def test_clamp_returns_min_value_when_value_equals_min():
    assert clamp(0, 0, 10) == 0


def test_clamp_returns_max_value_when_value_equals_max():
    assert clamp(10, 0, 10) == 10


def test_clamp_supports_negative_range():
    assert clamp(-5, -10, -1) == -5


def test_clamp_supports_negative_value_and_positive_range():
    assert clamp(-5, -10, 10) == -5


def test_clamp_supports_equal_min_and_max_values():
    assert clamp(5, 5, 5) == 5


def test_clamp_returns_min_when_range_has_equal_bounds_and_value_is_smaller():
    assert clamp(1, 5, 5) == 5


def test_clamp_returns_max_when_range_has_equal_bounds_and_value_is_larger():
    assert clamp(10, 5, 5) == 5


def test_clamp_raises_value_error_when_min_is_greater_than_max():
    with pytest.raises(
        ValueError,
        match="min_val must not be greater than max_val"
    ):
        clamp(5, 10, 0)


# ============================================================
# lerp
# ============================================================

def test_lerp_returns_start_value_when_t_is_zero():
    assert lerp(0, 10, 0) == 0


def test_lerp_returns_end_value_when_t_is_one():
    assert lerp(0, 10, 1) == 10


def test_lerp_returns_middle_value_when_t_is_half():
    assert lerp(0, 10, 0.5) == 5


def test_lerp_interpolates_between_positive_values():
    assert lerp(10, 20, 0.25) == 12.5


def test_lerp_interpolates_between_negative_values():
    assert lerp(-10, -20, 0.5) == -15


def test_lerp_interpolates_from_negative_to_positive_value():
    assert lerp(-10, 10, 0.5) == 0


def test_lerp_supports_reversed_interpolation():
    assert lerp(20, 10, 0.5) == 15


def test_lerp_returns_same_value_when_start_and_end_are_equal():
    assert lerp(5, 5, 0.75) == 5


def test_lerp_supports_extrapolation_below_zero():
    assert lerp(0, 10, -0.5) == -5


def test_lerp_supports_extrapolation_above_one():
    assert lerp(0, 10, 1.5) == 15


def test_lerp_supports_floating_point_values():
    assert lerp(1.5, 3.5, 0.25) == 2.0
