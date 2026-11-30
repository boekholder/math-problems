import pytest
from src.math_utils.arithmetic import clamp, is_prime, lerp, prime_factors


def test_is_prime():
    assert is_prime(2) is True
    assert is_prime(3) is True
    assert is_prime(29) is True
    assert is_prime(1) is False
    assert is_prime(0) is False
    assert is_prime(-7) is False
    assert is_prime(4) is False
    assert is_prime(100) is False


def test_prime_factors():
    assert prime_factors(1) == []
    assert prime_factors(2) == [2]
    assert prime_factors(12) == [2, 2, 3]
    assert prime_factors(29) == [29]
    assert prime_factors(360) == [2, 2, 2, 3, 3, 5]


def test_clamp():
    assert clamp(5, 0, 10) == 5
    assert clamp(-5, 0, 10) == 0
    assert clamp(15, 0, 10) == 10
    with pytest.raises(ValueError):
        clamp(5, 10, 0)


def test_lerp():
    assert lerp(0, 10, 0.0) == 0
    assert lerp(0, 10, 1.0) == 10
    assert lerp(0, 10, 0.5) == 5.0
    assert lerp(10, 20, 0.25) == 12.5
