"""Basic arithmetic and number-theoretic auxiliary functions."""

import math


def is_prime(n: int) -> bool:
    """Checks whether an integer n is a prime number."""
    if n <= 1:
        return False
    if n <= 3:
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    for i in range(5, math.isqrt(n) + 1, 6):
        if n % i == 0 or n % (i + 2) == 0:
            return False
    return True


def prime_factors(n: int) -> list[int]:
    """Decompose a positive number n into its prime factors."""
    if n < 2:
        return []
    factors = []
    while n % 2 == 0:
        factors.append(2)
        n //= 2
    for i in range(3, math.isqrt(n) + 1, 2):
        while n % i == 0:
            factors.append(i)
            n //= i
    if n > 2:
        factors.append(n)
    return factors


def clamp(value: float, min_val: float, max_val: float) -> float:
    """Constrains a value to the range [min_val, max_val]."""
    if min_val > max_val:
        raise ValueError("min_val must not be greater than max_val")
    return max(min_val, min(value, max_val))


def lerp(start: float, end: float, t: float) -> float:
    """Linear interpolation between start and end based on factor t (0.0 to 1.0)"""
    return start + t * (end - start)