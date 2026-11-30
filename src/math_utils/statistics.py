"""Statistical metrics for lists of numbers."""

import math
from typing import Sequence


def mean(numbers: Sequence[float]) -> float:
    """Calculates the arithmetic mean."""
    if not numbers:
        raise ValueError("The list must not be empty.")
    return sum(numbers) / len(numbers)


def median(numbers: Sequence[float]) -> float:
    """Calculates the median of a series of numbers."""
    if not numbers:
        raise ValueError("The list must not be empty.")
    sorted_nums = sorted(numbers)
    n = len(sorted_nums)
    mid = n // 2
    if n % 2 == 0:
        return (sorted_nums[mid - 1] + sorted_nums[mid]) / 2.0
    return float(sorted_nums[mid])


def variance(numbers: Sequence[float], sample: bool = True) -> float:
    """Calculates the variance (sample using n-1 or population using n)."""
    n = len(numbers)
    if n < 2 and sample:
        raise ValueError("At least 2 values are required for the sample variance.")
    if n == 0:
        raise ValueError("The list must not be empty")

    avg = mean(numbers)
    divisor = n - 1 if sample else n
    return sum((x - avg) ** 2 for x in numbers) / divisor


def std_dev(numbers: Sequence[float], sample: bool = True) -> float:
    """Calculates the standard deviation."""
    return math.sqrt(variance(numbers, sample=sample))
