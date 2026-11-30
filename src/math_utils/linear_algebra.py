"""Simple vector operations without external dependencies such as NumPy."""

import math
from typing import Sequence

Vector = Sequence[float]


def dot_product(v1: Vector, v2: Vector) -> float:
    """Calculates the dot product of two vectors of equal length."""
    if len(v1) != len(v2):
        raise ValueError("Vectors must have the same dimension.")
    return sum(a * b for a, b in zip(v1, v2))


def magnitude(v: Vector) -> float:
    """Calculates the length (magnitude) of a vector."""
    return math.sqrt(sum(x ** 2 for x in v))


def normalize(v: Vector) -> list[float]:
    """Normalizes a vector to a length of 1 (unit vector)."""
    mag = magnitude(v)
    if mag == 0:
        raise ValueError("A zero vector cannot be normalized.")
    return [x / mag for x in v]


def cross_product_3d(v1: Vector, v2: Vector) -> list[float]:
    """Calculates the cross product of two 3D vectors."""
    if len(v1) != 3 or len(v2) != 3:
        raise ValueError("Both vectors must be 3-dimensional.")
    return [
        v1[1] * v2[2] - v1[2] * v2[1],
        v1[2] * v2[0] - v1[0] * v2[2],
        v1[0] * v2[1] - v1[1] * v2[0],
    ]
