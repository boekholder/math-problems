"""Geometric calculations for points, circles, and angles."""

import math

Point2D = tuple[float, float]
Point3D = tuple[float, float, float]


def distance_2d(p1: Point2D, p2: Point2D) -> float:
    """Calculates the Euclidean distance between two 2D points."""
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def distance_3d(p1: Point3D, p2: Point3D) -> float:
    """Calculates the Euclidean distance between two 3D points."""
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2])


def circle_area(radius: float) -> float:
    """Calculates the area of a circle."""
    if radius < 0:
        raise ValueError("The radius must not be negative.")
    return math.pi * (radius ** 2)


def degrees_to_radians(degrees: float) -> float:
    """Converts degrees to radians."""
    return math.radians(degrees)


def radians_to_degrees(radians: float) -> float:
    """Converts radians to degrees."""
    return math.degrees(radians)