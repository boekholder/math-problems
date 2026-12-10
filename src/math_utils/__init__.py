"""Central exports for the math_utils package."""

from .arithmetic import clamp, is_prime, lerp, prime_factors
from .geometry import (
    circle_area,
    degrees_to_radians,
    distance_2d,
    distance_3d,
    radians_to_degrees,
)
from .linear_algebra import cross_product_3d, dot_product, magnitude, normalize
from .path_analysis import turn_angle_summary
from .statistics import mean, median, std_dev, variance

__all__ = [
    "clamp",
    "is_prime",
    "lerp",
    "prime_factors",
    "circle_area",
    "degrees_to_radians",
    "distance_2d",
    "distance_3d",
    "radians_to_degrees",
    "cross_product_3d",
    "dot_product",
    "magnitude",
    "normalize",
    "turn_angle_summary",
    "mean",
    "median",
    "std_dev",
    "variance",
]
