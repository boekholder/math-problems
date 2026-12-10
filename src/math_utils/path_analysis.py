"""Analysis of 2D polylines (paths) built on top of the other math_utils modules."""

import math
from typing import Sequence

from .arithmetic import clamp
from .geometry import Point2D, distance_2d, radians_to_degrees
from .linear_algebra import dot_product, magnitude
from .statistics import mean, median, std_dev


def turn_angle_summary(points: Sequence[Point2D], sample: bool = True) -> dict:
    """Summarizes the turn angles of a 2D path given as a sequence of points.

    The turn angle at an interior point is the unsigned angle in degrees between
    the incoming and the outgoing segment direction: 0 means the path continues
    straight on, 90 is a right-angled turn and 180 is a full reversal.

    Returns a dict with:
        angles:       turn angles in degrees, one per interior point (in path order)
        mean:         arithmetic mean of the turn angles
        median:       median of the turn angles
        std_dev:      standard deviation of the turn angles (sample or population,
                      see ``sample``); 0.0 if there is only one turn angle
        total_length: total length of the path

    Raises ValueError if fewer than 3 points are given or if two consecutive
    points coincide (zero-length segment).
    """
    if len(points) < 3:
        raise ValueError("At least 3 points are required to compute turn angles.")

    segments = []
    for start, end in zip(points, points[1:]):
        segment = (end[0] - start[0], end[1] - start[1])
        if magnitude(segment) == 0:
            raise ValueError("Consecutive points must not coincide.")
        segments.append(segment)

    angles = []
    for incoming, outgoing in zip(segments, segments[1:]):
        cos_theta = dot_product(incoming, outgoing) / (magnitude(incoming) * magnitude(outgoing))
        cos_theta = clamp(cos_theta, -1.0, 1.0)
        angles.append(radians_to_degrees(math.acos(cos_theta)))

    return {
        "angles": angles,
        "mean": mean(angles),
        "median": median(angles),
        "std_dev": std_dev(angles, sample=sample) if len(angles) > 1 else 0.0,
        "total_length": sum(distance_2d(start, end) for start, end in zip(points, points[1:])),
    }
