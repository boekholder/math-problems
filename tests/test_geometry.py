import math
import pytest
from src.math_utils.geometry import (
    circle_area,
    degrees_to_radians,
    distance_2d,
    distance_3d,
    radians_to_degrees,
)


def test_distance_2d():
    assert distance_2d((0, 0), (3, 4)) == 5.0
    assert distance_2d((1, 1), (1, 1)) == 0.0
    assert distance_2d((-1, -2), (2, 2)) == 5.0


def test_distance_3d():
    assert distance_3d((0, 0, 0), (1, 2, 2)) == 3.0
    assert distance_3d((2, 2, 2), (2, 2, 2)) == 0.0


def test_circle_area():
    assert circle_area(0) == 0.0
    assert circle_area(1) == pytest.approx(math.pi)
    assert circle_area(2) == pytest.approx(4 * math.pi)
    with pytest.raises(ValueError):
        circle_area(-1)


def test_angle_conversions():
    assert degrees_to_radians(180) == pytest.approx(math.pi)
    assert degrees_to_radians(90) == pytest.approx(math.pi / 2)
    assert radians_to_degrees(math.pi) == pytest.approx(180.0)
    assert radians_to_degrees(0) == 0.0
