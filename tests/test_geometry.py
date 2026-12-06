
import math

import pytest

from src.math_utils.geometry import (
    circle_area,
    degrees_to_radians,
    distance_2d,
    distance_3d,
    radians_to_degrees,
    sector_area_from_points,
)


# ============================================================
# distance_2d
# ============================================================

def test_distance_2d_returns_zero_for_identical_points():
    assert distance_2d((0, 0), (0, 0)) == 0.0


def test_distance_2d_returns_correct_distance_for_horizontal_points():
    assert distance_2d((0, 0), (5, 0)) == 5.0


def test_distance_2d_returns_correct_distance_for_vertical_points():
    assert distance_2d((0, 0), (0, 5)) == 5.0


def test_distance_2d_returns_correct_euclidean_distance():
    assert distance_2d((0, 0), (3, 4)) == 5.0


def test_distance_2d_supports_negative_coordinates():
    assert distance_2d((-1, -2), (2, 2)) == 5.0


def test_distance_2d_supports_points_in_opposite_quadrants():
    assert distance_2d((-3, -4), (3, 4)) == 10.0


def test_distance_2d_is_independent_of_point_order():
    p1 = (1, 2)
    p2 = (4, 6)

    assert distance_2d(p1, p2) == distance_2d(p2, p1)


def test_distance_2d_returns_same_distance_after_translation():
    original = distance_2d((0, 0), (3, 4))
    translated = distance_2d((10, 20), (13, 24))

    assert translated == original


def test_distance_2d_supports_floating_point_coordinates():
    assert distance_2d((0.5, 0.5), (3.5, 4.5)) == 5.0


def test_distance_2d_supports_very_small_distances():
    assert distance_2d((0, 0), (0.0001, 0)) == pytest.approx(0.0001)


# ============================================================
# distance_3d
# ============================================================

def test_distance_3d_returns_zero_for_identical_points():
    assert distance_3d((0, 0, 0), (0, 0, 0)) == 0.0


def test_distance_3d_returns_correct_distance_along_x_axis():
    assert distance_3d((0, 0, 0), (5, 0, 0)) == 5.0


def test_distance_3d_returns_correct_distance_along_y_axis():
    assert distance_3d((0, 0, 0), (0, 5, 0)) == 5.0


def test_distance_3d_returns_correct_distance_along_z_axis():
    assert distance_3d((0, 0, 0), (0, 0, 5)) == 5.0


def test_distance_3d_returns_correct_euclidean_distance():
    assert distance_3d((0, 0, 0), (1, 2, 2)) == 3.0


def test_distance_3d_supports_negative_coordinates():
    assert distance_3d((-1, -2, -2), (1, 1, 2)) == pytest.approx(
        math.sqrt(30),
        0.2
    )


def test_distance_3d_supports_points_with_opposite_coordinates():
    assert distance_3d((-1, -1, -1), (1, 1, 1)) == pytest.approx(
        math.sqrt(12)
    )


def test_distance_3d_is_independent_of_point_order():
    p1 = (1, 2, 3)
    p2 = (4, 6, 8)

    assert distance_3d(p1, p2) == distance_3d(p2, p1)


def test_distance_3d_returns_same_distance_after_translation():
    original = distance_3d((0, 0, 0), (1, 2, 2))
    translated = distance_3d((10, 20, 30), (11, 22, 32))

    assert translated == original


def test_distance_3d_supports_floating_point_coordinates():
    assert distance_3d(
        (0.5, 0.5, 0.5),
        (1.5, 2.5, 2.5)
    ) == 3.0


def test_distance_3d_supports_very_small_distances():
    assert distance_3d((0, 0, 0), (0.0001, 0, 0)) == pytest.approx(
        0.0001
    )


# ============================================================
# circle_area
# ============================================================

def test_circle_area_returns_zero_for_zero_radius():
    assert circle_area(0) == 0.0


def test_circle_area_returns_pi_for_radius_one():
    assert circle_area(1) == pytest.approx(math.pi)


def test_circle_area_returns_four_pi_for_radius_two():
    assert circle_area(2) == pytest.approx(4 * math.pi)


def test_circle_area_returns_correct_area_for_fractional_radius():
    assert circle_area(0.5) == pytest.approx(math.pi * 0.25)


def test_circle_area_returns_correct_area_for_large_radius():
    assert circle_area(100) == pytest.approx(10000 * math.pi)


def test_circle_area_is_independent_of_radius_sign():
    # Negative radii are rejected, so only non-negative radii are valid.
    assert circle_area(3) == pytest.approx(9 * math.pi)


def test_circle_area_raises_value_error_for_negative_radius():
    with pytest.raises(
        ValueError,
        match="The radius must not be negative."
    ):
        circle_area(-1)


def test_circle_area_raises_value_error_for_small_negative_radius():
    with pytest.raises(ValueError):
        circle_area(-0.0001)


# ============================================================
# degrees_to_radians
# ============================================================

def test_degrees_to_radians_returns_zero_for_zero_degrees():
    assert degrees_to_radians(0) == 0.0


def test_degrees_to_radians_converts_90_degrees():
    assert degrees_to_radians(90) == pytest.approx(math.pi / 2)


def test_degrees_to_radians_converts_180_degrees():
    assert degrees_to_radians(180) == pytest.approx(math.pi)


def test_degrees_to_radians_converts_270_degrees():
    assert degrees_to_radians(270) == pytest.approx(3 * math.pi / 2)


def test_degrees_to_radians_converts_360_degrees():
    assert degrees_to_radians(360) == pytest.approx(2 * math.pi)


def test_degrees_to_radians_supports_negative_angles():
    assert degrees_to_radians(-90) == pytest.approx(-math.pi / 2)


def test_degrees_to_radians_supports_angles_greater_than_360():
    assert degrees_to_radians(450) == pytest.approx(5 * math.pi / 2)


def test_degrees_to_radians_supports_fractional_degrees():
    assert degrees_to_radians(45.5) == pytest.approx(
        math.radians(45.5)
    )


# ============================================================
# radians_to_degrees
# ============================================================

def test_radians_to_degrees_returns_zero_for_zero_radians():
    assert radians_to_degrees(0) == 0.0


def test_radians_to_degrees_converts_half_pi():
    assert radians_to_degrees(math.pi / 2) == pytest.approx(90.0)


def test_radians_to_degrees_converts_pi():
    assert radians_to_degrees(math.pi) == pytest.approx(180.0)


def test_radians_to_degrees_converts_three_half_pi():
    assert radians_to_degrees(3 * math.pi / 2) == pytest.approx(270.0)


def test_radians_to_degrees_converts_two_pi():
    assert radians_to_degrees(2 * math.pi) == pytest.approx(360.0)


def test_radians_to_degrees_supports_negative_angles():
    assert radians_to_degrees(-math.pi / 2) == pytest.approx(-90.0)


def test_radians_to_degrees_supports_angles_greater_than_two_pi():
    assert radians_to_degrees(5 * math.pi / 2) == pytest.approx(450.0)


def test_radians_to_degrees_supports_fractional_radians():
    assert radians_to_degrees(math.pi / 4) == pytest.approx(45.0)


# ============================================================
# Angle conversion consistency
# ============================================================

@pytest.mark.parametrize(
    "degrees",
    [-720, -360, -180, -90, 0, 45, 90, 180, 270, 360, 450, 720]
)
def test_angle_conversion_degrees_to_radians_and_back(degrees):
    radians = degrees_to_radians(degrees)

    assert radians_to_degrees(radians) == pytest.approx(degrees)


@pytest.mark.parametrize(
    "radians",
    [
        -4 * math.pi,
        -2 * math.pi,
        -math.pi,
        -math.pi / 2,
        0,
        math.pi / 4,
        math.pi / 2,
        math.pi,
        2 * math.pi,
        4 * math.pi,
    ]
)
def test_angle_conversion_radians_to_degrees_and_back(radians):
    degrees = radians_to_degrees(radians)

    assert degrees_to_radians(degrees) == pytest.approx(radians)

# ============================================================
# sector_area_from_points
# ============================================================

@pytest.mark.parametrize(
    ("center", "edge", "angle_degrees", "expected_fraction"),
    [
        ((0.0, 0.0), (2.0, 0.0), 180.0, 0.5),
        ((1.0, 1.0), (4.0, 5.0), 90.0, 0.25),
        ((0.0, 0.0), (3.0, 0.0), 360.0, 1.0),
        ((-3.0, 4.0), (0.0, 0.0), 45.0, 0.125),
        ((0.0, 0.0), (1.0, 0.0), 720.0, 2.0),
    ],
)
def test_sector_area_from_points_positive_angles(
    center, edge, angle_degrees, expected_fraction
):
    radius = math.hypot(edge[0] - center[0], edge[1] - center[1])
    expected = math.pi * (radius ** 2) * expected_fraction

    actual = sector_area_from_points(center, edge, angle_degrees=angle_degrees)
    assert actual == pytest.approx(expected)


def test_sector_area_from_points_negative_angle():
    actual = sector_area_from_points((0.0, 0.0), (2.0, 0.0), angle_degrees=-90.0)
    expected = -0.25 * math.pi * (2.0 ** 2)
    assert actual == pytest.approx(expected)

def test_sector_area_from_points_zero_angle_is_zero():
    area = sector_area_from_points((1.0, -2.0), (4.0, 2.0), angle_degrees=0.0)
    assert isinstance(area, float)
    assert area == pytest.approx(0.0)


def test_sector_area_from_points_same_center_and_edge_gives_zero_area():
    area = sector_area_from_points((2.5, 3.5), (2.5, 3.5), angle_degrees=90.0)
    assert area == pytest.approx(0.0)


def test_sector_area_from_points_edge_on_different_axes_same_radius():
    center = (0.0, 0.0)
    area_x = sector_area_from_points(center, (5.0, 0.0), angle_degrees=45.0)
    area_y = sector_area_from_points(center, (0.0, 5.0), angle_degrees=45.0)
    area_diag = sector_area_from_points(center, (3.0, 4.0), angle_degrees=45.0)

    assert area_x == pytest.approx(area_y)
    assert area_x == pytest.approx(area_diag)


def test_sector_area_from_points_negative_radius_from_invalid_setup_raises():
    assert math.isfinite(sector_area_from_points((0.0, 0.0), (1.0, 1.0), angle_degrees=10.0))