
import copy
import math

import pytest

from src.math_utils.path_analysis import turn_angle_summary


def _path_with_turns(turns_degrees, step=1.0, start=(0.0, 0.0), heading_degrees=0.0):
    """Builds a path that turns (counter-clockwise) by the given angles at its interior points."""
    points = [start]
    heading = heading_degrees
    for turn in [0.0, *turns_degrees]:
        heading += turn
        x, y = points[-1]
        points.append(
            (x + step * math.cos(math.radians(heading)), y + step * math.sin(math.radians(heading)))
        )
    return points


# ============================================================
# turn_angle_summary: input validation
# ============================================================

@pytest.mark.parametrize(
    "points",
    [
        [],
        [(0.0, 0.0)],
        [(0.0, 0.0), (1.0, 1.0)],
    ],
)
def test_turn_angle_summary_requires_at_least_three_points(points):
    with pytest.raises(ValueError):
        turn_angle_summary(points)


def test_turn_angle_summary_rejects_zero_length_segment():
    with pytest.raises(ValueError):
        turn_angle_summary([(0.0, 0.0), (1.0, 0.0), (1.0, 0.0), (2.0, 1.0)])


# ============================================================
# turn_angle_summary: turn angles
# ============================================================

def test_turn_angle_summary_straight_path_has_zero_angles():
    result = turn_angle_summary([(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (5.0, 0.0)])

    assert result["angles"] == pytest.approx([0.0, 0.0])


def test_turn_angle_summary_right_angle_turn():
    result = turn_angle_summary([(0.0, 0.0), (2.0, 0.0), (2.0, 3.0)])

    assert result["angles"] == pytest.approx([90.0])


@pytest.mark.parametrize("turn", [10.0, 30.0, 45.0, 60.0, 89.0])
def test_turn_angle_summary_acute_turns(turn):
    result = turn_angle_summary(_path_with_turns([turn]))

    assert result["angles"] == pytest.approx([turn])


def test_turn_angle_summary_left_and_right_turns_are_unsigned():
    result = turn_angle_summary(_path_with_turns([45.0, -45.0, -30.0]))

    assert result["angles"] == pytest.approx([45.0, 45.0, 30.0])


def test_turn_angle_summary_collinear_float_points_do_not_raise():
    # dot / (|u| * |v|) evaluates to slightly above 1.0 in floating point here
    result = turn_angle_summary([(0.0, 0.0), (0.1, 0.7), (0.2, 1.4)])

    assert result["angles"] == pytest.approx([0.0], abs=1e-6)


def test_turn_angle_summary_full_reversal_is_180_degrees():
    result = turn_angle_summary([(0.0, 0.0), (3.0, 0.0), (1.0, 0.0)])

    assert result["angles"] == pytest.approx([180.0])


@pytest.mark.parametrize("turn", [100.0, 120.0, 135.0, 150.0, 179.0])
def test_turn_angle_summary_obtuse_turns(turn):
    result = turn_angle_summary(_path_with_turns([turn]))

    assert result["angles"] == pytest.approx([turn])


def test_turn_angle_summary_reversal_with_float_rounding():
    # dot / (|u| * |v|) evaluates to slightly below -1.0 in floating point here
    result = turn_angle_summary([(0.0, 0.0), (0.1, 0.7), (0.0, 0.0)])

    assert result["angles"] == pytest.approx([180.0], abs=1e-6)


# ============================================================
# turn_angle_summary: statistics and length
# ============================================================

def test_turn_angle_summary_total_length():
    result = turn_angle_summary([(0.0, 0.0), (3.0, 4.0), (3.0, 10.0), (0.0, 6.0)])

    assert result["total_length"] == pytest.approx(5.0 + 6.0 + 5.0)


def test_turn_angle_summary_single_turn_has_zero_std_dev():
    result = turn_angle_summary([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)])

    assert result["mean"] == pytest.approx(90.0)
    assert result["median"] == pytest.approx(90.0)
    assert result["std_dev"] == 0.0


def test_turn_angle_summary_sample_and_population_std_dev():
    points = _path_with_turns([0.0, 45.0, 90.0])

    sample = turn_angle_summary(points)
    population = turn_angle_summary(points, sample=False)

    assert sample["mean"] == pytest.approx(45.0)
    assert sample["median"] == pytest.approx(45.0)
    assert sample["std_dev"] == pytest.approx(45.0)
    assert population["std_dev"] == pytest.approx(math.sqrt(1350.0))


def test_turn_angle_summary_statistics_with_obtuse_turns():
    result = turn_angle_summary(_path_with_turns([30.0, 150.0, 90.0, 120.0]))

    assert result["angles"] == pytest.approx([30.0, 150.0, 90.0, 120.0])
    assert result["mean"] == pytest.approx(97.5)
    assert result["median"] == pytest.approx(105.0)
    assert result["std_dev"] == pytest.approx(math.sqrt(7875.0 / 3.0))


def test_turn_angle_summary_back_and_forth_path():
    points = [(0.0, 0.0), (2.0, 0.0), (0.0, 0.0), (2.0, 0.0)]

    result = turn_angle_summary(points, sample=False)

    assert result["angles"] == pytest.approx([180.0, 180.0])
    assert result["mean"] == pytest.approx(180.0)
    assert result["std_dev"] == pytest.approx(0.0)
    assert result["total_length"] == pytest.approx(6.0)


# ============================================================
# turn_angle_summary: invariants
# ============================================================

def test_turn_angle_summary_is_translation_and_scale_invariant():
    turns = [20.0, 70.0, 40.0]
    base = turn_angle_summary(_path_with_turns(turns))
    moved = turn_angle_summary(_path_with_turns(turns, step=3.5, start=(-7.0, 12.0)))

    assert moved["angles"] == pytest.approx(base["angles"])
    assert moved["total_length"] == pytest.approx(3.5 * base["total_length"])


def test_turn_angle_summary_reversed_path_has_reversed_angles():
    points = _path_with_turns([15.0, 60.0, 85.0], heading_degrees=33.0)

    forward = turn_angle_summary(points)
    backward = turn_angle_summary(list(reversed(points)))

    assert backward["angles"] == pytest.approx(list(reversed(forward["angles"])))
    assert backward["total_length"] == pytest.approx(forward["total_length"])


def test_turn_angle_summary_does_not_mutate_input():
    points = [(0.0, 0.0), (1.0, 0.0), (1.0, 2.0), (4.0, 2.0)]
    original = copy.deepcopy(points)

    turn_angle_summary(points)

    assert points == original
