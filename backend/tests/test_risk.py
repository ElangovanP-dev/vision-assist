"""Unit tests for obstacle risk scoring."""

from app.risk import level, score_obstacle


def test_close_object_is_emergency():
    assert score_obstacle('chair', 0.8, 'left') == 100


def test_vehicle_in_path_is_emergency():
    assert score_obstacle('car', 4, 'center') == 100


def test_person_centre_two_metres_is_medium():
    assert level(score_obstacle('person', 2.1, 'center')) == 'Medium'


def test_far_side_object_is_low():
    assert level(score_obstacle('chair', 8, 'left')) == 'Low'
