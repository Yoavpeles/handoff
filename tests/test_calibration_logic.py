import json
import math
from dataclasses import replace

import pytest

from arm_service.logic.calibration import (
    JOINT_NAMES, CalibrationError, JointCalibration, find_joint_problem, is_stalled,
    load_calibration, make_joint_calibration, radians_to_ticks, save_calibration,
    ticks_to_radians,
)
from arm_service.logic.config import ConfigError, load_config, require_number

UP = JointCalibration(1, 2048, 1, 1048, 3048, 100)
DOWN = JointCalibration(1, 2048, -1, 3048, 1048, 100)
SIM_RANGE = (math.radians(-88), math.radians(88))


@pytest.mark.parametrize("cal", [UP, DOWN])
def test_zero_tick_is_zero_radians(cal):
    assert ticks_to_radians(2048, cal) == 0


def test_direction_flips_the_sign():
    assert ticks_to_radians(3072, UP) == pytest.approx(math.pi / 2)
    assert ticks_to_radians(3072, DOWN) == pytest.approx(-math.pi / 2)


@pytest.mark.parametrize("cal", [UP, DOWN])
@pytest.mark.parametrize("tick", [0, 1, 1500, 2048, 4095])
def test_ticks_survive_the_round_trip(cal, tick):
    assert radians_to_ticks(ticks_to_radians(tick, cal), cal) == tick


@pytest.mark.parametrize("angle", [math.pi * 1.01, -math.pi * 1.01, math.nan, math.inf])
def test_unreachable_angles_are_refused_not_wrapped(angle):
    with pytest.raises(CalibrationError):
        radians_to_ticks(angle, UP)


def test_direction_comes_from_which_end_has_more_ticks():
    assert make_joint_calibration(1, 2048, 1048, 3048, 0, SIM_RANGE).direction == 1
    assert make_joint_calibration(1, 2048, 3048, 1048, 0, SIM_RANGE).direction == -1


def test_joint_that_crosses_the_tick_jump_is_refused():
    # True range 3500 to 5500, so the upper end reads 5500 - 4096 = 1404.
    with pytest.raises(CalibrationError, match="--center"):
        make_joint_calibration(1, 4090, 3500, 1404, 0, SIM_RANGE)


def test_joint_that_never_moved_is_refused():
    with pytest.raises(CalibrationError):
        make_joint_calibration(1, 2048, 2048, 2048, 0, SIM_RANGE)


def test_joint_that_missed_its_end_stop_is_refused():
    with pytest.raises(CalibrationError, match="positive end"):
        make_joint_calibration(1, 2048, 1048, 2200, 0, SIM_RANGE)


def test_gripper_ends_given_in_the_wrong_order_are_refused():
    closed, opened = 1934, 3186
    gripper_range = (math.radians(-10), math.radians(100))
    make_joint_calibration(6, 2048, closed, opened, 0, gripper_range)
    with pytest.raises(CalibrationError):
        make_joint_calibration(6, 2048, opened, closed, 0, gripper_range)


def test_healthy_reading_has_no_problem():
    assert find_joint_problem(2048, 100, UP) is None


def test_changed_homing_offset_is_a_problem():
    assert "homing offset" in find_joint_problem(2048, 101, UP)


@pytest.mark.parametrize("cal", [UP, DOWN])
@pytest.mark.parametrize("tick", [900, 3200])
def test_reading_outside_the_range_is_a_problem(cal, tick):
    assert "outside" in find_joint_problem(tick, 100, cal)


def ramp(end_deg, count=25):
    return [math.radians(end_deg * i / (count - 1)) for i in range(count)]


def test_following_closely_is_not_a_stall():
    assert not is_stalled(ramp(10), ramp(10))


def test_not_moving_is_a_stall():
    assert is_stalled(ramp(10), [0] * 25)


def test_moving_slowly_far_behind_is_not_a_stall():
    assert not is_stalled(ramp(10), ramp(4))


def test_not_moving_yet_with_the_goal_still_close_is_not_a_stall():
    assert not is_stalled(ramp(2), [0] * 25)


def test_save_then_load_gives_the_same_calibration(tmp_path):
    joints = {name: replace(UP, motor_id=i + 1) for i, name in enumerate(JOINT_NAMES)}
    save_calibration(tmp_path / "arm.json", joints)
    assert load_calibration(tmp_path / "arm.json") == joints


def test_missing_file_is_refused(tmp_path):
    with pytest.raises(CalibrationError, match="record"):
        load_calibration(tmp_path / "none.json")


@pytest.mark.parametrize(
    "change",
    [{"direction": -1}, {"zero_tick": None}, {"zero_tick": 5000}, {"zero_tick": 2048.5}, {"extra": 1}],
)
def test_damaged_file_is_refused(tmp_path, change):
    path = tmp_path / "arm.json"
    save_calibration(path, {name: UP for name in JOINT_NAMES})
    data = json.loads(path.read_text())
    data["gripper"].update(change)
    path.write_text(json.dumps(data))
    with pytest.raises(CalibrationError):
        load_calibration(path)


def test_file_with_a_joint_missing_is_refused(tmp_path):
    path = tmp_path / "arm.json"
    path.write_text("{}")
    with pytest.raises(CalibrationError):
        load_calibration(path)


@pytest.mark.parametrize("value", ["", 0, -1, 31, "20", True, math.nan, math.inf])
def test_blank_or_silly_limits_are_refused(value):
    with pytest.raises(ConfigError):
        require_number({"touch": {"torque_limit_pct": value}}, "touch", "torque_limit_pct", 30)


@pytest.mark.parametrize("config", [{}, {"touch": {}}])
def test_missing_limits_are_refused(config):
    with pytest.raises(ConfigError, match="blank"):
        require_number(config, "touch", "torque_limit_pct", 30)


def test_arm1_config_lists_all_six_motors():
    ids = load_config("config/arm1.toml")["motors"]["ids"]
    assert list(ids) == JOINT_NAMES
    assert sorted(ids.values()) == [1, 2, 3, 4, 5, 6]
