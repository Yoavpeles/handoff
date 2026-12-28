"""Tests that every arm driver must pass, whatever is behind it."""

import math

import pytest

from drivers.fake_driver import FakeDriver
from drivers.sim_driver import SimDriver


@pytest.fixture(params=[FakeDriver, SimDriver])
def driver(request):
    """Run each test that asks for a driver once per driver class."""
    return request.param()


def wait_for_arm(driver):
    """Give the arm time to move. The fake arrives instantly."""
    if isinstance(driver, SimDriver):
        driver.step(1)


@pytest.mark.parametrize("joint", range(6))
def test_each_joint_reaches_target(driver, joint):
    targets = [0] * 6
    targets[joint] = 0.5

    driver.set_joint_targets(targets)
    wait_for_arm(driver)

    assert driver.get_joint_positions() == pytest.approx(targets, abs=0.01)


def test_positions_are_returned_as_a_snapshot(driver):
    before = driver.get_joint_positions()

    driver.set_joint_targets([0.5, 0, 0, 0, 0, 0])
    wait_for_arm(driver)

    assert before == pytest.approx([0] * 6, abs=0.01)


def test_changing_returned_positions_does_not_move_the_arm(driver):
    positions = driver.get_joint_positions()
    positions[0] = 0.5

    assert driver.get_joint_positions() == pytest.approx([0] * 6, abs=0.01)


# The bad value comes last, so a driver that checks while it writes gets caught.
@pytest.mark.parametrize(
    "bad_targets",
    [
        [],
        [0.5] * 5,
        [0.5] * 7,
        [0.5, 0, 0, 0, 0, math.nan],
        [0.5, 0, 0, 0, 0, math.inf],
        [0.5, 0, 0, 0, 0, -math.inf],
    ],
    ids=["empty", "too_few", "too_many", "nan", "inf", "minus_inf"],
)
def test_bad_targets_are_rejected_and_arm_stays_still(driver, bad_targets):
    with pytest.raises(ValueError):
        driver.set_joint_targets(bad_targets)
    wait_for_arm(driver)

    assert driver.get_joint_positions() == pytest.approx([0] * 6, abs=0.01)
