import math

import pytest

from drivers.fake_driver import FakeDriver


def test_commands_are_recorded_in_order():
    driver = FakeDriver()
    first = [0.1, 0, 0, 0, 0, 0]
    second = [0.2, 0, 0, 0, 0, 0]

    driver.set_joint_targets(first)
    driver.set_joint_targets(second)

    assert driver.commands == [first, second]


def test_recorded_command_does_not_change_with_the_callers_list():
    driver = FakeDriver()
    targets = [0.1, 0, 0, 0, 0, 0]

    driver.set_joint_targets(targets)
    targets[0] = 0.9

    assert driver.commands == [[0.1, 0, 0, 0, 0, 0]]


def test_rejected_command_is_not_recorded():
    driver = FakeDriver()

    with pytest.raises(ValueError):
        driver.set_joint_targets([math.nan] * 6)

    assert driver.commands == []
