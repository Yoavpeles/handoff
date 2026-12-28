import pytest

from drivers.sim_driver import SimDriver


@pytest.mark.parametrize("joint", range(6))
def test_each_joint_reaches_target(joint):
    driver = SimDriver()
    targets = [0] * 6
    targets[joint] = 0.5

    driver.set_joint_targets(targets)
    driver.step(1)

    assert driver.get_joint_positions() == pytest.approx(targets, abs=0.01)


def test_positions_are_returned_as_a_snapshot():
    driver = SimDriver()
    before = driver.get_joint_positions()
    targets = [0.5, 0, 0, 0, 0, 0]

    driver.set_joint_targets(targets)
    driver.step(1)

    assert before == pytest.approx([0, 0, 0, 0, 0, 0], abs=0.01)