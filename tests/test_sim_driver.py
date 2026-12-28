import pytest

from drivers.sim_driver import SimDriver


def test_shoulder_pan_reaches_target():
    driver = SimDriver()
    targets = [0.5, 0, 0, 0, 0, 0]

    driver.set_joint_targets(targets)
    driver.step(1)

    assert driver.get_joint_positions() == pytest.approx(targets, abs=0.01)