import math

import pytest

from drivers.safe_driver import SafeDriver, load_limits
from drivers.fake_driver import FakeDriver


@pytest.fixture
def fake():
    return FakeDriver()


@pytest.fixture
def safe(fake):
    return SafeDriver(fake, lower=[-1.0] * 6, upper=[1.0] * 6)


def test_target_inside_limits_is_passed_on(safe, fake):
    safe.set_joint_targets([0.5] * 6)

    assert fake.commands == [[0.5] * 6]
    assert safe.get_joint_positions() == [0.5] * 6


@pytest.mark.parametrize("limit", [-1.0, 1.0])
def test_target_exactly_on_limit_is_allowed(safe, fake, limit):
    safe.set_joint_targets([limit] * 6)

    assert fake.commands == [[limit] * 6]


@pytest.mark.parametrize("joint", range(6))
@pytest.mark.parametrize("bad_angle", [-1.01, 1.01, math.nan])
def test_bad_target_is_rejected_and_not_passed_on(safe, fake, joint, bad_angle):
    targets = [0.0] * 6
    targets[joint] = bad_angle

    with pytest.raises(ValueError):
        safe.set_joint_targets(targets)

    assert fake.commands == []


def test_wrong_number_of_joints_is_rejected(safe, fake):
    with pytest.raises(ValueError):
        safe.set_joint_targets([0.0] * 5)

    assert fake.commands == []


def test_load_limits_converts_degrees_to_radians():
    lower, upper = load_limits("config/arm1.toml")

    assert len(lower) == len(upper) == 6
    assert upper[3] == pytest.approx(math.pi / 2)  # wrist_flex: 90 degrees
    assert lower[3] == pytest.approx(-math.pi / 2)