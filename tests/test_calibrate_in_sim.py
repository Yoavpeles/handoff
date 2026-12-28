"""The whole calibration, run against the MuJoCo arm."""

import math

import pytest

import try_calibration_in_sim as demo
from arm_service.logic.calibration import JOINT_NAMES, CalibrationError
from calibrate import TouchLimits, check_arm, record_arm, touch_stop
from drivers.motor_bus import BusError, MotorState
from drivers.sim_motor_bus import SimMotorBus

IDS = {name: i + 1 for i, name in enumerate(JOINT_NAMES)}
ZEROS = [2000, 2100, 2048, 2010, 2060, 1990]
DIRECTIONS = [1, -1, 1, -1, 1, -1]


@pytest.fixture
def bus():
    return SimMotorBus(ZEROS, DIRECTIONS)


@pytest.fixture
def joints(bus):
    person = demo.SimPerson(bus)
    joints = record_arm(bus, IDS, person)
    person.hold_zero_pose()
    return joints


def touch(bus, joints, joint, side, start_deg=15, limits=demo.SIM_LIMITS):
    cal = joints[joint]
    stop = cal.max_rad if side > 0 else cal.min_rad
    bus.place_by_hand(joint, stop - side * math.radians(start_deg))
    return touch_stop(bus, joint, cal, side, limits, lambda: bus.data.time, bus.step)


def test_demo_script_passes():
    assert demo.run()


def test_record_never_powers_a_motor(bus, monkeypatch):
    def fail(*args):
        raise AssertionError("record powered a motor")

    monkeypatch.setattr(bus, "power_on", fail)
    monkeypatch.setattr(bus, "set_goal", fail)
    record_arm(bus, IDS, demo.SimPerson(bus))


def test_record_without_center_writes_nothing_permanent(bus, joints):
    assert bus.offsets == [0] * 6
    assert bus.limits == [(0, 4095)] * 6


@pytest.mark.parametrize("zero", [0, 5, 1000, 3000, 4090])
def test_center_calibrates_a_motor_mounted_at_any_angle(zero):
    bus = SimMotorBus([zero] * 6, DIRECTIONS)
    person = demo.SimPerson(bus)

    with pytest.raises(CalibrationError, match="--center"):
        record_arm(bus, IDS, person)
    joints = record_arm(bus, IDS, person, center=True)

    person.hold_zero_pose()
    assert check_arm(bus, joints) == {}
    assert [cal.direction for cal in joints.values()] == DIRECTIONS
    for cal, limits in zip(joints.values(), bus.limits):
        assert limits == tuple(sorted([cal.negative_end_tick, cal.positive_end_tick]))


def test_one_wrong_move_only_repeats_that_joint(bus):
    class ClumsyPerson(demo.SimPerson):
        moves = []

        def move_to_end(self, joint, side):
            self.moves.append(joint)
            if self.moves.count("elbow_flex") > 1 or joint != "elbow_flex":
                super().move_to_end(joint, side)

    person = ClumsyPerson(bus)
    record_arm(bus, IDS, person)
    assert [person.moves.count(name) for name in JOINT_NAMES] == [2, 2, 4, 2, 2, 2]


# The elbow's positive stop has its own test below.
@pytest.mark.parametrize(
    "joint, side",
    [(joint, side) for joint in JOINT_NAMES for side in (1, -1) if (joint, side) != ("elbow_flex", 1)],
)
def test_touch_finds_every_stop(bus, joints, joint, side):
    if (joint, side) == ("shoulder_lift", 1):
        # Fold the arm. Stretched out, it hits the table and is too heavy for 20% torque.
        bus.place_by_hand("elbow_flex", math.radians(-95))
        bus.place_by_hand("wrist_flex", math.radians(-90))

    assert abs(math.degrees(touch(bus, joints, joint, side))) < 1
    assert not any(bus.powered)


def test_touch_notices_the_forearm_meeting_the_shoulder(bus, joints):
    # In the sim the forearm hits the arm's own shoulder at about 93 degrees,
    # before the joint limit of 97 that record was given.
    bus.place_by_hand("shoulder_lift", math.radians(-60))
    assert -8 < math.degrees(touch(bus, joints, "elbow_flex", 1)) < -3


def test_touch_works_when_the_motors_own_limit_is_at_the_stop(bus, joints):
    cal = joints["wrist_flex"]
    limits = tuple(sorted([cal.negative_end_tick, cal.positive_end_tick]))
    bus.write_limits("wrist_flex", *limits)

    assert abs(math.degrees(touch(bus, joints, "wrist_flex", 1))) < 1
    assert bus.read_limits("wrist_flex") == limits


def test_touch_is_not_fooled_by_the_table(bus, joints):
    with pytest.raises(CalibrationError):
        touch(bus, joints, "shoulder_lift", 1)
    assert not any(bus.powered)


def test_touch_refuses_to_start_far_from_the_stop(bus, joints):
    with pytest.raises(CalibrationError, match="too far"):
        touch(bus, joints, "wrist_flex", 1, start_deg=40)
    assert not any(bus.powered)


def test_touch_reports_a_stop_that_is_not_there(bus, joints):
    i = JOINT_NAMES.index("wrist_flex")
    bus.model.jnt_range[i] = [-3, 3]
    with pytest.raises(CalibrationError, match="slipped"):
        touch(bus, joints, "wrist_flex", 1)
    assert not any(bus.powered)


class Broken(SimMotorBus):
    """A motor that goes wrong in one way after it gets power."""

    fault = None
    reads = 0

    def read_state(self, joint):
        state = super().read_state(joint)
        if not any(self.powered):
            return state
        self.reads += 1
        if self.fault == "silent" and self.reads > 20:
            raise BusError("no answer")
        if self.fault == "hot" and self.reads > 20:
            return MotorState(state.tick, 60)
        if self.fault == "wheel mode":
            return MotorState(state.tick + 10 * self.reads, 25)
        if self.fault == "wheel mode reversed":
            return MotorState(state.tick - 10 * self.reads, 25)
        return state


@pytest.mark.parametrize(
    "fault, message",
    [
        ("silent", "no answer"),
        ("hot", "60 C"),
        ("wheel mode", "not following"),
        ("wheel mode reversed", "not following"),
    ],
)
def test_any_fault_during_touch_cuts_power(fault, message):
    bus = Broken(ZEROS, DIRECTIONS)
    joints = record_arm(bus, IDS, demo.SimPerson(bus))
    bus.fault = fault
    with pytest.raises((BusError, CalibrationError), match=message):
        touch(bus, joints, "wrist_flex", 1)
    assert not any(bus.powered)


def test_touch_times_out(bus, joints):
    limits = TouchLimits(torque_limit_pct=20, speed_deg_s=8, max_temp_c=50, timeout_s=0.5)
    with pytest.raises(CalibrationError, match="longer"):
        touch(bus, joints, "wrist_flex", 1, limits=limits)
    assert not any(bus.powered)


def test_power_cut_is_retried_and_a_failure_is_loud(bus, joints, monkeypatch):
    tries = []

    def fail(joint):
        tries.append(joint)
        raise BusError("no answer")

    monkeypatch.setattr(bus, "torque_off", fail)
    with pytest.raises(BusError, match="UNPLUG"):
        touch(bus, joints, "wrist_flex", 1)
    assert len(tries) == 5
