"""Calibrate a real arm. See docs/calibration.md.

    python calibrate.py record   move the arm by hand and save its calibration
    python calibrate.py check    does every joint read a possible angle?
    python calibrate.py mirror   show the real arm's pose live in the sim
    python calibrate.py touch wrist_flex +   push one joint gently into its stop
"""

import argparse
import math
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import mujoco

from arm_service.logic.calibration import (
    JOINT_NAMES, MAX_TICK, CalibrationError, find_joint_problem, is_stalled,
    load_calibration, make_joint_calibration, radians_to_ticks, save_calibration,
    ticks_to_radians,
)
from arm_service.logic.config import ConfigError, load_config, require_number
from drivers.motor_bus import BusError
from drivers.sim_driver import MODEL_PATH

RECORD_TRIES = 3

# On the way to these ends the gripper hits the table, unless the arm is folded
# first. Angles in degrees, checked in the sim (tests/test_calibrate_in_sim.py).
FOLD_FIRST = {
    ("shoulder_lift", "positive"): {"elbow_flex": -95, "wrist_flex": -90},
    ("elbow_flex", "positive"): {"shoulder_lift": -60},
}

# touch: the joint starts within MAX_TRAVEL of its stop, and gives up if the
# goal gets OVERSHOOT past where the stop should be.
MAX_TRAVEL_RAD = math.radians(30)
OVERSHOOT_RAD = math.radians(10)
RUNAWAY_RAD = math.radians(5)
BACK_OFF_RAD = math.radians(5)
MAX_STOP_ERROR_RAD = math.radians(3)
LOOP_S = 0.02
STALL_WINDOW = 25  # loops, so half a second
TORQUE_OFF_TRIES = 5


@dataclass(frozen=True)
class TouchLimits:
    torque_limit_pct: float
    speed_deg_s: float
    max_temp_c: float
    timeout_s: float

    @classmethod
    def from_config(cls, config):
        return cls(
            torque_limit_pct=require_number(config, "touch", "torque_limit_pct", maximum=30),
            speed_deg_s=require_number(config, "touch", "speed_deg_s", maximum=10),
            max_temp_c=require_number(config, "touch", "max_temp_c", maximum=60),
            timeout_s=require_number(config, "touch", "timeout_s", maximum=30),
        )


def sim_ranges() -> dict[str, tuple[float, float]]:
    """Each joint's (min, max) in the sim model, in radians."""
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    return {name: tuple(model.joint(name).range) for name in JOINT_NAMES}


def print_fold(joint, side) -> None:
    for other, angle_deg in FOLD_FIRST.get((joint, side), {}).items():
        print(f"  To clear the table, first move {other} to about {angle_deg} degrees.")


class Person:
    """Asks whoever is at the arm to move it. The sim script has its own version."""

    def say(self, message) -> None:
        print(message)

    def hold_zero_pose(self) -> None:
        input("\nPut the whole arm in the zero pose (docs/calibration_poses.png), hold it, press Enter. ")

    def move_to_end(self, joint, side) -> None:
        print_fold(joint, side)
        input(f"{joint}: move it to its {side} end stop, hold it, press Enter. ")


def record_arm(bus, motor_ids, person, center=False) -> dict:
    """Return a calibration for all six joints. Never powers a motor."""
    ranges = sim_ranges()
    for joint in JOINT_NAMES:
        bus.torque_off(joint)

    person.hold_zero_pose()
    if center:
        for joint in JOINT_NAMES:
            bus.center(joint)
    zero_ticks = {joint: bus.read_state(joint).tick for joint in JOINT_NAMES}

    joints = {}
    for joint in JOINT_NAMES:
        for tries_left in reversed(range(RECORD_TRIES)):
            person.move_to_end(joint, "positive")
            positive = bus.read_state(joint).tick
            person.move_to_end(joint, "negative")
            negative = bus.read_state(joint).tick
            try:
                joints[joint] = make_joint_calibration(
                    motor_ids[joint], zero_ticks[joint], negative, positive,
                    bus.read_homing_offset(joint), ranges[joint],
                )
                break
            except CalibrationError as error:
                if tries_left == 0:
                    raise CalibrationError(f"{joint}: {error}") from error
                person.say(f"  Try {joint} again: {error}")

    if center:
        # Centering moved the ticks, so the motor's old limits are now wrong.
        for joint, cal in joints.items():
            bus.write_limits(joint, *sorted([cal.negative_end_tick, cal.positive_end_tick]))
    return joints


def check_arm(bus, joints) -> dict[str, str]:
    """Return a problem for each joint that has one. Empty means all is well.

    A joint that slipped but still reads inside its range is not caught here.
    That is what mirror and touch are for.
    """
    problems = {}
    for joint, cal in joints.items():
        problem = find_joint_problem(bus.read_state(joint).tick, bus.read_homing_offset(joint), cal)
        if problem:
            problems[joint] = problem
    return problems


def touch_stop(bus, joint, cal, side, limits: TouchLimits, clock=time.monotonic, sleep=time.sleep):
    """Push one joint gently into an end stop. Return how far it has moved, in radians.

    side is +1 or -1, in the sim's direction. Nothing is saved. Whatever goes
    wrong, the joint loses power.
    """
    stop = cal.max_rad if side > 0 else cal.min_rad
    state = bus.read_state(joint)
    problem = find_joint_problem(state.tick, bus.read_homing_offset(joint), cal)
    if problem:
        raise CalibrationError(f"{joint} {problem}")
    start = ticks_to_radians(state.tick, cal)
    if (stop - start) * side > MAX_TRAVEL_RAD:
        raise CalibrationError(
            f"{joint} is too far from its stop: move it by hand to within "
            f"{math.degrees(MAX_TRAVEL_RAD):.0f} deg first"
        )

    # The motor refuses goals past its own limits, so it could never push on the
    # stop. Open the limit on this side a little, and put it back afterwards.
    old_limits = bus.read_limits(joint)
    furthest = stop + side * OVERSHOOT_RAD
    furthest_tick = min(max(radians_to_ticks_clamped(furthest, cal), 0), MAX_TICK)
    try:
        bus.write_limits(
            joint, min(old_limits[0], furthest_tick), max(old_limits[1], furthest_tick)
        )
        bus.power_on(joint, limits.torque_limit_pct, limits.speed_deg_s)
        contact = _creep_until_stalled(bus, joint, cal, side, start, furthest, limits, clock, sleep)
        _back_off(bus, joint, cal, side, contact, limits, sleep)
    finally:
        try:
            force_torque_off(bus, joint)
        finally:
            bus.write_limits(joint, *old_limits)
    return contact - stop


def radians_to_ticks_clamped(angle_rad, cal) -> int:
    """Like radians_to_ticks, but stops at the end of the motor's turn."""
    low, high = sorted([ticks_to_radians(0, cal), ticks_to_radians(MAX_TICK, cal)])
    return radians_to_ticks(min(max(angle_rad, low), high), cal)


def _creep_until_stalled(bus, joint, cal, side, start, furthest, limits, clock, sleep) -> float:
    commanded = deque(maxlen=STALL_WINDOW)
    actual = deque(maxlen=STALL_WINDOW)
    started_at = clock()
    while True:
        elapsed = clock() - started_at
        if elapsed > limits.timeout_s:
            raise CalibrationError(f"{joint} took longer than {limits.timeout_s} s")

        state = bus.read_state(joint)
        if state.temperature_c >= limits.max_temp_c:
            raise CalibrationError(f"{joint} is at {state.temperature_c} C")

        angle = ticks_to_radians(state.tick, cal)
        goal_distance = elapsed * math.radians(limits.speed_deg_s)
        distance = (angle - start) * side
        if not -RUNAWAY_RAD <= distance <= goal_distance + RUNAWAY_RAD:
            raise CalibrationError(
                f"{joint} is not following its goal. Either it can't hold the arm's weight at this "
                "torque, something pushed it, or it is not really in position mode"
            )

        commanded.append(goal_distance)
        actual.append(distance)
        if len(actual) == STALL_WINDOW and is_stalled(commanded, actual):
            return angle

        goal = start + side * goal_distance
        if (goal - furthest) * side > 0:
            raise CalibrationError(f"{joint} met no stop where it should be: its zero has slipped")
        bus.set_goal(joint, radians_to_ticks(goal, cal))
        sleep(LOOP_S)


def _back_off(bus, joint, cal, side, contact, limits, sleep) -> None:
    """Move away from the stop at the same slow speed, instead of in one jump."""
    steps = math.ceil(BACK_OFF_RAD / (math.radians(limits.speed_deg_s) * LOOP_S))
    for step in range(1, steps + 1):
        bus.set_goal(joint, radians_to_ticks(contact - side * BACK_OFF_RAD * step / steps, cal))
        sleep(LOOP_S)


def force_torque_off(bus, joint) -> None:
    for _ in range(TORQUE_OFF_TRIES):
        try:
            bus.torque_off(joint)
            return
        except BusError:
            continue
    raise BusError(f"COULD NOT CUT POWER TO {joint.upper()}. UNPLUG THE 12V NOW")


def show_mirror(bus, joints) -> None:
    from drivers.sim_viewer import open_viewer  # only mirror needs a screen

    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)
    with open_viewer(model, data) as viewer:
        while viewer.is_running():
            for i, joint in enumerate(JOINT_NAMES):
                data.qpos[i] = ticks_to_radians(bus.read_state(joint).tick, joints[joint])
            mujoco.mj_forward(model, data)
            viewer.sync()
            time.sleep(LOOP_S)


def print_calibration(joints) -> None:
    print(f"\n{'joint':15}{'zero tick':>10}{'direction':>11}{'min deg':>9}{'max deg':>9}")
    for name, cal in joints.items():
        low, high = math.degrees(cal.min_rad), math.degrees(cal.max_rad)
        print(f"{name:15}{cal.zero_tick:>10}{cal.direction:>+11}{low:>9.1f}{high:>9.1f}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", default="config/arm1.toml")
    commands = parser.add_subparsers(dest="command", required=True)
    record = commands.add_parser("record")
    record.add_argument(
        "--center", action="store_true",
        help="also rewrite each motor's homing offset and limits. LeRobot's calibration stops being valid",
    )
    commands.add_parser("check")
    commands.add_parser("mirror")
    touch = commands.add_parser("touch")
    touch.add_argument("joint", choices=JOINT_NAMES)
    touch.add_argument("side", choices=["+", "-"])
    args = parser.parse_args()

    try:
        return run(args)
    except (BusError, CalibrationError, ConfigError) as error:
        print(f"\nSTOPPED: {error}", file=sys.stderr)
        return 1


def run(args) -> int:
    from drivers.feetech_bus import FeetechBus  # only the real arm needs pyserial

    config = load_config(args.config)
    path = Path(args.config).with_name(f"{config['name']}_calibration.json")
    # Everything that can fail without the arm fails before connecting to it.
    joints = None if args.command == "record" else load_calibration(path)
    limits = TouchLimits.from_config(config) if args.command == "touch" else None

    motor_ids = config["motors"]["ids"]
    try:
        bus = FeetechBus(config["motors"]["port"], motor_ids)
    except OSError as error:
        raise BusError(f"can't open the port: {error}") from error

    try:
        if args.command == "record":
            input("Motors are about to go limp. Support the arm, then press Enter. ")
            joints = record_arm(bus, motor_ids, Person(), center=args.center)
            save_calibration(path, joints)
            print_calibration(joints)
            print(f"\nSaved {path}. Now run mirror and compare the arm with the sim.")
        elif args.command == "check":
            problems = check_arm(bus, joints)
            for joint in JOINT_NAMES:
                print(f"{joint:15}{problems.get(joint, 'ok')}")
            return 1 if problems else 0
        elif args.command == "mirror":
            show_mirror(bus, joints)
        else:
            print_fold(args.joint, "positive" if args.side == "+" else "negative")
            input(f"{args.joint} will move, then go limp. Hand on the 12V plug, then press Enter. ")
            side = 1 if args.side == "+" else -1
            error = touch_stop(bus, args.joint, joints[args.joint], side, limits)
            print(f"The stop is {math.degrees(error):+.1f} deg from where it was recorded.")
            if abs(error) > MAX_STOP_ERROR_RAD:
                raise CalibrationError("the zero has slipped, or something is in the way")
    finally:
        bus.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
