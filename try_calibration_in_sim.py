"""Calibrate the simulated arm, then check the answer. No hardware needed.

    python try_calibration_in_sim.py          prints the results
    python try_calibration_in_sim.py --view   also shows the arm moving

The simulated motors get secret zeros and directions. The same code that
calibrates the real arm has to find them.
"""

import argparse
import math
import random
import sys
import time

from arm_service.logic.calibration import JOINT_NAMES, CalibrationError
from calibrate import (
    FOLD_FIRST, LOOP_S, TouchLimits, check_arm, print_calibration, record_arm, sim_ranges, touch_stop,
)
from drivers.sim_motor_bus import SimMotorBus

# For the simulated arm only. The real arm's values go in config/arm1.toml.
SIM_LIMITS = TouchLimits(torque_limit_pct=20, speed_deg_s=8, max_temp_c=50, timeout_s=10)

HAND_SPEED_DEG_S = 60

# The sim lets the elbow reach 97 degrees, but the forearm meets the arm's own
# shoulder at about 93. A person would feel that and stop.
ELBOW_STOP_RAD = math.radians(92)


class SimPerson:
    """Moves the simulated arm smoothly, where a person would move the real one."""

    def __init__(self, bus, show=lambda seconds: None):
        """show is called after every small movement, to draw it."""
        self.bus = bus
        self.show = show
        self.ranges = sim_ranges()
        self.ranges["elbow_flex"] = (self.ranges["elbow_flex"][0], ELBOW_STOP_RAD)
        self.collisions = set()
        self.moved = []

    def say(self, message):
        print(message)

    def hold_zero_pose(self):
        # Undo the moves in reverse, so a folded arm unfolds the way it came.
        for joint in reversed(self.moved):
            self.move(joint, 0)
        self.moved = []

    def move_to_end(self, joint, side):
        self.hold_zero_pose()
        self.fold_for(joint, side)
        low, high = self.ranges[joint]
        self.move(joint, high if side == "positive" else low)

    def fold_for(self, joint, side):
        for other, angle_deg in FOLD_FIRST.get((joint, side), {}).items():
            self.move(other, math.radians(angle_deg))

    def move(self, joint, target):
        self.moved.append(joint)
        start = self.bus.data.qpos[JOINT_NAMES.index(joint)]
        frames = math.ceil(abs(target - start) / math.radians(HAND_SPEED_DEG_S) / LOOP_S)
        for frame in range(1, frames + 1):
            self.bus.place_by_hand(joint, start + (target - start) * frame / frames)
            self.collisions |= self.bus.touching()
            self.show(LOOP_S)


def run(launch_viewer=None) -> bool:
    zeros = [random.randint(1950, 2150) for _ in JOINT_NAMES]
    directions = [random.choice([-1, 1]) for _ in JOINT_NAMES]
    bus = SimMotorBus(zeros, directions)
    if launch_viewer is None:
        return calibrate_and_test(bus, zeros, directions)
    with launch_viewer(bus.model, bus.data) as viewer:
        return calibrate_and_test(bus, zeros, directions, viewer)


def calibrate_and_test(bus, zeros, directions, viewer=None) -> bool:
    def show(seconds):
        if viewer:
            started_at = time.monotonic()
            viewer.sync()
            time.sleep(max(0, seconds - (time.monotonic() - started_at)))

    def sleep(seconds):
        bus.step(seconds)
        person.collisions |= bus.touching()
        show(seconds)

    person = SimPerson(bus, show)
    results = []

    def report(name, passed, detail):
        results.append(passed)
        print(f"{'PASS' if passed else 'FAIL'}  {name}: {detail}")

    joints = record_arm(bus, {name: i + 1 for i, name in enumerate(JOINT_NAMES)}, person)
    print_calibration(joints)
    print()

    found = [(cal.zero_tick, cal.direction) for cal in joints.values()]
    report("record", found == list(zip(zeros, directions)), "found the secret zeros and directions")

    person.hold_zero_pose()
    report("check", check_arm(bus, joints) == {}, "a healthy arm has no problems")

    def touch(joint):
        person.hold_zero_pose()
        person.move(joint, joints[joint].max_rad - math.radians(15))
        clock = lambda: bus.data.time
        return math.degrees(touch_stop(bus, joint, joints[joint], 1, SIM_LIMITS, clock, sleep))

    error = touch("wrist_flex")
    report("touch", abs(error) < 1, f"stop found {error:+.1f} deg from where it was recorded")

    # Pretend the wrist slipped 8 degrees on its motor.
    wrist = JOINT_NAMES.index("wrist_flex")
    bus.zero_ticks[wrist] -= directions[wrist] * round(8 * 4096 / 360)
    error = touch("wrist_flex")
    report("slipped joint", abs(error + 8) < 1, f"stop found {error:+.1f} deg off, expected about -8")

    # Pretend the motor was swapped for one with another stored offset.
    bus.offsets[wrist] += 500
    problems = check_arm(bus, joints)
    report("swapped motor", list(problems) == ["wrist_flex"], "check names the right joint")

    report("collisions", not person.collisions, f"touched: {sorted(person.collisions) or 'nothing'}")
    return all(results)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--view", action="store_true", help="show the arm")
    args = parser.parse_args()

    launch = None
    if args.view:
        from drivers.sim_viewer import open_viewer
        launch = open_viewer
    try:
        passed = run(launch)
    except CalibrationError as error:
        print(f"FAIL  {error}")
        passed = False
    print("\nAll good." if passed else "\nSomething is wrong.")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
