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
    TouchLimits, check_arm, print_calibration, record_arm, sim_ranges, touch_stop,
)
from drivers.sim_motor_bus import SimMotorBus

# For the simulated arm only. The real arm's values go in config/arm1.toml.
SIM_LIMITS = TouchLimits(torque_limit_pct=20, speed_deg_s=8, max_temp_c=50, timeout_s=10)


class SimPerson:
    """Moves the simulated arm where a person would move the real one."""

    def __init__(self, bus, pause=lambda: None):
        self.bus = bus
        self.pause = pause
        self.ranges = sim_ranges()

    def say(self, message):
        print(message)

    def hold_zero_pose(self):
        for joint in JOINT_NAMES:
            self.bus.place_by_hand(joint, 0)
        self.pause()

    def move_to_end(self, joint, side):
        self.hold_zero_pose()
        low, high = self.ranges[joint]
        self.bus.place_by_hand(joint, high if side == "positive" else low)
        self.pause()


def run(launch_viewer=None) -> bool:
    zeros = [random.randint(1950, 2150) for _ in JOINT_NAMES]
    directions = [random.choice([-1, 1]) for _ in JOINT_NAMES]
    bus = SimMotorBus(zeros, directions)
    if launch_viewer is None:
        return calibrate_and_test(bus, zeros, directions)
    with launch_viewer(bus.model, bus.data) as viewer:
        return calibrate_and_test(bus, zeros, directions, viewer)


def calibrate_and_test(bus, zeros, directions, viewer=None) -> bool:
    def sleep(seconds):
        bus.step(seconds)
        if viewer:
            viewer.sync()
            time.sleep(seconds)

    def pause():
        if viewer:
            viewer.sync()
            time.sleep(0.5)

    person = SimPerson(bus, pause)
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
        bus.place_by_hand(joint, joints[joint].max_rad - math.radians(15))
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

    return all(results)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--view", action="store_true", help="show the arm")
    args = parser.parse_args()

    launch = None
    if args.view:
        import mujoco.viewer
        launch = mujoco.viewer.launch_passive
    try:
        passed = run(launch)
    except CalibrationError as error:
        print(f"FAIL  {error}")
        passed = False
    print("\nAll good." if passed else "\nSomething is wrong.")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
