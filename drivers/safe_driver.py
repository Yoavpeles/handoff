import math
import tomllib

from drivers.arm_interface import ArmDriver, check_joint_targets

JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]


def load_limits(path):
    """Read a config file. Return (lower, upper) limits in radians."""
    with open(path, "rb") as file:
        config = tomllib.load(file)
        joints = config["joints"]
        step_limit = config["step_limit_rad"]

    lower = [math.radians(joints[name]["min_deg"]) for name in JOINT_NAMES]
    upper = [math.radians(joints[name]["max_deg"]) for name in JOINT_NAMES]
    return lower, upper, step_limit


def check_joint_limits(angles_rad, lower, upper) -> None:
    """Raise ValueError if any angle is outside its joint's limits."""
    for name, angle, low, high in zip(JOINT_NAMES, angles_rad, lower, upper):
        if not low <= angle <= high:
            raise ValueError(f"{name}: {angle} is outside {low} to {high} rad")

def check_step_limit(target_angles, current_angles, step_limit):
    for name, target , current in zip(JOINT_NAMES, target_angles , current_angles):
        if abs(target - current) > step_limit:
            raise ValueError(f"{name}: {target - current} is over the step limit - {step_limit} ")

class SafeDriver(ArmDriver):
    """Wraps another driver and only passes on commands inside the limits."""

    def __init__(self, inner: ArmDriver, lower, upper, step_limit):
        check_joint_targets(lower)
        check_joint_targets(upper)
        self.inner = inner
        self.lower = list(lower)
        self.upper = list(upper)
        self.step_limit = step_limit

    def set_joint_targets(self, angles_rad) -> None:
        check_joint_targets(angles_rad)
        check_joint_limits(angles_rad, self.lower, self.upper)
        check_step_limit(angles_rad,self.get_joint_positions(),self.step_limit)
        self.inner.set_joint_targets(angles_rad)

    def get_joint_positions(self):
        return self.inner.get_joint_positions()