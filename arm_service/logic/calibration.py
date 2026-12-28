"""Calibration maths. No hardware here, so all of it can be tested without an arm.

A motor reports its position in ticks, 0 to 4095 per turn. The sim and the rest
of our code use radians. For each joint, two things connect them: the tick at
the sim's 0, and whether ticks go up or down when the sim's angle goes up.
"""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

# Same order as the joints in the sim model and in every driver.
JOINT_NAMES = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper",
]

TICKS_PER_TURN = 4096
MAX_TICK = TICKS_PER_TURN - 1
RADIANS_PER_TICK = 2 * math.pi / TICKS_PER_TURN

# The printed arm's end stops are not exactly at the sim's limits. On arm 1 the
# two ranges differ by up to about 20 degrees. More than this means a mistake.
END_TOLERANCE_RAD = math.radians(30)

# How far outside its measured range a joint may read before check complains.
RANGE_TOLERANCE_RAD = math.radians(3)

STALL_LAG_RAD = math.radians(4)
STALL_MOVEMENT_RATIO = 0.2


class CalibrationError(Exception):
    """The calibration, or a step in making it, can't be trusted."""


@dataclass(frozen=True)
class JointCalibration:
    motor_id: int
    zero_tick: int           # where the sim's angle is 0
    direction: int           # +1 if ticks go up with the sim's angle, else -1
    negative_end_tick: int   # end stop on the sim's negative side
    positive_end_tick: int   # end stop on the sim's positive side
    homing_offset: int       # stored in the motor; it shifts every tick above

    @property
    def min_rad(self) -> float:
        return ticks_to_radians(self.negative_end_tick, self)

    @property
    def max_rad(self) -> float:
        return ticks_to_radians(self.positive_end_tick, self)


def ticks_to_radians(tick, cal: JointCalibration) -> float:
    return (tick - cal.zero_tick) * cal.direction * RADIANS_PER_TICK


def radians_to_ticks(angle_rad, cal: JointCalibration) -> int:
    """Raise CalibrationError if the motor can't be sent to that angle.

    It never wraps around: asked to go from tick 4095 to tick 0, a motor turns
    all the way back instead of taking the short step.
    """
    if not math.isfinite(angle_rad):
        raise CalibrationError(f"angle must be finite, got {angle_rad}")
    tick = cal.zero_tick + cal.direction * round(angle_rad / RADIANS_PER_TICK)
    if not 0 <= tick <= MAX_TICK:
        raise CalibrationError(f"{math.degrees(angle_rad):.1f} deg is outside the motor's single turn")
    return tick


def make_joint_calibration(
    motor_id, zero_tick, negative_end_tick, positive_end_tick, homing_offset, sim_range
) -> JointCalibration:
    """Work out one joint from three ticks recorded by hand.

    Raises CalibrationError if the ticks don't fit sim_range, the joint's
    (min, max) in the sim, in radians.
    """
    low, high = sorted([negative_end_tick, positive_end_tick])
    if not low < zero_tick < high:
        raise CalibrationError(
            f"zero ({zero_tick}) is not between the end stops ({low} and {high}). Either the "
            "joint was not moved to both ends, or it crosses the point where ticks jump from "
            "4095 to 0. If it does cross, run record again with --center"
        )

    direction = 1 if positive_end_tick > negative_end_tick else -1
    cal = JointCalibration(
        motor_id, zero_tick, direction, negative_end_tick, positive_end_tick, homing_offset
    )

    ends = [("negative", cal.min_rad, sim_range[0]), ("positive", cal.max_rad, sim_range[1])]
    for name, measured, expected in ends:
        if abs(measured - expected) > END_TOLERANCE_RAD:
            raise CalibrationError(
                f"the {name} end is at {math.degrees(measured):.0f} deg, but the sim has it at "
                f"{math.degrees(expected):.0f}. Check the zero pose, that the joint reached its "
                "stop, and that it went to the positive end first"
            )
    return cal


def find_joint_problem(tick, homing_offset, cal: JointCalibration) -> str | None:
    """Return why a joint's reading contradicts its calibration, or None."""
    if homing_offset != cal.homing_offset:
        return (
            f"motor's homing offset is {homing_offset}, was {cal.homing_offset} when "
            "calibrated: the motor was replaced or recalibrated"
        )
    angle = ticks_to_radians(tick, cal)
    if not cal.min_rad - RANGE_TOLERANCE_RAD <= angle <= cal.max_rad + RANGE_TOLERANCE_RAD:
        return (
            f"reads {math.degrees(angle):.1f} deg, outside its range of "
            f"{math.degrees(cal.min_rad):.1f} to {math.degrees(cal.max_rad):.1f}"
        )
    return None


def is_stalled(commanded, actual) -> bool:
    """True if the goal kept moving but the joint stopped following.

    Both lists hold distance travelled towards the stop, in radians, over the
    same recent moments, oldest first. A joint that trails behind the goal but
    keeps moving is not stalled.
    """
    goal_moved = commanded[-1] - commanded[0]
    joint_moved = actual[-1] - actual[0]
    lag = commanded[-1] - actual[-1]
    return lag >= STALL_LAG_RAD and joint_moved < STALL_MOVEMENT_RATIO * goal_moved


def save_calibration(path, joints: dict[str, JointCalibration]) -> None:
    """Write the file in one step, so a crash can't leave half of it."""
    path = Path(path)
    data = {name: asdict(joints[name]) for name in JOINT_NAMES}
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def load_calibration(path) -> dict[str, JointCalibration]:
    """Raise CalibrationError unless the file is complete and makes sense."""
    try:
        data = json.loads(Path(path).read_text())
        joints = {name: JointCalibration(**data[name]) for name in JOINT_NAMES}
    except FileNotFoundError:
        raise CalibrationError(f"{path} does not exist: run record first") from None
    except (ValueError, KeyError, TypeError) as error:
        raise CalibrationError(f"{path} is damaged: {error!r}") from error

    for name, cal in joints.items():
        if not all(type(value) is int for value in asdict(cal).values()):
            raise CalibrationError(f"{path}: every value of {name} must be a whole number")
        low, high = sorted([cal.negative_end_tick, cal.positive_end_tick])
        points_up = 1 if cal.positive_end_tick > cal.negative_end_tick else -1
        if cal.direction != points_up or not 0 <= low < cal.zero_tick < high <= MAX_TICK:
            raise CalibrationError(f"{path}: the values of {name} contradict each other")
    return joints
