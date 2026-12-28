import math
from abc import ABC, abstractmethod


class ArmDriver(ABC):

    @abstractmethod
    def set_joint_targets(self, angles_rad) -> None:
        """Send a target angle, in radians, to all 6 joints.

        Raises ValueError, and sends nothing, unless given 6 finite numbers.
        """

    @abstractmethod
    def get_joint_positions(self):
        """Return the 6 actual joint angles, in radians, as a snapshot."""


def check_joint_targets(angles_rad) -> None:
    """Raise ValueError unless angles_rad is 6 finite numbers.

    Every driver calls this before it acts on a command. It does not check
    joint limits: that is the safety module's job.
    """
    if len(angles_rad) != 6:
        raise ValueError(f"expected 6 joint angles, got {len(angles_rad)}")
    if not all(math.isfinite(angle) for angle in angles_rad):
        raise ValueError(f"joint angles must be finite, got {angles_rad}")
