from abc import ABC, abstractmethod


class ArmDriver(ABC):

    @abstractmethod
    def set_joint_targets(self, angles_rad) -> None:
        """Send a target angle, in radians, to all 6 joints."""
    
    @abstractmethod
    def get_joint_positions(self):
        """Return the 6 actual joint angles, in radians, as a snapshot."""