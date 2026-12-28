from abc import ABC, abstractmethod
from dataclasses import dataclass


class BusError(Exception):
    """A motor did not answer, answered nonsense, or reported a fault."""


@dataclass(frozen=True)
class MotorState:
    tick: int
    temperature_c: int


class MotorBus(ABC):
    """The motors of one arm, one at a time and in raw ticks.

    Calibration needs this lower level. Everything else goes through ArmDriver,
    which works in radians and needs a calibration first. Every method raises
    BusError if the motor doesn't confirm.
    """

    @abstractmethod
    def read_state(self, joint) -> MotorState: ...

    @abstractmethod
    def read_homing_offset(self, joint) -> int:
        """Return the shift stored in the motor: reading = true position - offset."""

    @abstractmethod
    def center(self, joint) -> None:
        """Change the homing offset so the present position reads about 2048."""

    @abstractmethod
    def read_limits(self, joint) -> tuple[int, int]:
        """Return the motor's own lowest and highest goal, in ticks."""

    @abstractmethod
    def write_limits(self, joint, low, high) -> None: ...

    @abstractmethod
    def power_on(self, joint, torque_limit_pct, speed_deg_s) -> None:
        """Hold the present position, with a cap on torque and speed."""

    @abstractmethod
    def set_goal(self, joint, tick) -> None: ...

    @abstractmethod
    def torque_off(self, joint) -> None: ...
