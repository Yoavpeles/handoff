"""The simulated arm, seen as raw motors.

Each motor gets a secret zero and direction, like a freshly built arm, so
calibration has something to find. Motor load, temperature and faults are not
simulated.
"""

import math

import mujoco

from arm_service.logic.calibration import JOINT_NAMES, RADIANS_PER_TICK
from drivers.motor_bus import MotorBus, MotorState
from drivers.sim_driver import SimDriver


class SimMotorBus(MotorBus):

    def __init__(self, zero_ticks, directions):
        self.driver = SimDriver()
        self.model = self.driver.model
        self.data = self.driver.data
        self.zero_ticks = list(zero_ticks)
        self.directions = list(directions)
        self.offsets = [0] * 6
        self.limits = [(0, 4095)] * 6
        self.powered = [False] * 6
        self.full_force = self.model.actuator_forcerange.copy()
        # Real motors accept goals past the end stops. Let the sim's do so too.
        self.model.actuator_ctrlrange[:] = [-2 * math.pi, 2 * math.pi]

    def place_by_hand(self, joint, angle_rad) -> None:
        """Move an unpowered joint, as a person would, and hold it there."""
        i = JOINT_NAMES.index(joint)
        self.data.qpos[i] = angle_rad
        self.data.qvel[:] = 0
        self.data.ctrl[i] = angle_rad
        mujoco.mj_forward(self.model, self.data)

    def touching(self) -> set[tuple[str, str]]:
        """Return the pairs of bodies in contact right now. "world" is the floor."""
        bodies = self.model.geom_bodyid
        return {
            tuple(self.model.body(bodies[geom]).name for geom in contact.geom)
            for contact in self.data.contact
            if contact.dist < 0
        }

    def step(self, seconds) -> None:
        self.driver.step(seconds)

    def read_state(self, joint) -> MotorState:
        i = JOINT_NAMES.index(joint)
        ticks = round(self.data.qpos[i] / RADIANS_PER_TICK) * self.directions[i]
        return MotorState((self.zero_ticks[i] + ticks - self.offsets[i]) % 4096, 25)

    def read_homing_offset(self, joint) -> int:
        return self.offsets[JOINT_NAMES.index(joint)]

    def center(self, joint) -> None:
        self.offsets[JOINT_NAMES.index(joint)] += self.read_state(joint).tick - 2048

    def read_limits(self, joint) -> tuple[int, int]:
        return self.limits[JOINT_NAMES.index(joint)]

    def write_limits(self, joint, low, high) -> None:
        self.limits[JOINT_NAMES.index(joint)] = (low, high)

    def power_on(self, joint, torque_limit_pct, speed_deg_s) -> None:
        i = JOINT_NAMES.index(joint)
        self.model.actuator_forcerange[i] = self.full_force[i] * torque_limit_pct / 100
        self.powered[i] = True
        self.set_goal(joint, self.read_state(joint).tick)

    def set_goal(self, joint, tick) -> None:
        i = JOINT_NAMES.index(joint)
        low, high = self.limits[i]
        tick = min(max(tick, low), high)
        from_zero = tick + self.offsets[i] - self.zero_ticks[i]
        self.data.ctrl[i] = from_zero * self.directions[i] * RADIANS_PER_TICK

    def torque_off(self, joint) -> None:
        """Hand the joint back to the person, who holds it where it is."""
        i = JOINT_NAMES.index(joint)
        self.model.actuator_forcerange[i] = self.full_force[i]
        self.data.ctrl[i] = self.data.qpos[i]
        self.powered[i] = False
