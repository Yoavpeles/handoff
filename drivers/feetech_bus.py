"""Talks to real STS3215 motors over the serial adapter.

Every message is: FF FF, motor id, length, instruction, parameters, checksum.
Addresses are from Feetech's STS control table. Two-byte values go low byte first.
"""

import serial

from drivers.motor_bus import BusError, MotorBus, MotorState

BAUD_RATE = 1_000_000
REPLY_TIMEOUT_S = 0.05
TRIES = 3

READ = 2
WRITE = 3

MIN_LIMIT = 9
MAX_LIMIT = 11
HOMING_OFFSET = 31
OPERATING_MODE = 33
TORQUE_ENABLE = 40
GOAL_POSITION = 42
GOAL_SPEED = 46
TORQUE_LIMIT = 48
LOCK = 55
PRESENT_POSITION = 56
PRESENT_TEMPERATURE = 63

MAX_OFFSET = 2047  # the motor stores 11 bits plus a sign


def decode_signed(value, sign_bit) -> int:
    """Feetech stores a sign bit and a size, not two's complement."""
    size = value & ((1 << sign_bit) - 1)
    return -size if value >> sign_bit & 1 else size


def encode_signed(value, sign_bit) -> int:
    return abs(value) | (1 << sign_bit if value < 0 else 0)


def checksum(body) -> int:
    return ~sum(body) & 0xFF


class FeetechBus(MotorBus):

    def __init__(self, port, motor_ids: dict[str, int], connection=None):
        """motor_ids maps joint name to motor id. Tests pass their own connection."""
        self.motor_ids = motor_ids
        self.connection = connection or serial.Serial(
            port, BAUD_RATE, timeout=REPLY_TIMEOUT_S, write_timeout=REPLY_TIMEOUT_S
        )

    def close(self) -> None:
        self.connection.close()

    def read_state(self, joint) -> MotorState:
        tick = decode_signed(self._read(joint, PRESENT_POSITION, 2), 15)
        return MotorState(tick, self._read(joint, PRESENT_TEMPERATURE, 1))

    def read_homing_offset(self, joint) -> int:
        return decode_signed(self._read(joint, HOMING_OFFSET, 2), 11)

    def center(self, joint) -> None:
        self.torque_off(joint)
        true_position = self.read_state(joint).tick + self.read_homing_offset(joint)
        offset = max(true_position % 4096 - 2048, -MAX_OFFSET)
        self._write_permanent(joint, HOMING_OFFSET, encode_signed(offset, 11))
        tick = self.read_state(joint).tick
        if abs(tick - 2048) > 20:
            raise BusError(f"{joint} reads {tick} after centering, expected about 2048")

    def read_limits(self, joint) -> tuple[int, int]:
        return self._read(joint, MIN_LIMIT, 2), self._read(joint, MAX_LIMIT, 2)

    def write_limits(self, joint, low, high) -> None:
        self._write_permanent(joint, MIN_LIMIT, low)
        self._write_permanent(joint, MAX_LIMIT, high)

    def power_on(self, joint, torque_limit_pct, speed_deg_s) -> None:
        mode = self._read(joint, OPERATING_MODE, 1)
        if mode != 0:
            raise BusError(f"{joint} is in mode {mode}, not position mode")
        # A speed of 0 means full speed, so never let it round down to 0.
        speed = max(1, round(speed_deg_s * 4096 / 360))
        self._write(joint, TORQUE_LIMIT, round(torque_limit_pct * 10), 2)
        self._write(joint, GOAL_SPEED, speed, 2)
        # The goal comes before power, or the joint jumps to an old goal.
        self.set_goal(joint, self.read_state(joint).tick)
        self._write(joint, TORQUE_ENABLE, 1, 1)

    def set_goal(self, joint, tick) -> None:
        self._write(joint, GOAL_POSITION, tick, 2)

    def torque_off(self, joint) -> None:
        self._write(joint, TORQUE_ENABLE, 0, 1, ignore_fault=True)

    def _write_permanent(self, joint, address, value) -> None:
        """Write a value that survives a power cycle."""
        self._write(joint, LOCK, 0, 1)
        try:
            self._write(joint, address, value, 2)
        finally:
            self._write(joint, LOCK, 1, 1)
        stored = self._read(joint, address, 2)
        if stored != value:
            raise BusError(f"{joint} did not store {value} at address {address}, it has {stored}")

    def _read(self, joint, address, size) -> int:
        reply = self._send(joint, READ, [address, size], reply_size=size)
        return int.from_bytes(reply, "little")

    def _write(self, joint, address, value, size, ignore_fault=False) -> None:
        data = value.to_bytes(size, "little")
        self._send(joint, WRITE, [address, *data], reply_size=0, ignore_fault=ignore_fault)

    def _send(self, joint, instruction, parameters, reply_size, ignore_fault=False) -> bytes:
        motor_id = self.motor_ids[joint]
        body = [motor_id, len(parameters) + 2, instruction, *parameters]
        message = bytes([0xFF, 0xFF, *body, checksum(body)])

        for _ in range(TRIES):
            try:
                self.connection.reset_input_buffer()
                self.connection.write(message)
                reply = self.connection.read(6 + reply_size)
            except serial.SerialException as error:
                raise BusError(f"lost the serial connection: {error}") from error
            if self._is_valid(reply, motor_id, reply_size):
                break
        else:
            raise BusError(f"no valid answer from {joint} (motor {motor_id})")

        fault = reply[4]
        if fault and not ignore_fault:
            raise BusError(f"{joint} (motor {motor_id}) reports fault {fault:#04x}")
        return reply[5:-1]

    @staticmethod
    def _is_valid(reply, motor_id, reply_size) -> bool:
        return (
            len(reply) == 6 + reply_size
            and reply[:4] == bytes([0xFF, 0xFF, motor_id, reply_size + 2])
            and reply[-1] == checksum(reply[2:-1])
        )
