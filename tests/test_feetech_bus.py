"""The serial messages, checked against a pretend motor. No arm needed."""

import pytest

from drivers.feetech_bus import FeetechBus, checksum, decode_signed, encode_signed
from drivers.motor_bus import BusError


class FakeMotor:
    """Answers like an STS3215 with id 5. memory is its control table."""

    def __init__(self, true_position=1000):
        self.true_position = true_position
        self.memory = bytearray(100)
        self.memory[63] = 25
        self.writes = []
        self.fault = 0
        self.garbled = 0
        self.reply = b""

    def reset_input_buffer(self):
        self.reply = b""

    def write(self, message):
        assert message[:2] == b"\xff\xff" and message[-1] == checksum(message[2:-1])
        motor_id, _, instruction, address, *data = message[2:-1]
        if motor_id != 5:
            return
        if instruction == 3:
            self.writes.append((address, int.from_bytes(bytes(data), "little")))
            # The motor ignores permanent settings while its lock is on.
            if address >= 40 or self.memory[55] == 0:
                self.memory[address:address + len(data)] = bytes(data)
            answer = b""
        else:
            offset = decode_signed(int.from_bytes(self.memory[31:33], "little"), 11)
            position = (self.true_position - offset) % 4096
            self.memory[56:58] = position.to_bytes(2, "little")
            answer = bytes(self.memory[address:address + data[0]])
        body = bytes([motor_id, len(answer) + 2, self.fault, *answer])
        self.reply = b"\xff\xff" + body + bytes([checksum(body)])
        if self.garbled:
            self.garbled -= 1
            self.reply = self.reply[:-1] + b"\x00"

    def read(self, size):
        return self.reply[:size]


@pytest.fixture
def motor():
    return FakeMotor()


@pytest.fixture
def bus(motor):
    return FeetechBus("unused", {"wrist_roll": 5, "gripper": 6}, connection=motor)


@pytest.mark.parametrize("value", [0, 1, 1779, -1974, 2047, -2047])
def test_signed_numbers_survive_the_round_trip(value):
    assert decode_signed(encode_signed(value, 11), 11) == value


def test_reads_position_and_temperature(bus):
    state = bus.read_state("wrist_roll")
    assert (state.tick, state.temperature_c) == (1000, 25)


def test_silent_motor_raises(bus):
    with pytest.raises(BusError, match="gripper"):
        bus.read_state("gripper")


def test_one_garbled_answer_is_retried(bus, motor):
    motor.garbled = 1
    assert bus.read_state("wrist_roll").tick == 1000


def test_garbled_answers_never_become_a_position(bus, motor):
    motor.garbled = 100
    with pytest.raises(BusError):
        bus.read_state("wrist_roll")


def test_fault_raises_but_never_blocks_cutting_power(bus, motor):
    motor.fault = 0x20
    with pytest.raises(BusError, match="fault"):
        bus.read_state("wrist_roll")
    bus.torque_off("wrist_roll")
    assert motor.memory[40] == 0


def test_power_on_sets_every_cap_and_the_goal_before_power(bus, motor):
    bus.power_on("wrist_roll", torque_limit_pct=20, speed_deg_s=10)
    assert motor.writes == [(48, 200), (46, 114), (42, 1000), (40, 1)]


def test_power_on_refuses_wheel_mode(bus, motor):
    motor.memory[33] = 1
    with pytest.raises(BusError, match="mode 1"):
        bus.power_on("wrist_roll", 20, 10)
    assert motor.writes == []


@pytest.mark.parametrize("true_position", [0, 1, 1000, 2048, 4095])
@pytest.mark.parametrize("old_offset", [0, 1779, -1974])
def test_center_reads_2048_and_locks_again(true_position, old_offset):
    motor = FakeMotor(true_position)
    motor.memory[31:33] = encode_signed(old_offset, 11).to_bytes(2, "little")
    bus = FeetechBus("unused", {"wrist_roll": 5}, connection=motor)

    bus.center("wrist_roll")

    assert abs(bus.read_state("wrist_roll").tick - 2048) <= 1
    assert motor.memory[55] == 1


def test_limits_are_stored(bus):
    bus.write_limits("wrist_roll", 183, 3912)
    assert bus.read_limits("wrist_roll") == (183, 3912)
