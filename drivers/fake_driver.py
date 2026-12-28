from drivers.arm_interface import ArmDriver, check_joint_targets


class FakeDriver(ArmDriver):
    """An arm with no physics, for tests. It reaches every target instantly.

    commands holds every accepted command, oldest first, so a test can check
    exactly what reached the driver.
    """

    def __init__(self):
        self.positions = [0.0] * 6
        self.commands = []

    def set_joint_targets(self, angles_rad) -> None:
        check_joint_targets(angles_rad)
        self.commands.append(list(angles_rad))
        self.positions = list(angles_rad)

    def get_joint_positions(self):
        return self.positions.copy()
