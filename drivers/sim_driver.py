import mujoco
from drivers.arm_interface import ArmDriver, check_joint_targets


MODEL_PATH = "models/so101/scene.xml"


class SimDriver(ArmDriver):

    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(MODEL_PATH)
        self.data = mujoco.MjData(self.model)

    def set_joint_targets(self, angles_rad):
        check_joint_targets(angles_rad)

        for i in range(len(angles_rad)):
            self.data.ctrl[i] = angles_rad[i]
        

    def get_joint_positions(self):

        return self.data.qpos.copy()


    def step(self, seconds: float):
        for i in range(round(seconds / self.model.opt.timestep)):
            mujoco.mj_step(self.model, self.data)   