from .hanging_mug import hanging_mug
from .utils import *
import numpy as np


class hanging_mug_ex(hanging_mug):
    """
    Extended version of hanging_mug that records additional data:
    - depth images
    - point clouds
    - object poses (mug and rack)
    - mesh/actor segmentation

    All extra data is stored inside the standard `observation` dict
    returned by get_obs(), so it is saved by the base class automatically.
    """

    def get_obs(self):
        # Call parent's get_obs which already handles depth, pointcloud,
        # endpose, qpos, etc. based on data_type in the config
        obs = super().get_obs()

        # Append per-frame object poses
        mug_pose = self.mug.get_pose()
        rack_pose = self.rack.get_pose()

        obs["object_poses"] = {
            "mug": {
                "position": mug_pose.p.tolist(),   # [x, y, z]
                "quaternion": mug_pose.q.tolist(), # [qx, qy, qz, qw]
            },
            "rack": {
                "position": rack_pose.p.tolist(),
                "quaternion": rack_pose.q.tolist(),
            },
        }
        return obs
