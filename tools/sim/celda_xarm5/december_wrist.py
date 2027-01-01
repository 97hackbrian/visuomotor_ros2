"""The wrist of December 2026, the only one that the models trained until then know: bare flange, no gripper, and the D435i on its first mount.

The poses that those models see and ask for are poses of that flange. On another mount the camera is somewhere else, so they go through ``Wrist``: the flange of December that would hold the camera where it is
now. The real robot would need the same. Only numpy.
"""
import math

import numpy as np
import xarm5_interface as I

# Colour sensor on the flange (x right, y down, z forward), as in the training data: the hand-eye calibration of 2026-11-24 and the factory transform between the sensors of the D435i
CAMERA = np.array([[0.00105150, -0.99930510, 0.03725869, 0.06311840], [0.99997289, 0.00077921, -0.00732168, -0.03116585], [0.00728756, 0.03726538, 0.99927883, 0.01813638], [0.0, 0.0, 0.0, 1.0]])
HOME3_POSE = (0.15005, -0.00004, 0.75001, 3.0858, -0.4280, -0.0079)          # where the real arm was at HOME3 (m, rad; measured on 2026-11-24). With the same joints, the nominal kinematics is 6 mm away


def matrix(xyz, quat):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = I.quat_to_matrix(quat), xyz
    return T


class Wrist:
    """``camera``: where the colour sensor is on the flange now (4 x 4); None, where it was in December: nothing to convert. ``pitch_limits``: those of the bridge."""

    def __init__(self, camera, pitch_limits):
        self.camera, self.limits = camera, pitch_limits

    def seen(self, xyz, quat):
        """Pose of the flange -> the one that the model expects."""
        if self.camera is None:
            return np.asarray(xyz, float), np.asarray(quat, float)
        T = matrix(xyz, quat) @ self.camera @ np.linalg.inv(CAMERA)
        return T[:3, 3], I.matrix_to_quat(T[:3, :3])

    def asked(self, xyz, quat):
        """What the model asks for -> pose of the flange, and how many degrees the camera is off: it goes where the model wants it, and turns as close to that as an arm with five joints can."""
        if self.camera is None:
            return np.asarray(xyz, float), np.asarray(quat, float), 0.0
        C = matrix(xyz, quat) @ CAMERA
        F = C @ np.linalg.inv(self.camera)
        p, q = F[:3, 3], I.matrix_to_quat(F[:3, :3])
        for _ in range(4):                                                     # the plane in which the arm can lean depends on where the flange ends up
            az = I.arm_azimuth(p)
            pitch, yaw, off = I.project_arm_plane(q, az, *self.limits)
            p = C[:3, 3] - I.arm_plane_matrix(az, pitch, yaw) @ self.camera[:3, 3]
        return p, I.arm_plane_quat(az, pitch, yaw), math.degrees(off)
