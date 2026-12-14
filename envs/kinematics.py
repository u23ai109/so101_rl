import json
from pathlib import Path

import numpy as np


class SO101Kinematics:
    def __init__(self, config_path=None):
        if config_path is None:
            config_path = Path(__file__).resolve().parents[1] / "assets/so101/kinematics.json"

        with open(config_path, "r") as f:
            config = json.load(f)

        self.joint_names = [j["name"] for j in config["joints"]]

        self.axes = np.array([j["axis"] for j in config["joints"]], dtype=np.float64)
        self.anchors = np.array([j["anchor"] for j in config["joints"]], dtype=np.float64)
        self.reference = np.array([j["reference"] for j in config["joints"]], dtype=np.float64)
        self.limits = np.array([j["limits"] for j in config["joints"]], dtype=np.float64)

        self.tcp_reference = np.array(config["tcp_reference"], dtype=np.float64)

        self.axes /= np.linalg.norm(self.axes, axis=1, keepdims=True)

        self.identity = np.eye(3)

        # Precompute skew-symmetric matrices for each axis
        self.K = np.array([self._skew(axis) for axis in self.axes])
        self.K_squared = self.K @ self.K

    @staticmethod
    def _skew(axis):
        x, y, z = axis

        return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=np.float64)

    def forward(self, q):
        q = np.asarray(q, dtype=np.float64)

        if q.shape != (5,) or not np.all(np.isfinite(q)):
            raise ValueError("Expected five finite joint angles in radians")

        theta = q - self.reference

        T = np.eye(4)

        for i in range(5):
            # Rodrigues' rotation formula
            R = (
                self.identity
                + np.sin(theta[i]) * self.K[i]
                + (1 - np.cos(theta[i])) * self.K_squared[i]
            )

            # Rotation around the actual joint anchor
            translation = (self.identity - R) @ self.anchors[i]

            joint_transform = np.eye(4)
            joint_transform[:3, :3] = R
            joint_transform[:3, 3] = translation

            T = T @ joint_transform

        tcp = T[:3, :3] @ self.tcp_reference + T[:3, 3]

        return tcp
