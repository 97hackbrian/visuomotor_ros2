"""A camera outside the robot, for pictures and films of the cell (showcase.py, try_real_model.py). It is only in the session: the file of the world does not change."""
import math

import cv2
import numpy as np
import omni.replicator.core as rep
import omni.usd
from pxr import Gf, Usd, UsdGeom


def linear(x):
    s = x[..., :3].astype(np.float32) / 255.0
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)


def text(im, s, at, size=0.9, color=(255, 255, 255), back=None):
    (w, h), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_DUPLEX, size, 1)
    if back is not None:
        cv2.rectangle(im, (at[0] - 10, at[1] - h - 10), (at[0] + w + 10, at[1] + 12), back, -1)
    cv2.putText(im, s, at, cv2.FONT_HERSHEY_DUPLEX, size, color, 1, cv2.LINE_AA)


class View:
    """Exposed like the camera on the wrist: its exposure and white balance settle before the picture, and stay there. ``c``: the cell (celda_sesion.abrir)."""

    def __init__(self, c, name, size, fov):
        self.stage, self.size, self.gain, self.half, self.seen = omni.usd.get_context().get_stage(), size, np.ones(3), math.radians(fov) / 2, np.eye(4)
        self.base = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(self.stage.GetPrimAtPath("/World/xarm5")).ExtractTranslation())
        with self._session():
            cam = UsdGeom.Camera.Define(self.stage, f"/World/CamarasFotos/{name}")
            wide = 20.0 * math.tan(math.radians(fov) / 2)
            cam.CreateFocalLengthAttr(10.0)
            cam.CreateHorizontalApertureAttr(wide)
            cam.CreateVerticalApertureAttr(wide * size[1] / size[0])
            cam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 200.0))
            for at in self.stage.GetPrimAtPath(c.ENV.c["camera"]).GetAttributes():
                if at.GetName().startswith("exposure") and at.Get() is not None:
                    cam.GetPrim().CreateAttribute(at.GetName(), at.GetTypeName()).Set(at.Get())
            self.pose = UsdGeom.Xformable(cam).AddTransformOp()
        self.time, self.rgb = cam.GetPrim().GetAttribute("exposure:time"), rep.AnnotatorRegistry.get_annotator("rgb")
        self.rgb.attach(rep.create.render_product(str(cam.GetPath()), size))

    def _session(self):
        return Usd.EditContext(self.stage, self.stage.GetSessionLayer())

    def look(self, eye, target):
        """From ``eye`` to ``target``, in the frame of the robot's base (m)."""
        M = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, np.asarray(eye) + self.base)), Gf.Vec3d(*map(float, np.asarray(target) + self.base)), Gf.Vec3d(0, 0, 1))
        self.seen = np.array(M)                                               # world to camera: what the last picture was taken with comes one or two frames later
        with self._session():
            self.pose.Set(M.GetInverse())

    def project(self, p):
        """Pixel of a point of the robot's base frame."""
        x, y, z, _ = np.r_[np.asarray(p, float) + self.base, 1.0] @ self.seen
        f = self.size[0] / (2 * math.tan(self.half))
        return int(self.size[0] / 2 - f * x / z), int(self.size[1] / 2 + f * y / z)

    def settle(self, light):
        """One step of the automatic exposure, and the white balance of what it sees now."""
        x = linear(np.asarray(self.rgb.get_data())[4::16, 4::16]).reshape(-1, 3)
        y = x @ [0.2126, 0.7152, 0.0722]
        with self._session():
            self.time.Set(float(np.clip(self.time.Get() * (light / max(float(y.mean()), 1e-4)) ** 0.75, 1e-6, 5.0)))
        pale = (y > 0.12) & (y < 0.92) & (x.max(1) - x.min(1) < 0.45 * x.max(1))
        if pale.sum() > 100:
            m = x[pale].mean(0)
            self.gain = np.clip(m[1] / np.maximum(m, 1e-4), 0.6, 1.7)

    def read(self):
        """The picture with its white balance, as a table of 256 values per colour: 50 times faster than pixel by pixel."""
        x = linear(np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, 1)) * self.gain
        table = (255 * np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.clip(x, 1e-6, None) ** (1 / 2.4) - 0.055)).clip(0, 255).astype(np.uint8)
        return cv2.LUT(np.ascontiguousarray(np.asarray(self.rgb.get_data())[..., :3]), table[None])
