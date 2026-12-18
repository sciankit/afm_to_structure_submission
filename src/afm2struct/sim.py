"""ppafm forward model (OpenCL). One AFMulator per settings tuple, reused across candidates."""
from __future__ import annotations

import numpy as np
from pydantic import BaseModel

from afm2struct.geom import Geometry


class SimSettings(BaseModel):
    klat: float = 0.25          # N/m, lateral CO stiffness
    krad: float = 20.0          # N/m, radial stiffness
    r0: float = 4.0             # Å, probe-particle offset below the tip apex
    q_scale: float = 1.0        # multiplies the ppafm point-charge CO tip Qs=[-10,20,-10,0], QZs=[0.1,0,-0.1,0]
    amplitude: float = 1.0      # Å, peak-to-peak (ppafm convention: df_steps * dz)
    dz: float = 0.1             # Å between tip heights
    z_far: float = 9.5          # Å, tip apex height of the farthest plane above the core plane
    n_planes: int = 21
    window: float = 16.0        # Å, square scan window
    pix: int = 128
    electrostatics: bool = True

    @property
    def px(self) -> float:
        """Å per simulated pixel. ppafm puts `pix` points on np.linspace(0, window), so the step is window/(pix-1)."""
        return self.window / (self.pix - 1)

    def key(self):
        return tuple(self.model_dump().values())


_AFM: dict = {}


def _afmulator(s: SimSettings):
    k = s.key()
    if k not in _AFM:
        from ppafm.ocl.AFMulator import AFMulator
        df_steps = int(round(s.amplitude / s.dz))
        nz = s.n_planes + df_steps - 1
        z_hi = s.z_far + s.amplitude / 2
        z_lo = z_hi - nz * s.dz
        _AFM[k] = AFMulator(
            pixPerAngstrome=10, scan_dim=(s.pix, s.pix, nz),
            scan_window=((0.0, 0.0, z_lo), (s.window, s.window, z_hi)),
            iZPP=8, QZs=[0.1, 0, -0.1, 0], Qs=[-10 * s.q_scale, 20 * s.q_scale, -10 * s.q_scale, 0],
            df_steps=df_steps, tipR0=[0.0, 0.0, s.r0], tipStiffness=[s.klat, s.klat, 0.0, s.krad], npbc=(0, 0, 0),
        )
    return _AFM[k]


def heights(s: SimSettings) -> np.ndarray:
    """Tip apex height of each output plane, far to close (index 0 = farthest)."""
    return s.z_far - s.dz * np.arange(s.n_planes)


def simulate(g: Geometry, s: SimSettings, rot_deg: float = 0.0, shift=(0.0, 0.0)) -> np.ndarray:
    """Δf stack (pix, pix, n_planes) in Hz, x along axis 0, index 0 = farthest plane."""
    xyz = g.xyz.copy()
    if rot_deg:
        t = np.deg2rad(rot_deg)
        R = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
        xyz = xyz @ R.T
    xyz[:, 0] += s.window / 2 + shift[0]
    xyz[:, 1] += s.window / 2 + shift[1]
    q = g.q if (s.electrostatics and g.q is not None) else np.zeros(len(g.Z))
    X = _afmulator(s)(xyz.astype(np.float32), g.Z.astype(np.int32), q.astype(np.float32))
    return np.asarray(X)[:, :, : s.n_planes]
