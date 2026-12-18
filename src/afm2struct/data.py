"""Reader for the Gxsm NetCDF scans of the hackathon data (Zenodo 10.5281/zenodo.18891055).

File names look like  M3/Cu111-Ar5x-719-Xp-McBSP-Freq.nc :
  719               scan number (one scan writes several channels at once)
  Xp                forward (left to right) scan direction
  McBSP-Freq        frequency shift Δf (Hz)
  MixmIn-0mITunnel  tunnelling current
  M-Xp-Topo         z piezo (Topo)
  McBSP-FreqX1      a crop of the Δf scan made by the data authors
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.io import netcdf_file

CHANNELS = {"freq": "Xp-McBSP-Freq", "current": "Xp-MixmIn-0mITunnel", "topo": "M-Xp-Topo", "crop": "Xp-McBSP-FreqX1"}


@dataclass
class Scan:
    path: Path
    data: np.ndarray                  # (ny, nx) physical values (raw counts x dz), row 0 = first line
    unit: str                         # Hz for Δf, Å for Topo; the current scale is not verified
    label: str
    dx: float                         # Å per pixel
    dy: float
    range_x: float                    # Å
    range_y: float
    offset_x: float
    offset_y: float
    bias: float                       # V
    date: str
    meta: dict = field(default_factory=dict)

    @property
    def number(self) -> int:
        return scan_number(self.path)


def _txt(v) -> str:
    a = v.data
    return b"".join(np.atleast_1d(a).ravel()).decode(errors="replace").strip("\x00 \n") if a.dtype.kind == "S" else ""


def _num(f, k, default=np.nan) -> float:
    return float(f.variables[k].data) if k in f.variables else default


def read_scan(path) -> Scan:
    path = Path(path)
    with netcdf_file(path, "r", mmap=False) as f:
        v = f.variables["FloatField"]
        att = {k: (x.decode(errors="replace") if isinstance(x, bytes) else x) for k, x in v._attributes.items()}
        dz = f.variables["dz"]                       # raw counts x dz = physical value, in dz's unit
        a = np.array(v.data, dtype=np.float64)[0, 0] * float(dz.data)
        att["unit"] = dz._attributes.get("unit", b"").decode(errors="replace").replace("AA", "\u00c5")
        meta = {k: _num(f, k) for k in ("sranger_mk2_hwi_z_setpoint", "sranger_mk2_hwi_mix0_set_point",
                                         "JSON_RedPACPALL_FREQUENCY_CENTER", "JSON_RedPACPALL_AMPLITUDE_FB_SETPOINT",
                                         "t_start", "t_end")}
        return Scan(path, a, att.get("unit", ""), att.get("ZLabel", ""), _num(f, "dx"), _num(f, "dy"),
                    _num(f, "rangex"), _num(f, "rangey"), _num(f, "offsetx"), _num(f, "offsety"),
                    _num(f, "sranger_mk2_hwi_bias"), _txt(f.variables["dateofscan"]), meta)


def scan_number(path) -> int:
    m = re.search(r"-(\d+)-(?:M-)?Xp-", Path(path).name)
    return int(m.group(1)) if m else -1


def scans_in(folder, channel="freq") -> list[Path]:
    """All files of one channel in a molecule folder, sorted by scan number."""
    tag = CHANNELS[channel]
    out = [p for p in Path(folder).glob("*.nc") if p.name.endswith(tag + ".nc")]
    return sorted(out, key=scan_number)


def partner(path, channel) -> Path:
    """The file of another channel recorded in the same scan."""
    p = Path(path)
    n = scan_number(p)
    stem = p.name.split(f"-{n}-")[0]
    return p.with_name(f"{stem}-{n}-{CHANNELS[channel]}.nc")


def locate_crop(crop: np.ndarray, full: np.ndarray) -> tuple[int, int]:
    """Top-left (row, col) of `crop` inside `full`: the window with the smallest squared difference.
    The authors' crops are exact sub-arrays of the full scan, so the minimum is close to zero."""
    from scipy.signal import fftconvolve
    h, w = crop.shape
    c = crop - crop.mean()
    f = full - crop.mean()
    corr = fftconvolve(f, c[::-1, ::-1], mode="valid")
    win2 = fftconvolve(f ** 2, np.ones((h, w)), mode="valid")
    ssd = win2 - 2 * corr + (c ** 2).sum()
    r, k = np.unravel_index(np.argmin(ssd), ssd.shape)
    return int(r), int(k)
