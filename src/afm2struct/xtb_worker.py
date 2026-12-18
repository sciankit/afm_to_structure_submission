"""GFN2-xTB point charges. Imported only inside the spawned worker process (see geom.xtb_charges)."""
import numpy as np

BOHR = 0.52917721


def charges(Z, xyz, charge=0):
    from tblite.interface import Calculator
    calc = Calculator("GFN2-xTB", np.asarray(Z), np.asarray(xyz) / BOHR, charge=charge)
    calc.set("verbosity", 0)
    return np.asarray(calc.singlepoint().get("charges"))
