"""Equipment database loaders and dataclasses for modules, inverters, and trackers.

Supports two sources:
1. Custom CSV databases (data/modules.csv, data/inverters.csv)
2. pvlib CEC databases (21,000+ modules, 3,000+ inverters)
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pandas as pd
import pvlib


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Module:
    name: str
    manufacturer: str
    power_stc_w: float
    voc: float           # V_oc at STC (V)
    isc: float           # I_sc at STC (A)
    vmp: float           # V_mp at STC (V)
    imp: float           # I_mp at STC (A)
    temp_coeff_voc_pct: float   # %/degC (negative)
    temp_coeff_pmax_pct: float  # %/degC (negative)
    length_mm: float
    width_mm: float
    n_cells_series: int = 72
    bifacial: bool = False
    bifaciality: float = 0.0
    # pvlib CEC single-diode parameters (populated when loaded from CEC)
    cec_params: Optional[dict] = field(default=None, hash=False)


@dataclass(frozen=True)
class Inverter:
    name: str
    manufacturer: str
    pac_max_kw: float
    vdc_max: float
    vdc_mppt_min: float
    vdc_mppt_max: float
    idc_max: float
    num_mppt: int
    # pvlib Sandia/CEC inverter parameters (populated when loaded from CEC)
    cec_params: Optional[dict] = field(default=None, hash=False)


@dataclass(frozen=True)
class Tracker:
    name: str
    modules_in_portrait: int
    strings_per_tracker: int
    module_orientation: str  # "portrait" or "landscape"
    tilt_range_deg: float


# ---------------------------------------------------------------------------
# CEC Database loaders (via pvlib)
# ---------------------------------------------------------------------------

_cec_modules_cache: pd.DataFrame | None = None
_cec_inverters_cache: pd.DataFrame | None = None


def get_cec_modules() -> pd.DataFrame:
    """Load the CEC module database (cached)."""
    global _cec_modules_cache
    if _cec_modules_cache is None:
        _cec_modules_cache = pvlib.pvsystem.retrieve_sam("CECMod")
    return _cec_modules_cache


def get_cec_inverters() -> pd.DataFrame:
    """Load the CEC inverter database (cached)."""
    global _cec_inverters_cache
    if _cec_inverters_cache is None:
        _cec_inverters_cache = pvlib.pvsystem.retrieve_sam("CECInverter")
    return _cec_inverters_cache


def search_cec_modules(query: str, limit: int = 10) -> list[str]:
    """Search CEC module database by name (case-insensitive)."""
    db = get_cec_modules()
    matches = [c for c in db.columns if query.lower() in c.lower()]
    return matches[:limit]


def search_cec_inverters(query: str, limit: int = 10) -> list[str]:
    """Search CEC inverter database by name (case-insensitive)."""
    db = get_cec_inverters()
    matches = [c for c in db.columns if query.lower() in c.lower()]
    return matches[:limit]


def load_cec_module(cec_name: str) -> Module:
    """Load a module from the CEC database by its exact column name.

    Use search_cec_modules() to find available names.
    """
    db = get_cec_modules()
    if cec_name not in db.columns:
        raise KeyError(
            f"Module '{cec_name}' not found in CEC database. "
            f"Use search_cec_modules() to find available names."
        )
    params = db[cec_name]

    # Extract manufacturer from CEC naming convention
    parts = cec_name.split("__")
    manufacturer = parts[0].replace("_", " ") if len(parts) > 1 else ""

    # beta_oc is in V/degC in CEC database — convert to %/degC
    beta_oc_pct = (params["beta_oc"] / params["V_oc_ref"]) * 100

    # gamma_r is already %/degC for Pmax temperature coefficient
    gamma_r = params.get("gamma_r", -0.35)

    # Dimensions: CEC has Length and Width in meters
    length_mm = params.get("Length", 2.0) * 1000
    width_mm = params.get("Width", 1.0) * 1000

    # Build the CEC params dict for pvlib single-diode model
    cec_dict = {
        "a_ref": params["a_ref"],
        "I_L_ref": params["I_L_ref"],
        "I_o_ref": params["I_o_ref"],
        "R_s": params["R_s"],
        "R_sh_ref": params["R_sh_ref"],
        "Adjust": params.get("Adjust", 0.0),
        "alpha_sc": params["alpha_sc"],
        "N_s": int(params["N_s"]),
        "T_NOCT": params.get("T_NOCT", 45.0),
    }

    return Module(
        name=cec_name,
        manufacturer=manufacturer,
        power_stc_w=float(params["STC"]),
        voc=float(params["V_oc_ref"]),
        isc=float(params["I_sc_ref"]),
        vmp=float(params["V_mp_ref"]),
        imp=float(params["I_mp_ref"]),
        temp_coeff_voc_pct=float(beta_oc_pct),
        temp_coeff_pmax_pct=float(gamma_r),
        length_mm=float(length_mm),
        width_mm=float(width_mm),
        n_cells_series=int(params["N_s"]),
        bifacial=bool(params.get("Bifacial", 0)),
        bifaciality=0.70 if params.get("Bifacial", 0) else 0.0,
        cec_params=cec_dict,
    )


def load_cec_inverter(cec_name: str) -> Inverter:
    """Load an inverter from the CEC database by its exact column name.

    Use search_cec_inverters() to find available names.
    """
    db = get_cec_inverters()
    if cec_name not in db.columns:
        raise KeyError(
            f"Inverter '{cec_name}' not found in CEC database. "
            f"Use search_cec_inverters() to find available names."
        )
    params = db[cec_name]

    parts = cec_name.split("__")
    manufacturer = parts[0].replace("_", " ") if len(parts) > 1 else ""

    # Build CEC params dict for pvlib.inverter.sandia()
    cec_dict = {
        "Paco": params["Paco"],
        "Pdco": params["Pdco"],
        "Vdco": params["Vdco"],
        "Pso": params["Pso"],
        "C0": params["C0"],
        "C1": params["C1"],
        "C2": params["C2"],
        "C3": params["C3"],
        "Pnt": params["Pnt"],
    }

    return Inverter(
        name=cec_name,
        manufacturer=manufacturer,
        pac_max_kw=float(params["Paco"]) / 1000.0,
        vdc_max=float(params.get("Vdcmax", 1500)),
        vdc_mppt_min=float(params.get("Mppt_low", 860)),
        vdc_mppt_max=float(params.get("Mppt_high", 1325)),
        idc_max=float(params.get("Idcmax", 9999)),
        num_mppt=1,
        cec_params=cec_dict,
    )


# ---------------------------------------------------------------------------
# Custom CSV loaders (unchanged, but now also populate cec_params=None)
# ---------------------------------------------------------------------------

def load_modules(path: Path) -> dict[str, Module]:
    """Load module database from CSV. Key is module name."""
    df = pd.read_csv(path)
    modules = {}
    for _, row in df.iterrows():
        m = Module(
            name=str(row["name"]),
            manufacturer=str(row["manufacturer"]),
            power_stc_w=float(row["power_stc_w"]),
            voc=float(row["voc"]),
            isc=float(row["isc"]),
            vmp=float(row["vmp"]),
            imp=float(row["imp"]),
            temp_coeff_voc_pct=float(row["temp_coeff_voc_pct"]),
            temp_coeff_pmax_pct=float(row["temp_coeff_pmax_pct"]),
            length_mm=float(row["length_mm"]),
            width_mm=float(row["width_mm"]),
            n_cells_series=int(row.get("n_cells_series", 72)),
            bifacial=bool(row.get("bifacial", False)),
            bifaciality=float(row.get("bifaciality", 0.0)),
            cec_params=None,
        )
        modules[m.name] = m
    return modules


def load_inverters(path: Path) -> dict[str, Inverter]:
    """Load inverter database from CSV. Key is inverter name."""
    df = pd.read_csv(path)
    inverters = {}
    for _, row in df.iterrows():
        inv = Inverter(
            name=str(row["name"]),
            manufacturer=str(row["manufacturer"]),
            pac_max_kw=float(row["pac_max_kw"]),
            vdc_max=float(row["vdc_max"]),
            vdc_mppt_min=float(row["vdc_mppt_min"]),
            vdc_mppt_max=float(row["vdc_mppt_max"]),
            idc_max=float(row["idc_max"]),
            num_mppt=int(row["num_mppt"]),
            cec_params=None,
        )
        inverters[inv.name] = inv
    return inverters


def load_trackers(path: Path) -> dict[str, Tracker]:
    """Load tracker database from CSV. Key is tracker name."""
    df = pd.read_csv(path)
    trackers = {}
    for _, row in df.iterrows():
        t = Tracker(
            name=str(row["name"]),
            modules_in_portrait=int(row["modules_in_portrait"]),
            strings_per_tracker=int(row["strings_per_tracker"]),
            module_orientation=str(row.get("module_orientation", "portrait")),
            tilt_range_deg=float(row.get("tilt_range_deg", 60.0)),
        )
        trackers[t.name] = t
    return trackers
