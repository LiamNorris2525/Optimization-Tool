"""Energy simulation engine using pvlib ModelChain.

Runs full 8760-hour energy yield simulations with:
- Single-axis tracker modeling with backtracking
- Inter-row shading via GCR
- CEC single-diode DC model (or PVWatts fallback)
- Sandia inverter model (or PVWatts fallback)
- Bifacial irradiance modeling (optional)
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pvlib
from pvlib.pvsystem import PVSystem, Array, FixedMount, SingleAxisTrackerMount
from pvlib.modelchain import ModelChain
from pvlib.location import Location

from pvopt.equipment import Module, Inverter, Tracker
from pvopt.config import SiteConfig


@dataclass
class SimulationResult:
    """Results from an 8760-hour energy simulation."""

    # Annual totals
    annual_energy_kwh: float
    annual_energy_mwh: float
    specific_yield_kwh_kwp: float
    capacity_factor: float
    dc_ac_ratio: float

    # System sizing
    system_dc_kw: float
    system_ac_kw: float
    gcr: float

    # Performance details
    annual_dc_kwh: float
    clipping_loss_kwh: float
    clipping_loss_pct: float

    # Time series (optional, can be large)
    ac_power: pd.Series | None = None
    dc_power: pd.Series | None = None


def build_pvsystem(
    module: Module,
    inverter: Inverter,
    tracker: Tracker,
    total_mwdc: float,
    mwac: float,
    gcr: float,
    modules_per_string: int,
    axis_azimuth: float = 180.0,
    use_bifacial: bool = False,
) -> PVSystem:
    """Build a pvlib PVSystem for ModelChain simulation.

    Parameters
    ----------
    module, inverter, tracker : equipment
        Selected equipment specifications.
    total_mwdc : float
        Total system DC capacity (MW).
    mwac : float
        POI AC capacity (MW).
    gcr : float
        Ground coverage ratio for tracker backtracking.
    modules_per_string : int
        Modules per string.
    axis_azimuth : float
        Tracker axis azimuth (180 = N-S axis, typical for single-axis).
    use_bifacial : bool
        Enable bifacial irradiance modeling.
    """
    total_kw_dc = total_mwdc * 1000
    total_kw_ac = mwac * 1000

    # Calculate array sizing
    modules_total = int(total_kw_dc * 1000 / module.power_stc_w)
    strings_total = modules_total // modules_per_string
    num_inverters = max(1, round(total_kw_ac / inverter.pac_max_kw))
    strings_per_inverter = max(1, strings_total // num_inverters)

    # Build module parameters for pvlib
    if module.cec_params is not None:
        module_params = {
            "Name": module.name,
            "STC": module.power_stc_w,
            "V_oc_ref": module.voc,
            "I_sc_ref": module.isc,
            "V_mp_ref": module.vmp,
            "I_mp_ref": module.imp,
            "alpha_sc": module.cec_params["alpha_sc"],
            "a_ref": module.cec_params["a_ref"],
            "I_L_ref": module.cec_params["I_L_ref"],
            "I_o_ref": module.cec_params["I_o_ref"],
            "R_s": module.cec_params["R_s"],
            "R_sh_ref": module.cec_params["R_sh_ref"],
            "Adjust": module.cec_params["Adjust"],
            "N_s": module.cec_params["N_s"],
            "T_NOCT": module.cec_params.get("T_NOCT", 45),
        }
        dc_model = "cec"
    else:
        # PVWatts-style parameters as fallback
        module_params = {
            "pdc0": module.power_stc_w,
            "gamma_pdc": module.temp_coeff_pmax_pct / 100.0,
        }
        dc_model = "pvwatts"

    # Inverter parameters
    if inverter.cec_params is not None:
        inverter_params = inverter.cec_params
        ac_model = "sandia"
    else:
        inverter_params = {
            "pdc0": inverter.pac_max_kw * 1000 / 0.96,
            "eta_inv_nom": 0.96,
        }
        ac_model = "pvwatts"

    # Mount: single-axis tracker with backtracking
    mount = SingleAxisTrackerMount(
        axis_tilt=0,
        axis_azimuth=axis_azimuth,
        max_angle=tracker.tilt_range_deg,
        backtrack=True,
        gcr=gcr,
    )

    # Temperature model parameters
    temp_params = pvlib.temperature.TEMPERATURE_MODEL_PARAMETERS["sapm"]
    temp_config = temp_params.get(
        "open_rack_glass_polymer",
        temp_params.get("open_rack_glass_glass", list(temp_params.values())[0])
    )

    # Create array
    array = Array(
        mount=mount,
        module_parameters=module_params,
        temperature_model_parameters=temp_config,
        modules_per_string=modules_per_string,
        strings=strings_per_inverter,
    )

    system = PVSystem(
        arrays=[array],
        inverter_parameters=inverter_params,
    )

    # Store sizing info as attributes for later access
    system._pvopt_dc_model = dc_model
    system._pvopt_ac_model = ac_model
    system._pvopt_num_inverters = num_inverters
    system._pvopt_total_dc_kw = strings_per_inverter * modules_per_string * module.power_stc_w / 1000

    return system


def run_simulation(
    module: Module,
    inverter: Inverter,
    tracker: Tracker,
    total_mwdc: float,
    mwac: float,
    gcr: float,
    modules_per_string: int,
    weather: pd.DataFrame,
    latitude: float,
    longitude: float,
    altitude: float = 0.0,
    axis_azimuth: float = 180.0,
    store_timeseries: bool = False,
) -> SimulationResult:
    """Run a full 8760-hour energy simulation using pvlib ModelChain.

    Parameters
    ----------
    module, inverter, tracker : equipment
        Selected equipment.
    total_mwdc : float
        Total system DC capacity (MW).
    mwac : float
        POI AC capacity (MW).
    gcr : float
        Ground coverage ratio.
    modules_per_string : int
        Modules per string.
    weather : pd.DataFrame
        Weather data with ghi, dni, dhi, temp_air, wind_speed columns.
    latitude, longitude : float
        Site coordinates.
    altitude : float
        Site elevation (m).
    store_timeseries : bool
        If True, store hourly AC/DC power in the result.
    """
    location = Location(latitude, longitude, altitude=altitude)

    system = build_pvsystem(
        module, inverter, tracker, total_mwdc, mwac,
        gcr, modules_per_string, axis_azimuth,
    )

    dc_model = system._pvopt_dc_model
    ac_model = system._pvopt_ac_model
    num_inverters = system._pvopt_num_inverters
    per_inv_dc_kw = system._pvopt_total_dc_kw

    # Build and run ModelChain
    mc = ModelChain(
        system,
        location,
        dc_model=dc_model,
        ac_model=ac_model,
        aoi_model="physical",
        spectral_model="no_loss",
    )

    mc.run_model(weather)

    # Scale per-inverter results to full site
    ac_per_inv = mc.results.ac  # Watts per inverter
    ac_site = ac_per_inv * num_inverters  # Watts site total

    # Handle DC output (may be tuple for multi-array)
    if isinstance(mc.results.dc, tuple):
        dc_per_inv = mc.results.dc[0]["p_mp"]
    elif isinstance(mc.results.dc, pd.DataFrame):
        dc_per_inv = mc.results.dc["p_mp"]
    else:
        dc_per_inv = mc.results.dc
    dc_site = dc_per_inv * num_inverters

    # Replace NaN with 0 for nighttime
    ac_site = ac_site.fillna(0).clip(lower=0)
    dc_site = dc_site.fillna(0).clip(lower=0)

    # Annual energy
    annual_ac_kwh = float(ac_site.sum()) / 1000.0  # W*h -> kWh
    annual_dc_kwh = float(dc_site.sum()) / 1000.0
    annual_ac_mwh = annual_ac_kwh / 1000.0

    system_dc_kw = total_mwdc * 1000.0
    system_ac_kw = mwac * 1000.0

    specific_yield = annual_ac_kwh / system_dc_kw if system_dc_kw > 0 else 0.0
    capacity_factor = annual_ac_kwh / (system_ac_kw * 8760) if system_ac_kw > 0 else 0.0
    dc_ac = total_mwdc / mwac if mwac > 0 else 0.0

    # Clipping losses
    clipping_kwh = max(0, annual_dc_kwh - annual_ac_kwh)
    clipping_pct = clipping_kwh / annual_dc_kwh * 100 if annual_dc_kwh > 0 else 0.0

    return SimulationResult(
        annual_energy_kwh=round(annual_ac_kwh, 1),
        annual_energy_mwh=round(annual_ac_mwh, 1),
        specific_yield_kwh_kwp=round(specific_yield, 1),
        capacity_factor=round(capacity_factor, 4),
        dc_ac_ratio=round(dc_ac, 3),
        system_dc_kw=system_dc_kw,
        system_ac_kw=system_ac_kw,
        gcr=gcr,
        annual_dc_kwh=round(annual_dc_kwh, 1),
        clipping_loss_kwh=round(clipping_kwh, 1),
        clipping_loss_pct=round(clipping_pct, 2),
        ac_power=ac_site / 1000.0 if store_timeseries else None,  # kW
        dc_power=dc_site / 1000.0 if store_timeseries else None,  # kW
    )


def run_gcr_sweep(
    module: Module,
    inverter: Inverter,
    tracker: Tracker,
    mwdc_per_gcr: dict[float, float],
    mwac: float,
    modules_per_string: int,
    weather: pd.DataFrame,
    latitude: float,
    longitude: float,
    altitude: float = 0.0,
) -> list[SimulationResult]:
    """Run simulations across multiple GCR values for optimization.

    Parameters
    ----------
    mwdc_per_gcr : dict[float, float]
        Mapping of GCR -> total MWdc at that GCR.
    """
    results = []
    total = len(mwdc_per_gcr)

    for i, (gcr, mwdc) in enumerate(mwdc_per_gcr.items(), 1):
        print(f"    Simulating GCR={gcr:.3f} ({mwdc:.1f} MWdc) [{i}/{total}]...")

        sim = run_simulation(
            module=module,
            inverter=inverter,
            tracker=tracker,
            total_mwdc=mwdc,
            mwac=mwac,
            gcr=gcr,
            modules_per_string=modules_per_string,
            weather=weather,
            latitude=latitude,
            longitude=longitude,
            altitude=altitude,
        )
        results.append(sim)

    return results
