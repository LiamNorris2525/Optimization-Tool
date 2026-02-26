"""String sizing model using pvlib single-diode Voc calculations.

Uses pvlib's CEC single-diode model for accurate temperature-dependent
Voc calculations across all 8760 hours. Falls back to linear Voc(T)
approximation when CEC parameters are not available.
"""

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pvlib

from pvopt.equipment import Module, Inverter


@dataclass
class StringSizingResult:
    modules_per_string: int
    max_voltage: float
    voltage_99_5_pct: float  # 99.5th percentile (NEC 690.7 method)
    hours_over_limit: int
    passes: bool
    voltage_series: np.ndarray


def calculate_cell_temperature(
    poa_global: np.ndarray | pd.Series,
    temp_air: np.ndarray | pd.Series,
    wind_speed: np.ndarray | pd.Series | None = None,
    model: str = "sapm",
    mount_type: str = "open_rack",
) -> np.ndarray:
    """Calculate cell temperature using pvlib thermal models.

    Parameters
    ----------
    poa_global : array
        Plane-of-array irradiance (W/m2). Use GHI as approximation
        if POA is not yet calculated.
    temp_air : array
        Ambient temperature (degC).
    wind_speed : array, optional
        Wind speed (m/s). Default 3.0 m/s if not provided.
    model : str
        Temperature model: 'sapm', 'pvsyst', 'faiman', 'noct_sam'.
    mount_type : str
        Mount configuration for SAPM: 'open_rack', 'close_mount', 'insulated_back'.
    """
    if wind_speed is None:
        wind_speed = np.full_like(poa_global, 3.0, dtype=float)

    poa = np.asarray(poa_global, dtype=float)
    ta = np.asarray(temp_air, dtype=float)
    ws = np.asarray(wind_speed, dtype=float)

    if model == "sapm":
        params = pvlib.temperature.TEMPERATURE_MODEL_PARAMETERS["sapm"]
        config = params.get(f"open_rack_glass_polymer", params.get("open_rack_glass_glass"))
        tcell = pvlib.temperature.sapm_cell(poa, ta, ws, **config)
    elif model == "pvsyst":
        tcell = pvlib.temperature.pvsyst_cell(poa, ta, ws)
    elif model == "faiman":
        tcell = pvlib.temperature.faiman(poa, ta, ws)
    elif model == "noct_sam":
        tcell = pvlib.temperature.noct_sam(poa, ta, ws, noct=45.0)
    else:
        raise ValueError(f"Unknown temperature model: {model}")

    return np.asarray(tcell, dtype=float)


def calculate_voc_per_module(
    effective_irradiance: np.ndarray,
    cell_temperature: np.ndarray,
    module: Module,
) -> np.ndarray:
    """Calculate per-module Voc at each timestep.

    Uses pvlib CEC single-diode model if CEC parameters are available,
    otherwise falls back to linear Voc(T) approximation.
    """
    eff_irr = np.asarray(effective_irradiance, dtype=float)
    tcell = np.asarray(cell_temperature, dtype=float)

    if module.cec_params is not None:
        return _voc_singlediode(eff_irr, tcell, module)
    else:
        return _voc_linear(eff_irr, tcell, module)


def _voc_singlediode(
    effective_irradiance: np.ndarray,
    cell_temperature: np.ndarray,
    module: Module,
) -> np.ndarray:
    """Voc via pvlib CEC single-diode model — most accurate method."""
    params = module.cec_params

    # Calculate single-diode parameters at operating conditions
    il, i0, rs, rsh, nnsvth = pvlib.pvsystem.calcparams_cec(
        effective_irradiance=effective_irradiance,
        temp_cell=cell_temperature,
        alpha_sc=params["alpha_sc"],
        a_ref=params["a_ref"],
        I_L_ref=params["I_L_ref"],
        I_o_ref=params["I_o_ref"],
        R_sh_ref=params["R_sh_ref"],
        R_s=params["R_s"],
        Adjust=params["Adjust"],
    )

    # Solve single-diode equation
    out = pvlib.pvsystem.singlediode(il, i0, rs, rsh, nnsvth, method="lambertw")
    voc = np.asarray(out["v_oc"], dtype=float)

    # Zero out nighttime (low irradiance)
    voc = np.where(effective_irradiance < 5.0, 0.0, voc)
    return voc


def _voc_linear(
    effective_irradiance: np.ndarray,
    cell_temperature: np.ndarray,
    module: Module,
) -> np.ndarray:
    """Voc via linear temperature coefficient — fallback method."""
    delta_t = cell_temperature - 25.0
    voc = module.voc * (1 + module.temp_coeff_voc_pct / 100.0 * delta_t)

    # Irradiance correction (log model): Voc drops at low irradiance
    # Voc(G) ≈ Voc(1000) + Nsvth * ln(G/1000)
    nsvth = module.voc / (module.n_cells_series * 0.5)  # approximate
    with np.errstate(divide="ignore", invalid="ignore"):
        g_ratio = np.where(effective_irradiance > 10, effective_irradiance / 1000.0, 0.01)
        voc_irr_adj = nsvth * np.log(g_ratio)
    voc = voc + voc_irr_adj

    voc = np.where(effective_irradiance < 5.0, 0.0, voc)
    voc = np.clip(voc, 0.0, None)
    return voc


def calculate_string_voltage(
    effective_irradiance: np.ndarray,
    cell_temperature: np.ndarray,
    module: Module,
    modules_per_string: int,
) -> np.ndarray:
    """Calculate hourly string open-circuit voltage.

    Parameters
    ----------
    effective_irradiance : np.ndarray
        Effective irradiance on module plane (W/m2).
    cell_temperature : np.ndarray
        Cell temperature (degC).
    module : Module
        Module specifications.
    modules_per_string : int
        Number of modules in series.
    """
    voc_module = calculate_voc_per_module(
        effective_irradiance, cell_temperature, module
    )
    return modules_per_string * voc_module


def find_max_string_length(
    module: Module,
    max_voltage: float,
    weather: pd.DataFrame,
    temp_model: str = "sapm",
    percentile: float = 100.0,
    min_modules: int = 10,
    max_modules: int = 40,
) -> StringSizingResult:
    """Find the maximum modules per string under the voltage limit.

    Parameters
    ----------
    module : Module
        Module specifications (with or without CEC params).
    max_voltage : float
        System maximum voltage (typically 1500V).
    weather : pd.DataFrame
        Weather data with columns: ghi, temp_air, wind_speed.
    temp_model : str
        Cell temperature model ('sapm', 'pvsyst', 'faiman').
    percentile : float
        Voltage percentile to check. 100.0 = absolute max (conservative).
        99.5 = NEC 690.7 method (allows ~44 hours over limit).
    """
    ghi = weather["ghi"].values
    temp_air = weather["temp_air"].values
    wind_speed = weather.get("wind_speed", pd.Series(np.full(len(ghi), 3.0))).values

    # Cell temperature
    tcell = calculate_cell_temperature(
        ghi, temp_air, wind_speed, model=temp_model
    )

    # Analytical starting point: Voc at coldest temperature
    t_min = temp_air.min()
    delta_t = t_min - 25.0
    voc_cold = module.voc * (1 + module.temp_coeff_voc_pct / 100.0 * delta_t)
    analytical_max = int(math.floor(max_voltage / voc_cold))
    search_start = min(analytical_max, max_modules)

    for n in range(search_start, min_modules - 1, -1):
        v_series = calculate_string_voltage(ghi, tcell, module, n)
        v_max = float(np.nanmax(v_series))
        v_995 = float(np.nanpercentile(v_series[v_series > 0], 99.5)) if np.any(v_series > 0) else 0.0
        hours_over = int(np.sum(v_series > max_voltage))

        # Check against the chosen percentile
        check_voltage = v_max if percentile >= 100 else v_995
        if check_voltage <= max_voltage:
            return StringSizingResult(
                modules_per_string=n,
                max_voltage=v_max,
                voltage_99_5_pct=v_995,
                hours_over_limit=hours_over,
                passes=True,
                voltage_series=v_series,
            )

    # Minimum modules still exceeds — return with failure
    v_series = calculate_string_voltage(ghi, tcell, module, min_modules)
    v_max = float(np.nanmax(v_series))
    v_995 = float(np.nanpercentile(v_series[v_series > 0], 99.5)) if np.any(v_series > 0) else 0.0
    return StringSizingResult(
        modules_per_string=min_modules,
        max_voltage=v_max,
        voltage_99_5_pct=v_995,
        hours_over_limit=int(np.sum(v_series > max_voltage)),
        passes=False,
        voltage_series=v_series,
    )


def validate_string_config(
    module: Module,
    inverter: Inverter,
    modules_per_string: int,
    weather: pd.DataFrame,
    temp_model: str = "sapm",
) -> dict:
    """Validate a specific string configuration against inverter limits."""
    ghi = weather["ghi"].values
    temp_air = weather["temp_air"].values
    wind_speed = weather.get("wind_speed", pd.Series(np.full(len(ghi), 3.0))).values

    tcell = calculate_cell_temperature(ghi, temp_air, wind_speed, model=temp_model)
    v_series = calculate_string_voltage(ghi, tcell, module, modules_per_string)
    v_max = float(np.nanmax(v_series))

    result = {
        "max_string_voltage": v_max,
        "exceeds_inverter_vdc_max": v_max > inverter.vdc_max,
        "hours_over_1500v": int(np.sum(v_series > 1500.0)),
    }

    vmp_string = modules_per_string * module.vmp
    result["vmp_string_stc"] = vmp_string
    result["within_mppt_range"] = (
        inverter.vdc_mppt_min <= vmp_string <= inverter.vdc_mppt_max
    )
    result["current_ok"] = module.isc <= inverter.idc_max

    result["passes"] = (
        not result["exceeds_inverter_vdc_max"]
        and result["hours_over_1500v"] == 0
        and result["within_mppt_range"]
        and result["current_ok"]
    )

    return result
