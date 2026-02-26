"""PVsyst batch file generation.

Generates batch simulation parameter files for PVsyst
based on layout sensitivity scenarios.
"""

from pathlib import Path

import pandas as pd

from pvopt.config import SiteConfig
from pvopt.equipment import Module, Inverter


def generate_batch_params(
    config: SiteConfig,
    module: Module,
    inverter: Inverter,
    modules_per_string: int,
    pitches_ft: list[float],
    strings_per_pitch: dict[float, int],
) -> pd.DataFrame:
    """Generate PVsyst batch simulation parameters.

    Creates one row per scenario (pitch value) with all the parameters
    PVsyst needs for a batch simulation run.

    Parameters
    ----------
    config : SiteConfig
        Site configuration.
    module : Module
        Selected module.
    inverter : Inverter
        Selected inverter.
    modules_per_string : int
        Modules per string.
    pitches_ft : list[float]
        Pitch values to simulate.
    strings_per_pitch : dict[float, int]
        Total strings at each pitch (from layout calculation).
    """
    rows = []
    for pitch_ft in pitches_ft:
        pitch_m = pitch_ft * 0.3048
        total_strings = strings_per_pitch.get(pitch_ft, 0)
        if total_strings == 0:
            continue

        total_modules = total_strings * modules_per_string
        mwdc = total_modules * module.power_stc_w / 1e6
        num_inverters = max(1, round(mwdc * 1000 / inverter.pac_max_kw))

        rows.append({
            "Scenario": f"Pitch_{pitch_ft}ft",
            "Pitch_m": round(pitch_m, 3),
            "Pitch_ft": pitch_ft,
            "Module": module.name,
            "Modules_per_string": modules_per_string,
            "Total_strings": total_strings,
            "Total_modules": total_modules,
            "MWdc": round(mwdc, 3),
            "Inverter": inverter.name,
            "Num_inverters": num_inverters,
            "MWac_POI": config.design.poi_ac_limit_mw,
            "DC_AC_ratio": round(mwdc / config.design.poi_ac_limit_mw, 3),
            "Latitude": config.weather.latitude,
            "Longitude": config.weather.longitude,
        })

    return pd.DataFrame(rows)


def write_batch_csv(df: pd.DataFrame, output_path: Path) -> None:
    """Write batch parameters to CSV for PVsyst import."""
    df.to_csv(output_path, index=False)
    print(f"  PVsyst batch file written: {output_path}")
