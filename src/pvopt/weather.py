"""Weather data loading via pvlib.iotools.

Supports TMY3, EPW, NSRDB PSM3, and simple CSV formats.
All loaders return a standardized DataFrame with pvlib-compatible column names.
"""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pvlib


# Standard column names expected by pvlib ModelChain
REQUIRED_COLS = ["ghi", "dni", "dhi", "temp_air", "wind_speed"]


def load_weather(
    file_path: Optional[str] = None,
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
    api_key: Optional[str] = None,
) -> tuple[pd.DataFrame, dict]:
    """Load weather data from file or NSRDB API.

    Tries to auto-detect the format from the file extension.
    Falls back to synthetic data if no file or API key provided.

    Returns
    -------
    weather : pd.DataFrame
        Hourly weather data with columns: ghi, dni, dhi, temp_air, wind_speed.
        Index is a DatetimeIndex with timezone info.
    metadata : dict
        Site metadata (latitude, longitude, altitude, etc.).
    """
    if file_path:
        path = Path(file_path)
        ext = path.suffix.lower()

        if ext == ".epw":
            return load_epw(path)
        elif ext in (".csv", ".txt"):
            # Try TMY3 first, fall back to generic CSV
            try:
                return load_tmy3(path)
            except Exception:
                return load_csv(path, latitude=latitude, longitude=longitude)
        else:
            return load_csv(path, latitude=latitude, longitude=longitude)

    elif api_key and latitude and longitude:
        return fetch_nsrdb(latitude, longitude, api_key)

    elif latitude and longitude:
        print("  No weather file or API key — generating synthetic weather data.")
        print("  For accurate results, provide a TMY3/EPW file or NSRDB API key.")
        return generate_synthetic(latitude, longitude)

    else:
        raise ValueError(
            "Must provide either a weather file_path, "
            "or latitude/longitude for synthetic data."
        )


def load_tmy3(path: Path) -> tuple[pd.DataFrame, dict]:
    """Load an NREL TMY3 file via pvlib."""
    data, metadata = pvlib.iotools.read_tmy3(str(path), map_variables=True)
    data = _ensure_columns(data)
    print(f"  Loaded TMY3: {path.name} ({len(data)} hours)")
    return data, metadata


def load_epw(path: Path) -> tuple[pd.DataFrame, dict]:
    """Load an EnergyPlus Weather (.epw) file via pvlib."""
    data, metadata = pvlib.iotools.read_epw(str(path))
    # EPW columns: map to pvlib standard names
    rename_map = {
        "ghi": "ghi",
        "dni": "dni",
        "dhi": "dhi",
        "temp_air": "temp_air",
        "wind_speed": "wind_speed",
        # EPW native names
        "Dry Bulb Temperature": "temp_air",
        "Global Horizontal Radiation": "ghi",
        "Direct Normal Radiation": "dni",
        "Diffuse Horizontal Radiation": "dhi",
        "Wind Speed": "wind_speed",
    }
    data = data.rename(columns={k: v for k, v in rename_map.items() if k in data.columns})
    data = _ensure_columns(data)
    print(f"  Loaded EPW: {path.name} ({len(data)} hours)")
    return data, metadata


def load_csv(
    path: Path,
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
) -> tuple[pd.DataFrame, dict]:
    """Load a generic CSV with weather data.

    Attempts case-insensitive column matching. Expects at minimum
    GHI, DNI, DHI, and temperature columns.
    """
    df = pd.read_csv(path)

    # Build case-insensitive column map
    col_map = {c.lower().strip(): c for c in df.columns}

    rename = {}
    for target, candidates in [
        ("ghi", ["ghi", "globhor", "global_horizontal_irradiance", "ghi_w_m2"]),
        ("dni", ["dni", "beamhor", "direct_normal_irradiance", "dni_w_m2", "beamnor"]),
        ("dhi", ["dhi", "difhor", "diffuse_horizontal_irradiance", "dhi_w_m2"]),
        ("temp_air", ["temp_air", "tamb", "t_amb", "temperature", "drybulb", "temp"]),
        ("wind_speed", ["wind_speed", "windvel", "windspeed", "ws", "wind"]),
    ]:
        for cand in candidates:
            if cand.lower() in col_map:
                rename[col_map[cand.lower()]] = target
                break

    df = df.rename(columns=rename)

    # If DNI or DHI missing, estimate from GHI using Erbs model
    if "ghi" in df.columns and ("dni" not in df.columns or "dhi" not in df.columns):
        print("  Warning: DNI/DHI missing — estimating from GHI using Erbs decomposition")
        if latitude:
            df = _decompose_ghi(df, latitude, longitude or 0.0)

    df = _ensure_columns(df)

    # Create a simple datetime index if not present
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.date_range("2020-01-01", periods=len(df), freq="h")

    metadata = {"latitude": latitude or 0.0, "longitude": longitude or 0.0}
    print(f"  Loaded CSV: {path.name} ({len(df)} hours)")
    return df, metadata


def fetch_nsrdb(
    latitude: float,
    longitude: float,
    api_key: str,
    year: str = "tmy",
) -> tuple[pd.DataFrame, dict]:
    """Fetch weather data from NREL NSRDB PSM3 API.

    Get a free API key at https://developer.nrel.gov/signup/

    Parameters
    ----------
    year : str
        'tmy' for TMY data, or a specific year like '2020'.
    """
    data, metadata = pvlib.iotools.get_psm3(
        latitude=latitude,
        longitude=longitude,
        api_key=api_key,
        names=year,
        map_variables=True,
    )
    data = _ensure_columns(data)
    print(f"  Fetched NSRDB PSM3 data for ({latitude}, {longitude}): {len(data)} hours")
    return data, metadata


def generate_synthetic(
    latitude: float,
    longitude: float = 0.0,
    altitude: float = 0.0,
) -> tuple[pd.DataFrame, dict]:
    """Generate synthetic 8760 weather data using pvlib clear-sky model.

    Uses the Ineichen clear-sky model for irradiance and a sinusoidal
    temperature model. Good enough for testing; not for real design.
    """
    location = pvlib.location.Location(latitude, longitude, altitude=altitude)
    times = pd.date_range("2020-01-01", periods=8760, freq="h", tz="Etc/GMT")

    # Clear-sky irradiance
    cs = location.get_clearsky(times, model="ineichen")

    # Synthetic temperature: seasonal + diurnal variation
    hours = np.arange(8760)
    doy = hours / 24.0
    hod = hours % 24

    # Adjust temperature range by latitude
    t_mean = 20.0 - abs(latitude - 25) * 0.4
    t_amp = 12.0 + abs(latitude) * 0.15
    seasonal = t_amp * np.cos(2 * np.pi * (doy - 200) / 365)
    diurnal = 5.0 * np.cos(2 * np.pi * (hod - 14) / 24)
    temp_air = t_mean + seasonal + diurnal

    weather = pd.DataFrame({
        "ghi": cs["ghi"].values,
        "dni": cs["dni"].values,
        "dhi": cs["dhi"].values,
        "temp_air": temp_air,
        "wind_speed": np.full(8760, 3.0),
    }, index=times)

    metadata = {
        "latitude": latitude,
        "longitude": longitude,
        "altitude": altitude,
        "source": "synthetic_clearsky",
    }

    return weather, metadata


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ensure_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure required columns exist, filling missing ones with defaults."""
    for col in REQUIRED_COLS:
        if col not in df.columns:
            if col == "wind_speed":
                df[col] = 3.0
            elif col in ("dni", "dhi"):
                df[col] = 0.0
            else:
                df[col] = 0.0
    return df


def _decompose_ghi(
    df: pd.DataFrame,
    latitude: float,
    longitude: float,
) -> pd.DataFrame:
    """Decompose GHI into DNI and DHI using the Erbs model."""
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.date_range("2020-01-01", periods=len(df), freq="h", tz="Etc/GMT")

    location = pvlib.location.Location(latitude, longitude)
    solar_pos = location.get_solarposition(df.index)

    # Use Erbs decomposition
    out = pvlib.irradiance.erbs(df["ghi"], solar_pos["zenith"], df.index)
    df["dni"] = out["dni"]
    df["dhi"] = out["dhi"]
    return df
