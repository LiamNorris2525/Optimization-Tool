"""Layout sensitivity model — parcel iteration and pitch optimization.

Replicates the LAYOUT SENSITIVITY sheet and GOALING/Parcel_Run VBA macros.
Calculates tracker rows, module counts, and DC capacity for each parcel
at each candidate pitch value.
"""

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from pvopt.config import ParcelConfig, DesignConfig, SensitivityConfig
from pvopt.equipment import Module, Inverter, Tracker
from pvopt import units


@dataclass
class ParcelLayout:
    """Layout result for a single parcel at a single pitch."""

    parcel_id: str
    pitch_ft: float
    pitch_m: float
    usable_acres: float
    usable_width_ft: float
    usable_length_ft: float
    num_tracker_rows: int
    modules_per_row: int
    total_modules: int
    total_strings: int
    mwdc: float
    gcr: float
    mwdc_per_acre: float


def compute_gcr(module: Module, tracker: Tracker, pitch_m: float) -> float:
    """Ground coverage ratio = collector width / pitch.

    Collector width depends on module orientation:
    - Portrait: module length * modules_in_portrait
    - Landscape: module width * modules_in_portrait
    """
    if tracker.module_orientation == "portrait":
        collector_width_m = units.mm_to_m(module.length_mm) * tracker.modules_in_portrait
    else:
        collector_width_m = units.mm_to_m(module.width_mm) * tracker.modules_in_portrait
    return collector_width_m / pitch_m if pitch_m > 0 else 0.0


def compute_tracker_row_width(module: Module, tracker: Tracker) -> float:
    """Width of one tracker row in meters (perpendicular to tracker axis)."""
    if tracker.module_orientation == "portrait":
        return units.mm_to_m(module.length_mm) * tracker.modules_in_portrait
    else:
        return units.mm_to_m(module.width_mm) * tracker.modules_in_portrait


def calculate_parcel_layout(
    parcel: ParcelConfig,
    module: Module,
    inverter: Inverter,
    tracker: Tracker,
    pitch_ft: float,
    modules_per_string: int,
    design: DesignConfig,
) -> ParcelLayout:
    """Calculate layout for one parcel at one pitch.

    Parameters
    ----------
    parcel : ParcelConfig
        Parcel dimensions and constraints.
    module : Module
        Selected PV module.
    inverter : Inverter
        Selected inverter.
    tracker : Tracker
        Selected tracker/racking system.
    pitch_ft : float
        Row-to-row pitch in feet.
    modules_per_string : int
        Modules per string (from string sizing).
    design : DesignConfig
        Overall design parameters.
    """
    pitch_m = units.ft_to_m(pitch_ft)

    # Usable area after setbacks
    setback_m = units.ft_to_m(parcel.setback_ft)

    if parcel.width_ft > 0 and parcel.length_ft > 0:
        usable_width_ft = parcel.width_ft - 2 * parcel.setback_ft
        usable_length_ft = parcel.length_ft - 2 * parcel.setback_ft
        usable_width_m = units.ft_to_m(usable_width_ft)
        usable_length_m = units.ft_to_m(usable_length_ft)
        usable_acres = units.sqft_to_acres(usable_width_ft * usable_length_ft)
    else:
        # Estimate from acres — assume square parcel
        total_sqft = units.acres_to_sqft(parcel.acres)
        side_ft = math.sqrt(total_sqft)
        usable_width_ft = side_ft - 2 * parcel.setback_ft
        usable_length_ft = side_ft - 2 * parcel.setback_ft
        usable_width_m = units.ft_to_m(usable_width_ft)
        usable_length_m = units.ft_to_m(usable_length_ft)
        usable_acres = units.sqft_to_acres(usable_width_ft * usable_length_ft)

    # Module dimensions
    if tracker.module_orientation == "portrait":
        mod_along_tracker_m = units.mm_to_m(module.width_mm)  # along tracker axis
    else:
        mod_along_tracker_m = units.mm_to_m(module.length_mm)

    tracker_row_width_m = compute_tracker_row_width(module, tracker)

    # Number of tracker rows that fit (perpendicular to tracker axis)
    num_rows = max(1, int(math.floor(usable_width_m / pitch_m)))

    # Modules along tracker axis per row
    modules_along_axis = int(math.floor(usable_length_m / mod_along_tracker_m))

    # Modules per row = modules along axis * modules high (portrait stack)
    modules_per_row = modules_along_axis * tracker.modules_in_portrait

    # Total modules and strings
    total_modules = num_rows * modules_per_row
    total_strings = total_modules // modules_per_string if modules_per_string > 0 else 0

    # DC capacity
    mwdc = units.w_to_mw(total_modules * module.power_stc_w)

    # GCR
    gcr = compute_gcr(module, tracker, pitch_m)

    # Density
    mwdc_per_acre = mwdc / usable_acres if usable_acres > 0 else 0.0

    return ParcelLayout(
        parcel_id=parcel.id,
        pitch_ft=pitch_ft,
        pitch_m=pitch_m,
        usable_acres=usable_acres,
        usable_width_ft=usable_width_ft,
        usable_length_ft=usable_length_ft,
        num_tracker_rows=num_rows,
        modules_per_row=modules_per_row,
        total_modules=total_modules,
        total_strings=total_strings,
        mwdc=mwdc,
        gcr=gcr,
        mwdc_per_acre=mwdc_per_acre,
    )


def iterate_pitch_scenarios(
    parcels: list[ParcelConfig],
    module: Module,
    inverter: Inverter,
    tracker: Tracker,
    pitches_ft: list[float],
    modules_per_string: int,
    design: DesignConfig,
) -> pd.DataFrame:
    """Run layout calculation for all parcels x all pitches.

    This replicates the GOALING VBA macro: iterate each parcel through
    each pitch scenario and capture the resulting capacity.

    Returns a DataFrame with one row per (parcel, pitch) combination.
    """
    results = []
    for parcel in parcels:
        for pitch in pitches_ft:
            layout = calculate_parcel_layout(
                parcel, module, inverter, tracker, pitch,
                modules_per_string, design,
            )
            results.append({
                "parcel_id": layout.parcel_id,
                "pitch_ft": layout.pitch_ft,
                "pitch_m": layout.pitch_m,
                "usable_acres": round(layout.usable_acres, 2),
                "num_tracker_rows": layout.num_tracker_rows,
                "modules_per_row": layout.modules_per_row,
                "total_modules": layout.total_modules,
                "total_strings": layout.total_strings,
                "mwdc": round(layout.mwdc, 3),
                "gcr": round(layout.gcr, 4),
                "mwdc_per_acre": round(layout.mwdc_per_acre, 4),
            })

    return pd.DataFrame(results)


def aggregate_site_capacity(
    layout_df: pd.DataFrame,
    max_parcel_acres: float = 320.0,
) -> pd.DataFrame:
    """Aggregate parcel-level layouts to site-level totals per pitch.

    Applies the 320-acre (or custom) constraint per parcel,
    replicating the Parcel_Run macro logic.
    """
    # Filter parcels exceeding acreage constraint
    constrained = layout_df[layout_df["usable_acres"] <= max_parcel_acres].copy()

    site_summary = constrained.groupby("pitch_ft").agg(
        total_mwdc=("mwdc", "sum"),
        total_acres=("usable_acres", "sum"),
        num_parcels=("parcel_id", "count"),
        avg_gcr=("gcr", "mean"),
    ).reset_index()

    site_summary["site_mwdc_per_acre"] = (
        site_summary["total_mwdc"] / site_summary["total_acres"]
    )

    return site_summary
