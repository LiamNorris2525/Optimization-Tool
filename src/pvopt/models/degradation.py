"""Energy degradation model over project lifetime.

Replicates the PV Syst Degradation Calculation sheet.
Projects year-over-year energy decline and calculates lifetime energy.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class DegradationResult:
    """Degradation projection results."""

    years: int
    year1_energy_mwh: float
    lifetime_energy_mwh: float
    annual_energy: np.ndarray  # energy per year array
    annual_degradation_pct: np.ndarray
    cumulative_degradation_pct: np.ndarray


def project_degradation(
    year1_energy_mwh: float,
    annual_rate_pct: float = 0.50,
    first_year_degradation_pct: float = 2.0,
    years: int = 40,
) -> DegradationResult:
    """Project energy degradation over the project lifetime.

    Parameters
    ----------
    year1_energy_mwh : float
        First year energy production (after first-year LID).
    annual_rate_pct : float
        Annual degradation rate after year 1 (% per year).
    first_year_degradation_pct : float
        Light-induced degradation in year 1 (LID), already accounted
        for in year1_energy_mwh if provided as post-LID.
    years : int
        Number of years to project (default 40).
    """
    annual_energy = np.zeros(years)
    annual_degradation_pct = np.zeros(years)
    cumulative_degradation_pct = np.zeros(years)

    # Year 1: already at post-LID level
    annual_energy[0] = year1_energy_mwh
    annual_degradation_pct[0] = first_year_degradation_pct
    cumulative_degradation_pct[0] = first_year_degradation_pct

    # Years 2+: compound degradation
    rate = annual_rate_pct / 100.0
    for yr in range(1, years):
        annual_energy[yr] = annual_energy[yr - 1] * (1 - rate)
        yoy_pct = (annual_energy[yr - 1] - annual_energy[yr]) / annual_energy[yr - 1] * 100
        annual_degradation_pct[yr] = yoy_pct
        cumulative_degradation_pct[yr] = (
            (year1_energy_mwh - annual_energy[yr]) / year1_energy_mwh * 100
        )

    lifetime_energy = float(np.sum(annual_energy))

    return DegradationResult(
        years=years,
        year1_energy_mwh=year1_energy_mwh,
        lifetime_energy_mwh=lifetime_energy,
        annual_energy=annual_energy,
        annual_degradation_pct=annual_degradation_pct,
        cumulative_degradation_pct=cumulative_degradation_pct,
    )


def degradation_to_dataframe(result: DegradationResult) -> pd.DataFrame:
    """Convert degradation result to a DataFrame for reporting."""
    return pd.DataFrame({
        "year": range(1, result.years + 1),
        "energy_mwh": result.annual_energy,
        "annual_degradation_pct": result.annual_degradation_pct,
        "cumulative_degradation_pct": result.cumulative_degradation_pct,
    })
