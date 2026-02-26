"""Top-level optimization engine.

Orchestrates string sizing, layout iteration, pvlib energy simulation,
degradation, and CapEx to compare pitch/GCR scenarios and find the
optimal design based on LCOE.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from pvopt.config import SiteConfig
from pvopt.equipment import Module, Inverter, Tracker
from pvopt.models.string_sizing import find_max_string_length, StringSizingResult
from pvopt.models.layout import (
    iterate_pitch_scenarios,
    aggregate_site_capacity,
    compute_gcr,
)
from pvopt.models.simulation import run_simulation, SimulationResult
from pvopt.models.degradation import project_degradation, DegradationResult
from pvopt.models.capex import estimate_capex, CapExBreakdown


@dataclass
class ScenarioResult:
    """Complete optimization result for one pitch/GCR scenario."""

    pitch_ft: float
    total_mwdc: float
    dc_ac_ratio: float
    gcr: float
    total_acres: float
    num_parcels: int
    mwdc_per_acre: float

    # Energy (from pvlib simulation)
    year1_energy_mwh: float
    specific_yield_kwh_kwp: float
    capacity_factor: float
    clipping_loss_pct: float

    # Degradation
    lifetime_energy_mwh: float

    # CapEx
    capex_total: float
    capex_per_wdc: float

    # LCOE
    lcoe_year1: float
    lcoe_lifetime: float

    # Optimization metric
    sy_per_cost: float  # Specific Yield / ($/Wdc)


def run_optimization(
    config: SiteConfig,
    module: Module,
    inverter: Inverter,
    tracker: Tracker,
    weather: pd.DataFrame,
    metadata: dict | None = None,
    use_pvlib_sim: bool = True,
) -> list[ScenarioResult]:
    """Run the full optimization pipeline with pvlib energy simulation.

    Steps:
    1. String sizing (pvlib single-diode or linear fallback)
    2. Layout iteration across all pitches
    3. Site-level aggregation
    4. pvlib ModelChain simulation per GCR scenario
    5. Degradation projection
    6. CapEx estimation
    7. LCOE calculation
    8. Rank scenarios by LCOE

    Parameters
    ----------
    config : SiteConfig
        Full site configuration.
    module, inverter, tracker : equipment
        Selected equipment.
    weather : pd.DataFrame
        8760-hour weather data with ghi, dni, dhi, temp_air, wind_speed.
    metadata : dict, optional
        Weather metadata with latitude/longitude (overrides config if present).
    use_pvlib_sim : bool
        If True, run full pvlib ModelChain simulation per scenario.
        If False, use simplified specific yield estimate (faster).
    """
    latitude = (metadata or {}).get("latitude", config.weather.latitude)
    longitude = (metadata or {}).get("longitude", config.weather.longitude)
    altitude = (metadata or {}).get("altitude", config.weather.elevation_m)

    # ---- Step 1: String sizing ----
    print("  [1/7] String sizing...")
    if config.design.modules_per_string_override:
        modules_per_string = config.design.modules_per_string_override
        print(f"    {modules_per_string} modules/string (user override)")
    else:
        sizing = find_max_string_length(
            module=module,
            max_voltage=config.design.max_system_voltage,
            weather=weather,
            temp_model="sapm",
            percentile=100.0,
        )
        modules_per_string = sizing.modules_per_string
        print(f"    {modules_per_string} modules/string "
              f"(Vmax={sizing.max_voltage:.1f}V, "
              f"V99.5={sizing.voltage_99_5_pct:.1f}V)")

    # ---- Step 2: Layout iteration ----
    print("  [2/7] Layout sensitivity...")
    pitches = config.sensitivity.pitch_range_ft
    layout_df = iterate_pitch_scenarios(
        parcels=config.parcels,
        module=module,
        inverter=inverter,
        tracker=tracker,
        pitches_ft=pitches,
        modules_per_string=modules_per_string,
        design=config.design,
    )

    # ---- Step 3: Site aggregation ----
    print("  [3/7] Site aggregation...")
    site_df = aggregate_site_capacity(
        layout_df,
        max_parcel_acres=config.sensitivity.max_parcel_acres,
    )

    # ---- Step 4: Energy simulation per scenario ----
    mwac = config.design.poi_ac_limit_mw
    results = []

    if use_pvlib_sim:
        print(f"  [4/7] pvlib energy simulation ({len(site_df)} scenarios)...")
        for idx, row in site_df.iterrows():
            pitch_ft = row["pitch_ft"]
            total_mwdc = row["total_mwdc"]
            total_acres = row["total_acres"]
            avg_gcr = row["avg_gcr"]
            num_parcels = int(row["num_parcels"])

            if total_mwdc <= 0:
                continue

            print(f"    Pitch={pitch_ft:.0f}ft GCR={avg_gcr:.3f} "
                  f"MWdc={total_mwdc:.1f}...", end=" ")

            sim = run_simulation(
                module=module,
                inverter=inverter,
                tracker=tracker,
                total_mwdc=total_mwdc,
                mwac=mwac,
                gcr=avg_gcr,
                modules_per_string=modules_per_string,
                weather=weather,
                latitude=latitude,
                longitude=longitude,
                altitude=altitude,
            )

            print(f"Energy={sim.annual_energy_mwh:.0f} MWh, "
                  f"SY={sim.specific_yield_kwh_kwp:.0f}, "
                  f"CF={sim.capacity_factor:.3f}")

            results.append(_build_scenario(
                pitch_ft, total_mwdc, total_acres, avg_gcr, num_parcels,
                mwac, sim, config,
            ))
    else:
        print("  [4/7] Simplified energy estimation...")
        for _, row in site_df.iterrows():
            pitch_ft = row["pitch_ft"]
            total_mwdc = row["total_mwdc"]
            total_acres = row["total_acres"]
            avg_gcr = row["avg_gcr"]
            num_parcels = int(row["num_parcels"])

            if total_mwdc <= 0:
                continue

            sim = _estimate_energy_simple(total_mwdc, avg_gcr, mwac)
            results.append(_build_scenario(
                pitch_ft, total_mwdc, total_acres, avg_gcr, num_parcels,
                mwac, sim, config,
            ))

    # ---- Step 8: Rank by LCOE (lower is better) ----
    print("  [7/7] Ranking scenarios...")
    results.sort(key=lambda r: r.lcoe_lifetime)

    return results


def _build_scenario(
    pitch_ft: float,
    total_mwdc: float,
    total_acres: float,
    avg_gcr: float,
    num_parcels: int,
    mwac: float,
    sim: SimulationResult,
    config: SiteConfig,
) -> ScenarioResult:
    """Build a ScenarioResult from simulation output."""
    dc_ac = total_mwdc / mwac if mwac > 0 else 0.0

    # ---- Step 5: Degradation ----
    deg = project_degradation(
        year1_energy_mwh=sim.annual_energy_mwh,
        annual_rate_pct=config.degradation.annual_rate_pct,
        first_year_degradation_pct=config.degradation.first_year_degradation_pct,
        years=config.degradation.projection_years,
    )

    # ---- Step 6: CapEx ----
    capex = estimate_capex(total_mwdc, mwac, config.capex)

    # ---- Step 7: LCOE ----
    lcoe_y1 = capex.total_cost / sim.annual_energy_mwh if sim.annual_energy_mwh > 0 else float("inf")
    lcoe_lt = capex.total_cost / deg.lifetime_energy_mwh if deg.lifetime_energy_mwh > 0 else float("inf")

    sy_per_cost = (
        sim.specific_yield_kwh_kwp / capex.cost_per_wdc
        if capex.cost_per_wdc > 0 else 0.0
    )

    return ScenarioResult(
        pitch_ft=pitch_ft,
        total_mwdc=round(total_mwdc, 3),
        dc_ac_ratio=round(dc_ac, 3),
        gcr=round(avg_gcr, 4),
        total_acres=round(total_acres, 2),
        num_parcels=num_parcels,
        mwdc_per_acre=round(total_mwdc / total_acres if total_acres > 0 else 0, 4),
        year1_energy_mwh=round(sim.annual_energy_mwh, 1),
        specific_yield_kwh_kwp=round(sim.specific_yield_kwh_kwp, 1),
        capacity_factor=round(sim.capacity_factor, 4),
        clipping_loss_pct=round(sim.clipping_loss_pct, 2),
        lifetime_energy_mwh=round(deg.lifetime_energy_mwh, 1),
        capex_total=round(capex.total_cost, 0),
        capex_per_wdc=round(capex.cost_per_wdc, 4),
        lcoe_year1=round(lcoe_y1, 2),
        lcoe_lifetime=round(lcoe_lt, 2),
        sy_per_cost=round(sy_per_cost, 1),
    )


def _estimate_energy_simple(
    mwdc: float, gcr: float, mwac: float,
) -> SimulationResult:
    """Simplified energy estimate (no pvlib). Fallback only."""
    base_sy = 1600.0
    shading_loss_pct = max(0, (gcr - 0.30) * 25.0)
    adjusted_sy = base_sy * (1 - shading_loss_pct / 100.0)
    energy_mwh = mwdc * adjusted_sy
    dc_ac = mwdc / mwac if mwac > 0 else 0.0

    return SimulationResult(
        annual_energy_kwh=energy_mwh * 1000,
        annual_energy_mwh=energy_mwh,
        specific_yield_kwh_kwp=adjusted_sy,
        capacity_factor=energy_mwh / (mwac * 8760) if mwac > 0 else 0,
        dc_ac_ratio=dc_ac,
        system_dc_kw=mwdc * 1000,
        system_ac_kw=mwac * 1000,
        gcr=gcr,
        annual_dc_kwh=energy_mwh * 1000 * 1.05,
        clipping_loss_kwh=0,
        clipping_loss_pct=0,
    )


def results_to_dataframe(results: list[ScenarioResult]) -> pd.DataFrame:
    """Convert scenario results to a DataFrame."""
    return pd.DataFrame([vars(r) for r in results])
