"""Report generation — CSV and Excel output.

Produces formatted output reports from optimization results.
"""

from pathlib import Path
from datetime import datetime

import pandas as pd

from pvopt.config import SiteConfig
from pvopt.models.optimization import ScenarioResult, results_to_dataframe
from pvopt.models.degradation import project_degradation, degradation_to_dataframe


def write_summary_csv(
    results: list[ScenarioResult],
    output_path: Path,
) -> None:
    """Write optimization summary to CSV."""
    df = results_to_dataframe(results)
    df.to_csv(output_path, index=False)
    print(f"  Summary CSV written: {output_path}")


def write_detailed_excel(
    results: list[ScenarioResult],
    config: SiteConfig,
    layout_df: pd.DataFrame | None = None,
    output_path: Path | None = None,
) -> None:
    """Write multi-sheet Excel workbook with full optimization details.

    Sheets:
    1. Optimization Summary — ranked scenario comparison
    2. Layout Details — per-parcel layout at each pitch
    3. Degradation — 40-year energy projection for best scenario
    4. CapEx & LCOE — cost and energy economics per scenario
    5. Configuration — input parameters for reproducibility
    """
    if output_path is None:
        output_path = Path(f"output/{config.name}_optimization_{datetime.now():%Y%m%d_%H%M}.xlsx")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        # Sheet 1: Summary
        summary_df = results_to_dataframe(results)
        summary_df.to_excel(writer, sheet_name="Optimization Summary", index=False)

        # Sheet 2: Layout Details
        if layout_df is not None:
            layout_df.to_excel(writer, sheet_name="Layout Details", index=False)

        # Sheet 3: Degradation (for best scenario)
        if results:
            best = results[0]
            deg = project_degradation(
                year1_energy_mwh=best.year1_energy_mwh,
                annual_rate_pct=config.degradation.annual_rate_pct,
                first_year_degradation_pct=config.degradation.first_year_degradation_pct,
                years=config.degradation.projection_years,
            )
            deg_df = degradation_to_dataframe(deg)
            deg_df.to_excel(writer, sheet_name="Degradation", index=False)

        # Sheet 4: CapEx & LCOE
        capex_data = []
        for r in results:
            capex_data.append({
                "Pitch (ft)": r.pitch_ft,
                "MWdc": r.total_mwdc,
                "DC:AC": r.dc_ac_ratio,
                "GCR": r.gcr,
                "Energy Year 1 (MWh)": r.year1_energy_mwh,
                "Specific Yield (kWh/kWp)": r.specific_yield_kwh_kwp,
                "Capacity Factor": r.capacity_factor,
                "Clipping Loss (%)": r.clipping_loss_pct,
                "Lifetime Energy (MWh)": r.lifetime_energy_mwh,
                "Total CapEx ($)": r.capex_total,
                "$/Wdc": r.capex_per_wdc,
                "LCOE Year 1 ($/MWh)": r.lcoe_year1,
                "LCOE 40yr ($/MWh)": r.lcoe_lifetime,
                "SY/($/Wdc)": r.sy_per_cost,
            })
        capex_df = pd.DataFrame(capex_data)
        capex_df.to_excel(writer, sheet_name="CapEx & LCOE", index=False)

        # Sheet 5: Configuration
        config_data = {
            "Parameter": [
                "Site Name", "POI AC Limit (MW)", "Module", "Inverter",
                "Tracker", "Max System Voltage (V)", "Annual Degradation (%)",
                "Projection Years", "Latitude", "Longitude",
                "Simulation Engine", "Report Generated",
            ],
            "Value": [
                config.name, config.design.poi_ac_limit_mw,
                config.design.module, config.design.inverter,
                config.design.tracker, config.design.max_system_voltage,
                config.degradation.annual_rate_pct, config.degradation.projection_years,
                config.weather.latitude, config.weather.longitude,
                "pvlib ModelChain",
                datetime.now().strftime("%Y-%m-%d %H:%M"),
            ],
        }
        config_df = pd.DataFrame(config_data)
        config_df.to_excel(writer, sheet_name="Configuration", index=False)

    print(f"  Detailed Excel report written: {output_path}")


def print_summary(results: list[ScenarioResult]) -> None:
    """Print a formatted summary table to console."""
    if not results:
        print("  No results to display.")
        return

    print("\n" + "=" * 120)
    print("OPTIMIZATION RESULTS (ranked by LCOE)")
    print("=" * 120)

    header = (
        f"{'Pitch':>7} {'MWdc':>8} {'DC:AC':>6} {'GCR':>6} "
        f"{'Energy':>10} {'Spec Yld':>9} {'Cap Fac':>8} {'Clip%':>6} "
        f"{'$/Wdc':>7} {'LCOE Y1':>9} {'LCOE 40yr':>10} {'SY/Cost':>8}"
    )
    print(header)
    print("-" * 120)

    for r in results:
        line = (
            f"{r.pitch_ft:>6.0f}' {r.total_mwdc:>7.1f} {r.dc_ac_ratio:>6.2f} "
            f"{r.gcr:>6.3f} {r.year1_energy_mwh:>9,.0f} "
            f"{r.specific_yield_kwh_kwp:>8.0f} {r.capacity_factor:>7.1%} "
            f"{r.clipping_loss_pct:>5.1f} {r.capex_per_wdc:>7.4f} "
            f"{r.lcoe_year1:>8.2f} {r.lcoe_lifetime:>9.2f} {r.sy_per_cost:>7.0f}"
        )
        print(line)

    print("-" * 120)
    best = results[0]
    print(f"\n  OPTIMAL: Pitch = {best.pitch_ft:.0f}ft | "
          f"DC:AC = {best.dc_ac_ratio:.2f} | "
          f"MWdc = {best.total_mwdc:.1f} | "
          f"CF = {best.capacity_factor:.1%} | "
          f"LCOE = ${best.lcoe_lifetime:.2f}/MWh")
    print()
