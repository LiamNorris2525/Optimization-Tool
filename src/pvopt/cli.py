"""Command-line interface for the PV Optimization Tool."""

import math
from pathlib import Path

import click
import numpy as np
import pandas as pd

from pvopt.config import load_config
from pvopt.equipment import (
    load_modules, load_inverters, load_trackers,
    load_cec_module, load_cec_inverter,
    search_cec_modules, search_cec_inverters,
)
from pvopt.weather import load_weather
from pvopt.models.optimization import run_optimization, results_to_dataframe
from pvopt.models.layout import iterate_pitch_scenarios
from pvopt.models.string_sizing import find_max_string_length
from pvopt.reports import write_summary_csv, write_detailed_excel, print_summary


def _resolve_data_dir() -> Path:
    """Find the data directory relative to the package or CWD."""
    candidates = [
        Path.cwd() / "data",
        Path(__file__).parent.parent.parent / "data",
    ]
    for p in candidates:
        if p.exists():
            return p
    return Path.cwd() / "data"


def _load_equipment(config, data_dir):
    """Load equipment from CEC database (if name starts with 'CEC:') or custom CSV."""
    # Module
    if config.design.module.startswith("CEC:"):
        cec_name = config.design.module[4:]
        module = load_cec_module(cec_name)
        print(f"  Module (CEC): {module.name} ({module.power_stc_w}W)")
    else:
        modules = load_modules(data_dir / "modules.csv")
        module = modules[config.design.module]
        print(f"  Module (CSV): {module.name} ({module.power_stc_w}W, Voc={module.voc}V)")

    # Inverter
    if config.design.inverter.startswith("CEC:"):
        cec_name = config.design.inverter[4:]
        inverter = load_cec_inverter(cec_name)
        print(f"  Inverter (CEC): {inverter.name} ({inverter.pac_max_kw}kW)")
    else:
        inverters = load_inverters(data_dir / "inverters.csv")
        inverter = inverters[config.design.inverter]
        print(f"  Inverter (CSV): {inverter.name} ({inverter.pac_max_kw}kW)")

    # Tracker (always from CSV)
    trackers = load_trackers(data_dir / "trackers.csv")
    tracker_obj = trackers[config.design.tracker]
    print(f"  Tracker: {tracker_obj.name}")

    return module, inverter, tracker_obj


@click.group()
@click.version_option(version="0.2.0")
def main():
    """PV Optimization Tool — Solar project design optimizer powered by pvlib."""
    pass


@main.command()
@click.argument("config_path", type=click.Path(exists=True))
@click.option("--output", "-o", type=click.Path(), default=None,
              help="Output directory for results.")
@click.option("--weather", "-w", type=click.Path(exists=True), default=None,
              help="Path to weather file (TMY3, EPW, or CSV).")
@click.option("--nsrdb-key", type=str, default=None,
              help="NREL NSRDB API key for fetching weather data.")
@click.option("--no-pvlib", is_flag=True, default=False,
              help="Skip pvlib simulation; use simplified energy estimate.")
@click.option("--format", "-f", "output_format",
              type=click.Choice(["csv", "excel", "both"]),
              default="both", help="Output format.")
def run(config_path, output, weather, nsrdb_key, no_pvlib, output_format):
    """Run full optimization pipeline for a site.

    Uses pvlib ModelChain for 8760-hour energy simulation per scenario.
    """
    config_path = Path(config_path)
    config = load_config(config_path)

    print(f"\n{'='*60}")
    print(f"PV OPTIMIZATION: {config.name}")
    print(f"{'='*60}")
    print(f"  POI: {config.design.poi_ac_limit_mw} MW AC")
    print(f"  Parcels: {len(config.parcels)}")
    print(f"  Pitch scenarios: {config.sensitivity.pitch_range_ft}")
    print()

    # Load equipment
    data_dir = _resolve_data_dir()
    module, inverter, tracker_obj = _load_equipment(config, data_dir)
    print()

    # Load weather data
    print("Loading weather data...")
    weather_file = weather or config.weather.file_path or None
    weather_df, wx_meta = load_weather(
        file_path=weather_file,
        latitude=config.weather.latitude,
        longitude=config.weather.longitude,
        api_key=nsrdb_key,
    )
    print(f"  {len(weather_df)} hours, "
          f"Tamb=[{weather_df['temp_air'].min():.1f}, {weather_df['temp_air'].max():.1f}]C, "
          f"GHI max={weather_df['ghi'].max():.0f} W/m2")
    print()

    # Run optimization
    use_pvlib = not no_pvlib
    sim_type = "pvlib ModelChain" if use_pvlib else "simplified"
    print(f"Running optimization ({sim_type})...")

    results = run_optimization(
        config=config,
        module=module,
        inverter=inverter,
        tracker=tracker_obj,
        weather=weather_df,
        metadata=wx_meta,
        use_pvlib_sim=use_pvlib,
    )

    # Print results
    print_summary(results)

    # Get layout details for report
    if results:
        if config.design.modules_per_string_override:
            mps = config.design.modules_per_string_override
        else:
            sizing = find_max_string_length(
                module, config.design.max_system_voltage, weather_df,
            )
            mps = sizing.modules_per_string

        layout_df = iterate_pitch_scenarios(
            config.parcels, module, inverter, tracker_obj,
            config.sensitivity.pitch_range_ft, mps, config.design,
        )
    else:
        layout_df = None

    # Write output
    output_dir = Path(output) if output else Path.cwd() / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    if output_format in ("csv", "both"):
        write_summary_csv(results, output_dir / f"{config.name}_summary.csv")
    if output_format in ("excel", "both"):
        write_detailed_excel(
            results, config, layout_df,
            output_dir / f"{config.name}_optimization.xlsx",
        )

    print("Done!")


@main.command()
@click.argument("config_path", type=click.Path(exists=True))
def validate(config_path):
    """Validate a site configuration file and equipment references."""
    config = load_config(Path(config_path))
    print(f"Configuration valid: {config.name}")
    print(f"  POI: {config.design.poi_ac_limit_mw} MW")
    print(f"  Parcels: {len(config.parcels)}")
    print(f"  Pitches: {config.sensitivity.pitch_range_ft}")

    data_dir = _resolve_data_dir()
    try:
        module, inverter, tracker = _load_equipment(config, data_dir)
        print("  All equipment references valid.")
    except Exception as e:
        print(f"  WARNING: Equipment error: {e}")


@main.command(name="string-sizing")
@click.argument("config_path", type=click.Path(exists=True))
@click.option("--weather", "-w", type=click.Path(exists=True), default=None)
@click.option("--percentile", "-p", type=float, default=100.0,
              help="Voltage percentile (100=conservative, 99.5=NEC 690.7)")
def string_sizing(config_path, weather, percentile):
    """Run string sizing analysis using pvlib temperature model."""
    config = load_config(Path(config_path))
    data_dir = _resolve_data_dir()
    module, inverter, _ = _load_equipment(config, data_dir)

    print(f"\nString Sizing Analysis: {config.name}")
    print(f"  Max system voltage: {config.design.max_system_voltage}V")
    print(f"  Percentile method: {'NEC 690.7 (99.5th)' if percentile < 100 else 'Conservative (absolute max)'}")

    weather_file = weather or config.weather.file_path or None
    weather_df, _ = load_weather(
        file_path=weather_file,
        latitude=config.weather.latitude,
        longitude=config.weather.longitude,
    )

    print(f"  Weather: Tamb=[{weather_df['temp_air'].min():.1f}, "
          f"{weather_df['temp_air'].max():.1f}]C, GHI max={weather_df['ghi'].max():.0f} W/m2")

    result = find_max_string_length(
        module=module,
        max_voltage=config.design.max_system_voltage,
        weather=weather_df,
        temp_model="sapm",
        percentile=percentile,
    )

    print(f"\n  Result: {result.modules_per_string} modules per string")
    print(f"  Max voltage (absolute): {result.max_voltage:.1f}V")
    print(f"  Max voltage (99.5th pct): {result.voltage_99_5_pct:.1f}V")
    print(f"  Hours over {config.design.max_system_voltage}V: {result.hours_over_limit}")
    print(f"  Passes: {'YES' if result.passes else 'NO'}")

    # Show what NEC 690.7 would allow
    if percentile >= 100:
        nec_result = find_max_string_length(
            module=module,
            max_voltage=config.design.max_system_voltage,
            weather=weather_df,
            temp_model="sapm",
            percentile=99.5,
        )
        if nec_result.modules_per_string > result.modules_per_string:
            print(f"\n  NEC 690.7 (99.5th pct) would allow: "
                  f"{nec_result.modules_per_string} modules/string "
                  f"(+{nec_result.modules_per_string - result.modules_per_string})")


@main.command(name="search-equipment")
@click.argument("query")
@click.option("--type", "-t", "eq_type",
              type=click.Choice(["module", "inverter", "both"]),
              default="both")
@click.option("--limit", "-n", type=int, default=10)
def search_equipment(query, eq_type, limit):
    """Search the CEC equipment database.

    Example: pvopt search-equipment "Canadian Solar 680"
    """
    if eq_type in ("module", "both"):
        matches = search_cec_modules(query, limit)
        print(f"\nCEC Modules matching '{query}' ({len(matches)} results):")
        for m in matches:
            print(f"  {m}")

    if eq_type in ("inverter", "both"):
        matches = search_cec_inverters(query, limit)
        print(f"\nCEC Inverters matching '{query}' ({len(matches)} results):")
        for m in matches:
            print(f"  {m}")

    print(f"\nTo use a CEC entry in your config, prefix with 'CEC:'")
    print(f"  module: \"CEC:LONGi_Green_Energy_Technology_...\"")


if __name__ == "__main__":
    main()
