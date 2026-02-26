"""Site configuration loading and validation."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


@dataclass
class ParcelConfig:
    id: str
    acres: float
    width_ft: float = 0.0
    length_ft: float = 0.0
    setback_ft: float = 50.0


@dataclass
class DesignConfig:
    poi_ac_limit_mw: float
    dc_ac_ratio: float
    module: str
    inverter: str
    tracker: str
    max_system_voltage: float = 1500.0
    string_modules: Optional[int] = None  # None = auto-calculate
    modules_per_string_override: Optional[int] = None
    aux_loss_pct: float = 0.0
    inverter_clipping_pct: float = 0.0


@dataclass
class SensitivityConfig:
    pitch_range_ft: list[float] = field(
        default_factory=lambda: [18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38]
    )
    max_parcel_acres: float = 320.0
    dc_ac_ratios: list[float] = field(default_factory=list)


@dataclass
class CapExInputs:
    epc_base_per_wdc: float = 0.0
    module_per_wdc: float = 0.0
    inverter_per_wdc: float = 0.0
    tracker_per_wdc: float = 0.0
    bos_per_wdc: float = 0.0
    interconnect_cost: float = 0.0
    domestic_content_eligible: bool = False
    ira_bonus_pct: float = 10.0
    sales_tax_pct: float = 0.0
    contingency_pct: float = 0.0
    dev_fee_pct: float = 0.0


@dataclass
class DegradationConfig:
    annual_rate_pct: float = 0.50
    first_year_degradation_pct: float = 2.0
    projection_years: int = 40


@dataclass
class WeatherConfig:
    file_path: str = ""
    latitude: float = 0.0
    longitude: float = 0.0
    elevation_m: float = 0.0
    timezone_offset: int = 0
    # Thermal model parameters (from PV Syst Input_String Sizing)
    thermal_a: float = -3.47
    thermal_b: float = -0.0594
    delta_tm_tc: float = 3.0
    ref_temp_c: float = 25.0


@dataclass
class SiteConfig:
    name: str
    design: DesignConfig
    parcels: list[ParcelConfig]
    sensitivity: SensitivityConfig
    capex: CapExInputs
    degradation: DegradationConfig
    weather: WeatherConfig


def load_config(path: Path) -> SiteConfig:
    """Load and validate a site configuration YAML file."""
    with open(path, "r") as f:
        raw = yaml.safe_load(f)

    design = DesignConfig(**raw["design"])

    parcels = [ParcelConfig(**p) for p in raw.get("parcels", [])]

    sensitivity = SensitivityConfig(**raw.get("sensitivity", {}))

    capex = CapExInputs(**raw.get("capex", {}))

    degradation = DegradationConfig(**raw.get("degradation", {}))

    weather = WeatherConfig(**raw.get("weather", {}))

    return SiteConfig(
        name=raw.get("name", "Unnamed Site"),
        design=design,
        parcels=parcels,
        sensitivity=sensitivity,
        capex=capex,
        degradation=degradation,
        weather=weather,
    )
