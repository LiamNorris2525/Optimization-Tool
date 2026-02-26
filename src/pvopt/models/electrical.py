"""MV feeder ampacity and cable sizing calculations.

Replicates the MV Feeder Ampacity Schedule sheet.
"""

import math
from dataclasses import dataclass


@dataclass
class FeederResult:
    """Result of feeder sizing calculation."""

    mva_per_feeder: float
    ampacity_a: float
    voltage_kv: float
    num_feeders: int
    cable_size: str
    derated_ampacity_a: float


# Standard cable ampacity table (underground, 3-phase, 90C rated)
CABLE_TABLE = [
    ("2 AWG", 130),
    ("1/0 AWG", 170),
    ("2/0 AWG", 195),
    ("3/0 AWG", 225),
    ("4/0 AWG", 260),
    ("250 kcmil", 290),
    ("350 kcmil", 350),
    ("500 kcmil", 430),
    ("750 kcmil", 535),
    ("1000 kcmil", 615),
]


def calculate_feeder_ampacity(
    mva: float,
    voltage_kv: float,
) -> float:
    """Calculate required ampacity for a 3-phase feeder.

    I = MVA * 1000 / (kV * sqrt(3))
    """
    return (mva * 1000) / (voltage_kv * math.sqrt(3))


def select_cable_size(
    ampacity_required: float,
    derating_factor: float = 0.80,
) -> tuple[str, float]:
    """Select minimum cable size from standard table.

    Parameters
    ----------
    ampacity_required : float
        Required ampacity in Amps.
    derating_factor : float
        Derating factor for mutual heating, burial depth, etc.

    Returns
    -------
    tuple of (cable_size_str, rated_ampacity)
    """
    for size, rated_amps in CABLE_TABLE:
        derated = rated_amps * derating_factor
        if derated >= ampacity_required:
            return size, rated_amps

    # If nothing fits, return largest available
    return CABLE_TABLE[-1][0], CABLE_TABLE[-1][1]


def design_mv_collection(
    total_mwac: float,
    voltage_kv: float = 34.5,
    max_mva_per_feeder: float = 30.0,
    derating_factor: float = 0.80,
) -> list[FeederResult]:
    """Design the MV collection system.

    Determines number of feeders and cable sizing for the site.

    Parameters
    ----------
    total_mwac : float
        Total site AC capacity (MW).
    voltage_kv : float
        Collection voltage (typically 34.5 kV).
    max_mva_per_feeder : float
        Maximum MVA per feeder (design limit).
    derating_factor : float
        Cable derating factor.
    """
    # Assume power factor ~1.0 for solar, so MVA ≈ MW
    total_mva = total_mwac

    num_feeders = max(1, math.ceil(total_mva / max_mva_per_feeder))
    mva_per_feeder = total_mva / num_feeders

    ampacity = calculate_feeder_ampacity(mva_per_feeder, voltage_kv)
    cable_size, rated_amps = select_cable_size(ampacity, derating_factor)

    feeders = []
    for _ in range(num_feeders):
        feeders.append(FeederResult(
            mva_per_feeder=round(mva_per_feeder, 2),
            ampacity_a=round(ampacity, 1),
            voltage_kv=voltage_kv,
            num_feeders=num_feeders,
            cable_size=cable_size,
            derated_ampacity_a=round(rated_amps * derating_factor, 1),
        ))

    return feeders
