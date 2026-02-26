"""Capital expenditure estimation model.

Replicates the CapEx_Site Level, Project Adders, and Domestic Content Calc sheets.
Aggregates component costs and applies IRA domestic content bonuses.
"""

from dataclasses import dataclass

from pvopt.config import CapExInputs
from pvopt import units


@dataclass
class CapExBreakdown:
    """Detailed CapEx breakdown for a scenario."""

    mwdc: float
    mwac: float

    # Component costs ($)
    module_cost: float
    inverter_cost: float
    tracker_cost: float
    bos_cost: float
    epc_base_cost: float
    interconnect_cost: float

    # Adjustments ($)
    subtotal: float
    sales_tax: float
    contingency: float
    dev_fee: float
    ira_bonus: float

    # Totals
    total_cost: float
    cost_per_wdc: float
    cost_per_wac: float


def estimate_capex(
    mwdc: float,
    mwac: float,
    inputs: CapExInputs,
) -> CapExBreakdown:
    """Estimate total project CapEx from per-watt component costs.

    Parameters
    ----------
    mwdc : float
        Total DC capacity in MW.
    mwac : float
        Total AC capacity in MW (at POI).
    inputs : CapExInputs
        Per-watt cost inputs and adjustment percentages.
    """
    wdc = units.mw_to_w(mwdc)

    # Component costs
    module_cost = inputs.module_per_wdc * wdc
    inverter_cost = inputs.inverter_per_wdc * wdc
    tracker_cost = inputs.tracker_per_wdc * wdc
    bos_cost = inputs.bos_per_wdc * wdc
    epc_base_cost = inputs.epc_base_per_wdc * wdc
    interconnect_cost = inputs.interconnect_cost

    subtotal = (
        module_cost + inverter_cost + tracker_cost
        + bos_cost + epc_base_cost + interconnect_cost
    )

    # Adjustments
    sales_tax = subtotal * inputs.sales_tax_pct / 100.0
    contingency = subtotal * inputs.contingency_pct / 100.0
    dev_fee = subtotal * inputs.dev_fee_pct / 100.0

    # IRA domestic content bonus (reduces effective cost via tax credit)
    ira_bonus = 0.0
    if inputs.domestic_content_eligible:
        ira_bonus = subtotal * inputs.ira_bonus_pct / 100.0

    total_cost = subtotal + sales_tax + contingency + dev_fee - ira_bonus

    cost_per_wdc = total_cost / wdc if wdc > 0 else 0.0
    wac = units.mw_to_w(mwac)
    cost_per_wac = total_cost / wac if wac > 0 else 0.0

    return CapExBreakdown(
        mwdc=mwdc,
        mwac=mwac,
        module_cost=module_cost,
        inverter_cost=inverter_cost,
        tracker_cost=tracker_cost,
        bos_cost=bos_cost,
        epc_base_cost=epc_base_cost,
        interconnect_cost=interconnect_cost,
        subtotal=subtotal,
        sales_tax=sales_tax,
        contingency=contingency,
        dev_fee=dev_fee,
        ira_bonus=ira_bonus,
        total_cost=total_cost,
        cost_per_wdc=cost_per_wdc,
        cost_per_wac=cost_per_wac,
    )


def calculate_domestic_content_breakdown(
    mwdc: float,
    base_per_wdc: float,
    pct_manufactured_domestic: float,
    pct_steel_domestic: float,
    pct_labor_domestic: float,
    manufactured_weight: float = 0.45,
    steel_weight: float = 0.20,
    labor_weight: float = 0.35,
) -> dict:
    """Calculate domestic content qualification per IRA Section 45X.

    The IRA domestic content bonus requires meeting thresholds across
    three cost categories: manufactured products, iron & steel, and
    construction labor.

    Returns
    -------
    dict with:
        - weighted_domestic_pct: overall weighted domestic percentage
        - meets_threshold: whether the 40% threshold is met
        - bonus_eligible: True if meets threshold
        - component breakdown
    """
    weighted_pct = (
        pct_manufactured_domestic * manufactured_weight
        + pct_steel_domestic * steel_weight
        + pct_labor_domestic * labor_weight
    )

    # Current threshold is 40% (increasing over time per IRA schedule)
    threshold = 40.0

    return {
        "manufactured_domestic_pct": pct_manufactured_domestic,
        "steel_domestic_pct": pct_steel_domestic,
        "labor_domestic_pct": pct_labor_domestic,
        "weighted_domestic_pct": weighted_pct,
        "threshold_pct": threshold,
        "meets_threshold": weighted_pct >= threshold,
        "bonus_eligible": weighted_pct >= threshold,
    }
