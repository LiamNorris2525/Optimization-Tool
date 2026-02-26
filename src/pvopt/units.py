"""Unit conversion helpers for PV design calculations."""


def ft_to_m(ft: float) -> float:
    return ft * 0.3048


def m_to_ft(m: float) -> float:
    return m / 0.3048


def mm_to_m(mm: float) -> float:
    return mm / 1000.0


def mm_to_ft(mm: float) -> float:
    return mm * 0.003281


def mm_to_in(mm: float) -> float:
    return mm * 0.03937


def sqft_to_acres(sqft: float) -> float:
    return sqft * 0.0000229568


def acres_to_sqft(acres: float) -> float:
    return acres / 0.0000229568


def mw_to_kw(mw: float) -> float:
    return mw * 1000.0


def mw_to_w(mw: float) -> float:
    return mw * 1_000_000.0


def w_to_mw(w: float) -> float:
    return w / 1_000_000.0
