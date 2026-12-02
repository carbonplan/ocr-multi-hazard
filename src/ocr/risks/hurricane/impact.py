"""Tropical-cyclone damage from wind: the impact function of Eberenz et al. (2021,
doi:10.5194/nhess-21-393-2021) for region NA2 (USA and Canada), as CLIMADA ships it, and the
expected annual damage it gives from return-level winds. Ported from carbonplan/ocr branch
Shane98c/chaz (chaz_damage.py).

The function is the Emanuel (2011) sigmoid,

    vn = max(v - V_THRESH, 0) / (v_half - V_THRESH),    damage = vn**3 / (1 + vn**3)

which CLIMADA (ImpfTropCyclone.from_emanuel_usa, then ImpactFunc.calc_mdr) samples every 5 m/s and
interpolates linearly. v_half was calibrated through that piecewise-linear form, so `damage_fraction`
evaluates it the same way; the closed form reads ~5% lower over CONUS.

The CHAZ maps and the calibration both use 1-min sustained 10-m Holland (2008) winds from CLIMADA
before 4.1.0, which add the storm's forward speed twice. v_half was fit to those inflated winds, so
the two cancel on average. Winds from CLIMADA 4.1.0 or later need a refit v_half.
"""

import numpy as np

V_THRESH = 25.7  # m/s, held constant across regions
# NA2 median v_half of the TDR calibration, CLIMADA's default
# (climada/data/system/tc_impf_cal_v01_TDR1.0.csv).
V_HALF = 89.2
# 25th and 75th percentiles of NA2's per-event fits (tc_impf_cal_v01_EDR.csv), the vulnerability
# envelope of Meiler et al. 2025 (doi:10.1126/sciadv.adn4607). Lower v_half is more damage.
V_HALF_UPPER, V_HALF_LOWER = 74.05, 115.1
IMPF_NODES = (0.0, 120.0, 5.0)  # from_emanuel_usa's np.arange(0, 121, 5)

RETURN_PERIODS = (10, 25, 50, 100, 250, 1000)  # years, the CHAZ exceedance-intensity bands
EAD_LOG10_T = np.linspace(0.0, 4.5, 91)  # T = 1 to ~32,000 years
# Cap on the extrapolated wind: above the largest CHAZ rp_1000 wind over NA2 (81.9 m/s), near the
# Atlantic record for 1-min sustained wind (~85 m/s).
WIND_CAP = 90.0
EAD_CONVENTION = (
    'damage integrated over annual exceedance frequency (1/T) with wind piecewise-linear in '
    'log10(T) between the six return levels, extended below 10 years on the (10, 25) slope and '
    f'beyond 1000 years on the (250, 1000) slope and capped at {WIND_CAP:g} m/s, evaluated '
    'through the impact function on a 91-point log10(T) grid from T=1 to ~32,000 years; damage '
    'held constant beyond the grid'
)


def _sigmoid(v: np.ndarray, v_half: float) -> np.ndarray:
    vn = np.maximum(v - V_THRESH, 0.0) / (v_half - V_THRESH)
    return vn**3 / (1.0 + vn**3)


def damage_fraction(v: np.ndarray, v_half: float = V_HALF) -> np.ndarray:
    """Mean damage degree (0 to 1) at wind `v` (m/s), as CLIMADA evaluates it. NaN stays NaN."""
    lo, hi, step = IMPF_NODES
    x = np.clip(v, lo, hi)
    left = np.clip(np.floor(x / step) * step, lo, hi - step)
    f = (x - left) / step
    return _sigmoid(left, v_half) * (1.0 - f) + _sigmoid(left + step, v_half) * f


def ead(wind: np.ndarray, v_half: float = V_HALF) -> np.ndarray:
    """Expected annual damage at unit exposure (per year) from `wind`, a stack of return-level
    winds (m/s) along axis 0 in RETURN_PERIODS order, per EAD_CONVENTION. Within ~2% of the EAD of
    the full ERA5 CHAZ event set over CONUS."""
    v = np.asarray(wind, dtype='float64')
    knots = np.log10(RETURN_PERIODS)
    slope = np.maximum(v[1] - v[0], 0.0) / (knots[1] - knots[0])
    knots = np.concatenate([[0.0], knots])
    levels = np.concatenate([(v[0] - slope)[None], v])
    # Clipping to the end segments extrapolates below 10 years and past 1000 years.
    seg = np.clip(np.searchsorted(knots, EAD_LOG10_T, side='right') - 1, 0, len(knots) - 2)
    d = []
    for t, k in zip(EAD_LOG10_T, seg):
        w = (t - knots[k]) / (knots[k + 1] - knots[k])
        d.append(
            damage_fraction(np.minimum(levels[k] * (1 - w) + levels[k + 1] * w, WIND_CAP), v_half)
        )
    freq = 1.0 / 10.0**EAD_LOG10_T
    total = freq[-1] * d[-1]
    for j in range(len(freq) - 1):
        total += (freq[j] - freq[j + 1]) * 0.5 * (d[j] + d[j + 1])
    return total
