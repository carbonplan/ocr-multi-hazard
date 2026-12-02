import numpy as np

from ocr.risks.hurricane import impact
from ocr.risks.hurricane.impact import V_HALF, V_THRESH, damage_fraction, ead


def _sigmoid(v, v_half=V_HALF):
    vn = max(v - V_THRESH, 0.0) / (v_half - V_THRESH)
    return vn**3 / (1 + vn**3)


def test_damage_fraction_samples_every_5_ms() -> None:
    nodes = np.arange(0.0, 121.0, 5.0)
    np.testing.assert_allclose(damage_fraction(nodes), [_sigmoid(v) for v in nodes], atol=1e-15)
    # linear between nodes, so above the convex sigmoid just past v_thresh
    assert damage_fraction(np.array([27.5]))[0] == (_sigmoid(25.0) + _sigmoid(30.0)) / 2
    assert damage_fraction(np.array([27.5]))[0] > _sigmoid(27.5)


def test_damage_fraction_range() -> None:
    v = np.array([0.0, 20.0, V_THRESH, 50.0, 89.2, 150.0, np.nan])
    d = damage_fraction(v)
    assert d[0] == d[1] == 0 and 0 < d[2] < 1e-3  # the 25-30 chord is above zero at v_thresh
    assert np.all(np.diff(d[:-1]) >= 0)
    assert d[5] == damage_fraction(np.array([120.0]))[0] < 1  # held at the last node
    assert np.isnan(d[-1])


def test_ead_of_a_flat_curve_is_its_damage() -> None:
    # The same wind at every return period: damage is that wind's at every frequency, and the
    # frequencies from T=1 on sum to 1.
    for v in (20.0, 40.0, 60.0):
        wind = np.full((6, 1), v)
        np.testing.assert_allclose(ead(wind), damage_fraction(np.array([v])), rtol=1e-12)


def test_ead_grows_with_wind_and_falls_with_v_half() -> None:
    wind = np.array([30.0, 38.0, 44.0, 50.0, 57.0, 66.0])[:, None] + np.array([0.0, 5.0])
    low, high = ead(wind)
    assert 0 < low < high
    lower, upper = ead(wind, impact.V_HALF_LOWER), ead(wind, impact.V_HALF_UPPER)
    assert np.all(lower < ead(wind)) and np.all(ead(wind) < upper)


def test_ead_caps_the_wind() -> None:
    np.testing.assert_allclose(
        ead(np.full((6, 1), 100.0)), damage_fraction(np.array([impact.WIND_CAP])), rtol=1e-12
    )
    # a steep tail is held at the cap, so it stays under the cap's damage
    steep = np.array([30.0, 40.0, 50.0, 60.0, 70.0, 85.0])[:, None]
    assert ead(steep)[0] < damage_fraction(np.array([impact.WIND_CAP]))[0]
    assert np.isnan(ead(np.full((6, 1), np.nan)))[0]
